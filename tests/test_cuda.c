#include "gpu_trainer.h"
#include "slmx_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

static Model *new_slmx(int vocabulary, int context)
{
    srand(1);
    Model *model = model_create_with_width(vocabulary, context, 1, MODEL_SLMX_WIDTH);
    model_enable_position_embeddings(model);
    model_enable_feed_forward(model);
    model_enable_multi_head(model, MODEL_SLM9_BLOCKS);
    model->optimizer = OPTIMIZER_ADAM;
    return model;
}

static double seconds(void)
{
    LARGE_INTEGER tick, frequency;
    QueryPerformanceCounter(&tick);
    QueryPerformanceFrequency(&frequency);
    return (double)tick.QuadPart / frequency.QuadPart;
}

static int parity(void)
{
    enum { CONTEXT = 7, BATCH = 2, VOCAB = BPE_BASE_VOCAB_SIZE, ROWS = CONTEXT * BATCH };
    int tokens[] = {'T','o',' ','b','e',',',' ','o','r',' ','n','o','t',' ','t','o',' ','b','e'};
    corpus data = {.token_ids = tokens, .token_count = sizeof tokens / sizeof tokens[0]};
    Model *cpu = new_slmx(VOCAB, CONTEXT);
    Model *mirror = new_slmx(VOCAB, CONTEXT);
    GpuTrainer *gpu = gpu_trainer_create(mirror, BATCH);
    matrix *embedded = matrix_create(CONTEXT, MODEL_SLMX_WIDTH);
    int input[ROWS], targets[ROWS];
    float logits[ROWS * VOCAB];
    double initial_gap = 0.0, update_gap = 0.0, average_update_gap = 0.0;
    double train_gap = 0.0, eval_gap = 0.0;
    int success = 0;
    if (gpu == NULL)
        goto cleanup;

    for (int step = 0; step < 3; step++)
    {
        unsigned int seed = 99u + (unsigned int)step;
        srand(seed);
        for (int w = 0; w < BATCH; w++)
            if (!corpus_sample_token_sequences(&data, CONTEXT, input + w * CONTEXT,
                                               targets + w * CONTEXT))
                goto cleanup;
        double gpu_loss;
        if (!gpu_trainer_batch(gpu, input, targets, BATCH, 0.0001f, 1,
                               &gpu_loss, NULL, step == 0 ? logits : NULL))
            goto cleanup;
        if (step == 0)
            for (int w = 0; w < BATCH; w++)
            {
                model_embed_window(cpu, input + w * CONTEXT, embedded);
                model_forward_positions(cpu, embedded);
                for (int i = 0; i < CONTEXT * VOCAB; i++)
                    initial_gap = fmax(initial_gap, fabs((double)cpu->position_logits.data[i] -
                                                       logits[w * CONTEXT * VOCAB + i]));
            }
        srand(seed);
        double cpu_loss;
        if (!model_train_steps(cpu, &data, 1, 0.0001f, 1, BATCH, &cpu_loss))
            goto cleanup;
        train_gap = fmax(train_gap, fabs(cpu_loss - gpu_loss / ROWS));
    }
    if (!gpu_download_weights(gpu))
        goto cleanup;
    matrix *a[SLMX_CUDA_PARAMETERS], *b[SLMX_CUDA_PARAMETERS];
    if (model_slmx_parameter_views(cpu, a, SLMX_CUDA_PARAMETERS) != SLMX_CUDA_PARAMETERS ||
        model_slmx_parameter_views(mirror, b, SLMX_CUDA_PARAMETERS) != SLMX_CUDA_PARAMETERS)
        goto cleanup;
    size_t count = 0;
    for (int p = 0; p < SLMX_CUDA_PARAMETERS; p++)
        for (size_t i = 0; i < (size_t)a[p]->rows * a[p]->cols; i++)
        {
            double gap = fabs((double)a[p]->data[i] - b[p]->data[i]);
            if (!isfinite(gap))
                goto cleanup;
            update_gap = fmax(update_gap, gap);
            average_update_gap += gap;
            count++;
        }
    average_update_gap /= count;

    ModelEvalLoss x, y, z;
    /* Five windows exercise a final CUDA batch smaller than the training batch. */
    if (!model_eval_losses(cpu, &data, 5, &x) || !gpu_eval_losses(gpu, &data, 5, &y) ||
        !model_eval_losses(mirror, &data, 5, &z))
        goto cleanup;
    eval_gap = fmax(fabs(x.last_position_loss - y.last_position_loss),
                    fabs(x.all_positions_loss - y.all_positions_loss));
    double download_gap = fmax(fabs(z.last_position_loss - y.last_position_loss),
                               fabs(z.all_positions_loss - y.all_positions_loss));
    printf("CUDA parity: max initial logit gap %.7g; max batch loss gap %.7g; "
           "max weight gap %.7g (mean %.7g); validation gap %.7g; exported validation gap %.7g\n",
           initial_gap, train_gap, update_gap, average_update_gap, eval_gap, download_gap);
    success = cpu->adam_step == 3 && x.windows == y.windows && y.windows == z.windows &&
              initial_gap < 0.001 && train_gap < 0.01 && update_gap < 0.0006 &&
              average_update_gap < 1e-5 && eval_gap < 0.01 && download_gap < 0.001;

cleanup:
    gpu_trainer_free(gpu);
    matrix_free(embedded);
    model_free(cpu);
    model_free(mirror);
    return success;
}

static int benchmark(void)
{
    enum { CONTEXT = 64, BATCH = 16, STEPS = 5, WORKERS = 6, EVAL_WINDOWS = 16 };
    char path[] = "data/tinyshakespeare.txt";
    corpus raw = {0}, train = {0}, validation = {0};
    Model *cpu = NULL, *mirror = NULL;
    ModelTrainPool *pool = NULL;
    GpuTrainer *gpu = NULL;
    int success = 0;

    corpus_load(path, &raw);
    CorpusSplit split;
    if (!corpus_split_paragraphs(raw.text, raw.length, &split))
        goto cleanup;
    train.text = raw.text + split.train.start;
    train.length = split.train.length;
    if (!bpe_train(&train))
        goto cleanup;
    validation.bpe = train.bpe;
    if (!bpe_encode(&validation.bpe, (const unsigned char *)raw.text + split.validation.start,
                     split.validation.length, &validation.token_ids, &validation.token_count))
        goto cleanup;

    int vocabulary = BPE_BASE_VOCAB_SIZE + train.bpe.merge_count;
    cpu = new_slmx(vocabulary, CONTEXT);
    mirror = new_slmx(vocabulary, CONTEXT);
    pool = model_train_pool_create(cpu, BATCH, WORKERS);
    gpu = gpu_trainer_create(mirror, BATCH);
    if (pool == NULL || gpu == NULL)
        goto cleanup;
    /* One matching warm-up batch initializes kernels and CPU workers outside the measurement. */
    srand(2);
    double loss;
    if (!model_train_steps_with_pool(cpu, &train, 1, 0.0001f, 1, BATCH, &loss, pool))
        goto cleanup;
    srand(17);
    double start = seconds(), cpu_loss, gpu_loss;
    if (!model_train_steps_with_pool(cpu, &train, STEPS, 0.0001f, STEPS, BATCH, &cpu_loss, pool))
        goto cleanup;
    double cpu_train = seconds() - start;
    srand(2);
    if (!gpu_train_steps(gpu, &train, 1, 0.0001f, &loss))
        goto cleanup;
    srand(17);
    start = seconds();
    if (!gpu_train_steps(gpu, &train, STEPS, 0.0001f, &gpu_loss))
        goto cleanup;
    double gpu_train = seconds() - start;

    ModelEvalLoss x, y;
    start = seconds();
    if (!model_eval_losses(cpu, &validation, EVAL_WINDOWS, &x))
        goto cleanup;
    double cpu_val = seconds() - start;
    start = seconds();
    if (!gpu_eval_losses(gpu, &validation, EVAL_WINDOWS, &y))
        goto cleanup;
    double gpu_val = seconds() - start;
    printf("SLMX benchmark: %d batches, %d windows per batch, context %d, CPU workers %d\n",
           STEPS, BATCH, CONTEXT, WORKERS);
    printf("CPU train %.6f s, %.1f tokens/s, loss %.8f; validation %d windows %.6f s, loss %.8f\n",
           cpu_train, (double)(STEPS * BATCH * CONTEXT) / cpu_train, cpu_loss,
           EVAL_WINDOWS, cpu_val, x.last_position_loss);
    printf("GPU train %.6f s, %.1f tokens/s, loss %.8f; validation %d windows %.6f s, loss %.8f\n",
           gpu_train, (double)(STEPS * BATCH * CONTEXT) / gpu_train, gpu_loss,
           EVAL_WINDOWS, gpu_val, y.last_position_loss);
    printf("Train speedup %.2fx; validation speedup %.2fx\n", cpu_train / gpu_train, cpu_val / gpu_val);
    success = fabs(cpu_loss - gpu_loss) < 0.01 &&
              fabs(x.last_position_loss - y.last_position_loss) < 0.01;

cleanup:
    gpu_trainer_free(gpu);
    model_train_pool_free(pool);
    model_free(cpu);
    model_free(mirror);
    free(train.token_ids);
    free(validation.token_ids);
    free(raw.text);
    return success;
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--benchmark") != 0))
        return EXIT_FAILURE;
    int ok = argc == 2 ? benchmark() : parity();
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
