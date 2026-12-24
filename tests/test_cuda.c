#include "gpu_trainer.h"
#include "generate.h"
#include "slmx_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

static Model *new_slmx(int vocabulary, int context)
{
    srand(1);
    Model *model = model_create(vocabulary, context);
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

static int parity(float dropout)
{
    enum { CONTEXT = 7, BATCH = 2, VOCAB = BPE_BASE_VOCAB_SIZE, ROWS = CONTEXT * BATCH };
    int tokens[] = {'T','o',' ','b','e',',',' ','o','r',' ','n','o','t',' ','t','o',' ','b','e'};
    corpus data = {.token_ids = tokens, .token_count = sizeof tokens / sizeof tokens[0]};
    Model *cpu = new_slmx(VOCAB, CONTEXT);
    Model *mirror = new_slmx(VOCAB, CONTEXT);
    cpu->dropout = mirror->dropout = dropout;
    GpuTrainer *gpu = gpu_trainer_create(mirror, BATCH);
    matrix *embedded = matrix_create(CONTEXT, SLMX_WIDTH);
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
        if (step == 0)
        {
            if (!gpu_trainer_batch(gpu, input, targets, BATCH, 0.0f, 0, NULL, NULL, logits))
                goto cleanup;
            for (int w = 0; w < BATCH; w++)
            {
                model_embed_window(cpu, input + w * CONTEXT, embedded);
                model_forward_positions(cpu, embedded);
                for (int i = 0; i < CONTEXT * VOCAB; i++)
                    initial_gap = fmax(initial_gap, fabs((double)cpu->position_logits.data[i] -
                                                       logits[w * CONTEXT * VOCAB + i]));
            }
        }
        double gpu_loss;
        if (!gpu_trainer_batch(gpu, input, targets, BATCH, 0.0001f, 1,
                               &gpu_loss, NULL, NULL))
            goto cleanup;
        srand(seed);
        double cpu_loss;
        if (!model_train_steps(cpu, &data, 1, 0.0001f, 1, BATCH, &cpu_loss))
            goto cleanup;
        train_gap = fmax(train_gap, fabs(cpu_loss - gpu_loss / ROWS));
    }
    if (!gpu_download_weights(gpu))
        goto cleanup;
    matrix *a[SLMX_CUDA_MAX_PARAMETERS], *b[SLMX_CUDA_MAX_PARAMETERS];
    size_t parameters = SLMX_CUDA_MAX_PARAMETERS;
    if (model_slmx_parameter_views(cpu, a, SLMX_CUDA_MAX_PARAMETERS) != parameters ||
        model_slmx_parameter_views(mirror, b, SLMX_CUDA_MAX_PARAMETERS) != parameters)
        goto cleanup;
    size_t count = 0;
    for (size_t p = 0; p < parameters; p++)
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
    char path[80];
    snprintf(path, sizeof path, "test_cuda_prenorm_%lu.bin", (unsigned long)GetCurrentProcessId());
    Model *reloaded = NULL;
    corpus checkpoint = {0};
    if (!model_save(mirror, &data, path))
        goto cleanup;
    model_load(path, &reloaded, &checkpoint);
    remove(path);
    matrix *loaded[SLMX_CUDA_MAX_PARAMETERS];
    int round_trip = reloaded != NULL && reloaded->pre_norm != NULL &&
        model_slmx_parameter_views(reloaded, loaded, SLMX_CUDA_MAX_PARAMETERS) == parameters;
    for (size_t p = 0; round_trip && p < parameters; p++)
    {
        round_trip = memcmp(loaded[p]->data, b[p]->data,
                            (size_t)b[p]->rows * b[p]->cols * sizeof *b[p]->data) == 0;
    }
    model_free(reloaded);
    if (!round_trip)
    {
        fprintf(stderr, "Pre-LayerNorm checkpoint round trip changed the model.\n");
        goto cleanup;
    }
    printf("CUDA parity (%d dimensions, dropout %.2f): max initial logit gap %.7g; max batch loss gap %.7g; "
           "max weight gap %.7g (mean %.7g); validation gap %.7g; exported validation gap %.7g\n",
           SLMX_WIDTH, dropout, initial_gap, train_gap,
           update_gap, average_update_gap, eval_gap, download_gap);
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

static int capture_generation(Model *model, const corpus *data, const char *prompt,
                              int tokens, float temperature, int top_k, GpuTrainer *gpu,
                              unsigned char *output, size_t capacity, size_t *written)
{
    char path[80];
    snprintf(path, sizeof path, "test_cuda_generate_%lu.tmp", (unsigned long)GetCurrentProcessId());
    FILE *stream = fopen(path, "w+b");
    if (stream == NULL)
        return 0;
    int ok = generate_with_predictor(model, data, prompt, tokens, temperature,
                                      top_k, stream, gpu != NULL ? gpu_predict_last : NULL, gpu);
    if (fflush(stream) != 0 || fseek(stream, 0, SEEK_SET) != 0)
        ok = 0;
    *written = fread(output, 1, capacity, stream);
    if (fgetc(stream) != EOF || ferror(stream))
        ok = 0;
    if (fclose(stream) != 0)
        ok = 0;
    remove(path);
    return ok;
}

static int inference_parity(void)
{
    enum { CONTEXT = 7, VOCAB = BPE_BASE_VOCAB_SIZE };
    Model *model = new_slmx(VOCAB, CONTEXT);
    model->dropout = 0.1f;
    GpuTrainer *gpu = gpu_inference_create(model);
    corpus data = {0};
    matrix *input = matrix_create(CONTEXT, SLMX_WIDTH);
    float logits[VOCAB];
    int ids[] = {'T','o',' ','b','e',',',' '};
    int ok = gpu != NULL && gpu_predict_last(gpu, ids, logits);
    model_embed_window(model, ids, input);
    model_forward_positions(model, input);
    double gap = 0.0;
    for (int i = 0; ok && i < VOCAB; i++)
    {
        double difference = fabs((double)model->position_logits.data[(CONTEXT - 1) * VOCAB + i] -
                                 logits[i]);
        if (!isfinite(difference))
            ok = 0;
        gap = fmax(gap, difference);
    }

    const char *prompts[] = {"To", "To be, or not to be"};
    for (int p = 0; ok && p < 2; p++)
    {
        unsigned char cpu_text[8], cuda_text[8];
        size_t a, b;
        int top_k = p == 0 ? 1 : 20;
        srand(77);
        ok = capture_generation(model, &data, prompts[p], 8, 0.7f, top_k, NULL,
                                cpu_text, sizeof cpu_text, &a);
        srand(77);
        ok = ok && capture_generation(model, &data, prompts[p], 8, 0.7f, top_k, gpu,
                                      cuda_text, sizeof cuda_text, &b) &&
             a == sizeof cpu_text && a == b && memcmp(cpu_text, cuda_text, a) == 0;
    }
    printf("CUDA inference (%d dimensions, %s): max last-row logit gap %.7g; sliding generation %s\n",
           SLMX_WIDTH, "Pre-LayerNorm", gap, ok ? "matches" : "failed");
    matrix_free(input);
    gpu_trainer_free(gpu);
    model_free(model);
    return ok && gap < 0.001;
}

static int inference_benchmark(const char *checkpoint)
{
    enum { TOKENS = 16 };
    Model *model = NULL;
    corpus data = {0};
    model_load(checkpoint, &model, &data);
    if (model == NULL)
        return 0;
    double start = seconds();
    GpuTrainer *gpu = gpu_inference_create(model);
    double upload = seconds() - start;
    unsigned char a[TOKENS * BPE_MAX_TOKEN_BYTES], b[sizeof a];
    size_t an, bn;
    int ok = gpu != NULL;
    if (ok)
        ok = capture_generation(model, &data, "To be", 1, 1.0f, 1, NULL, a, sizeof a, &an);
    start = seconds();
    ok = ok && capture_generation(model, &data, "To be", TOKENS, 1.0f, 1, NULL, a, sizeof a, &an);
    double cpu = seconds() - start;
    start = seconds();
    ok = ok && capture_generation(model, &data, "To be", 1, 1.0f, 1, gpu, b, sizeof b, &bn);
    double first = seconds() - start;
    start = seconds();
    ok = ok && capture_generation(model, &data, "To be", TOKENS, 1.0f, 1, gpu, b, sizeof b, &bn);
    double cuda = seconds() - start;
    if (ok)
    {
        printf("Inference benchmark: context %d, %d tokens, CPU %.3f s (%.1f tokens/s), "
               "CUDA %.3f s (%.1f tokens/s), speedup %.2fx\n",
               model->context, TOKENS, cpu, TOKENS / cpu, cuda, TOKENS / cuda, cpu / cuda);
        printf("CUDA setup %.3f s; first token after setup %.3f s; greedy outputs %s\n",
               upload, first, an == bn && memcmp(a, b, an) == 0 ? "match" : "differ");
    }
    gpu_trainer_free(gpu);
    model_free(model);
    return ok;
}

int main(int argc, char **argv)
{
    if (argc == 3 && strcmp(argv[1], "--inference-benchmark") == 0)
        return inference_benchmark(argv[2]) ? EXIT_SUCCESS : EXIT_FAILURE;
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--benchmark") != 0))
        return EXIT_FAILURE;
    int ok = argc == 2 ? benchmark() :
        (parity(0.0f) && parity(0.1f) && inference_parity());
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
