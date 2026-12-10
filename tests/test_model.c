/*
 * Forward pass and finite-difference gradient check.
 *
 * Build and run (from the project root):
 *   make tests/test_model
 *   ./tests/test_model
 */

#include "model.h"
#include "vocab.h"
#include "generate.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_passed = 0;
static int g_failed = 0;

static void check(int condition, const char *name)
{
    if (condition)
    {
        g_passed++;
        printf("PASS %s\n", name);
    }
    else
    {
        g_failed++;
        fprintf(stderr, "FAIL %s\n", name);
    }
}

static int weights_in_range(const matrix *m)
{
    size_t n = (size_t)m->rows * (size_t)m->cols;
    for (size_t i = 0; i < n; i++)
    {
        if (m->data[i] < -0.1f || m->data[i] > 0.1f)
        {
            return 0;
        }
    }
    return 1;
}

static float prob_sum(const Model *model)
{
    float sum = 0.0f;
    for (int i = 0; i < model->probs.cols; i++)
    {
        sum += model->probs.data[i];
    }
    return sum;
}

static void fill_ab_window(matrix *one_hot)
{
    matrix_fill(one_hot, 0.0f);
    /* vocab a, b, c and context 2: window "ab" */
    matrix_set(one_hot, 0, 0, 1.0f, false);
    matrix_set(one_hot, 0, 1 * 3 + 1, 1.0f, false);
}

static void test_create_and_forward(void)
{
    const int V = 3;
    const int C = 2;
    const int H = 4;

    srand(1);
    Model *model = model_create(V, C, H);

    check(model->w1.rows == C * model->E.cols && model->w1.cols == 4, "W1 is (C*D, H)");
    check(model->w2.rows == 4 && model->w2.cols == 3, "W2 is (4, 3)");
    check(weights_in_range(&model->w1) && weights_in_range(&model->w2),
          "weights stay inside [-0.1, 0.1]");

    matrix *one_hot = matrix_create(1, model->x.cols);
    fill_ab_window(one_hot);
    float loss = model_forward_loss(model, one_hot, 2);
    float sum = prob_sum(model);

    printf("toy loss %.6f, prob sum %.6f\n", loss, sum);
    check(isfinite(loss) && loss > 0.2f && loss < 5.0f, "toy loss is finite and near ln(3)");
    check(fabsf(sum - 1.0f) < 1e-5f, "toy probabilities sum to 1");

    matrix_free(one_hot);
    model_free(model);
}

static float relative_error(float analytic, float numeric)
{
    float denom = fabsf(analytic);
    if (fabsf(numeric) > denom)
    {
        denom = fabsf(numeric);
    }
    if (denom < 1e-8f)
    {
        denom = 1e-8f;
    }
    return fabsf(analytic - numeric) / denom;
}

static size_t largest_gradient(const matrix *grad)
{
    size_t n = (size_t)grad->rows * (size_t)grad->cols;
    size_t best = 0;
    float best_abs = fabsf(grad->data[0]);
    for (size_t i = 1; i < n; i++)
    {
        float value = fabsf(grad->data[i]);
        if (value > best_abs)
        {
            best_abs = value;
            best = i;
        }
    }
    return best;
}

static void check_one_gradient(Model *model, matrix *one_hot, int target,
                               int *input_ids, matrix *weight, matrix *grad,
                               const char *name)
{
    const float eps = 1e-3f;

    model_forward_loss(model, one_hot, target);
    model_step(model, 0.0f, target, input_ids);
    size_t index = largest_gradient(grad);
    float analytic = grad->data[index];

    float original = weight->data[index];
    weight->data[index] = original + eps;
    float loss_plus = model_forward_loss(model, one_hot, target);
    weight->data[index] = original;

    weight->data[index] = original - eps;
    float loss_minus = model_forward_loss(model, one_hot, target);
    weight->data[index] = original;

    float numeric = (loss_plus - loss_minus) / (2.0f * eps);
    float error = relative_error(analytic, numeric);
    printf("%s [%zu] analytic %.6f numeric %.6f relative %.3e\n",
           name, index, analytic, numeric, error);
    check(fabsf(analytic) > 1e-4f && error < 1e-2f, name);
}

static void check_embedding_gradient(Model *model, matrix *input, int target,
                                     int *input_ids)
{
    const float eps = 1e-3f;

    model_embed_window(model, input_ids, input);
    model_forward_loss(model, input, target);
    model_step(model, 0.0f, target, input_ids);

    size_t index = largest_gradient(&model->dE);
    float analytic = model->dE.data[index];
    float original = model->E.data[index];

    model->E.data[index] = original + eps;
    model_embed_window(model, input_ids, input);
    float loss_plus = model_forward_loss(model, input, target);

    model->E.data[index] = original - eps;
    model_embed_window(model, input_ids, input);
    float loss_minus = model_forward_loss(model, input, target);
    model->E.data[index] = original;

    float numeric = (loss_plus - loss_minus) / (2.0f * eps);
    float error = relative_error(analytic, numeric);
    printf("dE matches finite differences [%zu] analytic %.6f numeric %.6f relative %.3e\n",
           index, analytic, numeric, error);
    check(fabsf(analytic) > 1e-4f && error < 1e-2f, "dE matches finite differences");
}

static void test_gradients(void)
{
    const int V = 3;
    const int C = 2;
    const int H = 4;

    srand(1);
    Model *model = model_create(V, C, H);
    matrix_fill(&model->b1, 0.5f);
    matrix *one_hot = matrix_create(1, model->x.cols);
    fill_ab_window(one_hot);
    int input_ids[2] = {0, 1};

    check_one_gradient(model, one_hot, 2, input_ids, &model->w1, &model->dw1,
                       "dW1 matches finite differences");
    check_one_gradient(model, one_hot, 2, input_ids, &model->w2, &model->dw2,
                       "dW2 matches finite differences");
    check_one_gradient(model, one_hot, 2, input_ids, &model->b1, &model->dh,
                       "db1 matches finite differences");
    check_one_gradient(model, one_hot, 2, input_ids, &model->b2, &model->dz2,
                       "db2 matches finite differences");
    check_embedding_gradient(model, one_hot, 2, input_ids);

    matrix_free(one_hot);
    model_free(model);
}

static void test_repeated_bpe_gradient(void)
{
    char text[] = "abababa";
    corpus data = {.text = text, .length = sizeof text - 1};
    int trained = bpe_train(&data);
    check(trained && data.bpe.merge_count == 2, "BPE creates the merged test ID");
    if (!trained || data.bpe.merge_count != 2)
    {
        free(data.token_ids);
        return;
    }

    srand(1);
    Model *model = model_create(BPE_BASE_VOCAB_SIZE + data.bpe.merge_count, 2, 4);
    matrix_fill(&model->b1, 0.5f);
    matrix *input = matrix_create(2, model->E.cols);
    int repeated[] = {256, 256};
    check_embedding_gradient(model, input, 'a', repeated);
    matrix_free(input);
    model_free(model);
    free(data.token_ids);
}

static int matrix_matches_batch_update(const matrix *before, const matrix *after,
                                      const float *gradient_sum, int batch_size,
                                      float learning_rate)
{
    size_t n = (size_t)before->rows * (size_t)before->cols;
    for (size_t i = 0; i < n; i++)
    {
        float expected = before->data[i] - learning_rate * gradient_sum[i] / batch_size;
        float tolerance = 1e-5f * (1.0f + fabsf(expected));
        if (fabsf(after->data[i] - expected) > tolerance)
            return 0;
    }
    return 1;
}

static void add_gradient_to_sum(float *sum, const matrix *gradient)
{
    size_t n = (size_t)gradient->rows * (size_t)gradient->cols;
    for (size_t i = 0; i < n; i++)
        sum[i] += gradient->data[i];
}

static void test_batch_gradients_for_size(int batch_size)
{
    const int V = 3;
    const int C = 2;
    const int H = 4;
    const float learning_rate = 0.03f;
    int ids[2];
    int target;
    matrix *input;
    float *sum_dE, *sum_dw1, *sum_dw2;
    matrix before_E, before_w1, before_w2;
    Model *model;

    srand(17);
    model = model_create(V, C, H);
    matrix_fill(&model->b1, 0.5f);
    input = matrix_create(1, C * model->E.cols);

    size_t nE = (size_t)model->E.rows * (size_t)model->E.cols;
    size_t nw1 = (size_t)model->w1.rows * (size_t)model->w1.cols;
    size_t nw2 = (size_t)model->w2.rows * (size_t)model->w2.cols;
    sum_dE = calloc(nE, sizeof *sum_dE);
    sum_dw1 = calloc(nw1, sizeof *sum_dw1);
    sum_dw2 = calloc(nw2, sizeof *sum_dw2);
    before_E.rows = model->E.rows;
    before_E.cols = model->E.cols;
    before_E.data = calloc(nE, sizeof *before_E.data);
    before_w1.rows = model->w1.rows;
    before_w1.cols = model->w1.cols;
    before_w1.data = calloc(nw1, sizeof *before_w1.data);
    before_w2.rows = model->w2.rows;
    before_w2.cols = model->w2.cols;
    before_w2.data = calloc(nw2, sizeof *before_w2.data);
    matrix_copy(&before_E, &model->E);
    matrix_copy(&before_w1, &model->w1);
    matrix_copy(&before_w2, &model->w2);

    /* First pass: sum independent single-window gradients as the reference. */
    for (int b = 0; b < batch_size; b++)
    {
        ids[0] = b % V;
        ids[1] = (b + 1) % V;
        target = (b + 2) % V;
        for (int t = 0; t < C; t++)
            for (int k = 0; k < model->E.cols; k++)
                input->data[t * model->E.cols + k] =
                    model->E.data[ids[t] * model->E.cols + k];

        model_forward_loss(model, input, target);
        model_step(model, 0.0f, target, ids);
        add_gradient_to_sum(sum_dE, &model->dE);
        add_gradient_to_sum(sum_dw1, &model->dw1);
        add_gradient_to_sum(sum_dw2, &model->dw2);
    }

    /* Second pass: the batch path must accumulate the same windows. */
    matrix_fill(&model->dE, 0.0f);
    matrix_fill(&model->dw1, 0.0f);
    matrix_fill(&model->db1, 0.0f);
    matrix_fill(&model->dw2, 0.0f);
    matrix_fill(&model->db2, 0.0f);
    for (int b = 0; b < batch_size; b++)
    {
        ids[0] = b % V;
        ids[1] = (b + 1) % V;
        target = (b + 2) % V;
        for (int t = 0; t < C; t++)
            for (int k = 0; k < model->E.cols; k++)
                input->data[t * model->E.cols + k] =
                    model->E.data[ids[t] * model->E.cols + k];

        model_forward_loss(model, input, target);
        model_compute_step(model, target, ids);
    }

    model_compute_descent(model, learning_rate, batch_size);
    char name[96];
    snprintf(name, sizeof name, "batch B=%d averages E gradients", batch_size);
    check(matrix_matches_batch_update(&before_E, &model->E, sum_dE,
                                      batch_size, learning_rate), name);
    snprintf(name, sizeof name, "batch B=%d averages W1 gradients", batch_size);
    check(matrix_matches_batch_update(&before_w1, &model->w1, sum_dw1,
                                      batch_size, learning_rate), name);
    snprintf(name, sizeof name, "batch B=%d averages W2 gradients", batch_size);
    check(matrix_matches_batch_update(&before_w2, &model->w2, sum_dw2,
                                      batch_size, learning_rate), name);

    free(sum_dE);
    free(sum_dw1);
    free(sum_dw2);
    free(before_E.data);
    free(before_w1.data);
    free(before_w2.data);
    matrix_free(input);
    model_free(model);
}

static void test_batch_gradients(void)
{
    const int batch_sizes[] = {1, 2, 4, 16};
    for (size_t i = 0; i < sizeof batch_sizes / sizeof batch_sizes[0]; i++)
        test_batch_gradients_for_size(batch_sizes[i]);
}

static void test_adam_update(void)
{
    Model *model = model_create(3, 2, 4);
    model->optimizer = OPTIMIZER_ADAM;
    model->adam_step = 0;
    const size_t index = 0;
    const float initial = model->E.data[index];
    matrix_fill(&model->dE, 0.0f);
    model->dE.data[index] = 2.0f;

    model_compute_descent(model, 0.001f, 1);

    check(model->adam_step == 1, "Adam step counter starts at one after first update");
    check(fabsf(model->mE.data[index] - 0.2f) < 1e-6f,
          "Adam first moment uses the expected beta1 update");
    check(fabsf(model->vE.data[index] - 0.004f) < 1e-6f,
          "Adam second moment uses the expected beta2 update");
    check(fabsf(model->E.data[index] - (initial - 0.001f)) < 1e-6f,
          "Adam bias-corrected first update has the expected size");
    model_free(model);
}

static void test_model_eval_loss_is_read_only(void)
{
    int tokens[] = {97, 98, 99, 100, 101};
    corpus data = {.token_ids = tokens, .token_count = sizeof tokens / sizeof tokens[0]};
    Model *model = model_create(BPE_BASE_VOCAB_SIZE, 2, 4);
    model->optimizer = OPTIMIZER_ADAM;
    model->adam_step = 23;

    matrix *parameters[] = {
        &model->E, &model->w1, &model->b1, &model->w2, &model->b2,
        &model->attention1.Wq, &model->attention1.Wk, &model->attention1.Wv,
        &model->attention1.Wo, &model->attention1.bq, &model->attention1.bk,
        &model->attention1.bv, &model->attention1.bo, &model->attention1.norm_scale,
        &model->attention1.norm_bias, &model->attention2.Wq, &model->attention2.Wk,
        &model->attention2.Wv, &model->attention2.Wo, &model->attention2.bq,
        &model->attention2.bk, &model->attention2.bv, &model->attention2.bo,
        &model->attention2.norm_scale, &model->attention2.norm_bias
    };
    float *snapshots[sizeof parameters / sizeof parameters[0]] = {0};
    int snapshots_ok = 1;
    for (size_t i = 0; i < sizeof parameters / sizeof parameters[0]; i++)
    {
        size_t count = (size_t)parameters[i]->rows * (size_t)parameters[i]->cols;
        snapshots[i] = malloc(count * sizeof *snapshots[i]);
        if (snapshots[i] == NULL)
        {
            snapshots_ok = 0;
            break;
        }
        memcpy(snapshots[i], parameters[i]->data, count * sizeof *snapshots[i]);
    }

    double first_loss = 0.0;
    double second_loss = 0.0;
    size_t first_count = 0;
    size_t second_count = 0;
    int first_ok = model_eval_loss(model, &data, 0, &first_loss, &first_count);
    int second_ok = model_eval_loss(model, &data, 0, &second_loss, &second_count);
    check(first_ok && second_ok && first_count == 3 && second_count == 3,
          "model_eval_loss evaluates all context windows");
    check(first_ok && second_ok && first_loss == second_loss,
          "repeated model_eval_loss calls return the same mean loss");

    int parameters_unchanged = snapshots_ok;
    for (size_t i = 0; i < sizeof parameters / sizeof parameters[0]; i++)
    {
        size_t count = (size_t)parameters[i]->rows * (size_t)parameters[i]->cols;
        if (snapshots[i] == NULL ||
            memcmp(snapshots[i], parameters[i]->data, count * sizeof *snapshots[i]) != 0)
            parameters_unchanged = 0;
        free(snapshots[i]);
    }
    check(parameters_unchanged && model->adam_step == 23,
          "model_eval_loss leaves all weights and the Adam counter unchanged");

    size_t limited_count = 0;
    double limited_loss = 0.0;
    check(model_eval_loss(model, &data, 2, &limited_loss, &limited_count) &&
          limited_count == 2 && isfinite(limited_loss),
          "model_eval_loss can select a fixed number of windows");
    model_free(model);
}

static void test_context_64_adam_batch(void)
{
    int tokens[128];
    for (size_t i = 0; i < sizeof tokens / sizeof tokens[0]; i++)
        tokens[i] = (i % 2 == 0) ? 'a' : 'b';
    corpus data = {.token_ids = tokens, .token_count = sizeof tokens / sizeof tokens[0]};

    Model *model = model_create(BPE_BASE_VOCAB_SIZE, 64, 4);
    model->optimizer = OPTIMIZER_ADAM;
    double training_loss = 0.0;
    check(model_train_steps(model, &data, 1, 0.001f, 1, 2, &training_loss),
          "BPE model trains with context 64");
    check(isfinite(training_loss) && training_loss > 0.0,
          "training reports a finite mean loss over its target tokens");

    int finite_parameters = 1;
    for (int b = 0; b < 2; b++)
    {
        attention_head *head = b == 0 ? &model->attention1 : &model->attention2;
        for (size_t i = 0; i < (size_t)head->output.rows * head->output.cols; i++)
            if (!isfinite(head->output.data[i]))
                finite_parameters = 0;
    }
    check(model->context == 64 && model->attention1.C == 64 &&
          model->attention2.C == 64, "both attention blocks accept context 64");
    check(model->adam_step == 1, "context-64 batch performs one Adam update");
    check(finite_parameters, "context-64 forward and backward stay finite");

    model_free(model);
}

static const char *shakespeare_path(void)
{
    static const char *candidates[] = {
        "data/tinyshakespeare.txt",
        "../data/tinyshakespeare.txt",
    };
    for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; i++)
    {
        FILE *fp = fopen(candidates[i], "rb");
        if (fp != NULL)
        {
            fclose(fp);
            return candidates[i];
        }
    }
    return NULL;
}

static void test_shakespeare_forward(void)
{
    const char *path = shakespeare_path();
    check(path != NULL, "tinyshakespeare.txt is reachable");
    if (path == NULL)
    {
        return;
    }

    corpus corpus;
    memset(&corpus, 0, sizeof corpus);
    corpus_load((char *)path, &corpus);
    check(corpus.text != NULL, "shakespeare text loads");
    if (corpus.text == NULL)
    {
        return;
    }
    int trained = bpe_train(&corpus);
    check(trained && corpus.bpe.merge_count == BPE_MAX_MERGES && corpus.token_count == 568210,
          "Shakespeare BPE produces 568210 tokens and 512 IDs");
    if (!trained)
    {
        free(corpus.text);
        return;
    }

    const int context = 8;
    const int hidden = 16;
    srand(1);
    Model *model = model_create(BPE_BASE_VOCAB_SIZE + corpus.bpe.merge_count, context, hidden);
    matrix *input = matrix_create(context, model->E.cols);
    int input_ids[8];
    int target = -1;
    int losses_ok = 1;
    for (int n = 0; n < 3; n++)
    {
        if (!corpus_sample_tokens(&corpus, context, input_ids, &target))
        {
            losses_ok = 0;
            break;
        }
        model_embed_window(model, input_ids, input);
        float loss = model_forward_loss(model, input, target);
        float sum = prob_sum(model);
        printf("shakespeare sample %d loss %.6f sum %.6f\n", n, loss, sum);
        if (!isfinite(loss) || loss < 2.0f || loss > 8.0f || fabsf(sum - 1.0f) > 1e-4f)
        {
            losses_ok = 0;
        }
    }
    check(losses_ok, "shakespeare losses stay near ln(V) and probabilities sum to 1");

    matrix_free(input);
    model_free(model);
    free(corpus.token_ids);
    free(corpus.text);
}

static void check_checkpoint_rejected(const char *path, const char *description)
{
    Model *rejected = NULL;
    corpus data = {0};
    model_load(path, &rejected, &data);
    check(rejected == NULL, description);
    model_free(rejected);
}

static int overwrite_checkpoint(const char *path, long offset, int origin,
                                 const void *bytes, size_t length)
{
    FILE *file = fopen(path, "r+b");
    if (file == NULL)
        return 0;
    int ok = fseek(file, offset, origin) == 0 && fwrite(bytes, 1, length, file) == length;
    return fclose(file) == 0 && ok;
}

static void test_invalid_checkpoints(const Model *model, const corpus *data, const char *path)
{
    int32_t invalid_ref = BPE_BASE_VOCAB_SIZE;
    if (overwrite_checkpoint(path, 4 + 3 * sizeof(int32_t), SEEK_SET,
                              &invalid_ref, sizeof invalid_ref))
        check_checkpoint_rejected(path, "SLM5 rejects a merge referencing its own ID");
    else
        check(0, "write invalid SLM5 merge fixture");

    float nonfinite = NAN;
    if (model_save(model, data, path) &&
        overwrite_checkpoint(path, -(long)sizeof nonfinite, SEEK_END, &nonfinite, sizeof nonfinite))
        check_checkpoint_rejected(path, "SLM5 rejects nonfinite weights");
    else
        check(0, "write nonfinite SLM5 checkpoint fixture");

    int32_t invalid_context = INT32_MAX;
    if (overwrite_checkpoint(path, 4 + sizeof(int32_t), SEEK_SET,
                              &invalid_context, sizeof invalid_context))
        check_checkpoint_rejected(path, "SLM5 rejects overflowing context dimensions");
    else
        check(0, "write invalid SLM5 dimension fixture");

    FILE *file = fopen(path, "wb");
    if (file != NULL)
    {
        int32_t dims[] = {model->vocab_size, model->context, model->hidden};
        int ok = fwrite("SLM5", 1, 4, file) == 4 && fwrite(dims, sizeof *dims, 3, file) == 3;
        if (fclose(file) == 0 && ok)
            check_checkpoint_rejected(path, "SLM5 rejects a truncated checkpoint");
        else
            check(0, "write truncated SLM5 fixture");
    }
    else
        check(0, "open truncated SLM5 fixture");

    if (overwrite_checkpoint(path, 0, SEEK_SET, "SLM4", 4))
        check_checkpoint_rejected(path, "SLM4 is rejected and requires BPE retraining");
    else
        check(0, "write SLM4 fixture");
}

static void test_hello_overfit(void)
{
    char line[] = "Hello, hello\n";
    char text[13 * 8 + 1];
    text[0] = '\0';
    for (int i = 0; i < 8; i++)
    {
        strcat(text, line);
    }

    /* Learn rules on one line so BPE does not merge multiple training lines into one ID. */
    corpus hello = {.text = line, .length = sizeof line - 1};
    int prepared = bpe_train(&hello);
    free(hello.token_ids);
    hello.token_ids = NULL;
    if (prepared)
        prepared = bpe_encode(&hello.bpe, (const unsigned char *)text, strlen(text),
                              &hello.token_ids, &hello.token_count);
    check(prepared, "Hello corpus has a BPE tokenizer and training tokens");
    if (!prepared)
        return;

    srand(1);
    const int context = 6;
    Model *model = model_create(BPE_BASE_VOCAB_SIZE + hello.bpe.merge_count, context, 32);
    check(model_train_steps(model, &hello, 4000, 0.1f, 1000, 1, NULL), "Hello trains on BPE windows");

    float mean = 0.0f;
    int input_ids[6];
    int target = 0;
    matrix *input = matrix_create(context, model->E.cols);
    for (int n = 0; n < 20; n++)
    {
        if (!corpus_sample_tokens(&hello, context, input_ids, &target))
        {
            mean = INFINITY;
            break;
        }
        model_embed_window(model, input_ids, input);
        mean += model_forward_loss(model, input, target);
    }
    mean /= 20.0f;
    printf("hello mean loss %.6f\n", mean);
    check(mean < 0.05f, "Hello, hello loss is near zero");

    const char *saved = "test_hello_slm5.bin";
    int saved_ok = model_save(model, &hello, saved);
    check(saved_ok, "hello model is saved as SLM5");
    Model *loaded = NULL;
    corpus loaded_corpus = {0};
    if (saved_ok)
    {
        model_load(saved, &loaded, &loaded_corpus);
        check(loaded != NULL, "saved SLM5 hello model loads");
    }
    if (loaded != NULL)
    {
        int *loaded_ids;
        size_t loaded_count;
        int encoded = bpe_encode(&loaded_corpus.bpe, (const unsigned char *)text, strlen(text),
                                 &loaded_ids, &loaded_count);
        check(encoded && loaded_count == hello.token_count &&
              memcmp(loaded_ids, hello.token_ids, loaded_count * sizeof *loaded_ids) == 0,
              "SLM5 preserves BPE encoding");
        free(loaded_ids);

        if (corpus_token_window_at(&hello, context, 0, input_ids, &target))
        {
            model_embed_window(model, input_ids, input);
            model_forward(model, input);
            model_embed_window(loaded, input_ids, input);
            model_forward(loaded, input);
            check(memcmp(loaded->probs.data, model->probs.data,
                         (size_t)model->vocab_size * sizeof(float)) == 0,
                  "SLM5 preserves next-token probabilities");
        }
        else
            check(0, "Hello has a window for comparing SLM5 predictions");
    }
    if (saved_ok)
    {
        test_invalid_checkpoints(model, &hello, saved);
        remove(saved);
    }

    matrix_free(input);
    model_free(model);
    model_free(loaded);
    free(hello.token_ids);
}

int main(void)
{
    test_create_and_forward();
    test_gradients();
    test_repeated_bpe_gradient();
    test_batch_gradients();
    test_model_eval_loss_is_read_only();
    test_adam_update();
    test_context_64_adam_batch();
    test_shakespeare_forward();
    test_hello_overfit();

    printf("%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
