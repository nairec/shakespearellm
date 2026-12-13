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

static size_t greedy_continuation(Model *model, const corpus *data, const char *prompt,
                                  unsigned char *bytes, size_t capacity)
{
    int *prompt_ids = NULL;
    size_t prompt_count = 0;
    if (!bpe_encode(&data->bpe, (const unsigned char *)prompt, strlen(prompt),
                    &prompt_ids, &prompt_count))
        return 0;

    size_t context = (size_t)model->context;
    int ids[context];
    size_t copy = prompt_count < context ? prompt_count : context;
    size_t pad = context - copy;
    for (size_t i = 0; i < pad; i++)
        ids[i] = ' ';
    if (copy > 0)
        memcpy(ids + pad, prompt_ids + prompt_count - copy, copy * sizeof *ids);
    free(prompt_ids);

    matrix *input = matrix_create(model->context, model->E.cols);
    model_embed_window(model, ids, input);
    const float *probabilities;
    if (model->architecture != MODEL_ARCH_LEGACY_FLAT)
    {
        model_forward_positions(model, input);
        probabilities = model->position_probs.data +
            (context - 1) * (size_t)model->vocab_size;
    }
    else
    {
        model_forward(model, input);
        probabilities = model->probs.data;
    }

    int best = 0;
    for (int id = 1; id < model->vocab_size; id++)
        if (probabilities[id] > probabilities[best])
            best = id;
    size_t length = bpe_decode_token(&data->bpe, best, bytes, capacity);
    matrix_free(input);
    return length;
}

static size_t capture_greedy_generation(Model *model, const corpus *data,
                                        const char *prompt, int n_tokens,
                                        unsigned char *bytes, size_t capacity)
{
    const char *capture_path = "test_generate_output.tmp";
    FILE *capture = fopen(capture_path, "w+b");
    if (capture == NULL)
        return 0;
    generate_to_stream(model, data, prompt, n_tokens, 1.0f, 1, capture);
    fflush(capture);
    rewind(capture);
    size_t length = fread(bytes, 1, capacity, capture);
    fclose(capture);
    remove(capture_path);
    return length;
}

static size_t expected_greedy_sequence(Model *model, const corpus *data,
                                      const char *prompt, int n_tokens,
                                      unsigned char *bytes, size_t capacity)
{
    int *prompt_ids = NULL;
    size_t prompt_count = 0;
    if (!bpe_encode(&data->bpe, (const unsigned char *)prompt, strlen(prompt),
                    &prompt_ids, &prompt_count))
        return 0;

    size_t context = (size_t)model->context;
    int ids[context];
    size_t copy = prompt_count < context ? prompt_count : context;
    size_t pad = context - copy;
    for (size_t i = 0; i < pad; i++)
        ids[i] = ' ';
    if (copy > 0)
        memcpy(ids + pad, prompt_ids + prompt_count - copy, copy * sizeof *ids);
    free(prompt_ids);

    matrix *input = matrix_create(model->context, model->E.cols);
    size_t output_length = 0;
    for (int step = 0; step < n_tokens; step++)
    {
        model_embed_window(model, ids, input);
        const float *probabilities;
        if (model->architecture != MODEL_ARCH_LEGACY_FLAT)
        {
            model_forward_positions(model, input);
            probabilities = model->position_probs.data +
                (context - 1) * (size_t)model->vocab_size;
        }
        else
        {
            model_forward(model, input);
            probabilities = model->probs.data;
        }
        int best = 0;
        for (int id = 1; id < model->vocab_size; id++)
            if (probabilities[id] > probabilities[best])
                best = id;

        unsigned char token[BPE_MAX_TOKEN_BYTES];
        size_t length = bpe_decode_token(&data->bpe, best, token, sizeof token);
        if (length == 0 || length > capacity - output_length)
        {
            output_length = 0;
            break;
        }
        memcpy(bytes + output_length, token, length);
        output_length += length;
        memmove(ids, ids + 1, (context - 1) * sizeof *ids);
        ids[context - 1] = best;
    }
    matrix_free(input);
    return output_length;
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

static void test_position_forward_is_causal(void)
{
    Model *model = model_create(5, 4, 4);
    matrix *sequence = matrix_create(4, model->E.cols);
    for (int i = 0; i < sequence->rows * sequence->cols; i++)
        sequence->data[i] = (float)(i + 1) * 0.01f;
    model_forward_positions(model, sequence);
    float earlier[3 * 5];
    memcpy(earlier, model->position_logits.data, sizeof earlier);

    for (int d = 0; d < sequence->cols; d++)
        sequence->data[3 * sequence->cols + d] += 10.0f;
    model_forward_positions(model, sequence);
    check(memcmp(earlier, model->position_logits.data, sizeof earlier) == 0,
          "future tokens do not change logits at earlier positions");

    int targets[] = {1, 2, 3, 4};
    float losses[4];
    check(model_position_losses(model, targets, losses) &&
          isfinite(losses[0]) && isfinite(losses[3]),
          "position-wise cross-entropy returns one finite loss per target");
    for (int v = 0; v < model->vocab_size; v++)
        model->position_logits.data[v] = 0.0f;
    model->position_logits.data[targets[0]] = -1000.0f;
    model->position_probs.data[targets[0]] = 0.0f;
    check(model_position_losses(model, targets, losses) &&
          isfinite(losses[0]) && fabsf(losses[0] - (1000.0f + logf(4.0f))) < 1e-3f,
          "position-wise loss stays finite when softmax probability underflows to zero");
    matrix_free(sequence);
    model_free(model);
}

static void test_position_embeddings_are_added_by_window_index(void)
{
    const int ids[] = {2, 1, 2, 4};
    Model *model = model_create(5, 4, 4);
    matrix *input = matrix_create(4, model->E.cols);
    matrix *baseline = matrix_create(4, model->E.cols);

    model_embed_window(model, ids, baseline);
    model_enable_position_embeddings(model);
    matrix_fill(&model->position_embeddings, 0.0f);
    model_embed_window(model, ids, input);
    check(memcmp(baseline->data, input->data,
                 4 * (size_t)model->E.cols * sizeof(float)) == 0,
          "zero position embeddings reproduce SLM6 token embeddings");

    for (int d = 0; d < model->E.cols; d++)
    {
        model->position_embeddings.data[d] = (float)(d + 1) * 0.1f;
        model->position_embeddings.data[2 * model->E.cols + d] =
            (float)(d + 1) * -0.2f;
    }
    model_embed_window(model, ids, input);
    for (int d = 0; d < model->E.cols; d++)
    {
        float at_first = model->E.data[2 * model->E.cols + d] +
                         model->position_embeddings.data[d];
        float at_third = model->E.data[2 * model->E.cols + d] +
                         model->position_embeddings.data[2 * model->E.cols + d];
        check(fabsf(input->data[d] - at_first) < 1e-6f &&
              fabsf(input->data[2 * model->E.cols + d] - at_third) < 1e-6f,
              "repeated token receives the position vector for each window index");
    }

    for (int i = 0; i < 4 * model->E.cols; i++)
        input->data[i] = (float)(i + 1) * 0.01f;
    model_forward_positions(model, input);
    float earlier[3 * 5];
    memcpy(earlier, model->position_logits.data, sizeof earlier);
    for (int d = 0; d < input->cols; d++)
        input->data[3 * input->cols + d] += 10.0f;
    model_forward_positions(model, input);
    check(memcmp(earlier, model->position_logits.data, sizeof earlier) == 0,
          "SLM7 future inputs do not change logits at earlier positions");

    matrix_free(input);
    matrix_free(baseline);
    model_free(model);
}

static void test_position_embedding_training(void)
{
    int tokens[] = {'a', 'a', 'b'};
    corpus data = {.token_ids = tokens, .token_count = 3};
    Model *model = model_create(BPE_BASE_VOCAB_SIZE, 2, 4);
    model_enable_position_embeddings(model);
    matrix *input = matrix_create(2, model->E.cols);
    int input_ids[] = {'a', 'a'};
    int target_ids[] = {'a', 'b'};
    float losses[2];
    const float epsilon = 1e-2f;
    const size_t checked = 0;
    float second_position_before = model->position_embeddings.data[model->E.cols];
    float token_embedding_before = model->E.data[(size_t)'a' * model->E.cols];

    model_embed_window(model, input_ids, input);
    model_forward_positions(model, input);
    int loss_ok = model_position_losses(model, target_ids, losses);
    double expected_mean = loss_ok ? ((double)losses[0] + losses[1]) / 2.0 : INFINITY;
    float before = model->position_embeddings.data[checked];
    size_t repeated_token_parameter = (size_t)'a' * model->E.cols;
    float token_before = model->E.data[repeated_token_parameter];
    model->position_embeddings.data[checked] = before + epsilon;
    model_embed_window(model, input_ids, input);
    model_forward_positions(model, input);
    model_position_losses(model, target_ids, losses);
    double plus = ((double)losses[0] + losses[1]) / 2.0;
    model->position_embeddings.data[checked] = before - epsilon;
    model_embed_window(model, input_ids, input);
    model_forward_positions(model, input);
    model_position_losses(model, target_ids, losses);
    double minus = ((double)losses[0] + losses[1]) / 2.0;
    model->position_embeddings.data[checked] = before;
    double numeric_gradient = (plus - minus) / (2.0 * epsilon);

    model->E.data[repeated_token_parameter] = token_before + epsilon;
    model_embed_window(model, input_ids, input);
    model_forward_positions(model, input);
    model_position_losses(model, target_ids, losses);
    plus = ((double)losses[0] + losses[1]) / 2.0;
    model->E.data[repeated_token_parameter] = token_before - epsilon;
    model_embed_window(model, input_ids, input);
    model_forward_positions(model, input);
    model_position_losses(model, target_ids, losses);
    minus = ((double)losses[0] + losses[1]) / 2.0;
    model->E.data[repeated_token_parameter] = token_before;
    double numeric_token_gradient = (plus - minus) / (2.0 * epsilon);

    double training_mean = 0.0;
    int trained = model_train_steps(model, &data, 1, 0.01f, 1, 1, &training_mean);
    double update_gradient = (before - model->position_embeddings.data[checked]) / 0.01;
    check(trained && fabs(training_mean - expected_mean) < 1e-5,
          "SLM7 training loss averages all shifted targets");
    check(trained && fabs(numeric_gradient) > 1e-5 &&
          fabs(update_gradient - numeric_gradient) < 1e-2 * fabs(numeric_gradient),
          "SLM7 position embedding gradient matches finite differences");
    double token_update_gradient =
        (token_before - model->E.data[repeated_token_parameter]) / 0.01;
    check(trained && fabs(numeric_token_gradient) > 1e-5 &&
          fabs(token_update_gradient - numeric_token_gradient) <
              1e-2 * fabs(numeric_token_gradient),
          "repeated token gradients sum in the shared token embedding row");
    check(trained && model->position_embeddings.data[0] != before &&
          model->position_embeddings.data[model->E.cols] != second_position_before &&
          model->E.data[(size_t)'a' * model->E.cols] != token_embedding_before,
          "repeated token training updates position rows and sums token gradients by ID");

    matrix_free(input);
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
        &model->E, &model->position_w, &model->position_b,
        &model->w1, &model->b1, &model->w2, &model->b2,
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

    double expected_last = 0.0;
    double expected_all = 0.0;
    matrix *input = matrix_create(2, model->E.cols);
    for (size_t start = 0; start <= 2; start += 2)
    {
        model_embed_window(model, tokens + start, input);
        model_forward_positions(model, input);
        double first = -log(model->position_probs.data[tokens[start + 1]]);
        double last = -log(model->position_probs.data[model->vocab_size + tokens[start + 2]]);
        expected_last += last / 2.0;
        expected_all += (first + last) / 4.0;
    }
    ModelEvalLoss result;
    check(model_eval_losses(model, &data, 2, &result) && result.windows == 2 &&
          fabs(result.last_position_loss - expected_last) < 1e-6 &&
          fabs(result.all_positions_loss - expected_all) < 1e-6,
          "validation reports last-position and all-position loss on the same sampled windows");
    matrix_free(input);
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

static void test_position_training(void)
{
    int tokens[] = {'a', 'b', 'a', 'b', 'a', 'b', 'a', 'b'};
    corpus data = {.token_ids = tokens, .token_count = sizeof tokens / sizeof tokens[0]};
    Model *model = model_create(BPE_BASE_VOCAB_SIZE, 2, 4);

    int input_ids[2];
    int target_ids[2];
    float losses[2];
    matrix *input = matrix_create(2, model->E.cols);
    srand(37);
    int sampled = corpus_sample_token_sequences(&data, 2, input_ids, target_ids);
    int loss_ok = 0;
    if (sampled)
    {
        model_embed_window(model, input_ids, input);
        model_forward_positions(model, input);
        loss_ok = model_position_losses(model, target_ids, losses);
    }
    double expected_mean = loss_ok ? ((double)losses[0] + losses[1]) / 2.0 : INFINITY;
    const size_t checked_weight = 0;
    const float epsilon = 1e-2f;
    float projection_before = model->position_w.data[0];
    float embedding_before = model->E.data[(size_t)'a' * model->E.cols];
    model->position_w.data[checked_weight] = projection_before + epsilon;
    model_forward_positions(model, input);
    model_position_losses(model, target_ids, losses);
    double plus_loss = ((double)losses[0] + losses[1]) / 2.0;
    model->position_w.data[checked_weight] = projection_before - epsilon;
    model_forward_positions(model, input);
    model_position_losses(model, target_ids, losses);
    double minus_loss = ((double)losses[0] + losses[1]) / 2.0;
    model->position_w.data[checked_weight] = projection_before;
    double numeric_gradient = (plus_loss - minus_loss) / (2.0 * epsilon);

    double training_mean = 0.0;
    srand(37);
    int trained = model_train_steps(model, &data, 1, 0.01f, 1, 1, &training_mean);
    check(trained && fabs(training_mean - expected_mean) < 1e-5,
          "one-window training loss averages all shifted target positions");
    double update_gradient = (projection_before - model->position_w.data[checked_weight]) / 0.01;
    check(trained && fabs(numeric_gradient) > 1e-5 &&
          fabs(update_gradient - numeric_gradient) < 1e-2 * fabs(numeric_gradient),
          "shared-projection gradient matches finite differences across positions");
    check(trained && model->position_w.data[0] != projection_before &&
          model->E.data[(size_t)'a' * model->E.cols] != embedding_before,
          "all-position gradients update the shared projection and token embeddings");

    model->optimizer = OPTIMIZER_ADAM;
    double initial_eval = 0.0;
    double final_eval = 0.0;
    size_t windows = 0;
    model_eval_loss(model, &data, 0, &initial_eval, &windows);
    check(model_train_steps(model, &data, 1000, 0.02f, 1000, 4, NULL),
          "training accepts a repeated alternating sequence");
    check(model_eval_loss(model, &data, 0, &final_eval, &windows) &&
          isfinite(initial_eval) && final_eval < initial_eval * 0.5,
          "training learns the repeated alternating sequence at every position");

    matrix_free(input);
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
        check_checkpoint_rejected(path, "SLM6 rejects a merge referencing its own ID");
    else
        check(0, "write invalid SLM6 merge fixture");

    float nonfinite = NAN;
    if (model_save(model, data, path) &&
        overwrite_checkpoint(path, -(long)sizeof nonfinite, SEEK_END, &nonfinite, sizeof nonfinite))
        check_checkpoint_rejected(path, "SLM6 rejects nonfinite weights");
    else
        check(0, "write nonfinite SLM6 checkpoint fixture");

    int32_t invalid_context = INT32_MAX;
    if (overwrite_checkpoint(path, 4 + sizeof(int32_t), SEEK_SET,
                              &invalid_context, sizeof invalid_context))
        check_checkpoint_rejected(path, "SLM6 rejects overflowing context dimensions");
    else
        check(0, "write invalid SLM6 dimension fixture");

    FILE *file = fopen(path, "wb");
    if (file != NULL)
    {
        int32_t dims[] = {model->vocab_size, model->context, model->hidden};
        int ok = fwrite("SLM6", 1, 4, file) == 4 && fwrite(dims, sizeof *dims, 3, file) == 3;
        if (fclose(file) == 0 && ok)
            check_checkpoint_rejected(path, "SLM6 rejects a truncated checkpoint");
        else
            check(0, "write truncated SLM6 fixture");
    }
    else
        check(0, "open truncated SLM6 fixture");

    if (overwrite_checkpoint(path, 0, SEEK_SET, "SLM4", 4))
        check_checkpoint_rejected(path, "SLM4 is rejected and requires BPE retraining");
    else
        check(0, "write SLM4 fixture");
}

static double feed_forward_objective(FeedForward *block, matrix *input, matrix *dy)
{
    feed_forward_run(block, input);
    double loss = 0.0;
    for (int i = 0; i < input->rows * input->cols; i++)
        loss += (double)block->output->data[i] * dy->data[i];
    return loss;
}

static void test_feed_forward(void)
{
    FeedForward block;
    feed_forward_init(&block, 2, 1);
    for (int i = 0; i < FF_PARAMETER_COUNT; i++)
        matrix_fill(block.parameters[i].value, 0.0f);
    block.parameters[FF_W1].value->data[0] = 2.0f;
    block.parameters[FF_B1].value->data[0] = 1.0f;
    block.parameters[FF_W2].value->data[0] = 3.0f;
    block.parameters[FF_B2].value->data[0] = 0.5f;
    float x[] = {2.0f, -2.0f};
    float dy_data[] = {0.5f, -0.75f};
    float dx_data[2];
    matrix input = {2, 1, x};
    matrix dy = {2, 1, dy_data};
    matrix dx = {2, 1, dx_data};

    feed_forward_run(&block, &input);
    check(block.output->data[0] == 17.5f && block.output->data[1] == -1.5f,
          "feed-forward applies ReLU and adds the residual to each row");
    x[1] = 10.0f;
    feed_forward_run(&block, &input);
    check(block.output->data[0] == 17.5f, "feed-forward rows are independent");
    x[1] = -2.0f;
    feed_forward_run(&block, &input);
    feed_forward_zero_gradients(&block);
    feed_forward_backward(&block, &input, &dy, &dx);

    const float epsilon = 1e-3f;
    int matches = 1;
    for (int i = 0; i < FF_PARAMETER_COUNT + input.rows; i++)
    {
        float *value = i < FF_PARAMETER_COUNT ? block.parameters[i].value->data
                                             : &x[i - FF_PARAMETER_COUNT];
        float analytic = i < FF_PARAMETER_COUNT ? block.parameters[i].gradient->data[0]
                                               : dx_data[i - FF_PARAMETER_COUNT];
        float original = *value;
        *value = original + epsilon;
        double plus = feed_forward_objective(&block, &input, &dy);
        *value = original - epsilon;
        double minus = feed_forward_objective(&block, &input, &dy);
        *value = original;
        matches &= fabs((plus - minus) / (2 * epsilon) - analytic) < 0.002;
    }
    check(matches, "feed-forward weights, biases and input gradients match finite differences");
    feed_forward_free(&block);
}

static double slm8_loss_with_parameter(Model *model, matrix *input, corpus *data,
                                       float *parameter, float value)
{
    *parameter = value;
    int ids[] = {data->token_ids[0], data->token_ids[1]};
    model_embed_window(model, ids, input);
    model_forward_positions(model, input);
    float losses[2];
    if (!model_position_losses(model, data->token_ids + 1, losses))
        return NAN;
    return ((double)losses[0] + losses[1]) / 2.0;
}

static void test_feed_forward_model(int width, int multi_head)
{
    int tokens[] = {'a', 'b', 'c'};
    corpus data = {.token_ids = tokens, .token_count = 3};
    srand(173);
    Model *model = model_create_with_width(BPE_BASE_VOCAB_SIZE, 2, 1, width);
    model_enable_position_embeddings(model);
    matrix *input = matrix_create(2, model->E.cols);
    model_embed_window(model, tokens, input);
    model_forward_positions(model, input);
    float slm7_logits[2 * BPE_BASE_VOCAB_SIZE];
    memcpy(slm7_logits, model->position_logits.data, sizeof slm7_logits);

    model_enable_feed_forward(model);
    FeedForward *blocks[] = {&model->feed_forward1, &model->feed_forward2};
    check(model->E.cols == width && model->position_embeddings.cols == width &&
          model->attention1.Wq.cols == width && model->attention2.Wq.cols == width &&
          model->position_w.rows == width &&
          blocks[0]->hidden->cols == FF_EXPANSION * width &&
          blocks[1]->hidden->cols == FF_EXPANSION * width,
          "SLM8 propagates the embedding width through both blocks and the projection");
    for (int b = 0; b < 2; b++)
    {
        matrix *w2 = blocks[b]->parameters[FF_W2].value;
        matrix_fill(w2, 0.0f);
    }
    model_forward_positions(model, input);
    check(memcmp(slm7_logits, model->position_logits.data, sizeof slm7_logits) == 0,
          "SLM8 reproduces SLM7 logits with both feed-forward branches zeroed");

    for (int b = 0; b < 2; b++)
        matrix_rand_uniform(blocks[b]->parameters[FF_W2].value, -0.1f, 0.1f);
    model_forward_positions(model, input);
    if (multi_head)
    {
        float single_head_logits[2 * BPE_BASE_VOCAB_SIZE];
        memcpy(single_head_logits, model->position_logits.data, sizeof single_head_logits);
        model_enable_multi_head(model, multi_head);
        model_forward_positions(model, input);
        int heads = multi_head == MODEL_SLM9_BLOCKS ? MODEL_SLM9_HEADS : 4;
        check(model->attention1.num_heads == heads && model->attention2.num_heads == heads &&
              model_block_count(model) == multi_head &&
              memcmp(single_head_logits, model->position_logits.data, sizeof single_head_logits) != 0,
              "the model enables the expected head and block counts");
    }
    float first_row[BPE_BASE_VOCAB_SIZE];
    memcpy(first_row, model->position_logits.data, sizeof first_row);
    int changed[] = {'a', 'z'};
    model_embed_window(model, changed, input);
    model_forward_positions(model, input);
    check(memcmp(first_row, model->position_logits.data, sizeof first_row) == 0,
          "feed-forward model earlier logits are independent of future tokens");

    /* Avoid ReLU kinks in the numerical derivative. The block test covers
       both active and inactive neurons. */
    for (int b = 0; b < 2; b++)
        matrix_fill(blocks[b]->parameters[FF_B1].value, 4.0f);

    float *parameters[] = {
        blocks[0]->parameters[FF_B2].value->data,
        blocks[1]->parameters[FF_B2].value->data,
        model->position_embeddings.data,
        model->position_w.data + 'b'
    };
    float before[4];
    double numeric[4];
    const float epsilon = 0.002f;
    for (int i = 0; i < 4; i++)
    {
        before[i] = *parameters[i];
        double plus = slm8_loss_with_parameter(model, input, &data, parameters[i], before[i] + epsilon);
        double minus = slm8_loss_with_parameter(model, input, &data, parameters[i], before[i] - epsilon);
        *parameters[i] = before[i];
        numeric[i] = (plus - minus) / (2 * epsilon);
    }
    const float lr = 0.01f;
    int trained = model_train_steps(model, &data, 1, lr, 1, 2, NULL);
    int matches = trained;
    for (int i = 0; i < 4; i++)
    {
        double analytic = (before[i] - *parameters[i]) / lr;
        if (!(fabs(analytic - numeric[i]) < 0.003))
        {
            fprintf(stderr, "width %d, multi-head %d, gradient %d: analytic %.6f, numeric %.6f\n",
                    width, multi_head, i, analytic, numeric[i]);
            matches = 0;
        }
    }
    check(matches, "batched backpropagation matches the mean loss gradient end to end");

    model->optimizer = OPTIMIZER_ADAM;
    float ff1_before = *parameters[0];
    float ff2_before = *parameters[1];
    trained = model_train_steps(model, &data, 1, lr, 1, 1, NULL);
    check(trained && model->adam_step == 1 &&
          *parameters[0] != ff1_before && *parameters[1] != ff2_before,
          "the model updates both feed-forward blocks with one shared Adam step");

    const char *path = "test_feed_forward_checkpoint.bin";
    int saved = model_save(model, &data, path);
    if (width == MODEL_SLMX_WIDTH)
    {
        FILE *file = saved ? fopen(path, "rb") : NULL;
        char mark[4];
        int read_mark = file != NULL && fread(mark, 1, sizeof mark, file) == sizeof mark;
        if (file != NULL)
            fclose(file);
        check(model->architecture == MODEL_ARCH_SLMX && read_mark &&
              memcmp(mark, "SLMX", sizeof mark) == 0, "384-wide training saves an SLMX checkpoint");
    }
    Model *loaded = NULL;
    corpus checkpoint = {0};
    if (saved)
        model_load(path, &loaded, &checkpoint);
    check(loaded != NULL && loaded->architecture == model->architecture &&
          loaded->E.cols == width &&
          model_block_count(loaded) == model_block_count(model) &&
          loaded->attention1.num_heads == model->attention1.num_heads &&
          loaded->attention2.num_heads == model->attention2.num_heads,
          "the checkpoint preserves architecture, embedding width and head count");
    if (loaded != NULL)
    {
        model_embed_window(model, tokens, input);
        model_forward_positions(model, input);
        model_embed_window(loaded, tokens, input);
        model_forward_positions(loaded, input);
        check(memcmp(model->position_logits.data, loaded->position_logits.data,
                     sizeof slm7_logits) == 0, "the checkpoint preserves logits exactly");
        const char *prompts[] = {"a", "abcdef"};
        const char *checks[] = {"the model generates from a left-padded prompt",
                                "the model generates from the tail of a long prompt"};
        for (int i = 0; i < 2; i++)
        {
            unsigned char expected[5], generated[5];
            size_t n = expected_greedy_sequence(loaded, &checkpoint, prompts[i], 4,
                                                expected, sizeof expected);
            size_t actual = capture_greedy_generation(loaded, &checkpoint, prompts[i], 4,
                                                      generated, sizeof generated);
            check(n == 4 && actual == n && memcmp(expected, generated, n) == 0, checks[i]);
        }
    }
    float invalid = NAN;
    if (saved && overwrite_checkpoint(path, -(long)sizeof invalid, SEEK_END, &invalid, sizeof invalid))
        check_checkpoint_rejected(path, "SLM8 rejects nonfinite feed-forward parameters");
    else
        check(0, "write nonfinite SLM8 fixture");
    if (saved && overwrite_checkpoint(path, 0, SEEK_END, "x", 1))
        check_checkpoint_rejected(path, "SLM8 rejects a checkpoint with an incorrect size");
    else
        check(0, "write SLM8 fixture with an incorrect size");
    remove(path);
    model_free(loaded);
    model_free(model);
    matrix_free(input);
}

#ifdef _OPENMP
static float max_matrix_difference(const matrix *a, const matrix *b)
{
    float difference = 0.0f;
    for (size_t i = 0; i < (size_t)a->rows * a->cols; i++)
        difference = fmaxf(difference, fabsf(a->data[i] - b->data[i]));
    return difference;
}

static void test_parallel_training(int multi_head, float dropout)
{
    int tokens[] = {'t', 'o', ' ', 'b', 'e', ' ', 'o', 'r', ' ', 'n', 'o', 't'};
    corpus data = {.token_ids = tokens, .token_count = sizeof tokens / sizeof tokens[0]};
    Model *models[2];
    for (int i = 0; i < 2; i++)
    {
        srand(911);
        models[i] = model_create_with_width(BPE_BASE_VOCAB_SIZE, 4, 1, MODEL_SLM8_WIDTH);
        model_enable_position_embeddings(models[i]);
        model_enable_feed_forward(models[i]);
        if (multi_head)
            model_enable_multi_head(models[i], MODEL_SLM9_BLOCKS);
        models[i]->optimizer = OPTIMIZER_ADAM;
        models[i]->dropout = dropout;
    }

    /* Seven windows exercise an uneven split among the four workers. */
    ModelTrainPool *pool = model_train_pool_create(models[1], 7, 4);
    check(pool != NULL, "parallel training allocates its worker models");
    if (pool != NULL)
    {
        double serial_loss = 0.0, parallel_loss = 0.0;
        srand(83);
        int serial_ok = model_train_steps(models[0], &data, 3, 0.001f, 3, 7, &serial_loss);
        srand(83);
        int parallel_ok = model_train_steps_with_pool(models[1], &data, 3, 0.001f, 3, 7,
                                                      &parallel_loss, pool);
        check(serial_ok && parallel_ok && fabs(serial_loss - parallel_loss) < 1e-5,
              "serial and parallel training agree on the same sampled windows");
        check(models[0]->adam_step == 3 && models[1]->adam_step == 3,
              "parallel training advances Adam once per batch");
        const Model *a = models[0], *b = models[1];
        check(max_matrix_difference(&a->E, &b->E) < 1e-5f &&
              max_matrix_difference(&a->position_embeddings, &b->position_embeddings) < 1e-5f &&
              max_matrix_difference(&a->position_w, &b->position_w) < 1e-5f &&
              max_matrix_difference(&a->attention1.Wq, &b->attention1.Wq) < 1e-5f &&
              max_matrix_difference(&a->attention2.Wv, &b->attention2.Wv) < 1e-5f &&
              max_matrix_difference(a->feed_forward1.parameters[FF_W1].value,
                                    b->feed_forward1.parameters[FF_W1].value) < 1e-5f &&
              max_matrix_difference(a->feed_forward2.parameters[FF_W2].value,
                                    b->feed_forward2.parameters[FF_W2].value) < 1e-5f,
              "serial and parallel training update the same model parameters");
        matrix *input = matrix_create(a->context, a->E.cols);
        for (int i = 0; i < 2; i++)
        {
            model_embed_window(models[i], tokens, input);
            model_forward_positions(models[i], input);
        }
        check(max_matrix_difference(&a->position_logits, &b->position_logits) < 1e-4f,
              "serial and parallel training preserve matching logits across all blocks");
        matrix_free(input);

        matrix *ff_bias = b->feed_forward2.parameters[FF_B2].value;
        float saved = ff_bias->data[0];
        ff_bias->data[0] = NAN;
        int accepted = model_train_steps_with_pool(models[1], &data, 1, 0.001f, 1, 7,
                                                   NULL, pool);
        ff_bias->data[0] = saved;
        check(!accepted && models[1]->adam_step == 3,
              "parallel training discards an entire batch when a worker fails");
        check(model_train_steps_with_pool(models[1], &data, 1, 0.001f, 1, 7, NULL, pool) &&
              models[1]->adam_step == 4, "parallel buffers can be reused after a failed batch");
    }
    model_train_pool_free(pool);
    model_free(models[0]);
    model_free(models[1]);
}
#endif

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

    double mean = 0.0;
    int input_ids[6];
    int target_ids[6];
    matrix *input = matrix_create(context, model->E.cols);
    for (int n = 0; n < 20; n++)
    {
        if (!corpus_sample_token_sequences(&hello, context, input_ids, target_ids))
        {
            mean = INFINITY;
            break;
        }
        model_embed_window(model, input_ids, input);
        model_forward_positions(model, input);
        float losses[6];
        if (!model_position_losses(model, target_ids, losses))
        {
            mean = INFINITY;
            break;
        }
        for (int t = 0; t < context; t++)
            mean += losses[t];
    }
    mean /= 20.0 * context;
    printf("hello mean loss %.6f\n", mean);
    check(mean < 0.05f, "Hello, hello loss is near zero");

    const char *saved = "test_hello_slm6.bin";
    int saved_ok = model_save(model, &hello, saved);
    check(saved_ok, "hello model is saved as SLM6");
    Model *loaded = NULL;
    corpus loaded_corpus = {0};
    if (saved_ok)
    {
        model_load(saved, &loaded, &loaded_corpus);
        check(loaded != NULL && loaded->architecture == MODEL_ARCH_POSITIONAL,
              "saved SLM6 hello model loads with the positional architecture");
    }
    if (loaded != NULL)
    {
        int *loaded_ids;
        size_t loaded_count;
        int encoded = bpe_encode(&loaded_corpus.bpe, (const unsigned char *)text, strlen(text),
                                 &loaded_ids, &loaded_count);
        check(encoded && loaded_count == hello.token_count &&
              memcmp(loaded_ids, hello.token_ids, loaded_count * sizeof *loaded_ids) == 0,
              "SLM6 preserves BPE encoding");
        free(loaded_ids);

        if (corpus_token_sequences_at(&hello, context, 0, input_ids, target_ids))
        {
            model_embed_window(model, input_ids, input);
            model_forward_positions(model, input);
            size_t probability_count = (size_t)context * (size_t)model->vocab_size;
            float *saved_probabilities = malloc(probability_count * sizeof *saved_probabilities);
            if (saved_probabilities != NULL)
                memcpy(saved_probabilities, model->position_probs.data,
                       probability_count * sizeof *saved_probabilities);
            model_embed_window(loaded, input_ids, input);
            model_forward_positions(loaded, input);
            check(saved_probabilities != NULL &&
                  memcmp(loaded->position_probs.data, saved_probabilities,
                         probability_count * sizeof *saved_probabilities) == 0,
                  "SLM6 preserves positional predictions after save and load");
            free(saved_probabilities);

            unsigned char expected_token[BPE_MAX_TOKEN_BYTES];
            unsigned char generated_token[BPE_MAX_TOKEN_BYTES];
            size_t expected_length = greedy_continuation(loaded, &loaded_corpus, "Hello",
                                                         expected_token, sizeof expected_token);
            size_t generated_length = capture_greedy_generation(loaded, &loaded_corpus,
                "Hello", 1, generated_token, sizeof generated_token);
            check(expected_length > 0 && generated_length == expected_length &&
                  memcmp(generated_token, expected_token, expected_length) == 0,
                  "generate continues a prompt with the final SLM6 position");
        }
        else
            check(0, "Hello has a window for comparing SLM6 predictions");
    }

    const char *slm7_path = "test_hello_slm7.bin";
    Model *slm7 = model_create(BPE_BASE_VOCAB_SIZE + hello.bpe.merge_count, context, 1);
    model_enable_position_embeddings(slm7);
    check(model_train_steps(slm7, &hello, 1, 0.001f, 1, 1, NULL),
          "SLM7 can train through the positional objective");
    int slm7_saved = model_save(slm7, &hello, slm7_path);
    check(slm7_saved, "SLM7 training saves a checkpoint");
    Model *slm7_loaded = NULL;
    corpus slm7_data = {0};
    if (slm7_saved)
        model_load(slm7_path, &slm7_loaded, &slm7_data);
    check(slm7_loaded != NULL &&
          slm7_loaded->architecture == MODEL_ARCH_POSITIONAL_EMBEDDINGS,
          "SLM7 checkpoint loads with learned position embeddings");
    if (slm7_loaded != NULL)
    {
        size_t position_count = (size_t)context * (size_t)slm7->E.cols;
        check(memcmp(slm7_loaded->position_embeddings.data, slm7->position_embeddings.data,
                     position_count * sizeof(float)) == 0,
              "SLM7 checkpoint restores the full position table");
        if (corpus_token_sequences_at(&hello, context, 0, input_ids, target_ids))
        {
            model_embed_window(slm7, input_ids, input);
            model_forward_positions(slm7, input);
            size_t probability_count = (size_t)context * (size_t)slm7->vocab_size;
            float *saved_probabilities = malloc(probability_count * sizeof *saved_probabilities);
            if (saved_probabilities != NULL)
                memcpy(saved_probabilities, slm7->position_probs.data,
                       probability_count * sizeof *saved_probabilities);
            model_embed_window(slm7_loaded, input_ids, input);
            model_forward_positions(slm7_loaded, input);
            check(saved_probabilities != NULL &&
                  memcmp(slm7_loaded->position_probs.data, saved_probabilities,
                         probability_count * sizeof *saved_probabilities) == 0,
                  "SLM7 roundtrip preserves positional predictions");
            free(saved_probabilities);
        }
        else
            check(0, "Hello supplies a window for comparing SLM7 predictions");

        const char *prompts[] = {"Hi", "Hello, hello\nHello, hello\n"};
        const char *descriptions[] = {
            "SLM7 generation handles a prompt shorter than the context",
            "SLM7 generation truncates long prompts and slides positions across steps"
        };
        for (size_t p = 0; p < sizeof prompts / sizeof prompts[0]; p++)
        {
            unsigned char expected[256];
            unsigned char generated[256];
            size_t expected_length = expected_greedy_sequence(
                slm7_loaded, &slm7_data, prompts[p], 4, expected, sizeof expected);
            size_t generated_length = capture_greedy_generation(
                slm7_loaded, &slm7_data, prompts[p], 4, generated, sizeof generated);
            check(expected_length > 0 && generated_length == expected_length &&
                  memcmp(generated, expected, expected_length) == 0, descriptions[p]);
        }
    }
    float nonfinite_position = NAN;
    if (slm7_saved && overwrite_checkpoint(slm7_path, -(long)sizeof nonfinite_position,
                                           SEEK_END, &nonfinite_position,
                                           sizeof nonfinite_position))
        check_checkpoint_rejected(slm7_path, "SLM7 rejects nonfinite position embeddings");
    else
        check(0, "write nonfinite SLM7 position fixture");
    FILE *truncated_slm7 = fopen(slm7_path, "wb");
    if (truncated_slm7 != NULL)
    {
        int32_t dims[] = {slm7->vocab_size, slm7->context, slm7->hidden};
        int wrote = fwrite("SLM7", 1, 4, truncated_slm7) == 4 &&
                    fwrite(dims, sizeof *dims, 3, truncated_slm7) == 3;
        int closed = fclose(truncated_slm7) == 0;
        if (wrote && closed)
            check_checkpoint_rejected(slm7_path, "SLM7 rejects a checkpoint with the wrong file size");
        else
            check(0, "write truncated SLM7 fixture");
    }
    else
        check(0, "open truncated SLM7 fixture");
    remove(slm7_path);
    free(slm7_data.token_ids);
    model_free(slm7_loaded);
    model_free(slm7);

    const char *legacy_path = "test_hello_slm5.bin";
    Model *legacy = model_create(BPE_BASE_VOCAB_SIZE + hello.bpe.merge_count, context, 32);
    legacy->architecture = MODEL_ARCH_LEGACY_FLAT;
    int legacy_saved = model_save(legacy, &hello, legacy_path);
    Model *legacy_loaded = NULL;
    corpus legacy_data = {0};
    if (legacy_saved)
        model_load(legacy_path, &legacy_loaded, &legacy_data);
    check(legacy_loaded != NULL && legacy_loaded->architecture == MODEL_ARCH_LEGACY_FLAT,
          "SLM5 loads with its legacy classifier architecture");
    if (legacy_loaded != NULL)
    {
        model_embed_window(legacy, input_ids, input);
        model_forward(legacy, input);
        float expected_probs[BPE_BASE_VOCAB_SIZE + BPE_MAX_MERGES];
        memcpy(expected_probs, legacy->probs.data,
               (size_t)legacy->vocab_size * sizeof *expected_probs);
        model_embed_window(legacy_loaded, input_ids, input);
        model_forward(legacy_loaded, input);
        check(memcmp(legacy_loaded->probs.data, expected_probs,
                     (size_t)legacy->vocab_size * sizeof *expected_probs) == 0,
              "SLM5 retains legacy next-token predictions after load");
        unsigned char expected_token[BPE_MAX_TOKEN_BYTES];
        unsigned char generated_token[BPE_MAX_TOKEN_BYTES];
        size_t expected_length = greedy_continuation(legacy_loaded, &legacy_data, "Hello",
                                                     expected_token, sizeof expected_token);
        size_t generated_length = capture_greedy_generation(legacy_loaded, &legacy_data,
            "Hello", 1, generated_token, sizeof generated_token);
        check(expected_length > 0 && generated_length == expected_length &&
              memcmp(generated_token, expected_token, expected_length) == 0,
              "generate continues a prompt with an existing SLM5 checkpoint");
        double legacy_loss = 0.0;
        size_t legacy_windows = 0;
        check(model_eval_loss(legacy_loaded, &hello, 2, &legacy_loss, &legacy_windows) &&
              legacy_windows == 2 && isfinite(legacy_loss),
              "SLM5 evaluation uses the legacy next-token objective");
        ModelEvalLoss result;
        check(model_eval_losses(legacy_loaded, &hello, 2, &result) &&
              result.windows == legacy_windows && result.last_position_loss == legacy_loss &&
              isnan(result.all_positions_loss),
              "SLM5 validation preserves legacy loss and has no all-position metric");
    }
    if (legacy_saved)
        remove(legacy_path);
    model_free(legacy);
    model_free(legacy_loaded);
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
    test_feed_forward();
    test_feed_forward_model(MODEL_LEGACY_WIDTH, 0);
    test_feed_forward_model(MODEL_SLM8_WIDTH, 0);
    test_feed_forward_model(MODEL_SLM8_WIDTH, 2);
    test_feed_forward_model(MODEL_SLM8_WIDTH, 3);
    test_feed_forward_model(MODEL_SLM8_WIDTH, MODEL_SLM9_BLOCKS);
    test_feed_forward_model(MODEL_SLMX_WIDTH, MODEL_SLM9_BLOCKS);
#ifdef _OPENMP
    test_parallel_training(0, 0.0f);
    test_parallel_training(1, 0.1f);
#endif
    test_create_and_forward();
    test_position_forward_is_causal();
    test_position_embeddings_are_added_by_window_index();
    test_position_embedding_training();
    test_gradients();
    test_repeated_bpe_gradient();
    test_batch_gradients();
    test_model_eval_loss_is_read_only();
    test_adam_update();
    test_context_64_adam_batch();
    test_position_training();
    test_shakespeare_forward();
    test_hello_overfit();

    printf("%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
