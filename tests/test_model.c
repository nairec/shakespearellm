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

static void test_model_eval_loss_is_read_only(void)
{
    int tokens[] = {97, 98, 99, 100, 101};
    corpus data = {.token_ids = tokens, .token_count = sizeof tokens / sizeof tokens[0]};
    Model *model = model_create(BPE_BASE_VOCAB_SIZE, 2);
    model->optimizer = OPTIMIZER_ADAM;
    model->adam_step = 23;

    matrix *parameters[256];
    size_t parameter_count = model_slmx_parameter_views(model, parameters, 256);
    float *snapshots[256] = {0};
    int snapshots_ok = 1;
    for (size_t i = 0; i < parameter_count; i++)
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
    for (size_t i = 0; i < parameter_count; i++)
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
    feed_forward_init_swiglu(&block, 2, 1);
    for (int i = 0; i < FF_PARAMETER_COUNT; i++)
        matrix_fill(block.parameters[i].value, 0.0f);
    block.parameters[FF_W1].value->data[0] = 2.0f;
    block.parameters[FF_B1].value->data[0] = 1.0f;
    block.parameters[FF_B1].value->data[2] = 1.0f;
    block.parameters[FF_W2].value->data[0] = 3.0f;
    block.parameters[FF_B2].value->data[0] = 0.5f;
    float x[] = {2.0f, -2.0f};
    float dy_data[] = {0.5f, -0.75f};
    float dx_data[2];
    matrix input = {2, 1, x};
    matrix dy = {2, 1, dy_data};
    matrix dx = {2, 1, dx_data};

    feed_forward_run(&block, &input);
    float first = block.output->data[0];
    check(fabsf(first - (2.5f + 15.0f / (1.0f + expf(-5.0f)))) < 1e-5f &&
          fabsf(block.output->data[1] - (-1.5f - 9.0f / (1.0f + expf(3.0f)))) < 1e-5f,
          "feed-forward applies SwiGLU and adds the residual");
    x[1] = 10.0f;
    feed_forward_run(&block, &input);
    check(block.output->data[0] == first, "feed-forward rows are independent");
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

#ifdef _OPENMP
static float max_matrix_difference(const matrix *a, const matrix *b)
{
    float difference = 0.0f;
    for (size_t i = 0; i < (size_t)a->rows * a->cols; i++)
        difference = fmaxf(difference, fabsf(a->data[i] - b->data[i]));
    return difference;
}

static void test_parallel_training(float dropout)
{
    int tokens[] = {'t', 'o', ' ', 'b', 'e', ' ', 'o', 'r', ' ', 'n', 'o', 't'};
    corpus data = {.token_ids = tokens, .token_count = sizeof tokens / sizeof tokens[0]};
    Model *models[2];
    for (int i = 0; i < 2; i++)
    {
        srand(911);
        models[i] = model_create(BPE_BASE_VOCAB_SIZE, 4);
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


int main(void)
{
    test_feed_forward();
    test_model_eval_loss_is_read_only();
#ifdef _OPENMP
    test_parallel_training(0.0f);
    test_parallel_training(0.1f);
#endif
    printf("%d passed, %d failed\n", g_passed, g_failed);
    return g_failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
