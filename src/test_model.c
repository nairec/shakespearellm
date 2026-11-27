/*
 * Forward pass and finite-difference gradient check.
 *
 * Build and run (from the project root):
 *   gcc -Wall -Wextra -o test_model src/test_model.c src/model.c src/activations.c src/vocab.c src/matrices.c -lm
 *   ./test_model
 */

#include "model.h"
#include "vocab.h"

#include <math.h>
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

static void fill_from_embeddings(Model *model, int *input_ids, matrix *input)
{
    int embed = model->E.cols;
    for (int t = 0; t < model->context; t++)
    {
        int id = input_ids[t];
        for (int k = 0; k < embed; k++)
        {
            input->data[t * embed + k] = model->E.data[id * embed + k];
        }
    }
}

static void check_embedding_gradient(Model *model, matrix *input, int target,
                                     int *input_ids)
{
    const float eps = 1e-3f;

    fill_from_embeddings(model, input_ids, input);
    model_forward_loss(model, input, target);
    model_step(model, 0.0f, target, input_ids);

    size_t index = largest_gradient(&model->dE);
    float analytic = model->dE.data[index];
    float original = model->E.data[index];

    model->E.data[index] = original + eps;
    fill_from_embeddings(model, input_ids, input);
    float loss_plus = model_forward_loss(model, input, target);

    model->E.data[index] = original - eps;
    fill_from_embeddings(model, input_ids, input);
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
    corpus_build_vocab(&corpus);

    const int context = 8;
    const int hidden = 16;
    srand(1);
    Model *model = model_create(corpus.vocab_size, context, hidden);
    matrix *one_hot = matrix_create(1, model->x.cols);
    int input_ids[8];
    int target = -1;
    int losses_ok = 1;
    int embed = model->E.cols;

    for (int n = 0; n < 3; n++)
    {
        corpus_sample(&corpus, context, input_ids, &target);
        for (int t = 0; t < context; t++)
        {
            int id = input_ids[t];
            for (int k = 0; k < embed; k++)
            {
                one_hot->data[t * embed + k] = model->E.data[id * embed + k];
            }
        }
        float loss = model_forward_loss(model, one_hot, target);
        float sum = prob_sum(model);
        printf("shakespeare sample %d loss %.6f sum %.6f\n", n, loss, sum);
        if (!isfinite(loss) || loss < 2.0f || loss > 8.0f || fabsf(sum - 1.0f) > 1e-4f)
        {
            losses_ok = 0;
        }
    }
    check(losses_ok, "shakespeare losses stay near ln(V) and probabilities sum to 1");

    matrix_free(one_hot);
    model_free(model);
    free(corpus.text);
}

int main(void)
{
    test_create_and_forward();
    test_gradients();
    test_shakespeare_forward();

    printf("%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
