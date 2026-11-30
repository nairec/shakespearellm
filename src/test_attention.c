#include "attention.h"
#include "matrices.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define D 16
#define CONTEXT 3

static int failures = 0;

static void check(int condition, const char *description)
{
    if (condition)
        printf("PASS %s\n", description);
    else
    {
        fprintf(stderr, "FAIL %s\n", description);
        failures++;
    }
}

static void own(matrix *m, int rows, int cols)
{
    matrix *created = matrix_create(rows, cols);
    *m = *created;
    free(created);
}

static void init_head(attention_head *head)
{
    head->C = CONTEXT;
    own(&head->Wq, D, D);
    own(&head->Wk, D, D);
    own(&head->Wv, D, D);
    own(&head->Wo, D, D);
    own(&head->bq, 1, D);
    own(&head->bk, 1, D);
    own(&head->bv, 1, D);
    own(&head->bo, 1, D);
    own(&head->scores, CONTEXT, CONTEXT);
    own(&head->attention, CONTEXT, CONTEXT);
    own(&head->norm_scale, 1, D);
    own(&head->norm_bias, 1, D);
    own(&head->dWq, D, D);
    own(&head->dWk, D, D);
    own(&head->dWv, D, D);
    own(&head->dWo, D, D);
    own(&head->dbq, 1, D);
    own(&head->dbk, 1, D);
    own(&head->dbv, 1, D);
    own(&head->dbo, 1, D);
    own(&head->dnorm_scale, 1, D);
    own(&head->dnorm_bias, 1, D);
    own(&head->Q, CONTEXT, D);
    own(&head->K, CONTEXT, D);
    own(&head->V, CONTEXT, D);
    own(&head->context, CONTEXT, D);
    own(&head->residual, CONTEXT, D);
    own(&head->output, CONTEXT, D);

    matrix_fill(&head->norm_scale, 1.0f);
    /* Fixed, non-symmetric projections make causal dependencies observable. */
    for (int i = 0; i < D; i++)
    {
        head->Wq.data[i * D + i] = 0.08f + 0.003f * i;
        head->Wk.data[i * D + i] = 0.06f + 0.002f * i;
        head->Wv.data[i * D + i] = 0.11f + 0.001f * i;
        head->Wo.data[i * D + i] = 0.7f;
        head->Wq.data[i * D + ((i + 1) % D)] = 0.015f;
    }
}

static void free_head(attention_head *head)
{
    matrix *all[] = {
        &head->Wq, &head->Wk, &head->Wv, &head->Wo,
        &head->bq, &head->bk, &head->bv, &head->bo,
        &head->scores, &head->attention, &head->norm_scale, &head->norm_bias,
        &head->dWq, &head->dWk, &head->dWv, &head->dWo,
        &head->dbq, &head->dbk, &head->dbv, &head->dbo,
        &head->dnorm_scale, &head->dnorm_bias,
        &head->Q, &head->K, &head->V, &head->context,
        &head->residual, &head->output
    };
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
        free(all[i]->data);
}

static void run_forward(attention_head *head, matrix *input)
{
    attention_forward(head, input, &head->output);
}

static float objective(const matrix *output)
{
    /* A fixed linear objective gives the backward pass a nontrivial signal. */
    float value = 0.0f;
    for (int d = 0; d < D; d++)
        value += output->data[2 * D + d] * (0.03f * (d + 1));
    return value;
}

static void test_causal_mask(void)
{
    attention_head head = {0};
    matrix *input = matrix_create(CONTEXT, D);
    matrix *changed = matrix_create(CONTEXT, D);
    init_head(&head);
    for (int t = 0; t < CONTEXT; t++)
        for (int d = 0; d < D; d++)
            input->data[t * D + d] = 0.1f * (t + 1) + 0.02f * d;

    run_forward(&head, input);
    float row0[D], row1[D];
    for (int d = 0; d < D; d++)
    {
        row0[d] = head.output.data[d];
        row1[d] = head.output.data[D + d];
    }

    matrix_copy(changed, input);
    for (int d = 0; d < D; d++)
    {
        changed->data[D + d] += 3.0f;
        changed->data[2 * D + d] -= 2.0f;
    }
    run_forward(&head, changed);
    int row0_same = 1;
    for (int d = 0; d < D; d++)
        if (fabsf(head.output.data[d] - row0[d]) > 1e-6f)
            row0_same = 0;
    check(row0_same, "position 0 is independent of positions 1 and 2");

    matrix_copy(changed, input);
    for (int d = 0; d < D; d++)
        changed->data[2 * D + d] += 4.0f;
    run_forward(&head, changed);
    int row1_same = 1;
    for (int d = 0; d < D; d++)
        if (fabsf(head.output.data[D + d] - row1[d]) > 1e-6f)
            row1_same = 0;
    check(row1_same, "position 1 is independent of position 2");

    matrix_copy(changed, input);
    for (int d = 0; d < D; d++)
        changed->data[d] += 1.0f;
    run_forward(&head, changed);
    int row1_changed = 0;
    for (int d = 0; d < D; d++)
        if (fabsf(head.output.data[D + d] - row1[d]) > 1e-5f)
            row1_changed = 1;
    check(row1_changed, "position 1 depends on position 0");

    free_head(&head);
    matrix_free(input);
    matrix_free(changed);
}

static void test_wq_finite_difference(void)
{
    attention_head head = {0};
    matrix *input = matrix_create(CONTEXT, D);
    matrix *dout = matrix_create(CONTEXT, D);
    matrix *dinput = matrix_create(CONTEXT, D);
    init_head(&head);
    for (int t = 0; t < CONTEXT; t++)
        for (int d = 0; d < D; d++)
        {
            input->data[t * D + d] =
                (float)(((t * 7 + d * 11) % 19) - 9) * 0.3f;
            dout->data[t * D + d] = t == 2 ? 0.03f * (d + 1) : 0.0f;
        }

    run_forward(&head, input);
    attention_zero_gradients(&head);
    attention_backward(&head, input, dout, dinput);

    const int index = 2 * D + 5;
    const float analytic = head.dWq.data[index];
    const float original = head.Wq.data[index];
    const float epsilon = 0.01f;
    head.Wq.data[index] = original + epsilon;
    run_forward(&head, input);
    float plus = objective(&head.output);
    head.Wq.data[index] = original - epsilon;
    run_forward(&head, input);
    float minus = objective(&head.output);
    head.Wq.data[index] = original;

    /* objective() uses a fixed final-row weight; set dout to that same signal. */
    float numeric = (plus - minus) / (2.0f * epsilon);
    float denom = fmaxf(fabsf(analytic), fabsf(numeric));
    float error = fabsf(analytic - numeric) / fmaxf(denom, 1e-7f);
    printf("Wq finite difference: analytic %.7g numeric %.7g relative %.3g\n",
           analytic, numeric, error);
    check(fabsf(analytic) > 1e-6f && error < 1e-2f,
          "Wq gradient matches finite differences");

    free_head(&head);
    matrix_free(input);
    matrix_free(dout);
    matrix_free(dinput);
}

int main(void)
{
    test_causal_mask();
    test_wq_finite_difference();
    printf("%d failure(s)\n", failures);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
