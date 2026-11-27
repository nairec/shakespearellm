/*
 * Tests for activations.c.
 *
 * Build and run:
 *   gcc -Wall -Wextra -o test_activations test_activations.c activations.c matrices.c -lm
 *   ./test_activations
 *
 * Shape errors call exit(), so those cases run in a child process.
 */

#include "activations.h"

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

static int nearly_equal(float a, float b)
{
    float delta = a - b;
    if (delta < 0.0f)
    {
        delta = -delta;
    }
    return delta <= 1e-5f;
}

static void expect_float(float actual, float expected, const char *name)
{
    check(nearly_equal(actual, expected), name);
}

static void fill_values(matrix *m, const float *values)
{
    size_t n = (size_t)m->rows * (size_t)m->cols;
    for (size_t i = 0; i < n; i++)
    {
        m->data[i] = values[i];
    }
}

static int vector_matches(const matrix *m, const float *expected)
{
    size_t n = (size_t)m->rows * (size_t)m->cols;
    for (size_t i = 0; i < n; i++)
    {
        if (!nearly_equal(m->data[i], expected[i]))
        {
            return 0;
        }
    }
    return 1;
}

static int same_values(const matrix *a, const float *values)
{
    return vector_matches(a, values);
}

static float vector_sum(const matrix *m)
{
    size_t n = (size_t)m->rows * (size_t)m->cols;
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++)
    {
        sum += m->data[i];
    }
    return sum;
}

static void test_relu_signs_and_zero(void)
{
    matrix *z = matrix_create(2, 3);
    matrix *out = matrix_create(2, 3);
    const float values[] = {-4.0f, -0.0f, 0.0f, 0.5f, 3.0f, -1e-20f};
    const float expected[] = {0.0f, 0.0f, 0.0f, 0.5f, 3.0f, 0.0f};
    fill_values(z, values);
    matrix_fill(out, 9.0f);

    relu(z, out);

    check(vector_matches(out, expected), "relu keeps positives and zeroes the rest");
    check(same_values(z, values), "relu leaves the source unchanged");
    matrix_free(z);
    matrix_free(out);
}

static void test_relu_extremes(void)
{
    matrix *z = matrix_create(1, 4);
    matrix *out = matrix_create(1, 4);
    const float values[] = {-1e20f, 1e20f, -1.0f, 1.0f};
    const float expected[] = {0.0f, 1e20f, 0.0f, 1.0f};
    fill_values(z, values);

    relu(z, out);

    check(vector_matches(out, expected), "relu handles large magnitudes");
    matrix_free(z);
    matrix_free(out);
}

static void test_relu_single_cell(void)
{
    matrix *negative = matrix_create(1, 1);
    matrix *negative_out = matrix_create(1, 1);
    matrix *positive = matrix_create(1, 1);
    matrix *positive_out = matrix_create(1, 1);

    matrix_set(negative, 0, 0, -2.0f, true);
    matrix_set(positive, 0, 0, 2.0f, true);
    relu(negative, negative_out);
    relu(positive, positive_out);

    expect_float(negative_out->data[0], 0.0f, "relu of a single negative is zero");
    expect_float(positive_out->data[0], 2.0f, "relu of a single positive stays");

    matrix_free(negative);
    matrix_free(negative_out);
    matrix_free(positive);
    matrix_free(positive_out);
}

static void test_relu_grad_mask(void)
{
    matrix *z = matrix_create(2, 3);
    matrix *out = matrix_create(2, 3);
    const float values[] = {-4.0f, 0.0f, -0.0f, 0.5f, 3.0f, -1e-20f};
    const float expected[] = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f};
    fill_values(z, values);
    matrix_fill(out, 7.0f);

    relu_grad(z, out);

    check(vector_matches(out, expected), "relu_grad is 1 only where z > 0");
    check(same_values(z, values), "relu_grad leaves the source unchanged");
    matrix_free(z);
    matrix_free(out);
}

static void test_relu_grad_uses_preactivation(void)
{
    matrix *z = matrix_create(1, 3);
    matrix *activated = matrix_create(1, 3);
    matrix *from_z = matrix_create(1, 3);
    matrix *from_h = matrix_create(1, 3);
    const float values[] = {-2.0f, 0.0f, 4.0f};
    fill_values(z, values);

    relu(z, activated);
    relu_grad(z, from_z);
    relu_grad(activated, from_h);

    check(vector_matches(from_z, from_h->data),
          "relu_grad of z matches relu_grad of relu(z) when zero maps to zero");
    expect_float(from_z->data[0], 0.0f, "relu_grad cuts the negative unit");
    expect_float(from_z->data[1], 0.0f, "relu_grad cuts the zero unit");
    expect_float(from_z->data[2], 1.0f, "relu_grad passes the positive unit");

    matrix_free(z);
    matrix_free(activated);
    matrix_free(from_z);
    matrix_free(from_h);
}

static void test_softmax_hand_example(void)
{
    matrix *logits = matrix_create(1, 3);
    matrix *out = matrix_create(1, 3);
    const float values[] = {1.0f, 2.0f, 3.0f};
    const float expected[] = {0.09003057f, 0.24472847f, 0.66524096f};
    fill_values(logits, values);
    matrix_fill(out, 8.0f);

    activations_softmax(logits, out);

    check(vector_matches(out, expected), "softmax of [1, 2, 3]");
    check(nearly_equal(vector_sum(out), 1.0f), "softmax of [1, 2, 3] sums to 1");
    check(out->data[2] > out->data[1] && out->data[1] > out->data[0],
          "softmax puts the largest probability on the largest logit");
    check(same_values(logits, values), "softmax leaves the logits unchanged");

    matrix_free(logits);
    matrix_free(out);
}

static void test_softmax_column_matches_row(void)
{
    matrix *row = matrix_create(1, 3);
    matrix *row_out = matrix_create(1, 3);
    matrix *column = matrix_create(3, 1);
    matrix *column_out = matrix_create(3, 1);
    const float values[] = {1.0f, 2.0f, 3.0f};
    fill_values(row, values);
    fill_values(column, values);

    activations_softmax(row, row_out);
    activations_softmax(column, column_out);

    check(vector_matches(column_out, row_out->data),
          "softmax of a column matches the same values in a row");

    matrix_free(row);
    matrix_free(row_out);
    matrix_free(column);
    matrix_free(column_out);
}

static void test_softmax_uniform_and_single(void)
{
    matrix *tied = matrix_create(1, 4);
    matrix *tied_out = matrix_create(1, 4);
    matrix *one = matrix_create(1, 1);
    matrix *one_out = matrix_create(1, 1);
    const float tied_values[] = {5.0f, 5.0f, 5.0f, 5.0f};
    fill_values(tied, tied_values);
    matrix_set(one, 0, 0, 7.0f, true);

    activations_softmax(tied, tied_out);
    activations_softmax(one, one_out);

    const float quarter[] = {0.25f, 0.25f, 0.25f, 0.25f};
    check(vector_matches(tied_out, quarter), "equal logits become a uniform distribution");
    expect_float(one_out->data[0], 1.0f, "softmax of one logit is 1");

    matrix_free(tied);
    matrix_free(tied_out);
    matrix_free(one);
    matrix_free(one_out);
}

static void test_softmax_negative_logits(void)
{
    matrix *logits = matrix_create(1, 3);
    matrix *out = matrix_create(1, 3);
    const float values[] = {-1.0f, -2.0f, -3.0f};
    const float expected[] = {0.66524096f, 0.24472847f, 0.09003057f};
    fill_values(logits, values);

    activations_softmax(logits, out);

    check(vector_matches(out, expected), "softmax of negative logits");
    check(nearly_equal(vector_sum(out), 1.0f), "negative logits still sum to 1");

    matrix_free(logits);
    matrix_free(out);
}

static void test_softmax_large_logits_match_shifted(void)
{
    matrix *huge = matrix_create(1, 3);
    matrix *huge_out = matrix_create(1, 3);
    matrix *shifted = matrix_create(1, 3);
    matrix *shifted_out = matrix_create(1, 3);
    const float huge_values[] = {1000.0f, 1001.0f, 1002.0f};
    const float shifted_values[] = {0.0f, 1.0f, 2.0f};
    fill_values(huge, huge_values);
    fill_values(shifted, shifted_values);

    activations_softmax(huge, huge_out);
    activations_softmax(shifted, shifted_out);

    check(vector_matches(huge_out, shifted_out->data),
          "softmax of [1000, 1001, 1002] matches [0, 1, 2]");
    check(nearly_equal(vector_sum(huge_out), 1.0f), "huge logits stay a finite distribution");
    check(same_values(huge, huge_values), "huge logits are not overwritten");

    matrix_free(huge);
    matrix_free(huge_out);
    matrix_free(shifted);
    matrix_free(shifted_out);
}

static void test_softmax_large_negative_tie(void)
{
    matrix *logits = matrix_create(1, 2);
    matrix *out = matrix_create(1, 2);
    const float values[] = {-1000.0f, -1000.0f};
    fill_values(logits, values);

    activations_softmax(logits, out);

    expect_float(out->data[0], 0.5f, "large equal negative logits share the mass");
    expect_float(out->data[1], 0.5f, "the second large negative logit is also 0.5");

    matrix_free(logits);
    matrix_free(out);
}

static void test_softmax_dominant_logit(void)
{
    matrix *logits = matrix_create(2, 2);
    matrix *out = matrix_create(2, 2);
    const float values[] = {0.0f, 0.0f, 0.0f, 20.0f};
    fill_values(logits, values);

    activations_softmax(logits, out);

    expect_float(out->data[3], 1.0f, "a dominant logit takes almost all the probability");
    check(nearly_equal(vector_sum(out), 1.0f), "a whole matrix is one distribution and sums to 1");

    matrix_free(logits);
    matrix_free(out);
}

static void run_fatal_case(const char *name)
{
    if (strcmp(name, "relu_shape") == 0)
    {
        matrix *z = matrix_create(2, 3);
        matrix *out = matrix_create(3, 2);
        relu(z, out);
        matrix_free(z);
        matrix_free(out);
    }
    else if (strcmp(name, "relu_grad_shape") == 0)
    {
        matrix *z = matrix_create(2, 2);
        matrix *out = matrix_create(2, 1);
        relu_grad(z, out);
        matrix_free(z);
        matrix_free(out);
    }
    else if (strcmp(name, "softmax_shape") == 0)
    {
        matrix *logits = matrix_create(1, 3);
        matrix *out = matrix_create(3, 1);
        activations_softmax(logits, out);
        matrix_free(logits);
        matrix_free(out);
    }
    else
    {
        fprintf(stderr, "unknown fatal case: %s\n", name);
        exit(2);
    }
}

static void test_fatal_case(const char *argv0, const char *name)
{
    char command[1024];
#ifdef _WIN32
    const char *silence = "2>nul";
#else
    const char *silence = "2>/dev/null";
#endif
    int written = snprintf(command, sizeof command, "\"%s\" --expect-exit %s %s",
                           argv0, name, silence);
    if (written < 0 || (size_t)written >= sizeof command)
    {
        check(0, name);
        return;
    }

    int status = system(command);
    char label[128];
    snprintf(label, sizeof label, "rejects %s", name);
    check(status != 0, label);
}

static void test_successes(void)
{
    test_relu_signs_and_zero();
    test_relu_extremes();
    test_relu_single_cell();
    test_relu_grad_mask();
    test_relu_grad_uses_preactivation();
    test_softmax_hand_example();
    test_softmax_column_matches_row();
    test_softmax_uniform_and_single();
    test_softmax_negative_logits();
    test_softmax_large_logits_match_shifted();
    test_softmax_large_negative_tie();
    test_softmax_dominant_logit();
}

static void test_failures(const char *argv0)
{
    const char *cases[] = {
        "relu_shape",
        "relu_grad_shape",
        "softmax_shape",
    };
    size_t count = sizeof cases / sizeof cases[0];
    for (size_t i = 0; i < count; i++)
    {
        test_fatal_case(argv0, cases[i]);
    }
}

int main(int argc, char **argv)
{
    if (argc >= 3 && strcmp(argv[1], "--expect-exit") == 0)
    {
        run_fatal_case(argv[2]);
        fprintf(stderr, "case %s returned instead of exiting\n", argv[2]);
        return 0;
    }

    test_successes();
    test_failures(argv[0]);

    printf("%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
