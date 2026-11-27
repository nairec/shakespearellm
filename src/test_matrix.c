/*
 * Tests for matrices.c.
 *
 * Build and run:
 *   gcc -Wall -Wextra -o test_matrix test_matrix.c matrices.c
 *   ./test_matrix
 *
 * Shape errors call exit(), so those cases run in a child process.
 */

#include "matrices.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#define dup _dup
#define dup2 _dup2
#define fileno _fileno
#define close _close
#else
#include <unistd.h>
#endif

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

static void test_create_is_zero(void)
{
    matrix *m = matrix_create(2, 3);
    check(m->rows == 2 && m->cols == 3, "create stores shape");

    int all_zero = 1;
    for (int i = 0; i < 6; i++)
    {
        if (m->data[i] != 0.0f)
        {
            all_zero = 0;
        }
    }
    check(all_zero, "create zeroes every element");
    matrix_free(m);
}

static void test_set_and_get(void)
{
    matrix *m = matrix_create(2, 3);

    matrix_set(m, 1, 2, 7.0f, true);
    expect_float(matrix_get(m, 1, 2, true), 7.0f, "get returns the value set at (1, 2)");
    expect_float(matrix_get(m, 0, 0, true), 0.0f, "unset (0, 0) stays zero");

    matrix_set(m, 0, 1, 3.5f, false);
    expect_float(matrix_get(m, 0, 1, false), 3.5f, "set and get work with checks disabled");

    matrix_free(m);
}

static void test_fill(void)
{
    matrix *m = matrix_create(2, 2);
    matrix_fill(m, -2.5f);

    int all_filled = 1;
    for (int i = 0; i < 4; i++)
    {
        if (!nearly_equal(m->data[i], -2.5f))
        {
            all_filled = 0;
        }
    }
    check(all_filled, "fill writes the same value in every cell");
    matrix_free(m);
}

static void test_copy(void)
{
    matrix *src = matrix_create(2, 3);
    matrix *dst = matrix_create(2, 3);
    const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    fill_values(src, values);

    matrix_copy(dst, src);
    matrix_set(src, 0, 0, 99.0f, true);

    int copied = 1;
    for (int i = 0; i < 6; i++)
    {
        if (!nearly_equal(dst->data[i], values[i]))
        {
            copied = 0;
        }
    }
    check(copied, "copy duplicates every element");
    expect_float(dst->data[0], 1.0f, "copy does not alias the source buffer");

    matrix_free(src);
    matrix_free(dst);
}

static void test_rand_uniform(void)
{
    matrix *first = matrix_create(4, 5);
    matrix *second = matrix_create(4, 5);
    const float low = -1.0f;
    const float high = 2.0f;

    srand(42);
    matrix_rand_uniform(first, low, high);
    srand(42);
    matrix_rand_uniform(second, low, high);

    int in_range = 1;
    int same_sequence = 1;
    size_t n = 20;
    for (size_t i = 0; i < n; i++)
    {
        if (first->data[i] < low || first->data[i] > high)
        {
            in_range = 0;
        }
        if (first->data[i] != second->data[i])
        {
            same_sequence = 0;
        }
    }
    check(in_range, "rand_uniform stays inside [low, high]");
    check(same_sequence, "rand_uniform repeats when srand is reset");

    matrix *constant = matrix_create(1, 3);
    matrix_rand_uniform(constant, 4.0f, 4.0f);
    int all_low = 1;
    for (int i = 0; i < 3; i++)
    {
        if (!nearly_equal(constant->data[i], 4.0f))
        {
            all_low = 0;
        }
    }
    check(all_low, "rand_uniform returns low when low equals high");

    matrix_free(first);
    matrix_free(second);
    matrix_free(constant);
}

/* matrix_print writes to stdout. Capture it, then restore the original stream. */
static char *capture_print(matrix *m)
{
    const char *path = "test_matrix_print_capture.txt";
    FILE *fp = fopen(path, "w+");
    if (fp == NULL)
    {
        return NULL;
    }

    fflush(stdout);
    int saved = dup(fileno(stdout));
    dup2(fileno(fp), fileno(stdout));
    matrix_print(m);
    fflush(stdout);
    dup2(saved, fileno(stdout));
    close(saved);

    if (fseek(fp, 0, SEEK_END) != 0)
    {
        fclose(fp);
        remove(path);
        return NULL;
    }
    long length = ftell(fp);
    if (length < 0)
    {
        fclose(fp);
        remove(path);
        return NULL;
    }
    rewind(fp);

    char *text = malloc((size_t)length + 1);
    if (text == NULL)
    {
        fclose(fp);
        remove(path);
        return NULL;
    }
    size_t read = fread(text, 1, (size_t)length, fp);
    text[read] = '\0';
    fclose(fp);
    remove(path);
    return text;
}

static void test_print(void)
{
    matrix *small = matrix_create(2, 2);
    const float values[] = {1.0f, 2.0f, 3.0f, 4.0f};
    fill_values(small, values);

    char *small_text = capture_print(small);
    const char *expected =
        "(2, 2)\n"
        "  1.0000   2.0000 \n"
        "  3.0000   4.0000 \n";
    check(small_text != NULL && strcmp(small_text, expected) == 0,
          "print writes the full small matrix");
    free(small_text);

    matrix *large = matrix_create(7, 9);
    matrix_fill(large, 1.5f);
    char *large_text = capture_print(large);
    check(large_text != NULL && strstr(large_text, "(7, 9)\n") == large_text,
          "print starts with the full shape");
    check(large_text != NULL && strstr(large_text, "...") != NULL,
          "print truncates a matrix larger than 6x8");
    free(large_text);

    matrix_free(small);
    matrix_free(large);
}

static void test_add(void)
{
    matrix *a = matrix_create(2, 2);
    matrix *b = matrix_create(2, 2);
    matrix *out = matrix_create(2, 2);
    const float a_values[] = {1.0f, -2.0f, 3.5f, 4.0f};
    const float b_values[] = {5.0f, 2.0f, -1.5f, 0.5f};
    fill_values(a, a_values);
    fill_values(b, b_values);

    matrix_add(a, b, out);
    expect_float(out->data[0], 6.0f, "add (0, 0)");
    expect_float(out->data[1], 0.0f, "add (0, 1)");
    expect_float(out->data[2], 2.0f, "add (1, 0)");
    expect_float(out->data[3], 4.5f, "add (1, 1)");

    matrix_free(a);
    matrix_free(b);
    matrix_free(out);
}

static void test_scale(void)
{
    matrix *a = matrix_create(1, 3);
    matrix *out = matrix_create(1, 3);
    const float values[] = {1.5f, -2.0f, 0.0f};
    fill_values(a, values);

    matrix_scale(a, 3, out);
    expect_float(out->data[0], 4.5f, "scale by 3, first element");
    expect_float(out->data[1], -6.0f, "scale by 3, second element");
    expect_float(out->data[2], 0.0f, "scale by 3, zero stays zero");

    matrix_scale(a, -1, out);
    expect_float(out->data[0], -1.5f, "scale by -1 flips the sign");

    matrix_free(a);
    matrix_free(out);
}

static void test_mul_elementwise(void)
{
    matrix *a = matrix_create(2, 3);
    matrix *b = matrix_create(2, 3);
    matrix *out = matrix_create(2, 3);
    const float a_values[] = {1.0f, -2.0f, 3.0f, 4.0f, 0.5f, -1.0f};
    const float b_values[] = {2.0f, 3.0f, -1.0f, 0.5f, 4.0f, -8.0f};
    const float expected[] = {2.0f, -6.0f, -3.0f, 2.0f, 2.0f, 8.0f};
    fill_values(a, a_values);
    fill_values(b, b_values);

    matrix_mul_elementwise(a, b, out);
    int matches = 1;
    for (int i = 0; i < 6; i++)
    {
        if (!nearly_equal(out->data[i], expected[i]))
        {
            matches = 0;
        }
    }
    check(matches, "elementwise product on a non-square matrix");

    matrix_free(a);
    matrix_free(b);
    matrix_free(out);
}

static void test_transpose(void)
{
    matrix *a = matrix_create(2, 3);
    matrix *out = matrix_create(3, 2);
    const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float expected[] = {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f};
    fill_values(a, values);

    matrix_transpose(a, out);

    int transposed = 1;
    for (int i = 0; i < 6; i++)
    {
        if (!nearly_equal(out->data[i], expected[i]))
        {
            transposed = 0;
        }
    }
    check(transposed, "transpose turns 2x3 into 3x2");
    check(nearly_equal(a->data[0], 1.0f) && nearly_equal(a->data[5], 6.0f),
          "transpose leaves the source unchanged");
    check(out->rows == 3 && out->cols == 2, "transpose output keeps its swapped shape");

    matrix_free(a);
    matrix_free(out);
}

static void test_matmul(void)
{
    matrix *a = matrix_create(2, 3);
    matrix *b = matrix_create(3, 2);
    matrix *out = matrix_create(2, 2);
    const float a_values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float b_values[] = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    fill_values(a, a_values);
    fill_values(b, b_values);

    matrix_matmul(a, b, out);
    expect_float(matrix_get(out, 0, 0, true), 58.0f, "matmul (0, 0) is 58");
    expect_float(matrix_get(out, 0, 1, true), 64.0f, "matmul (0, 1) is 64");
    expect_float(matrix_get(out, 1, 0, true), 139.0f, "matmul (1, 0) is 139");
    expect_float(matrix_get(out, 1, 1, true), 154.0f, "matmul (1, 1) is 154");

    matrix_free(a);
    matrix_free(b);
    matrix_free(out);
}

/* Each name must call a function that exits. Returning is a failed case. */
static void run_fatal_case(const char *name)
{
    if (strcmp(name, "create_zero") == 0)
    {
        matrix_create(0, 3);
    }
    else if (strcmp(name, "create_negative") == 0)
    {
        matrix_create(-1, 2);
    }
    else if (strcmp(name, "set_out_of_bounds") == 0)
    {
        matrix *m = matrix_create(2, 2);
        matrix_set(m, 2, 0, 1.0f, true);
        matrix_free(m);
    }
    else if (strcmp(name, "get_out_of_bounds") == 0)
    {
        matrix *m = matrix_create(2, 2);
        (void)matrix_get(m, 0, -1, true);
        matrix_free(m);
    }
    else if (strcmp(name, "copy_shape") == 0)
    {
        matrix *src = matrix_create(2, 2);
        matrix *dst = matrix_create(2, 3);
        matrix_copy(dst, src);
        matrix_free(src);
        matrix_free(dst);
    }
    else if (strcmp(name, "add_shape") == 0)
    {
        matrix *a = matrix_create(2, 2);
        matrix *b = matrix_create(1, 2);
        matrix *out = matrix_create(2, 2);
        matrix_add(a, b, out);
        matrix_free(a);
        matrix_free(b);
        matrix_free(out);
    }
    else if (strcmp(name, "scale_shape") == 0)
    {
        matrix *a = matrix_create(2, 2);
        matrix *out = matrix_create(2, 1);
        matrix_scale(a, 2, out);
        matrix_free(a);
        matrix_free(out);
    }
    else if (strcmp(name, "elementwise_shape") == 0)
    {
        matrix *a = matrix_create(2, 2);
        matrix *b = matrix_create(2, 2);
        matrix *out = matrix_create(1, 1);
        matrix_mul_elementwise(a, b, out);
        matrix_free(a);
        matrix_free(b);
        matrix_free(out);
    }
    else if (strcmp(name, "transpose_shape") == 0)
    {
        matrix *a = matrix_create(2, 3);
        matrix *out = matrix_create(2, 3);
        matrix_transpose(a, out);
        matrix_free(a);
        matrix_free(out);
    }
    else if (strcmp(name, "matmul_shape") == 0)
    {
        matrix *a = matrix_create(2, 3);
        matrix *b = matrix_create(2, 2);
        matrix *out = matrix_create(2, 2);
        matrix_matmul(a, b, out);
        matrix_free(a);
        matrix_free(b);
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
    test_create_is_zero();
    test_set_and_get();
    test_fill();
    test_copy();
    test_rand_uniform();
    test_print();
    test_add();
    test_scale();
    test_mul_elementwise();
    test_transpose();
    test_matmul();
}

static void test_failures(const char *argv0)
{
    const char *cases[] = {
        "create_zero",
        "create_negative",
        "set_out_of_bounds",
        "get_out_of_bounds",
        "copy_shape",
        "add_shape",
        "scale_shape",
        "elementwise_shape",
        "transpose_shape",
        "matmul_shape",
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
