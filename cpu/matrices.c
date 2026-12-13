#include "matrices.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

matrix* matrix_create(int rows, int cols) 
{
    if (rows <= 0 || cols <= 0) 
    {
        fprintf(stderr, "matrix_create: invalid dimensions (%d, %d)\n", rows, cols);
        exit(EXIT_FAILURE);
    }

    size_t n = (size_t)rows * (size_t)cols;
    if (n / (size_t)cols != (size_t)rows)
    {
        fprintf(stderr, "matrix_create: rows * cols overflows\n");
        exit(EXIT_FAILURE);
    }

    matrix *m = malloc(sizeof(*m));
    if (m == NULL)
    {
        fprintf(stderr, "matrix_create: failed to allocate memory for matrix\n");
        exit(EXIT_FAILURE);
    }

    m->rows = rows;
    m->cols = cols;
    m->data = calloc(n, sizeof *m->data);
    if (m-> data == NULL)
    {
        fprintf(stderr, "matrix_create: failed to allocate memory for matrix contents\n");
        free(m);
        exit(EXIT_FAILURE);
    }

    return m;
}

void matrix_free(matrix* m)
{
    free(m->data);
    free(m);
}

void matrix_set(matrix *matrix, int row, int column, float value, bool safe_mode)
{
    if (safe_mode)
    {
        if (row >= matrix->rows || column >= matrix->cols || row < 0 || column < 0)
        {
            fprintf(stderr, "matrix_set: position out of bounds (%d, %d)\n", row, column);
            exit(EXIT_FAILURE);
        }
    }

    matrix->data[row * matrix->cols + column] = value;
}

float matrix_get(matrix *matrix, int row, int column, bool safe_mode)
{
    if (safe_mode)
    {
        if (row >= matrix->rows || column >= matrix->cols || row < 0 || column < 0)
        {
            fprintf(stderr, "matrix_get: position out of bounds (%d, %d)\n", row, column);
            exit(EXIT_FAILURE);
        }
    }

    return matrix->data[row * matrix->cols + column];
}

void matrix_fill(matrix *matrix, float value)
{
    size_t n = (size_t)matrix->rows * (size_t)matrix->cols;
    for (size_t i = 0; i < n; i++) {
        matrix->data[i] = value;
    }
}

void matrix_copy(matrix *dst, matrix *src)
{
    if (dst->rows != src->rows || dst->cols != src->cols) {
        fprintf(stderr,
            "matrix_copy: shapes differ, dst (%d, %d), src (%d, %d)\n",
            dst->rows, dst->cols, src->rows, src->cols);
        exit(EXIT_FAILURE);
    }
    size_t n = (size_t)src->rows * (size_t)src->cols;
    memcpy(dst->data, src->data, n * sizeof *src->data);
}

void matrix_rand_uniform(matrix *matrix, float low, float high)
{
    size_t n = (size_t)matrix->rows * (size_t)matrix->cols;
    for (size_t i = 0; i < n; i++)
    {
        matrix->data[i] = low + (high - low) * ((float)rand() / (float)RAND_MAX);
    }
}

void matrix_print(matrix *matrix)
{
    const int max_rows = 6;
    const int max_cols = 8;
    int rows = matrix->rows < max_rows ? matrix->rows : max_rows;
    int cols = matrix->cols < max_cols ? matrix->cols : max_cols;

    printf("(%d, %d)\n", matrix->rows, matrix->cols);
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            printf("%8.4f ", matrix->data[i * matrix->cols + j]);
        }
        if (matrix->cols > max_cols)
        {
            printf("...");
        }
        printf("\n");
    }
    if (matrix->rows > max_rows)
    {
        printf("...\n");
    }
}

void matrix_add(matrix *a, matrix *b, matrix *out)
{
    if (a->rows != b->rows || a->cols != b->cols || a->rows != out->rows || a->cols != out->cols)
    {
        fprintf(stderr, "matrix_add: matrices are not of equal shape in: (%d, %d) - (%d, %d), out: (%d, %d)\n", a->rows, a->cols, b->rows, b->cols, out->rows, out->cols);
        exit(EXIT_FAILURE);
    }

    size_t n = (size_t)a->rows * (size_t)a->cols;
    for (size_t i = 0; i < n; i++)
    {
        out->data[i] = a->data[i] + b->data[i];
    }
}

void matrix_scale(matrix *a, int factor, matrix *out)
{
    if (a->rows != out->rows || a->cols != out->cols)
    {
        fprintf(stderr, "matrix_scale: out (%d, %d), expected (%d, %d)\n", out->rows, out->cols, a->rows, a->cols);
        exit(EXIT_FAILURE);
    }
    size_t n = (size_t)a->rows * (size_t)a->cols;
    for (size_t i = 0; i < n; i++)
    {
        out->data[i] = a->data[i] * factor;
    }
}

void matrix_mul_elementwise(matrix *a, matrix *b, matrix *out)
{
    if (a->rows != b->rows || a->cols != b->cols ||
        out->rows != a->rows || out->cols != a->cols)
    {
        fprintf(stderr, "matrix_mul_elementwise: matrices are not of equal shape in: (%d, %d) - (%d, %d) out: (%d, %d)\n", a->rows, a->cols, b->rows, b->cols, out->rows, out->cols);
        exit(EXIT_FAILURE);
    }

    size_t n = (size_t)a->rows * (size_t)a->cols;
    for (size_t i = 0; i < n; i++)
    {
        out->data[i] = a->data[i] * b->data[i];
    }
}

void matrix_transpose(matrix *a, matrix *out)
{

    if (out->rows != a->cols || out->cols != a->rows)
    {
        fprintf(stderr,
            "matrix_transpose: out (%d, %d), expected (%d, %d)\n",
            out->rows, out->cols, a->cols, a->rows);
        exit(EXIT_FAILURE);
    }

    size_t cols = (size_t)a->cols;
    size_t rows = (size_t)a->rows;
    for (size_t i = 0; i < rows; i++)
    {
        for (size_t j = 0; j < cols; j++)
        {
            out->data[(size_t)j * rows + (size_t)i] = a->data[(size_t)i * cols + (size_t)j];
        }
    }
}

void matrix_matmul(matrix *a, matrix *b, matrix *out)
{
    if (a->cols != b->rows || out->rows != a->rows || out->cols != b->cols)
    {
        fprintf(stderr, "matrix_matmul: input and oputput matrices must be of compatible shapes for matrix multiplication. a: (%d, %d), b: (%d, %d), out: (%d, %d)\n", a->rows, a->cols, b->rows, b->cols, out->rows, out->cols);
        exit(EXIT_FAILURE);
    }
    
    size_t a_rows = a->rows;
    size_t a_cols = a->cols;
    size_t b_cols = b->cols;
    size_t out_cols = out->cols;

    for (size_t i = 0; i < a_rows; i ++)
    {
        for (size_t j = 0; j < b_cols; j++)
        {
            float aggregate = 0.0f;
            for (size_t k = 0; k < a_cols; k++)
            {
                aggregate += a->data[i * a_cols + k] * b->data[k * b_cols + j];
            }
            out->data[i * out_cols + j] = aggregate;
        }
    }
}

void matrix_mla(matrix *a, matrix *b, matrix *c, matrix *out)
{
    if (a->cols != b->rows ||
        (c->rows != 1 && c->rows != a->rows) || c->cols != b->cols ||
        out->rows != a->rows || out->cols != b->cols)
    {
        fprintf(stderr,
            "matrix_mla: incompatible shapes a (%d, %d), b (%d, %d), c (%d, %d), out (%d, %d)\n",
            a->rows, a->cols, b->rows, b->cols,
            c->rows, c->cols, out->rows, out->cols);
        exit(EXIT_FAILURE);
    }

    size_t a_rows = (size_t)a->rows;
    size_t a_cols = (size_t)a->cols;
    size_t b_cols = (size_t)b->cols;
    for (size_t i = 0; i < a_rows; i++)
    {
        for (size_t j = 0; j < b_cols; j++)
        {
            size_t c_index = c->rows == 1 ? j : i * b_cols + j;
            float value = c->data[c_index];
            for (size_t k = 0; k < a_cols; k++)
            {
                value += a->data[i * a_cols + k] *
                         b->data[k * b_cols + j];
            }
            out->data[i * b_cols + j] = value;
        }
    }
}
