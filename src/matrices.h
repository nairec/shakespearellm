#ifndef MATRICES_H
#define MATRICES_H

#include <stdbool.h>

typedef struct {
    int rows;
    int cols;
    float *data;
} matrix;

matrix* matrix_create(int rows, int cols);

void matrix_free(matrix *m);

void matrix_set(matrix* matrix, int row, int column, float value, bool safe_mode);
float matrix_get(matrix* matrix, int row, int column, bool safe_mode);

void matrix_fill(matrix* matrix, float value);

void matrix_copy(matrix* dst, matrix* src);

void matrix_rand_uniform(matrix* matrix, float low, float high);

void matrix_print(matrix* matrix);

void matrix_add(matrix* a, matrix* b, matrix* out);

void matrix_scale(matrix* a, int factor, matrix* out);

void matrix_mul_elementwise(matrix* a, matrix* b, matrix* out);

void matrix_transpose(matrix* a, matrix* out);

void matrix_matmul(matrix* a, matrix* b, matrix* out);

/* Computes out = a * b + c. */
void matrix_mla(matrix* a, matrix* b, matrix* c, matrix* out);

#endif
