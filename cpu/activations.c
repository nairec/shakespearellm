#include "activations.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Helper function for getting the max value of a tensor, used in activations_softmax() */
static float matrix_max(const matrix *m)
{
    size_t n = (size_t)m->rows * (size_t)m->cols;
    const float *data = m->data;
    float max = data[0];

    for (size_t i = 1; i < n; i++)
    {
        if (data[i] > max)
        {
            max = data[i];
        }
    }
    return max;
}

void relu(matrix *z, matrix *out)
{
    if (out->rows != z->rows || out->cols != z->cols)
    {
        fprintf(stderr, "relu: out (%d, %d), expected (%d, %d)\n",
            out->rows, out->cols, z->rows, z->cols);
        exit(EXIT_FAILURE);
    }

    size_t n = (size_t)z->rows * (size_t)z->cols;
    for (size_t i = 0; i < n; i++)
    {
        float elem = z->data[i];
        out->data[i] = elem > 0.0f ? elem : 0.0f;   
    }
}

void relu_grad(matrix *z, matrix *out)
{
    if (out->rows != z->rows || out->cols != z->cols)
    {
        fprintf(stderr, "relu_grad: out (%d, %d), expected (%d, %d)\n",
            out->rows, out->cols, z->rows, z->cols);
        exit(EXIT_FAILURE);
    }

    size_t n = (size_t)z->rows * (size_t)z->cols;
    for (size_t i = 0; i < n; i++)
    {
        float elem = z->data[i];
        out->data[i] = elem > 0.0f ? 1 : 0.0f;   
    }
}

void activations_softmax(matrix *logits, matrix *out)
{
    if (out->rows != logits->rows || out->cols != logits->cols)
    {
        fprintf(stderr, "activations_softmax: out (%d, %d), expected (%d, %d)\n",
            out->rows, out->cols, logits->rows, logits->cols);
        exit(EXIT_FAILURE);
    }

    size_t n = (size_t)logits->rows * (size_t)logits->cols;
    float max = matrix_max(logits);
    
    // Calculate the sum of exp(z_j - m) and stores exp(z_j) on out
    float sum = 0;
    for (size_t i = 0; i < n; i++)
    {
        float exponent = exp(logits->data[i] - max);
        out->data[i] = exponent;
        sum += exponent;
    }

    for (size_t i = 0; i < n; i++)
    {
        out->data[i] /= sum;
    }
}