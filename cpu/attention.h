#include "matrices.h"
#include <stddef.h>

typedef struct {
    size_t C; /* size of context */
    int num_heads;

    matrix Wq; /* Query weights matrix (D, D) */
    matrix Wk; /* Key weight matrix (D, D) */
    matrix Wv; /* Value weight matrix (D, D) */
    matrix Wo; /* Output projection matrix (D, D) */
    matrix output; /* Output sequence cache (C, D) */

    matrix bq; /* bias of query matrix */
    matrix bk; /* bias of key matrix */
    matrix bv; /* bias of value matrix */
    matrix bo; /* bias of output matrix */

    matrix scores; /* (num_heads * C, C), one C x C slice per head */
    matrix attention; /* Same shape as scores, after per-head softmax. */

    matrix norm_scale; /* gamma (scale), (1, D) */
    matrix norm_bias; /* beta (bias), (1, D)*/

    /* Batch-accumulated parameter gradients. */
    matrix dWq, dWk, dWv, dWo;
    matrix dbq, dbk, dbv, dbo;
    matrix dnorm_scale, dnorm_bias;

    /* Intermediate activations of Q, K and V */
    matrix Q;
    matrix K;
    matrix V;
    matrix context; /* attention * V, (C, D) */
    matrix residual; /* input + projected, (C, D) */

} attention_head;

void attention_forward(attention_head* head, matrix* input, matrix* output);
void attention_backward(attention_head* head, matrix* input, const matrix* dout, matrix* dinput);
void attention_zero_gradients(attention_head *head);
void attention_apply_descent(attention_head *head, float learning_rate, int batch_size);
