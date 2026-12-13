#include "attention.h"
#include "activations.h"
#include "matrices.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void subtract_scaled(matrix *weight, const matrix *gradient,
                            float scale)
{
    size_t n = (size_t)weight->rows * (size_t)weight->cols;
    for (size_t i = 0; i < n; i++)
        weight->data[i] -= scale * gradient->data[i];
}

void attention_zero_gradients(attention_head *head)
{
    matrix_fill(&head->dWq, 0.0f);
    matrix_fill(&head->dWk, 0.0f);
    matrix_fill(&head->dWv, 0.0f);
    matrix_fill(&head->dWo, 0.0f);
    matrix_fill(&head->dbq, 0.0f);
    matrix_fill(&head->dbk, 0.0f);
    matrix_fill(&head->dbv, 0.0f);
    matrix_fill(&head->dbo, 0.0f);
    matrix_fill(&head->dnorm_scale, 0.0f);
    matrix_fill(&head->dnorm_bias, 0.0f);
}

void attention_apply_descent(attention_head *head, float learning_rate,
                             int batch_size)
{
    if (batch_size <= 0)
    {
        fprintf(stderr, "attention_apply_descent: batch_size must be positive\n");
        exit(EXIT_FAILURE);
    }
    const float step = learning_rate / (float)batch_size;
    subtract_scaled(&head->Wq, &head->dWq, step);
    subtract_scaled(&head->Wk, &head->dWk, step);
    subtract_scaled(&head->Wv, &head->dWv, step);
    subtract_scaled(&head->Wo, &head->dWo, step);
    subtract_scaled(&head->bq, &head->dbq, step);
    subtract_scaled(&head->bk, &head->dbk, step);
    subtract_scaled(&head->bv, &head->dbv, step);
    subtract_scaled(&head->bo, &head->dbo, step);
    subtract_scaled(&head->norm_scale, &head->dnorm_scale, step);
    subtract_scaled(&head->norm_bias, &head->dnorm_bias, step);
}

/* Distribute the remainder across the first heads so every channel is used. */
static int head_start(int D, int heads, int h)
{
    int extra = D % heads;
    return h * (D / heads) + (h < extra ? h : extra);
}

void attention_forward(attention_head *head, matrix *input, matrix *output)
{
    const int C = (int)head->C;
    const int D = head->Wq.cols;
    const int heads = head->num_heads;
    if (heads <= 0 || heads > D ||
        input->rows != C || input->cols != D ||
        output->rows != C || output->cols != D ||
        head->scores.rows != heads * C || head->scores.cols != C ||
        head->attention.rows != heads * C || head->attention.cols != C ||
        head->norm_scale.rows != 1 || head->norm_scale.cols != D ||
        head->norm_bias.rows != 1 || head->norm_bias.cols != D ||
        head->residual.rows != C || head->residual.cols != D)
    {
        fprintf(stderr, "attention_forward: incompatible input, output, or normalization shapes\n");
        exit(EXIT_FAILURE);
    }
    matrix_mla(input, &head->Wq, &head->bq, &head->Q);
    matrix_mla(input, &head->Wk, &head->bk, &head->K);
    matrix_mla(input, &head->Wv, &head->bv, &head->V);

    /* Each head uses a slice of the projected Q, K, and V columns. */
    for (int h = 0; h < heads; h++)
    {
        const int start = head_start(D, heads, h);
        const int end = head_start(D, heads, h + 1);
        const float scale = 1.0f / sqrtf((float)(end - start));
        for (int t = 0; t < C; t++)
        {
            size_t row = ((size_t)h * C + t) * C;
            matrix scores = {1, C, head->scores.data + row};
            matrix weights = {1, C, head->attention.data + row};
            for (int i = 0; i <= t; i++)
            {
                float dot = 0.0f;
                for (int d = start; d < end; d++)
                    dot += head->Q.data[t * D + d] * head->K.data[i * D + d];
                scores.data[i] = dot * scale;
            }
            for (int i = t + 1; i < C; i++)
                scores.data[i] = -INFINITY;
            activations_softmax(&scores, &weights);
            for (int d = start; d < end; d++)
            {
                float sum = 0.0f;
                for (int i = 0; i <= t; i++)
                    sum += weights.data[i] * head->V.data[i * D + d];
                head->context.data[t * D + d] = sum;
            }
        }
    }

    /* The head outputs are already concatenated in context's columns. */
    matrix_mla(&head->context, &head->Wo, &head->bo, &head->residual);

    for (int t = 0; t < C; t++)
    {
        float mean = 0.0f;
        for (int d = 0; d < D; d++)
        {
            int index = t * D + d;
            head->residual.data[index] += input->data[index];
            mean += head->residual.data[index];
        }
        mean /= (float)D;

        float variance = 0.0f;
        for (int d = 0; d < D; d++)
        {
            float centered = head->residual.data[t * D + d] - mean;
            variance += centered * centered;
        }
        variance /= (float)D;
        float inv_std = 1.0f / sqrtf(variance + 1e-5f);

        for (int d = 0; d < D; d++)
        {
            int index = t * D + d;
            float normalized = (head->residual.data[index] - mean) * inv_std;
            output->data[index] = normalized * head->norm_scale.data[d]
                                + head->norm_bias.data[d];
        }
    }
}

void attention_backward(attention_head *head, matrix *input,
                        const matrix *dout, matrix *dinput)
{
    const int C = (int)head->C;
    const int D = head->Wq.cols;
    const int heads = head->num_heads;
    if (heads <= 0 || heads > D ||
        input->rows != C || input->cols != D ||
        dout->rows != C || dout->cols != D ||
        dinput->rows != C || dinput->cols != D)
    {
        fprintf(stderr, "attention_backward: incompatible input or gradient shapes\n");
        exit(EXIT_FAILURE);
    }
    matrix_fill(dinput, 0.0f);

    const size_t n = (size_t)C * (size_t)D;
    float *dresidual = calloc(n, sizeof *dresidual);
    float *dprojected = calloc(n, sizeof *dprojected);
    float *dcontext = calloc(n, sizeof *dcontext);
    float *dweights = malloc((size_t)C * sizeof *dweights);
    float *dQ = calloc(n, sizeof *dQ);
    float *dK = calloc(n, sizeof *dK);
    float *dV = calloc(n, sizeof *dV);
    if (!dresidual || !dprojected || !dcontext || !dweights ||
        !dQ || !dK || !dV)
    {
        fprintf(stderr, "attention_backward: failed to allocate gradient scratch\n");
        exit(EXIT_FAILURE);
    }

    /* Layer norm backward, row by row. Reconstruct normalized residual xhat. */
    for (int t = 0; t < C; t++)
    {
        float mean = 0.0f;
        for (int d = 0; d < D; d++)
            mean += head->residual.data[t * D + d];
        mean /= (float)D;

        float variance = 0.0f;
        for (int d = 0; d < D; d++)
        {
            float centered = head->residual.data[t * D + d] - mean;
            variance += centered * centered;
        }
        variance /= (float)D;
        float inv_std = 1.0f / sqrtf(variance + 1e-5f);
        float sum_dxhat = 0.0f;
        float sum_dxhat_xhat = 0.0f;

        for (int d = 0; d < D; d++)
        {
            int index = t * D + d;
            float xhat = (head->residual.data[index] - mean) * inv_std;
            float dxhat = dout->data[index] * head->norm_scale.data[d];
            head->dnorm_scale.data[d] += dout->data[index] * xhat;
            head->dnorm_bias.data[d] += dout->data[index];
            sum_dxhat += dxhat;
            sum_dxhat_xhat += dxhat * xhat;
            dprojected[index] = 0.0f; /* assigned after this row's sums */
        }

        for (int d = 0; d < D; d++)
        {
            int index = t * D + d;
            float xhat = (head->residual.data[index] - mean) * inv_std;
            float dxhat = dout->data[index] * head->norm_scale.data[d];
            dresidual[index] = (inv_std / (float)D) *
                ((float)D * dxhat - sum_dxhat - xhat * sum_dxhat_xhat);
            dprojected[index] = dresidual[index];
        }
    }

    /* projected = context * Wo + bo */
    for (int t = 0; t < C; t++)
    {
        for (int d = 0; d < D; d++)
        {
            float grad = dprojected[t * D + d];
            head->dbo.data[d] += grad;
            for (int k = 0; k < D; k++)
            {
                head->dWo.data[k * D + d] +=
                    head->context.data[t * D + k] * grad;
                dcontext[t * D + k] += grad * head->Wo.data[k * D + d];
            }
        }
    }

    /* Differentiate each head's weighted sum, softmax, and scaled dot product. */
    for (int h = 0; h < heads; h++)
    {
        const int start = head_start(D, heads, h);
        const int end = head_start(D, heads, h + 1);
        const float score_scale = 1.0f / sqrtf((float)(end - start));
        for (int t = 0; t < C; t++)
        {
            const float *weights = head->attention.data + ((size_t)h * C + t) * C;
            float weighted_sum = 0.0f;
            for (int i = 0; i <= t; i++)
            {
                float grad = 0.0f;
                for (int d = start; d < end; d++)
                {
                    grad += dcontext[t * D + d] * head->V.data[i * D + d];
                    dV[i * D + d] += weights[i] * dcontext[t * D + d];
                }
                dweights[i] = grad;
                weighted_sum += weights[i] * grad;
            }
            for (int i = 0; i <= t; i++)
            {
                float grad = weights[i] * (dweights[i] - weighted_sum) * score_scale;
                for (int d = start; d < end; d++)
                {
                    dQ[t * D + d] += grad * head->K.data[i * D + d];
                    dK[i * D + d] += grad * head->Q.data[t * D + d];
                }
            }
        }
    }

    /* Backpropagate Q, K, V projections and add their input gradients
       to the residual path's gradient. */
    for (int t = 0; t < C; t++)
    {
        for (int d = 0; d < D; d++)
        {
            float grads[3] = {dQ[t * D + d], dK[t * D + d], dV[t * D + d]};
            for (int p = 0; p < 3; p++)
            {
                matrix *weights = p == 0 ? &head->Wq : (p == 1 ? &head->Wk : &head->Wv);
                matrix *weight_grad = p == 0 ? &head->dWq : (p == 1 ? &head->dWk : &head->dWv);
                matrix *bias_grad = p == 0 ? &head->dbq : (p == 1 ? &head->dbk : &head->dbv);
                bias_grad->data[d] += grads[p];
                for (int k = 0; k < D; k++)
                {
                    weight_grad->data[k * D + d] += input->data[t * D + k] * grads[p];
                    dinput->data[t * D + k] += grads[p] * weights->data[k * D + d];
                }
            }
        }
    }

    /* Add the skip connection's gradient and accumulate it into dinput. */
    for (size_t i = 0; i < n; i++)
        dinput->data[i] += dresidual[i];

    free(dresidual);
    free(dprojected);
    free(dcontext);
    free(dweights);
    free(dQ);
    free(dK);
    free(dV);
}
