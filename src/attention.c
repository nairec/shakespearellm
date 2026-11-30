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

void attention_forward(attention_head *head, matrix *input, matrix *output)
{
    const int C = (int)head->C;
    const int D = head->Wq.cols;
    if (input->rows != C || input->cols != D ||
        output->rows != C || output->cols != D ||
        head->scores.rows != C || head->scores.cols != C ||
        head->attention.rows != C || head->attention.cols != C ||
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

    const float scale = 1.0f / sqrtf((float)D);

    /* scores[t, i] = dot(Q[t], K[i]) / sqrt(D), with causal masking. */
    for (int t = 0; t < C; t++)
    {
        for (int i = 0; i < C; i++)
        {
            if (i > t)
            {
                head->scores.data[t * head->scores.cols + i] = -INFINITY;
                continue;
            }

            float dot = 0.0f;
            for (int d = 0; d < D; d++)
            {
                dot += head->Q.data[t * D + d] * head->K.data[i * D + d];
            }
            head->scores.data[t * head->scores.cols + i] = dot * scale;
        }
    }

    /* Softmax each query row independently, preserving the causal mask. */
    for (int t = 0; t < C; t++)
    {
        matrix score_row = {1, head->scores.cols,
                            head->scores.data + t * head->scores.cols};
        matrix attention_row = {1, head->attention.cols,
                                head->attention.data + t * head->attention.cols};
        activations_softmax(&score_row, &attention_row);
    }

    /* context = attention * V; residual = input + context * Wo + bo. */
    matrix_matmul(&head->attention, &head->V, &head->context);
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
    if (input->rows != C || input->cols != D ||
        dout->rows != C || dout->cols != D ||
        dinput->rows != C || dinput->cols != D)
    {
        fprintf(stderr, "attention_backward: incompatible input or gradient shapes\n");
        exit(EXIT_FAILURE);
    }
    matrix_fill(dinput, 0.0f);

    const size_t n = (size_t)C * (size_t)D;
    const size_t nn = (size_t)C * (size_t)C;
    float *dresidual = calloc(n, sizeof *dresidual);
    float *dprojected = calloc(n, sizeof *dprojected);
    float *dcontext = calloc(n, sizeof *dcontext);
    float *dattention = calloc(nn, sizeof *dattention);
    float *dscores = calloc(nn, sizeof *dscores);
    float *dQ = calloc(n, sizeof *dQ);
    float *dK = calloc(n, sizeof *dK);
    float *dV = calloc(n, sizeof *dV);
    if (!dresidual || !dprojected || !dcontext || !dattention || !dscores ||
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

    /* context = attention * V */
    for (int t = 0; t < C; t++)
    {
        for (int i = 0; i < C; i++)
        {
            for (int d = 0; d < D; d++)
            {
                dattention[t * C + i] +=
                    dcontext[t * D + d] * head->V.data[i * D + d];
                dV[i * D + d] +=
                    head->attention.data[t * C + i] * dcontext[t * D + d];
            }
        }
    }

    /* Softmax Jacobian for each row; masked future entries stay zero. */
    for (int t = 0; t < C; t++)
    {
        float weighted_sum = 0.0f;
        for (int i = 0; i <= t; i++)
            weighted_sum += head->attention.data[t * C + i] *
                            dattention[t * C + i];
        for (int i = 0; i <= t; i++)
            dscores[t * C + i] = head->attention.data[t * C + i] *
                (dattention[t * C + i] - weighted_sum);
    }

    /* scores = Q * K^T / sqrt(D) */
    const float score_scale = 1.0f / sqrtf((float)D);
    for (int t = 0; t < C; t++)
    {
        for (int i = 0; i <= t; i++)
        {
            float grad = dscores[t * C + i] * score_scale;
            for (int d = 0; d < D; d++)
            {
                dQ[t * D + d] += grad * head->K.data[i * D + d];
                dK[i * D + d] += grad * head->Q.data[t * D + d];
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
    free(dattention);
    free(dscores);
    free(dQ);
    free(dK);
    free(dV);
}
