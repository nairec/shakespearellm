#include "model.h"
#include "activations.h"
#include "matrices.h"
#include "vocab.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <stdio.h>
#include <stdlib.h>

#define D 16
#define MODEL_FILE_MARK "SLM4"
#define MODEL_FILE_MARK_SIZE (sizeof(MODEL_FILE_MARK) - 1)

static int write_matrix(FILE *file, const matrix *m)
{
    size_t n = (size_t)m->rows * (size_t)m->cols;
    return fwrite(m->data, sizeof *m->data, n, file) == n;
}

static int read_matrix(FILE *file, matrix *m)
{
    size_t n = (size_t)m->rows * (size_t)m->cols;
    return fread(m->data, sizeof *m->data, n, file) == n;
}

static int write_attention(FILE *file, const attention_head *head)
{
    return write_matrix(file, &head->Wq) && write_matrix(file, &head->Wk) &&
           write_matrix(file, &head->Wv) && write_matrix(file, &head->Wo) &&
           write_matrix(file, &head->bq) && write_matrix(file, &head->bk) &&
           write_matrix(file, &head->bv) && write_matrix(file, &head->bo) &&
           write_matrix(file, &head->norm_scale) &&
           write_matrix(file, &head->norm_bias);
}

static int read_attention(FILE *file, attention_head *head)
{
    return read_matrix(file, &head->Wq) && read_matrix(file, &head->Wk) &&
           read_matrix(file, &head->Wv) && read_matrix(file, &head->Wo) &&
           read_matrix(file, &head->bq) && read_matrix(file, &head->bk) &&
           read_matrix(file, &head->bv) && read_matrix(file, &head->bo) &&
           read_matrix(file, &head->norm_scale) &&
           read_matrix(file, &head->norm_bias);
}

static void matrix_own(matrix *dst, int rows, int cols)
{
    matrix *created = matrix_create(rows, cols);
    *dst = *created;
    free(created);
}

static void matrix_release(matrix *m)
{
    free(m->data);
    m->data = NULL;
}

static void own_moment_pair(matrix *m, matrix *v, int rows, int cols)
{
    matrix_own(m, rows, cols);
    matrix_own(v, rows, cols);
}

static void matrix_accumulate(matrix *sum, const matrix *value)
{
    size_t n = (size_t)sum->rows * (size_t)sum->cols;
    for (size_t i = 0; i < n; i++)
        sum->data[i] += value->data[i];
}

static void update_parameter(matrix *p, const matrix *g, matrix *m, matrix *v,
                             float lr, int batch_size,
                             unsigned long long step, optimizer_kind opt)
{
    const size_t count = (size_t)p->rows * (size_t)p->cols;

    if (opt == OPTIMIZER_SGD)
    {
        for (size_t i = 0; i < count; i++)
        {
            p->data[i] -= lr * (g->data[i] / (float)batch_size);
        }
        return;
    }

    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float epsilon = 1e-8f;
    const float correction1 = 1.0f - powf(beta1, (float)step);
    const float correction2 = 1.0f - powf(beta2, (float)step);

    for (size_t i = 0; i < count; i++)
    {
        const float gradient = g->data[i] / (float)batch_size;

        m->data[i] = beta1 * m->data[i] + (1.0f - beta1) * gradient;
        v->data[i] = beta2 * v->data[i] + (1.0f - beta2) * gradient * gradient;

        const float corrected_m = m->data[i] / correction1;
        const float corrected_v = v->data[i] / correction2;
        p->data[i] -= lr * corrected_m / (sqrtf(corrected_v) + epsilon);
    }
}

static void model_zero_batch_gradients(Model *model)
{
    matrix_fill(&model->dw1, 0.0f);
    matrix_fill(&model->db1, 0.0f);
    matrix_fill(&model->dw2, 0.0f);
    matrix_fill(&model->db2, 0.0f);
    matrix_fill(&model->dE, 0.0f);
    attention_zero_gradients(&model->attention1);
    attention_zero_gradients(&model->attention2);
}

static void attention_head_create(attention_head *head, int context)
{
    head->C = (size_t)context;
    matrix_own(&head->Wq, D, D);
    matrix_own(&head->Wk, D, D);
    matrix_own(&head->Wv, D, D);
    matrix_own(&head->Wo, D, D);
    matrix_own(&head->bq, 1, D);
    matrix_own(&head->bk, 1, D);
    matrix_own(&head->bv, 1, D);
    matrix_own(&head->bo, 1, D);
    matrix_own(&head->scores, context, context);
    matrix_own(&head->attention, context, context);
    matrix_own(&head->norm_scale, 1, D);
    matrix_own(&head->norm_bias, 1, D);
    matrix_own(&head->dWq, D, D);
    matrix_own(&head->dWk, D, D);
    matrix_own(&head->dWv, D, D);
    matrix_own(&head->dWo, D, D);
    matrix_own(&head->dbq, 1, D);
    matrix_own(&head->dbk, 1, D);
    matrix_own(&head->dbv, 1, D);
    matrix_own(&head->dbo, 1, D);
    matrix_own(&head->dnorm_scale, 1, D);
    matrix_own(&head->dnorm_bias, 1, D);
    matrix_own(&head->Q, context, D);
    matrix_own(&head->K, context, D);
    matrix_own(&head->V, context, D);
    matrix_own(&head->context, context, D);
    matrix_own(&head->residual, context, D);
    matrix_own(&head->output, context, D);

    matrix_rand_uniform(&head->Wq, -0.1f, 0.1f);
    matrix_rand_uniform(&head->Wk, -0.1f, 0.1f);
    matrix_rand_uniform(&head->Wv, -0.1f, 0.1f);
    matrix_rand_uniform(&head->Wo, -0.1f, 0.1f);
    matrix_fill(&head->norm_scale, 1.0f);
    matrix_fill(&head->norm_bias, 0.0f);
}

static void attention_head_free(attention_head *head)
{
    matrix_release(&head->Wq);
    matrix_release(&head->Wk);
    matrix_release(&head->Wv);
    matrix_release(&head->Wo);
    matrix_release(&head->bq);
    matrix_release(&head->bk);
    matrix_release(&head->bv);
    matrix_release(&head->bo);
    matrix_release(&head->scores);
    matrix_release(&head->attention);
    matrix_release(&head->norm_scale);
    matrix_release(&head->norm_bias);
    matrix_release(&head->dWq);
    matrix_release(&head->dWk);
    matrix_release(&head->dWv);
    matrix_release(&head->dWo);
    matrix_release(&head->dbq);
    matrix_release(&head->dbk);
    matrix_release(&head->dbv);
    matrix_release(&head->dbo);
    matrix_release(&head->dnorm_scale);
    matrix_release(&head->dnorm_bias);
    matrix_release(&head->Q);
    matrix_release(&head->K);
    matrix_release(&head->V);
    matrix_release(&head->context);
    matrix_release(&head->residual);
    matrix_release(&head->output);
}

Model *model_create(int vocab_size, int context_size, int hidden_size)
{
    if (vocab_size <= 0 || context_size <= 0 || hidden_size <= 0)
    {
        fprintf(stderr, "model_create: invalid dimensions V=%d C=%d H=%d\n",
                vocab_size, context_size, hidden_size);
        exit(EXIT_FAILURE);
    }

    if (context_size > 0 && vocab_size > (1 << 30) / context_size)
    {
        fprintf(stderr, "model_create: C * V overflows\n");
        exit(EXIT_FAILURE);
    }

    int input = context_size * D;
    Model *model = malloc(sizeof *model);
    if (model == NULL)
    {
        fprintf(stderr, "model_create: failed to allocate model\n");
        exit(EXIT_FAILURE);
    }

    model->vocab_size = vocab_size;
    model->context = context_size;
    model->hidden = hidden_size;
    model->optimizer = OPTIMIZER_SGD;
    model->adam_step = 0;

    attention_head_create(&model->attention1, context_size);
    attention_head_create(&model->attention2, context_size);

    matrix_own(&model->E, vocab_size, D);
    matrix_own(&model->dE, vocab_size, D);
    matrix_own(&model->w1, input, hidden_size);
    matrix_own(&model->dw1, input, hidden_size);
    matrix_own(&model->step_dw1, input, hidden_size);
    matrix_own(&model->b1, 1, hidden_size);
    matrix_own(&model->db1, 1, hidden_size);
    matrix_own(&model->step_db1, 1, hidden_size);
    matrix_own(&model->w2, hidden_size, vocab_size);
    matrix_own(&model->dw2, hidden_size, vocab_size);
    matrix_own(&model->step_dw2, hidden_size, vocab_size);
    matrix_own(&model->b2, 1, vocab_size);
    matrix_own(&model->db2, 1, vocab_size);
    matrix_own(&model->step_db2, 1, vocab_size);
    matrix_own(&model->step_dE, vocab_size, D);

    own_moment_pair(&model->mE, &model->vE, vocab_size, D);
    own_moment_pair(&model->mw2, &model->vw2, hidden_size, vocab_size);
    own_moment_pair(&model->mw1, &model->vw1, input, hidden_size);
    own_moment_pair(&model->mb1, &model->vb1, 1, hidden_size);
    own_moment_pair(&model->mb2, &model->vb2, 1, vocab_size);
    own_moment_pair(&model->mWq1, &model->vWq1, D, D);
    own_moment_pair(&model->mWk1, &model->vWk1, D, D);
    own_moment_pair(&model->mWv1, &model->vWv1, D, D);
    own_moment_pair(&model->mWo1, &model->vWo1, D, D);
    own_moment_pair(&model->mbq1, &model->vbq1, 1, D);
    own_moment_pair(&model->mbk1, &model->vbk1, 1, D);
    own_moment_pair(&model->mbv1, &model->vbv1, 1, D);
    own_moment_pair(&model->mbo1, &model->vbo1, 1, D);
    own_moment_pair(&model->mnorm_scale1, &model->vnorm_scale1, 1, D);
    own_moment_pair(&model->mnorm_bias1, &model->vnorm_bias1, 1, D);
    own_moment_pair(&model->mWq2, &model->vWq2, D, D);
    own_moment_pair(&model->mWk2, &model->vWk2, D, D);
    own_moment_pair(&model->mWv2, &model->vWv2, D, D);
    own_moment_pair(&model->mWo2, &model->vWo2, D, D);
    own_moment_pair(&model->mbq2, &model->vbq2, 1, D);
    own_moment_pair(&model->mbk2, &model->vbk2, 1, D);
    own_moment_pair(&model->mbv2, &model->vbv2, 1, D);
    own_moment_pair(&model->mbo2, &model->vbo2, 1, D);
    own_moment_pair(&model->mnorm_scale2, &model->vnorm_scale2, 1, D);
    own_moment_pair(&model->mnorm_bias2, &model->vnorm_bias2, 1, D);

    matrix_own(&model->x, 1, input);
    matrix_own(&model->input_sequence, context_size, D);
    matrix_own(&model->dx_sequence, context_size, D);
    matrix_own(&model->dinput_sequence, context_size, D);
    matrix_own(&model->dx, 1, input);
    matrix_own(&model->z1, 1, hidden_size);
    matrix_own(&model->dz1, 1, hidden_size);
    matrix_own(&model->h, 1, hidden_size);
    matrix_own(&model->dh, 1, hidden_size);
    matrix_own(&model->z2, 1, vocab_size);
    matrix_own(&model->dz2, 1, vocab_size);
    matrix_own(&model->probs, 1, vocab_size);

    matrix_own(&model->h_transposed, hidden_size, 1);
    matrix_own(&model->w1_transposed, hidden_size, input);
    matrix_own(&model->w2_transposed, vocab_size, hidden_size);
    matrix_own(&model->x_transposed, input, 1);

    matrix_rand_uniform(&model->E, -0.1f, 0.1f);
    matrix_fill(&model->dE, 0.0f);
    matrix_fill(&model->dw1, 0.0f);
    matrix_fill(&model->db1, 0.0f);
    matrix_fill(&model->dw2, 0.0f);
    matrix_fill(&model->db2, 0.0f);
    matrix_rand_uniform(&model->w1, -0.1f, 0.1f);
    matrix_rand_uniform(&model->w2, -0.1f, 0.1f);

    printf("entrada %d\n", input);
    printf("W1 (%d, %d)\n", model->w1.rows, model->w1.cols);
    printf("W2 (%d, %d)\n", model->w2.rows, model->w2.cols);

    return model;
}

void model_free(Model *model)
{
    if (model == NULL)
    {
        return;
    }

    attention_head_free(&model->attention1);
    attention_head_free(&model->attention2);

    matrix_release(&model->w1);
    matrix_release(&model->dw1);
    matrix_release(&model->step_dw1);
    matrix_release(&model->E);
    matrix_release(&model->dE);
    matrix_release(&model->b1);
    matrix_release(&model->db1);
    matrix_release(&model->step_db1);
    matrix_release(&model->w2);
    matrix_release(&model->dw2);
    matrix_release(&model->step_dw2);
    matrix_release(&model->b2);
    matrix_release(&model->db2);
    matrix_release(&model->step_db2);
    matrix_release(&model->step_dE);
    matrix *moments[] = {
        &model->mE, &model->vE, &model->mw2, &model->vw2,
        &model->mw1, &model->vw1, &model->mb1, &model->vb1,
        &model->mb2, &model->vb2,
        &model->mWq1, &model->vWq1, &model->mWk1, &model->vWk1,
        &model->mWv1, &model->vWv1, &model->mWo1, &model->vWo1,
        &model->mbq1, &model->vbq1, &model->mbk1, &model->vbk1,
        &model->mbv1, &model->vbv1, &model->mbo1, &model->vbo1,
        &model->mnorm_scale1, &model->vnorm_scale1,
        &model->mnorm_bias1, &model->vnorm_bias1,
        &model->mWq2, &model->vWq2, &model->mWk2, &model->vWk2,
        &model->mWv2, &model->vWv2, &model->mWo2, &model->vWo2,
        &model->mbq2, &model->vbq2, &model->mbk2, &model->vbk2,
        &model->mbv2, &model->vbv2, &model->mbo2, &model->vbo2,
        &model->mnorm_scale2, &model->vnorm_scale2,
        &model->mnorm_bias2, &model->vnorm_bias2
    };
    for (size_t i = 0; i < sizeof moments / sizeof moments[0]; i++)
        matrix_release(moments[i]);
    matrix_release(&model->x);
    matrix_release(&model->input_sequence);
    matrix_release(&model->dx_sequence);
    matrix_release(&model->dinput_sequence);
    matrix_release(&model->dx);
    matrix_release(&model->z1);
    matrix_release(&model->dz1);
    matrix_release(&model->h);
    matrix_release(&model->dh);
    matrix_release(&model->z2);
    matrix_release(&model->dz2);
    matrix_release(&model->probs);
    matrix_release(&model->h_transposed);
    matrix_release(&model->w1_transposed);
    matrix_release(&model->w2_transposed);
    matrix_release(&model->x_transposed);
    free(model);
}

void model_forward(Model *model, matrix *one_hot_x)
{
    matrix sequence = {model->context, D, one_hot_x->data};
    matrix_copy(&model->input_sequence, &sequence);
    attention_forward(&model->attention1, &sequence, &model->attention1.output);
    attention_forward(&model->attention2, &model->attention1.output,
                      &model->attention2.output);

    /* The existing dense classifier consumes the attended sequence. */
    matrix attended_flat = {1, model->context * D,
                            model->attention2.output.data};
    matrix_copy(&model->x, &attended_flat);

    // z1 = x * w1 + b1
    matrix_matmul(&model->x, &model->w1, &model->z1);
    matrix_add(&model->z1, &model->b1, &model->z1);

    // h = ReLU(z1)
    relu(&model->z1, &model->h);

    // z2 = h * w2 + b2
    matrix_matmul(&model->h, &model->w2, &model->z2);
    matrix_add(&model->z2, &model->b2, &model->z2);

    activations_softmax(&model->z2, &model->probs);
}

float model_loss(Model *model, int target_id)
{
   return -logf(model->probs.data[target_id]);
}

float model_forward_loss(Model *model, matrix *one_hot_x, int target_id)
{
    model_forward(model, one_hot_x);
    return model_loss(model, target_id);
}

void model_compute_step(Model *model, int target_id, int* input_ids)
{

    // ------ Compute gradients ------
    matrix_copy(&model->dz2, &model->probs);
    model->dz2.data[target_id] -= 1.0f;

    matrix_transpose(&model->h, &model->h_transposed);
    matrix_matmul(&model->h_transposed, &model->dz2, &model->step_dw2);

    matrix_transpose(&model->w2, &model->w2_transposed);
    matrix_matmul(&model->dz2, &model->w2_transposed, &model->dh);
    relu_grad(&model->z1, &model->dz1);
    matrix_mul_elementwise(&model->dh, &model->dz1, &model->dh);

    matrix_transpose(&model->x, &model->x_transposed);
    matrix_matmul(&model->x_transposed, &model->dh, &model->step_dw1);

    /* dx = dh * W1^T, then each chunk of D is the gradient of that embedding row. */
    matrix_transpose(&model->w1, &model->w1_transposed);
    matrix_matmul(&model->dh, &model->w1_transposed, &model->dx);

    matrix output_grad_sequence = {model->context, D, model->dx.data};
    attention_backward(&model->attention2, &model->attention1.output,
                       &output_grad_sequence, &model->dx_sequence);
    attention_backward(&model->attention1, &model->input_sequence,
                       &model->dx_sequence, &model->dinput_sequence);

    matrix_fill(&model->step_dE, 0.0f);
    for (int t = 0; t < model->context; t++)
    {
        int id = input_ids[t];
        for (int k = 0; k < D; k++)
        {
            model->step_dE.data[id * D + k] +=
                model->dinput_sequence.data[t * D + k];
        }
    }

    /* dh holds dL/dz1 after the ReLU mask, so it is the b1 gradient. */
    matrix_copy(&model->step_db1, &model->dh);
    matrix_copy(&model->step_db2, &model->dz2);

    /* Accumulate this window's gradients; descent happens once per batch. */
    matrix_accumulate(&model->dw1, &model->step_dw1);
    matrix_accumulate(&model->db1, &model->step_db1);
    matrix_accumulate(&model->dw2, &model->step_dw2);
    matrix_accumulate(&model->db2, &model->step_db2);
    matrix_accumulate(&model->dE, &model->step_dE);
}

void model_compute_descent(Model *model, float lr, int batch_size)
{
    if (batch_size <= 0)
    {
        fprintf(stderr, "model_compute_descent: batch_size must be positive\n");
        return;
    }
    if (model->optimizer == OPTIMIZER_ADAM)
    {
        model->adam_step++;
    }
    unsigned long long step = model->adam_step;
    update_parameter(&model->w1, &model->dw1, &model->mw1, &model->vw1,
                     lr, batch_size, step, model->optimizer);
    update_parameter(&model->b1, &model->db1, &model->mb1, &model->vb1,
                     lr, batch_size, step, model->optimizer);
    update_parameter(&model->w2, &model->dw2, &model->mw2, &model->vw2,
                     lr, batch_size, step, model->optimizer);
    update_parameter(&model->b2, &model->db2, &model->mb2, &model->vb2,
                     lr, batch_size, step, model->optimizer);
    update_parameter(&model->E, &model->dE, &model->mE, &model->vE,
                     lr, batch_size, step, model->optimizer);

    update_parameter(&model->attention1.Wq, &model->attention1.dWq,
                     &model->mWq1, &model->vWq1, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention1.Wk, &model->attention1.dWk,
                     &model->mWk1, &model->vWk1, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention1.Wv, &model->attention1.dWv,
                     &model->mWv1, &model->vWv1, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention1.Wo, &model->attention1.dWo,
                     &model->mWo1, &model->vWo1, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention1.bq, &model->attention1.dbq,
                     &model->mbq1, &model->vbq1, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention1.bk, &model->attention1.dbk,
                     &model->mbk1, &model->vbk1, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention1.bv, &model->attention1.dbv,
                     &model->mbv1, &model->vbv1, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention1.bo, &model->attention1.dbo,
                     &model->mbo1, &model->vbo1, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention1.norm_scale, &model->attention1.dnorm_scale,
                     &model->mnorm_scale1, &model->vnorm_scale1, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention1.norm_bias, &model->attention1.dnorm_bias,
                     &model->mnorm_bias1, &model->vnorm_bias1, lr, batch_size, step, model->optimizer);

    update_parameter(&model->attention2.Wq, &model->attention2.dWq,
                     &model->mWq2, &model->vWq2, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention2.Wk, &model->attention2.dWk,
                     &model->mWk2, &model->vWk2, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention2.Wv, &model->attention2.dWv,
                     &model->mWv2, &model->vWv2, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention2.Wo, &model->attention2.dWo,
                     &model->mWo2, &model->vWo2, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention2.bq, &model->attention2.dbq,
                     &model->mbq2, &model->vbq2, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention2.bk, &model->attention2.dbk,
                     &model->mbk2, &model->vbk2, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention2.bv, &model->attention2.dbv,
                     &model->mbv2, &model->vbv2, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention2.bo, &model->attention2.dbo,
                     &model->mbo2, &model->vbo2, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention2.norm_scale, &model->attention2.dnorm_scale,
                     &model->mnorm_scale2, &model->vnorm_scale2, lr, batch_size, step, model->optimizer);
    update_parameter(&model->attention2.norm_bias, &model->attention2.dnorm_bias,
                     &model->mnorm_bias2, &model->vnorm_bias2, lr, batch_size, step, model->optimizer);
}

/* Compatibility helper for single-window callers and gradient checks. */
void model_step(Model *model, float lr, int target_id, int *input_ids)
{
    model_zero_batch_gradients(model);
    model_compute_step(model, target_id, input_ids);
    if (lr != 0.0f)
        model_compute_descent(model, lr, 1);
}

void model_train_steps(Model *model, corpus *corpus, int steps, float learning_rate, int log_every, int batch_size)
{
    if (batch_size <= 0)
    {
        fprintf(stderr, "model_train_steps: batch_size must be positive\n");
        return;
    }
    if (log_every == 0) log_every = 1;
    int input_ids[model->context];
    int target_id;
    float loss = 0.0f;
    float mean = 0.0f;
    matrix *input_vects = matrix_create(1, model->context * D);

    for (int i = 0; i < steps; i++)
    {
        for (int w = 0; w < batch_size; w++)
        {
            corpus_sample(corpus, model->context, input_ids, &target_id);

            /* Concatenate each context character's embedding row into the input vector. */
            for (int t = 0; t < model->context; t++)
            {
                int id = input_ids[t];
                for (int k = 0; k < D; k++)
                {
                    input_vects->data[t * D + k] = model->E.data[id * D + k];
                }
            }

            loss = model_forward_loss(model, input_vects, target_id);

            mean += loss;
            model_compute_step(model, target_id, input_ids);

            if ((i + 1) % log_every == 0)
            {
                fprintf(stdout, "step %d: loss %f\n", i, mean / log_every);
                if (!isfinite(mean))
                {
                    fprintf(stderr, "model_train_steps: NaN or infinite loss");
                    break;
                }
                mean = 0.0f;
            }
        }
        model_compute_descent(model, learning_rate, batch_size);
        model_zero_batch_gradients(model);
    }

    matrix_free(input_vects);
}

int model_save(Model *model, corpus *corpus, char *path)
{

    if (path == NULL)
    {
        fprintf(stderr, "model_save: path not specified\n");
        return 0;
    }

    FILE *file = NULL;
    if (fopen_s(&file, path, "wb") != 0 || file == NULL)
    {
        fprintf(stderr, "model_save: could not open %s\n", path);
        return 0;
    }

    int32_t dims[3] = {
        (int32_t)model->vocab_size,
        (int32_t)model->context,
        (int32_t)model->hidden
    };
    size_t e_n = (size_t)model->E.rows * (size_t)model->E.cols;

    /* SLM4 order: header, vocabulary, E, both attention blocks, MLP parameters. */
    int ok = fwrite(MODEL_FILE_MARK, 1, MODEL_FILE_MARK_SIZE, file) == MODEL_FILE_MARK_SIZE
        && fwrite(dims, sizeof(int32_t), 3, file) == 3
        && fwrite(corpus->chars, 1, (size_t)corpus->vocab_size, file) == (size_t)corpus->vocab_size
        && fwrite(model->E.data, sizeof(float), e_n, file) == e_n
        && write_attention(file, &model->attention1)
        && write_attention(file, &model->attention2)
        && write_matrix(file, &model->w1)
        && write_matrix(file, &model->b1)
        && write_matrix(file, &model->w2)
        && write_matrix(file, &model->b2);

    if (!ok)
    {
        fprintf(stderr, "model_save: short write to %s\n", path);
    }

    fclose(file);
    return ok;
}

void model_load(char *path, Model **model, corpus *corpus)
{
    if (model == NULL)
    {
        fprintf(stderr, "model_load: model not specified\n");
        return;
    }
    *model = NULL;

    if (path == NULL)
    {
        fprintf(stderr, "model_load: path not specified\n");
        return;
    }

    if (corpus == NULL)
    {
        fprintf(stderr, "model_load: corpus not specified\n");
        return;
    }


    FILE* file = NULL;
    if (fopen_s(&file, path, "rb") != 0 || file == NULL)
    {
        fprintf(stderr, "model_load: could not open %s\n", path);
        return;
    }

    char mark[MODEL_FILE_MARK_SIZE];
    if (fread(mark, 1, MODEL_FILE_MARK_SIZE, file) != MODEL_FILE_MARK_SIZE ||
        memcmp(mark, MODEL_FILE_MARK, MODEL_FILE_MARK_SIZE) != 0) {
        fprintf(stderr, "model_load: bad mark\n");
        fclose(file);
        return;
    }

    int32_t dims[3] = {0, 0, 0}; // {V, C, H}

    if (fread(dims, sizeof(int32_t), 3, file) != 3
        || dims[0] < 1 || dims[0] > 256
        || dims[1] < 1 || dims[2] < 1) {
        fprintf(stderr, "model_load: bad sizes\n");
        fclose(file);
        return;
    }

    Model* new_model = model_create(dims[0], dims[1], dims[2]);

    memset(corpus, 0, sizeof *corpus);
    corpus->vocab_size = (int)dims[0];
    for (int i = 0; i < 256; i++)
    {
        corpus->stoi[i] = -1;
    }

    if (fread(corpus->chars, sizeof(char), (size_t)corpus->vocab_size, file) != (size_t)corpus->vocab_size) {
        fprintf(stderr, "model_load: invalid chars set of loaded model\n");
        fclose(file);
        model_free(new_model);
        return;
    }

    for (int i = 0; i < corpus->vocab_size; i++)
    {
        corpus->stoi[corpus->chars[i]] = i;
    }

    size_t e_n = (size_t)new_model->E.rows * (size_t)new_model->E.cols;

    int ok = fread(new_model->E.data, sizeof(float), e_n, file) == e_n
        && read_attention(file, &new_model->attention1)
        && read_attention(file, &new_model->attention2)
        && read_matrix(file, &new_model->w1)
        && read_matrix(file, &new_model->b1)
        && read_matrix(file, &new_model->w2)
        && read_matrix(file, &new_model->b2);

    if (!ok)
    {
        model_free(new_model);
        fprintf(stderr, "model_load: invalid data loaded from %s\n", path);
        fclose(file);
        return;
    }

    fclose(file);
    *model = new_model;
}
