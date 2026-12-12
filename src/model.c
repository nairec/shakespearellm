#include "model.h"
#include "activations.h"
#include "matrices.h"
#include "vocab.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

#define D 16
#define MODEL_FILE_MARK_LEGACY "SLM5"
#define MODEL_FILE_MARK_POSITIONAL "SLM6"
#define MODEL_FILE_MARK_POSITIONAL_EMBEDDINGS "SLM7"
#define MODEL_FILE_MARK_FEED_FORWARD "SLM8"
#define MODEL_FILE_MARK_SIZE 4

static int has_position_embeddings(model_architecture architecture)
{
    return architecture == MODEL_ARCH_POSITIONAL_EMBEDDINGS ||
           architecture == MODEL_ARCH_FEED_FORWARD;
}

static int write_matrix(FILE *file, const matrix *m)
{
    size_t n = (size_t)m->rows * (size_t)m->cols;
    return fwrite(m->data, sizeof *m->data, n, file) == n;
}

static int read_matrix(FILE *file, matrix *m)
{
    size_t n = (size_t)m->rows * (size_t)m->cols;
    if (fread(m->data, sizeof *m->data, n, file) != n)
        return 0;
    for (size_t i = 0; i < n; i++)
        if (!isfinite(m->data[i]))
            return 0;
    return 1;
}

static int write_feed_forward(FILE *file, const FeedForward *block)
{
    for (int i = 0; i < FF_PARAMETER_COUNT; i++)
        if (!write_matrix(file, block->parameters[i].value))
            return 0;
    return 1;
}

static int read_feed_forward(FILE *file, FeedForward *block)
{
    for (int i = 0; i < FF_PARAMETER_COUNT; i++)
        if (!read_matrix(file, block->parameters[i].value))
            return 0;
    return 1;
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
                             float lr, size_t batch_size,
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

static int valid_matrix_sizes(int vocab_size, int context_size, int hidden_size)
{
    uint64_t max_floats = SIZE_MAX / sizeof(float);
    return vocab_size > 0 && context_size > 0 && hidden_size > 0 &&
           (uint64_t)context_size * context_size <= INT_MAX &&
           context_size <= INT_MAX / D &&
           (uint64_t)context_size * context_size <= max_floats &&
           (uint64_t)context_size * vocab_size <= max_floats &&
           (uint64_t)context_size * D * hidden_size <= max_floats &&
           (uint64_t)hidden_size * vocab_size <= max_floats;
}

Model *model_create(int vocab_size, int context_size, int hidden_size)
{
    if (!valid_matrix_sizes(vocab_size, context_size, hidden_size))
    {
        fprintf(stderr, "model_create: invalid dimensions V=%d C=%d H=%d\n",
                vocab_size, context_size, hidden_size);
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
    model->architecture = MODEL_ARCH_POSITIONAL;
    model->adam_step = 0;
    model->position_embeddings = (matrix){0};
    model->dPositionEmbeddings = (matrix){0};
    model->mPositionEmbeddings = (matrix){0};
    model->vPositionEmbeddings = (matrix){0};
    model->feed_forward1 = (FeedForward){0};
    model->feed_forward2 = (FeedForward){0};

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
    matrix_own(&model->position_w, D, vocab_size);
    matrix_own(&model->position_dw, D, vocab_size);
    matrix_own(&model->position_b, 1, vocab_size);
    matrix_own(&model->position_db, 1, vocab_size);
    matrix_own(&model->position_logits, context_size, vocab_size);
    matrix_own(&model->position_probs, context_size, vocab_size);
    own_moment_pair(&model->mPositionW, &model->vPositionW, D, vocab_size);
    own_moment_pair(&model->mPositionB, &model->vPositionB, 1, vocab_size);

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
    matrix_rand_uniform(&model->position_w, -0.1f, 0.1f);
    matrix_fill(&model->position_b, 0.0f);
    matrix_fill(&model->position_dw, 0.0f);
    matrix_fill(&model->position_db, 0.0f);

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
    feed_forward_free(&model->feed_forward1);
    feed_forward_free(&model->feed_forward2);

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
        &model->mPositionW, &model->vPositionW,
        &model->mPositionEmbeddings, &model->vPositionEmbeddings,
        &model->mPositionB, &model->vPositionB,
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
    matrix_release(&model->position_w);
    matrix_release(&model->position_dw);
    matrix_release(&model->position_b);
    matrix_release(&model->position_db);
    matrix_release(&model->position_logits);
    matrix_release(&model->position_probs);
    matrix_release(&model->position_embeddings);
    matrix_release(&model->dPositionEmbeddings);
    matrix_release(&model->h_transposed);
    matrix_release(&model->w1_transposed);
    matrix_release(&model->w2_transposed);
    matrix_release(&model->x_transposed);
    free(model);
}

void model_enable_position_embeddings(Model *model)
{
    if (model == NULL || model->architecture != MODEL_ARCH_POSITIONAL ||
        model->position_embeddings.data != NULL)
    {
        fprintf(stderr, "model_enable_position_embeddings: expected a new SLM6 model\n");
        exit(EXIT_FAILURE);
    }

    matrix_own(&model->position_embeddings, model->context, D);
    matrix_own(&model->dPositionEmbeddings, model->context, D);
    own_moment_pair(&model->mPositionEmbeddings, &model->vPositionEmbeddings,
                    model->context, D);
    matrix_fill(&model->dPositionEmbeddings, 0.0f);
    matrix_rand_uniform(&model->position_embeddings, -0.1f, 0.1f);
    model->architecture = MODEL_ARCH_POSITIONAL_EMBEDDINGS;
}

void model_enable_feed_forward(Model *model)
{
    if (model == NULL || model->architecture != MODEL_ARCH_POSITIONAL_EMBEDDINGS)
    {
        fprintf(stderr, "model_enable_feed_forward: expected an SLM7 model\n");
        exit(EXIT_FAILURE);
    }

    feed_forward_init(&model->feed_forward1, model->context, D);
    feed_forward_init(&model->feed_forward2, model->context, D);
    model->architecture = MODEL_ARCH_FEED_FORWARD;
}

void model_embed_window(const Model *model, const int *ids, matrix *input)
{
    for (int t = 0; t < model->context; t++)
    {
        size_t row = (size_t)t * D;
        const float *token_embedding = model->E.data + (size_t)ids[t] * D;
        if (has_position_embeddings(model->architecture))
        {
            const float *position_embedding = model->position_embeddings.data + row;
            for (int d = 0; d < D; d++)
                input->data[row + d] = token_embedding[d] + position_embedding[d];
        }
        else
            memcpy(input->data + row, token_embedding, D * sizeof *input->data);
    }
}

void model_forward(Model *model, matrix *input)
{
    matrix sequence = {model->context, D, input->data};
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

void model_forward_positions(Model *model, const matrix *input_sequence)
{
    if (input_sequence->rows != model->context || input_sequence->cols != D)
    {
        fprintf(stderr, "model_forward_positions: input must have shape (C, D)\n");
        exit(EXIT_FAILURE);
    }

    memcpy(model->input_sequence.data, input_sequence->data,
           (size_t)model->context * D * sizeof *model->input_sequence.data);
    attention_forward(&model->attention1, &model->input_sequence, &model->attention1.output);
    matrix *second_attention_input = &model->attention1.output;
    if (model->architecture == MODEL_ARCH_FEED_FORWARD)
    {
        feed_forward_run(&model->feed_forward1, second_attention_input);
        second_attention_input = model->feed_forward1.output;
    }
    attention_forward(&model->attention2, second_attention_input, &model->attention2.output);
    const matrix *projection_input = &model->attention2.output;
    if (model->architecture == MODEL_ARCH_FEED_FORWARD)
    {
        feed_forward_run(&model->feed_forward2, projection_input);
        projection_input = model->feed_forward2.output;
    }

    for (int t = 0; t < model->context; t++)
    {
        for (int v = 0; v < model->vocab_size; v++)
        {
            float logit = model->position_b.data[v];
            for (int d = 0; d < D; d++)
                logit += projection_input->data[(size_t)t * D + d] *
                         model->position_w.data[(size_t)d * model->vocab_size + v];
            model->position_logits.data[(size_t)t * model->vocab_size + v] = logit;
        }
        matrix logits = {1, model->vocab_size,
                         model->position_logits.data + (size_t)t * model->vocab_size};
        matrix probabilities = {1, model->vocab_size,
                                model->position_probs.data + (size_t)t * model->vocab_size};
        activations_softmax(&logits, &probabilities);
    }
}

int model_position_losses(const Model *model, const int *target_ids, float *losses)
{
    if (target_ids == NULL || losses == NULL)
        return 0;
    for (int t = 0; t < model->context; t++)
    {
        int target = target_ids[t];
        if (target < 0 || target >= model->vocab_size)
            return 0;

        size_t row = (size_t)t * model->vocab_size;
        float max_logit = -INFINITY;
        for (int v = 0; v < model->vocab_size; v++)
        {
            float logit = model->position_logits.data[row + v];
            if (!isfinite(logit))
                return 0;
            if (logit > max_logit)
                max_logit = logit;
        }

        double exp_sum = 0.0;
        for (int v = 0; v < model->vocab_size; v++)
            exp_sum += exp((double)model->position_logits.data[row + v] - max_logit);
        double loss = log(exp_sum) + max_logit - model->position_logits.data[row + target];
        if (!isfinite(loss) || loss < 0.0)
            return 0;
        losses[t] = (float)loss;
        if (!isfinite(losses[t]))
            return 0;
    }
    return 1;
}

float model_loss(Model *model, int target_id)
{
   return -logf(model->probs.data[target_id]);
}

float model_forward_loss(Model *model, matrix *input, int target_id)
{
    model_forward(model, input);
    return model_loss(model, target_id);
}

static void model_zero_position_gradients(Model *model)
{
    matrix_fill(&model->position_dw, 0.0f);
    matrix_fill(&model->position_db, 0.0f);
    matrix_fill(&model->dE, 0.0f);
    if (has_position_embeddings(model->architecture))
        matrix_fill(&model->dPositionEmbeddings, 0.0f);
    if (model->architecture == MODEL_ARCH_FEED_FORWARD)
    {
        feed_forward_zero_gradients(&model->feed_forward1);
        feed_forward_zero_gradients(&model->feed_forward2);
    }
    attention_zero_gradients(&model->attention1);
    attention_zero_gradients(&model->attention2);
}

static int model_accumulate_position_gradients(Model *model, const matrix *input,
                                               const int *input_ids,
                                               const int *target_ids, double *loss_sum)
{
    float losses[model->context];
    model_forward_positions(model, input);
    if (!model_position_losses(model, target_ids, losses))
        return 0;

    int with_feed_forward = model->architecture == MODEL_ARCH_FEED_FORWARD;
    const matrix *projection_input = with_feed_forward
        ? model->feed_forward2.output : &model->attention2.output;
    matrix_fill(&model->dinput_sequence, 0.0f);
    for (int t = 0; t < model->context; t++)
    {
        size_t row = (size_t)t * model->vocab_size;
        for (int v = 0; v < model->vocab_size; v++)
        {
            float dz = model->position_probs.data[row + v];
            if (v == target_ids[t])
                dz -= 1.0f;
            model->position_db.data[v] += dz;
            for (int d = 0; d < D; d++)
            {
                model->position_dw.data[(size_t)d * model->vocab_size + v] +=
                    projection_input->data[(size_t)t * D + d] * dz;
                model->dinput_sequence.data[(size_t)t * D + d] +=
                    model->position_w.data[(size_t)d * model->vocab_size + v] * dz;
            }
        }
        *loss_sum += losses[t];
    }

    if (with_feed_forward)
    {
        feed_forward_backward(&model->feed_forward2, &model->attention2.output,
                              &model->dinput_sequence, &model->dx_sequence);
        attention_backward(&model->attention2, model->feed_forward1.output,
                           &model->dx_sequence, &model->dinput_sequence);
        feed_forward_backward(&model->feed_forward1, &model->attention1.output,
                              &model->dinput_sequence, &model->dx_sequence);
    }
    else
        attention_backward(&model->attention2, &model->attention1.output,
                           &model->dinput_sequence, &model->dx_sequence);
    attention_backward(&model->attention1, &model->input_sequence,
                       &model->dx_sequence, &model->dinput_sequence);
    for (int t = 0; t < model->context; t++)
    {
        int id = input_ids[t];
        for (int d = 0; d < D; d++)
        {
            model->dE.data[(size_t)id * D + d] +=
                model->dinput_sequence.data[(size_t)t * D + d];
            if (has_position_embeddings(model->architecture))
                model->dPositionEmbeddings.data[(size_t)t * D + d] +=
                    model->dinput_sequence.data[(size_t)t * D + d];
        }
    }
    return 1;
}

static void update_feed_forward(FeedForward *block, float learning_rate,
                                size_t divisor, unsigned long long step, optimizer_kind optimizer)
{
    for (int i = 0; i < FF_PARAMETER_COUNT; i++)
    {
        FeedForwardParameter *p = &block->parameters[i];
        update_parameter(p->value, p->gradient, p->first_moment, p->second_moment,
                         learning_rate, divisor, step, optimizer);
    }
}

static void model_apply_position_descent(Model *model, float learning_rate,
                                         size_t target_count)
{
    size_t divisor = target_count;
    if (model->optimizer == OPTIMIZER_ADAM)
        model->adam_step++;
    unsigned long long step = model->adam_step;
    update_parameter(&model->position_w, &model->position_dw,
                     &model->mPositionW, &model->vPositionW,
                     learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->position_b, &model->position_db,
                     &model->mPositionB, &model->vPositionB,
                     learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->E, &model->dE, &model->mE, &model->vE,
                     learning_rate, divisor, step, model->optimizer);
    if (has_position_embeddings(model->architecture))
        update_parameter(&model->position_embeddings, &model->dPositionEmbeddings,
                         &model->mPositionEmbeddings, &model->vPositionEmbeddings,
                         learning_rate, divisor, step, model->optimizer);
    if (model->architecture == MODEL_ARCH_FEED_FORWARD)
    {
        update_feed_forward(&model->feed_forward1, learning_rate, divisor, step, model->optimizer);
        update_feed_forward(&model->feed_forward2, learning_rate, divisor, step, model->optimizer);
    }

    update_parameter(&model->attention1.Wq, &model->attention1.dWq,
                     &model->mWq1, &model->vWq1, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention1.Wk, &model->attention1.dWk,
                     &model->mWk1, &model->vWk1, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention1.Wv, &model->attention1.dWv,
                     &model->mWv1, &model->vWv1, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention1.Wo, &model->attention1.dWo,
                     &model->mWo1, &model->vWo1, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention1.bq, &model->attention1.dbq,
                     &model->mbq1, &model->vbq1, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention1.bk, &model->attention1.dbk,
                     &model->mbk1, &model->vbk1, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention1.bv, &model->attention1.dbv,
                     &model->mbv1, &model->vbv1, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention1.bo, &model->attention1.dbo,
                     &model->mbo1, &model->vbo1, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention1.norm_scale, &model->attention1.dnorm_scale,
                     &model->mnorm_scale1, &model->vnorm_scale1, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention1.norm_bias, &model->attention1.dnorm_bias,
                     &model->mnorm_bias1, &model->vnorm_bias1, learning_rate, divisor, step, model->optimizer);

    update_parameter(&model->attention2.Wq, &model->attention2.dWq,
                     &model->mWq2, &model->vWq2, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention2.Wk, &model->attention2.dWk,
                     &model->mWk2, &model->vWk2, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention2.Wv, &model->attention2.dWv,
                     &model->mWv2, &model->vWv2, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention2.Wo, &model->attention2.dWo,
                     &model->mWo2, &model->vWo2, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention2.bq, &model->attention2.dbq,
                     &model->mbq2, &model->vbq2, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention2.bk, &model->attention2.dbk,
                     &model->mbk2, &model->vbk2, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention2.bv, &model->attention2.dbv,
                     &model->mbv2, &model->vbv2, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention2.bo, &model->attention2.dbo,
                     &model->mbo2, &model->vbo2, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention2.norm_scale, &model->attention2.dnorm_scale,
                     &model->mnorm_scale2, &model->vnorm_scale2, learning_rate, divisor, step, model->optimizer);
    update_parameter(&model->attention2.norm_bias, &model->attention2.dnorm_bias,
                     &model->mnorm_bias2, &model->vnorm_bias2, learning_rate, divisor, step, model->optimizer);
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

int model_eval_losses(Model *model, const corpus *data, size_t max_windows,
                      ModelEvalLoss *result)
{
    if (result == NULL)
    {
        fprintf(stderr, "model_eval_losses: result must not be null\n");
        return 0;
    }
    *result = (ModelEvalLoss){.all_positions_loss = NAN};

    if (model == NULL || data == NULL ||
        model->vocab_size != BPE_BASE_VOCAB_SIZE + data->bpe.merge_count ||
        data->token_ids == NULL)
    {
        fprintf(stderr, "model_eval_loss: incompatible model or token data\n");
        return 0;
    }

    size_t available = corpus_token_window_count(data, model->context);
    if (available == 0)
    {
        fprintf(stderr, "model_eval_loss: no windows fit the model context\n");
        return 0;
    }

    size_t count = max_windows == 0 || max_windows > available
        ? available : max_windows;
    int input_ids[model->context];
    int target_ids[model->context];
    int legacy_target_id;
    matrix *input = matrix_create(model->context, D);
    double loss_sum = 0.0;
    double last_position_sum = 0.0;

    for (size_t i = 0; i < count; i++)
    {
        size_t start = count == 1 ? 0 :
            (size_t)(((long double)i * (long double)(available - 1)) /
                     (long double)(count - 1));
        int read_ok = model->architecture != MODEL_ARCH_LEGACY_FLAT
            ? corpus_token_sequences_at(data, model->context, start, input_ids, target_ids)
            : corpus_token_window_at(data, model->context, start,
                                     input_ids, &legacy_target_id);
        if (!read_ok)
        {
            fprintf(stderr, "model_eval_loss: could not read token window\n");
            matrix_free(input);
            return 0;
        }
        int valid_ids = 1;
        for (int t = 0; t < model->context; t++)
            if (input_ids[t] < 0 || input_ids[t] >= model->vocab_size ||
                (model->architecture != MODEL_ARCH_LEGACY_FLAT &&
                 (target_ids[t] < 0 || target_ids[t] >= model->vocab_size)))
                valid_ids = 0;
        if (model->architecture == MODEL_ARCH_LEGACY_FLAT &&
            (legacy_target_id < 0 || legacy_target_id >= model->vocab_size))
            valid_ids = 0;
        if (!valid_ids)
        {
            fprintf(stderr, "model_eval_loss: token ID is outside the model vocabulary\n");
            matrix_free(input);
            return 0;
        }

        model_embed_window(model, input_ids, input);
        if (model->architecture == MODEL_ARCH_LEGACY_FLAT)
        {
            float loss = model_forward_loss(model, input, legacy_target_id);
            if (!isfinite(loss))
            {
                fprintf(stderr, "model_eval_loss: NaN or infinite loss\n");
                matrix_free(input);
                return 0;
            }
            last_position_sum += loss;
            continue;
        }
        model_forward_positions(model, input);
        float losses[model->context];
        if (!model_position_losses(model, target_ids, losses))
        {
            fprintf(stderr, "model_eval_loss: NaN or infinite loss\n");
            matrix_free(input);
            return 0;
        }
        for (int t = 0; t < model->context; t++)
            loss_sum += losses[t];
        last_position_sum += losses[model->context - 1];
    }

    matrix_free(input);
    result->last_position_loss = last_position_sum / (double)count;
    if (model->architecture != MODEL_ARCH_LEGACY_FLAT)
        result->all_positions_loss = loss_sum / ((double)count * model->context);
    result->windows = count;
    return 1;
}

int model_eval_loss(Model *model, const corpus *data, size_t max_windows,
                    double *mean_loss, size_t *windows_evaluated)
{
    if (mean_loss == NULL || windows_evaluated == NULL)
        return 0;
    ModelEvalLoss result;
    int ok = model_eval_losses(model, data, max_windows, &result);
    *mean_loss = ok && model->architecture != MODEL_ARCH_LEGACY_FLAT
        ? result.all_positions_loss : result.last_position_loss;
    *windows_evaluated = result.windows;
    return ok;
}

int model_train_steps(Model *model, const corpus *data, int steps, float learning_rate,
                      int log_every, int batch_size, double *mean_loss)
{
    if (mean_loss != NULL)
        *mean_loss = 0.0;
    if (batch_size <= 0)
    {
        fprintf(stderr, "model_train_steps: batch_size must be positive\n");
        return 0;
    }
    if (model->vocab_size != BPE_BASE_VOCAB_SIZE + data->bpe.merge_count ||
        data->token_ids == NULL || data->token_count <= (size_t)model->context)
    {
        fprintf(stderr, "model_train_steps: incompatible BPE vocabulary or context\n");
        return 0;
    }
    if (log_every == 0) log_every = 1;
    int input_ids[model->context];
    int target_ids[model->context];
    double interval_loss = 0.0;
    double total_loss = 0.0;
    size_t interval_targets = 0;
    size_t total_targets = 0;
    matrix *input = matrix_create(model->context, D);
    int positional = model->architecture != MODEL_ARCH_LEGACY_FLAT;
    size_t targets_per_window = positional ? (size_t)model->context : 1;
    if (positional)
        model_zero_position_gradients(model);
    else
        model_zero_batch_gradients(model);

    for (int i = 0; i < steps; i++)
    {
        for (int w = 0; w < batch_size; w++)
        {
            if (!corpus_sample_token_sequences(data, model->context,
                                               input_ids, target_ids))
            {
                goto fail;
            }
            int valid_ids = 1;
            for (int t = 0; t < model->context; t++)
                if (input_ids[t] < 0 || input_ids[t] >= model->vocab_size ||
                    target_ids[t] < 0 || target_ids[t] >= model->vocab_size)
                    valid_ids = 0;
            if (!valid_ids)
            {
                fprintf(stderr, "model_train_steps: token ID is outside the model vocabulary\n");
                goto fail;
            }
            model_embed_window(model, input_ids, input);
            double window_loss = 0.0;
            if (positional)
            {
                if (!model_accumulate_position_gradients(model, input, input_ids, target_ids,
                                                         &window_loss))
                    goto invalid_loss;
            }
            else
            {
                int target = target_ids[model->context - 1];
                window_loss = model_forward_loss(model, input, target);
                if (isfinite(window_loss))
                    model_compute_step(model, target, input_ids);
            }
            if (!isfinite(window_loss))
                goto invalid_loss;

            interval_loss += window_loss;
            total_loss += window_loss;
            interval_targets += targets_per_window;
            total_targets += targets_per_window;
        }
        if (positional)
        {
            model_apply_position_descent(model, learning_rate,
                                         (size_t)batch_size * targets_per_window);
            model_zero_position_gradients(model);
        }
        else
        {
            model_compute_descent(model, learning_rate, batch_size);
            model_zero_batch_gradients(model);
        }
        if ((i + 1) % log_every == 0)
        {
            fprintf(stdout, "step %d: training loss %f\n", i + 1,
                    interval_loss / (double)interval_targets);
            interval_loss = 0.0;
            interval_targets = 0;
        }
    }

    matrix_free(input);
    if (mean_loss != NULL && total_targets > 0)
        *mean_loss = total_loss / (double)total_targets;
    return 1;

invalid_loss:
    fprintf(stderr, "model_train_steps: NaN or infinite loss\n");
fail:
    if (positional)
        model_zero_position_gradients(model);
    else
        model_zero_batch_gradients(model);
    matrix_free(input);
    return 0;
}

static int valid_model_dims(const int32_t dims[3])
{
    return dims[0] >= BPE_BASE_VOCAB_SIZE && dims[0] <= BPE_MAX_VOCAB_SIZE &&
           valid_matrix_sizes(dims[0], dims[1], dims[2]);
}

static int checkpoint_size_matches(FILE *file, const int32_t dims[3],
                                   model_architecture architecture)
{
    uint64_t v = dims[0], c = dims[1], h = dims[2];
    uint64_t attention_weights = 2 * (4 * D * D + 6 * D);
    uint64_t model_weights = architecture == MODEL_ARCH_LEGACY_FLAT
        ? c * D * h + h + h * v + v
        : D * v + v;
    uint64_t position_embeddings = has_position_embeddings(architecture)
        ? c * D : 0;
    uint64_t floats = v * D + attention_weights + model_weights + position_embeddings;
    if (architecture == MODEL_ARCH_FEED_FORWARD)
    {
        uint64_t ff_hidden = FF_EXPANSION * D;
        floats += 2 * (2 * D * ff_hidden + ff_hidden + D);
    }
    uint64_t expected = MODEL_FILE_MARK_SIZE + 3 * sizeof(int32_t) +
                        (v - BPE_BASE_VOCAB_SIZE) * 2 * sizeof(int32_t) +
                        floats * sizeof(float);
#ifdef _WIN32
    __int64 payload_start = _ftelli64(file);
    if (payload_start < 0 || _fseeki64(file, 0, SEEK_END) != 0)
        return 0;
    __int64 length = _ftelli64(file);
    return length >= 0 && (uint64_t)length == expected &&
           _fseeki64(file, payload_start, SEEK_SET) == 0;
#else
    long payload_start = ftell(file);
    if (payload_start < 0 || fseek(file, 0, SEEK_END) != 0)
        return 0;
    long length = ftell(file);
    return length >= 0 && (uint64_t)length == expected &&
           fseek(file, payload_start, SEEK_SET) == 0;
#endif
}

static size_t merge_length(const BpeTokenizer *bpe, int id, int32_t left, int32_t right)
{
    if (left < 0 || left >= id || right < 0 || right >= id)
        return 0;
    size_t left_length = bpe->token_lengths[left];
    size_t right_length = bpe->token_lengths[right];
    if (left_length == 0 || left_length > BPE_MAX_TOKEN_BYTES || right_length == 0 ||
        right_length > BPE_MAX_TOKEN_BYTES - left_length)
        return 0;
    return left_length + right_length;
}

static int write_merges(FILE *file, const BpeTokenizer *bpe)
{
    for (int k = 0; k < bpe->merge_count; k++)
    {
        BpeMerge rule = bpe->merges[k];
        int32_t pair[2] = {rule.left, rule.right};
        if (fwrite(pair, sizeof *pair, 2, file) != 2)
            return 0;
    }
    return 1;
}

static int read_merges(FILE *file, BpeTokenizer *bpe, int vocab_size)
{
    for (int id = 0; id < BPE_BASE_VOCAB_SIZE; id++)
        bpe->token_lengths[id] = 1;

    bpe->merge_count = vocab_size - BPE_BASE_VOCAB_SIZE;
    for (int k = 0; k < bpe->merge_count; k++)
    {
        int32_t pair[2];
        if (fread(pair, sizeof *pair, 2, file) != 2)
            return 0;
        int id = BPE_BASE_VOCAB_SIZE + k;
        size_t length = merge_length(bpe, id, pair[0], pair[1]);
        if (length == 0)
            return 0;
        for (int j = 0; j < k; j++)
            if (bpe->merges[j].left == pair[0] && bpe->merges[j].right == pair[1])
                return 0;
        bpe->merges[k] = (BpeMerge){pair[0], pair[1]};
        bpe->token_lengths[id] = length;
    }
    return 1;
}

static FILE *open_checkpoint_temp(const char *path)
{
#ifdef _WIN32
    int fd = _open(path, _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
    if (fd < 0)
        return NULL;
    FILE *file = _fdopen(fd, "wb");
    if (file == NULL)
    {
        _close(fd);
        remove(path);
    }
    return file;
#else
    return fopen(path, "wbx");
#endif
}

int model_save(const Model *model, const corpus *data, const char *path)
{
    int32_t dims[3] = {
        (int32_t)model->vocab_size,
        (int32_t)model->context,
        (int32_t)model->hidden
    };
    if (path == NULL || !valid_model_dims(dims) ||
        data->bpe.merge_count != dims[0] - BPE_BASE_VOCAB_SIZE)
    {
        fprintf(stderr, "model_save: invalid path, dimensions or BPE vocabulary\n");
        return 0;
    }

    char suffix[32];
#ifdef _WIN32
    unsigned long process_id = GetCurrentProcessId();
#else
    unsigned long process_id = (unsigned long)getpid();
#endif
    snprintf(suffix, sizeof suffix, ".%lu.tmp", process_id);
    size_t path_length = strlen(path);
    size_t suffix_length = strlen(suffix) + 1;
    char *temporary_path = malloc(path_length + suffix_length);
    if (temporary_path == NULL)
        return 0;
    memcpy(temporary_path, path, path_length);
    memcpy(temporary_path + path_length, suffix, suffix_length);

    FILE *file = open_checkpoint_temp(temporary_path);
    if (file == NULL)
    {
        fprintf(stderr, "model_save: could not create %s\n", temporary_path);
        free(temporary_path);
        return 0;
    }

    const char *mark;
    switch (model->architecture)
    {
    case MODEL_ARCH_LEGACY_FLAT:
        mark = MODEL_FILE_MARK_LEGACY;
        break;
    case MODEL_ARCH_POSITIONAL:
        mark = MODEL_FILE_MARK_POSITIONAL;
        break;
    case MODEL_ARCH_POSITIONAL_EMBEDDINGS:
        mark = MODEL_FILE_MARK_POSITIONAL_EMBEDDINGS;
        break;
    case MODEL_ARCH_FEED_FORWARD:
        mark = MODEL_FILE_MARK_FEED_FORWARD;
        break;
    default:
        fclose(file);
        remove(temporary_path);
        free(temporary_path);
        fprintf(stderr, "model_save: unknown model architecture\n");
        return 0;
    }

    if (has_position_embeddings(model->architecture) &&
        (model->position_embeddings.data == NULL || model->position_embeddings.rows != model->context ||
         model->position_embeddings.cols != D))
    {
        fclose(file);
        remove(temporary_path);
        free(temporary_path);
        fprintf(stderr, "model_save: position embeddings are missing or have invalid dimensions\n");
        return 0;
    }
    /* SLM8 appends the two feed-forward blocks to the SLM7 payload. */
    int ok = fwrite(mark, 1, MODEL_FILE_MARK_SIZE, file) == MODEL_FILE_MARK_SIZE
        && fwrite(dims, sizeof *dims, 3, file) == 3
        && write_merges(file, &data->bpe)
        && write_matrix(file, &model->E)
        && write_attention(file, &model->attention1)
        && write_attention(file, &model->attention2);
    if (ok && model->architecture != MODEL_ARCH_LEGACY_FLAT)
        ok = write_matrix(file, &model->position_w) &&
             write_matrix(file, &model->position_b);
    else if (ok)
        ok = write_matrix(file, &model->w1) && write_matrix(file, &model->b1) &&
             write_matrix(file, &model->w2) && write_matrix(file, &model->b2);
    if (ok && has_position_embeddings(model->architecture))
        ok = write_matrix(file, &model->position_embeddings);
    if (ok && model->architecture == MODEL_ARCH_FEED_FORWARD)
        ok = write_feed_forward(file, &model->feed_forward1) &&
             write_feed_forward(file, &model->feed_forward2);

    if (fclose(file) != 0)
        ok = 0;
    if (ok)
    {
#ifdef _WIN32
        ok = MoveFileExA(temporary_path, path, MOVEFILE_REPLACE_EXISTING) != 0;
#else
        ok = rename(temporary_path, path) == 0;
#endif
    }
    if (!ok)
    {
        fprintf(stderr, "model_save: could not write checkpoint %s\n", path);
        remove(temporary_path);
    }
    free(temporary_path);
    return ok;
}

void model_load(const char *path, Model **model, corpus *data)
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

    if (data == NULL)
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
    size_t mark_length = fread(mark, 1, sizeof mark, file);
    model_architecture architecture;
    if (mark_length == sizeof mark &&
        memcmp(mark, MODEL_FILE_MARK_POSITIONAL, sizeof mark) == 0)
        architecture = MODEL_ARCH_POSITIONAL;
    else if (mark_length == sizeof mark &&
             memcmp(mark, MODEL_FILE_MARK_POSITIONAL_EMBEDDINGS, sizeof mark) == 0)
        architecture = MODEL_ARCH_POSITIONAL_EMBEDDINGS;
    else if (mark_length == sizeof mark &&
             memcmp(mark, MODEL_FILE_MARK_FEED_FORWARD, sizeof mark) == 0)
        architecture = MODEL_ARCH_FEED_FORWARD;
    else if (mark_length == sizeof mark &&
             memcmp(mark, MODEL_FILE_MARK_LEGACY, sizeof mark) == 0)
        architecture = MODEL_ARCH_LEGACY_FLAT;
    else
    {
        if (mark_length == sizeof mark && memcmp(mark, "SLM4", sizeof mark) == 0)
            fprintf(stderr, "model_load: SLM4 requires BPE retraining to create a compatible checkpoint\n");
        else
            fprintf(stderr, "model_load: bad mark\n");
        fclose(file);
        return;
    }

    int32_t dims[3];
    if (fread(dims, sizeof *dims, 3, file) != 3 || !valid_model_dims(dims) ||
        !checkpoint_size_matches(file, dims, architecture))
    {
        fprintf(stderr, "model_load: bad sizes\n");
        fclose(file);
        return;
    }

    BpeTokenizer bpe = {0};
    if (!read_merges(file, &bpe, dims[0]))
    {
        fprintf(stderr, "model_load: invalid BPE merges\n");
        fclose(file);
        return;
    }

    Model *new_model = model_create(dims[0], dims[1], dims[2]);
    if (has_position_embeddings(architecture))
        model_enable_position_embeddings(new_model);
    else
        new_model->architecture = architecture;
    if (architecture == MODEL_ARCH_FEED_FORWARD)
        model_enable_feed_forward(new_model);
    int ok = read_matrix(file, &new_model->E)
        && read_attention(file, &new_model->attention1)
        && read_attention(file, &new_model->attention2);
    if (ok && architecture != MODEL_ARCH_LEGACY_FLAT)
        ok = read_matrix(file, &new_model->position_w) &&
             read_matrix(file, &new_model->position_b);
    else if (ok)
        ok = read_matrix(file, &new_model->w1) && read_matrix(file, &new_model->b1) &&
             read_matrix(file, &new_model->w2) && read_matrix(file, &new_model->b2);
    if (ok && has_position_embeddings(architecture))
        ok = read_matrix(file, &new_model->position_embeddings);
    if (ok && architecture == MODEL_ARCH_FEED_FORWARD)
        ok = read_feed_forward(file, &new_model->feed_forward1) &&
             read_feed_forward(file, &new_model->feed_forward2);
    ok = ok && fgetc(file) == EOF && !ferror(file);

    if (fclose(file) != 0)
        ok = 0;
    if (!ok)
    {
        model_free(new_model);
        fprintf(stderr, "model_load: invalid data loaded from %s\n", path);
        return;
    }

    *data = (corpus){.bpe = bpe};
    *model = new_model;
}
