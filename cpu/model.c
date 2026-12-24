#include "model.h"
#include "dropout.h"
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

#define MODEL_FILE_MARK "SLVE"
#define MODEL_FILE_MARK_SIZE 4

enum { ATTENTION_PARAMETER_COUNT = 10 };
struct ExtraTransformerBlock {
    attention_head attention;
    FeedForward feed_forward;
    matrix first_moment[ATTENTION_PARAMETER_COUNT];
    matrix second_moment[ATTENTION_PARAMETER_COUNT];
};

typedef struct {
    matrix scale, bias;
    matrix dscale, dbias;
    matrix mscale, mbias, vscale, vbias;
    matrix output;
} LayerNorm;

struct PreLayerNorm {
    matrix attention_input[SLMX_BLOCKS];
    LayerNorm feed_forward[SLMX_BLOCKS];
    LayerNorm final;
};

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

static void attention_head_create(attention_head *head, int context, int D, int heads)
{
    head->C = (size_t)context;
    head->num_heads = heads;
    matrix_own(&head->Wq, D, D);
    matrix_own(&head->Wk, D, D);
    matrix_own(&head->Wv, D, D);
    matrix_own(&head->Wo, D, D);
    matrix_own(&head->bq, 1, D);
    matrix_own(&head->bk, 1, D);
    matrix_own(&head->bv, 1, D);
    matrix_own(&head->bo, 1, D);
    matrix_own(&head->scores, heads * context, context);
    matrix_own(&head->attention, heads * context, context);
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
    matrix_release(&head->output);
}

static int valid_matrix_sizes(int vocab_size, int context)
{
    return vocab_size > 0 && vocab_size <= BPE_MAX_VOCAB_SIZE && context > 0 &&
           (uint64_t)context * context * SLMX_HEADS <= INT_MAX &&
           context <= INT_MAX / SLMX_WIDTH &&
           (uint64_t)context * vocab_size <= SIZE_MAX / sizeof(float);
}

static void init_blocks(Model *model);
static void init_pre_layer_norm(Model *model);

Model *model_create(int vocab_size, int context_size)
{
    const int D = SLMX_WIDTH;
    if (!valid_matrix_sizes(vocab_size, context_size))
    {
        fprintf(stderr, "model_create: invalid dimensions V=%d C=%d\n", vocab_size, context_size);
        exit(EXIT_FAILURE);
    }

    Model *model = malloc(sizeof *model);
    if (model == NULL)
    {
        fprintf(stderr, "model_create: failed to allocate model\n");
        exit(EXIT_FAILURE);
    }

    model->vocab_size = vocab_size;
    model->context = context_size;
    model->optimizer = OPTIMIZER_SGD;
    model->adam_step = 0;
    model->training_step = 0;
    model->dropout = 0.0f;
    model->pre_norm = NULL;
    model->auxiliary_w = model->auxiliary_dw = model->auxiliary_m = model->auxiliary_v = (matrix){0};
    model->feed_forward1 = (FeedForward){0};
    model->feed_forward2 = (FeedForward){0};

    model->extra_blocks = NULL;
    model->extra_block_count = 0;
    attention_head_create(&model->attention1, context_size, D, SLMX_HEADS);
    attention_head_create(&model->attention2, context_size, D, SLMX_HEADS);

    matrix_own(&model->E, vocab_size, D);
    matrix_own(&model->dE, vocab_size, D);

    own_moment_pair(&model->mE, &model->vE, vocab_size, D);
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

    matrix_own(&model->input_sequence, context_size, D);
    matrix_own(&model->dx_sequence, context_size, D);
    matrix_own(&model->dinput_sequence, context_size, D);
    matrix_own(&model->position_b, 1, vocab_size);
    matrix_own(&model->position_db, 1, vocab_size);
    matrix_own(&model->position_logits, context_size, vocab_size);
    matrix_own(&model->position_probs, context_size, vocab_size);
    own_moment_pair(&model->mPositionB, &model->vPositionB, 1, vocab_size);


    matrix_rand_uniform(&model->E, -0.1f, 0.1f);
    matrix_fill(&model->dE, 0.0f);
    matrix_fill(&model->position_b, 0.0f);
    matrix_fill(&model->position_db, 0.0f);

    init_blocks(model);
    init_pre_layer_norm(model);
    return model;
}

static void layer_norm_free(LayerNorm *norm)
{
    matrix *buffers[] = {&norm->scale, &norm->bias, &norm->dscale, &norm->dbias,
                         &norm->mscale, &norm->mbias, &norm->vscale, &norm->vbias,
                         &norm->output};
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; i++)
        matrix_release(buffers[i]);
}

void model_free(Model *model)
{
    if (model == NULL)
    {
        return;
    }

    attention_head_free(&model->attention1);
    attention_head_free(&model->attention2);
    for (int b = 0; b < model_block_count(model); b++)
    {
        matrix_release(&model->pre_norm->attention_input[b]);
        layer_norm_free(&model->pre_norm->feed_forward[b]);
    }
    layer_norm_free(&model->pre_norm->final);
    free(model->pre_norm);
    matrix_release(&model->auxiliary_w);
    matrix_release(&model->auxiliary_dw);
    matrix_release(&model->auxiliary_m);
    matrix_release(&model->auxiliary_v);
    feed_forward_free(&model->feed_forward1);
    feed_forward_free(&model->feed_forward2);
    for (int b = 0; b < model->extra_block_count; b++)
    {
        ExtraTransformerBlock *block = &model->extra_blocks[b];
        attention_head_free(&block->attention);
        feed_forward_free(&block->feed_forward);
        for (int i = 0; i < ATTENTION_PARAMETER_COUNT; i++)
        {
            matrix_release(&block->first_moment[i]);
            matrix_release(&block->second_moment[i]);
        }
    }
    free(model->extra_blocks);

    matrix_release(&model->E);
    matrix_release(&model->dE);
    matrix *moments[] = {
        &model->mE, &model->vE,
        &model->mPositionB, &model->vPositionB,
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
    matrix_release(&model->input_sequence);
    matrix_release(&model->dx_sequence);
    matrix_release(&model->dinput_sequence);
    matrix_release(&model->position_b);
    matrix_release(&model->position_db);
    matrix_release(&model->position_logits);
    matrix_release(&model->position_probs);
    free(model);
}

static void init_blocks(Model *model)
{
    int width = model->E.cols;
    feed_forward_init_swiglu(&model->feed_forward1, model->context, width);
    feed_forward_init_swiglu(&model->feed_forward2, model->context, width);
    model->extra_block_count = SLMX_BLOCKS - 2;
    model->extra_blocks = calloc((size_t)model->extra_block_count, sizeof *model->extra_blocks);
    if (model->extra_blocks == NULL)
    {
        fprintf(stderr, "model_create: could not allocate transformer blocks\n");
        exit(EXIT_FAILURE);
    }
    for (int b = 0; b < model->extra_block_count; b++)
    {
        ExtraTransformerBlock *block = &model->extra_blocks[b];
        attention_head_create(&block->attention, model->context, width, SLMX_HEADS);
        feed_forward_init_swiglu(&block->feed_forward, model->context, width);
        for (int i = 0; i < ATTENTION_PARAMETER_COUNT; i++)
            own_moment_pair(&block->first_moment[i], &block->second_moment[i],
                            i < 4 ? width : 1, width);
    }
}

int model_block_count(const Model *model)
{
    return 2 + model->extra_block_count;
}

void model_embed_window(const Model *model, const int *ids, matrix *input)
{
    int D = model->E.cols;
    for (int t = 0; t < model->context; t++)
    {
        size_t row = (size_t)t * D;
        const float *token_embedding = model->E.data + (size_t)ids[t] * D;
        memcpy(input->data + row, token_embedding, D * sizeof *input->data);
    }
}

typedef struct {
    attention_head *attention;
    FeedForward *feed_forward;
} PositionBlock;

static int position_blocks(Model *model, PositionBlock blocks[SLMX_BLOCKS])
{
    blocks[0] = (PositionBlock){&model->attention1, &model->feed_forward1};
    blocks[1] = (PositionBlock){&model->attention2, &model->feed_forward2};
    for (int b = 0; b < model->extra_block_count; b++)
        blocks[b + 2] = (PositionBlock){&model->extra_blocks[b].attention,
                                      &model->extra_blocks[b].feed_forward};
    return model_block_count(model);
}

static matrix *position_block_output(const PositionBlock *block)
{
    return block->feed_forward->output;
}

static void layer_norm_init(LayerNorm *norm, int context, int width)
{
    matrix *parameters[] = {&norm->scale, &norm->bias, &norm->dscale, &norm->dbias,
                            &norm->mscale, &norm->mbias, &norm->vscale, &norm->vbias};
    for (size_t i = 0; i < sizeof parameters / sizeof parameters[0]; i++)
        matrix_own(parameters[i], 1, width);
    matrix_own(&norm->output, context, width);
    matrix_fill(&norm->scale, 1.0f);
}

static void init_pre_layer_norm(Model *model)
{
    model->pre_norm = malloc(sizeof *model->pre_norm);
    if (model->pre_norm == NULL)
    {
        fprintf(stderr, "model_create: could not allocate normalization buffers\n");
        exit(EXIT_FAILURE);
    }
    for (int b = 0; b < model_block_count(model); b++)
    {
        matrix_own(&model->pre_norm->attention_input[b], model->context, model->E.cols);
        layer_norm_init(&model->pre_norm->feed_forward[b], model->context, model->E.cols);
    }
    layer_norm_init(&model->pre_norm->final, model->context, model->E.cols);
    matrix_own(&model->auxiliary_w, model->E.cols, model->vocab_size);
    matrix_own(&model->auxiliary_dw, model->E.cols, model->vocab_size);
    own_moment_pair(&model->auxiliary_m, &model->auxiliary_v, model->E.cols, model->vocab_size);
    matrix_rand_uniform(&model->auxiliary_w, -0.1f, 0.1f);
}

static float row_inverse_std(const float *row, int width, float *mean)
{
    float sum = 0.0f;
    for (int d = 0; d < width; d++)
        sum += row[d];
    *mean = sum / (float)width;
    float variance = 0.0f;
    for (int d = 0; d < width; d++)
    {
        float centered = row[d] - *mean;
        variance += centered * centered;
    }
    return 1.0f / sqrtf(variance / (float)width + 1e-5f);
}

static void layer_norm_forward(const matrix *input, const matrix *scale, const matrix *bias,
                               matrix *output)
{
    int width = input->cols;
    for (int t = 0; t < input->rows; t++)
    {
        size_t row = (size_t)t * width;
        float mean;
        float inv_std = row_inverse_std(input->data + row, width, &mean);
        for (int d = 0; d < width; d++)
            output->data[row + d] = ((input->data[row + d] - mean) * inv_std) *
                                    scale->data[d] + bias->data[d];
    }
}

/* Replace the branch gradient in place and optionally add the residual gradient. */
static void layer_norm_backward(const matrix *input, const matrix *scale,
                                matrix *dscale, matrix *dbias, matrix *gradient,
                                const matrix *residual_gradient)
{
    int width = input->cols;
    for (int t = 0; t < input->rows; t++)
    {
        size_t row = (size_t)t * width;
        float mean;
        float inv_std = row_inverse_std(input->data + row, width, &mean);
        float sum = 0.0f, dot = 0.0f;
        for (int d = 0; d < width; d++)
        {
            float xhat = (input->data[row + d] - mean) * inv_std;
            float dy = gradient->data[row + d];
            dscale->data[d] += dy * xhat;
            dbias->data[d] += dy;
            sum += dy * scale->data[d];
            dot += dy * scale->data[d] * xhat;
        }
        for (int d = 0; d < width; d++)
        {
            size_t i = row + d;
            float xhat = (input->data[i] - mean) * inv_std;
            float dx = (inv_std / (float)width) *
                ((float)width * gradient->data[i] * scale->data[d] - sum - xhat * dot);
            gradient->data[i] = residual_gradient == NULL ? dx : dx + residual_gradient->data[i];
        }
    }
}

static void model_forward_positions_with_dropout(Model *model, const matrix *input_sequence,
                                                  float dropout, uint64_t step, int window)
{
    int D = model->E.cols;
    if (input_sequence->rows != model->context || input_sequence->cols != D)
    {
        fprintf(stderr, "model_forward_positions: input must have shape (C, D)\n");
        exit(EXIT_FAILURE);
    }

    memcpy(model->input_sequence.data, input_sequence->data,
           (size_t)model->context * D * sizeof *model->input_sequence.data);
    PositionBlock blocks[SLMX_BLOCKS];
    int count = position_blocks(model, blocks);
    matrix *sequence = &model->input_sequence;
    for (int b = 0; b < count; b++)
    {
        PositionBlock *block = &blocks[b];
        attention_head *head = block->attention;
        uint32_t key = dropout > 0.0f ? dropout_key(step, b, window) : 0;
        matrix *attention_input = &model->pre_norm->attention_input[b];
        LayerNorm *norm = &model->pre_norm->feed_forward[b];
        layer_norm_forward(sequence, &head->norm_scale, &head->norm_bias, attention_input);
        attention_forward(head, attention_input, &head->output);
        for (size_t i = 0; i < (size_t)model->context * D; i++)
            head->output.data[i] += sequence->data[i];
        layer_norm_forward(&head->output, &norm->scale, &norm->bias, &norm->output);
        feed_forward_run_branch(block->feed_forward, &norm->output, &head->output, dropout, key);
        sequence = position_block_output(block);
    }
    LayerNorm *norm = &model->pre_norm->final;
    layer_norm_forward(sequence, &norm->scale, &norm->bias, &norm->output);
    sequence = &norm->output;

    const matrix *projection = &model->E;
    for (int t = 0; t < model->context; t++)
    {
        for (int v = 0; v < model->vocab_size; v++)
        {
            float logit = model->position_b.data[v];
            for (int d = 0; d < D; d++)
                logit += sequence->data[(size_t)t * D + d] *
                         projection->data[((size_t)v * D + d)];
            model->position_logits.data[(size_t)t * model->vocab_size + v] = logit;
        }
        matrix logits = {1, model->vocab_size,
                         model->position_logits.data + (size_t)t * model->vocab_size};
        matrix probabilities = {1, model->vocab_size,
                                model->position_probs.data + (size_t)t * model->vocab_size};
        activations_softmax(&logits, &probabilities);
    }
}

void model_forward_positions(Model *model, const matrix *input_sequence)
{
    model_forward_positions_with_dropout(model, input_sequence, 0.0f, 0, 0);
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

static void model_zero_position_gradients(Model *model)
{
    matrix_fill(&model->auxiliary_dw, 0.0f);
    matrix_fill(&model->position_db, 0.0f);
    matrix_fill(&model->dE, 0.0f);
    PositionBlock blocks[SLMX_BLOCKS];
    int count = position_blocks(model, blocks);
    for (int b = 0; b < count; b++)
    {
        attention_zero_gradients(blocks[b].attention);
        feed_forward_zero_gradients(blocks[b].feed_forward);
        matrix_fill(&model->pre_norm->feed_forward[b].dscale, 0.0f);
        matrix_fill(&model->pre_norm->feed_forward[b].dbias, 0.0f);
    }
    matrix_fill(&model->pre_norm->final.dscale, 0.0f);
    matrix_fill(&model->pre_norm->final.dbias, 0.0f);
}

static int accumulate_auxiliary_gradient(Model *model, const matrix *sequence, const int *targets)
{
    int vocab = model->vocab_size, width = model->E.cols;
    float logits[BPE_MAX_VOCAB_SIZE], probs[BPE_MAX_VOCAB_SIZE];
    matrix logit_row = {1, vocab, logits}, prob_row = {1, vocab, probs};
    /* The last row has no second-token target inside this training window. */
    for (int t = 0; t + 1 < model->context; t++)
    {
        size_t row = (size_t)t * width;
        for (int v = 0; v < vocab; v++)
        {
            logits[v] = 0.0f;
            for (int d = 0; d < width; d++)
                logits[v] += sequence->data[row + d] * model->auxiliary_w.data[(size_t)d * vocab + v];
            if (!isfinite(logits[v]))
                return 0;
        }
        activations_softmax(&logit_row, &prob_row);
        for (int v = 0; v < vocab; v++)
        {
            float dz = SLMX_AUXILIARY_LOSS_WEIGHT * (probs[v] - (v == targets[t + 1]));
            for (int d = 0; d < width; d++)
            {
                size_t index = (size_t)d * vocab + v;
                model->auxiliary_dw.data[index] += sequence->data[row + d] * dz;
                model->dinput_sequence.data[row + d] += model->auxiliary_w.data[index] * dz;
            }
        }
    }
    return 1;
}

static int model_accumulate_position_gradients(Model *model, const matrix *input,
                                               const int *input_ids,
                                               const int *target_ids, double *loss_sum,
                                               float dropout, uint64_t step, int window)
{
    int D = model->E.cols;
    float losses[model->context];
    model_forward_positions_with_dropout(model, input, dropout, step, window);
    if (!model_position_losses(model, target_ids, losses))
        return 0;

    PositionBlock blocks[SLMX_BLOCKS];
    int count = position_blocks(model, blocks);
    const matrix *last_block_output = position_block_output(&blocks[count - 1]);
    const matrix *projection_input = &model->pre_norm->final.output;
    matrix_fill(&model->dinput_sequence, 0.0f);
    const matrix *projection = &model->E;
    matrix *projection_gradient = &model->dE;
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
                size_t index = ((size_t)v * D + d);
                projection_gradient->data[index] +=
                    projection_input->data[(size_t)t * D + d] * dz;
                model->dinput_sequence.data[(size_t)t * D + d] +=
                    projection->data[index] * dz;
            }
        }
        *loss_sum += losses[t];
    }

    if (!accumulate_auxiliary_gradient(model, projection_input, target_ids))
        return 0;

    matrix *gradient = &model->dinput_sequence;
    matrix *scratch = &model->dx_sequence;
    LayerNorm *norm = &model->pre_norm->final;
    layer_norm_backward(last_block_output, &norm->scale, &norm->dscale, &norm->dbias,
                        gradient, NULL);
    for (int b = count - 1; b >= 0; b--)
    {
        PositionBlock *block = &blocks[b];
        matrix *block_input = b == 0 ? &model->input_sequence : position_block_output(&blocks[b - 1]);
        LayerNorm *norm = &model->pre_norm->feed_forward[b];
        attention_head *head = block->attention;
        feed_forward_backward_branch(block->feed_forward, &norm->output, gradient, scratch, 0);
        layer_norm_backward(&head->output, &norm->scale, &norm->dscale, &norm->dbias,
                            scratch, gradient);
        attention_backward(head, &model->pre_norm->attention_input[b], scratch, gradient);
        layer_norm_backward(block_input, &head->norm_scale, &head->dnorm_scale, &head->dnorm_bias,
                            gradient, scratch);
    }
    for (int t = 0; t < model->context; t++)
    {
        int id = input_ids[t];
        for (int d = 0; d < D; d++)
        {
            model->dE.data[(size_t)id * D + d] +=
                gradient->data[(size_t)t * D + d];
        }
    }
    return 1;
}

typedef struct {
    matrix *weight;
    matrix *gradient;
    matrix *first_moment;
    matrix *second_moment;
} TrainingParameter;

enum { MAX_POSITION_PARAMETERS = 2 + SLMX_BLOCKS *
                                  (ATTENTION_PARAMETER_COUNT + FF_PARAMETER_COUNT + 2) + 3 };

static size_t position_parameters(Model *model, TrainingParameter *parameters)
{
    size_t count = 0;
    parameters[count++] = (TrainingParameter){&model->position_b, &model->position_db,
        &model->mPositionB, &model->vPositionB};
    parameters[count++] = (TrainingParameter){&model->E, &model->dE, &model->mE, &model->vE};
    PositionBlock blocks[SLMX_BLOCKS];
    int block_count = position_blocks(model, blocks);
    for (int b = 0; b < block_count; b++)
        for (int i = 0; i < FF_PARAMETER_COUNT; i++)
        {
            FeedForwardParameter *p = &blocks[b].feed_forward->parameters[i];
            parameters[count++] = (TrainingParameter){p->value, p->gradient,
                p->first_moment, p->second_moment};
        }

    /* Both blocks have the same slots, including their separate Adam moments. */
#define ATTENTION_PARAMETER(block, name) \
    parameters[count++] = (TrainingParameter){&model->attention##block.name, \
        &model->attention##block.d##name, &model->m##name##block, &model->v##name##block}
#define ATTENTION_PARAMETERS(block) \
    ATTENTION_PARAMETER(block, Wq); \
    ATTENTION_PARAMETER(block, Wk); \
    ATTENTION_PARAMETER(block, Wv); \
    ATTENTION_PARAMETER(block, Wo); \
    ATTENTION_PARAMETER(block, bq); \
    ATTENTION_PARAMETER(block, bk); \
    ATTENTION_PARAMETER(block, bv); \
    ATTENTION_PARAMETER(block, bo); \
    ATTENTION_PARAMETER(block, norm_scale); \
    ATTENTION_PARAMETER(block, norm_bias)

    ATTENTION_PARAMETERS(1);
    ATTENTION_PARAMETERS(2);
#undef ATTENTION_PARAMETERS
#undef ATTENTION_PARAMETER
    for (int b = 0; b < model->extra_block_count; b++)
    {
        ExtraTransformerBlock *block = &model->extra_blocks[b];
        attention_head *head = &block->attention;
        matrix *weights[] = {&head->Wq, &head->Wk, &head->Wv, &head->Wo,
            &head->bq, &head->bk, &head->bv, &head->bo, &head->norm_scale, &head->norm_bias};
        matrix *gradients[] = {&head->dWq, &head->dWk, &head->dWv, &head->dWo,
            &head->dbq, &head->dbk, &head->dbv, &head->dbo, &head->dnorm_scale, &head->dnorm_bias};
        for (int i = 0; i < ATTENTION_PARAMETER_COUNT; i++)
            parameters[count++] = (TrainingParameter){weights[i], gradients[i],
                &block->first_moment[i], &block->second_moment[i]};
    }
    for (int b = 0; b <= model_block_count(model); b++)
    {
        LayerNorm *norm = b == model_block_count(model) ? &model->pre_norm->final
                                                 : &model->pre_norm->feed_forward[b];
        parameters[count++] = (TrainingParameter){&norm->scale, &norm->dscale, &norm->mscale, &norm->vscale};
        parameters[count++] = (TrainingParameter){&norm->bias, &norm->dbias, &norm->mbias, &norm->vbias};
    }
    parameters[count++] = (TrainingParameter){&model->auxiliary_w, &model->auxiliary_dw,
            &model->auxiliary_m, &model->auxiliary_v};
    return count;
}

size_t model_slmx_parameter_views(Model *model, matrix **views, size_t capacity)
{
    if (model == NULL)
        return 0;
    TrainingParameter parameters[MAX_POSITION_PARAMETERS];
    size_t count = position_parameters(model, parameters);
    if (views == NULL || capacity < count)
        return 0;
    for (size_t i = 0; i < count; i++)
        views[i] = parameters[i].weight;
    return count;
}

static void model_apply_position_descent(Model *model, float learning_rate,
                                         size_t target_count)
{
    TrainingParameter parameters[MAX_POSITION_PARAMETERS];
    size_t count = position_parameters(model, parameters);
    if (model->optimizer == OPTIMIZER_ADAM)
        model->adam_step++;
    for (size_t i = 0; i < count; i++)
    {
        TrainingParameter *p = &parameters[i];
        update_parameter(p->weight, p->gradient, p->first_moment, p->second_moment,
                         learning_rate, target_count, model->adam_step, model->optimizer);
    }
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
    matrix *input = matrix_create(model->context, model->E.cols);
    double loss_sum = 0.0;
    double last_position_sum = 0.0;

    for (size_t i = 0; i < count; i++)
    {
        size_t start = count == 1 ? 0 :
            (size_t)(((long double)i * (long double)(available - 1)) /
                     (long double)(count - 1));
        int read_ok = corpus_token_sequences_at(data, model->context, start, input_ids, target_ids);
        if (!read_ok)
        {
            fprintf(stderr, "model_eval_loss: could not read token window\n");
            matrix_free(input);
            return 0;
        }
        int valid_ids = 1;
        for (int t = 0; t < model->context; t++)
            if (input_ids[t] < 0 || input_ids[t] >= model->vocab_size ||
                target_ids[t] < 0 || target_ids[t] >= model->vocab_size)
                valid_ids = 0;
        if (!valid_ids)
        {
            fprintf(stderr, "model_eval_loss: token ID is outside the model vocabulary\n");
            matrix_free(input);
            return 0;
        }

        model_embed_window(model, input_ids, input);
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
    *mean_loss = result.all_positions_loss;
    *windows_evaluated = result.windows;
    return ok;
}

typedef struct {
    Model *model;
    matrix *input;
    TrainingParameter parameters[MAX_POSITION_PARAMETERS];
    double loss;
    int ok;
} TrainWorker;

struct ModelTrainPool {
    Model *owner;
    int batch_size;
    int worker_count;
    size_t parameter_count;
    TrainingParameter parameters[MAX_POSITION_PARAMETERS];
    TrainWorker *workers;
    int *input_ids;
    int *target_ids;
};

void model_train_pool_free(ModelTrainPool *pool)
{
    if (pool == NULL)
        return;
    if (pool->workers != NULL)
        for (int i = 0; i < pool->worker_count; i++)
        {
            model_free(pool->workers[i].model);
            if (pool->workers[i].input != NULL)
                matrix_free(pool->workers[i].input);
        }
    free(pool->workers);
    free(pool->input_ids);
    free(pool->target_ids);
    free(pool);
}

ModelTrainPool *model_train_pool_create(Model *model, int batch_size, int workers)
{
#ifndef _OPENMP
    (void)model;
    (void)batch_size;
    (void)workers;
    fprintf(stderr, "Parallel training requires an OpenMP build.\n");
    return NULL;
#else
    if (workers < 1 || batch_size < 1 || model == NULL ||
        (size_t)batch_size > SIZE_MAX / sizeof(int) / (size_t)model->context)
    {
        fprintf(stderr, "Invalid parallel training configuration.\n");
        return NULL;
    }

    ModelTrainPool *pool = calloc(1, sizeof *pool);
    if (pool == NULL)
        goto failed;
    pool->owner = model;
    pool->batch_size = batch_size;
    pool->worker_count = workers < batch_size ? workers : batch_size;
    size_t entries = (size_t)batch_size * model->context;
    pool->workers = calloc((size_t)pool->worker_count, sizeof *pool->workers);
    pool->input_ids = malloc(entries * sizeof *pool->input_ids);
    pool->target_ids = malloc(entries * sizeof *pool->target_ids);
    if (pool->workers == NULL || pool->input_ids == NULL || pool->target_ids == NULL)
        goto failed;

    pool->parameter_count = position_parameters(model, pool->parameters);
    for (int i = 0; i < pool->worker_count; i++)
    {
        TrainWorker *worker = &pool->workers[i];
        worker->model = model_create(model->vocab_size, model->context);
        position_parameters(worker->model, worker->parameters);
        worker->input = matrix_create(model->context, model->E.cols);
    }
    return pool;

failed:
    fprintf(stderr, "Could not allocate parallel training buffers.\n");
    model_train_pool_free(pool);
    return NULL;
#endif
}

static int sample_training_window(const Model *model, const corpus *data,
                                  int *input_ids, int *target_ids)
{
    if (!corpus_sample_token_sequences(data, model->context, input_ids, target_ids))
        return 0;
    for (int t = 0; t < model->context; t++)
        if (input_ids[t] < 0 || input_ids[t] >= model->vocab_size ||
            target_ids[t] < 0 || target_ids[t] >= model->vocab_size)
        {
            fprintf(stderr, "model_train_steps: token ID is outside the model vocabulary\n");
            return 0;
        }
    return 1;
}

static int accumulate_parallel_batch(ModelTrainPool *pool, const corpus *data, double *loss)
{
    int context = pool->owner->context;
    int workers = pool->worker_count;
    for (int w = 0; w < pool->batch_size; w++)
    {
        size_t row = (size_t)w * context;
        if (!sample_training_window(pool->owner, data,
                                    pool->input_ids + row, pool->target_ids + row))
            return 0;
    }

    /* A logical worker owns a contiguous slice even if OpenMP uses fewer threads. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
    for (int i = 0; i < workers; i++)
    {
        TrainWorker *worker = &pool->workers[i];
        for (size_t p = 0; p < pool->parameter_count; p++)
            matrix_copy(worker->parameters[p].weight, pool->parameters[p].weight);
        model_zero_position_gradients(worker->model);
        worker->loss = 0.0;
        worker->ok = 1;
        int first = (int)((uint64_t)i * pool->batch_size / workers);
        int end = (int)(((uint64_t)i + 1) * pool->batch_size / workers);
        for (int w = first; w < end; w++)
        {
            size_t row = (size_t)w * context;
            const int *input = pool->input_ids + row;
            const int *targets = pool->target_ids + row;
            model_embed_window(worker->model, input, worker->input);
            if (!model_accumulate_position_gradients(worker->model, worker->input,
                                                     input, targets, &worker->loss,
                                                     pool->owner->dropout, pool->owner->training_step, w))
            {
                worker->ok = 0;
                break;
            }
        }
    }

    for (int i = 0; i < workers; i++)
        if (!pool->workers[i].ok)
        {
            fprintf(stderr, "model_train_steps: NaN or infinite loss\n");
            return 0;
        }
    *loss = 0.0;
    for (int i = 0; i < workers; i++)
    {
        const TrainWorker *worker = &pool->workers[i];
        for (size_t p = 0; p < pool->parameter_count; p++)
            matrix_accumulate(pool->parameters[p].gradient, worker->parameters[p].gradient);
        *loss += worker->loss;
    }
    return 1;
}

int model_train_steps_with_pool(Model *model, const corpus *data, int steps, float learning_rate,
                               int log_every, int batch_size, double *mean_loss,
                               ModelTrainPool *pool)
{
    if (mean_loss != NULL)
        *mean_loss = 0.0;
    if (batch_size <= 0)
    {
        fprintf(stderr, "model_train_steps: batch_size must be positive\n");
        return 0;
    }
    if (pool != NULL && (pool->owner != model || pool->batch_size != batch_size))
    {
        fprintf(stderr, "model_train_steps: parallel buffers do not match model or batch size\n");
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
    matrix *input = matrix_create(model->context, model->E.cols);
    size_t targets_per_window = (size_t)model->context;
    model_zero_position_gradients(model);

    for (int i = 0; i < steps; i++)
    {
        double batch_loss = 0.0;
        if (pool != NULL)
        {
            if (!accumulate_parallel_batch(pool, data, &batch_loss))
                goto fail;
            interval_loss += batch_loss;
            total_loss += batch_loss;
            interval_targets += (size_t)batch_size * targets_per_window;
            total_targets += (size_t)batch_size * targets_per_window;
        }
        for (int w = 0; pool == NULL && w < batch_size; w++)
        {
            if (!sample_training_window(model, data, input_ids, target_ids))
                goto fail;
            model_embed_window(model, input_ids, input);
            double window_loss = 0.0;
            if (!model_accumulate_position_gradients(model, input, input_ids, target_ids,
                                                     &window_loss, model->dropout,
                                                     model->training_step, w))
                goto invalid_loss;
            if (!isfinite(window_loss))
                goto invalid_loss;

            interval_loss += window_loss;
            total_loss += window_loss;
            interval_targets += targets_per_window;
            total_targets += targets_per_window;
        }
        model_apply_position_descent(model, learning_rate,
                                     (size_t)batch_size * targets_per_window);
        model_zero_position_gradients(model);
        model->training_step++;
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
    model_zero_position_gradients(model);
    matrix_free(input);
    return 0;
}

int model_train_steps(Model *model, const corpus *data, int steps, float learning_rate,
                      int log_every, int batch_size, double *mean_loss)
{
    return model_train_steps_with_pool(model, data, steps, learning_rate, log_every, batch_size,
                                       mean_loss, NULL);
}

static int valid_model_dims(const int32_t dims[3])
{
    return dims[2] == 1 && dims[0] >= BPE_BASE_VOCAB_SIZE &&
           valid_matrix_sizes(dims[0], dims[1]);
}

static int checkpoint_size_matches(FILE *file, int vocabulary)
{
    const uint64_t D = SLMX_WIDTH, blocks = SLMX_BLOCKS;
    const uint64_t F = 8 * D / 3, V = vocabulary;
    uint64_t floats = 2 * V * D + V + blocks * (4 * D * D + 6 * D) +
                      blocks * (3 * D * F + 2 * F + D) + 2 * D * (blocks + 1);
    uint64_t expected = MODEL_FILE_MARK_SIZE + 4 * sizeof(int32_t) +
                        (V - BPE_BASE_VOCAB_SIZE) * 2 * sizeof(int32_t) +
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
    int32_t dims[3] = {model->vocab_size, model->context, 1};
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

    const int32_t features = SLMX_CHECKPOINT_FEATURES;
    int ok = fwrite(MODEL_FILE_MARK, 1, MODEL_FILE_MARK_SIZE, file) == MODEL_FILE_MARK_SIZE
        && fwrite(&features, sizeof features, 1, file) == 1
        && fwrite(dims, sizeof *dims, 3, file) == 3
        && write_merges(file, &data->bpe)
        && write_matrix(file, &model->E)
        && write_attention(file, &model->attention1)
        && write_attention(file, &model->attention2)
        && write_matrix(file, &model->position_b)
        && write_feed_forward(file, &model->feed_forward1)
        && write_feed_forward(file, &model->feed_forward2);
    for (int b = 0; ok && b < model->extra_block_count; b++)
        ok = write_attention(file, &model->extra_blocks[b].attention) &&
             write_feed_forward(file, &model->extra_blocks[b].feed_forward);
    for (int b = 0; ok && b <= model_block_count(model); b++)
    {
        const LayerNorm *norm = b == model_block_count(model) ? &model->pre_norm->final
                                                      : &model->pre_norm->feed_forward[b];
        ok = write_matrix(file, &norm->scale) && write_matrix(file, &norm->bias);
    }

    if (ok)
        ok = write_matrix(file, &model->auxiliary_w);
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
    int32_t features, dims[3];
    if (fread(mark, 1, sizeof mark, file) != sizeof mark ||
        memcmp(mark, MODEL_FILE_MARK, sizeof mark) != 0 ||
        fread(&features, sizeof features, 1, file) != 1 ||
        features != SLMX_CHECKPOINT_FEATURES)
    {
        fprintf(stderr, "model_load: expected a lil-Shakespeare combined checkpoint\n");
        fclose(file);
        return;
    }
    if (fread(dims, sizeof *dims, 3, file) != 3 || !valid_model_dims(dims) ||
        !checkpoint_size_matches(file, dims[0]))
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

    Model *new_model = model_create(dims[0], dims[1]);
    int ok = read_matrix(file, &new_model->E)
        && read_attention(file, &new_model->attention1)
        && read_attention(file, &new_model->attention2)
        && read_matrix(file, &new_model->position_b)
        && read_feed_forward(file, &new_model->feed_forward1)
        && read_feed_forward(file, &new_model->feed_forward2);
    for (int b = 0; ok && b < new_model->extra_block_count; b++)
        ok = read_attention(file, &new_model->extra_blocks[b].attention) &&
             read_feed_forward(file, &new_model->extra_blocks[b].feed_forward);
    for (int b = 0; ok && b <= model_block_count(new_model); b++)
    {
        LayerNorm *norm = b == model_block_count(new_model) ? &new_model->pre_norm->final
                                                 : &new_model->pre_norm->feed_forward[b];
        ok = read_matrix(file, &norm->scale) && read_matrix(file, &norm->bias);
    }
    if (ok)
        ok = read_matrix(file, &new_model->auxiliary_w);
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
