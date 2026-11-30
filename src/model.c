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

static void matrix_accumulate(matrix *sum, const matrix *value)
{
    size_t n = (size_t)sum->rows * (size_t)sum->cols;
    for (size_t i = 0; i < n; i++)
        sum->data[i] += value->data[i];
}

static void model_zero_batch_gradients(Model *model)
{
    matrix_fill(&model->dw1, 0.0f);
    matrix_fill(&model->db1, 0.0f);
    matrix_fill(&model->dw2, 0.0f);
    matrix_fill(&model->db2, 0.0f);
    matrix_fill(&model->dE, 0.0f);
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

    matrix_own(&model->x, 1, input);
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
    matrix_release(&model->x);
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
    // Copy one_hot_x to cache x
    matrix_copy(&model->x, one_hot_x);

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

    matrix_fill(&model->step_dE, 0.0f);
    for (int t = 0; t < model->context; t++)
    {
        int id = input_ids[t];
        for (int k = 0; k < D; k++)
        {
            model->step_dE.data[id * D + k] += model->dx.data[t * D + k];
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
    // ------ Adjust weights and biases ------
    size_t n = (size_t)model->w1.rows * (size_t)model->w1.cols;
    for (size_t i = 0; i < n; i++)
    {
         model->w1.data[i] -= lr * (model->dw1.data[i] / batch_size);
    }

    n = (size_t)model->b1.rows * (size_t)model->b1.cols;
    for (size_t i = 0; i < n; i++)
    {
        model->b1.data[i] -= lr * (model->db1.data[i] / batch_size);
    }

    n = (size_t)model->w2.rows * (size_t)model->w2.cols;
    for (size_t i = 0; i < n; i++)
    {
        model->w2.data[i] -= lr * (model->dw2.data[i] / batch_size);
    }

    n = (size_t)model->b2.rows * (size_t)model->b2.cols;
    for (size_t i = 0; i < n; i++)
    {
        model->b2.data[i] -= lr * (model->db2.data[i] / batch_size);
    }

    n = (size_t)model->E.rows * (size_t)model->E.cols;
    for (size_t i = 0; i < n; i++)
    {
        model->E.data[i] -= lr * (model->dE.data[i] / batch_size);
    }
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
    size_t w1_n = (size_t)model->w1.rows * (size_t)model->w1.cols;
    size_t b1_n = (size_t)model->b1.rows * (size_t)model->b1.cols;
    size_t w2_n = (size_t)model->w2.rows * (size_t)model->w2.cols;
    size_t b2_n = (size_t)model->b2.rows * (size_t)model->b2.cols;
    size_t e_n = (size_t)model->E.rows * (size_t)model->E.cols;

    int ok = fwrite("SLM2", 1, 4, file) == 4
        && fwrite(dims, sizeof(int32_t), 3, file) == 3
        && fwrite(corpus->chars, 1, (size_t)corpus->vocab_size, file) == (size_t)corpus->vocab_size
        && fwrite(model->E.data, sizeof(float), e_n, file) == e_n
        && fwrite(model->w1.data, sizeof(float), w1_n, file) == w1_n
        && fwrite(model->b1.data, sizeof(float), b1_n, file) == b1_n
        && fwrite(model->w2.data, sizeof(float), w2_n, file) == w2_n
        && fwrite(model->b2.data, sizeof(float), b2_n, file) == b2_n;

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

    char mark[4];
    if (fread(mark, 1, 4, file) != 4 || memcmp(mark, "SLM2", 4) != 0) {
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

    size_t w1_n = (size_t)new_model->w1.rows * (size_t)new_model->w1.cols;
    size_t b1_n = (size_t)new_model->b1.rows * (size_t)new_model->b1.cols;
    size_t w2_n = (size_t)new_model->w2.rows * (size_t)new_model->w2.cols;
    size_t b2_n = (size_t)new_model->b2.rows * (size_t)new_model->b2.cols;
    size_t e_n = (size_t)new_model->E.rows * (size_t)new_model->E.cols;

    int ok = fread(new_model->E.data, sizeof(float), e_n, file) == e_n
        && fread(new_model->w1.data, sizeof(float), w1_n, file) == w1_n
        && fread(new_model->b1.data, sizeof(float), b1_n, file) == b1_n
        && fread(new_model->w2.data, sizeof(float), w2_n, file) == w2_n
        && fread(new_model->b2.data, sizeof(float), b2_n, file) == b2_n;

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
