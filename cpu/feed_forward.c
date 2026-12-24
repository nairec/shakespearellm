#include "feed_forward.h"
#include "dropout.h"

#include <math.h>
#include <string.h>

void feed_forward_init_swiglu(FeedForward *block, int context, int width)
{
    int hidden = 8 * width / 3;
    int input_channels = 2 * hidden;
    const int rows[] = {width, 1, hidden, 1};
    const int cols[] = {input_channels, input_channels, width, width};
    for (int i = 0; i < FF_PARAMETER_COUNT; i++)
    {
        FeedForwardParameter *p = &block->parameters[i];
        p->value = matrix_create(rows[i], cols[i]);
        p->gradient = matrix_create(rows[i], cols[i]);
        p->first_moment = matrix_create(rows[i], cols[i]);
        p->second_moment = matrix_create(rows[i], cols[i]);
    }

    float limit = sqrtf(6.0f / (width + hidden));
    matrix_rand_uniform(block->parameters[FF_W1].value, -limit, limit);
    matrix_rand_uniform(block->parameters[FF_W2].value, -limit, limit);
    block->hidden = matrix_create(context, hidden);
    block->output = matrix_create(context, width);
    block->gate_inputs = matrix_create(context, input_channels);
}

void feed_forward_free(FeedForward *block)
{
    if (block->output == NULL)
        return;
    for (int i = 0; i < FF_PARAMETER_COUNT; i++)
    {
        FeedForwardParameter *p = &block->parameters[i];
        matrix_free(p->value);
        matrix_free(p->gradient);
        matrix_free(p->first_moment);
        matrix_free(p->second_moment);
    }
    matrix_free(block->gate_inputs);
    matrix_free(block->hidden);
    matrix_free(block->output);
}

void feed_forward_run(FeedForward *block, const matrix *input)
{
    feed_forward_run_with_dropout(block, input, 0.0f, 0);
}

void feed_forward_run_with_dropout(FeedForward *block, const matrix *input,
                                   float dropout, uint32_t key)
{
    feed_forward_run_branch(block, input, input, dropout, key);
}

void feed_forward_run_branch(FeedForward *block, const matrix *input, const matrix *residual,
                             float dropout, uint32_t key)
{
    const matrix *w1 = block->parameters[FF_W1].value;
    const matrix *b1 = block->parameters[FF_B1].value;
    const matrix *w2 = block->parameters[FF_W2].value;
    const matrix *b2 = block->parameters[FF_B2].value;
    int width = input->cols;
    int hidden = w2->rows;
    block->hidden_gradient_scale = 1.0f / (1.0f - dropout);
    block->dropout = dropout;
    block->dropout_key = key;

    for (int t = 0; t < input->rows; t++)
    {
        const float *x = input->data + (size_t)t * width;
        float *h = block->hidden->data + (size_t)t * hidden;
        float *y = block->output->data + (size_t)t * width;
        float *projected = block->gate_inputs->data + (size_t)t * w1->cols;
        memcpy(projected, b1->data, (size_t)w1->cols * sizeof *projected);
        for (int d = 0; d < width; d++)
            for (int k = 0; k < w1->cols; k++)
                projected[k] += x[d] * w1->data[(size_t)d * w1->cols + k];
        for (int k = 0; k < hidden; k++)
            h[k] = projected[k] / (1.0f + expf(-projected[k])) * projected[k + hidden];
        for (int k = 0; k < hidden; k++)
            if (dropout > 0.0f &&
                !dropout_keep(key, (uint32_t)((size_t)t * hidden + k), dropout))
                h[k] = 0.0f;
            else if (dropout > 0.0f)
                h[k] *= block->hidden_gradient_scale;
        memcpy(y, b2->data, (size_t)width * sizeof *y);
        for (int k = 0; k < hidden; k++)
            for (int d = 0; d < width; d++)
                y[d] += h[k] * w2->data[(size_t)k * width + d];
        for (int d = 0; d < width; d++)
            y[d] += residual->data[(size_t)t * width + d];
    }
}

void feed_forward_zero_gradients(FeedForward *block)
{
    for (int i = 0; i < FF_PARAMETER_COUNT; i++)
        matrix_fill(block->parameters[i].gradient, 0.0f);
}

void feed_forward_backward(FeedForward *block, const matrix *input,
                           const matrix *doutput, matrix *dinput)
{
    feed_forward_backward_branch(block, input, doutput, dinput, 1);
}

void feed_forward_backward_branch(FeedForward *block, const matrix *input,
                                  const matrix *doutput, matrix *dinput, int include_residual)
{
    const matrix *w1 = block->parameters[FF_W1].value;
    const matrix *w2 = block->parameters[FF_W2].value;
    float *dw1 = block->parameters[FF_W1].gradient->data;
    float *db1 = block->parameters[FF_B1].gradient->data;
    float *dw2 = block->parameters[FF_W2].gradient->data;
    float *db2 = block->parameters[FF_B2].gradient->data;
    int width = input->cols;
    int hidden = w2->rows;

    for (int t = 0; t < input->rows; t++)
    {
        size_t row = (size_t)t * width;
        const float *x = input->data + row;
        const float *dy = doutput->data + row;
        float *dx = dinput->data + row;
        const float *h = block->hidden->data + (size_t)t * hidden;

        for (int d = 0; d < width; d++)
        {
            db2[d] += dy[d];
            dx[d] = include_residual ? dy[d] : 0.0f;
        }
        for (int k = 0; k < hidden; k++)
        {
            if (block->dropout > 0.0f &&
                !dropout_keep(block->dropout_key, (uint32_t)((size_t)t * hidden + k), block->dropout))
                continue;
            size_t w2_row = (size_t)k * width;
            float dz = 0.0f;
            for (int d = 0; d < width; d++)
            {
                dw2[w2_row + d] += h[k] * dy[d];
                dz += w2->data[w2_row + d] * dy[d];
            }
            dz *= block->hidden_gradient_scale;
            const float *gate = block->gate_inputs->data + (size_t)t * w1->cols;
            float sigmoid = 1.0f / (1.0f + expf(-gate[k]));
            float branch[2] = {
                dz * gate[k + hidden] * sigmoid * (1.0f + gate[k] * (1.0f - sigmoid)),
                dz * gate[k] * sigmoid
            };
            for (int b = 0; b < 2; b++)
            {
                int channel = k + b * hidden;
                db1[channel] += branch[b];
                for (int d = 0; d < width; d++)
                {
                    size_t index = (size_t)d * w1->cols + channel;
                    dw1[index] += x[d] * branch[b];
                    dx[d] += w1->data[index] * branch[b];
                }
            }
        }
    }
}
