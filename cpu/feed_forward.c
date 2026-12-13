#include "feed_forward.h"
#include "dropout.h"

#include <math.h>
#include <string.h>

void feed_forward_init(FeedForward *block, int context, int width)
{
    int hidden = FF_EXPANSION * width;
    const int rows[] = {width, 1, hidden, 1};
    const int cols[] = {hidden, hidden, width, width};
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
    const matrix *w1 = block->parameters[FF_W1].value;
    const matrix *b1 = block->parameters[FF_B1].value;
    const matrix *w2 = block->parameters[FF_W2].value;
    const matrix *b2 = block->parameters[FF_B2].value;
    int width = input->cols;
    int hidden = w1->cols;
    block->hidden_gradient_scale = 1.0f / (1.0f - dropout);

    for (int t = 0; t < input->rows; t++)
    {
        const float *x = input->data + (size_t)t * width;
        float *h = block->hidden->data + (size_t)t * hidden;
        float *y = block->output->data + (size_t)t * width;
        memcpy(h, b1->data, (size_t)hidden * sizeof *h);
        for (int d = 0; d < width; d++)
            for (int k = 0; k < hidden; k++)
                h[k] += x[d] * w1->data[(size_t)d * hidden + k];
        for (int k = 0; k < hidden; k++)
            if (h[k] < 0.0f || (dropout > 0.0f &&
                !dropout_keep(key, (uint32_t)((size_t)t * hidden + k), dropout)))
                h[k] = 0.0f;
            else if (dropout > 0.0f)
                h[k] *= block->hidden_gradient_scale;
        memcpy(y, b2->data, (size_t)width * sizeof *y);
        for (int k = 0; k < hidden; k++)
            for (int d = 0; d < width; d++)
                y[d] += h[k] * w2->data[(size_t)k * width + d];
        for (int d = 0; d < width; d++)
            y[d] += x[d];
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
    const matrix *w1 = block->parameters[FF_W1].value;
    const matrix *w2 = block->parameters[FF_W2].value;
    float *dw1 = block->parameters[FF_W1].gradient->data;
    float *db1 = block->parameters[FF_B1].gradient->data;
    float *dw2 = block->parameters[FF_W2].gradient->data;
    float *db2 = block->parameters[FF_B2].gradient->data;
    int width = input->cols;
    int hidden = w1->cols;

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
            dx[d] = dy[d];
        }
        for (int k = 0; k < hidden; k++)
        {
            if (h[k] <= 0.0f)
                continue;
            size_t w2_row = (size_t)k * width;
            float dz = 0.0f;
            for (int d = 0; d < width; d++)
            {
                dw2[w2_row + d] += h[k] * dy[d];
                dz += w2->data[w2_row + d] * dy[d];
            }
            dz *= block->hidden_gradient_scale;
            db1[k] += dz;
            for (int d = 0; d < width; d++)
            {
                size_t index = (size_t)d * hidden + k;
                dw1[index] += x[d] * dz;
                dx[d] += w1->data[index] * dz;
            }
        }
    }
}
