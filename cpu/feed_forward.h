#ifndef FEED_FORWARD_H
#define FEED_FORWARD_H

#include "matrices.h"
#include <stdint.h>

enum {
    FF_W1, FF_B1, FF_W2, FF_B2, FF_PARAMETER_COUNT
};

typedef struct {
    matrix *value;
    matrix *gradient;
    matrix *first_moment;
    matrix *second_moment;
} FeedForwardParameter;

typedef struct {
    FeedForwardParameter parameters[FF_PARAMETER_COUNT];
    matrix *hidden;
    matrix *gate_inputs;
    matrix *output;
    float hidden_gradient_scale;
    float dropout;
    uint32_t dropout_key;
} FeedForward;

void feed_forward_init_swiglu(FeedForward *block, int context, int width);
void feed_forward_free(FeedForward *block);
void feed_forward_run(FeedForward *block, const matrix *input);
void feed_forward_run_with_dropout(FeedForward *block, const matrix *input,
                                   float dropout, uint32_t key);
void feed_forward_run_branch(FeedForward *block, const matrix *input, const matrix *residual,
                             float dropout, uint32_t key);
void feed_forward_backward_branch(FeedForward *block, const matrix *input,
                                  const matrix *doutput, matrix *dinput, int include_residual);
void feed_forward_zero_gradients(FeedForward *block);
/* Accumulates parameter gradients and writes the input gradient to a separate buffer. */
void feed_forward_backward(FeedForward *block, const matrix *input,
                           const matrix *doutput, matrix *dinput);

#endif
