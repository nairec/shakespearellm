#ifndef ACTIVATIONS_H
#define ACTIVATIONS_H

#include <stdlib.h>
#include "matrices.h"

void relu(matrix* z, matrix* out);
void relu_grad(matrix* z, matrix* out);
void activations_softmax(matrix* logits, matrix* out);

#endif

