#include "model.h"
#include "vocab.h"
#include <stdio.h>

/* top_k = 0 samples from the full vocabulary; top_k = 1 is greedy. */
void generate(Model *model, const corpus *data, const char *prompt, int n_tokens,
              float temperature, int top_k);
void generate_to_stream(Model *model, const corpus *data, const char *prompt,
                        int n_tokens, float temperature, int top_k, FILE *out);
