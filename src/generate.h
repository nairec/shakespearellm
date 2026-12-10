#include "model.h"
#include "vocab.h"
#include <stdbool.h>
#include <stdio.h>

void generate(Model *model, const corpus *data, const char *prompt, int n_tokens,
              float temperature, bool greedy);
void generate_to_stream(Model *model, const corpus *data, const char *prompt,
                        int n_tokens, float temperature, bool greedy, FILE *out);
