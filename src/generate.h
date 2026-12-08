#include "model.h"
#include "vocab.h"
#include <stdbool.h>

void generate(Model *model, const corpus *data, const char *prompt, int n_tokens,
              float temperature, bool greedy);
