#include "model.h"
#include "vocab.h"
#include <stdbool.h>

void generate(Model* model, corpus* corpus, char* prompt, int n_chars, float temperature, bool greedy);
