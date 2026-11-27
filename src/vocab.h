#ifndef VOCAB_H
#define VOCAB_H

#include <stddef.h>
#include "matrices.h"

typedef struct {
    char* text;
    size_t length;
    unsigned char chars[256];
    int vocab_size;
    int stoi[256];
} corpus;

void corpus_load(char* path, corpus* corpus);
void corpus_build_vocab(corpus* corpus);
int vocab_encode_char(corpus* corpus, char c);
unsigned char vocab_decode_char(corpus* corpus, int id);

void corpus_sample(corpus* corpus, int context, int* input_ids, int* target_id);
void vocab_window_to_one_hot(corpus *corpus, int *input_ids, int context, matrix *out);

#endif