#ifndef VOCAB_H
#define VOCAB_H

#include <stddef.h>
#include "matrices.h"

enum {
    BPE_BASE_VOCAB_SIZE = 256,
    BPE_MAX_VOCAB_SIZE = 512,
    BPE_MAX_MERGES = BPE_MAX_VOCAB_SIZE - BPE_BASE_VOCAB_SIZE,
    BPE_MAX_TOKEN_BYTES = 256
};

typedef struct {
    int left;
    int right;
} BpeMerge;

typedef struct {
    BpeMerge merges[BPE_MAX_MERGES];
    int merge_count;
    size_t token_lengths[BPE_MAX_VOCAB_SIZE];
} BpeTokenizer;

typedef struct {
    char* text;
    size_t length;
    unsigned char chars[256];
    int vocab_size;
    int stoi[256];

    BpeTokenizer bpe;
    int *token_ids;
    size_t token_count;
} corpus;

typedef struct {
    size_t start;
    size_t length;
} CorpusRange;

typedef struct {
    CorpusRange train;
    CorpusRange validation;
    CorpusRange test;
} CorpusSplit;

/* Divide byte ranges at paragraph boundaries into deterministic 90/5/5 sets. */
int corpus_split_paragraphs(const char *text, size_t length, CorpusSplit *split);

void corpus_load(const char *path, corpus *corpus);
/* Train BPE and store the final token sequence. Zero-initialize the corpus
 * before first use and free token_ids when done. Returns 0 on allocation failure. */
int bpe_train(corpus *data);
/* Encode bytes with a trained tokenizer. Returns 1 on success. Free *ids when done. */
int bpe_encode(const BpeTokenizer *bpe, const unsigned char *bytes, size_t length,
               int **ids, size_t *count);
/* Writes the raw bytes of one token. Returns their count, or 0 if the ID is
 * invalid or the output buffer is too small. */
size_t bpe_decode_token(const BpeTokenizer *bpe, int id, unsigned char *out,
                        size_t capacity);
void corpus_build_vocab(corpus* corpus);
int vocab_encode_char(corpus* corpus, char c);
unsigned char vocab_decode_char(corpus* corpus, int id);

/* Copy context tokens and the following target. Return 0 if no window fits. */
int corpus_sample_tokens(const corpus *data, int context, int *input_ids, int *target_id);
/* Return the number of valid context/target windows, or 0 when none fit. */
size_t corpus_token_window_count(const corpus *data, int context);
/* Copy the window at start. Return 0 if it does not fit. */
int corpus_token_window_at(const corpus *data, int context, size_t start,
                           int *input_ids, int *target_id);
/* Copy context inputs and their one-token-shifted targets from one block. */
int corpus_token_sequences_at(const corpus *data, int context, size_t start,
                              int *input_ids, int *target_ids);
/* Sample a shifted input/target sequence pair from one block. */
int corpus_sample_token_sequences(const corpus *data, int context,
                                  int *input_ids, int *target_ids);
void corpus_sample(corpus* corpus, int context, int* input_ids, int* target_id);
void vocab_window_to_one_hot(corpus *corpus, int *input_ids, int context, matrix *out);

#endif
