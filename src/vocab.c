#include "vocab.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BPE_PAIR_COUNT = BPE_MAX_VOCAB_SIZE * BPE_MAX_VOCAB_SIZE };

/* Helper function for loading text file into corpus text */
char* load_file(const char* path, size_t* len) {
    FILE* file = NULL;
    if (fopen_s(&file, path, "rb") != 0 || !file) return NULL;

    // 1. Get file size
    fseek(file, 0, SEEK_END);
    long length = ftell(file);
    fseek(file, 0, SEEK_SET);

    *len = length;

    if (length < 0) {
        fclose(file);
        return NULL;
    }

    // 2. Allocate memory (+1 for null terminator)
    char* buffer = (char*)malloc(length + 1);
    if (!buffer) {
        fclose(file);
        return NULL;
    }

    // 3. Read file content
    size_t bytes_read = fread(buffer, 1, length, file);
    buffer[bytes_read] = '\0'; // Ensure null termination

    fclose(file);
    return buffer;
}

void corpus_load(char *path, corpus *corpus)
{
    size_t len = 0;
    char* text = load_file(path, &len);
    if (!text) {
        fprintf(stderr, "corpus_load: Failure loading text file into corpus\n");
        exit(EXIT_FAILURE);
    }

    corpus->text = text;
    corpus->length = len;
}

static size_t next_paragraph_boundary(const char *text, size_t length, size_t position)
{
    for (size_t i = position; i < length; i++)
    {
        if (text[i] != '\n')
            continue;

        size_t next = i + 1;
        if (next < length && text[next] == '\r')
            next++;
        if (next < length && text[next] == '\n')
            return next + 1;
    }
    return length;
}

int corpus_split_paragraphs(const char *text, size_t length, CorpusSplit *split)
{
    if (text == NULL || split == NULL || length < 3)
        return 0;

    size_t train_target = length / 10 * 9 + length % 10 * 9 / 10;
    size_t validation_target = train_target + length / 20;
    if (validation_target >= length)
        return 0;

    size_t train_end = next_paragraph_boundary(text, length, train_target);
    if (train_end == length)
        return 0;
    size_t validation_end = next_paragraph_boundary(text, length, validation_target);
    if (validation_end <= train_end || validation_end >= length)
        return 0;

    *split = (CorpusSplit){
        .train = {0, train_end},
        .validation = {train_end, validation_end - train_end},
        .test = {validation_end, length - validation_end}
    };
    return 1;
}

static int copy_byte_ids(const unsigned char *bytes, size_t length, int **ids)
{
    *ids = NULL;
    if (length == 0)
        return 1;
    if (length > SIZE_MAX / sizeof **ids)
        return 0;

    *ids = malloc(length * sizeof **ids);
    if (*ids == NULL)
        return 0;

    for (size_t i = 0; i < length; i++)
        (*ids)[i] = bytes[i];
    return 1;
}

static size_t bpe_apply_merge(int *ids, size_t count, BpeMerge merge, int new_id)
{
    size_t written = 0;
    for (size_t i = 0; i < count;)
    {
        if (i + 1 < count && ids[i] == merge.left && ids[i + 1] == merge.right)
        {
            ids[written++] = new_id;
            i += 2;
        }
        else
        {
            ids[written++] = ids[i++];
        }
    }
    return written;
}

static int bpe_merge_once(BpeTokenizer *bpe, int *ids, size_t *count,
                          size_t *frequencies)
{
    memset(frequencies, 0, BPE_PAIR_COUNT * sizeof *frequencies);

    size_t best_frequency = 0;
    int best_pair = 0;
    for (size_t i = 1; i < *count; i++)
    {
        int left = ids[i - 1];
        int right = ids[i];
        if (bpe->token_lengths[left] + bpe->token_lengths[right] > BPE_MAX_TOKEN_BYTES)
            continue;

        /* Pair indices sort by left ID, then right ID. */
        int pair = left * BPE_MAX_VOCAB_SIZE + right;
        size_t frequency = ++frequencies[pair];
        if (frequency > best_frequency ||
            (frequency == best_frequency && pair < best_pair))
        {
            best_frequency = frequency;
            best_pair = pair;
        }
    }
    if (best_frequency < 2)
        return 0;

    int left = best_pair / BPE_MAX_VOCAB_SIZE;
    int right = best_pair % BPE_MAX_VOCAB_SIZE;
    int new_id = BPE_BASE_VOCAB_SIZE + bpe->merge_count;
    BpeMerge merge = {left, right};
    bpe->merges[bpe->merge_count++] = merge;
    bpe->token_lengths[new_id] = bpe->token_lengths[left] + bpe->token_lengths[right];
    *count = bpe_apply_merge(ids, *count, merge, new_id);
    return 1;
}

int bpe_train(corpus *data)
{
    size_t count = data->length;
    int *ids;

    if (!copy_byte_ids((const unsigned char *)data->text, count, &ids))
        return 0;

    BpeTokenizer bpe = {0};
    for (int id = 0; id < BPE_BASE_VOCAB_SIZE; id++)
        bpe.token_lengths[id] = 1;

    if (count >= 3)
    {
        size_t *frequencies = malloc(BPE_PAIR_COUNT * sizeof *frequencies);
        if (frequencies == NULL)
        {
            free(ids);
            return 0;
        }

        while (bpe.merge_count < BPE_MAX_MERGES && count >= 3)
        {
            if (!bpe_merge_once(&bpe, ids, &count, frequencies))
                break;
        }
        free(frequencies);
    }

    free(data->token_ids);
    data->bpe = bpe;
    data->token_ids = ids;
    data->token_count = count;
    return 1;
}

int bpe_encode(const BpeTokenizer *bpe, const unsigned char *bytes, size_t length,
               int **ids, size_t *count)
{
    *count = 0;
    if (!copy_byte_ids(bytes, length, ids))
        return 0;

    *count = length;
    for (int k = 0; k < bpe->merge_count && *count >= 2; k++)
        *count = bpe_apply_merge(*ids, *count, bpe->merges[k], BPE_BASE_VOCAB_SIZE + k);
    return 1;
}

static unsigned char *bpe_expand_token(const BpeTokenizer *bpe, int id,
                                       unsigned char *out)
{
    if (id < BPE_BASE_VOCAB_SIZE)
    {
        *out = (unsigned char)id;
        return out + 1;
    }

    BpeMerge merge = bpe->merges[id - BPE_BASE_VOCAB_SIZE];
    out = bpe_expand_token(bpe, merge.left, out);
    return bpe_expand_token(bpe, merge.right, out);
}

size_t bpe_decode_token(const BpeTokenizer *bpe, int id, unsigned char *out,
                        size_t capacity)
{
    if (id < 0 || id >= BPE_BASE_VOCAB_SIZE + bpe->merge_count ||
        capacity < bpe->token_lengths[id])
        return 0;

    return (size_t)(bpe_expand_token(bpe, id, out) - out);
}

void corpus_build_vocab(corpus *corpus)
{
    unsigned char seen[256] = {0};
    for (size_t i = 0; i < corpus->length; i++)
        seen[(unsigned char)corpus->text[i]] = 1;
    
    int v = 0;
    for (int b = 0; b < 256; b++) {
        corpus->stoi[b] = -1;
        if (seen[b]) {
            corpus->chars[v] = (unsigned char)b;
            corpus->stoi[b] = v;
            v++;
        }
    }
    corpus->vocab_size = v;
}

int vocab_encode_char(corpus *corpus, char c)
{
    return corpus->stoi[(unsigned char)c];
}

unsigned char vocab_decode_char(corpus *corpus, int id)
{
    return corpus->chars[(size_t)id];
}

static size_t random_window_start(size_t windows)
{
    return (((size_t)rand() << 15) | (size_t)rand()) % windows;
}

size_t corpus_token_window_count(const corpus *data, int context)
{
    if (context <= 0 || data->token_ids == NULL || (size_t)context >= data->token_count)
        return 0;
    return data->token_count - (size_t)context;
}

int corpus_token_window_at(const corpus *data, int context, size_t start,
                           int *input_ids, int *target_id)
{
    if (start >= corpus_token_window_count(data, context))
        return 0;

    size_t width = (size_t)context;
    memcpy(input_ids, data->token_ids + start, width * sizeof *input_ids);
    *target_id = data->token_ids[start + width];
    return 1;
}

int corpus_sample_tokens(const corpus *data, int context, int *input_ids, int *target_id)
{
    size_t windows = corpus_token_window_count(data, context);
    if (windows == 0)
        return 0;

    return corpus_token_window_at(data, context, random_window_start(windows),
                                  input_ids, target_id);
}

int corpus_token_sequences_at(const corpus *data, int context, size_t start,
                              int *input_ids, int *target_ids)
{
    if (start >= corpus_token_window_count(data, context))
        return 0;

    size_t width = (size_t)context;
    memcpy(input_ids, data->token_ids + start, width * sizeof *input_ids);
    memcpy(target_ids, data->token_ids + start + 1, width * sizeof *target_ids);
    return 1;
}

int corpus_sample_token_sequences(const corpus *data, int context,
                                  int *input_ids, int *target_ids)
{
    size_t windows = corpus_token_window_count(data, context);
    if (windows == 0)
        return 0;

    return corpus_token_sequences_at(data, context, random_window_start(windows),
                                     input_ids, target_ids);
}

void corpus_sample(corpus *corpus, int context, int *input_ids, int *target_id)
{
    size_t windows = corpus->length - (size_t)context;
    size_t i_initial = random_window_start(windows);

    size_t j = 0;
    for (size_t i = i_initial; i <= (i_initial + context - 1); i++)
    {
        input_ids[j++] = vocab_encode_char(corpus, corpus->text[i]);
    }
    *target_id = vocab_encode_char(corpus, corpus->text[i_initial + (size_t)context]);
}

void vocab_window_to_one_hot(corpus* corpus, int* input_ids, int context, matrix* out)
{
    int exp_cols = corpus->vocab_size * context;
    if (out->rows != 1 || out->cols != exp_cols)
    {
        fprintf(stderr, "vocab_window_to_one_hot: out matrix is not of expected shape (%d, %d), actual shape: (%d, %d)\n", 1, exp_cols, out->rows, out->cols);
        exit(EXIT_FAILURE);
    }

    matrix_fill(out, 0.0f);
    for (int t = 0; t < context; t++)
    {
        int id = input_ids[t];
        matrix_set(out, 0, t * corpus->vocab_size + id, 1.0f, false);
    }
}


