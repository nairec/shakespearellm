#include "vocab.h"
#include <stdio.h>
#include <stdlib.h>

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

void corpus_sample(corpus *corpus, int context, int *input_ids, int *target_id)
{
    size_t windows = corpus->length - (size_t)context;
    size_t i_initial = (((size_t)rand() << 15) | (size_t)rand()) % windows;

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


