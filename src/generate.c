#include "generate.h"
#include "activations.h"
#include "matrices.h"
#include "model.h"
#include "vocab.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

void generate_to_stream(Model *model, const corpus *data, const char *prompt,
                        int n_tokens, float temperature, bool greedy, FILE *out)
{
    if (model == NULL)
    {
        fprintf(stderr, "generate: model is null\n");
        return;
    }
    if (data == NULL)
    {
        fprintf(stderr, "generate: corpus is null\n");
        return;
    }
    if (prompt == NULL)
    {
        fprintf(stderr, "generate: prompt is null\n");
        return;
    }
    if (out == NULL)
    {
        fprintf(stderr, "generate: output stream is null\n");
        return;
    }

    if (temperature <= 0.0f) {
        fprintf(stderr, "generate: temperature must be positive\n");
        return;
    }

    if (model->vocab_size != BPE_BASE_VOCAB_SIZE + data->bpe.merge_count)
    {
        fprintf(stderr, "generate: incompatible BPE vocabulary\n");
        return;
    }

    int *prompt_ids;
    size_t prompt_count;
    if (!bpe_encode(&data->bpe, (const unsigned char *)prompt, strlen(prompt),
                    &prompt_ids, &prompt_count))
    {
        fprintf(stderr, "generate: could not encode prompt\n");
        return;
    }

    size_t context = (size_t)model->context;
    int ids[context];
    size_t copy = prompt_count < context ? prompt_count : context;
    size_t pad = context - copy;
    for (size_t i = 0; i < pad; i++)
        ids[i] = ' ';
    if (copy > 0)
        memcpy(ids + pad, prompt_ids + prompt_count - copy, copy * sizeof *ids);
    free(prompt_ids);

    matrix *input_vects = matrix_create(model->context, model->E.cols);
    matrix *logits_scaled = matrix_create(1, model->vocab_size);

#ifdef _WIN32
    int stdout_mode = -1;
    if (out == stdout)
    {
        fflush(out);
        stdout_mode = _setmode(_fileno(out), _O_BINARY);
    }
#endif
    for (int i = 0; i < n_tokens; i++)
    {
        model_embed_window(model, ids, input_vects);
        const float *next_token_probs;
        const float *next_token_logits;
        if (model->architecture != MODEL_ARCH_LEGACY_FLAT)
        {
            model_forward_positions(model, input_vects);
            size_t last_row = (context - 1) * (size_t)model->vocab_size;
            next_token_probs = model->position_probs.data + last_row;
            next_token_logits = model->position_logits.data + last_row;
        }
        else
        {
            model_forward(model, input_vects);
            next_token_probs = model->probs.data;
            next_token_logits = model->z2.data;
        }

        // If greedy mode is activated, highest probability logit is taken as next character
        // If not, a random number is sampled and the logit with the highest accumulated probability is chosen
        int best = 0;
        if (greedy)
        {
            for (int id = 1; id < model->vocab_size; id++)
            {
                if (next_token_probs[id] > next_token_probs[best])
                    best = id;
            }
        } else 
        {
           
            if (temperature != 1.0f) // Skips activations scaling if temp == 1
            {
                memcpy(logits_scaled->data, next_token_logits,
                       (size_t)model->vocab_size * sizeof *logits_scaled->data);
                for (int id = 0; id < model->vocab_size; id++)
                    logits_scaled->data[id] /= temperature;
                activations_softmax(logits_scaled, logits_scaled);
                next_token_probs = logits_scaled->data;
            }


            float r = (float)rand() / ((float)RAND_MAX + 1.0f);
            float acc = 0.0f;
            best = model->vocab_size - 1;
            for (int id = 0; id < model->vocab_size; id++)
            {
                acc += next_token_probs[id];
                if (acc > r)
                {
                    best = id;
                    break;
                }
            }
        }

        unsigned char bytes[BPE_MAX_TOKEN_BYTES];
        size_t length = bpe_decode_token(&data->bpe, best, bytes, sizeof bytes);
        if (length == 0 || fwrite(bytes, 1, length, out) != length)
        {
            fprintf(stderr, "generate: could not write token %d\n", best);
            break;
        }
        memmove(ids, ids + 1, (context - 1) * sizeof *ids);
        ids[context - 1] = best;
    }
#ifdef _WIN32
    if (out == stdout && stdout_mode != -1)
    {
        fflush(out);
        _setmode(_fileno(out), stdout_mode);
    }
#endif
    matrix_free(input_vects);
    matrix_free(logits_scaled);
}

void generate(Model *model, const corpus *data, const char *prompt, int n_tokens,
              float temperature, bool greedy)
{
    generate_to_stream(model, data, prompt, n_tokens, temperature, greedy, stdout);
}
