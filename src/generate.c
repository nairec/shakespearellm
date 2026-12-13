#include "generate.h"
#include "matrices.h"
#include "model.h"
#include "vocab.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

typedef struct {
    int id;
    float logit;
} TokenCandidate;

static int compare_candidates(const void *left, const void *right)
{
    const TokenCandidate *a = left;
    const TokenCandidate *b = right;
    if (a->logit != b->logit)
        return a->logit > b->logit ? -1 : 1;
    return a->id - b->id;
}

static int select_token(const float *logits, const float *probabilities, int vocab_size,
                        float temperature, int top_k)
{
    int best = 0;
    for (int id = 0; id < vocab_size; id++)
    {
        if (!isfinite(logits[id]))
            return -1;
        if (logits[id] > logits[best])
            best = id;
    }
    if (top_k == 1)
        return best;

    double r = (double)rand() / ((double)RAND_MAX + 1.0);
    if (top_k >= vocab_size)
        top_k = 0;
    if (top_k == 0 && temperature == 1.0f && probabilities != NULL)
    {
        double cumulative = 0.0;
        for (int id = 0; id < vocab_size; id++)
        {
            cumulative += probabilities[id];
            if (cumulative > r)
                return id;
        }
        return best;
    }

    TokenCandidate candidates[BPE_MAX_VOCAB_SIZE];
    if (top_k > 0)
    {
        for (int id = 0; id < vocab_size; id++)
            candidates[id] = (TokenCandidate){id, logits[id]};
        qsort(candidates, (size_t)vocab_size, sizeof candidates[0], compare_candidates);
    }

    int count = top_k > 0 ? top_k : vocab_size;
    double weights[BPE_MAX_VOCAB_SIZE];
    double total = 0.0;
    for (int i = 0; i < count; i++)
    {
        float logit = top_k > 0 ? candidates[i].logit : logits[i];
        weights[i] = exp(((double)logit - logits[best]) / temperature);
        total += weights[i];
    }

    double threshold = r * total;
    double cumulative = 0.0;
    for (int i = 0; i < count; i++)
    {
        cumulative += weights[i];
        if (cumulative > threshold)
            return top_k > 0 ? candidates[i].id : i;
    }
    return best;
}

int generate_with_predictor(Model *model, const corpus *data, const char *prompt,
                            int n_tokens, float temperature, int top_k, FILE *out,
                            GeneratePredictor predict, void *state)
{
    if (model == NULL)
    {
        fprintf(stderr, "generate: model is null\n");
        return 0;
    }
    if (data == NULL)
    {
        fprintf(stderr, "generate: corpus is null\n");
        return 0;
    }
    if (prompt == NULL)
    {
        fprintf(stderr, "generate: prompt is null\n");
        return 0;
    }
    if (out == NULL)
    {
        fprintf(stderr, "generate: output stream is null\n");
        return 0;
    }

    if (!isfinite(temperature) || temperature <= 0.0f || top_k < 0)
    {
        fprintf(stderr, "generate: expected a positive finite temperature and nonnegative top-k\n");
        return 0;
    }

    if (model->vocab_size < BPE_BASE_VOCAB_SIZE || model->vocab_size > BPE_MAX_VOCAB_SIZE ||
        data->bpe.merge_count != model->vocab_size - BPE_BASE_VOCAB_SIZE)
    {
        fprintf(stderr, "generate: incompatible BPE vocabulary\n");
        return 0;
    }

    int *prompt_ids;
    size_t prompt_count;
    if (!bpe_encode(&data->bpe, (const unsigned char *)prompt, strlen(prompt),
                    &prompt_ids, &prompt_count))
    {
        fprintf(stderr, "generate: could not encode prompt\n");
        return 0;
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

    matrix *input_vects = predict == NULL ? matrix_create(model->context, model->E.cols) : NULL;
    float predicted_logits[BPE_MAX_VOCAB_SIZE];
    int ok = 1;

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
        const float *next_token_probs = NULL;
        const float *next_token_logits;
        if (predict != NULL)
        {
            if (!predict(state, ids, predicted_logits))
            {
                ok = 0;
                break;
            }
            next_token_logits = predicted_logits;
        }
        else
        {
            /* Rebuild embeddings so shifted tokens use their new window positions. */
            model_embed_window(model, ids, input_vects);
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
        }

        int best = select_token(next_token_logits, next_token_probs, model->vocab_size,
                                temperature, top_k);
        if (best < 0)
        {
            fprintf(stderr, "generate: nonfinite logits\n");
            ok = 0;
            break;
        }

        unsigned char bytes[BPE_MAX_TOKEN_BYTES];
        size_t length = bpe_decode_token(&data->bpe, best, bytes, sizeof bytes);
        if (length == 0 || fwrite(bytes, 1, length, out) != length)
        {
            fprintf(stderr, "generate: could not write token %d\n", best);
            ok = 0;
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
    if (input_vects != NULL)
        matrix_free(input_vects);
    return ok;
}

void generate_to_stream(Model *model, const corpus *data, const char *prompt,
                        int n_tokens, float temperature, int top_k, FILE *out)
{
    generate_with_predictor(model, data, prompt, n_tokens, temperature, top_k, out, NULL, NULL);
}

void generate(Model *model, const corpus *data, const char *prompt, int n_tokens,
              float temperature, int top_k)
{
    generate_to_stream(model, data, prompt, n_tokens, temperature, top_k, stdout);
}
