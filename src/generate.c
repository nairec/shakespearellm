#include "generate.h"
#include "activations.h"
#include "matrices.h"
#include "model.h"
#include "vocab.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void generate(Model *model, corpus* corpus, char *prompt, int n_chars, float temperature, bool greedy)
{
    if (model == NULL)
    {
        fprintf(stderr, "generate: model is null\n");
        return;
    }
    if (corpus == NULL)
    {
        fprintf(stderr, "generate: corpus is null\n");
        return;
    }
    if (prompt == NULL)
    {
        fprintf(stderr, "generate: prompt is null\n");
        return;
    }

    if (temperature <= 0.0f) {
        fprintf(stderr, "generate: temperature must be positive\n");
        return;
    }

    int context = model->context;
    char buffer[context];
    int prompt_len = prompt == NULL ? 0 : (int)strlen(prompt);
    int start = prompt_len > context ? prompt_len - context : 0;
    int copy = prompt_len - start;
    int pad = context - copy;
    int c;
    int embed = model->E.cols;
    matrix *input_vects = matrix_create(1, context * embed);
    matrix *logits_scaled = matrix_create(1, model->vocab_size);

    for (int i = 0; i < pad; i++)
        buffer[i] = ' ';
    for (int i = 0; i < copy; i++)
        buffer[pad + i] = prompt[start + i];

    for (int i = 0; i < n_chars; i++)
    {
        int ids[context];
        for (c = 0; c < context; c++)
        {
            ids[c] = vocab_encode_char(corpus, buffer[c]);
            if (ids[c] == -1)
            {
                fprintf(stderr, "generate: character not on the model's vocabulary");
                matrix_free(input_vects);
                matrix_free(logits_scaled);
                return;
            }
        }

        /* Concatenate each context character's embedding row into the input vector. */
        for (int t = 0; t < context; t++)
        {
            int id = ids[t];
            for (int k = 0; k < embed; k++)
            {
                input_vects->data[t * embed + k] = model->E.data[id * embed + k];
            }
        }
        model_forward(model, input_vects);

        // If greedy mode is activated, highest probability logit is taken as next character
        // If not, a random number is sampled and the logit with the highest accumulated probability is chosen
        int best = 0;
        if (greedy)
        {
            for (int id = 1; id < model->vocab_size; id++)
            {
                if (model->probs.data[id] > model->probs.data[best])
                    best = id;
            }
        } else 
        {
           
            if (temperature != 1.0f) // Skips activations scaling if temp == 1
            {
                matrix_copy(logits_scaled, &model->z2);
                for (int id = 0; id < model->vocab_size; id++)
                    logits_scaled->data[id] /= temperature;
                activations_softmax(logits_scaled, &model->probs);
            }


            float r = (float)rand() / ((float)RAND_MAX + 1.0f);
            float acc = 0.0f;
            best = model->vocab_size - 1;
            for (int id = 0; id < model->vocab_size; id++)
            {
                acc += model->probs.data[id];
                if (acc > r)
                {
                    best = id;
                    break;
                }
            }
        }

        char predicted_char = vocab_decode_char(corpus, best);
        fprintf(stdout, "%c", predicted_char);
        for (c = 0; c < context - 1; c++)
        {
            buffer[c] = buffer[c+1];
        }
        buffer[c] = predicted_char;
    }
    matrix_free(input_vects);
    matrix_free(logits_scaled);
}