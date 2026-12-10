#include "generate.h"
#include "model.h"
#include "vocab.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_context(const char *text, int *context)
{
    char *end = NULL;
    long value = strtol(text, &end, 10);
    if (text[0] == '\0' || end == text || *end != '\0' ||
        value < 1 || value >= INT_MAX)
    {
        return 0;
    }
    *context = (int)value;
    return 1;
}

int main(int argc, char **argv)
{
    char line[] = "Hello, hello\n";
    char text[13 * 8 + 1];
    corpus toy = {.text = line, .length = sizeof line - 1};
    Model *model;
    int context = 6;
    optimizer_kind optimizer = OPTIMIZER_SGD;
    const char *prompt = "Hello, hello\nHello,";

    if (argc > 4)
    {
        fprintf(stderr, "Uso: %s [contexto] [sgd|adam] [prompt]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc >= 2 && !parse_context(argv[1], &context))
    {
        fprintf(stderr, "El contexto debe ser un entero positivo.\n");
        return EXIT_FAILURE;
    }
    if (argc >= 3)
    {
        if (strcmp(argv[2], "sgd") == 0)
            optimizer = OPTIMIZER_SGD;
        else if (strcmp(argv[2], "adam") == 0)
            optimizer = OPTIMIZER_ADAM;
        else
        {
            fprintf(stderr, "El optimizador debe ser 'sgd' o 'adam'.\n");
            return EXIT_FAILURE;
        }
    }
    if (argc == 4)
        prompt = argv[3];

    text[0] = '\0';
    for (int i = 0; i < 8; i++)
        strcat(text, line);
    if (!bpe_train(&toy))
        return EXIT_FAILURE;
    free(toy.token_ids);
    if (!bpe_encode(&toy.bpe, (const unsigned char *)text, strlen(text),
                    &toy.token_ids, &toy.token_count))
        return EXIT_FAILURE;
    if ((size_t)context >= toy.token_count)
    {
        fprintf(stderr, "El contexto debe ser menor que %zu tokens.\n", toy.token_count);
        free(toy.token_ids);
        return EXIT_FAILURE;
    }

    srand(1);
    model = model_create(BPE_BASE_VOCAB_SIZE + toy.bpe.merge_count, context, 32);
    model->optimizer = optimizer;

    const int steps = optimizer == OPTIMIZER_ADAM ? 10000 : 4000;
    const float learning_rate = optimizer == OPTIMIZER_ADAM ? 0.001f : 0.1f;
    printf("Toy Hello, hello | contexto=%d | optimizador=%s\n",
           context, optimizer == OPTIMIZER_ADAM ? "Adam" : "SGD");
    if (!model_train_steps(model, &toy, steps, learning_rate, 1000, 1, NULL))
    {
        model_free(model);
        free(toy.token_ids);
        return EXIT_FAILURE;
    }

    double mean_loss = 0.0;
    int input_ids[context];
    int target_ids[context];
    matrix *input = matrix_create(context, model->E.cols);
    for (int sample = 0; sample < 20; sample++)
    {
        if (!corpus_sample_token_sequences(&toy, context, input_ids, target_ids))
        {
            mean_loss = INFINITY;
            break;
        }
        model_embed_window(model, input_ids, input);
        model_forward_positions(model, input);
        float losses[context];
        if (!model_position_losses(model, target_ids, losses))
        {
            mean_loss = INFINITY;
            break;
        }
        for (int t = 0; t < context; t++)
            mean_loss += losses[t];
    }
    mean_loss /= 20.0 * context;
    printf("Pérdida media: %.6f (%s)\n", mean_loss,
           isfinite(mean_loss) ? "finita" : "no finita");

    printf("Generación desde \"%s\": ", prompt);
    generate(model, &toy, prompt, 12, 1.0f, true);
    putchar('\n');

    matrix_free(input);
    model_free(model);
    free(toy.token_ids);
    return isfinite(mean_loss) ? EXIT_SUCCESS : EXIT_FAILURE;
}
