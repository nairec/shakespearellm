#include "generate.h"
#include "model.h"
#include "vocab.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_context(const char *text, int *context)
{
    char *end = NULL;
    long value = strtol(text, &end, 10);
    if (text[0] == '\0' || end == text || *end != '\0' ||
        value < 1 || value > 103)
    {
        return 0;
    }
    *context = (int)value;
    return 1;
}

int main(int argc, char **argv)
{
    const char *line = "Hello, hello\n";
    char text[13 * 8 + 1];
    corpus toy = {0};
    Model *model;
    int context = 6;
    optimizer_kind optimizer = OPTIMIZER_SGD;
    const char *prompt = "Hell";

    if (argc > 4)
    {
        fprintf(stderr, "Uso: %s [contexto] [sgd|adam] [prompt]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc >= 2 && !parse_context(argv[1], &context))
    {
        fprintf(stderr, "El contexto debe ser un entero entre 1 y 103.\n");
        return EXIT_FAILURE;
    }
    if (argc == 3)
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
    toy.text = text;
    toy.length = strlen(text);
    corpus_build_vocab(&toy);

    srand(1);
    model = model_create(toy.vocab_size, context, 32);
    model->optimizer = optimizer;

    const int steps = optimizer == OPTIMIZER_ADAM ? 10000 : 4000;
    const float learning_rate = optimizer == OPTIMIZER_ADAM ? 0.001f : 0.1f;
    printf("Toy Hello, hello | contexto=%d | optimizador=%s\n",
           context, optimizer == OPTIMIZER_ADAM ? "Adam" : "SGD");
    model_train_steps(model, &toy, steps, learning_rate, 1000, 1);

    float mean_loss = 0.0f;
    int input_ids[context];
    int target_id;
    matrix *input = matrix_create(1, context * model->E.cols);
    for (int sample = 0; sample < 20; sample++)
    {
        corpus_sample(&toy, context, input_ids, &target_id);
        for (int t = 0; t < context; t++)
        {
            int id = input_ids[t];
            for (int d = 0; d < model->E.cols; d++)
                input->data[t * model->E.cols + d] =
                    model->E.data[id * model->E.cols + d];
        }
        mean_loss += model_forward_loss(model, input, target_id);
    }
    mean_loss /= 20.0f;
    printf("Pérdida media: %.6f (%s)\n", mean_loss,
           isfinite(mean_loss) ? "finita" : "no finita");

    printf("Generación desde \"%s\": ", prompt);
    generate(model, &toy, (char *)prompt, 12, 1.0f, true);
    putchar('\n');

    matrix_free(input);
    model_free(model);
    return isfinite(mean_loss) ? EXIT_SUCCESS : EXIT_FAILURE;
}
