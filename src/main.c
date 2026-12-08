#include "generate.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

enum {
    DEFAULT_CONTEXT = 64,
    HIDDEN_SIZE = 128,
    BATCH_SIZE = 16,
    DEFAULT_STEPS = 10000,
    CHECKPOINT_INTERVAL = 1000,
    GENERATION_LENGTH = 200
};

static char dataset_path[] = "data/tinyshakespeare.txt";
static const char model_path[] = "models/tinyshakespeare-bpe.bin";
static const float default_learning_rate = 0.001f;

typedef struct {
    int context;
    int hidden_size;
    int batch_size;
    int steps;
    int checkpoint_interval;
    float learning_rate;
} train_options;

static int parse_positive_int(const char *text, int *result)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value < 1 || value >= INT_MAX)
        return 0;
    *result = (int)value;
    return 1;
}

static int parse_learning_rate(const char *text, float *result)
{
    char *end;
    errno = 0;
    float value = strtof(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !isfinite(value) || value <= 0.0f)
        return 0;
    *result = value;
    return 1;
}

static int parse_train_options(int argc, char **argv, train_options *options)
{
    for (int i = 0; i < argc; i += 2)
    {
        const char *flag = argv[i];
        int *field = NULL;
        if (strcmp(flag, "-c") == 0)
            field = &options->context;
        else if (strcmp(flag, "-b") == 0)
            field = &options->batch_size;
        else if (strcmp(flag, "-s") == 0)
            field = &options->steps;
        else if (strcmp(flag, "-H") == 0)
            field = &options->hidden_size;
        else if (strcmp(flag, "-i") == 0)
            field = &options->checkpoint_interval;
        else if (strcmp(flag, "-l") != 0)
        {
            fprintf(stderr, "Opcion desconocida: %s\n", flag);
            return 0;
        }

        if (i + 1 == argc)
        {
            fprintf(stderr, "Falta el valor de %s.\n", flag);
            return 0;
        }
        const char *value = argv[i + 1];
        int valid = field != NULL ? parse_positive_int(value, field)
                                  : parse_learning_rate(value, &options->learning_rate);
        if (!valid)
        {
            fprintf(stderr, "Valor invalido para %s: %s\n", flag, value);
            return 0;
        }
    }
    return 1;
}

static int train(const train_options *options)
{
    corpus data = {0};
    corpus_load(dataset_path, &data);
    if (!bpe_train(&data))
    {
        fprintf(stderr, "No se pudo entrenar el tokenizador BPE.\n");
        free(data.text);
        return EXIT_FAILURE;
    }
    if (data.token_count <= (size_t)options->context)
    {
        fprintf(stderr, "El corpus debe tener mas de %d tokens.\n", options->context);
        free(data.token_ids);
        free(data.text);
        return EXIT_FAILURE;
    }
#ifdef _WIN32
    int directory_status = _mkdir("models");
#else
    int directory_status = mkdir("models", 0777);
#endif
    if (directory_status != 0 && errno != EEXIST)
    {
        perror("models");
        free(data.token_ids);
        free(data.text);
        return EXIT_FAILURE;
    }

    Model *model = model_create(BPE_BASE_VOCAB_SIZE + data.bpe.merge_count,
                                options->context, options->hidden_size);
    model->optimizer = OPTIMIZER_ADAM;
    int status = EXIT_SUCCESS;
    int completed = 0;
    while (completed < options->steps)
    {
        int batches = options->steps - completed;
        if (batches > options->checkpoint_interval)
            batches = options->checkpoint_interval;
        if (!model_train_steps(model, &data, batches, options->learning_rate,
                               batches, options->batch_size) ||
            !model_save(model, &data, model_path))
        {
            status = EXIT_FAILURE;
            break;
        }
        completed += batches;
        printf("Modelo guardado en %s (%d/%d lotes)\n",
               model_path, completed, options->steps);
        fflush(stdout);
    }

    model_free(model);
    free(data.token_ids);
    free(data.text);
    return status;
}

/* Returns 1 for a line, 0 at EOF and -1 for a line that exceeds the buffer. */
static int read_line(const char *label, char *line, int capacity)
{
    fputs(label, stdout);
    fflush(stdout);
    if (fgets(line, capacity, stdin) == NULL)
        return 0;
    size_t length = strcspn(line, "\r\n");
    if (line[length] == '\0' && !feof(stdin))
    {
        int ch;
        while ((ch = getchar()) != '\n' && ch != EOF)
            ;
        fprintf(stderr, "La linea es demasiado larga.\n");
        return -1;
    }
    line[length] = '\0';
    return 1;
}

static int generate_from_prompt(void)
{
    corpus data = {0};
    Model *model = NULL;
    model_load(model_path, &model, &data);
    if (model == NULL)
        return EXIT_FAILURE;

    char prompt[1024];
    int result;
    do
    {
        result = read_line("Inicio del texto: ", prompt, sizeof prompt);
    } while (result < 0);

    if (result > 0)
    {
        fputs(prompt, stdout);
        generate(model, &data, prompt, GENERATION_LENGTH, 1.0f, false);
        putchar('\n');
    }

    model_free(model);
    return EXIT_SUCCESS;
}

static void print_usage(FILE *stream, const char *program)
{
    fprintf(stream,
            "Uso: %s [generate | train [opciones]]\n"
            "  -c N   Contexto en tokens (por defecto: %d)\n"
            "  -b N   Ventanas por lote (por defecto: %d)\n"
            "  -s N   Lotes de entrenamiento (por defecto: %d)\n"
            "  -H N   Tamano de la capa oculta (por defecto: %d)\n"
            "  -i N   Intervalo de guardado en lotes (por defecto: %d)\n"
            "  -l X   Tasa de aprendizaje de Adam (por defecto: %g)\n"
            "  -h     Mostrar esta ayuda\n",
            program, DEFAULT_CONTEXT, BATCH_SIZE, DEFAULT_STEPS,
            HIDDEN_SIZE, CHECKPOINT_INTERVAL, default_learning_rate);
}

int main(int argc, char **argv)
{
    srand(1);
    if (argc == 1 || (argc == 2 && strcmp(argv[1], "generate") == 0))
        return generate_from_prompt();

    if ((argc == 2 && strcmp(argv[1], "-h") == 0) ||
        (argc == 3 && strcmp(argv[1], "train") == 0 && strcmp(argv[2], "-h") == 0))
    {
        print_usage(stdout, argv[0]);
        return EXIT_SUCCESS;
    }

    if (argc >= 2 && strcmp(argv[1], "train") == 0)
    {
        train_options options = {
            .context = DEFAULT_CONTEXT,
            .hidden_size = HIDDEN_SIZE,
            .batch_size = BATCH_SIZE,
            .steps = DEFAULT_STEPS,
            .checkpoint_interval = CHECKPOINT_INTERVAL,
            .learning_rate = default_learning_rate
        };
        if (parse_train_options(argc - 2, argv + 2, &options))
            return train(&options);
    }

    print_usage(stderr, argv[0]);
    return EXIT_FAILURE;
}
