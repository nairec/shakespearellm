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
    GENERATION_LENGTH = 200,
    VALIDATION_WINDOWS = 512
};

#define MODEL_DIRECTORY "models"
#define DEFAULT_MODEL_NAME "tinyshakespeare-bpe"

static char dataset_path[] = "data/tinyshakespeare.txt";
static const char default_model_path[] = MODEL_DIRECTORY "/" DEFAULT_MODEL_NAME ".bin";
static const float default_learning_rate = 0.001f;

typedef struct {
    const char *model_name;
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
        int is_name = strcmp(flag, "-n") == 0;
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
        else if (!is_name && strcmp(flag, "-l") != 0)
        {
            fprintf(stderr, "Unknown option: %s\n", flag);
            return 0;
        }

        if (i + 1 == argc)
        {
            fprintf(stderr, "Missing value for %s.\n", flag);
            return 0;
        }
        const char *value = argv[i + 1];
        int valid;
        if (is_name)
        {
            const char name_chars[] =
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";
            valid = value[0] != '\0' && value[0] != '-' &&
                    value[strspn(value, name_chars)] == '\0';
            if (valid)
                options->model_name = value;
        }
        else if (field != NULL)
            valid = parse_positive_int(value, field);
        else
            valid = parse_learning_rate(value, &options->learning_rate);
        if (!valid)
        {
            fprintf(stderr, "Invalid value for %s: %s\n", flag, value);
            return 0;
        }
    }
    return 1;
}

static int train(const train_options *options)
{
    size_t path_capacity = sizeof(MODEL_DIRECTORY "/.bin") + strlen(options->model_name);
    char checkpoint_path[path_capacity];
    char metrics_path[path_capacity];
    snprintf(checkpoint_path, sizeof checkpoint_path, MODEL_DIRECTORY "/%s.bin",
             options->model_name);
    snprintf(metrics_path, sizeof metrics_path, MODEL_DIRECTORY "/%s.csv",
             options->model_name);

    corpus data = {0};
    corpus_load(dataset_path, &data);
    CorpusSplit split;
    if (!corpus_split_paragraphs(data.text, data.length, &split))
    {
        fprintf(stderr, "Could not split the corpus into paragraph blocks.\n");
        free(data.text);
        return EXIT_FAILURE;
    }

    corpus train_data = {
        .text = data.text + split.train.start,
        .length = split.train.length
    };
    if (!bpe_train(&train_data))
    {
        fprintf(stderr, "Could not train BPE on the training block.\n");
        free(data.text);
        return EXIT_FAILURE;
    }

    corpus validation_data = {
        .text = data.text + split.validation.start,
        .length = split.validation.length,
        .bpe = train_data.bpe
    };
    if (!bpe_encode(&validation_data.bpe,
                    (const unsigned char *)validation_data.text,
                    validation_data.length,
                    &validation_data.token_ids, &validation_data.token_count))
    {
        fprintf(stderr, "Could not encode the validation block with BPE.\n");
        free(train_data.token_ids);
        free(data.text);
        return EXIT_FAILURE;
    }

    size_t train_windows = corpus_token_window_count(&train_data, options->context);
    if (train_windows == 0)
    {
        fprintf(stderr, "The training block is too short: it needs more than %d tokens.\n",
                options->context);
        free(validation_data.token_ids);
        free(train_data.token_ids);
        free(data.text);
        return EXIT_FAILURE;
    }
    size_t validation_windows = corpus_token_window_count(&validation_data, options->context);
    if (validation_windows == 0)
    {
        fprintf(stderr, "The validation block is too short: it needs more than %d tokens.\n",
                options->context);
        free(validation_data.token_ids);
        free(train_data.token_ids);
        free(data.text);
        return EXIT_FAILURE;
    }
    printf("Corpus: %zu training bytes, %zu validation bytes; %zu training windows, "
           "%zu validation windows.\n",
           train_data.length, validation_data.length, train_windows, validation_windows);
#ifdef _WIN32
    int directory_status = _mkdir(MODEL_DIRECTORY);
#else
    int directory_status = mkdir(MODEL_DIRECTORY, 0777);
#endif
    if (directory_status != 0 && errno != EEXIST)
    {
        perror(MODEL_DIRECTORY);
        free(validation_data.token_ids);
        free(train_data.token_ids);
        free(data.text);
        return EXIT_FAILURE;
    }

    Model *model = model_create(BPE_BASE_VOCAB_SIZE + train_data.bpe.merge_count,
                                options->context, options->hidden_size);
    model->optimizer = OPTIMIZER_ADAM;
    FILE *metrics = NULL;
    int status = EXIT_SUCCESS;
    int completed = 0;
    while (completed < options->steps)
    {
        int batches = options->steps - completed;
        if (batches > options->checkpoint_interval)
            batches = options->checkpoint_interval;
        double training_loss = 0.0;
        double validation_loss = 0.0;
        size_t evaluated_windows = 0;
        if (!model_train_steps(model, &train_data, batches, options->learning_rate,
                               batches, options->batch_size, &training_loss) ||
            !model_eval_loss(model, &validation_data, VALIDATION_WINDOWS,
                             &validation_loss, &evaluated_windows) ||
            !model_save(model, &train_data, checkpoint_path))
        {
            status = EXIT_FAILURE;
            break;
        }
        completed += batches;
        if (metrics == NULL)
        {
            metrics = fopen(metrics_path, "w");
            if (metrics == NULL ||
                fputs("step,train_loss,val_loss,val_windows\n", metrics) == EOF)
            {
                fprintf(stderr, "Could not initialize training metrics in %s.\n", metrics_path);
                status = EXIT_FAILURE;
                break;
            }
        }
        if (fprintf(metrics, "%d,%.17g,%.17g,%zu\n",
                    completed, training_loss, validation_loss, evaluated_windows) < 0 ||
            fflush(metrics) == EOF)
        {
            fprintf(stderr, "Could not write training metrics to %s.\n", metrics_path);
            status = EXIT_FAILURE;
            break;
        }
        printf("Batches: %d | training loss: %.6f | validation loss: %.6f "
               "(%zu windows) | checkpoint: %s\n",
               completed, training_loss, validation_loss, evaluated_windows, checkpoint_path);
        fflush(stdout);
    }

    if (metrics != NULL && fclose(metrics) == EOF && status == EXIT_SUCCESS)
    {
        fprintf(stderr, "Could not close the training metrics file %s.\n", metrics_path);
        status = EXIT_FAILURE;
    }
    model_free(model);
    free(validation_data.token_ids);
    free(train_data.token_ids);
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
        fprintf(stderr, "The line is too long.\n");
        return -1;
    }
    line[length] = '\0';
    return 1;
}

static int generate_from_prompt(const char *checkpoint_path)
{
    corpus data = {0};
    Model *model = NULL;
    model_load(checkpoint_path, &model, &data);
    if (model == NULL)
        return EXIT_FAILURE;

    char prompt[1024];
    int result;
    do
    {
        result = read_line("Text prompt: ", prompt, sizeof prompt);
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

static int evaluate_test(const char *checkpoint_path)
{
    Model *model = NULL;
    corpus checkpoint = {0};
    model_load(checkpoint_path, &model, &checkpoint);
    if (model == NULL)
        return EXIT_FAILURE;

    corpus raw = {0};
    corpus_load(dataset_path, &raw);

    CorpusSplit split;
    if (!corpus_split_paragraphs(raw.text, raw.length, &split))
    {
        fprintf(stderr, "Could not split the corpus into paragraph blocks.\n");
        free(raw.text);
        model_free(model);
        return EXIT_FAILURE;
    }

    corpus test_data = {
        .text = raw.text + split.test.start,
        .length = split.test.length,
        .bpe = checkpoint.bpe
    };
    if (!bpe_encode(&test_data.bpe, (const unsigned char *)test_data.text,
                    test_data.length, &test_data.token_ids, &test_data.token_count))
    {
        fprintf(stderr, "Could not encode the test block with the checkpoint BPE tokenizer.\n");
        free(raw.text);
        model_free(model);
        return EXIT_FAILURE;
    }

    double test_loss = 0.0;
    size_t evaluated_windows = 0;
    int ok = model_eval_loss(model, &test_data, 0, &test_loss, &evaluated_windows);
    if (ok)
        printf("Test loss: %.6f | windows evaluated: %zu\n",
               test_loss, evaluated_windows);

    free(test_data.token_ids);
    free(raw.text);
    model_free(model);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

static void print_usage(FILE *stream, const char *program)
{
    fprintf(stream,
            "Usage: %s [generate [checkpoint] | train [options] | evaluate test <checkpoint>]\n"
            "  generate defaults to %s.\n"
            "  -n NAME  Model name in " MODEL_DIRECTORY "/ (default: %s)\n"
            "           Use ASCII letters, digits, underscores or hyphens (no leading hyphen).\n"
            "  -c N   Context length in tokens (default: %d)\n"
            "  -b N   Windows per batch (default: %d)\n"
            "  -s N   Training steps (default: %d)\n"
            "  -H N   Hidden layer size (default: %d)\n"
            "  -i N   Checkpoint interval in steps (default: %d)\n"
            "  -l X   Adam learning rate (default: %g)\n"
            "  -h     Show this help\n",
            program, default_model_path, DEFAULT_MODEL_NAME, DEFAULT_CONTEXT, BATCH_SIZE, DEFAULT_STEPS,
            HIDDEN_SIZE, CHECKPOINT_INTERVAL, default_learning_rate);
}

int main(int argc, char **argv)
{
    srand(1);
    if (argc == 1)
        return generate_from_prompt(default_model_path);

    if ((argc == 2 && strcmp(argv[1], "-h") == 0) ||
        (argc == 3 && strcmp(argv[2], "-h") == 0 &&
         (strcmp(argv[1], "train") == 0 || strcmp(argv[1], "generate") == 0)))
    {
        print_usage(stdout, argv[0]);
        return EXIT_SUCCESS;
    }

    if ((argc == 2 || argc == 3) && strcmp(argv[1], "generate") == 0)
        return generate_from_prompt(argc == 3 ? argv[2] : default_model_path);

    if (argc >= 2 && strcmp(argv[1], "train") == 0)
    {
        train_options options = {
            .model_name = DEFAULT_MODEL_NAME,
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

    if (argc == 4 && strcmp(argv[1], "evaluate") == 0 && strcmp(argv[2], "test") == 0)
        return evaluate_test(argv[3]);

    print_usage(stderr, argv[0]);
    return EXIT_FAILURE;
}
