#include "generate.h"
#include "gpu_trainer.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#else
#include <sys/stat.h>
#endif

enum {
    DEFAULT_CONTEXT = 64,
    DEFAULT_LEGACY_HIDDEN = 128,
    BATCH_SIZE = 16,
    DEFAULT_STEPS = 10000,
    CHECKPOINT_INTERVAL = 1000,
    GENERATION_LENGTH = 200,
    COMPARISON_LENGTH = 60,
    VALIDATION_WINDOWS = 512
};

#define MODEL_DIRECTORY "models"
#define DEFAULT_MODEL_NAME "tinyshakespeare-bpe"

static char dataset_path[] = "data/tinyshakespeare.txt";
static const char default_model_path[] = MODEL_DIRECTORY "/" DEFAULT_MODEL_NAME ".bin";
static const float default_learning_rate = 0.001f;

typedef struct {
    const char *model_name;
    model_architecture architecture;
    int legacy_hidden;
    int context;
    int batch_size;
    int workers;
    int use_cuda;
    int steps;
    int checkpoint_interval;
    float learning_rate;
} train_options;

static int parse_int_at_least(const char *text, int minimum, int *result)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value < minimum || value >= INT_MAX)
        return 0;
    *result = (int)value;
    return 1;
}

static int parse_positive_float(const char *text, float *result)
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
        int is_architecture = strcmp(flag, "-a") == 0;
        int is_device = strcmp(flag, "--device") == 0;
        int *field = NULL;
        if (strcmp(flag, "-c") == 0)
            field = &options->context;
        else if (strcmp(flag, "-b") == 0)
            field = &options->batch_size;
        else if (strcmp(flag, "-j") == 0)
            field = &options->workers;
        else if (strcmp(flag, "-s") == 0)
            field = &options->steps;
        else if (strcmp(flag, "-i") == 0)
            field = &options->checkpoint_interval;
        else if (strcmp(flag, "-H") == 0)
            field = &options->legacy_hidden;
        else if (!is_name && !is_architecture && !is_device && strcmp(flag, "-l") != 0)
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
        else if (is_architecture)
        {
            valid = 1;
            if (strcmp(value, "slm5") == 0)
                options->architecture = MODEL_ARCH_LEGACY_FLAT;
            else if (strcmp(value, "slm6") == 0)
                options->architecture = MODEL_ARCH_POSITIONAL;
            else if (strcmp(value, "slm7") == 0)
                options->architecture = MODEL_ARCH_POSITIONAL_EMBEDDINGS;
            else if (strcmp(value, "slm8") == 0)
                options->architecture = MODEL_ARCH_FEED_FORWARD;
            else if (strcmp(value, "slm9") == 0)
                options->architecture = MODEL_ARCH_MULTI_HEAD;
            else if (strcmp(value, "slmx") == 0)
                options->architecture = MODEL_ARCH_SLMX;
            else
                valid = 0;
        }
        else if (is_device)
        {
            valid = strcmp(value, "cpu") == 0 || strcmp(value, "cuda") == 0;
            options->use_cuda = strcmp(value, "cuda") == 0;
        }
        else if (field != NULL)
            valid = parse_int_at_least(value, 1, field);
        else
            valid = parse_positive_float(value, &options->learning_rate);
        if (!valid)
        {
            fprintf(stderr, "Invalid value for %s: %s\n", flag, value);
            return 0;
        }
    }
    if (options->legacy_hidden != 0 && options->architecture != MODEL_ARCH_LEGACY_FLAT)
    {
        fprintf(stderr, "-H requires -a slm5.\n");
        return 0;
    }
    if (options->use_cuda && (options->architecture != MODEL_ARCH_SLMX || options->workers != 1))
    {
        fprintf(stderr, "--device cuda requires -a slmx; -j controls CPU workers.\n");
        return 0;
    }
    if (options->workers > 1 && options->architecture != MODEL_ARCH_FEED_FORWARD &&
        options->architecture != MODEL_ARCH_MULTI_HEAD && options->architecture != MODEL_ARCH_SLMX)
    {
        fprintf(stderr, "-j above 1 requires -a slm8, -a slm9 or -a slmx.\n");
        return 0;
    }
#ifndef _OPENMP
    if (options->workers > 1 && options->batch_size > 1)
    {
        fprintf(stderr, "-j above 1 requires an OpenMP build.\n");
        return 0;
    }
#endif
    return 1;
}

static double monotonic_seconds(void)
{
#ifdef _WIN32
    LARGE_INTEGER ticks, frequency;
    if (!QueryPerformanceFrequency(&frequency) || !QueryPerformanceCounter(&ticks))
        return -1.0;
    return (double)ticks.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        return -1.0;
    return (double)now.tv_sec + now.tv_nsec / 1000000000.0;
#endif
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

    int positional = options->architecture != MODEL_ARCH_LEGACY_FLAT;
    int hidden = positional ? 1 : options->legacy_hidden;
    if (hidden == 0)
        hidden = DEFAULT_LEGACY_HIDDEN;
    int multi_head = options->architecture == MODEL_ARCH_MULTI_HEAD ||
                     options->architecture == MODEL_ARCH_SLMX;
    int with_feed_forward = options->architecture == MODEL_ARCH_FEED_FORWARD || multi_head;
    int width = options->architecture == MODEL_ARCH_SLMX ? MODEL_SLMX_WIDTH
        : with_feed_forward ? MODEL_SLM8_WIDTH : MODEL_LEGACY_WIDTH;
    Model *model = model_create_with_width(BPE_BASE_VOCAB_SIZE + train_data.bpe.merge_count,
                                           options->context, hidden, width);
    if (options->architecture == MODEL_ARCH_POSITIONAL_EMBEDDINGS ||
        with_feed_forward)
        model_enable_position_embeddings(model);
    else
        model->architecture = options->architecture;
    if (with_feed_forward)
        model_enable_feed_forward(model);
    if (multi_head)
        model_enable_multi_head(model, MODEL_SLM9_BLOCKS);
    model->optimizer = OPTIMIZER_ADAM;
    int workers = options->workers < options->batch_size ? options->workers : options->batch_size;
    ModelTrainPool *pool = NULL;
    GpuTrainer *gpu = NULL;
    if (options->use_cuda)
        gpu = gpu_trainer_create(model, options->batch_size);
    else if (workers > 1)
        pool = model_train_pool_create(model, options->batch_size, workers);
    if ((options->use_cuda && gpu == NULL) || (workers > 1 && pool == NULL))
    {
        model_free(model);
        free(validation_data.token_ids);
        free(train_data.token_ids);
        free(data.text);
        return EXIT_FAILURE;
    }
    if (gpu != NULL)
        printf("Training device: CUDA\n");
    else
        printf("Training worker slots: %d\n", workers);
    if (multi_head)
        printf("%s: width %d, %d blocks, %d heads per block\n",
               model->architecture == MODEL_ARCH_SLMX ? "SLMX" : "SLM9",
               model->E.cols, model_block_count(model), model->attention1.num_heads);
    /* Sample the same training windows even if initialization consumes a different RNG sequence. */
    srand(2);
    FILE *metrics = NULL;
    int status = EXIT_SUCCESS;
    int completed = 0;
    double training_seconds = 0.0;
    while (completed < options->steps)
    {
        int batches = options->steps - completed;
        if (batches > options->checkpoint_interval)
            batches = options->checkpoint_interval;
        double training_loss = 0.0;
        ModelEvalLoss validation;
        double start = monotonic_seconds();
        int trained = gpu != NULL
            ? gpu_train_steps(gpu, &train_data, batches, options->learning_rate, &training_loss)
            : model_train_steps_with_pool(model, &train_data, batches, options->learning_rate,
                                           batches, options->batch_size, &training_loss, pool);
        if (!trained)
        {
            status = EXIT_FAILURE;
            break;
        }
        double end = monotonic_seconds();
        if (start < 0.0 || end < start)
        {
            fprintf(stderr, "Could not measure the training interval.\n");
            status = EXIT_FAILURE;
            break;
        }
        training_seconds += end - start;
        int validated = gpu != NULL
            ? gpu_eval_losses(gpu, &validation_data, VALIDATION_WINDOWS, &validation) && gpu_download_weights(gpu)
            : model_eval_losses(model, &validation_data, VALIDATION_WINDOWS, &validation);
        if (!validated ||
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
                fputs("step,train_loss,val_loss,val_windows,val_loss_all_positions,train_seconds\n",
                      metrics) == EOF)
            {
                fprintf(stderr, "Could not initialize training metrics in %s.\n", metrics_path);
                status = EXIT_FAILURE;
                break;
            }
        }
        if (fprintf(metrics, "%d,%.17g,%.17g,%zu,",
                    completed, training_loss, validation.last_position_loss,
                    validation.windows) < 0 ||
            (positional && fprintf(metrics, "%.17g", validation.all_positions_loss) < 0) ||
            fprintf(metrics, ",%.6f\n", training_seconds) < 0 ||
            fflush(metrics) == EOF)
        {
            fprintf(stderr, "Could not write training metrics to %s.\n", metrics_path);
            status = EXIT_FAILURE;
            break;
        }
        printf("Batches: %d | training loss: %.6f | validation loss (last position): %.6f "
               "(%zu windows)", completed, training_loss, validation.last_position_loss,
               validation.windows);
        if (positional)
            printf(" | validation loss (all positions): %.6f", validation.all_positions_loss);
        printf(" | training time: %.2f s | checkpoint: %s\n", training_seconds, checkpoint_path);
        fflush(stdout);
    }

    if (metrics != NULL && fclose(metrics) == EOF && status == EXIT_SUCCESS)
    {
        fprintf(stderr, "Could not close the training metrics file %s.\n", metrics_path);
        status = EXIT_FAILURE;
    }
    gpu_trainer_free(gpu);
    model_train_pool_free(pool);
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

static int generate_from_prompt(const char *checkpoint_path, float temperature, int top_k)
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
        generate(model, &data, prompt, GENERATION_LENGTH, temperature, top_k);
        putchar('\n');
    }

    model_free(model);
    return EXIT_SUCCESS;
}

static int generate_command(int argc, char **argv)
{
    const char *path = NULL;
    float temperature = 1.0f;
    int top_k = 0;
    for (int i = 0; i < argc; i++)
    {
        const char *arg = argv[i];
        int is_temperature = strcmp(arg, "-t") == 0;
        if (is_temperature || strcmp(arg, "-k") == 0)
        {
            if (++i == argc)
            {
                fprintf(stderr, "Missing value for %s.\n", arg);
                return EXIT_FAILURE;
            }
            const char *value = argv[i];
            int valid = is_temperature
                ? parse_positive_float(value, &temperature)
                : parse_int_at_least(value, 0, &top_k);
            if (!valid)
            {
                fprintf(stderr, "Invalid value for %s: %s\n", arg, value);
                return EXIT_FAILURE;
            }
        }
        else if (arg[0] != '-' && path == NULL)
            path = arg;
        else
        {
            fprintf(stderr, "Unexpected generate argument: %s\n", arg);
            return EXIT_FAILURE;
        }
    }
    return generate_from_prompt(path == NULL ? default_model_path : path, temperature, top_k);
}

static int same_tokenizer(const BpeTokenizer *a, const BpeTokenizer *b)
{
    if (a->merge_count != b->merge_count)
        return 0;
    for (int i = 0; i < a->merge_count; i++)
        if (a->merges[i].left != b->merges[i].left ||
            a->merges[i].right != b->merges[i].right)
            return 0;
    return 1;
}

static int evaluate_checkpoints(const char *first, const char *second, int validation)
{
    const char *paths[] = {first, second};
    Model *models[2] = {NULL, NULL};
    corpus checkpoints[2] = {0};
    size_t model_count = second == NULL ? 1 : 2;
    corpus raw = {0};
    corpus block = {0};
    int status = EXIT_FAILURE;
    for (size_t i = 0; i < model_count; i++)
    {
        model_load(paths[i], &models[i], &checkpoints[i]);
        if (models[i] == NULL)
            goto cleanup;
    }
    if (second != NULL &&
        (models[0]->context != models[1]->context ||
         !same_tokenizer(&checkpoints[0].bpe, &checkpoints[1].bpe)))
    {
        fprintf(stderr, "Comparison requires the same context length and BPE merge rules.\n");
        goto cleanup;
    }

    corpus_load(dataset_path, &raw);

    CorpusSplit split;
    if (!corpus_split_paragraphs(raw.text, raw.length, &split))
    {
        fprintf(stderr, "Could not split the corpus into paragraph blocks.\n");
        goto cleanup;
    }

    CorpusRange range = validation ? split.validation : split.test;
    block = (corpus) {
        .text = raw.text + range.start,
        .length = range.length,
        .bpe = checkpoints[0].bpe
    };
    if (!bpe_encode(&block.bpe, (const unsigned char *)block.text,
                    block.length, &block.token_ids, &block.token_count))
    {
        fprintf(stderr, "Could not encode the evaluation block with the checkpoint BPE tokenizer.\n");
        goto cleanup;
    }

    for (size_t i = 0; i < model_count; i++)
    {
        ModelEvalLoss result;
        if (!model_eval_losses(models[i], &block, validation ? VALIDATION_WINDOWS : 0, &result))
            goto cleanup;
        int positional = models[i]->architecture != MODEL_ARCH_LEGACY_FLAT;
        const char *architecture = models[i]->architecture == MODEL_ARCH_SLMX ? "SLMX"
            : models[i]->architecture == MODEL_ARCH_MULTI_HEAD ? "SLM9"
            : models[i]->architecture == MODEL_ARCH_FEED_FORWARD ? "SLM8"
            : models[i]->architecture == MODEL_ARCH_POSITIONAL_EMBEDDINGS ? "SLM7"
            : positional ? "SLM6" : "SLM5";
        if (validation)
        {
            printf("%s (%s", paths[i], architecture);
            if (models[i]->architecture == MODEL_ARCH_MULTI_HEAD || models[i]->architecture == MODEL_ARCH_SLMX)
                printf(", width %d, %d blocks, %d heads", models[i]->E.cols,
                       model_block_count(models[i]), models[i]->attention1.num_heads);
            printf(") | val_loss: %.6f | val_windows: %zu", result.last_position_loss,
                   result.windows);
            if (positional)
                printf(" | val_loss_all_positions: %.6f", result.all_positions_loss);
            putchar('\n');
        }
        else
            printf("Test loss: %.6f | windows evaluated: %zu\n",
                   positional ? result.all_positions_loss : result.last_position_loss,
                   result.windows);
    }

    if (second != NULL)
    {
        const char *prompts[] = {"To be, or not to be", "KING RICHARD:\n", "What light"};
        for (size_t p = 0; p < sizeof prompts / sizeof prompts[0]; p++)
        {
            for (size_t i = 0; i < model_count; i++)
            {
                srand(1);
                printf("\n%s\n%s", paths[i], prompts[p]);
                generate(models[i], &checkpoints[i], prompts[p], COMPARISON_LENGTH, 1.0f, 0);
                putchar('\n');
            }
        }
    }
    status = EXIT_SUCCESS;
cleanup:
    free(block.token_ids);
    free(raw.text);
    for (size_t i = 0; i < model_count; i++)
        if (models[i] != NULL)
            model_free(models[i]);
    return status;
}

static void print_usage(FILE *stream, const char *program)
{
    fprintf(stream,
            "Usage: %s [generate [checkpoint] [-t X] [-k N] | train [options]\n"
            "           | evaluate test <checkpoint>\n"
            "           | evaluate validation <checkpoint> [other_checkpoint]]\n"
            "  generate defaults to %s.\n"
            "  -t X   Generation temperature, greater than zero (default: 1.0)\n"
            "  -k N   Generation top-k (default: 0 = full vocabulary, 1 = greedy)\n"
            "  -n NAME  Model name in " MODEL_DIRECTORY "/ (default: %s)\n"
            "           Use ASCII letters, digits, underscores or hyphens (no leading hyphen).\n"
            "  -c N   Context length in tokens (default: %d)\n"
            "  -b N   Windows per batch (default: %d)\n"
            "  -j N   Training workers for slm8/slm9/slmx, up to the batch size (default: 1)\n"
            "  --device cpu|cuda  Training device (default: cpu; CUDA supports slmx)\n"
            "  -s N   Training steps (default: %d)\n"
            "  -a A   Architecture: slm5, slm6, slm7, slm8, slm9 or slmx (default: slm6)\n"
            "         New slm8 models use 64-dimensional embeddings.\n"
            "         slm9 uses 64 dimensions and slmx uses 384 dimensions.\n"
            "         Both train with six blocks and six heads per block.\n"
            "  -H N   Hidden layer size for slm5 (default: %d)\n"
            "  -i N   Checkpoint interval in steps (default: %d)\n"
            "  -l X   Adam learning rate (default: %g)\n"
            "  -h     Show this help\n",
            program, default_model_path, DEFAULT_MODEL_NAME, DEFAULT_CONTEXT, BATCH_SIZE, DEFAULT_STEPS,
            DEFAULT_LEGACY_HIDDEN, CHECKPOINT_INTERVAL, default_learning_rate);
}

int main(int argc, char **argv)
{
    srand(1);
    if (argc == 1)
        return generate_from_prompt(default_model_path, 1.0f, 0);

    if ((argc == 2 && strcmp(argv[1], "-h") == 0) ||
        (argc == 3 && strcmp(argv[2], "-h") == 0 &&
         (strcmp(argv[1], "train") == 0 || strcmp(argv[1], "generate") == 0)))
    {
        print_usage(stdout, argv[0]);
        return EXIT_SUCCESS;
    }

    if (strcmp(argv[1], "generate") == 0)
        return generate_command(argc - 2, argv + 2);

    if (argc >= 2 && strcmp(argv[1], "train") == 0)
    {
        train_options options = {
            .model_name = DEFAULT_MODEL_NAME,
            .architecture = MODEL_ARCH_POSITIONAL,
            .context = DEFAULT_CONTEXT,
            .batch_size = BATCH_SIZE,
            .workers = 1,
            .steps = DEFAULT_STEPS,
            .checkpoint_interval = CHECKPOINT_INTERVAL,
            .learning_rate = default_learning_rate
        };
        if (parse_train_options(argc - 2, argv + 2, &options))
            return train(&options);
    }

    if (argc == 4 && strcmp(argv[1], "evaluate") == 0 && strcmp(argv[2], "test") == 0)
        return evaluate_checkpoints(argv[3], NULL, 0);
    if ((argc == 4 || argc == 5) && strcmp(argv[1], "evaluate") == 0 &&
        strcmp(argv[2], "validation") == 0)
        return evaluate_checkpoints(argv[3], argc == 5 ? argv[4] : NULL, 1);

    print_usage(stderr, argv[0]);
    return EXIT_FAILURE;
}
