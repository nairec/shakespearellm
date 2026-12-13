#include "gpu_trainer.h"
#include "slmx_cuda.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
#include <wchar.h>
#endif

struct GpuTrainer {
#ifdef _WIN32
    HMODULE library;
#endif
    const SlmxCudaApi *api;
    void *state;
    SlmxCudaConfig config;
    SlmxCudaParameter parameters[SLMX_CUDA_PARAMETERS];
    int *inputs;
    int *targets;
};

void gpu_trainer_free(GpuTrainer *trainer)
{
    if (trainer == NULL)
        return;
    if (trainer->state != NULL)
        trainer->api->destroy(trainer->state);
#ifdef _WIN32
    if (trainer->library != NULL)
        FreeLibrary(trainer->library);
#endif
    free(trainer->inputs);
    free(trainer->targets);
    free(trainer);
}

static GpuTrainer *gpu_create(Model *model, int batch_size, int inference_only)
{
#ifndef _WIN32
    (void)model;
    (void)batch_size;
    (void)inference_only;
    fprintf(stderr, "The CUDA DLL is currently supported on Windows.\n");
    return NULL;
#else
    if (model == NULL || model->architecture != MODEL_ARCH_SLMX || batch_size < 1 ||
        (size_t)batch_size > SIZE_MAX / sizeof(int) / (size_t)model->context)
    {
        fprintf(stderr, "CUDA requires an SLMX checkpoint or model and a valid batch size.\n");
        return NULL;
    }

    GpuTrainer *trainer = calloc(1, sizeof *trainer);
    if (trainer == NULL)
    {
        fprintf(stderr, "Could not allocate the CUDA trainer.\n");
        return NULL;
    }

    char error[512] = "unknown CUDA error";
    wchar_t path[32768];
    DWORD length = GetModuleFileNameW(NULL, path, sizeof path / sizeof path[0]);
    wchar_t *slash = length > 0 && length < sizeof path / sizeof path[0]
        ? wcsrchr(path, L'\\') : NULL;
    const wchar_t filename[] = L"slmx_cuda.dll";
    if (slash == NULL || (size_t)(slash + 1 - path) + sizeof filename / sizeof filename[0] >
                         sizeof path / sizeof path[0])
    {
        fprintf(stderr, "Could not determine the CUDA DLL path.\n");
        goto failed;
    }
    wcscpy(slash + 1, filename);
    trainer->library = LoadLibraryW(path);
    if (trainer->library == NULL)
    {
        fprintf(stderr, "Could not load slmx_cuda.dll (Windows error %lu). Build it with make cuda and check the CUDA runtime PATH.\n",
                (unsigned long)GetLastError());
        goto failed;
    }
    SlmxCudaGetApi get_api = (SlmxCudaGetApi)(void *)GetProcAddress(trainer->library, "slmx_cuda_get_api");
    if (get_api == NULL || (trainer->api = get_api(SLMX_CUDA_ABI)) == NULL)
    {
        fprintf(stderr, "The CUDA DLL uses an incompatible ABI. Rebuild it with make cuda.\n");
        goto failed;
    }

    matrix *views[SLMX_CUDA_PARAMETERS];
    if (model_slmx_parameter_views(model, views, SLMX_CUDA_PARAMETERS) != SLMX_CUDA_PARAMETERS)
    {
        fprintf(stderr, "SLMX CUDA parameter layout mismatch.\n");
        goto failed;
    }
    for (int i = 0; i < SLMX_CUDA_PARAMETERS; i++)
        trainer->parameters[i] = (SlmxCudaParameter){views[i]->data, (size_t)views[i]->rows * views[i]->cols};
    trainer->config = (SlmxCudaConfig){model->context, model->vocab_size, batch_size,
                                      inference_only ? 0.0f : model->dropout, inference_only};
    trainer->state = trainer->api->create(trainer->config, trainer->parameters, error, sizeof error);
    if (trainer->state == NULL)
    {
        fprintf(stderr, "Could not initialize CUDA: %s\n", error);
        goto failed;
    }
    if (inference_only)
        return trainer;
    size_t entries = (size_t)model->context * batch_size;
    trainer->inputs = malloc(entries * sizeof *trainer->inputs);
    trainer->targets = malloc(entries * sizeof *trainer->targets);
    if (trainer->inputs == NULL || trainer->targets == NULL)
    {
        fprintf(stderr, "Could not allocate CUDA batch token buffers.\n");
        goto failed;
    }
    return trainer;

failed:
    gpu_trainer_free(trainer);
    return NULL;
#endif
}

GpuTrainer *gpu_trainer_create(Model *model, int batch_size)
{
    return gpu_create(model, batch_size, 0);
}

GpuTrainer *gpu_inference_create(Model *model)
{
    return gpu_create(model, 1, 1);
}

int gpu_predict_last(void *state, const int *inputs, float *logits)
{
    GpuTrainer *trainer = state;
    char error[512] = "unknown CUDA error";
    if (trainer->api->predict_last(trainer->state, inputs, logits, error, sizeof error))
        return 1;
    fprintf(stderr, "CUDA inference failed: %s\n", error);
    return 0;
}

int gpu_trainer_batch(GpuTrainer *trainer, const int *inputs, const int *targets,
                      int windows, float learning_rate, int train,
                      double *loss_sum, double *last_position_sum, float *logits)
{
    char error[512] = "unknown CUDA error";
    SlmxCudaLoss loss;
    if (!trainer->api->batch(trainer->state, inputs, targets, windows, learning_rate, train,
                             &loss, logits, error, sizeof error))
    {
        fprintf(stderr, "CUDA batch failed: %s\n", error);
        return 0;
    }
    if (loss_sum != NULL)
        *loss_sum = loss.loss_sum;
    if (last_position_sum != NULL)
        *last_position_sum = loss.last_position_sum;
    return 1;
}

int gpu_train_steps(GpuTrainer *trainer, const corpus *data, int steps, float learning_rate,
                    double *mean_loss)
{
    const int context = trainer->config.context, batch_size = trainer->config.max_batch;
    double loss = 0.0;
    if (steps <= 0)
        return 0;
    for (int step = 0; step < steps; step++)
    {
        for (int w = 0; w < batch_size; w++)
        {
            size_t row = (size_t)w * context;
            if (!corpus_sample_token_sequences(data, context, trainer->inputs + row,
                                               trainer->targets + row))
                return 0;
        }
        double batch_loss;
        if (!gpu_trainer_batch(trainer, trainer->inputs, trainer->targets, batch_size,
                               learning_rate, 1, &batch_loss, NULL, NULL))
            return 0;
        loss += batch_loss;
    }
    *mean_loss = loss / ((double)steps * batch_size * context);
    printf("step %d: training loss %f\n", steps, *mean_loss);
    return 1;
}

int gpu_eval_losses(GpuTrainer *trainer, const corpus *data, size_t max_windows,
                    ModelEvalLoss *result)
{
    const int context = trainer->config.context, batch_size = trainer->config.max_batch;
    size_t available = corpus_token_window_count(data, context);
    if (available == 0)
        return 0;
    size_t count = max_windows == 0 || max_windows > available ? available : max_windows;
    double total = 0.0, last = 0.0;
    for (size_t i = 0; i < count;)
    {
        int windows = count - i < (size_t)batch_size ? (int)(count - i) : batch_size;
        for (int w = 0; w < windows; w++)
        {
            size_t start = count == 1 ? 0 :
                (size_t)(((long double)(i + w) * (long double)(available - 1)) /
                         (long double)(count - 1));
            size_t row = (size_t)w * context;
            if (!corpus_token_sequences_at(data, context, start, trainer->inputs + row,
                                           trainer->targets + row))
                return 0;
        }
        double batch_loss, batch_last;
        if (!gpu_trainer_batch(trainer, trainer->inputs, trainer->targets, windows, 0.0f, 0,
                               &batch_loss, &batch_last, NULL))
            return 0;
        i += (size_t)windows;
        total += batch_loss;
        last += batch_last;
    }
    *result = (ModelEvalLoss){.last_position_loss = last / count,
        .all_positions_loss = total / ((double)count * context), .windows = count};
    return 1;
}

int gpu_download_weights(GpuTrainer *trainer)
{
    char error[512] = "unknown CUDA error";
    if (trainer->api->download(trainer->state, trainer->parameters, error, sizeof error))
        return 1;
    fprintf(stderr, "Could not download CUDA weights: %s\n", error);
    return 0;
}
