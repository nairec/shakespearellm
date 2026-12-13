#ifndef SLMX_CUDA_H
#define SLMX_CUDA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { SLMX_CUDA_ABI = 3, SLMX_CUDA_BLOCKS = 6, SLMX_CUDA_HEADS = 6,
       SLMX_CUDA_WIDTH = 384, SLMX_CUDA_FF_PARAMETERS = 4,
       SLMX_CUDA_ATTENTION_PARAMETERS = 10,
       SLMX_CUDA_PARAMETERS = 4 + SLMX_CUDA_BLOCKS *
                                  (SLMX_CUDA_FF_PARAMETERS + SLMX_CUDA_ATTENTION_PARAMETERS) };

typedef struct {
    float *values;
    size_t count;
} SlmxCudaParameter;

typedef struct {
    int context;
    int vocabulary;
    int max_batch;
    float dropout;
    int inference_only;
} SlmxCudaConfig;

typedef struct {
    double loss_sum;
    double last_position_sum;
} SlmxCudaLoss;

typedef struct {
    void *(*create)(SlmxCudaConfig config, const SlmxCudaParameter *parameters,
                    char *error, size_t error_size);
    void (*destroy)(void *trainer);
    int (*batch)(void *trainer, const int *inputs, const int *targets, int windows,
                 float learning_rate, int train, SlmxCudaLoss *loss, float *logits,
                 char *error, size_t error_size);
    int (*download)(void *trainer, const SlmxCudaParameter *parameters,
                    char *error, size_t error_size);
    int (*predict_last)(void *trainer, const int *inputs, float *logits,
                        char *error, size_t error_size);
} SlmxCudaApi;

typedef const SlmxCudaApi *(*SlmxCudaGetApi)(int abi);

#ifdef __cplusplus
}
#endif
#endif
