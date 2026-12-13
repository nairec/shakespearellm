#ifndef GPU_TRAINER_H
#define GPU_TRAINER_H

#include "model.h"

typedef struct GpuTrainer GpuTrainer;

GpuTrainer *gpu_trainer_create(Model *model, int batch_size);
GpuTrainer *gpu_inference_create(Model *model);
void gpu_trainer_free(GpuTrainer *trainer);
/* Callback for generation; writes one vocabulary row from a full token window. */
int gpu_predict_last(void *state, const int *inputs, float *logits);
int gpu_trainer_batch(GpuTrainer *trainer, const int *inputs, const int *targets,
                      int windows, float learning_rate, int train,
                      double *loss_sum, double *last_position_sum, float *logits);
int gpu_train_steps(GpuTrainer *trainer, const corpus *data, int steps, float learning_rate,
                    double *mean_loss);
int gpu_eval_losses(GpuTrainer *trainer, const corpus *data, size_t max_windows,
                    ModelEvalLoss *result);
int gpu_download_weights(GpuTrainer *trainer);

#endif
