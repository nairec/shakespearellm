#ifndef MODEL_H
#define MODEL_H

#include "matrices.h"
#include "attention.h"
#include "feed_forward.h"
#include "vocab.h"
#include "slmx_config.h"


typedef enum { OPTIMIZER_SGD, OPTIMIZER_ADAM } optimizer_kind;
typedef struct ExtraTransformerBlock ExtraTransformerBlock;
typedef struct PreLayerNorm PreLayerNorm;

typedef struct {
    int vocab_size;   /* V */
    int context;      /* C */
    optimizer_kind optimizer;
    unsigned long long adam_step;
    unsigned long long training_step;
    float dropout;
    attention_head attention1;
    attention_head attention2;
    matrix E;         /* (V, D)*/
    matrix dE;        /* gradients of E */

    /* momentum parameters for Adam optimization */
    matrix mE, vE;       /* (V, D) */

    matrix mWq1, vWq1, mWk1, vWk1, mWv1, vWv1, mWo1, vWo1;
    matrix mbq1, vbq1, mbk1, vbk1, mbv1, vbv1, mbo1, vbo1;
    matrix mnorm_scale1, vnorm_scale1, mnorm_bias1, vnorm_bias1;

    matrix mWq2, vWq2, mWk2, vWk2, mWv2, vWv2, mWo2, vWo2;
    matrix mbq2, vbq2, mbk2, vbk2, mbv2, vbv2, mbo2, vbo2;
    matrix mnorm_scale2, vnorm_scale2, mnorm_bias2, vnorm_bias2;

    /* cache for backpropagation */
    matrix input_sequence; /* embeddings before attention, (C, D) */
    matrix dx_sequence; /* gradient propagated to embedding sequence, (C, D) */
    matrix dinput_sequence; /* gradient propagated through first block, (C, D) */

    /* Shared token projection for one vocabulary distribution per position. */
    matrix position_b; /* (1, V) */
    matrix position_db;
    matrix mPositionB, vPositionB;
    matrix position_logits; /* (C, V) */
    matrix position_probs; /* (C, V), softmax independently by row */
    FeedForward feed_forward1, feed_forward2;
    ExtraTransformerBlock *extra_blocks;
    int extra_block_count;
    matrix auxiliary_w, auxiliary_dw, auxiliary_m, auxiliary_v;
    PreLayerNorm *pre_norm; /* SLMX normalization caches and additional parameters. */
} Model;

Model *model_create(int vocab_size, int context_size);
void model_free(Model *model);
int model_block_count(const Model *model);
/* CUDA ABI order: output bias, embeddings, feed-forward, attention, normalization and auxiliary projection. */
size_t model_slmx_parameter_views(Model *model, matrix **views, size_t capacity);
/* Copy one embedding row per token ID into a buffer of C * E.cols floats. */
void model_embed_window(const Model *model, const int *ids, matrix *input);
/* Causal forward path: input is (C, D), outputs logits/probabilities (C, V). */
void model_forward_positions(Model *model, const matrix *input_sequence);
/* Compute one cross-entropy loss per position from shifted target IDs. */
int model_position_losses(const Model *model, const int *target_ids, float *losses);
int model_train_steps(Model *model, const corpus *data, int steps, float learning_rate,
                      int log_every, int batch_size, double *mean_loss);

typedef struct ModelTrainPool ModelTrainPool;
/* Create before seeding the sampler: worker model initialization uses rand(). */
ModelTrainPool *model_train_pool_create(Model *model, int batch_size, int workers);
void model_train_pool_free(ModelTrainPool *pool);
/* Reuse the pool across checkpoint intervals. NULL uses the serial trainer. */
int model_train_steps_with_pool(Model *model, const corpus *data, int steps, float learning_rate,
                               int log_every, int batch_size, double *mean_loss,
                               ModelTrainPool *pool);
typedef struct {
    double last_position_loss;
    double all_positions_loss;
    size_t windows;
} ModelEvalLoss;

/* Measure both losses on the same evenly spaced windows (0 means all). */
int model_eval_losses(Model *model, const corpus *data, size_t max_windows,
                      ModelEvalLoss *result);
/* Report mean loss across all positions on the selected windows. */
int model_eval_loss(Model *model, const corpus *data, size_t max_windows,
                    double *mean_loss, size_t *windows_evaluated);
int model_save(const Model *model, const corpus *data, const char *path);
/* Loads the combined architecture checkpoint.
 * On success, initializes an empty corpus with the checkpoint tokenizer. */
void model_load(const char *path, Model **model, corpus *data);

#endif
