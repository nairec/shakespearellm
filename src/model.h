#ifndef MODEL_H
#define MODEL_H

#include "matrices.h"
#include "attention.h"
#include "feed_forward.h"
#include "vocab.h"

typedef enum { OPTIMIZER_SGD, OPTIMIZER_ADAM } optimizer_kind;
enum { MODEL_LEGACY_WIDTH = 16, MODEL_SLM8_WIDTH = 64, MODEL_SLMX_WIDTH = 384,
       MODEL_SLM9_HEADS = 6, MODEL_SLM9_BLOCKS = 6 };
typedef enum {
    MODEL_ARCH_LEGACY_FLAT,
    MODEL_ARCH_POSITIONAL,
    MODEL_ARCH_POSITIONAL_EMBEDDINGS,
    MODEL_ARCH_FEED_FORWARD,
    MODEL_ARCH_MULTI_HEAD,
    MODEL_ARCH_SLMX
} model_architecture;

typedef struct ExtraTransformerBlock ExtraTransformerBlock;

typedef struct {
    int vocab_size;   /* V */
    int context;      /* C */
    int hidden;       /* H */
    optimizer_kind optimizer;
    model_architecture architecture;
    unsigned long long adam_step;
    unsigned long long training_step;
    float dropout;
    attention_head attention1;
    attention_head attention2;
    matrix w1;        /* (C*D, H) */
    matrix dw1;       /* gradients of w1 */
    matrix step_dw1;  /* per-window gradient scratch */
    matrix E;         /* (V, D)*/
    matrix dE;        /* gradients of E */
    matrix step_dE;   /* per-window gradient scratch */
    matrix b1;        /* (1, H) */
    matrix db1;       /* gradients of b1 */
    matrix step_db1;  /* per-window gradient scratch */
    matrix w2;        /* (H, V) */
    matrix dw2;       /* gradients of w2 */
    matrix step_dw2;  /* per-window gradient scratch */
    matrix b2;        /* (1, V) */
    matrix db2;       /* gradients of b2 */
    matrix step_db2;  /* per-window gradient scratch */

    /* momentum parameters for Adam optimization */
    matrix mE, vE;       /* (V, D) */
    matrix mw2, vw2;     /* same shape as w2 */
    matrix mw1, vw1, mb1, vb1, mb2, vb2;

    matrix mWq1, vWq1, mWk1, vWk1, mWv1, vWv1, mWo1, vWo1;
    matrix mbq1, vbq1, mbk1, vbk1, mbv1, vbv1, mbo1, vbo1;
    matrix mnorm_scale1, vnorm_scale1, mnorm_bias1, vnorm_bias1;

    matrix mWq2, vWq2, mWk2, vWk2, mWv2, vWv2, mWo2, vWo2;
    matrix mbq2, vbq2, mbk2, vbk2, mbv2, vbv2, mbo2, vbo2;
    matrix mnorm_scale2, vnorm_scale2, mnorm_bias2, vnorm_bias2;

    /* cache for backpropagation */
    matrix x;         /* (1, C*D) */
    matrix input_sequence; /* embeddings before attention, (C, D) */
    matrix dx_sequence; /* gradient propagated to embedding sequence, (C, D) */
    matrix dinput_sequence; /* gradient propagated through first block, (C, D) */
    matrix dx;        /* gradients of x */
    matrix z1;        /* (1, H) */
    matrix dz1;       /* gradients of z1 */
    matrix h;         /* (1, H) */
    matrix dh;        /* gradients of h */
    matrix z2;        /* (1, V) */
    matrix dz2;       /* gradients of logits */
    matrix probs;     /* (1, V) */

    /* memory allocation for transposed matrices */
    matrix h_transposed;
    matrix w1_transposed; /* (H, C*D) */
    matrix w2_transposed;
    matrix x_transposed;

    /* Shared token projection for one vocabulary distribution per position. */
    matrix position_w; /* (D, V) */
    matrix position_dw;
    matrix position_b; /* (1, V) */
    matrix position_db;
    matrix position_logits; /* (C, V) */
    matrix position_probs; /* (C, V), softmax independently by row */
    matrix mPositionW, vPositionW, mPositionB, vPositionB;
    matrix position_embeddings; /* (C, D), allocated for SLM7 and later. */
    matrix dPositionEmbeddings;
    matrix mPositionEmbeddings, vPositionEmbeddings;
    FeedForward feed_forward1, feed_forward2;
    ExtraTransformerBlock *extra_blocks;
    int extra_block_count;
} Model;

Model* model_create(int vocab_size, int context_size, int hidden_size);
Model* model_create_with_width(int vocab_size, int context_size, int hidden_size,
                               int embedding_width);
void model_free(Model* model);
/* Enable SLM7's learned position vectors on a newly created model. */
void model_enable_position_embeddings(Model *model);
/* Add the two SLM8 blocks to a model with learned position embeddings. */
void model_enable_feed_forward(Model *model);
/* Enable SLM9 at width 64 or SLMX at width 384. */
void model_enable_multi_head(Model *model, int block_count);
int model_block_count(const Model *model);
/* Parameter views in the CUDA ABI order: projection, embeddings, then FF and attention. */
size_t model_slmx_parameter_views(Model *model, matrix **views, size_t capacity);
/* Copy one embedding row per token ID into a buffer of C * E.cols floats. */
void model_embed_window(const Model *model, const int *ids, matrix *input);
void model_forward(Model* model, matrix* input);
/* Causal forward path: input is (C, D), outputs logits/probabilities (C, V). */
void model_forward_positions(Model *model, const matrix *input_sequence);
/* Compute one cross-entropy loss per position from shifted target IDs. */
int model_position_losses(const Model *model, const int *target_ids, float *losses);
float model_loss(Model* model, int target_id);
float model_forward_loss(Model* model, matrix* input, int target_id);
void model_compute_step(Model* model, int target_id, int* input_ids);
void model_compute_descent(Model* model, float lr, int n_windows);
void model_step(Model* model, float lr, int target_id, int* input_ids);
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
    double all_positions_loss; /* NaN for SLM5, which predicts only once per window. */
    size_t windows;
} ModelEvalLoss;

/* Measure both losses on the same evenly spaced windows (0 means all). */
int model_eval_losses(Model *model, const corpus *data, size_t max_windows,
                      ModelEvalLoss *result);
/* Evaluate up to max_windows evenly spaced windows (0 means all). Returns 1 on
 * success and reports the mean loss across the architecture's target positions. */
int model_eval_loss(Model *model, const corpus *data, size_t max_windows,
                    double *mean_loss, size_t *windows_evaluated);
int model_save(const Model *model, const corpus *data, const char *path);
/* Loads SLM5 through SLM9 and SLMX.
 * On success, initializes an empty corpus with the checkpoint tokenizer. */
void model_load(const char *path, Model **model, corpus *data);

#endif
