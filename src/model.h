#ifndef MODEL_H
#define MODEL_H

#include "matrices.h"
#include "attention.h"
#include "vocab.h"

typedef struct {
    int vocab_size;   /* V */
    int context;      /* C */
    int hidden;       /* H */
    attention_head attention;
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

    /* cache for backpropagation */
    matrix x;         /* (1, C*D) */
    matrix input_sequence; /* embeddings before attention, (C, D) */
    matrix dx_sequence; /* gradient propagated to embedding sequence, (C, D) */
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
} Model;

Model* model_create(int vocab_size, int context_size, int hidden_size);
void model_free(Model* model);
void model_forward(Model* model, matrix* one_hot_x);
float model_loss(Model* model, int target_id);
float model_forward_loss(Model* model, matrix* one_hot_x, int target_id);
void model_compute_step(Model* model, int target_id, int* input_ids);
void model_compute_descent(Model* model, float lr, int n_windows);
void model_step(Model* model, float lr, int target_id, int* input_ids);
void model_train_steps(Model* model, corpus* corpus, int steps, float learning_rate, int log_every, int n_windows);
int model_save(Model* model, corpus* corpus, char* path);
void model_load(char* path, Model** model, corpus* corpus);

#endif
