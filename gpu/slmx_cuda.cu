#include "slmx_cuda.h"
#include "../src/dropout.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <cmath>
#include <climits>
#include <cstdio>
#include <new>

namespace {
constexpr int H = SLMX_HEADS, Threads = 256;
constexpr float One = 1.0f, Zero = 0.0f;

int grid(int n) { return (n - 1) / Threads + 1; }

struct Error {
    char *message;
    size_t size;
    bool cuda(cudaError_t code, const char *op) const {
        if (code == cudaSuccess) return true;
        if (size) std::snprintf(message, size, "%s: %s", op, cudaGetErrorString(code));
        return false;
    }
    bool blas(cublasStatus_t code, const char *op) const {
        if (code == CUBLAS_STATUS_SUCCESS) return true;
        if (size) std::snprintf(message, size, "%s: cuBLAS error %d", op, int(code));
        return false;
    }
    bool fail(const char *text) const {
        if (size) std::snprintf(message, size, "%s", text);
        return false;
    }
};

struct Layer {
    float *q, *k, *v, *attention, *context, *norm, *inverse_std, *normalized, *hidden, *output;
    float *attention_input, *attention_residual, *ff_norm, *ff_inverse_std, *gate;
};

struct Trainer {
    SlmxCudaConfig cfg;
    cublasHandle_t blas = nullptr;
    void *allocations[192]{};
    int allocated = 0;
    int rows = 0, count = 0, parameter_count = 0;
    unsigned long long step = 0;
    int offsets[SLMX_CUDA_MAX_PARAMETERS + 1]{};
    float *p, *g, *m, *v;
    int *inputs, *targets;
    float *embedded, *logits, *dlogits, *loss;
    float *dx, *residual, *dq, *dk, *dv, *dcontext, *dscores, *dh;
    float *final_output = nullptr, *final_norm = nullptr, *final_inverse_std = nullptr;
    float *dgate = nullptr, *auxiliary_gradient = nullptr;
    Layer layers[SLMX_BLOCKS]{};
    float *host_loss = nullptr;

    ~Trainer() {
        for (int i = 0; i < allocated; i++) cudaFree(allocations[i]);
        if (blas) cublasDestroy(blas);
        delete[] host_loss;
    }
    template<typename T>
    bool allocate(T *&pointer, size_t elements, const Error &err) {
        void *storage = nullptr;
        if (allocated == int(sizeof allocations / sizeof allocations[0]))
            return err.fail("CUDA allocation table is full");
        if (!err.cuda(cudaMalloc(&storage, elements * sizeof(T)), "allocate CUDA buffer"))
            return false;
        pointer = static_cast<T *>(storage);
        allocations[allocated++] = storage;
        return true;
    }
    float *wp(int index) const { return p + offsets[index]; }
    float *gp(int index) const { return g + offsets[index]; }
};

template<int D>
__global__ void embeddings(const int *ids, const float *tokens,
                           float *out, int rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * D)
        out[i] = tokens[ids[i / D] * D + i % D];
}

__global__ void add_bias_and_residual(float *x, const float *bias, const float *residual,
                                int count, int width)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float value = x[i] + bias[i % width];
        if (residual) value += residual[i];
        x[i] = value;
    }
}

template<int D>
__global__ void attention_weights(const float *q, const float *k, float *a, int T, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr int K = D / H;
    int col = i % T, row = i / T % T, head = i / (T * T) % H;
    int seq = i / (T * T * H);
    float score = -CUDART_INF_F;
    if (col <= row) {
        int base = seq * T * D + head * K;
        score = 0.0f;
        for (int d = 0; d < K; d++)
            score += q[base + row * D + d] * k[base + col * D + d];
        score *= 1.0f / sqrtf(float(K));
    }
    a[i] = score;
}

__global__ void attention_softmax(float *weights, int T, int rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    int t = i % T;
    float *row = weights + i * T;
    float max_value = row[0];
    for (int j = 1; j <= t; j++) max_value = fmaxf(max_value, row[j]);
    float sum = 0.0f;
    for (int j = 0; j <= t; j++) {
        row[j] = expf(row[j] - max_value);
        sum += row[j];
    }
    for (int j = 0; j <= t; j++) row[j] /= sum;
    for (int j = t + 1; j < T; j++) row[j] = 0.0f;
}

template<int D>
__global__ void attention_mix(const float *a, const float *v, float *out, int rows, int T)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * D) return;
    constexpr int K = D / H;
    int d = i % D, t = i / D % T, seq = i / (D * T);
    const float *weights = a + ((seq * H + d / K) * T + t) * T;
    float sum = 0.0f;
    for (int j = 0; j <= t; j++)
        sum += weights[j] * v[(seq * T + j) * D + d];
    out[i] = sum;
}

template<int D>
__global__ void layer_norm(float *y, const float *x, const float *bias,
                           const float *gamma, const float *beta, float *norm,
                           float *inverse_std, int rows)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int base = row * D;
    float mean = 0.0f;
    for (int d = 0; d < D; d++) {
        y[base + d] = bias ? (y[base + d] + bias[d]) + x[base + d] : x[base + d];
        mean += y[base + d];
    }
    mean /= D;
    float variance = 0.0f;
    for (int d = 0; d < D; d++) {
        float centered = y[base + d] - mean;
        variance += centered * centered;
    }
    float inv = 1.0f / sqrtf(variance / D + 1e-5f);
    if (inverse_std) inverse_std[row] = inv;
    for (int d = 0; d < D; d++) {
        float z = (y[base + d] - mean) * inv;
        if (norm) norm[base + d] = z;
        y[base + d] = z * gamma[d] + beta[d];
    }
}

__global__ void cross_entropy(const float *logits, const int *targets, float *loss,
                              float *gradient, int V, int rows, int auxiliary_context)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows) return;
    if (auxiliary_context && (t + 1) % auxiliary_context == 0) {
        loss[t] = 0.0f;
        for (int i = 0; i < V; i++) gradient[t * V + i] = 0.0f;
        return;
    }
    const float *row = logits + t * V;
    float maximum = -CUDART_INF_F;
    for (int i = 0; i < V; i++) {
        if (!isfinite(row[i])) {
            loss[t] = CUDART_NAN_F;
            return;
        }
        maximum = fmaxf(maximum, row[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < V; i++) sum += expf(row[i] - maximum);
    int target = targets[t + (auxiliary_context != 0)];
    loss[t] = logf(sum) + (maximum - row[target]);
    if (gradient)
        for (int i = 0; i < V; i++)
            gradient[t * V + i] = (expf(row[i] - maximum) / sum - (i == target)) / rows *
                (auxiliary_context ? SLMX_AUXILIARY_LOSS_WEIGHT : 1.0f);
}

__global__ void bias_gradient(const float *dy, float *db, int rows, int width)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    float sum = 0.0f;
    for (int r = 0; r < rows; r++) sum += dy[r * width + d];
    db[d] = sum;
}

__global__ void dropout_hidden(float *hidden, int count, int context, uint64_t step,
                               int block, float probability, float scale, int F)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int window = i / (context * F);
        uint32_t element = (uint32_t)(i % (context * F));
        uint32_t key = dropout_key(step, block, window);
        hidden[i] = dropout_keep(key, element, probability) ? hidden[i] * scale : 0.0f;
    }
}



template<int D>
__global__ void layer_norm_gradient(const float *dy, float *dx, const float *norm,
                                    const float *inverse_std, const float *gamma,
                                    const float *residual, int rows)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int base = row * D;
    float sum = 0.0f, dot = 0.0f;
    for (int d = 0; d < D; d++) {
        float grad = dy[base + d] * gamma[d];
        sum += grad;
        dot += grad * norm[base + d];
    }
    for (int d = 0; d < D; d++)
        dx[base + d] = inverse_std[row] / D *
            (D * dy[base + d] * gamma[d] - sum - norm[base + d] * dot) +
            (residual ? residual[base + d] : 0.0f);
}

template<int D>
__global__ void norm_parameter_gradient(const float *dy, const float *norm,
                                         float *dgamma, float *dbeta, int rows)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float gamma = 0.0f, beta = 0.0f;
    for (int r = 0; r < rows; r++) {
        gamma += dy[r * D + d] * norm[r * D + d];
        beta += dy[r * D + d];
    }
    dgamma[d] = gamma;
    dbeta[d] = beta;
}

template<int D>
__global__ void attention_score_gradient(const float *dc, const float *v,
                                          const float *weights, float *ds, int T, int rows)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int t = row % T, h = row / T % H, seq = row / (T * H);
    constexpr int K = D / H;
    int base = seq * T * D + h * K;
    float *grad = ds + row * T;
    const float *a = weights + row * T;
    float mean = 0.0f;
    for (int j = 0; j <= t; j++) {
        float dot = 0.0f;
        for (int d = 0; d < K; d++) dot += dc[base + t * D + d] * v[base + j * D + d];
        grad[j] = dot;
        mean += a[j] * dot;
    }
    for (int j = 0; j <= t; j++) grad[j] = a[j] * (grad[j] - mean) * (1.0f / sqrtf(float(K)));
}

template<int D>
__global__ void attention_qkv_gradient(const float *ds, const float *a,
                                       const float *q, const float *k, const float *dc,
                                       float *dq, float *dk, float *dv, int rows, int T)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * D) return;
    constexpr int K = D / H;
    int d = i % D, t = i / D % T, seq = i / (D * T);
    int base = (seq * H + d / K) * T * T;
    float qgrad = 0.0f, kgrad = 0.0f, vgrad = 0.0f;
    for (int j = 0; j <= t; j++) qgrad += ds[base + t * T + j] * k[(seq * T + j) * D + d];
    for (int j = t; j < T; j++) {
        kgrad += ds[base + j * T + t] * q[(seq * T + j) * D + d];
        vgrad += a[base + j * T + t] * dc[(seq * T + j) * D + d];
    }
    dq[i] = qgrad;
    dk[i] = kgrad;
    dv[i] = vgrad;
}

template<int D>
__global__ void embedding_gradient(const int *ids, const float *dx,
                                    float *dtokens, int rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * D) {
        atomicAdd(dtokens + ids[i / D] * D + i % D, dx[i]);
    }
}

__global__ void adam(float *p, const float *g, float *m, float *v, int count,
                      float lr, float correction1, float correction2)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float grad = g[i];
        m[i] = 0.9f * m[i] + (1.0f - 0.9f) * grad;
        v[i] = 0.999f * v[i] + (1.0f - 0.999f) * grad * grad;
        p[i] -= lr * (m[i] / correction1) / (sqrtf(v[i] / correction2) + 1e-8f);
    }
}

/* All matrices use the C model's row-major layout. Swap operands for cuBLAS. */
bool gemm(Trainer &g, int m, int n, int k, const float *a, bool ta, const float *b,
          bool tb, float *out, float beta, const Error &err)
{
    return err.blas(cublasSgemm(g.blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                              ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &One,
                              b, tb ? k : n, a, ta ? m : k, &beta, out, n), "matrix multiply");
}

bool linear(Trainer &g, const float *x, int rows, int in, int out, int param,
            const float *bias, float *y, const Error &err,
            const float *residual = nullptr)
{
    if (!gemm(g, rows, out, in, x, false, g.wp(param), false, y, Zero, err)) return false;
    if (bias)
        add_bias_and_residual<<<grid(rows * out), Threads>>>(y, bias, residual, rows * out, out);
    return true;
}

bool linear_backward(Trainer &g, const float *x, const float *dy, float *dx, int rows,
                     int in, int out, int weight, int bias, float beta, const Error &err)
{
    bias_gradient<<<grid(out), Threads>>>(dy, g.gp(bias), rows, out);
    return gemm(g, in, out, rows, x, true, dy, false, g.gp(weight), Zero, err) &&
           gemm(g, rows, in, out, dy, false, g.wp(weight), true, dx, beta, err);
}

constexpr int ff_base(int b) { return 2 + b * SLMX_CUDA_FF_PARAMETERS; }
constexpr int attention_base(int b, int blocks) {
    return 2 + blocks * SLMX_CUDA_FF_PARAMETERS + b * SLMX_CUDA_ATTENTION_PARAMETERS;
}
constexpr int norm_base(int b, int blocks) { return attention_base(blocks, blocks) + 2 * b; }

bool project_tokens(Trainer &g, const float *x, int rows, float *y, const Error &err)
{
    int D = SLMX_WIDTH, V = g.cfg.vocabulary;
    if (!gemm(g, rows, V, D, x, false, g.wp(1), true, y, Zero, err)) return false;
    add_bias_and_residual<<<grid(rows * V), Threads>>>(y, g.wp(0), nullptr, rows * V, V);
    return true;
}

bool projection_backward(Trainer &g, const float *x, int rows, const Error &err)
{
    int D = SLMX_WIDTH, V = g.cfg.vocabulary;
    bias_gradient<<<grid(V), Threads>>>(g.dlogits, g.gp(0), rows, V);
    return gemm(g, V, D, rows, g.dlogits, true, x, false, g.gp(1), Zero, err) &&
           gemm(g, rows, D, V, g.dlogits, false, g.wp(1), false, g.dx, Zero, err);
}

template<int D>
__global__ void rotate_qk(float *q, float *k, int rows, int context, bool inverse)
{
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= rows * (D / 2)) return;
    int pos = pair / (D / 2) % context;
    constexpr int head_width = D / H;
    int channel = pair * 2 % head_width;
    float angle = (inverse ? -pos : pos) * powf(10000.0f, -float(channel) / head_width);
    float s, c;
    sincosf(angle, &s, &c);
    int i = 2 * pair;
    float q0 = q[i], k0 = k[i];
    q[i] = c * q0 - s * q[i + 1];
    q[i + 1] = s * q0 + c * q[i + 1];
    k[i] = c * k0 - s * k[i + 1];
    k[i + 1] = s * k0 + c * k[i + 1];
}

__global__ void swiglu(const float *projected, float *hidden, int count, int width)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int index = (i / width) * width + i;
    float a = projected[index];
    hidden[i] = a / (1.0f + expf(-a)) * projected[index + width];
}

__global__ void swiglu_gradient(const float *projected, const float *dy, float *dx,
                                int count, int width, int context, uint64_t step,
                                int block, float dropout)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int index = (i / width) * width + i;
    float a = projected[index], b = projected[index + width];
    float sigmoid = 1.0f / (1.0f + expf(-a));
    float dz = dy[i];
    if (dropout > 0.0f) {
        int window_size = width * context;
        uint32_t key = dropout_key(step, block, i / window_size);
        dz = dropout_keep(key, (uint32_t)(i % window_size), dropout)
            ? dz / (1.0f - dropout) : 0.0f;
    }
    dx[index] = dz * b * sigmoid * (1.0f + a * (1.0f - sigmoid));
    dx[index + width] = dz * a * sigmoid;
}

template<int D>
void norm_backward(Trainer &g, const float *dy, float *dx, const float *norm,
                   const float *inverse_std, int scale, const float *residual, int rows)
{
    norm_parameter_gradient<D><<<grid(D), Threads>>>(dy, norm, g.gp(scale), g.gp(scale+1), rows);
    layer_norm_gradient<D><<<grid(rows), Threads>>>(dy, dx, norm, inverse_std, g.wp(scale), residual, rows);
}

template<int D>
float *forward_hidden(Trainer &g, int windows, int train, const Error &err)
{
    int F = 8 * D / 3;
    int L = SLMX_BLOCKS;
    int T = g.cfg.context, rows = windows * T;
    embeddings<D><<<grid(rows * D), Threads>>>(g.inputs, g.wp(1), g.embedded, rows);
    float *x = g.embedded;
    for (int b = 0; b < L; b++) {
        Layer &l = g.layers[g.cfg.inference_only ? b % 2 : b];
        int a = attention_base(b, L), f = ff_base(b);
        layer_norm<D><<<grid(rows), Threads>>>(l.attention_input, x, nullptr, g.wp(a+8), g.wp(a+9),
                                            l.norm, l.inverse_std, rows);
        const float *attention_input = l.attention_input;
        if (!linear(g, attention_input, rows, D, D, a, g.wp(a+4), l.q, err) ||
            !linear(g, attention_input, rows, D, D, a+1, g.wp(a+5), l.k, err) ||
            !linear(g, attention_input, rows, D, D, a+2, g.wp(a+6), l.v, err)) return nullptr;
        rotate_qk<D><<<grid(rows * D / 2), Threads>>>(l.q, l.k, rows, T, false);
        attention_weights<D><<<grid(rows * H * T), Threads>>>(l.q, l.k, l.attention, T, rows * H * T);
        attention_softmax<<<grid(rows * H), Threads>>>(l.attention, T, rows * H);
        attention_mix<D><<<grid(rows * D), Threads>>>(l.attention, l.v, l.context, rows, T);
        if (!linear(g, l.context, rows, D, D, a+3, g.wp(a+7), l.attention_residual, err, x))
            return nullptr;
        int n = norm_base(b, L);
        layer_norm<D><<<grid(rows), Threads>>>(l.normalized, l.attention_residual, nullptr,
                                            g.wp(n), g.wp(n+1), l.ff_norm, l.ff_inverse_std, rows);
        if (!linear(g, l.normalized, rows, D, 2 * F, f, g.wp(f+1), l.gate, err)) return nullptr;
        swiglu<<<grid(rows * F), Threads>>>(l.gate, l.hidden, rows * F, F);
        if (train && g.cfg.dropout > 0.0f)
            dropout_hidden<<<grid(rows * F), Threads>>>(l.hidden, rows * F, T, g.step, b,
                                                          g.cfg.dropout, 1.0f / (1.0f - g.cfg.dropout), F);
        if (!linear(g, l.hidden, rows, F, D, f+2, g.wp(f+3), l.output, err, l.attention_residual))
            return nullptr;
        x = l.output;
    }
    int n = norm_base(L, L);
    layer_norm<D><<<grid(rows), Threads>>>(g.final_output, x, nullptr, g.wp(n), g.wp(n+1),
                                        g.final_norm, g.final_inverse_std, rows);
    return g.final_output;
}

template<int D>
bool backward(Trainer &g, int windows, const Error &err)
{
    int F = 8 * D / 3;
    int L = SLMX_BLOCKS;
    int T = g.cfg.context, V = g.cfg.vocabulary, rows = windows * T;
    const float *projection_input = g.final_output;
    if (!err.cuda(cudaMemset(g.g, 0, size_t(g.count) * sizeof(float)), "clear gradients") ||
        !projection_backward(g, projection_input, rows, err))
        return false;
    int aux = norm_base(L, L) + 2;
    if (!gemm(g, D, V, rows, projection_input, true, g.auxiliary_gradient, false,
              g.gp(aux), Zero, err) ||
        !gemm(g, rows, D, V, g.auxiliary_gradient, false, g.wp(aux), true, g.dx, One, err))
        return false;
    norm_backward<D>(g, g.dx, g.dx, g.final_norm, g.final_inverse_std, norm_base(L, L), nullptr, rows);
    for (int b = L-1; b >= 0; b--) {
        Layer &l = g.layers[b];
        int a = attention_base(b, L), f = ff_base(b);
        if (!linear_backward(g, l.hidden, g.dx, g.dh, rows, F, D, f+2, f+3, Zero, err))
            return false;
        swiglu_gradient<<<grid(rows * F), Threads>>>(l.gate, g.dh, g.dgate, rows * F, F, T,
                                                    g.step, b, g.cfg.dropout);
        if (!linear_backward(g, l.normalized, g.dgate, g.residual, rows, D, 2 * F, f, f+1, Zero, err))
            return false;
        norm_backward<D>(g, g.residual, g.residual, l.ff_norm, l.ff_inverse_std, norm_base(b, L), g.dx, rows);
        if (!linear_backward(g, l.context, g.residual, g.dcontext, rows, D, D, a+3, a+7, Zero, err))
            return false;
        attention_score_gradient<D><<<grid(rows * H), Threads>>>(g.dcontext, l.v, l.attention,
                                                                g.dscores, T, rows * H);
        attention_qkv_gradient<D><<<grid(rows * D), Threads>>>(g.dscores, l.attention, l.q, l.k,
                                                              g.dcontext, g.dq, g.dk, g.dv, rows, T);
        rotate_qk<D><<<grid(rows * D / 2), Threads>>>(g.dq, g.dk, rows, T, true);
        const float *attention_input = l.attention_input;
        if (!linear_backward(g, attention_input, g.dq, g.dx, rows, D, D, a, a+4,
                             Zero, err) ||
            !linear_backward(g, attention_input, g.dk, g.dx, rows, D, D, a+1, a+5, One, err) ||
            !linear_backward(g, attention_input, g.dv, g.dx, rows, D, D, a+2, a+6, One, err))
            return false;
        norm_backward<D>(g, g.dx, g.dx, l.norm, l.inverse_std, a+8, g.residual, rows);
    }
    embedding_gradient<D><<<grid(rows * D), Threads>>>(g.inputs, g.dx, g.gp(1), rows);
    return err.cuda(cudaGetLastError(), "launch backward kernels");
}

bool initialize(Trainer &g, const SlmxCudaParameter *params, const Error &err)
{
    int D = SLMX_WIDTH, L = SLMX_BLOCKS;
    int F = 8 * D / 3;
    int input_channels = 2 * F;
    int T = g.cfg.context, V = g.cfg.vocabulary, B = g.cfg.max_batch;
    if (T <= 0 || V < 256 || V > 512 || B <= 0 || (g.cfg.inference_only && B != 1) ||
        !(g.cfg.dropout >= 0.0f && g.cfg.dropout < 1.0f) ||
        static_cast<long long>(T) * B > INT_MAX / (H * static_cast<long long>(T)) ||
        static_cast<long long>(T) * B > INT_MAX / input_channels)
        return err.fail("invalid SLMX CUDA dimensions");
    g.rows = T * B;
    int expected[SLMX_CUDA_MAX_PARAMETERS] = {V, V * D};
    for (int b = 0; b < L; b++) {
        int f = ff_base(b), a = attention_base(b, L);
        expected[f] = D * input_channels; expected[f+1] = input_channels; expected[f+2] = F * D; expected[f+3] = D;
        for (int i = 0; i < 10; i++) expected[a+i] = i < 4 ? D * D : D;
    }
    g.parameter_count = attention_base(L, L);
    int norm_end = norm_base(L, L) + 2;
    for (int i = g.parameter_count; i < norm_end; i++) expected[i] = D;
    g.parameter_count = norm_end;
    expected[g.parameter_count++] = D * V;
    for (int i = 0; i < g.parameter_count; i++) {
        if (!params[i].values || params[i].count != size_t(expected[i]))
            return err.fail("SLMX parameter layout mismatch");
        g.offsets[i] = g.count;
        g.count += expected[i];
    }
    g.offsets[g.parameter_count] = g.count;
    if (!err.blas(cublasCreate(&g.blas), "create cuBLAS handle") ||
        !err.blas(cublasSetMathMode(g.blas, CUBLAS_PEDANTIC_MATH), "set FP32 math mode"))
        return false;
    auto alloc = [&](auto &p, size_t n) { return g.allocate(p, n, err); };
    int channels = g.rows * D, scores = g.rows * H * T, classes = g.rows * V;
    if (!alloc(g.p,g.count) || !alloc(g.inputs,g.rows) || !alloc(g.embedded,channels) ||
        !alloc(g.logits,g.cfg.inference_only ? V : classes)) return false;
    if (!g.cfg.inference_only) {
        g.host_loss = new (std::nothrow) float[g.rows];
        if (!g.host_loss) return err.fail("could not allocate host loss buffer");
        if (!alloc(g.g,g.count) || !alloc(g.m,g.count) || !alloc(g.v,g.count) ||
            !alloc(g.targets,g.rows) || !alloc(g.loss,g.rows) || !alloc(g.dlogits,classes) ||
            !alloc(g.dx,channels) || !alloc(g.residual,channels) || !alloc(g.dq,channels) ||
            !alloc(g.dk,channels) || !alloc(g.dv,channels) || !alloc(g.dcontext,channels) ||
            !alloc(g.dscores,scores) || !alloc(g.dh,g.rows*F)) return false;
        if (!alloc(g.dgate, g.rows * input_channels)) return false;
        if (!alloc(g.auxiliary_gradient, classes)) return false;
    }
    if (!alloc(g.final_output,channels) || (!g.cfg.inference_only &&
         (!alloc(g.final_norm,channels) || !alloc(g.final_inverse_std,g.rows)))) return false;
    for (int b = 0; b < (g.cfg.inference_only ? 2 : L); b++) {
        Layer &l = g.layers[b];
        if (!alloc(l.q,channels) || !alloc(l.k,channels) || !alloc(l.v,channels) ||
            !alloc(l.attention,scores) || !alloc(l.context,channels) || !alloc(l.normalized,channels) ||
            !alloc(l.hidden,g.rows*F) || !alloc(l.output,channels)) return false;
        if (!alloc(l.gate, g.rows * input_channels)) return false;
        if (!g.cfg.inference_only && (!alloc(l.norm,channels) || !alloc(l.inverse_std,g.rows)))
            return false;
        if (!alloc(l.attention_input,channels) || !alloc(l.attention_residual,channels) ||
             (!g.cfg.inference_only && (!alloc(l.ff_norm,channels) || !alloc(l.ff_inverse_std,g.rows))))
            return false;
    }
    for (int i = 0; i < g.parameter_count; i++)
        if (!err.cuda(cudaMemcpy(g.wp(i), params[i].values, params[i].count * sizeof(float),
                                 cudaMemcpyHostToDevice), "upload model weights")) return false;
    return g.cfg.inference_only ||
           (err.cuda(cudaMemset(g.m, 0, size_t(g.count) * sizeof(float)), "clear Adam first moment") &&
            err.cuda(cudaMemset(g.v, 0, size_t(g.count) * sizeof(float)), "clear Adam second moment"));
}

void *create(SlmxCudaConfig config, const SlmxCudaParameter *params, char *error, size_t size)
{
    Error err{error, size};
    Trainer *g = new (std::nothrow) Trainer{};
    if (!g) {
        err.fail("could not allocate CUDA trainer");
        return nullptr;
    }
    g->cfg = config;
    if (!initialize(*g, params, err)) { delete g; return nullptr; }
    return g;
}

void destroy(void *trainer) { delete static_cast<Trainer *>(trainer); }

const float *run_forward(Trainer &g, int windows, int train, const Error &err)
{
    return forward_hidden<SLMX_WIDTH>(g, windows, train, err);
}

bool run_backward(Trainer &g, int windows, const Error &err)
{
    return backward<SLMX_WIDTH>(g, windows, err);
}

int batch(void *trainer, const int *inputs, const int *targets, int windows, float lr,
          int train, SlmxCudaLoss *loss, float *logits, char *error, size_t size)
{
    Error err{error, size};
    Trainer &g = *static_cast<Trainer *>(trainer);
    if (g.cfg.inference_only || !inputs || !targets || !loss || windows <= 0 || windows > g.cfg.max_batch ||
        (train && (!(lr > 0) || !std::isfinite(lr))))
        return err.fail("invalid CUDA batch");
    int T = g.cfg.context, rows = windows * T;
    for (int i = 0; i < rows; i++)
        if (inputs[i] < 0 || inputs[i] >= g.cfg.vocabulary ||
            targets[i] < 0 || targets[i] >= g.cfg.vocabulary)
            return err.fail("token ID is outside the vocabulary");
    if (!err.cuda(cudaMemcpy(g.inputs, inputs, size_t(rows) * sizeof(int), cudaMemcpyHostToDevice),
                  "upload input tokens") ||
        !err.cuda(cudaMemcpy(g.targets, targets, size_t(rows) * sizeof(int), cudaMemcpyHostToDevice),
                  "upload target tokens")) return 0;
    const float *hidden = run_forward(g, windows, train, err);
    if (!hidden || !project_tokens(g, hidden, rows, g.logits, err))
        return 0;
    cross_entropy<<<grid(rows), Threads>>>(g.logits, g.targets, g.loss, train ? g.dlogits : nullptr,
                                           g.cfg.vocabulary, rows, 0);
    if (!err.cuda(cudaGetLastError(), "launch forward kernels") ||
        !err.cuda(cudaMemcpy(g.host_loss, g.loss, size_t(rows) * sizeof(float), cudaMemcpyDeviceToHost),
                  "download losses")) return 0;
    *loss = {};
    for (int i = 0; i < rows; i++) {
        if (!std::isfinite(g.host_loss[i])) return err.fail("nonfinite CUDA loss");
        loss->loss_sum += g.host_loss[i];
        if (i % T == T - 1) loss->last_position_sum += g.host_loss[i];
    }
    if (logits && !err.cuda(cudaMemcpy(logits, g.logits, size_t(rows) * g.cfg.vocabulary *
                                       sizeof(float), cudaMemcpyDeviceToHost), "download logits"))
        return 0;
    if (!train) return 1;
    int V = g.cfg.vocabulary, D = SLMX_WIDTH;
    int aux = norm_base(SLMX_BLOCKS, SLMX_BLOCKS) + 2;
    if (!gemm(g, rows, V, D, hidden, false, g.wp(aux), false, g.logits, Zero, err)) return 0;
    cross_entropy<<<grid(rows), Threads>>>(g.logits, g.targets, g.loss, g.auxiliary_gradient, V, rows, T);
    if (!err.cuda(cudaMemcpy(g.host_loss, g.loss, size_t(rows) * sizeof(float), cudaMemcpyDeviceToHost),
                  "download auxiliary losses")) return 0;
    for (int i = 0; i < rows; i++)
        if (!std::isfinite(g.host_loss[i])) return err.fail("nonfinite CUDA auxiliary loss");
    if (!run_backward(g, windows, err)) return 0;
    g.step++;
    adam<<<grid(g.count), Threads>>>(g.p, g.g, g.m, g.v, g.count, lr,
                                     1.0f - std::pow(0.9f, float(g.step)),
                                     1.0f - std::pow(0.999f, float(g.step)));
    return err.cuda(cudaGetLastError(), "launch Adam") &&
           err.cuda(cudaDeviceSynchronize(), "complete training batch");
}

int download(void *trainer, const SlmxCudaParameter *params, char *error, size_t size)
{
    Error err{error, size};
    Trainer &g = *static_cast<Trainer *>(trainer);
    for (int i = 0; i < g.parameter_count; i++) {
        if (!params[i].values || params[i].count != size_t(g.offsets[i+1] - g.offsets[i]))
            return err.fail("SLMX download parameter layout mismatch");
        if (!err.cuda(cudaMemcpy(params[i].values, g.wp(i), params[i].count * sizeof(float),
                                 cudaMemcpyDeviceToHost), "download model weights")) return 0;
    }
    return 1;
}

int predict_last(void *trainer, const int *inputs, float *logits, char *error, size_t size)
{
    Error err{error, size};
    Trainer &g = *static_cast<Trainer *>(trainer);
    if (!inputs || !logits)
        return err.fail("invalid CUDA inference buffers");
    const int T = g.cfg.context, V = g.cfg.vocabulary;
    for (int t = 0; t < T; t++)
        if (inputs[t] < 0 || inputs[t] >= V)
            return err.fail("token ID is outside the vocabulary");
    if (!err.cuda(cudaMemcpy(g.inputs, inputs, size_t(T) * sizeof(int), cudaMemcpyHostToDevice),
                  "upload inference window")) return 0;
    int D = SLMX_WIDTH;
    const float *hidden = run_forward(g, 1, 0, err);
    if (hidden == nullptr ||
        !project_tokens(g, hidden + size_t(T - 1) * D, 1, g.logits, err))
        return 0;
    return err.cuda(cudaGetLastError(), "launch inference kernels") &&
           err.cuda(cudaMemcpy(logits, g.logits, size_t(V) * sizeof(float), cudaMemcpyDeviceToHost),
                    "download last-position logits");
}
} // namespace

extern "C" __declspec(dllexport) const SlmxCudaApi *slmx_cuda_get_api(int abi)
{
    static const SlmxCudaApi api{create, destroy, batch, download, predict_last};
    return abi == SLMX_CUDA_ABI ? &api : nullptr;
}
