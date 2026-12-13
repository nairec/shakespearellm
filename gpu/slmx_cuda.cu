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
constexpr int D = SLMX_CUDA_WIDTH, H = SLMX_CUDA_HEADS, K = D / H;
constexpr int F = 4 * D, L = SLMX_CUDA_BLOCKS, Threads = 256;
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
};

struct Trainer {
    SlmxCudaConfig cfg;
    cublasHandle_t blas = nullptr;
    void *allocations[128]{};
    int allocated = 0;
    int rows = 0, count = 0;
    unsigned long long step = 0;
    int offsets[SLMX_CUDA_PARAMETERS + 1]{};
    float *p, *g, *m, *v;
    int *inputs, *targets;
    float *embedded, *logits, *dlogits, *loss;
    float *dx, *residual, *dq, *dk, *dv, *dcontext, *dscores, *dh;
    Layer layers[L]{};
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

__global__ void embeddings(const int *ids, const float *tokens, const float *positions,
                           float *out, int rows, int T)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * D)
        out[i] = tokens[ids[i / D] * D + i % D] + positions[(i / D % T) * D + i % D];
}

__global__ void bias_activation(float *x, const float *bias, const float *residual,
                                int count, int width, bool relu)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float value = x[i] + bias[i % width];
        if (residual) value += residual[i];
        x[i] = relu ? (value < 0.0f ? 0.0f : value) : value;
    }
}

__global__ void attention_weights(const float *q, const float *k, float *a, int T, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int col = i % T, row = i / T % T, head = i / (T * T) % H;
    int seq = i / (T * T * H);
    float score = -CUDART_INF_F;
    if (col <= row) {
        int base = seq * T * D + head * K;
        score = 0.0f;
        for (int d = 0; d < K; d++)
            score += q[base + row * D + d] * k[base + col * D + d];
        score *= 0.125f;  // 1 / sqrt(64)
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

__global__ void attention_mix(const float *a, const float *v, float *out, int rows, int T)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * D) return;
    int d = i % D, t = i / D % T, seq = i / (D * T);
    const float *weights = a + ((seq * H + d / K) * T + t) * T;
    float sum = 0.0f;
    for (int j = 0; j <= t; j++)
        sum += weights[j] * v[(seq * T + j) * D + d];
    out[i] = sum;
}

__global__ void layer_norm(float *y, const float *x, const float *bias,
                           const float *gamma, const float *beta, float *norm,
                           float *inverse_std, int rows)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int base = row * D;
    float mean = 0.0f;
    for (int d = 0; d < D; d++) {
        y[base + d] = (y[base + d] + bias[d]) + x[base + d];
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
                              float *gradient, int V, int rows)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows) return;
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
    int target = targets[t];
    loss[t] = logf(sum) + (maximum - row[target]);
    if (gradient)
        for (int i = 0; i < V; i++)
            gradient[t * V + i] = (expf(row[i] - maximum) / sum - (i == target)) / rows;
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
                               int block, float probability, float scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int window = i / (context * F);
        uint32_t element = (uint32_t)(i % (context * F));
        uint32_t key = dropout_key(step, block, window);
        hidden[i] = dropout_keep(key, element, probability) ? hidden[i] * scale : 0.0f;
    }
}

__global__ void relu_gradient(const float *hidden, float *gradient, int count, float scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) gradient[i] = hidden[i] <= 0.0f ? 0.0f : gradient[i] * scale;
}

__global__ void layer_norm_gradient(const float *dy, float *dx, const float *norm,
                                    const float *inverse_std, const float *gamma,
                                    int rows)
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
            (D * dy[base + d] * gamma[d] - sum - norm[base + d] * dot);
}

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

__global__ void attention_score_gradient(const float *dc, const float *v,
                                          const float *weights, float *ds, int T, int rows)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int t = row % T, h = row / T % H, seq = row / (T * H);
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
    for (int j = 0; j <= t; j++) grad[j] = a[j] * (grad[j] - mean) * 0.125f;
}

__global__ void attention_qkv_gradient(const float *ds, const float *a,
                                       const float *q, const float *k, const float *dc,
                                       float *dq, float *dk, float *dv, int rows, int T)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * D) return;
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

__global__ void embedding_gradient(const int *ids, const float *dx,
                                    float *dtokens, float *dpositions, int rows, int T)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * D) {
        atomicAdd(dtokens + ids[i / D] * D + i % D, dx[i]);
        atomicAdd(dpositions + (i / D % T) * D + i % D, dx[i]);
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
            bool relu = false, const float *residual = nullptr)
{
    if (!gemm(g, rows, out, in, x, false, g.wp(param), false, y, Zero, err)) return false;
    if (bias)
        bias_activation<<<grid(rows * out), Threads>>>(y, bias, residual, rows * out, out, relu);
    return true;
}

bool linear_backward(Trainer &g, const float *x, const float *dy, float *dx, int rows,
                     int in, int out, int weight, int bias, float beta, const Error &err)
{
    bias_gradient<<<grid(out), Threads>>>(dy, g.gp(bias), rows, out);
    return gemm(g, in, out, rows, x, true, dy, false, g.gp(weight), Zero, err) &&
           gemm(g, rows, in, out, dy, false, g.wp(weight), true, dx, beta, err);
}

constexpr int ff_base(int b) { return 4 + b * SLMX_CUDA_FF_PARAMETERS; }
constexpr int attention_base(int b) {
    return 4 + L * SLMX_CUDA_FF_PARAMETERS + b * SLMX_CUDA_ATTENTION_PARAMETERS;
}

float *forward_hidden(Trainer &g, int windows, int train, const Error &err)
{
    int T = g.cfg.context, rows = windows * T;
    embeddings<<<grid(rows * D), Threads>>>(g.inputs, g.wp(2), g.wp(3), g.embedded, rows, T);
    float *x = g.embedded;
    for (int b = 0; b < L; b++) {
        Layer &l = g.layers[g.cfg.inference_only ? b % 2 : b];
        int a = attention_base(b), f = ff_base(b);
        if (!linear(g, x, rows, D, D, a, g.wp(a+4), l.q, err) ||
            !linear(g, x, rows, D, D, a+1, g.wp(a+5), l.k, err) ||
            !linear(g, x, rows, D, D, a+2, g.wp(a+6), l.v, err)) return nullptr;
        attention_weights<<<grid(rows * H * T), Threads>>>(l.q, l.k, l.attention, T, rows * H * T);
        attention_softmax<<<grid(rows * H), Threads>>>(l.attention, T, rows * H);
        attention_mix<<<grid(rows * D), Threads>>>(l.attention, l.v, l.context, rows, T);
        if (!linear(g, l.context, rows, D, D, a+3, nullptr, l.normalized, err)) return nullptr;
        layer_norm<<<grid(rows), Threads>>>(l.normalized, x, g.wp(a+7), g.wp(a+8), g.wp(a+9),
                                             l.norm, l.inverse_std, rows);
        if (!linear(g, l.normalized, rows, D, F, f, g.wp(f+1), l.hidden, err, true))
            return nullptr;
        if (train && g.cfg.dropout > 0.0f)
            dropout_hidden<<<grid(rows * F), Threads>>>(l.hidden, rows * F, T, g.step, b,
                                                          g.cfg.dropout, 1.0f / (1.0f - g.cfg.dropout));
        if (!linear(g, l.hidden, rows, F, D, f+2, g.wp(f+3), l.output, err, false, l.normalized))
            return nullptr;
        x = l.output;
    }
    return x;
}

bool backward(Trainer &g, int windows, const Error &err)
{
    int T = g.cfg.context, V = g.cfg.vocabulary, rows = windows * T;
    if (!err.cuda(cudaMemset(g.g, 0, size_t(g.count) * sizeof(float)), "clear gradients") ||
        !linear_backward(g, g.layers[L-1].output, g.dlogits, g.dx, rows, D, V, 0, 1, Zero, err))
        return false;
    for (int b = L-1; b >= 0; b--) {
        Layer &l = g.layers[b];
        float *x = b ? g.layers[b-1].output : g.embedded;
        int a = attention_base(b), f = ff_base(b);
        if (!linear_backward(g, l.hidden, g.dx, g.dh, rows, F, D, f+2, f+3, Zero, err))
            return false;
        relu_gradient<<<grid(rows * F), Threads>>>(l.hidden, g.dh, rows * F,
                                                    1.0f / (1.0f - g.cfg.dropout));
        if (!linear_backward(g, l.normalized, g.dh, g.dx, rows, D, F, f, f+1, One, err))
            return false;
        norm_parameter_gradient<<<grid(D), Threads>>>(g.dx, l.norm, g.gp(a+8), g.gp(a+9), rows);
        layer_norm_gradient<<<grid(rows), Threads>>>(g.dx, g.residual, l.norm, l.inverse_std,
                                                      g.wp(a+8), rows);
        if (!linear_backward(g, l.context, g.residual, g.dcontext, rows, D, D, a+3, a+7, Zero, err))
            return false;
        attention_score_gradient<<<grid(rows * H), Threads>>>(g.dcontext, l.v, l.attention,
                                                                g.dscores, T, rows * H);
        attention_qkv_gradient<<<grid(rows * D), Threads>>>(g.dscores, l.attention, l.q, l.k,
                                                              g.dcontext, g.dq, g.dk, g.dv, rows, T);
        if (!err.cuda(cudaMemcpyAsync(g.dx, g.residual, size_t(rows) * D * sizeof(float),
                                      cudaMemcpyDeviceToDevice), "copy residual gradient") ||
            !linear_backward(g, x, g.dq, g.dx, rows, D, D, a, a+4, One, err) ||
            !linear_backward(g, x, g.dk, g.dx, rows, D, D, a+1, a+5, One, err) ||
            !linear_backward(g, x, g.dv, g.dx, rows, D, D, a+2, a+6, One, err)) return false;
    }
    embedding_gradient<<<grid(rows * D), Threads>>>(g.inputs, g.dx, g.gp(2), g.gp(3), rows, T);
    return err.cuda(cudaGetLastError(), "launch backward kernels");
}

bool initialize(Trainer &g, const SlmxCudaParameter *params, const Error &err)
{
    int T = g.cfg.context, V = g.cfg.vocabulary, B = g.cfg.max_batch;
    if (T <= 0 || V < 256 || V > 512 || B <= 0 || (g.cfg.inference_only && B != 1) ||
        !(g.cfg.dropout >= 0.0f && g.cfg.dropout < 1.0f) ||
        static_cast<long long>(T) * B > INT_MAX / (H * static_cast<long long>(T)) ||
        static_cast<long long>(T) * B > INT_MAX / F)
        return err.fail("invalid SLMX CUDA dimensions");
    g.rows = T * B;
    int expected[SLMX_CUDA_PARAMETERS] = {D * V, V, V * D, T * D};
    for (int b = 0; b < L; b++) {
        int f = ff_base(b), a = attention_base(b);
        expected[f] = D * F; expected[f+1] = F; expected[f+2] = F * D; expected[f+3] = D;
        for (int i = 0; i < 10; i++) expected[a+i] = i < 4 ? D * D : D;
    }
    for (int i = 0; i < SLMX_CUDA_PARAMETERS; i++) {
        if (!params[i].values || params[i].count != size_t(expected[i]))
            return err.fail("SLMX parameter layout mismatch");
        g.offsets[i] = g.count;
        g.count += expected[i];
    }
    g.offsets[SLMX_CUDA_PARAMETERS] = g.count;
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
    }
    for (int b = 0; b < (g.cfg.inference_only ? 2 : L); b++) {
        Layer &l = g.layers[b];
        if (!alloc(l.q,channels) || !alloc(l.k,channels) || !alloc(l.v,channels) ||
            !alloc(l.attention,scores) || !alloc(l.context,channels) || !alloc(l.normalized,channels) ||
            !alloc(l.hidden,g.rows*F) || !alloc(l.output,channels)) return false;
        if (!g.cfg.inference_only && (!alloc(l.norm,channels) || !alloc(l.inverse_std,g.rows)))
            return false;
    }
    for (int i = 0; i < SLMX_CUDA_PARAMETERS; i++)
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
    const float *hidden = forward_hidden(g, windows, train, err);
    if (!hidden || !linear(g, hidden, rows, D, g.cfg.vocabulary, 0, g.wp(1), g.logits, err))
        return 0;
    cross_entropy<<<grid(rows), Threads>>>(g.logits, g.targets, g.loss, train ? g.dlogits : nullptr,
                                           g.cfg.vocabulary, rows);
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
    if (!backward(g, windows, err)) return 0;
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
    for (int i = 0; i < SLMX_CUDA_PARAMETERS; i++) {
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
    const float *hidden = forward_hidden(g, 1, 0, err);
    if (hidden == nullptr ||
        !linear(g, hidden + size_t(T - 1) * D, 1, D, V, 0, g.wp(1), g.logits, err))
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
