#ifndef DROPOUT_H
#define DROPOUT_H

#include <stdint.h>

#ifdef __CUDACC__
#define DROPOUT_INLINE static __host__ __device__ inline
#else
#define DROPOUT_INLINE static inline
#endif

DROPOUT_INLINE uint32_t dropout_mix(uint32_t value)
{
    value ^= value >> 16;
    value *= UINT32_C(0x7feb352d);
    value ^= value >> 15;
    value *= UINT32_C(0x846ca68b);
    return value ^ (value >> 16);
}

/* Separate dropout from the corpus RNG and from the worker scheduling order. */
DROPOUT_INLINE uint32_t dropout_key(uint64_t batch, int block, int window)
{
    return dropout_mix((uint32_t)batch ^ dropout_mix((uint32_t)(batch >> 32) + 1u)) ^
           dropout_mix((uint32_t)block + UINT32_C(0x9e3779b9)) ^
           dropout_mix((uint32_t)window + UINT32_C(0x85ebca6b));
}

DROPOUT_INLINE int dropout_keep(uint32_t key, uint32_t element, float probability)
{
    float uniform = (float)(dropout_mix(key + element) >> 8) * (1.0f / 16777216.0f);
    return uniform >= probability;
}

#undef DROPOUT_INLINE
#endif
