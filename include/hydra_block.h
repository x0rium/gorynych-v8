#ifndef HYDRA_UMA_BLOCK_H
#define HYDRA_UMA_BLOCK_H

#include <stdint.h>
#include <stddef.h>

/*
 * HYDRA-UMA Block Contract (v2)
 *
 * Geometry:
 *   SEQ_LEN = 128, D_MODEL = 64 (4 ARM64 cache lines per token vector)
 *   Total RAM budget per layer: up to 131,072 floats (512 KB) — allows sparse CPU-MoE
 *   Decode state budget per layer: up to 32,768 floats (128 KB — L1/L2 cache resident)
 */
#define SEQ_LEN 128
#define D_MODEL 64
#define BLOCK_MAX_PARAMS 131072
#define BLOCK_MAX_STATE  32768
#define BLOCK_SCRATCH_FLOATS 262144

static inline float hydra_rand_uniform(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return ((float)(x & 0x00FFFFFF) / (float)0x01000000) * 2.0f - 1.0f;
}

const char *block_name(void);
int block_num_params(void);
int block_state_floats(void);
void block_init_params(float *params, uint32_t seed);

void block_forward(
    const float *x,
    const float *params,
    float *out,
    float *scratch
);

void block_backward(
    const float *x,
    const float *params,
    const float *scratch,
    const float *d_out,
    float *d_x,
    float *d_params
);

void block_decode_init(float *state);

void block_decode_step(
    const float *x_t,
    int t,
    const float *params,
    float *state,
    float *out_t
);

#endif /* HYDRA_UMA_BLOCK_H */
