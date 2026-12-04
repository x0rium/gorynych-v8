#ifndef HYDRA_ENGINE_MODEL_H
#define HYDRA_ENGINE_MODEL_H

#include <stdint.h>
#include <stddef.h>

#define HYDRA_MAGIC     0x48594432u /* "HYD2" */
#define HYDRA_RING_SZ   33
#define HYDRA_N_TAPS    7
#define HYDRA_GLA_CHUNK 32

typedef struct {
    int vocab_size;   /* 256 (byte-level UTF-8) */
    int seq_len;      /* e.g. 256 */
    int n_layers;     /* physical layers = n_prelude + n_core + n_coda */
    int d_model;      /* e.g. 256 */
    int n_heads;      /* e.g. 8 (head_dim = d_model / n_heads = 32) */
    int n_experts;    /* e.g. 16 */
    int exp_h;        /* e.g. 64 (Top-2 active -> 128 active hidden) */
    int gpu_h;        /* e.g. 512 (Shared Dense SiLU FFN) */
    /* Inkling 2 Mini-style Looped Transformer topology (default: 0, n_layers, 1, 0 = standard) */
    int n_prelude;    /* layers run once before core */
    int n_core;       /* middle layers looped n_loops times with shared weights */
    int n_loops;      /* number of core iterations (>= 1) */
    int n_coda;       /* layers run once after core */
} HydraConfig;

/* Per-layer offsets inside flat float weight buffer */
typedef struct {
    size_t ln1;
    size_t conv;     /* 7 * D */
    size_t wq;       /* D * D */
    size_t wk;       /* D * D */
    size_t wv;       /* D * D */
    size_t wo;       /* D * D */
    size_t decay;    /* n_heads */
    size_t ln2;      /* D */
    size_t router;   /* E * D */
    size_t ew1;      /* E * EH * D */
    size_t ew2;      /* E * D * EH */
    size_t gw1;      /* GPU_H * D */
    size_t gw2;      /* D * GPU_H */
    size_t total;
} HydraLayerLayout;

/* INT8 per-row quantized weights for CPU L2-resident micro-experts */
typedef struct {
    int8_t *ew1_q;   /* [L][E * EH * D] */
    float  *ew1_s;   /* [L][E * EH] */
    int8_t *ew2_q;   /* [L][E * D * EH] */
    float  *ew2_s;   /* [L][E * D] */
    size_t total_bytes;
} HydraInt8Experts;

typedef struct {
    HydraConfig cfg;
    HydraLayerLayout layer_lay;
    size_t off_tok_emb;
    size_t off_pos_emb;
    size_t off_layers;
    size_t off_loop_gates; /* [(n_loops - 1) * D] Inkling-style cross-pass prelude gates */
    size_t off_lnf;
    size_t off_head;
    size_t total_params;

    float *w;
    HydraInt8Experts *q8; /* Optional INT8 L2 quantized expert bank for fast CPU decode */
} HydraModel;

/* O(1) decode state across all layers */
typedef struct {
    int n_layers;
    int d_model;
    int n_heads;
    int head_dim;
    size_t layer_state_floats;
    float *buf; /* [L * (RING_SZ * D + H * HD * HD + H * HD)] */
} HydraDecodeState;

/* Training workspace per sequence (one per parallel thread in batch) */
typedef struct {
    HydraConfig cfg;
    float *x_in;     /* [L+1, T, D] */
    float *xn1;      /* [L, T, D] */
    float *inv1;     /* [L, T] */
    float *cpre;     /* [L, T, D] */
    float *xc;       /* [L, T, D] */
    float *Q;        /* [L, T, D] */
    float *K;        /* [L, T, D] */
    float *V;        /* [L, T, D] */
    float *S_hist;   /* [L, H, T, HD*HD] */
    float *Z_hist;   /* [L, H, T, HD] */
    float *D_hist;   /* [L, H, T] */
    float *C;        /* [L, T, D] */
    float *mid;      /* [L, T, D] */
    float *xm;       /* [L, T, D] */
    float *inv2;     /* [L, T] */
    int   *top_idx;  /* [L, T, 2] */
    float *top_w;    /* [L, T, 2] */
    float *moe_pre;  /* [L, T, 2, EH] */
    float *gpu_pre;    /* [n_exec, T, GPU_H] */
    float *gpu_act;    /* [n_exec, T, GPU_H] */
    float *pass_prev;  /* [(n_loops - 1), T, D] raw previous-pass output before cross-pass gate */
    float *lnf_out;    /* [T, D] */
    float *lnf_inv;  /* [T] */
    float *logits;   /* [T, V] */
    /* Reusable backward scratch */
    float *bwd_tmp;  /* scratch for matmuls */
    size_t bwd_tmp_floats;
} HydraActs;

HydraConfig hydra_default_config(void);
HydraConfig hydra_looped_config(int n_prelude, int n_core, int n_loops, int n_coda);
int hydra_effective_layers(HydraConfig cfg);
HydraModel *hydra_model_create(HydraConfig cfg, uint32_t seed);
void hydra_model_free(HydraModel *m);

int hydra_model_save(const HydraModel *m, const char *path);
HydraModel *hydra_model_load(const char *path);

void hydra_model_quantize_experts_int8(HydraModel *m);

HydraActs *hydra_acts_create(HydraConfig cfg);
void hydra_acts_free(HydraActs *a);

/* Forward (+ optional backward accumulating into `grad_out[total_params]`). Returns mean CE loss. */
float hydra_forward_backward(
    const HydraModel *m,
    HydraActs *a,
    const uint8_t *tokens, /* length >= seq_len + 1 */
    float *grad_out,       /* NULL for eval-only */
    float grad_scale
);

/* O(1) Autoregressive single-token decode (supports both FP32 and INT8 L2-expert paths!) */
HydraDecodeState *hydra_decode_state_create(const HydraModel *m);
void hydra_decode_state_reset(HydraDecodeState *st);
void hydra_decode_state_free(HydraDecodeState *st);

void hydra_decode_step(
    const HydraModel *m,
    HydraDecodeState *st,
    uint8_t token,
    int pos,
    int use_int8_experts,
    float *logits_out /* [vocab_size] */
);

/* Built-in verification suite: Causality + Prefill==Decode + Gradient Check (returns 1 on pass) */
int hydra_run_self_tests(const HydraModel *m);

#endif /* HYDRA_ENGINE_MODEL_H */
