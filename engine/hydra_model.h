#ifndef HYDRA_ENGINE_MODEL_H
#define HYDRA_ENGINE_MODEL_H

#include <stdint.h>
#include <stddef.h>

#define HYDRA_MAGIC     0x48594432u /* "HYD2" */
#define HYDRA_RING_SZ   33
#define HYDRA_N_TAPS    7
#define HYDRA_GLA_CHUNK 32
#define HYDRA_Q4_GROUP  32

/* CPU L2 Micro-Expert nonlinearity / Kolmogorov-Arnold modes */
#define HYDRA_KAN_NONE       0 /* Standard ReLU^2 micro-experts */
#define HYDRA_KAN_GR_PADE    1 /* Group-Rational KAN (KAT): 4 Padé rational curves per expert */
#define HYDRA_KAN_CHEBY3     2 /* True Edge-Wise Degree-3 Chebyshev-KAN + SiLU micro-experts */
#define HYDRA_KAN_FWHT_RELU2 3 /* Zero-matrix Fast Walsh-Hadamard (ODO) + ReLU^2 experts */
#define HYDRA_KAN_FWHT_PADE  4 /* Zero-matrix Fast Walsh-Hadamard (ODO) + 4 Padé curves per expert */
#define HYDRA_KAN_FWHT2_PADE 5 /* Zero-matrix 2-Stage Butterfly FWHT (5 diagonals) + 4 Padé curves */
#define HYDRA_KAN_SOLR_PADE  6 /* Structured Orthogonal (FWHT-ODO) + Low-Rank-r (exp_h) + Padé (SOLR) */
#define HYDRA_KAN_DYN_PADE   7 /* 2-Stage Butterfly FWHT + Context-Controlled Dynamic-Pole Padé (6 diagonals) */
#define HYDRA_KAN_GROUPS     4 /* Rational groups per expert */
#define HYDRA_PADE_COEFFS    6 /* [a0, a1, a2, a3, b1, b2] */

/* Quantization modes for CPU L2-resident micro-experts during decode */
#define HYDRA_QUANT_FP32       0
#define HYDRA_QUANT_INT8       1
#define HYDRA_QUANT_INT4       2
#define HYDRA_QUANT_MIXED_4_8  3 /* Inkling-style: INT4 body + INT8 final layer */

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
    /* Hybrid Attention ratio: 0 = pure O(1) HYDRA-UMA v2; e.g. 4 = 3:1 (every 4th step is Global RoPE Attention) */
    int attn_every;
    /* Kolmogorov-Arnold CPU L2 Expert mode: 0 = ReLU^2, 1 = GR-KAN (Padé), 2 = ChebyKAN (deg-3) */
    int kan_mode;
    /* Direction #3: Learnable positive per-head Padé kernel phi_h(x)=F_h(x)^2+1e-3 inside GLA */
    int gla_kan;
    /* Direction #4: Heterogeneous 4-archetype Padé initialization across experts from step 0 */
    int kan_diverse_init;
    /* Experiment C: Log-spaced multi-scale GLA half-lives (2 .. 32768 tokens) */
    int gla_multiscale;
    /* Experiment C: Pure translation-invariant streaming (skip learned pos_emb) */
    int no_pos_emb;
    /* Test 3 / Breakthrough #1:
     *   0 = Additive Normalized GLA
     *   1 = Positive Gated Delta-Rule beta in (0, 1)
     *   2 = Householder Gated Delta-Rule beta in (0, 2) with positive keys
     *   3 = Full-Sphere Householder Delta-Rule beta in (0, 2) with signed Padé/SiLU keys in S^(HD-1) */
    int gla_delta;
    /* Breakthrough #2: Implicit Padé (1,1) rational residual integrator across depth/ticks */
    int implicit_pade_res;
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
    size_t gla_kan;  /* n_heads * 6 (Positive Padé kernel coeffs per head, 0 if gla_kan==0) */
    size_t w_beta;   /* n_heads * D (Data-dependent Delta-Rule write gate, 0 if gla_delta==0) */
    size_t b_beta;   /* n_heads (Delta-Rule write gate bias, 0 if gla_delta==0) */
    size_t ln2;      /* D */
    size_t router;   /* E * D */
    size_t fwht_d;   /* E * 3 * D for SOLR_PADE (0 otherwise) */
    size_t ew1;      /* E * EH * (D or 3*D), or E * 3*D (FWHT), or E * 5*D (FWHT2), or E * r * D (SOLR) */
    size_t ew2;      /* E * D * EH (0 for pure FWHT/FWHT2; E * D * r for SOLR) */
    size_t kan;      /* E * KAN_GROUPS * 6 (GR-KAN Padé coeffs, 0 if not GR-KAN) */
    size_t gw1;      /* GPU_H * D */
    size_t gw2;      /* D * GPU_H */
    size_t imp_res;  /* D (Implicit Padé (1,1) residual contraction logits, 0 if implicit_pade_res==0) */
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

/* Group-32 INT4 quantized weights for CPU L2-resident micro-experts (7.1x compression!) */
typedef struct {
    uint8_t  *ew1_q4;  /* [L][E * EH * (D / 2)] */
    _Float16 *ew1_s;   /* [L][E * EH * (D / 32)] */
    uint8_t  *ew2_q4;  /* [L][E * D * (EH / 2)] */
    _Float16 *ew2_s;   /* [L][E * D * (EH / 32)] */
    size_t total_bytes;
} HydraInt4Experts;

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
    HydraInt4Experts *q4; /* Optional Group-32 INT4 L2 quantized expert bank (7.1x compression) */
} HydraModel;

/* O(1) GLA/ring state + optional sparse KV-cache ONLY for 1-in-N Global RoPE Attention steps */
typedef struct {
    int n_layers;       /* effective execution steps (n_exec) */
    int d_model;
    int n_heads;
    int head_dim;
    int max_ctx;
    int n_gla_steps;
    int n_attn_steps;
    int step_slot[64];  /* maps exec step s -> index in gla buf or kv cache */
    size_t layer_state_floats;
    float *buf;         /* [n_gla_steps * (RING_SZ * D + H * HD * HD + H * HD)] */
    float *k_cache;     /* [n_attn_steps * max_ctx * D] (NULL if attn_every == 0) */
    float *v_cache;     /* [n_attn_steps * max_ctx * D] (NULL if attn_every == 0) */
    size_t total_bytes;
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
    float *D_hist;     /* [n_exec, H, T] */
    float *attn_p;     /* [n_attn_steps, H, T, T] (NULL if attn_every == 0) */
    float *C;          /* [n_exec, T, D] */
    float *mid;      /* [L, T, D] */
    float *xm;       /* [L, T, D] */
    float *inv2;     /* [L, T] */
    int   *top_idx;  /* [L, T, 2] */
    float *top_w;    /* [L, T, 2] */
    float *moe_pre;  /* [L, T, 2, EH] */
    float *gpu_pre;    /* [n_exec, T, GPU_H] */
    float *gpu_act;    /* [n_exec, T, GPU_H] */
    float *res_raw;    /* [n_exec, T, D] raw pre-contraction x_in + dx (NULL if implicit_pade_res==0) */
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
HydraConfig hydra_hybrid_config(int n_layers, int attn_every);
HydraConfig hydra_kan_config(int kan_mode);
int hydra_effective_layers(HydraConfig cfg);
int hydra_is_attn_step(HydraConfig cfg, int step);
HydraModel *hydra_model_create(HydraConfig cfg, uint32_t seed);
void hydra_model_free(HydraModel *m);

int hydra_model_save(const HydraModel *m, const char *path);
HydraModel *hydra_model_load(const char *path);

void hydra_model_quantize_experts_int8(HydraModel *m);
void hydra_model_quantize_experts_int4(HydraModel *m);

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

/* Masked-loss variant: loss_mask[seq_len] weights each target position (NULL == uniform 1.0). */
float hydra_forward_backward_masked(
    const HydraModel *m,
    HydraActs *a,
    const uint8_t *tokens,
    const float *loss_mask,
    float *grad_out,
    float grad_scale
);

/* Autoregressive single-token decode (supports FP32, INT8, INT4, and Mixed 4/8 L2-expert paths!) */
HydraDecodeState *hydra_decode_state_create(const HydraModel *m);
HydraDecodeState *hydra_decode_state_create_ctx(const HydraModel *m, int max_ctx);
void hydra_decode_state_reset(HydraDecodeState *st);
void hydra_decode_state_free(HydraDecodeState *st);

void hydra_decode_step(
    const HydraModel *m,
    HydraDecodeState *st,
    uint8_t token,
    int pos,
    int quant_mode,   /* HYDRA_QUANT_FP32 / INT8 / INT4 / MIXED_4_8 */
    float *logits_out /* [vocab_size] */
);

/* Built-in verification suite: Causality + Prefill==Decode + Gradient Check (returns 1 on pass) */
int hydra_run_self_tests(const HydraModel *m);

#endif /* HYDRA_ENGINE_MODEL_H */
