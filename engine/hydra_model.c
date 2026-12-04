#include "hydra_model.h"
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const int TAPS[HYDRA_N_TAPS] = {0, 1, 2, 4, 8, 16, 32};

static inline float sigm_(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softsign_(float x) { return x / (1.0f + fabsf(x)); }
static inline float softsign_g_(float x) { float d = 1.0f + fabsf(x); return 1.0f / (d * d); }
static inline float silu_(float x) { return x * sigm_(x); }
static inline float silu_g_(float x) { float s = sigm_(x); return s * (1.0f + x * (1.0f - s)); }
static inline float phi_(float x) { return x >= 0.0f ? (x + 1.0f) : expf(x); }
static inline float phi_g_(float x) { return x >= 0.0f ? 1.0f : expf(x); }

/* Smooth singularity-free Padé Rational activation (GR-KAN / KAT):
 *   F(x) = (a0 + a1*x + a2*x^2 + a3*x^3) / (1 + sqrt((b1*x + b2*x^2)^2 + 1e-4))
 */
static inline float pade_fwd_(float x, const float *c) {
    float x2 = x * x;
    float x3 = x2 * x;
    float P = c[0] + c[1] * x + c[2] * x2 + c[3] * x3;
    float q = c[4] * x + c[5] * x2;
    float D = 1.0f + sqrtf(q * q + 1e-4f);
    return P / D;
}

static inline float pade_bwd_(float x, float dy, const float *c, float *dc) {
    float x2 = x * x;
    float x3 = x2 * x;
    float P = c[0] + c[1] * x + c[2] * x2 + c[3] * x3;
    float q = c[4] * x + c[5] * x2;
    float r = sqrtf(q * q + 1e-4f);
    float D = 1.0f + r;
    float inv_D = 1.0f / D;
    float y = P * inv_D;
    float dP = dy * inv_D;
    float dD = -dy * y * inv_D;
    float dq = dD * (q / r);
    dc[0] += dP;
    dc[1] += dP * x;
    dc[2] += dP * x2;
    dc[3] += dP * x3;
    dc[4] += dq * x;
    dc[5] += dq * x2;
    return dP * (c[1] + 2.0f * c[2] * x + 3.0f * c[3] * x2) + dq * (c[4] + 2.0f * c[5] * x);
}

static inline float pade_gla_phi_fwd_(float x, const float *c) {
    float f = pade_fwd_(x, c);
    return f * f + 1e-3f;
}

static inline float pade_gla_phi_bwd_(float x, float d_phi, const float *c, float *dc) {
    float f = pade_fwd_(x, c);
    return pade_bwd_(x, 2.0f * f * d_phi, c, dc);
}

/* Context-Controlled Dynamic-Pole Padé: q = b1*x + b2*x^2 + g(context) */
static inline float dyn_pade_fwd_(float x, float g, const float *c) {
    float x2 = x * x, x3 = x2 * x;
    float P = c[0] + c[1] * x + c[2] * x2 + c[3] * x3;
    float q = c[4] * x + c[5] * x2 + g;
    return P / (1.0f + sqrtf(q * q + 1e-4f));
}

static inline float dyn_pade_bwd_(float x, float g, float dy, const float *c, float *dc, float *dg_out) {
    float x2 = x * x, x3 = x2 * x;
    float P = c[0] + c[1] * x + c[2] * x2 + c[3] * x3;
    float q = c[4] * x + c[5] * x2 + g;
    float r = sqrtf(q * q + 1e-4f);
    float D = 1.0f + r;
    float inv_D = 1.0f / D;
    float y = P * inv_D;
    float dP = dy * inv_D;
    float dD = -dy * y * inv_D;
    float dq = dD * (q / r);
    dc[0] += dP; dc[1] += dP * x; dc[2] += dP * x2; dc[3] += dP * x3;
    dc[4] += dq * x; dc[5] += dq * x2;
    *dg_out = dq;
    return dP * (c[1] + 2.0f * c[2] * x + 3.0f * c[3] * x2) + dq * (c[4] + 2.0f * c[5] * x);
}

/* Delta-Rule feature map selector (gla_delta==3 -> full signed sphere S^(HD-1), else positive orthant) */
static inline float delta_feat_fwd_(float x, int gla_delta, const float *gk_h) {
    if (gla_delta == 3) return gk_h ? pade_fwd_(x, gk_h) : silu_(x);
    return gk_h ? pade_gla_phi_fwd_(x, gk_h) : phi_(x);
}

static inline float delta_feat_bwd_(float x, float dy, int gla_delta, const float *gk_h, float *dgk_h) {
    if (gla_delta == 3) return gk_h ? pade_bwd_(x, dy, gk_h, dgk_h) : (dy * silu_g_(x));
    return gk_h ? pade_gla_phi_bwd_(x, dy, gk_h, dgk_h) : (dy * phi_g_(x));
}

static inline int is_fwht_mode_(int kan_mode) {
    return (kan_mode == HYDRA_KAN_FWHT_RELU2) || (kan_mode == HYDRA_KAN_FWHT_PADE) ||
           (kan_mode == HYDRA_KAN_FWHT2_PADE) || (kan_mode == HYDRA_KAN_SOLR_PADE) ||
           (kan_mode == HYDRA_KAN_DYN_PADE);
}

static inline int has_pade_experts_(int kan_mode) {
    return (kan_mode == HYDRA_KAN_GR_PADE) || (kan_mode == HYDRA_KAN_FWHT_PADE) ||
           (kan_mode == HYDRA_KAN_FWHT2_PADE) || (kan_mode == HYDRA_KAN_SOLR_PADE) ||
           (kan_mode == HYDRA_KAN_DYN_PADE);
}

static inline size_t moe_pre_dim_(HydraConfig c) {
    if (c.kan_mode == HYDRA_KAN_SOLR_PADE) return (size_t)c.d_model + (size_t)c.exp_h;
    if (is_fwht_mode_(c.kan_mode))         return (size_t)c.d_model;
    return (size_t)c.exp_h;
}

/* Normalized Fast Walsh-Hadamard Transform (H = H^T = H^{-1}, 0 weight bytes, O(n log n)) */
static inline void fwht_inplace(float *v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < n; i += step) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    float inv_sq = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; i++) v[i] *= inv_sq;
}

static inline void cheby3_encode_vec(const float *xm, float *dst, int D) {
    for (int d = 0; d < D; d++) {
        float u = softsign_(xm[d]);
        float u2 = u * u;
        dst[d]         = u;
        dst[D + d]     = 2.0f * u2 - 1.0f;
        dst[2 * D + d] = (4.0f * u2 - 3.0f) * u;
    }
}

static inline void cheby3_bwd_add(const float *xm, const float *dB, float *dxm, int D) {
    for (int d = 0; d < D; d++) {
        float x = xm[d];
        float u = softsign_(x);
        float du = dB[d] + dB[D + d] * (4.0f * u) + dB[2 * D + d] * (12.0f * u * u - 3.0f);
        dxm[d] += du * softsign_g_(x);
    }
}

static uint32_t lcg_u32(uint32_t *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

static float rand_unif(uint32_t *s) {
    return ((float)(lcg_u32(s) >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
}

/* ---- Apple AMX BLAS Helpers ----
 * Y[M, N] = X[M, K] * W[N, K]^T   (row-major, optional accumulate beta)
 */
static inline void matmul_nt(
    int M, int N, int K,
    const float *X, const float *W, float *Y, float beta
) {
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        M, N, K, 1.0f, X, K, W, K, beta, Y, N
    );
}

/* dX[M, K] += dY[M, N] * W[N, K] */
static inline void matmul_nn(
    int M, int K, int N,
    const float *dY, const float *W, float *dX, float beta
) {
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        M, K, N, 1.0f, dY, N, W, K, beta, dX, K
    );
}

/* dW[N, K] += dY[M, N]^T * X[M, K] */
static inline void matmul_tn(
    int N, int K, int M,
    const float *dY, const float *X, float *dW, float beta
) {
    cblas_sgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        N, K, M, 1.0f, dY, N, X, K, beta, dW, K
    );
}

/* ---- ARM64 NEON dot products for ultra-fast batch=1 CPU decode ---- */
static inline float dot_f32_neon(const float *a, const float *b, int n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static inline float dot_i8_f32_neon(const int8_t *q, float scale, const float *x, int n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int8x8_t q8 = vld1_s8(q + i);
        int16x8_t q16 = vmovl_s8(q8);
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, f1, vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; i++) sum += (float)q[i] * x[i];
    return sum * scale;
}

/* Group-32 Symmetric INT4 dot product via ARM64 NEON (2 signed nibbles/byte + vld2q_f32!) */
static inline float dot_i4_f32_neon(const uint8_t *q4, const _Float16 *scales, const float *x, int n) {
    float total = 0.0f;
    int g = 0;
    for (int i = 0; i + 32 <= n; i += 32, g++) {
        int8x16_t packed = vreinterpretq_s8_u8(vld1q_u8(q4 + (i >> 1)));
        /* Low nibble = even indices (0,2,4..30); High nibble = odd indices (1,3,5..31) */
        int8x16_t lo8 = vshrq_n_s8(vshlq_n_s8(packed, 4), 4);
        int8x16_t hi8 = vshrq_n_s8(packed, 4);

        int16x8_t lo16_0 = vmovl_s8(vget_low_s8(lo8));
        int16x8_t lo16_1 = vmovl_s8(vget_high_s8(lo8));
        int16x8_t hi16_0 = vmovl_s8(vget_low_s8(hi8));
        int16x8_t hi16_1 = vmovl_s8(vget_high_s8(hi8));

        float32x4x2_t x0 = vld2q_f32(x + i + 0);
        float32x4x2_t x1 = vld2q_f32(x + i + 8);
        float32x4x2_t x2 = vld2q_f32(x + i + 16);
        float32x4x2_t x3 = vld2q_f32(x + i + 24);

        float32x4_t acc0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16_0))),  x0.val[0]);
        float32x4_t acc1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16_0))),  x0.val[1]);
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16_0))), x1.val[0]);
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16_0))), x1.val[1]);
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16_1))),  x2.val[0]);
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16_1))),  x2.val[1]);
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16_1))), x3.val[0]);
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16_1))), x3.val[1]);

        total += vaddvq_f32(vaddq_f32(acc0, acc1)) * (float)scales[g];
    }
    return total;
}

/* ---- RoPE (theta = 10000.0) for Hybrid 1-in-N Global Attention layers ---- */
static void apply_rope_vec(float *vec, int pos, int H, int HD, float dir) {
    int half = HD / 2;
    float cos_t[32], sin_t[32];
    for (int i = 0; i < half; i++) {
        float freq = powf(10000.0f, -2.0f * (float)i / (float)HD);
        float ang = (float)pos * freq;
        cos_t[i] = cosf(ang);
        sin_t[i] = dir * sinf(ang);
    }
    for (int h = 0; h < H; h++) {
        float *vh = vec + h * HD;
        for (int i = 0; i < half; i++) {
            float x0 = vh[2 * i];
            float x1 = vh[2 * i + 1];
            float c = cos_t[i], s = sin_t[i];
            vh[2 * i]     = x0 * c - x1 * s;
            vh[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

static void apply_rope_seq(float *X, int T, int H, int HD, float dir) {
    int D = H * HD;
    for (int t = 0; t < T; t++) apply_rope_vec(X + (size_t)t * D, t, H, HD, dir);
}

static void rmsnorm_fwd_seq(const float *x, const float *g, float *y, float *inv, int T, int D) {
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * D;
        float *yt = y + (size_t)t * D;
        float ss = dot_f32_neon(xt, xt, D);
        float iv = 1.0f / sqrtf(ss / (float)D + 1e-5f);
        if (inv) inv[t] = iv;
        for (int d = 0; d < D; d++) yt[d] = xt[d] * iv * g[d];
    }
}

static void rmsnorm_bwd_seq(
    const float *x, const float *g, const float *inv,
    const float *dy, float *dx, float *dg, int T, int D
) {
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * D;
        const float *dyt = dy + (size_t)t * D;
        float *dxt = dx + (size_t)t * D;
        float iv = inv[t];
        float dot_xg = 0.0f;
        for (int d = 0; d < D; d++) {
            dg[d] += dyt[d] * xt[d] * iv;
            dot_xg += dyt[d] * g[d] * xt[d];
        }
        float c = (iv * iv * iv) * dot_xg / (float)D;
        for (int d = 0; d < D; d++) dxt[d] += dyt[d] * g[d] * iv - xt[d] * c;
    }
}

/* ---- Layout & Creation ---- */
HydraConfig hydra_default_config(void) {
    HydraConfig c;
    c.vocab_size = 256;
    c.seq_len    = 256;
    c.n_layers   = 4;
    c.d_model    = 256;
    c.n_heads    = 8;  /* head_dim = 32 -> S_t = 32 KB/layer O(1) */
    c.n_experts  = 16;
    c.exp_h      = 64; /* Top-2 active = 128 hidden */
    c.gpu_h      = 512;
    c.n_prelude  = 0;
    c.n_core     = 4;
    c.n_loops    = 1;
    c.n_coda     = 0;
    c.attn_every       = 0;
    c.kan_mode         = HYDRA_KAN_NONE;
    c.gla_kan          = 0;
    c.kan_diverse_init = 0;
    c.gla_multiscale   = 0;
    c.no_pos_emb        = 0;
    c.gla_delta         = 0;
    c.implicit_pade_res = 0;
    return c;
}

HydraConfig hydra_kan_config(int kan_mode) {
    HydraConfig c = hydra_default_config();
    c.kan_mode = kan_mode;
    /* Keep parameter count strictly matched at 4.42M:
     * ChebyKAN deg-3 has 3*D inputs to ew1 -> EH=32 matches 32*(3D+D) == 64*(D+D) bit-for-bit! */
    if (kan_mode == HYDRA_KAN_CHEBY3) c.exp_h = 32;
    return c;
}

HydraConfig hydra_looped_config(int n_prelude, int n_core, int n_loops, int n_coda) {
    HydraConfig c = hydra_default_config();
    c.n_prelude = n_prelude;
    c.n_core    = n_core;
    c.n_loops   = n_loops > 0 ? n_loops : 1;
    c.n_coda    = n_coda;
    c.n_layers  = n_prelude + n_core + n_coda;
    return c;
}

HydraConfig hydra_hybrid_config(int n_layers, int attn_every) {
    HydraConfig c = hydra_default_config();
    c.n_layers   = n_layers;
    c.n_prelude  = 0;
    c.n_core     = n_layers;
    c.n_loops    = 1;
    c.n_coda     = 0;
    c.attn_every = attn_every;
    return c;
}

int hydra_is_attn_step(HydraConfig cfg, int step) {
    return (cfg.attn_every > 0) && (((step + 1) % cfg.attn_every) == 0);
}

static HydraConfig normalize_loop_cfg(HydraConfig c) {
    if (c.n_loops <= 0 || (c.n_prelude + c.n_core + c.n_coda) != c.n_layers) {
        c.n_prelude = 0;
        c.n_core    = c.n_layers;
        c.n_loops   = 1;
        c.n_coda    = 0;
    }
    return c;
}

int hydra_effective_layers(HydraConfig cfg) {
    cfg = normalize_loop_cfg(cfg);
    return cfg.n_prelude + cfg.n_core * cfg.n_loops + cfg.n_coda;
}

static inline int exec_layer_idx(HydraConfig c, int step) {
    if (step < c.n_prelude) return step;
    int core_steps = c.n_core * c.n_loops;
    if (step < c.n_prelude + core_steps) {
        return c.n_prelude + ((step - c.n_prelude) % c.n_core);
    }
    return c.n_prelude + c.n_core + (step - c.n_prelude - core_steps);
}

/* Returns loop pass k >= 1 if `step` is the start of core pass k (needs Inkling Cross-Pass Gate), else 0 */
static inline int loop_entry_pass(HydraConfig c, int step) {
    if (c.n_loops <= 1 || c.n_core <= 0) return 0;
    int rel = step - c.n_prelude;
    if (rel <= 0 || rel >= c.n_core * c.n_loops) return 0;
    if ((rel % c.n_core) != 0) return 0;
    return rel / c.n_core;
}

static HydraLayerLayout compute_layer_layout(HydraConfig c) {
    HydraLayerLayout l;
    size_t D = (size_t)c.d_model;
    size_t DD = D * D;
    size_t E = (size_t)c.n_experts;
    size_t EH = (size_t)c.exp_h;
    size_t GH = (size_t)c.gpu_h;
    size_t IN_E = (c.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * D) : D;
    size_t off = 0;
    l.ln1    = off; off += D;
    l.conv   = off; off += HYDRA_N_TAPS * D;
    l.wq     = off; off += DD;
    l.wk     = off; off += DD;
    l.wv     = off; off += DD;
    l.wo      = off; off += DD;
    l.decay   = off; off += (size_t)c.n_heads;
    l.gla_kan = off; off += c.gla_kan ? ((size_t)c.n_heads * HYDRA_PADE_COEFFS) : 0;
    l.w_beta  = off; off += c.gla_delta ? ((size_t)c.n_heads * D) : 0;
    l.b_beta  = off; off += c.gla_delta ? (size_t)c.n_heads : 0;
    l.ln2     = off; off += D;
    l.router = off; off += E * D;
    l.fwht_d = off;
    if (c.kan_mode == HYDRA_KAN_SOLR_PADE) {
        /* Structured Orthogonal (3*D diagonals in fwht_d) + Low-Rank-r (U_e[r,D] in ew1, V_e[D,r] in ew2) */
        off += E * 3 * D;
        l.ew1 = off; off += E * EH * D;
        l.ew2 = off; off += E * D * EH;
    } else if (c.kan_mode == HYDRA_KAN_DYN_PADE) {
        /* Zero dense matrices: 2-stage Butterfly FWHT + Dynamic-Pole diagonal (6 diagonals: s1,s4,s2,s5,s3,s_g) */
        l.ew1 = off; off += E * 6 * D;
        l.ew2 = off;
    } else if (c.kan_mode == HYDRA_KAN_FWHT2_PADE) {
        /* Zero dense matrices: 2-stage Butterfly FWHT (5 diagonals s1,s4,s2,s5,s3) */
        l.ew1 = off; off += E * 5 * D;
        l.ew2 = off;
    } else if (c.kan_mode == HYDRA_KAN_FWHT_RELU2 || c.kan_mode == HYDRA_KAN_FWHT_PADE) {
        /* Zero dense matrices: 1-stage FWHT-ODO (3 diagonals s1,s2,s3) */
        l.ew1 = off; off += E * 3 * D;
        l.ew2 = off; /* 0 floats */
    } else {
        l.ew1 = off; off += E * EH * IN_E;
        l.ew2 = off; off += E * D * EH;
    }
    l.kan     = off; off += has_pade_experts_(c.kan_mode) ? (E * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : 0;
    l.gw1     = off; off += GH * D;
    l.gw2     = off; off += D * GH;
    l.imp_res = off; off += c.implicit_pade_res ? D : 0;
    l.total   = off;
    return l;
}

HydraModel *hydra_model_create(HydraConfig cfg, uint32_t seed) {
    cfg = normalize_loop_cfg(cfg);
    HydraModel *m = (HydraModel *)calloc(1, sizeof(HydraModel));
    m->cfg = cfg;
    m->layer_lay = compute_layer_layout(cfg);

    size_t V = (size_t)cfg.vocab_size;
    size_t T = (size_t)cfg.seq_len;
    size_t D = (size_t)cfg.d_model;
    size_t L = (size_t)cfg.n_layers;
    size_t n_gates = (size_t)(cfg.n_loops > 1 ? (cfg.n_loops - 1) : 0);

    size_t off = 0;
    m->off_tok_emb    = off; off += V * D;
    m->off_pos_emb    = off; off += T * D;
    m->off_layers     = off; off += L * m->layer_lay.total;
    m->off_loop_gates = off; off += n_gates * D;
    m->off_lnf        = off; off += D;
    m->off_head       = off; off += V * D;
    m->total_params   = off;

    m->w = (float *)calloc(off, sizeof(float));

    uint32_t st = seed;
    for (size_t i = 0; i < V * D; i++) m->w[m->off_tok_emb + i] = rand_unif(&st) * 0.04f;
    for (size_t i = 0; i < T * D; i++) m->w[m->off_pos_emb + i] = rand_unif(&st) * 0.02f;

    int n_exec = hydra_effective_layers(cfg);
    float s_d = 1.0f / sqrtf((float)D);
    float s_res = 1.0f / sqrtf((float)(2 * n_exec));
    HydraLayerLayout ly = m->layer_lay;
    for (int l = 0; l < cfg.n_layers; l++) {
        float *lw = m->w + m->off_layers + (size_t)l * ly.total;
        for (int d = 0; d < cfg.d_model; d++) {
            lw[ly.ln1 + d] = 1.0f;
            lw[ly.ln2 + d] = 1.0f;
        }
        for (int k = 0; k < HYDRA_N_TAPS; k++) {
            float sc = 0.30f / sqrtf((float)(k + 1));
            for (int d = 0; d < cfg.d_model; d++) {
                lw[ly.conv + (size_t)k * D + d] = rand_unif(&st) * sc;
            }
        }
        for (size_t i = 0; i < 4 * D * D; i++) lw[ly.wq + i] = rand_unif(&st) * s_d * 0.6f;
        for (size_t i = 0; i < D * D; i++) lw[ly.wo + i] *= s_res;

        /* Multi-scale decay logits: default [0.50..0.97] or log-spaced half-lives [2..32768] */
        for (int h = 0; h < cfg.n_heads; h++) {
            float frac = cfg.n_heads > 1 ? ((float)h / (float)(cfg.n_heads - 1)) : 0.5f;
            if (cfg.gla_multiscale) {
                double hl = 2.0 * pow(16384.0, (double)frac);
                double alpha = pow(2.0, -1.0 / hl);
                lw[ly.decay + h] = (float)log(alpha / (1.0 - alpha));
            } else {
                lw[ly.decay + h] = frac * 3.5f;
            }
        }
        if (cfg.gla_kan) {
            /* Signed odd Padé for Full-Sphere Householder (gla_delta==3), else positive Padé matching ELU+1 */
            static const float PADE_GLA_POS_INIT[6]    = { 1.0f, 0.50f, 0.10f, 0.02f, 0.0f, 0.10f };
            static const float PADE_GLA_SIGNED_INIT[6] = { 0.0f, 1.00f, 0.00f, 0.08f, 0.0f, 0.10f };
            const float *src_g = (cfg.gla_delta == 3) ? PADE_GLA_SIGNED_INIT : PADE_GLA_POS_INIT;
            for (int h = 0; h < cfg.n_heads; h++) {
                memcpy(lw + ly.gla_kan + (size_t)h * HYDRA_PADE_COEFFS, src_g, HYDRA_PADE_COEFFS * sizeof(float));
            }
        }
        if (cfg.gla_delta) {
            for (size_t i = 0; i < (size_t)cfg.n_heads * D; i++) lw[ly.w_beta + i] = rand_unif(&st) * s_d * 0.25f;
            float b0 = (cfg.gla_delta >= 2) ? -0.5f : -1.0f; /* Householder: 2*sigm(-0.5)~0.75; Pos: sigm(-1)~0.27 */
            for (int h = 0; h < cfg.n_heads; h++) lw[ly.b_beta + h] = b0;
        }
        size_t IN_E = (cfg.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * D) : D;
        float s_e1 = 1.0f / sqrtf((float)IN_E);
        for (size_t i = 0; i < (size_t)cfg.n_experts * D; i++) lw[ly.router + i] = rand_unif(&st) * s_d * 0.4f;
        if (cfg.kan_mode == HYDRA_KAN_SOLR_PADE) {
            /* Isometric FWHT-ODO diagonals in fwht_d + Low-Rank-r U_e/V_e in ew1/ew2 */
            for (int e = 0; e < cfg.n_experts; e++) {
                float *s1 = lw + ly.fwht_d + (size_t)e * 3 * D;
                float *s2 = s1 + D;
                float *s3 = s2 + D;
                for (size_t d = 0; d < D; d++) {
                    float u1 = rand_unif(&st), u2 = rand_unif(&st);
                    s1[d] = (u1 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u1));
                    s2[d] = (u2 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u2));
                    s3[d] = rand_unif(&st) * 0.25f * s_res;
                }
            }
            for (size_t i = 0; i < (size_t)cfg.n_experts * cfg.exp_h * D; i++) lw[ly.ew1 + i] = rand_unif(&st) * s_d;
            float s_e2 = (1.0f / sqrtf((float)(cfg.exp_h * 4))) * s_res;
            for (size_t i = 0; i < (size_t)cfg.n_experts * D * cfg.exp_h; i++) lw[ly.ew2 + i] = rand_unif(&st) * s_e2;
        } else if (cfg.kan_mode == HYDRA_KAN_DYN_PADE) {
            /* 2-stage Butterfly FWHT + Dynamic-Pole diagonal s_g (6 diagonals: s1,s4,s2,s5,s3,s_g) */
            for (int e = 0; e < cfg.n_experts; e++) {
                float *base_d = lw + ly.ew1 + (size_t)e * 6 * D;
                float *s1 = base_d, *s4 = base_d + D, *s2 = base_d + 2 * D, *s5 = base_d + 3 * D, *s3 = base_d + 4 * D, *sg = base_d + 5 * D;
                for (size_t d = 0; d < D; d++) {
                    float u1 = rand_unif(&st), u4 = rand_unif(&st), u2 = rand_unif(&st), u5 = rand_unif(&st);
                    s1[d] = (u1 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u1));
                    s4[d] = (u4 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u4));
                    s2[d] = (u2 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u2));
                    s5[d] = (u5 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u5));
                    s3[d] = rand_unif(&st) * 0.35f * s_res;
                    sg[d] = rand_unif(&st) * 0.25f; /* gentle initial dynamic pole shift */
                }
            }
        } else if (cfg.kan_mode == HYDRA_KAN_FWHT2_PADE) {
            /* 2-stage Butterfly FWHT: s1, s4, s2, s5 Rademacher +/-1 isometric + residual-scaled s3 */
            for (int e = 0; e < cfg.n_experts; e++) {
                float *base_d = lw + ly.ew1 + (size_t)e * 5 * D;
                float *s1 = base_d, *s4 = base_d + D, *s2 = base_d + 2 * D, *s5 = base_d + 3 * D, *s3 = base_d + 4 * D;
                for (size_t d = 0; d < D; d++) {
                    float u1 = rand_unif(&st), u4 = rand_unif(&st), u2 = rand_unif(&st), u5 = rand_unif(&st);
                    s1[d] = (u1 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u1));
                    s4[d] = (u4 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u4));
                    s2[d] = (u2 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u2));
                    s5[d] = (u5 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u5));
                    s3[d] = rand_unif(&st) * 0.35f * s_res;
                }
            }
        } else if (cfg.kan_mode == HYDRA_KAN_FWHT_RELU2 || cfg.kan_mode == HYDRA_KAN_FWHT_PADE) {
            /* Rademacher +/-1 isometric diagonals s1, s2 (exact singular values = 1.0!) + residual-scaled s3 */
            for (int e = 0; e < cfg.n_experts; e++) {
                float *s1 = lw + ly.ew1 + (size_t)e * 3 * D;
                float *s2 = s1 + D;
                float *s3 = s2 + D;
                for (size_t d = 0; d < D; d++) {
                    float u1 = rand_unif(&st);
                    float u2 = rand_unif(&st);
                    s1[d] = (u1 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u1));
                    s2[d] = (u2 >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.2f * fabsf(u2));
                    s3[d] = rand_unif(&st) * 0.35f * s_res;
                }
            }
        } else {
            for (size_t i = 0; i < (size_t)cfg.n_experts * cfg.exp_h * IN_E; i++) lw[ly.ew1 + i] = rand_unif(&st) * s_e1;
            float s_e2 = (1.0f / sqrtf((float)(cfg.exp_h * 4))) * s_res;
            for (size_t i = 0; i < (size_t)cfg.n_experts * D * cfg.exp_h; i++) lw[ly.ew2 + i] = rand_unif(&st) * s_e2;
        }
        if (has_pade_experts_(cfg.kan_mode)) {
            static const float PADE_INIT[6] = { 0.0f, 0.50f, 0.35f, 0.08f, 0.0f, 0.12f };
            static const float PADE_ARCH[4][6] = {
                { 0.00f, 0.50f, 0.45f, 0.14f, -0.05f, 0.05f }, /* Arch 0: Super-quadratic amplifier */
                { 0.00f, 0.50f, 0.35f, 0.08f,  0.00f, 0.12f }, /* Arch 1: Sharp one-sided SiLU/ReLU detector */
                { 0.00f, 0.25f, 0.45f, 0.02f,  0.00f, 0.16f }, /* Arch 2: Even U-shaped |x|-like detector */
                { 0.00f, 0.85f, 0.05f, 0.02f,  0.00f, 0.25f }  /* Arch 3: Soft saturating odd compressor */
            };
            for (int e = 0; e < cfg.n_experts; e++) {
                const float *src_c = cfg.kan_diverse_init ? PADE_ARCH[e & 3] : PADE_INIT;
                for (int g = 0; g < HYDRA_KAN_GROUPS; g++) {
                    memcpy(lw + ly.kan + ((size_t)e * HYDRA_KAN_GROUPS + (size_t)g) * HYDRA_PADE_COEFFS,
                           src_c, HYDRA_PADE_COEFFS * sizeof(float));
                }
            }
        }

        if (cfg.gpu_h > 0) {
            for (size_t i = 0; i < (size_t)cfg.gpu_h * D; i++) lw[ly.gw1 + i] = rand_unif(&st) * s_d;
            float s_g2 = (1.0f / sqrtf((float)(cfg.gpu_h * 4))) * s_res;
            for (size_t i = 0; i < D * (size_t)cfg.gpu_h; i++) lw[ly.gw2 + i] = rand_unif(&st) * s_g2;
        }
        if (cfg.implicit_pade_res) {
            for (size_t d = 0; d < D; d++) lw[ly.imp_res + d] = -2.0f; /* c_d = 0.25 * sigm(-2) ~ 0.030 */
        }
    }

    /* Inkling-style cross-pass prelude gate logits initialized to +1.0 (sigm ~ 0.73) */
    for (size_t i = 0; i < n_gates * D; i++) m->w[m->off_loop_gates + i] = 1.0f;

    for (size_t d = 0; d < D; d++) m->w[m->off_lnf + d] = 1.0f;
    for (size_t i = 0; i < V * D; i++) m->w[m->off_head + i] = rand_unif(&st) * 0.04f;
    return m;
}

static void free_int8_experts(HydraInt8Experts *q) {
    if (!q) return;
    free(q->ew1_q); free(q->ew1_s);
    free(q->ew2_q); free(q->ew2_s);
    free(q);
}

static void free_int4_experts(HydraInt4Experts *q) {
    if (!q) return;
    free(q->ew1_q4); free(q->ew1_s);
    free(q->ew2_q4); free(q->ew2_s);
    free(q);
}

void hydra_model_free(HydraModel *m) {
    if (!m) return;
    free_int8_experts(m->q8);
    free_int4_experts(m->q4);
    free(m->w);
    free(m);
}

int hydra_model_save(const HydraModel *m, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    uint32_t magic = HYDRA_MAGIC;
    uint32_t ver = 4;
    fwrite(&magic, sizeof(uint32_t), 1, fp);
    fwrite(&ver, sizeof(uint32_t), 1, fp);
    fwrite(&m->cfg, sizeof(HydraConfig), 1, fp);
    size_t written = fwrite(m->w, sizeof(float), m->total_params, fp);
    fclose(fp);
    return written == m->total_params;
}

HydraModel *hydra_model_load(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    uint32_t magic = 0, ver = 0;
    HydraConfig cfg;
    if (fread(&magic, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&ver, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&cfg, sizeof(HydraConfig), 1, fp) != 1 ||
        magic != HYDRA_MAGIC || ver != 4) {
        fclose(fp);
        return NULL;
    }
    HydraModel *m = hydra_model_create(cfg, 1u);
    if (fread(m->w, sizeof(float), m->total_params, fp) != m->total_params) {
        hydra_model_free(m);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    return m;
}

/* ---- INT8 Symmetric Per-Row Quantizer for CPU L2-Resident Micro-Experts ---- */
static void quantize_rows_i8(const float *src, int8_t *dst_q, float *dst_s, size_t n_rows, size_t cols) {
    for (size_t r = 0; r < n_rows; r++) {
        const float *row = src + r * cols;
        int8_t *qrow = dst_q + r * cols;
        float amax = 0.0f;
        for (size_t c = 0; c < cols; c++) {
            float a = fabsf(row[c]);
            if (a > amax) amax = a;
        }
        float scale = amax > 1e-8f ? (amax / 127.0f) : 1.0f;
        float inv_s = 1.0f / scale;
        dst_s[r] = scale;
        for (size_t c = 0; c < cols; c++) {
            int q = (int)lrintf(row[c] * inv_s);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qrow[c] = (int8_t)q;
        }
    }
}

void hydra_model_quantize_experts_int8(HydraModel *m) {
    free_int8_experts(m->q8);
    HydraInt8Experts *q = (HydraInt8Experts *)calloc(1, sizeof(HydraInt8Experts));
    size_t L  = (size_t)m->cfg.n_layers;
    size_t E  = (size_t)m->cfg.n_experts;
    size_t EH = (size_t)m->cfg.exp_h;
    size_t D  = (size_t)m->cfg.d_model;
    size_t IN_E = (m->cfg.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * D) : D;

    size_t n1_rows = L * E * EH;
    size_t n2_rows = L * E * D;
    q->ew1_q = (int8_t *)malloc(n1_rows * IN_E);
    q->ew1_s = (float  *)malloc(n1_rows * sizeof(float));
    q->ew2_q = (int8_t *)malloc(n2_rows * EH);
    q->ew2_s = (float  *)malloc(n2_rows * sizeof(float));
    q->total_bytes = n1_rows * IN_E + n1_rows * sizeof(float) + n2_rows * EH + n2_rows * sizeof(float);

    HydraLayerLayout ly = m->layer_lay;
    for (size_t l = 0; l < L; l++) {
        const float *lw = m->w + m->off_layers + l * ly.total;
        quantize_rows_i8(lw + ly.ew1, q->ew1_q + l * E * EH * IN_E, q->ew1_s + l * E * EH, E * EH, IN_E);
        quantize_rows_i8(lw + ly.ew2, q->ew2_q + l * E * D * EH, q->ew2_s + l * E * D, E * D, EH);
    }
    m->q8 = q;
}

/* ---- Group-32 Symmetric INT4 Quantizer (7.1x compression for Apple Silicon L2 Cache!) ---- */
static void quantize_rows_i4(const float *src, uint8_t *dst_q4, _Float16 *dst_s, size_t n_rows, size_t cols) {
    size_t n_groups = cols / HYDRA_Q4_GROUP;
    for (size_t r = 0; r < n_rows; r++) {
        const float *row = src + r * cols;
        uint8_t *qrow = dst_q4 + r * (cols / 2);
        _Float16 *srow = dst_s + r * n_groups;
        for (size_t g = 0; g < n_groups; g++) {
            const float *grp = row + g * HYDRA_Q4_GROUP;
            float amax = 0.0f;
            for (size_t c = 0; c < HYDRA_Q4_GROUP; c++) {
                float a = fabsf(grp[c]);
                if (a > amax) amax = a;
            }
            float scale = amax > 1e-8f ? (amax / 7.0f) : 1.0f;
            _Float16 s16 = (_Float16)scale;
            float s_eff = (float)s16;
            float inv_s = s_eff > 1e-8f ? (1.0f / s_eff) : 0.0f;
            srow[g] = s16;
            for (size_t c = 0; c < HYDRA_Q4_GROUP; c += 2) {
                int q0 = (int)lrintf(grp[c]     * inv_s);
                int q1 = (int)lrintf(grp[c + 1] * inv_s);
                if (q0 > 7) q0 = 7;
                if (q0 < -7) q0 = -7;
                if (q1 > 7) q1 = 7;
                if (q1 < -7) q1 = -7;
                qrow[(g * HYDRA_Q4_GROUP + c) >> 1] =
                    (uint8_t)(((uint8_t)(q1 & 0x0F) << 4) | (uint8_t)(q0 & 0x0F));
            }
        }
    }
}

void hydra_model_quantize_experts_int4(HydraModel *m) {
    free_int4_experts(m->q4);
    HydraInt4Experts *q = (HydraInt4Experts *)calloc(1, sizeof(HydraInt4Experts));
    size_t L  = (size_t)m->cfg.n_layers;
    size_t E  = (size_t)m->cfg.n_experts;
    size_t EH = (size_t)m->cfg.exp_h;
    size_t D  = (size_t)m->cfg.d_model;
    size_t IN_E = (m->cfg.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * D) : D;

    size_t n1_rows = L * E * EH;
    size_t n2_rows = L * E * D;
    size_t g1 = IN_E / HYDRA_Q4_GROUP;
    size_t g2 = EH / HYDRA_Q4_GROUP;

    q->ew1_q4 = (uint8_t  *)malloc(n1_rows * (IN_E / 2));
    q->ew1_s  = (_Float16 *)malloc(n1_rows * g1 * sizeof(_Float16));
    q->ew2_q4 = (uint8_t  *)malloc(n2_rows * (EH / 2));
    q->ew2_s  = (_Float16 *)malloc(n2_rows * g2 * sizeof(_Float16));
    q->total_bytes = n1_rows * (IN_E / 2) + n1_rows * g1 * sizeof(_Float16)
                   + n2_rows * (EH / 2) + n2_rows * g2 * sizeof(_Float16);

    HydraLayerLayout ly = m->layer_lay;
    for (size_t l = 0; l < L; l++) {
        const float *lw = m->w + m->off_layers + l * ly.total;
        quantize_rows_i4(lw + ly.ew1,
                         q->ew1_q4 + l * E * EH * (IN_E / 2),
                         q->ew1_s  + l * E * EH * g1, E * EH, IN_E);
        quantize_rows_i4(lw + ly.ew2,
                         q->ew2_q4 + l * E * D * (EH / 2),
                         q->ew2_s  + l * E * D * g2, E * D, EH);
    }
    m->q4 = q;
}

/* ---- Activations Allocation ---- */
HydraActs *hydra_acts_create(HydraConfig cfg) {
    cfg = normalize_loop_cfg(cfg);
    HydraActs *a = (HydraActs *)calloc(1, sizeof(HydraActs));
    a->cfg = cfg;
    size_t NE = (size_t)hydra_effective_layers(cfg);
    size_t NG = (size_t)(cfg.n_loops > 1 ? (cfg.n_loops - 1) : 1);
    size_t T  = (size_t)cfg.seq_len;
    size_t D  = (size_t)cfg.d_model;
    size_t H  = (size_t)cfg.n_heads;
    size_t HD = D / H;
    size_t GH = (size_t)cfg.gpu_h;
    size_t V  = (size_t)cfg.vocab_size;

    a->x_in      = (float *)calloc((NE + 1) * T * D, sizeof(float));
    a->xn1       = (float *)calloc(NE * T * D, sizeof(float));
    a->inv1      = (float *)calloc(NE * T, sizeof(float));
    a->cpre      = (float *)calloc(NE * T * D, sizeof(float));
    a->xc        = (float *)calloc(NE * T * D, sizeof(float));
    a->Q         = (float *)calloc(NE * T * D, sizeof(float));
    a->K         = (float *)calloc(NE * T * D, sizeof(float));
    a->V         = (float *)calloc(NE * T * D, sizeof(float));
    size_t n_chunks = (T + HYDRA_GLA_CHUNK - 1) / HYDRA_GLA_CHUNK;
    size_t n_attn = 0;
    for (size_t s = 0; s < NE; s++) if (hydra_is_attn_step(cfg, (int)s)) n_attn++;
    a->S_hist    = (float *)calloc(NE * H * n_chunks * HD * HD, sizeof(float));
    a->Z_hist    = (float *)calloc(NE * H * n_chunks * HD, sizeof(float));
    a->D_hist    = (float *)calloc(NE * H * T, sizeof(float));
    a->attn_p    = n_attn ? (float *)calloc(n_attn * H * T * T, sizeof(float)) : NULL;
    a->C         = (float *)calloc(NE * T * D, sizeof(float));
    a->mid       = (float *)calloc(NE * T * D, sizeof(float));
    a->xm        = (float *)calloc(NE * T * D, sizeof(float));
    a->inv2      = (float *)calloc(NE * T, sizeof(float));
    a->top_idx   = (int   *)calloc(NE * T * 2, sizeof(int));
    a->top_w     = (float *)calloc(NE * T * 2, sizeof(float));
    size_t moe_h = moe_pre_dim_(cfg);
    a->moe_pre   = (float *)calloc(NE * T * 2 * moe_h, sizeof(float));
    a->gpu_pre   = GH ? (float *)calloc(NE * T * GH, sizeof(float)) : NULL;
    a->gpu_act   = GH ? (float *)calloc(NE * T * GH, sizeof(float)) : NULL;
    a->res_raw   = cfg.implicit_pade_res ? (float *)calloc(NE * T * D, sizeof(float)) : NULL;
    a->pass_prev = (float *)calloc(NG * T * D, sizeof(float));
    a->lnf_out   = (float *)calloc(T * D, sizeof(float));
    a->lnf_inv   = (float *)calloc(T, sizeof(float));
    a->logits    = (float *)calloc(T * V, sizeof(float));

    /* Scratch buffers for backward pass + d_h_base + optional attn dS + grouped-AMX MoE/ChebyKAN workspaces */
    size_t in_e = (cfg.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * D) : D;
    size_t max_buf = 10 * T * D + T * GH + T * V + T * (size_t)cfg.n_experts + 4 * T * in_e + 4 * T * D + 4 * T * moe_h + T * T;
    a->bwd_tmp = (float *)calloc(max_buf, sizeof(float));
    a->bwd_tmp_floats = max_buf;
    return a;
}

void hydra_acts_free(HydraActs *a) {
    if (!a) return;
    free(a->x_in); free(a->xn1); free(a->inv1); free(a->cpre); free(a->xc);
    free(a->Q); free(a->K); free(a->V); free(a->S_hist); free(a->Z_hist); free(a->D_hist);
    free(a->attn_p);
    free(a->C); free(a->mid); free(a->xm); free(a->inv2);
    free(a->top_idx); free(a->top_w); free(a->moe_pre);
    free(a->gpu_pre); free(a->gpu_act); free(a->res_raw); free(a->pass_prev);
    free(a->lnf_out); free(a->lnf_inv); free(a->logits);
    free(a->bwd_tmp);
    free(a);
}

/* ---- Forward & Exact Analytical Backward (Apple AMX cblas_sgemm accelerated!) ---- */
static double hydra_forward_backward_f64(
    const HydraModel *m,
    HydraActs *a,
    const uint8_t *tokens,
    const float *loss_mask,
    float *grad_out,
    float grad_scale
) {
    const HydraConfig c = normalize_loop_cfg(m->cfg);
    const HydraLayerLayout ly = m->layer_lay;
    const int T = c.seq_len, D = c.d_model, H = c.n_heads, HD = D / H, HD2 = HD * HD;
    const int E = c.n_experts, EH = c.exp_h, GH = c.gpu_h, V = c.vocab_size;
    const int NE = hydra_effective_layers(c);
    const float inv_hd = 1.0f / sqrtf((float)HD);

    /* 1. Token + optional Position Embeddings (skip pos_emb when no_pos_emb==1 for pure streaming) */
    const float *tok_emb = m->w + m->off_tok_emb;
    const float *pos_emb = m->w + m->off_pos_emb;
    for (int t = 0; t < T; t++) {
        int tok = tokens[t] % V;
        const float *te = tok_emb + (size_t)tok * D;
        float *dst = a->x_in + (size_t)t * D;
        if (c.no_pos_emb) {
            memcpy(dst, te, (size_t)D * sizeof(float));
        } else {
            const float *pe = pos_emb + (size_t)t * D;
            for (int d = 0; d < D; d++) dst[d] = te[d] + pe[d];
        }
    }

    float *router_scores = a->bwd_tmp; /* [T, E] temporary during forward */
    int attn_slot[64];
    {
        int ac = 0;
        for (int s = 0; s < NE; s++) attn_slot[s] = hydra_is_attn_step(c, s) ? (ac++) : -1;
    }

    /* 2. Forward through all NE effective layers (HYDRA-UMA v2 + optional 1-in-N Global RoPE Attention!) */
    for (int s = 0; s < NE; s++) {
        int l = exec_layer_idx(c, s);
        float *x_in_mut = a->x_in + (size_t)s * T * D;

        /* Inkling 2 Mini-style Cross-Pass Gated Prelude Injection at start of loop pass k >= 1 */
        int kpass = loop_entry_pass(c, s);
        if (kpass > 0) {
            float *prev_save = a->pass_prev + (size_t)(kpass - 1) * T * D;
            memcpy(prev_save, x_in_mut, (size_t)T * D * sizeof(float));
            const float *h_base = a->x_in + (size_t)c.n_prelude * T * D;
            const float *g_raw  = m->w + m->off_loop_gates + (size_t)(kpass - 1) * D;
            float gv[512];
            for (int d = 0; d < D; d++) gv[d] = sigm_(g_raw[d]);
            for (int t = 0; t < T; t++) {
                float *xt = x_in_mut + (size_t)t * D;
                const float *hb = h_base + (size_t)t * D;
                for (int d = 0; d < D; d++) {
                    float g = gv[d];
                    xt[d] = (1.0f - g) * hb[d] + g * xt[d];
                }
            }
        }

        const float *lw = m->w + m->off_layers + (size_t)l * ly.total;
        const float *x_in = x_in_mut;
        float *x_next = a->x_in + (size_t)(s + 1) * T * D;
        float *xn1    = a->xn1  + (size_t)s * T * D;
        float *inv1   = a->inv1 + (size_t)s * T;
        float *cpre   = a->cpre + (size_t)s * T * D;
        float *xc     = a->xc   + (size_t)s * T * D;
        float *Q      = a->Q    + (size_t)s * T * D;
        float *K      = a->K    + (size_t)s * T * D;
        float *Vbuf   = a->V    + (size_t)s * T * D;
        const int n_chunks = (T + HYDRA_GLA_CHUNK - 1) / HYDRA_GLA_CHUNK;
        float *Sh_l   = a->S_hist + (size_t)s * H * n_chunks * HD2;
        float *Zh_l   = a->Z_hist + (size_t)s * H * n_chunks * HD;
        float *Dh_l   = a->D_hist + (size_t)s * H * T;
        float *Cbuf   = a->C    + (size_t)s * T * D;
        float *mid    = a->mid  + (size_t)s * T * D;
        float *xm     = a->xm   + (size_t)s * T * D;
        float *inv2   = a->inv2 + (size_t)s * T;
        int   *tidx   = a->top_idx + (size_t)s * T * 2;
        float *tw     = a->top_w   + (size_t)s * T * 2;
        const int moe_h = (int)moe_pre_dim_(c);
        float *mpre   = a->moe_pre + (size_t)s * T * 2 * moe_h;
        float *gpre   = GH ? (a->gpu_pre + (size_t)s * T * GH) : NULL;
        float *gact   = GH ? (a->gpu_act + (size_t)s * T * GH) : NULL;

        /* Pre-RMSNorm */
        rmsnorm_fwd_seq(x_in, lw + ly.ln1, xn1, inv1, T, D);

        if (attn_slot[s] >= 0) {
            /* Hybrid 1-in-N Global RoPE Causal Attention (exact retrieval!) */
            matmul_nt(T, D, D, xn1, lw + ly.wq, Q, 0.0f);
            matmul_nt(T, D, D, xn1, lw + ly.wk, K, 0.0f);
            matmul_nt(T, D, D, xn1, lw + ly.wv, Vbuf, 0.0f);
            apply_rope_seq(Q, T, H, HD, +1.0f);
            apply_rope_seq(K, T, H, HD, +1.0f);

            float *P_all = a->attn_p + (size_t)attn_slot[s] * H * T * T;
            for (int h = 0; h < H; h++) {
                int ho = h * HD;
                float *Ph = P_all + (size_t)h * T * T;
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            T, T, HD, inv_hd, Q + ho, D, K + ho, D, 0.0f, Ph, T);
                for (int t = 0; t < T; t++) {
                    float *row = Ph + (size_t)t * T;
                    float mx = -1e30f;
                    for (int j = 0; j <= t; j++) if (row[j] > mx) mx = row[j];
                    float sum = 0.0f;
                    for (int j = 0; j <= t; j++) { row[j] = expf(row[j] - mx); sum += row[j]; }
                    float inv_s = 1.0f / sum;
                    for (int j = 0; j <= t; j++) row[j] *= inv_s;
                    for (int j = t + 1; j < T; j++) row[j] = 0.0f;
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            T, HD, T, 1.0f, Ph, T, Vbuf + ho, D, 0.0f, Cbuf + ho, D);
            }
            memcpy(mid, x_in, (size_t)T * D * sizeof(float));
            matmul_nt(T, D, D, Cbuf, lw + ly.wo, mid, 1.0f);
            memcpy(x_next, mid, (size_t)T * D * sizeof(float));
        } else {
            /* Standard HYDRA-UMA v2: DilConv + Chunkwise-AMX Normalized Multi-Scale GLA */
            const float *cw = lw + ly.conv;
            for (int t = 0; t < T; t++) {
                const float *xnt = xn1 + (size_t)t * D;
                float *cpt = cpre + (size_t)t * D;
                float *xct = xc   + (size_t)t * D;
                for (int d = 0; d < D; d++) {
                    float acc = 0.0f;
                    for (int k = 0; k < HYDRA_N_TAPS; k++) {
                        int p = t - TAPS[k];
                        if (p >= 0) acc += cw[(size_t)k * D + d] * xn1[(size_t)p * D + d];
                    }
                    cpt[d] = acc;
                    xct[d] = xnt[d] + softsign_(acc);
                }
            }

            /* AMX BLAS Q, K, V projections */
            matmul_nt(T, D, D, xc, lw + ly.wq, Q, 0.0f);
            matmul_nt(T, D, D, xc, lw + ly.wk, K, 0.0f);
            matmul_nt(T, D, D, xc, lw + ly.wv, Vbuf, 0.0f);

            /* Chunkwise-AMX O(1) Normalized Multi-Scale GLA OR Gated Delta-Rule (C=32) */
            const float *dec = lw + ly.decay;
            const float *gkan_l = c.gla_kan ? (lw + ly.gla_kan) : NULL;
            if (c.gla_delta) {
                /* Multi-Scale Gated Delta-Rule: gla_delta=1 -> beta in (0,1); >=2 -> Householder beta in (0,2); ==3 -> Signed Sphere */
                const float *w_beta = lw + ly.w_beta;
                const float *b_beta = lw + ly.b_beta;
                const float beta_scale = (c.gla_delta >= 2) ? 2.0f : 1.0f;
                for (int h = 0; h < H; h++) {
                    int ho = h * HD;
                    float ah = sigm_(dec[h]);
                    const float *gk_h = gkan_l ? (gkan_l + (size_t)h * HYDRA_PADE_COEFFS) : NULL;
                    const float *wb_h = w_beta + (size_t)h * D;
                    float bb_h = b_beta[h];

                    float S[64 * 64];
                    memset(S, 0, (size_t)HD2 * sizeof(float));
                    float *Sh_base = Sh_l + (size_t)h * n_chunks * HD2;
                    float *Dh_base = Dh_l + (size_t)h * T; /* stores beta[h, t] */

                    for (int ci = 0; ci < n_chunks; ci++) {
                        int t0 = ci * HYDRA_GLA_CHUNK;
                        int Lc = (t0 + HYDRA_GLA_CHUNK <= T) ? HYDRA_GLA_CHUNK : (T - t0);
                        memcpy(Sh_base + (size_t)ci * HD2, S, (size_t)HD2 * sizeof(float));

                        for (int r = 0; r < Lc; r++) {
                            int t = t0 + r;
                            const float *xct  = xc   + (size_t)t * D;
                            const float *qrow = Q    + (size_t)t * D + ho;
                            const float *krow = K    + (size_t)t * D + ho;
                            const float *vrow = Vbuf + (size_t)t * D + ho;
                            float bt = beta_scale * sigm_(dot_f32_neon(wb_h, xct, D) + bb_h);
                            Dh_base[t] = bt;

                            float fq[64], fk[64], vp[64], del[64];
                            float nq2 = 1e-8f, nk2 = 1e-8f;
                            for (int d = 0; d < HD; d++) {
                                float qv = delta_feat_fwd_(qrow[d], c.gla_delta, gk_h);
                                float kv = delta_feat_fwd_(krow[d], c.gla_delta, gk_h);
                                fq[d] = qv; nq2 += qv * qv;
                                fk[d] = kv; nk2 += kv * kv;
                            }
                            float inv_rq = 1.0f / sqrtf(nq2);
                            float inv_rk = 1.0f / sqrtf(nk2);
                            for (int d = 0; d < HD; d++) { fq[d] *= inv_rq; fk[d] *= inv_rk; }

                            memset(vp, 0, (size_t)HD * sizeof(float));
                            for (int i = 0; i < HD; i++) {
                                float ki = fk[i];
                                const float *Si = S + i * HD;
                                for (int j = 0; j < HD; j++) vp[j] += Si[j] * ki;
                            }
                            for (int j = 0; j < HD; j++) del[j] = vrow[j] - ah * vp[j];

                            float *ct = Cbuf + (size_t)t * D + ho;
                            memset(ct, 0, (size_t)HD * sizeof(float));
                            for (int i = 0; i < HD; i++) {
                                float bki = bt * fk[i];
                                float qi  = fq[i];
                                float *Si = S + i * HD;
                                for (int j = 0; j < HD; j++) {
                                    float snew = ah * Si[j] + bki * del[j];
                                    Si[j] = snew;
                                    ct[j] += qi * snew;
                                }
                            }
                        }
                    }
                }
            } else {
            for (int h = 0; h < H; h++) {
                int ho = h * HD;
                float ah = sigm_(dec[h]);
                const float *gk_h = gkan_l ? (gkan_l + (size_t)h * HYDRA_PADE_COEFFS) : NULL;
                float pow_a[HYDRA_GLA_CHUNK + 1];
                pow_a[0] = 1.0f;
                for (int r = 1; r <= HYDRA_GLA_CHUNK; r++) pow_a[r] = pow_a[r - 1] * ah;

                float S[64 * 64]; /* HD <= 64 */
                float Z[64];
                memset(S, 0, (size_t)HD2 * sizeof(float));
                memset(Z, 0, (size_t)HD * sizeof(float));
                float *Sh_base = Sh_l + (size_t)h * n_chunks * HD2;
                float *Zh_base = Zh_l + (size_t)h * n_chunks * HD;
                float *Dh_base = Dh_l + (size_t)h * T;

                float fq[HYDRA_GLA_CHUNK * 64];
                float fk[HYDRA_GLA_CHUNK * 64];
                float qt_buf[HYDRA_GLA_CHUNK * 64];
                float kt_buf[HYDRA_GLA_CHUNK * 64];
                float v_buf[HYDRA_GLA_CHUNK * 64];
                float A_mat[HYDRA_GLA_CHUNK * HYDRA_GLA_CHUNK];
                float num_buf[HYDRA_GLA_CHUNK * 64];

                for (int ci = 0; ci < n_chunks; ci++) {
                    int t0 = ci * HYDRA_GLA_CHUNK;
                    int Lc = (t0 + HYDRA_GLA_CHUNK <= T) ? HYDRA_GLA_CHUNK : (T - t0);

                    /* Save chunk entry states S^(c), Z^(c) for exact chunkwise BPTT */
                    memcpy(Sh_base + (size_t)ci * HD2, S, (size_t)HD2 * sizeof(float));
                    memcpy(Zh_base + (size_t)ci * HD,  Z, (size_t)HD  * sizeof(float));

                    for (int r = 0; r < Lc; r++) {
                        int t = t0 + r;
                        const float *qrow = Q    + (size_t)t * D + ho;
                        const float *krow = K    + (size_t)t * D + ho;
                        const float *vrow = Vbuf + (size_t)t * D + ho;
                        float pr = pow_a[r + 1];
                        float wr = pow_a[Lc - 1 - r];
                        float *fqr = fq + r * HD;
                        float *fkr = fk + r * HD;
                        float *qtr = qt_buf + r * HD;
                        float *ktr = kt_buf + r * HD;
                        float *vr  = v_buf + r * HD;
                        for (int d = 0; d < HD; d++) {
                            float qv = (gk_h ? pade_gla_phi_fwd_(qrow[d], gk_h) : phi_(qrow[d])) * inv_hd;
                            float kv = (gk_h ? pade_gla_phi_fwd_(krow[d], gk_h) : phi_(krow[d])) * inv_hd;
                            fqr[d] = qv;
                            fkr[d] = kv;
                            qtr[d] = qv * pr;
                            ktr[d] = kv * wr;
                            vr[d]  = vrow[d];
                        }
                    }

                    /* Intra-chunk attention matrix A[Lc, Lc] = (fq @ fk^T) * causal_decay */
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                Lc, Lc, HD, 1.0f, fq, HD, fk, HD, 0.0f, A_mat, Lc);
                    for (int r = 0; r < Lc; r++) {
                        float *ar = A_mat + r * Lc;
                        float row_sum = 0.0f;
                        for (int j = 0; j <= r; j++) {
                            float v = ar[j] * pow_a[r - j];
                            ar[j] = v;
                            row_sum += v;
                        }
                        for (int j = r + 1; j < Lc; j++) ar[j] = 0.0f;
                        float den = 1e-4f + dot_f32_neon(qt_buf + r * HD, Z, HD) + row_sum;
                        Dh_base[t0 + r] = den;
                    }

                    /* Num[Lc, HD] = qt_buf @ S + A_mat @ v_buf (2 AMX sgemms!) */
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                Lc, HD, HD, 1.0f, qt_buf, HD, S, HD, 0.0f, num_buf, HD);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                Lc, HD, Lc, 1.0f, A_mat, Lc, v_buf, HD, 1.0f, num_buf, HD);

                    for (int r = 0; r < Lc; r++) {
                        float inv_den = 1.0f / Dh_base[t0 + r];
                        float *ct = Cbuf + (size_t)(t0 + r) * D + ho;
                        const float *nr = num_buf + r * HD;
                        for (int j = 0; j < HD; j++) ct[j] = nr[j] * inv_den;
                    }

                    /* Advance chunk state: S = a^Lc * S + kt_buf^T @ v_buf (1 AMX sgemm!) */
                    float aL = pow_a[Lc];
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                HD, HD, Lc, 1.0f, kt_buf, HD, v_buf, HD, aL, S, HD);
                    for (int i = 0; i < HD; i++) {
                        float acc = aL * Z[i];
                        for (int r = 0; r < Lc; r++) acc += kt_buf[r * HD + i];
                        Z[i] = acc;
                    }
                }
            }
            }

            /* Wo projection -> x_next starts with x_in + (xc - xn1) + gla_out (= mid!) */
            matmul_nt(T, D, D, Cbuf, lw + ly.wo, mid, 0.0f);
            for (size_t i = 0; i < (size_t)T * D; i++) {
                mid[i] = x_in[i] + (xc[i] - xn1[i]) + mid[i];
            }
            memcpy(x_next, mid, (size_t)T * D * sizeof(float));
        }

        /* Post-Mixer RMSNorm2 -> Parallel [CPU L2 Top-2 MoE || GPU Shared Dense FFN] */
        rmsnorm_fwd_seq(mid, lw + ly.ln2, xm, inv2, T, D);

        /* Branch B (GPU Shared Dense SiLU FFN via AMX BLAS) -> accumulates directly into x_next! */
        if (GH > 0) {
            matmul_nt(T, GH, D, xm, lw + ly.gw1, gpre, 0.0f);
            for (size_t i = 0; i < (size_t)T * GH; i++) gact[i] = silu_(gpre[i]);
            matmul_nt(T, D, GH, gact, lw + ly.gw2, x_next, 1.0f);
        }

        /* Branch A (CPU L2 Top-2-of-16 ReLU^2 Micro-MoE via Grouped AMX sgemm!) */
        matmul_nt(T, E, D, xm, lw + ly.router, router_scores, 0.0f);
        const float *ew1 = lw + ly.ew1;
        const float *ew2 = lw + ly.ew2;
        int e_cnt[64];
        memset(e_cnt, 0, (size_t)E * sizeof(int));
        for (int t = 0; t < T; t++) {
            const float *rs = router_scores + (size_t)t * E;
            int e0 = 0, e1 = 1;
            float s0 = -1e30f, s1 = -1e30f;
            for (int e = 0; e < E; e++) {
                if (rs[e] > s0) { s1 = s0; e1 = e0; s0 = rs[e]; e0 = e; }
                else if (rs[e] > s1) { s1 = rs[e]; e1 = e; }
            }
            float mx = s0 > s1 ? s0 : s1;
            float w0 = expf(s0 - mx), w1 = expf(s1 - mx);
            float inv_w = 1.0f / (w0 + w1);
            tidx[t * 2 + 0] = e0; tidx[t * 2 + 1] = e1;
            tw[t * 2 + 0]   = w0 * inv_w; tw[t * 2 + 1] = w1 * inv_w;
            e_cnt[e0]++;
            e_cnt[e1]++;
        }
        if (c.kan_mode == HYDRA_KAN_SOLR_PADE) {
            /* SOLR-Padé: Isometric FWHT-ODO (full-rank D) + Personal Rank-r (U_e, V_e) + Shared Padé */
            const int g_sz = D / HYDRA_KAN_GROUPS;
            const float *fd_l  = lw + ly.fwht_d;
            const float *kan_l = lw + ly.kan;
            float zbuf[512], hbuf[512], z_lr[128], a_lr[128];
            for (int t = 0; t < T; t++) {
                const float *xmt = xm + (size_t)t * D;
                float *xnt_out = x_next + (size_t)t * D;
                for (int k = 0; k < 2; k++) {
                    int tk = t * 2 + k;
                    int e = tidx[tk];
                    float ew = tw[tk];
                    const float *s1 = fd_l + (size_t)e * 3 * D;
                    const float *s2 = s1 + D;
                    const float *s3 = s2 + D;
                    const float *w1e = ew1 + (size_t)e * EH * D; /* U_e[r, D] */
                    const float *w2e = ew2 + (size_t)e * D * EH; /* V_e[D, r] */
                    const float *kane = kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                    float *dst_pre = mpre + (size_t)tk * (size_t)(D + EH);

                    /* 1. FWHT-ODO isometric bulk */
                    for (int d = 0; d < D; d++) zbuf[d] = s1[d] * xmt[d];
                    fwht_inplace(zbuf, D);
                    memcpy(dst_pre, zbuf, (size_t)D * sizeof(float));
                    for (int d = 0; d < D; d++) {
                        float a_v = pade_fwd_(zbuf[d], kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                        hbuf[d] = s2[d] * a_v;
                    }
                    fwht_inplace(hbuf, D);

                    /* 2. Low-Rank-r personal learned rotation spike */
                    for (int h = 0; h < EH; h++) {
                        float v = dot_f32_neon(w1e + (size_t)h * D, xmt, D);
                        z_lr[h] = v;
                        dst_pre[D + h] = v;
                        a_lr[h] = pade_fwd_(v, kane + (size_t)(h & 3) * HYDRA_PADE_COEFFS);
                    }
                    for (int d = 0; d < D; d++) {
                        float y_lr = dot_f32_neon(w2e + (size_t)d * EH, a_lr, EH);
                        xnt_out[d] += ew * (s3[d] * hbuf[d] + y_lr);
                    }
                }
            }
        } else if (c.kan_mode == HYDRA_KAN_DYN_PADE) {
            /* Zero-Matrix 2-Stage Butterfly FWHT + Context-Controlled Dynamic-Pole Padé (6 diagonals) */
            const int g_sz = D / HYDRA_KAN_GROUPS;
            const float *kan_l = lw + ly.kan;
            float ubuf[512], zbuf[512], pbuf[512], hbuf[512];
            for (int t = 0; t < T; t++) {
                const float *xmt = xm + (size_t)t * D;
                float *xnt_out = x_next + (size_t)t * D;
                for (int k = 0; k < 2; k++) {
                    int tk = t * 2 + k;
                    int e = tidx[tk];
                    float ew = tw[tk];
                    const float *base_d = ew1 + (size_t)e * 6 * D;
                    const float *s1 = base_d, *s4 = base_d + D, *s2 = base_d + 2 * D,
                                *s5 = base_d + 3 * D, *s3 = base_d + 4 * D, *sg = base_d + 5 * D;
                    const float *kane = kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                    for (int d = 0; d < D; d++) ubuf[d] = s1[d] * xmt[d];
                    fwht_inplace(ubuf, D);
                    for (int d = 0; d < D; d++) zbuf[d] = s4[d] * ubuf[d];
                    fwht_inplace(zbuf, D);
                    memcpy(mpre + (size_t)tk * D, zbuf, (size_t)D * sizeof(float));
                    for (int d = 0; d < D; d++) {
                        float g_ctx = sg[d] * ubuf[d];
                        float a_v = dyn_pade_fwd_(zbuf[d], g_ctx, kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                        pbuf[d] = s2[d] * a_v;
                    }
                    fwht_inplace(pbuf, D);
                    for (int d = 0; d < D; d++) hbuf[d] = s5[d] * pbuf[d];
                    fwht_inplace(hbuf, D);
                    for (int d = 0; d < D; d++) xnt_out[d] += ew * (s3[d] * hbuf[d]);
                }
            }
        } else if (c.kan_mode == HYDRA_KAN_FWHT2_PADE) {
            /* Zero-Matrix 2-Stage Butterfly FWHT (5 diagonals s1,s4,s2,s5,s3) + Padé */
            const int g_sz = D / HYDRA_KAN_GROUPS;
            const float *kan_l = lw + ly.kan;
            float ubuf[512], zbuf[512], pbuf[512], hbuf[512];
            for (int t = 0; t < T; t++) {
                const float *xmt = xm + (size_t)t * D;
                float *xnt_out = x_next + (size_t)t * D;
                for (int k = 0; k < 2; k++) {
                    int tk = t * 2 + k;
                    int e = tidx[tk];
                    float ew = tw[tk];
                    const float *base_d = ew1 + (size_t)e * 5 * D;
                    const float *s1 = base_d, *s4 = base_d + D, *s2 = base_d + 2 * D, *s5 = base_d + 3 * D, *s3 = base_d + 4 * D;
                    const float *kane = kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                    for (int d = 0; d < D; d++) ubuf[d] = s1[d] * xmt[d];
                    fwht_inplace(ubuf, D);
                    for (int d = 0; d < D; d++) zbuf[d] = s4[d] * ubuf[d];
                    fwht_inplace(zbuf, D);
                    memcpy(mpre + (size_t)tk * D, zbuf, (size_t)D * sizeof(float));
                    for (int d = 0; d < D; d++) {
                        float a_v = pade_fwd_(zbuf[d], kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                        pbuf[d] = s2[d] * a_v;
                    }
                    fwht_inplace(pbuf, D);
                    for (int d = 0; d < D; d++) hbuf[d] = s5[d] * pbuf[d];
                    fwht_inplace(hbuf, D);
                    for (int d = 0; d < D; d++) xnt_out[d] += ew * (s3[d] * hbuf[d]);
                }
            }
        } else if (c.kan_mode == HYDRA_KAN_FWHT_RELU2 || c.kan_mode == HYDRA_KAN_FWHT_PADE) {
            /* Zero-Matrix Structured Orthogonal FWHT (ODO) + Padé / ReLU^2 Micro-Experts */
            const int g_sz = D / HYDRA_KAN_GROUPS;
            const float *kan_l = (c.kan_mode == HYDRA_KAN_FWHT_PADE) ? (lw + ly.kan) : NULL;
            float zbuf[512], hbuf[512];
            for (int t = 0; t < T; t++) {
                const float *xmt = xm + (size_t)t * D;
                float *xnt_out = x_next + (size_t)t * D;
                for (int k = 0; k < 2; k++) {
                    int tk = t * 2 + k;
                    int e = tidx[tk];
                    float ew = tw[tk];
                    const float *s1 = ew1 + (size_t)e * 3 * D;
                    const float *s2 = s1 + D;
                    const float *s3 = s2 + D;
                    const float *kane = kan_l ? (kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : NULL;
                    for (int d = 0; d < D; d++) zbuf[d] = s1[d] * xmt[d];
                    fwht_inplace(zbuf, D);
                    float *dst_pre = mpre + (size_t)tk * D;
                    memcpy(dst_pre, zbuf, (size_t)D * sizeof(float));
                    if (c.kan_mode == HYDRA_KAN_FWHT_PADE) {
                        for (int d = 0; d < D; d++) {
                            float a_v = pade_fwd_(zbuf[d], kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                            hbuf[d] = s2[d] * a_v;
                        }
                    } else {
                        for (int d = 0; d < D; d++) {
                            float v = zbuf[d];
                            float a_v = v > 0.0f ? (v * v) : 0.0f;
                            hbuf[d] = s2[d] * a_v;
                        }
                    }
                    fwht_inplace(hbuf, D);
                    for (int d = 0; d < D; d++) xnt_out[d] += ew * (s3[d] * hbuf[d]);
                }
            }
        } else {
            int e_off[65];
            e_off[0] = 0;
            for (int e = 0; e < E; e++) e_off[e + 1] = e_off[e] + e_cnt[e];
            int e_cur[64];
            memcpy(e_cur, e_off, (size_t)E * sizeof(int));
            /* Pack routed (t, k) pairs into contiguous per-expert buckets (max 2*T <= 2048) */
            int bucket_tk[4096];
            for (int t = 0; t < T; t++) {
                int e0 = tidx[t * 2 + 0], e1 = tidx[t * 2 + 1];
                bucket_tk[e_cur[e0]++] = t * 2 + 0;
                bucket_tk[e_cur[e1]++] = t * 2 + 1;
            }
            const int in_e = (c.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * D) : D;
            const int g_sz = EH / HYDRA_KAN_GROUPS;
            const float *kan_l = (c.kan_mode == HYDRA_KAN_GR_PADE) ? (lw + ly.kan) : NULL;
            float *moe_X   = router_scores + (size_t)T * E;       /* [2*T, in_e] */
            float *moe_Out = moe_X   + (size_t)2 * T * in_e;      /* [2*T, D] */
            float *moe_Pre = moe_Out + (size_t)2 * T * D;         /* [2*T, EH] */
            float *moe_Act = moe_Pre + (size_t)2 * T * EH;        /* [2*T, EH] */

            for (int e = 0; e < E; e++) {
                int n = e_cnt[e];
                if (n == 0) continue;
                int base = e_off[e];
                for (int i = 0; i < n; i++) {
                    int tk = bucket_tk[base + i];
                    int t = tk >> 1;
                    if (c.kan_mode == HYDRA_KAN_CHEBY3) {
                        cheby3_encode_vec(xm + (size_t)t * D, moe_X + (size_t)i * in_e, D);
                    } else {
                        memcpy(moe_X + (size_t)i * D, xm + (size_t)t * D, (size_t)D * sizeof(float));
                    }
                }
                const float *w1e = ew1 + (size_t)e * EH * in_e;
                const float *w2e = ew2 + (size_t)e * D * EH;
                const float *kane = kan_l ? (kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : NULL;
                matmul_nt(n, EH, in_e, moe_X, w1e, moe_Pre, 0.0f);
                for (int i = 0; i < n; i++) {
                    int tk = bucket_tk[base + i];
                    const float *pr = moe_Pre + (size_t)i * EH;
                    float *dst_pre  = mpre + (size_t)tk * EH;
                    float *ar       = moe_Act + (size_t)i * EH;
                    if (c.kan_mode == HYDRA_KAN_GR_PADE) {
                        for (int h = 0; h < EH; h++) {
                            float v = pr[h];
                            dst_pre[h] = v;
                            int grp = h / g_sz;
                            ar[h] = pade_fwd_(v, kane + (size_t)grp * HYDRA_PADE_COEFFS);
                        }
                    } else if (c.kan_mode == HYDRA_KAN_CHEBY3) {
                        for (int h = 0; h < EH; h++) {
                            float v = pr[h];
                            dst_pre[h] = v;
                            ar[h] = silu_(v);
                        }
                    } else {
                        for (int h = 0; h < EH; h++) {
                            float v = pr[h];
                            dst_pre[h] = v;
                            ar[h] = v > 0.0f ? (v * v) : 0.0f;
                        }
                    }
                }
                matmul_nt(n, D, EH, moe_Act, w2e, moe_Out, 0.0f);
                for (int i = 0; i < n; i++) {
                    int tk = bucket_tk[base + i];
                    int t = tk >> 1;
                    float ew = tw[tk];
                    float *xnt_out = x_next + (size_t)t * D;
                    const float *oe = moe_Out + (size_t)i * D;
                    for (int d = 0; d < D; d++) xnt_out[d] += ew * oe[d];
                }
            }
        }

        /* Breakthrough #2: Implicit Padé (1,1) Rational Depth Integrator x_out = u / (1 + c_d * sqrt(u^2 + 1e-4)) */
        if (c.implicit_pade_res) {
            float *raw_s = a->res_raw + (size_t)s * T * D;
            memcpy(raw_s, x_next, (size_t)T * D * sizeof(float));
            const float *ir = lw + ly.imp_res;
            float cd[512];
            for (int d = 0; d < D; d++) cd[d] = 0.25f * sigm_(ir[d]);
            for (int t = 0; t < T; t++) {
                float *xt = x_next + (size_t)t * D;
                for (int d = 0; d < D; d++) {
                    float u = xt[d];
                    float denom = 1.0f + cd[d] * sqrtf(u * u + 1e-4f);
                    xt[d] = u / denom;
                }
            }
        }
    }

    /* 3. Final RMSNorm + AMX BLAS LM Head + Cross-Entropy Loss */
    const float *x_final = a->x_in + (size_t)NE * T * D;
    rmsnorm_fwd_seq(x_final, m->w + m->off_lnf, a->lnf_out, a->lnf_inv, T, D);
    matmul_nt(T, V, D, a->lnf_out, m->w + m->off_head, a->logits, 0.0f);

    double loss = 0.0;
    double wsum = 0.0;
    if (loss_mask) {
        for (int t = 0; t < T; t++) wsum += (double)loss_mask[t];
        if (wsum < 1e-8) wsum = 1.0;
    } else {
        wsum = (double)T;
    }
    float *d_logits = a->bwd_tmp;
    for (int t = 0; t < T; t++) {
        float *lt = a->logits + (size_t)t * V;
        float mx = -1e30f;
        for (int v = 0; v < V; v++) if (lt[v] > mx) mx = lt[v];
        double sum = 0.0;
        for (int v = 0; v < V; v++) { lt[v] = expf(lt[v] - mx); sum += (double)lt[v]; }
        double inv_s = 1.0 / sum;
        int tgt = tokens[t + 1] % V;
        double p_tgt = (double)lt[tgt] * inv_s;
        float wt = loss_mask ? loss_mask[t] : 1.0f;
        loss -= (double)wt * log(p_tgt > 1e-12 ? p_tgt : 1e-12);
        if (grad_out) {
            float *dlt = d_logits + (size_t)t * V;
            if (wt == 0.0f) {
                memset(dlt, 0, (size_t)V * sizeof(float));
            } else {
                float sc = grad_scale * wt / (float)wsum;
                for (int v = 0; v < V; v++) {
                    dlt[v] = ((float)((double)lt[v] * inv_s) - (v == tgt ? 1.0f : 0.0f)) * sc;
                }
            }
        }
    }
    loss /= wsum;
    if (!grad_out) return loss;

    /* 4. Backward through LM Head & Final RMSNorm */
    float *d_lnf_out = d_logits + (size_t)T * V;
    float *d_x       = d_lnf_out + (size_t)T * D;
    float *d_xm      = d_x       + (size_t)T * D;
    float *dC        = d_xm      + (size_t)T * D;
    float *dQ        = dC        + (size_t)T * D;
    float *dK        = dQ        + (size_t)T * D;
    float *dV        = dK        + (size_t)T * D;
    float *d_xc      = dV        + (size_t)T * D;
    float *d_xn1     = d_xc      + (size_t)T * D;
    float *d_h_base  = d_xn1     + (size_t)T * D;
    float *d_gh      = d_h_base  + (size_t)T * D;

    if (c.n_loops > 1) memset(d_h_base, 0, (size_t)T * D * sizeof(float));

    matmul_tn(V, D, T, d_logits, a->lnf_out, grad_out + m->off_head, 1.0f);
    matmul_nn(T, D, V, d_logits, m->w + m->off_head, d_lnf_out, 0.0f);

    memset(d_x, 0, (size_t)T * D * sizeof(float));
    rmsnorm_bwd_seq(x_final, m->w + m->off_lnf, a->lnf_inv, d_lnf_out, d_x, grad_out + m->off_lnf, T, D);

    /* 5. Backward through all NE effective layers (accumulating into shared physical layer weights) */
    for (int s = NE - 1; s >= 0; s--) {
        int l = exec_layer_idx(c, s);
        const float *lw  = m->w + m->off_layers + (size_t)l * ly.total;
        float       *dlw = grad_out + m->off_layers + (size_t)l * ly.total;

        /* Backward through Implicit Padé (1,1) Depth Integrator */
        if (c.implicit_pade_res) {
            const float *raw_s = a->res_raw + (size_t)s * T * D;
            const float *ir = lw + ly.imp_res;
            float *dir = dlw + ly.imp_res;
            float cd[512], dcd_scale[512];
            for (int d = 0; d < D; d++) {
                float sg = sigm_(ir[d]);
                cd[d] = 0.25f * sg;
                dcd_scale[d] = 0.25f * sg * (1.0f - sg);
            }
            for (int t = 0; t < T; t++) {
                const float *ut = raw_s + (size_t)t * D;
                float *dxt = d_x + (size_t)t * D;
                for (int d = 0; d < D; d++) {
                    float u = ut[d], dy = dxt[d];
                    float r = sqrtf(u * u + 1e-4f);
                    float inv_D = 1.0f / (1.0f + cd[d] * r);
                    float y = u * inv_D;
                    float dD = -dy * y * inv_D;
                    dir[d] += dD * r * dcd_scale[d];
                    dxt[d] = dy * (1.0f + cd[d] * 1e-4f / r) * (inv_D * inv_D);
                }
            }
        }

        const float *x_in = a->x_in + (size_t)s * T * D;
        const float *xn1  = a->xn1  + (size_t)s * T * D;
        const float *inv1 = a->inv1 + (size_t)s * T;
        const float *cpre = a->cpre + (size_t)s * T * D;
        const float *xc   = a->xc   + (size_t)s * T * D;
        const float *Q    = a->Q    + (size_t)s * T * D;
        const float *K    = a->K    + (size_t)s * T * D;
        const float *Vbuf = a->V    + (size_t)s * T * D;
        const int n_chunks = (T + HYDRA_GLA_CHUNK - 1) / HYDRA_GLA_CHUNK;
        const float *Sh_l = a->S_hist + (size_t)s * H * n_chunks * HD2;
        const float *Zh_l = a->Z_hist + (size_t)s * H * n_chunks * HD;
        const float *Dh_l = a->D_hist + (size_t)s * H * T;
        const float *Cbuf = a->C    + (size_t)s * T * D;
        const float *mid  = a->mid  + (size_t)s * T * D;
        const float *xm   = a->xm   + (size_t)s * T * D;
        const float *inv2 = a->inv2 + (size_t)s * T;
        const int   *tidx = a->top_idx + (size_t)s * T * 2;
        const float *tw   = a->top_w   + (size_t)s * T * 2;
        const int moe_h = (int)moe_pre_dim_(c);
        const float *mpre = a->moe_pre + (size_t)s * T * 2 * moe_h;
        const float *gpre = GH ? (a->gpu_pre + (size_t)s * T * GH) : NULL;
        const float *gact = GH ? (a->gpu_act + (size_t)s * T * GH) : NULL;

        /* GPU Shared Dense FFN backward via AMX BLAS -> d_xm */
        if (GH > 0) {
            matmul_tn(D, GH, T, d_x, gact, dlw + ly.gw2, 1.0f);
            matmul_nn(T, GH, D, d_x, lw + ly.gw2, d_gh, 0.0f);
            for (size_t i = 0; i < (size_t)T * GH; i++) d_gh[i] *= silu_g_(gpre[i]);
            matmul_tn(GH, D, T, d_gh, xm, dlw + ly.gw1, 1.0f);
            matmul_nn(T, D, GH, d_gh, lw + ly.gw1, d_xm, 0.0f);
        } else {
            memset(d_xm, 0, (size_t)T * D * sizeof(float));
        }

        /* CPU Top-2 MoE backward -> accumulates into SAME d_xm */
        const float *rtr = lw + ly.router, *ew1 = lw + ly.ew1, *ew2 = lw + ly.ew2;
        float *drtr = dlw + ly.router, *dew1 = dlw + ly.ew1, *dew2 = dlw + ly.ew2;
        float d_ew_all[4096];

        if (c.kan_mode == HYDRA_KAN_SOLR_PADE) {
            /* Exact analytical backward through SOLR-Padé (FWHT-ODO bulk + Low-Rank-r spike) */
            const int g_sz = D / HYDRA_KAN_GROUPS;
            const float *fd_l  = lw + ly.fwht_d;
            float       *dfd_l = dlw + ly.fwht_d;
            const float *kan_l = lw + ly.kan;
            float      *dkan_l = dlw + ly.kan;
            float abuf[512], hbuf[512], dh[512], dz[512], a_lr[128], dar_lr[128];
            for (int t = 0; t < T; t++) {
                const float *xmt = xm + (size_t)t * D;
                const float *dot = d_x + (size_t)t * D;
                float *dxmt = d_xm + (size_t)t * D;
                for (int k = 0; k < 2; k++) {
                    int tk = t * 2 + k;
                    int e = tidx[tk];
                    float ew = tw[tk];
                    const float *s1 = fd_l + (size_t)e * 3 * D;
                    const float *s2 = s1 + D, *s3 = s2 + D;
                    float *ds1 = dfd_l + (size_t)e * 3 * D;
                    float *ds2 = ds1 + D, *ds3 = ds2 + D;
                    const float *w1e = ew1 + (size_t)e * EH * D;
                    const float *w2e = ew2 + (size_t)e * D * EH;
                    float *dw1e = dew1 + (size_t)e * EH * D;
                    float *dw2e = dew2 + (size_t)e * D * EH;
                    const float *kane = kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                    float *dkane      = dkan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                    const float *z    = mpre + (size_t)tk * (size_t)(D + EH);
                    const float *z_lr = z + D;

                    /* 1. FWHT-ODO backward */
                    for (int d = 0; d < D; d++) {
                        abuf[d] = pade_fwd_(z[d], kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                        hbuf[d] = s2[d] * abuf[d];
                    }
                    fwht_inplace(hbuf, D);
                    float rew = 0.0f;
                    for (int d = 0; d < D; d++) {
                        float dy_r = dot[d];
                        rew += dy_r * (s3[d] * hbuf[d]);
                        float dy_sc = ew * dy_r;
                        ds3[d] += dy_sc * hbuf[d];
                        dh[d] = dy_sc * s3[d];
                    }
                    fwht_inplace(dh, D);
                    for (int d = 0; d < D; d++) {
                        ds2[d] += dh[d] * abuf[d];
                        float da = dh[d] * s2[d];
                        int grp = d / g_sz;
                        dz[d] = pade_bwd_(z[d], da,
                                          kane + (size_t)grp * HYDRA_PADE_COEFFS,
                                          dkane + (size_t)grp * HYDRA_PADE_COEFFS);
                    }
                    fwht_inplace(dz, D);
                    for (int d = 0; d < D; d++) {
                        ds1[d] += dz[d] * xmt[d];
                        dxmt[d] += dz[d] * s1[d];
                    }

                    /* 2. Low-Rank-r backward */
                    for (int h = 0; h < EH; h++) {
                        a_lr[h] = pade_fwd_(z_lr[h], kane + (size_t)(h & 3) * HYDRA_PADE_COEFFS);
                        dar_lr[h] = 0.0f;
                    }
                    for (int d = 0; d < D; d++) {
                        float dy_r = dot[d];
                        float dy_sc = ew * dy_r;
                        const float *vrow = w2e + (size_t)d * EH;
                        float *dvrow = dw2e + (size_t)d * EH;
                        for (int h = 0; h < EH; h++) {
                            dar_lr[h] += dy_r * vrow[h];
                            dvrow[h]  += dy_sc * a_lr[h];
                        }
                    }
                    for (int h = 0; h < EH; h++) {
                        rew += dar_lr[h] * a_lr[h];
                        int grp = h & 3;
                        float dz_h = pade_bwd_(z_lr[h], ew * dar_lr[h],
                                               kane + (size_t)grp * HYDRA_PADE_COEFFS,
                                               dkane + (size_t)grp * HYDRA_PADE_COEFFS);
                        const float *urow = w1e + (size_t)h * D;
                        float *durow = dw1e + (size_t)h * D;
                        for (int d = 0; d < D; d++) {
                            durow[d] += dz_h * xmt[d];
                            dxmt[d]  += dz_h * urow[d];
                        }
                    }
                    d_ew_all[tk] = rew;
                }
            }
        } else if (c.kan_mode == HYDRA_KAN_DYN_PADE) {
            /* Exact analytical backward through 2-Stage Butterfly FWHT + Dynamic-Pole Padé */
            const int g_sz = D / HYDRA_KAN_GROUPS;
            const float *kan_l = lw + ly.kan;
            float      *dkan_l = dlw + ly.kan;
            float ubuf[512], abuf[512], pbuf[512], hbuf[512], dh[512], dp[512], dz[512], du[512], dg_buf[512];
            for (int t = 0; t < T; t++) {
                const float *xmt = xm + (size_t)t * D;
                const float *dot = d_x + (size_t)t * D;
                float *dxmt = d_xm + (size_t)t * D;
                for (int k = 0; k < 2; k++) {
                    int tk = t * 2 + k;
                    int e = tidx[tk];
                    float ew = tw[tk];
                    const float *base_d = ew1 + (size_t)e * 6 * D;
                    const float *s1 = base_d, *s4 = base_d + D, *s2 = base_d + 2 * D,
                                *s5 = base_d + 3 * D, *s3 = base_d + 4 * D, *sg = base_d + 5 * D;
                    float *dbase = dew1 + (size_t)e * 6 * D;
                    float *ds1 = dbase, *ds4 = dbase + D, *ds2 = dbase + 2 * D,
                          *ds5 = dbase + 3 * D, *ds3 = dbase + 4 * D, *dsg = dbase + 5 * D;
                    const float *kane = kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                    float *dkane      = dkan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                    const float *z    = mpre + (size_t)tk * D;

                    for (int d = 0; d < D; d++) ubuf[d] = s1[d] * xmt[d];
                    fwht_inplace(ubuf, D);
                    for (int d = 0; d < D; d++) {
                        float g_ctx = sg[d] * ubuf[d];
                        abuf[d] = dyn_pade_fwd_(z[d], g_ctx, kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                        pbuf[d] = s2[d] * abuf[d];
                    }
                    fwht_inplace(pbuf, D);
                    for (int d = 0; d < D; d++) hbuf[d] = s5[d] * pbuf[d];
                    fwht_inplace(hbuf, D);

                    float rew = 0.0f;
                    for (int d = 0; d < D; d++) {
                        float dy_r = dot[d];
                        rew += dy_r * (s3[d] * hbuf[d]);
                        float dy_sc = ew * dy_r;
                        ds3[d] += dy_sc * hbuf[d];
                        dh[d] = dy_sc * s3[d];
                    }
                    d_ew_all[tk] = rew;
                    fwht_inplace(dh, D);
                    for (int d = 0; d < D; d++) { ds5[d] += dh[d] * pbuf[d]; dp[d] = dh[d] * s5[d]; }
                    fwht_inplace(dp, D);
                    for (int d = 0; d < D; d++) {
                        ds2[d] += dp[d] * abuf[d];
                        float da = dp[d] * s2[d];
                        int grp = d / g_sz;
                        float g_ctx = sg[d] * ubuf[d];
                        float dg = 0.0f;
                        dz[d] = dyn_pade_bwd_(z[d], g_ctx, da,
                                              kane + (size_t)grp * HYDRA_PADE_COEFFS,
                                              dkane + (size_t)grp * HYDRA_PADE_COEFFS, &dg);
                        dg_buf[d] = dg;
                    }
                    fwht_inplace(dz, D);
                    for (int d = 0; d < D; d++) {
                        ds4[d] += dz[d] * ubuf[d];
                        dsg[d] += dg_buf[d] * ubuf[d];
                        du[d]   = dz[d] * s4[d] + dg_buf[d] * sg[d];
                    }
                    fwht_inplace(du, D);
                    for (int d = 0; d < D; d++) { ds1[d] += du[d] * xmt[d]; dxmt[d] += du[d] * s1[d]; }
                }
            }
        } else if (c.kan_mode == HYDRA_KAN_FWHT2_PADE) {
            /* Exact analytical backward through 2-Stage Butterfly FWHT + Padé */
            const int g_sz = D / HYDRA_KAN_GROUPS;
            const float *kan_l = lw + ly.kan;
            float      *dkan_l = dlw + ly.kan;
            float ubuf[512], abuf[512], pbuf[512], hbuf[512], dh[512], dp[512], dz[512], du[512];
            for (int t = 0; t < T; t++) {
                const float *xmt = xm + (size_t)t * D;
                const float *dot = d_x + (size_t)t * D;
                float *dxmt = d_xm + (size_t)t * D;
                for (int k = 0; k < 2; k++) {
                    int tk = t * 2 + k;
                    int e = tidx[tk];
                    float ew = tw[tk];
                    const float *base_d = ew1 + (size_t)e * 5 * D;
                    const float *s1 = base_d, *s4 = base_d + D, *s2 = base_d + 2 * D, *s5 = base_d + 3 * D, *s3 = base_d + 4 * D;
                    float *dbase = dew1 + (size_t)e * 5 * D;
                    float *ds1 = dbase, *ds4 = dbase + D, *ds2 = dbase + 2 * D, *ds5 = dbase + 3 * D, *ds3 = dbase + 4 * D;
                    const float *kane = kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                    float *dkane      = dkan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                    const float *z    = mpre + (size_t)tk * D;

                    for (int d = 0; d < D; d++) ubuf[d] = s1[d] * xmt[d];
                    fwht_inplace(ubuf, D);
                    for (int d = 0; d < D; d++) {
                        abuf[d] = pade_fwd_(z[d], kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                        pbuf[d] = s2[d] * abuf[d];
                    }
                    fwht_inplace(pbuf, D);
                    for (int d = 0; d < D; d++) hbuf[d] = s5[d] * pbuf[d];
                    fwht_inplace(hbuf, D);

                    float rew = 0.0f;
                    for (int d = 0; d < D; d++) {
                        float dy_r = dot[d];
                        rew += dy_r * (s3[d] * hbuf[d]);
                        float dy_sc = ew * dy_r;
                        ds3[d] += dy_sc * hbuf[d];
                        dh[d] = dy_sc * s3[d];
                    }
                    d_ew_all[tk] = rew;
                    fwht_inplace(dh, D);
                    for (int d = 0; d < D; d++) { ds5[d] += dh[d] * pbuf[d]; dp[d] = dh[d] * s5[d]; }
                    fwht_inplace(dp, D);
                    for (int d = 0; d < D; d++) {
                        ds2[d] += dp[d] * abuf[d];
                        float da = dp[d] * s2[d];
                        int grp = d / g_sz;
                        dz[d] = pade_bwd_(z[d], da,
                                          kane + (size_t)grp * HYDRA_PADE_COEFFS,
                                          dkane + (size_t)grp * HYDRA_PADE_COEFFS);
                    }
                    fwht_inplace(dz, D);
                    for (int d = 0; d < D; d++) { ds4[d] += dz[d] * ubuf[d]; du[d] = dz[d] * s4[d]; }
                    fwht_inplace(du, D);
                    for (int d = 0; d < D; d++) { ds1[d] += du[d] * xmt[d]; dxmt[d] += du[d] * s1[d]; }
                }
            }
        } else if (c.kan_mode == HYDRA_KAN_FWHT_RELU2 || c.kan_mode == HYDRA_KAN_FWHT_PADE) {
            /* Exact analytical backward through Zero-Matrix FWHT (ODO) + Padé / ReLU^2 */
            const int g_sz = D / HYDRA_KAN_GROUPS;
            const float *kan_l = (c.kan_mode == HYDRA_KAN_FWHT_PADE) ? (lw + ly.kan) : NULL;
            float *dkan_l      = (c.kan_mode == HYDRA_KAN_FWHT_PADE) ? (dlw + ly.kan) : NULL;
            float abuf[512], hbuf[512], dh[512], dz[512];
            for (int t = 0; t < T; t++) {
                const float *xmt = xm + (size_t)t * D;
                const float *dot = d_x + (size_t)t * D;
                float *dxmt = d_xm + (size_t)t * D;
                for (int k = 0; k < 2; k++) {
                    int tk = t * 2 + k;
                    int e = tidx[tk];
                    float ew = tw[tk];
                    const float *s1 = ew1 + (size_t)e * 3 * D;
                    const float *s2 = s1 + D;
                    const float *s3 = s2 + D;
                    float *ds1 = dew1 + (size_t)e * 3 * D;
                    float *ds2 = ds1 + D;
                    float *ds3 = ds2 + D;
                    const float *kane = kan_l ? (kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : NULL;
                    float *dkane      = dkan_l ? (dkan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : NULL;
                    const float *z = mpre + (size_t)tk * D;
                    if (c.kan_mode == HYDRA_KAN_FWHT_PADE) {
                        for (int d = 0; d < D; d++) {
                            abuf[d] = pade_fwd_(z[d], kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                            hbuf[d] = s2[d] * abuf[d];
                        }
                    } else {
                        for (int d = 0; d < D; d++) {
                            abuf[d] = z[d] > 0.0f ? (z[d] * z[d]) : 0.0f;
                            hbuf[d] = s2[d] * abuf[d];
                        }
                    }
                    fwht_inplace(hbuf, D);
                    float rew = 0.0f;
                    for (int d = 0; d < D; d++) {
                        float dy_r = dot[d];
                        rew += dy_r * (s3[d] * hbuf[d]);
                        float dy_sc = ew * dy_r;
                        ds3[d] += dy_sc * hbuf[d];
                        dh[d] = dy_sc * s3[d];
                    }
                    d_ew_all[tk] = rew;
                    fwht_inplace(dh, D); /* H^T = H */
                    if (c.kan_mode == HYDRA_KAN_FWHT_PADE) {
                        for (int d = 0; d < D; d++) {
                            ds2[d] += dh[d] * abuf[d];
                            float da = dh[d] * s2[d];
                            int grp = d / g_sz;
                            dz[d] = pade_bwd_(z[d], da,
                                              kane + (size_t)grp * HYDRA_PADE_COEFFS,
                                              dkane + (size_t)grp * HYDRA_PADE_COEFFS);
                        }
                    } else {
                        for (int d = 0; d < D; d++) {
                            ds2[d] += dh[d] * abuf[d];
                            float da = dh[d] * s2[d];
                            dz[d] = z[d] > 0.0f ? (da * 2.0f * z[d]) : 0.0f;
                        }
                    }
                    fwht_inplace(dz, D); /* H^T = H */
                    for (int d = 0; d < D; d++) {
                        ds1[d] += dz[d] * xmt[d];
                        dxmt[d] += dz[d] * s1[d];
                    }
                }
            }
        } else {
            int e_cnt[64], e_off[65], e_cur[64];
            memset(e_cnt, 0, (size_t)E * sizeof(int));
            for (int t = 0; t < T; t++) {
                e_cnt[tidx[t * 2 + 0]]++;
                e_cnt[tidx[t * 2 + 1]]++;
            }
            e_off[0] = 0;
            for (int e = 0; e < E; e++) e_off[e + 1] = e_off[e] + e_cnt[e];
            memcpy(e_cur, e_off, (size_t)E * sizeof(int));
            int bucket_tk[4096];
            for (int t = 0; t < T; t++) {
                bucket_tk[e_cur[tidx[t * 2 + 0]]++] = t * 2 + 0;
                bucket_tk[e_cur[tidx[t * 2 + 1]]++] = t * 2 + 1;
            }

            const int in_e = (c.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * D) : D;
            const int g_sz = EH / HYDRA_KAN_GROUPS;
            const float *kan_l = (c.kan_mode == HYDRA_KAN_GR_PADE) ? (lw + ly.kan) : NULL;
            float *dkan_l      = (c.kan_mode == HYDRA_KAN_GR_PADE) ? (dlw + ly.kan) : NULL;

            float *moe_X     = d_gh      + (size_t)T * GH;          /* [2*T, in_e] */
            float *moe_dX    = moe_X     + (size_t)2 * T * in_e;    /* [2*T, in_e] */
            float *moe_dYraw = moe_dX    + (size_t)2 * T * in_e;    /* [2*T, D] */
            float *moe_dYsc  = moe_dYraw + (size_t)2 * T * D;       /* [2*T, D] */
            float *moe_Act   = moe_dYsc  + (size_t)2 * T * D;       /* [2*T, EH] */
            float *moe_dAct  = moe_Act   + (size_t)2 * T * EH;      /* [2*T, EH] (reused as moe_dPre) */

            for (int e = 0; e < E; e++) {
                int n = e_cnt[e];
                if (n == 0) continue;
                int base = e_off[e];
                const float *kane = kan_l ? (kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : NULL;
                float *dkane      = dkan_l ? (dkan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : NULL;
                for (int i = 0; i < n; i++) {
                    int tk = bucket_tk[base + i];
                    int t = tk >> 1;
                    float ew = tw[tk];
                    const float *xmt = xm + (size_t)t * D;
                    const float *dot = d_x + (size_t)t * D;
                    if (c.kan_mode == HYDRA_KAN_CHEBY3) {
                        cheby3_encode_vec(xmt, moe_X + (size_t)i * in_e, D);
                    } else {
                        memcpy(moe_X + (size_t)i * D, xmt, (size_t)D * sizeof(float));
                    }
                    memcpy(moe_dYraw + (size_t)i * D, dot, (size_t)D * sizeof(float));
                    float *dysc = moe_dYsc + (size_t)i * D;
                    for (int d = 0; d < D; d++) dysc[d] = ew * dot[d];
                    const float *pre = mpre + (size_t)tk * EH;
                    float *ar = moe_Act + (size_t)i * EH;
                    if (c.kan_mode == HYDRA_KAN_GR_PADE) {
                        for (int h = 0; h < EH; h++) {
                            int grp = h / g_sz;
                            ar[h] = pade_fwd_(pre[h], kane + (size_t)grp * HYDRA_PADE_COEFFS);
                        }
                    } else if (c.kan_mode == HYDRA_KAN_CHEBY3) {
                        for (int h = 0; h < EH; h++) ar[h] = silu_(pre[h]);
                    } else {
                        for (int h = 0; h < EH; h++) ar[h] = pre[h] > 0.0f ? (pre[h] * pre[h]) : 0.0f;
                    }
                }
                const float *w1e = ew1 + (size_t)e * EH * in_e;
                const float *w2e = ew2 + (size_t)e * D * EH;
                float *dw1e = dew1 + (size_t)e * EH * in_e;
                float *dw2e = dew2 + (size_t)e * D * EH;

                /* dew2_e += dY_scaled^T @ Act_e (AMX) */
                matmul_tn(D, EH, n, moe_dYsc, moe_Act, dw2e, 1.0f);
                /* dAct_raw = dY_raw @ w2e (AMX) */
                matmul_nn(n, EH, D, moe_dYraw, w2e, moe_dAct, 0.0f);

                for (int i = 0; i < n; i++) {
                    int tk = bucket_tk[base + i];
                    float ew = tw[tk];
                    const float *pre = mpre + (size_t)tk * EH;
                    const float *ar  = moe_Act + (size_t)i * EH;
                    float *dar       = moe_dAct + (size_t)i * EH;
                    /* Exact router weight gradient: dot(d_x[t], y_ed) == dot(d_x[t] @ w2e, Act_e) */
                    d_ew_all[tk] = dot_f32_neon(dar, ar, EH);
                    if (c.kan_mode == HYDRA_KAN_GR_PADE) {
                        for (int h = 0; h < EH; h++) {
                            int grp = h / g_sz;
                            dar[h] = pade_bwd_(pre[h], ew * dar[h],
                                               kane + (size_t)grp * HYDRA_PADE_COEFFS,
                                               dkane + (size_t)grp * HYDRA_PADE_COEFFS);
                        }
                    } else if (c.kan_mode == HYDRA_KAN_CHEBY3) {
                        for (int h = 0; h < EH; h++) dar[h] = ew * dar[h] * silu_g_(pre[h]);
                    } else {
                        for (int h = 0; h < EH; h++) {
                            dar[h] = (pre[h] > 0.0f) ? (ew * dar[h] * (2.0f * pre[h])) : 0.0f;
                        }
                    }
                }
                /* dew1_e += dPre^T @ X_e (AMX); dX_e = dPre @ w1e (AMX) */
                matmul_tn(EH, in_e, n, moe_dAct, moe_X, dw1e, 1.0f);
                matmul_nn(n, in_e, EH, moe_dAct, w1e, moe_dX, 0.0f);

                for (int i = 0; i < n; i++) {
                    int tk = bucket_tk[base + i];
                    int t = tk >> 1;
                    float *dxmt = d_xm + (size_t)t * D;
                    const float *dxe = moe_dX + (size_t)i * in_e;
                    if (c.kan_mode == HYDRA_KAN_CHEBY3) {
                        cheby3_bwd_add(xm + (size_t)t * D, dxe, dxmt, D);
                    } else {
                        for (int d = 0; d < D; d++) dxmt[d] += dxe[d];
                    }
                }
            }
        }
        /* Router backward */
        for (int t = 0; t < T; t++) {
            const float *xmt = xm + (size_t)t * D;
            float *dxmt = d_xm + (size_t)t * D;
            int e0 = tidx[t * 2 + 0], e1 = tidx[t * 2 + 1];
            float w0 = tw[t * 2 + 0], w1 = tw[t * 2 + 1];
            float de0 = d_ew_all[t * 2 + 0], de1 = d_ew_all[t * 2 + 1];
            float dot_w = w0 * de0 + w1 * de1;
            int exps[2] = {e0, e1};
            float dscs[2] = { w0 * (de0 - dot_w), w1 * (de1 - dot_w) };
            for (int k = 0; k < 2; k++) {
                float dsc = dscs[k];
                const float *re = rtr + (size_t)exps[k] * D;
                float *dre = drtr + (size_t)exps[k] * D;
                for (int d = 0; d < D; d++) {
                    dre[d] += dsc * xmt[d];
                    dxmt[d] += dsc * re[d];
                }
            }
        }

        /* RMSNorm2 backward: d_mid accumulates directly into d_x (since x_next = mid + ffn!) */
        rmsnorm_bwd_seq(mid, lw + ly.ln2, inv2, d_xm, d_x, dlw + ly.ln2, T, D);

        /* Now d_x holds d_mid! */
        matmul_tn(D, D, T, d_x, Cbuf, dlw + ly.wo, 1.0f);
        matmul_nn(T, D, D, d_x, lw + ly.wo, dC, 0.0f);

        if (attn_slot[s] >= 0) {
            /* Exact Backward through Hybrid 1-in-N Global RoPE Causal Attention */
            const float *P_all = a->attn_p + (size_t)attn_slot[s] * H * T * T;
            float *dS_attn = d_gh + (size_t)T * GH; /* [T, T] scratch */
            for (int h = 0; h < H; h++) {
                int ho = h * HD;
                const float *Ph = P_all + (size_t)h * T * T;
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            T, HD, T, 1.0f, Ph, T, dC + ho, D, 0.0f, dV + ho, D);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            T, T, HD, 1.0f, dC + ho, D, Vbuf + ho, D, 0.0f, dS_attn, T);
                for (int t = 0; t < T; t++) {
                    const float *prow = Ph + (size_t)t * T;
                    float *dsrow = dS_attn + (size_t)t * T;
                    float dot_t = 0.0f;
                    for (int j = 0; j <= t; j++) dot_t += prow[j] * dsrow[j];
                    for (int j = 0; j <= t; j++) dsrow[j] = prow[j] * (dsrow[j] - dot_t) * inv_hd;
                    for (int j = t + 1; j < T; j++) dsrow[j] = 0.0f;
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            T, HD, T, 1.0f, dS_attn, T, K + ho, D, 0.0f, dQ + ho, D);
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            T, HD, T, 1.0f, dS_attn, T, Q + ho, D, 0.0f, dK + ho, D);
            }
            apply_rope_seq(dQ, T, H, HD, -1.0f);
            apply_rope_seq(dK, T, H, HD, -1.0f);

            matmul_tn(D, D, T, dQ, xn1, dlw + ly.wq, 1.0f);
            matmul_tn(D, D, T, dK, xn1, dlw + ly.wk, 1.0f);
            matmul_tn(D, D, T, dV, xn1, dlw + ly.wv, 1.0f);
            matmul_nn(T, D, D, dQ, lw + ly.wq, d_xn1, 0.0f);
            matmul_nn(T, D, D, dK, lw + ly.wk, d_xn1, 1.0f);
            matmul_nn(T, D, D, dV, lw + ly.wv, d_xn1, 1.0f);
            rmsnorm_bwd_seq(x_in, lw + ly.ln1, inv1, d_xn1, d_x, dlw + ly.ln1, T, D);
        } else {
            /* Exact Chunkwise-AMX BPTT through Normalized Multi-Scale GLA (C=32) */
            memset(dQ, 0, (size_t)T * D * sizeof(float));
            memset(dK, 0, (size_t)T * D * sizeof(float));
            memset(dV, 0, (size_t)T * D * sizeof(float));
            const float *dec = lw + ly.decay;
            float *ddec = dlw + ly.decay;
            const float *gkan_l = c.gla_kan ? (lw + ly.gla_kan) : NULL;
            float *dgkan_l      = c.gla_kan ? (dlw + ly.gla_kan) : NULL;
            float *d_bpre       = c.gla_delta ? (float *)calloc((size_t)T * (size_t)H, sizeof(float)) : NULL;

            if (c.gla_delta) {
                /* Exact Chunkwise BPTT through Multi-Scale Gated Delta-Rule (C=32) */
                const float beta_scale = (c.gla_delta >= 2) ? 2.0f : 1.0f;
                float *S_chunk = (float *)malloc((size_t)(HYDRA_GLA_CHUNK + 1) * (size_t)HD2 * sizeof(float));
                float *dS      = (float *)malloc((size_t)HD2 * sizeof(float));
                float *dS_prev = (float *)malloc((size_t)HD2 * sizeof(float));
                float qh_c[HYDRA_GLA_CHUNK * 64], kh_c[HYDRA_GLA_CHUNK * 64];
                float vp_c[HYDRA_GLA_CHUNK * 64], del_c[HYDRA_GLA_CHUNK * 64];
                float inv_rq_c[HYDRA_GLA_CHUNK], inv_rk_c[HYDRA_GLA_CHUNK];

                for (int h = 0; h < H; h++) {
                    int ho = h * HD;
                    float ah = sigm_(dec[h]);
                    const float *gk_h = gkan_l ? (gkan_l + (size_t)h * HYDRA_PADE_COEFFS) : NULL;
                    float *dgk_h      = dgkan_l ? (dgkan_l + (size_t)h * HYDRA_PADE_COEFFS) : NULL;
                    const float *Sh_base = Sh_l + (size_t)h * n_chunks * HD2;
                    const float *Dh_base = Dh_l + (size_t)h * T;
                    memset(dS, 0, (size_t)HD2 * sizeof(float));
                    float d_ah = 0.0f;

                    for (int ci = n_chunks - 1; ci >= 0; ci--) {
                        int t0 = ci * HYDRA_GLA_CHUNK;
                        int Lc = (t0 + HYDRA_GLA_CHUNK <= T) ? HYDRA_GLA_CHUNK : (T - t0);
                        memcpy(S_chunk, Sh_base + (size_t)ci * HD2, (size_t)HD2 * sizeof(float));

                        /* Local chunk replay forward */
                        for (int r = 0; r < Lc; r++) {
                            int t = t0 + r;
                            const float *qrow = Q    + (size_t)t * D + ho;
                            const float *krow = K    + (size_t)t * D + ho;
                            const float *vrow = Vbuf + (size_t)t * D + ho;
                            float bt = Dh_base[t];
                            float *qh  = qh_c  + r * HD;
                            float *kh  = kh_c  + r * HD;
                            float *vp  = vp_c  + r * HD;
                            float *del = del_c + r * HD;

                            float nq2 = 1e-8f, nk2 = 1e-8f;
                            for (int d = 0; d < HD; d++) {
                                float qv = delta_feat_fwd_(qrow[d], c.gla_delta, gk_h);
                                float kv = delta_feat_fwd_(krow[d], c.gla_delta, gk_h);
                                qh[d] = qv; nq2 += qv * qv;
                                kh[d] = kv; nk2 += kv * kv;
                            }
                            float irq = 1.0f / sqrtf(nq2);
                            float irk = 1.0f / sqrtf(nk2);
                            inv_rq_c[r] = irq; inv_rk_c[r] = irk;
                            for (int d = 0; d < HD; d++) { qh[d] *= irq; kh[d] *= irk; }

                            const float *S_prev = S_chunk + (size_t)r * HD2;
                            float *S_cur        = S_chunk + (size_t)(r + 1) * HD2;
                            memset(vp, 0, (size_t)HD * sizeof(float));
                            for (int i = 0; i < HD; i++) {
                                float ki = kh[i];
                                const float *Si = S_prev + i * HD;
                                for (int j = 0; j < HD; j++) vp[j] += Si[j] * ki;
                            }
                            for (int j = 0; j < HD; j++) del[j] = vrow[j] - ah * vp[j];
                            for (int i = 0; i < HD; i++) {
                                float bki = bt * kh[i];
                                const float *Sp = S_prev + i * HD;
                                float *Sc       = S_cur  + i * HD;
                                for (int j = 0; j < HD; j++) Sc[j] = ah * Sp[j] + bki * del[j];
                            }
                        }

                        /* Exact chunk BPTT backward */
                        for (int r = Lc - 1; r >= 0; r--) {
                            int t = t0 + r;
                            const float *qrow = Q  + (size_t)t * D + ho;
                            const float *krow = K  + (size_t)t * D + ho;
                            const float *dct  = dC + (size_t)t * D + ho;
                            const float *qh   = qh_c  + r * HD;
                            const float *kh   = kh_c  + r * HD;
                            const float *vp   = vp_c  + r * HD;
                            const float *del  = del_c + r * HD;
                            const float *S_prev = S_chunk + (size_t)r * HD2;
                            const float *S_cur  = S_chunk + (size_t)(r + 1) * HD2;
                            float bt = Dh_base[t];

                            float dqh[64], dkh[64], u[64], d_del[64], d_vp[64];
                            /* 1. Readout backward: c = S_cur^T @ qh */
                            for (int i = 0; i < HD; i++) {
                                const float *Sc = S_cur + i * HD;
                                dqh[i] = dot_f32_neon(Sc, dct, HD);
                                float qi = qh[i];
                                float *dSi = dS + i * HD;
                                for (int j = 0; j < HD; j++) dSi[j] += qi * dct[j];
                            }
                            /* 2. State update backward: S_cur = ah * S_prev + bt * kh * del^T */
                            memset(u, 0, (size_t)HD * sizeof(float));
                            for (int i = 0; i < HD; i++) {
                                float ki = kh[i];
                                const float *dSi = dS + i * HD;
                                const float *Spi = S_prev + i * HD;
                                float *dSpi      = dS_prev + i * HD;
                                dkh[i] = bt * dot_f32_neon(dSi, del, HD);
                                d_ah  += dot_f32_neon(dSi, Spi, HD);
                                for (int j = 0; j < HD; j++) {
                                    u[j]   += dSi[j] * ki;
                                    dSpi[j] = ah * dSi[j];
                                }
                            }
                            float d_bt = dot_f32_neon(u, del, HD);
                            float s_bt = bt / beta_scale;
                            d_bpre[(size_t)t * H + h] = d_bt * beta_scale * s_bt * (1.0f - s_bt);

                            /* 3. Delta backward: del = v - ah * vp */
                            float *dvt = dV + (size_t)t * D + ho;
                            for (int j = 0; j < HD; j++) {
                                float ddj = bt * u[j];
                                d_del[j] = ddj;
                                dvt[j]   = ddj;
                                d_ah    -= ddj * vp[j];
                                d_vp[j]  = -ah * ddj;
                            }
                            /* 4. Prediction backward: vp = S_prev^T @ kh */
                            for (int i = 0; i < HD; i++) {
                                const float *Spi = S_prev + i * HD;
                                dkh[i] += dot_f32_neon(Spi, d_vp, HD);
                                float ki = kh[i];
                                float *dSpi = dS_prev + i * HD;
                                for (int j = 0; j < HD; j++) dSpi[j] += ki * d_vp[j];
                            }
                            memcpy(dS, dS_prev, (size_t)HD2 * sizeof(float));

                            /* 5 & 6. L2-norm + Padé/ELU feature map backward */
                            float sq = dot_f32_neon(dqh, qh, HD);
                            float sk = dot_f32_neon(dkh, kh, HD);
                            float irq = inv_rq_c[r], irk = inv_rk_c[r];
                            float *dqt = dQ + (size_t)t * D + ho;
                            float *dkt = dK + (size_t)t * D + ho;
                            for (int d = 0; d < HD; d++) {
                                float dfq = (dqh[d] - sq * qh[d]) * irq;
                                float dfk = (dkh[d] - sk * kh[d]) * irk;
                                dqt[d] = delta_feat_bwd_(qrow[d], dfq, c.gla_delta, gk_h, dgk_h);
                                dkt[d] = delta_feat_bwd_(krow[d], dfk, c.gla_delta, gk_h, dgk_h);
                            }
                        }
                    }
                    ddec[h] += d_ah * ah * (1.0f - ah);
                }
                free(S_chunk); free(dS); free(dS_prev);
            } else {
            for (int h = 0; h < H; h++) {
                int ho = h * HD;
                float ah = sigm_(dec[h]);
                const float *gk_h = gkan_l ? (gkan_l + (size_t)h * HYDRA_PADE_COEFFS) : NULL;
                float *dgk_h      = dgkan_l ? (dgkan_l + (size_t)h * HYDRA_PADE_COEFFS) : NULL;
                float pow_a[HYDRA_GLA_CHUNK + 1];
                pow_a[0] = 1.0f;
                for (int r = 1; r <= HYDRA_GLA_CHUNK; r++) pow_a[r] = pow_a[r - 1] * ah;

                const float *Sh_base = Sh_l + (size_t)h * n_chunks * HD2;
                const float *Zh_base = Zh_l + (size_t)h * n_chunks * HD;
                const float *Dh_base = Dh_l + (size_t)h * T;
                float dS[64 * 64], dZ[64];
                memset(dS, 0, (size_t)HD2 * sizeof(float));
                memset(dZ, 0, (size_t)HD * sizeof(float));
                float d_ah = 0.0f;

                float fq[HYDRA_GLA_CHUNK * 64];
                float fk[HYDRA_GLA_CHUNK * 64];
                float qt_buf[HYDRA_GLA_CHUNK * 64];
                float kt_buf[HYDRA_GLA_CHUNK * 64];
                float v_buf[HYDRA_GLA_CHUNK * 64];
                float dnum[HYDRA_GLA_CHUNK * 64];
                float dden[HYDRA_GLA_CHUNK];
                float G_mat[HYDRA_GLA_CHUNK * HYDRA_GLA_CHUNK];
                float A_mat[HYDRA_GLA_CHUNK * HYDRA_GLA_CHUNK];
                float dA_mat[HYDRA_GLA_CHUNK * HYDRA_GLA_CHUNK];
                float dG_mat[HYDRA_GLA_CHUNK * HYDRA_GLA_CHUNK];
                float dQ_c[HYDRA_GLA_CHUNK * 64];
                float dK_c[HYDRA_GLA_CHUNK * 64];
                float dV_c[HYDRA_GLA_CHUNK * 64];
                float dQt[HYDRA_GLA_CHUNK * 64];
                float dKt[HYDRA_GLA_CHUNK * 64];

                for (int ci = n_chunks - 1; ci >= 0; ci--) {
                    int t0 = ci * HYDRA_GLA_CHUNK;
                    int Lc = (t0 + HYDRA_GLA_CHUNK <= T) ? HYDRA_GLA_CHUNK : (T - t0);
                    const float *Sc = Sh_base + (size_t)ci * HD2;
                    const float *Zc = Zh_base + (size_t)ci * HD;

                    for (int r = 0; r < Lc; r++) {
                        int t = t0 + r;
                        const float *qrow = Q    + (size_t)t * D + ho;
                        const float *krow = K    + (size_t)t * D + ho;
                        const float *vrow = Vbuf + (size_t)t * D + ho;
                        const float *ct   = Cbuf + (size_t)t * D + ho;
                        const float *dct  = dC   + (size_t)t * D + ho;
                        float pr = pow_a[r + 1];
                        float wr = pow_a[Lc - 1 - r];
                        float inv_den = 1.0f / Dh_base[t];
                        float *fqr = fq + r * HD;
                        float *fkr = fk + r * HD;
                        float *qtr = qt_buf + r * HD;
                        float *ktr = kt_buf + r * HD;
                        float *vr  = v_buf + r * HD;
                        float *dnr = dnum + r * HD;
                        float dd = 0.0f;
                        for (int d = 0; d < HD; d++) {
                            float qv = (gk_h ? pade_gla_phi_fwd_(qrow[d], gk_h) : phi_(qrow[d])) * inv_hd;
                            float kv = (gk_h ? pade_gla_phi_fwd_(krow[d], gk_h) : phi_(krow[d])) * inv_hd;
                            fqr[d] = qv;
                            fkr[d] = kv;
                            qtr[d] = qv * pr;
                            ktr[d] = kv * wr;
                            vr[d]  = vrow[d];
                            dnr[d] = dct[d] * inv_den;
                            dd    -= dct[d] * ct[d] * inv_den;
                        }
                        dden[r] = dd;
                    }

                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                Lc, Lc, HD, 1.0f, fq, HD, fk, HD, 0.0f, G_mat, Lc);
                    for (int r = 0; r < Lc; r++) {
                        for (int j = 0; j <= r; j++) A_mat[r * Lc + j] = G_mat[r * Lc + j] * pow_a[r - j];
                        for (int j = r + 1; j < Lc; j++) A_mat[r * Lc + j] = 0.0f;
                    }

                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                Lc, Lc, HD, 1.0f, dnum, HD, v_buf, HD, 0.0f, dA_mat, Lc);
                    for (int r = 0; r < Lc; r++) {
                        float dd = dden[r];
                        for (int j = 0; j <= r; j++) {
                            float da = dA_mat[r * Lc + j] + dd;
                            dG_mat[r * Lc + j] = da * pow_a[r - j];
                            if (r > j) {
                                d_ah += da * G_mat[r * Lc + j] * (float)(r - j) * pow_a[r - j - 1];
                            }
                        }
                        for (int j = r + 1; j < Lc; j++) dG_mat[r * Lc + j] = 0.0f;
                    }

                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                Lc, HD, Lc, 1.0f, A_mat, Lc, dnum, HD, 0.0f, dV_c, HD);
                    if (ci < n_chunks - 1) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    Lc, HD, HD, 1.0f, kt_buf, HD, dS, HD, 1.0f, dV_c, HD);
                    }

                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                Lc, HD, Lc, 1.0f, dG_mat, Lc, fk, HD, 0.0f, dQ_c, HD);
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                Lc, HD, Lc, 1.0f, dG_mat, Lc, fq, HD, 0.0f, dK_c, HD);

                    if (ci > 0) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    Lc, HD, HD, 1.0f, dnum, HD, Sc, HD, 0.0f, dQt, HD);
                        for (int r = 0; r < Lc; r++) {
                            float dd = dden[r];
                            float pr = pow_a[r + 1];
                            float dpr = (float)(r + 1) * pow_a[r];
                            float *dqtr = dQt + r * HD;
                            float *dqcr = dQ_c + r * HD;
                            const float *fqr = fq + r * HD;
                            float dot_q = 0.0f;
                            for (int i = 0; i < HD; i++) {
                                float v = dqtr[i] + dd * Zc[i];
                                dqcr[i] += pr * v;
                                dot_q += v * fqr[i];
                            }
                            d_ah += dpr * dot_q;
                        }
                    }

                    if (ci < n_chunks - 1) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    Lc, HD, HD, 1.0f, v_buf, HD, dS, HD, 0.0f, dKt, HD);
                        for (int r = 0; r < Lc; r++) {
                            float wr = pow_a[Lc - 1 - r];
                            float *dktr = dKt + r * HD;
                            float *dkcr = dK_c + r * HD;
                            const float *fkr = fk + r * HD;
                            float dot_k = 0.0f;
                            for (int i = 0; i < HD; i++) {
                                float v = dktr[i] + dZ[i];
                                dkcr[i] += wr * v;
                                dot_k += v * fkr[i];
                            }
                            if (r < Lc - 1) {
                                d_ah += (float)(Lc - 1 - r) * pow_a[Lc - 2 - r] * dot_k;
                            }
                        }
                    }

                    for (int r = 0; r < Lc; r++) {
                        int t = t0 + r;
                        const float *qrow = Q + (size_t)t * D + ho;
                        const float *krow = K + (size_t)t * D + ho;
                        float *dqt = dQ + (size_t)t * D + ho;
                        float *dkt = dK + (size_t)t * D + ho;
                        float *dvt = dV + (size_t)t * D + ho;
                        const float *dqcr = dQ_c + r * HD;
                        const float *dkcr = dK_c + r * HD;
                        const float *dvcr = dV_c + r * HD;
                        if (gk_h) {
                            for (int i = 0; i < HD; i++) {
                                dqt[i] += pade_gla_phi_bwd_(qrow[i], dqcr[i] * inv_hd, gk_h, dgk_h);
                                dkt[i] += pade_gla_phi_bwd_(krow[i], dkcr[i] * inv_hd, gk_h, dgk_h);
                                dvt[i] += dvcr[i];
                            }
                        } else {
                            for (int i = 0; i < HD; i++) {
                                dqt[i] += dqcr[i] * phi_g_(qrow[i]) * inv_hd;
                                dkt[i] += dkcr[i] * phi_g_(krow[i]) * inv_hd;
                                dvt[i] += dvcr[i];
                            }
                        }
                    }

                    if (ci > 0) {
                        float aL = pow_a[Lc];
                        float daL = (float)Lc * pow_a[Lc - 1];
                        float ds_sc = dot_f32_neon(dS, Sc, HD2) + dot_f32_neon(dZ, Zc, HD);
                        d_ah += daL * ds_sc;

                        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                    HD, HD, Lc, 1.0f, qt_buf, HD, dnum, HD, aL, dS, HD);
                        for (int i = 0; i < HD; i++) {
                            float acc = aL * dZ[i];
                            for (int r = 0; r < Lc; r++) acc += dden[r] * qt_buf[r * HD + i];
                            dZ[i] = acc;
                        }
                    }
                }
                ddec[h] += d_ah * ah * (1.0f - ah);
            }
            }

            /* Q, K, V projections backward via AMX BLAS -> d_xc */
            matmul_tn(D, D, T, dQ, xc, dlw + ly.wq, 1.0f);
            matmul_tn(D, D, T, dK, xc, dlw + ly.wk, 1.0f);
            matmul_tn(D, D, T, dV, xc, dlw + ly.wv, 1.0f);
            matmul_nn(T, D, D, dQ, lw + ly.wq, d_xc, 0.0f);
            matmul_nn(T, D, D, dK, lw + ly.wk, d_xc, 1.0f);
            matmul_nn(T, D, D, dV, lw + ly.wv, d_xc, 1.0f);

            if (c.gla_delta) {
                float *dbb = dlw + ly.b_beta;
                for (int t = 0; t < T; t++) {
                    const float *dbr = d_bpre + (size_t)t * H;
                    for (int h = 0; h < H; h++) dbb[h] += dbr[h];
                }
                matmul_tn(H, D, T, d_bpre, xc, dlw + ly.w_beta, 1.0f);
                matmul_nn(T, D, H, d_bpre, lw + ly.w_beta, d_xc, 1.0f);
                free(d_bpre);
            }

            /* DilConv backward (with direct skip from d_x!) -> d_xn1 -> RMSNorm1 -> d_x */
            memset(d_xn1, 0, (size_t)T * D * sizeof(float));
            const float *cw = lw + ly.conv;
            float *dcw = dlw + ly.conv;
            for (int t = 0; t < T; t++) {
                const float *dxct = d_xc + (size_t)t * D;
                const float *dmix = d_x  + (size_t)t * D;
                const float *cpt  = cpre + (size_t)t * D;
                for (int d = 0; d < D; d++) {
                    d_xn1[(size_t)t * D + d] += dxct[d];
                    float dcp = (dxct[d] + dmix[d]) * softsign_g_(cpt[d]);
                    for (int k = 0; k < HYDRA_N_TAPS; k++) {
                        int p = t - TAPS[k];
                        if (p >= 0) {
                            dcw[(size_t)k * D + d] += dcp * xn1[(size_t)p * D + d];
                            d_xn1[(size_t)p * D + d] += dcp * cw[(size_t)k * D + d];
                        }
                    }
                }
            }
            rmsnorm_bwd_seq(x_in, lw + ly.ln1, inv1, d_xn1, d_x, dlw + ly.ln1, T, D);
        }

        /* Backward through Inkling Cross-Pass Gate if step s was a loop entry */
        int kpass = loop_entry_pass(c, s);
        if (kpass > 0) {
            const float *prev_save = a->pass_prev + (size_t)(kpass - 1) * T * D;
            const float *h_base    = a->x_in + (size_t)c.n_prelude * T * D;
            const float *g_raw     = m->w + m->off_loop_gates + (size_t)(kpass - 1) * D;
            float       *dg_raw    = grad_out + m->off_loop_gates + (size_t)(kpass - 1) * D;
            float gv[512], gd[512];
            for (int d = 0; d < D; d++) {
                float g = sigm_(g_raw[d]);
                gv[d] = g;
                gd[d] = g * (1.0f - g);
            }
            for (int t = 0; t < T; t++) {
                float *dxt = d_x + (size_t)t * D;
                float *dhb = d_h_base + (size_t)t * D;
                const float *xp = prev_save + (size_t)t * D;
                const float *hb = h_base + (size_t)t * D;
                for (int d = 0; d < D; d++) {
                    float dy = dxt[d];
                    float g = gv[d];
                    dg_raw[d] += dy * (xp[d] - hb[d]) * gd[d];
                    dhb[d]    += (1.0f - g) * dy;
                    dxt[d]     = g * dy;
                }
            }
        }
        if (c.n_loops > 1 && s == c.n_prelude) {
            for (size_t i = 0; i < (size_t)T * D; i++) d_x[i] += d_h_base[i];
        }
    }

    /* 6. Embeddings backward */
    float *dtok = grad_out + m->off_tok_emb;
    float *dpos = grad_out + m->off_pos_emb;
    for (int t = 0; t < T; t++) {
        int tok = tokens[t] % V;
        float *dte = dtok + (size_t)tok * D;
        const float *dxt = d_x + (size_t)t * D;
        if (c.no_pos_emb) {
            for (int d = 0; d < D; d++) dte[d] += dxt[d];
        } else {
            float *dpe = dpos + (size_t)t * D;
            for (int d = 0; d < D; d++) { dte[d] += dxt[d]; dpe[d] += dxt[d]; }
        }
    }
    return loss;
}

float hydra_forward_backward(
    const HydraModel *m,
    HydraActs *a,
    const uint8_t *tokens,
    float *grad_out,
    float grad_scale
) {
    return (float)hydra_forward_backward_f64(m, a, tokens, NULL, grad_out, grad_scale);
}

float hydra_forward_backward_masked(
    const HydraModel *m,
    HydraActs *a,
    const uint8_t *tokens,
    const float *loss_mask,
    float *grad_out,
    float grad_scale
) {
    return (float)hydra_forward_backward_f64(m, a, tokens, loss_mask, grad_out, grad_scale);
}

/* ---- Autoregressive Single-Token Decode (O(1) GLA + Optional 1-in-N KV-Cache + FP32/INT8/INT4 L2 Experts!) ---- */
HydraDecodeState *hydra_decode_state_create_ctx(const HydraModel *m, int max_ctx) {
    HydraConfig c = normalize_loop_cfg(m->cfg);
    HydraDecodeState *st = (HydraDecodeState *)calloc(1, sizeof(HydraDecodeState));
    st->n_layers = hydra_effective_layers(c);
    st->d_model  = c.d_model;
    st->n_heads  = c.n_heads;
    st->head_dim = c.d_model / c.n_heads;
    st->max_ctx  = max_ctx > 0 ? max_ctx : c.seq_len;
    st->layer_state_floats = (size_t)HYDRA_RING_SZ * st->d_model
                           + (size_t)st->n_heads * st->head_dim * st->head_dim
                           + (size_t)st->n_heads * st->head_dim;

    int gc = 0, ac = 0;
    for (int s = 0; s < st->n_layers; s++) {
        if (hydra_is_attn_step(c, s)) st->step_slot[s] = ac++;
        else st->step_slot[s] = gc++;
    }
    st->n_gla_steps  = gc;
    st->n_attn_steps = ac;

    size_t gla_bytes = (size_t)gc * st->layer_state_floats * sizeof(float);
    size_t kv_bytes  = 2 * (size_t)ac * (size_t)st->max_ctx * (size_t)st->d_model * sizeof(float);
    if (gc > 0) st->buf = (float *)calloc((size_t)gc * st->layer_state_floats, sizeof(float));
    if (ac > 0) {
        size_t kv_elems = (size_t)ac * (size_t)st->max_ctx * (size_t)st->d_model;
        st->k_cache = (float *)calloc(kv_elems, sizeof(float));
        st->v_cache = (float *)calloc(kv_elems, sizeof(float));
    }
    st->total_bytes = gla_bytes + kv_bytes;
    return st;
}

HydraDecodeState *hydra_decode_state_create(const HydraModel *m) {
    return hydra_decode_state_create_ctx(m, m->cfg.seq_len);
}

void hydra_decode_state_reset(HydraDecodeState *st) {
    if (st->buf && st->n_gla_steps > 0) {
        memset(st->buf, 0, (size_t)st->n_gla_steps * st->layer_state_floats * sizeof(float));
    }
    if (st->k_cache && st->n_attn_steps > 0) {
        size_t kv_elems = (size_t)st->n_attn_steps * (size_t)st->max_ctx * (size_t)st->d_model;
        memset(st->k_cache, 0, kv_elems * sizeof(float));
        memset(st->v_cache, 0, kv_elems * sizeof(float));
    }
}

void hydra_decode_state_free(HydraDecodeState *st) {
    if (!st) return;
    free(st->buf);
    free(st->k_cache);
    free(st->v_cache);
    free(st);
}

void hydra_decode_step(
    const HydraModel *m,
    HydraDecodeState *st,
    uint8_t token,
    int pos,
    int quant_mode,
    float *logits_out
) {
    const HydraConfig c = normalize_loop_cfg(m->cfg);
    const HydraLayerLayout ly = m->layer_lay;
    const int D = c.d_model, H = c.n_heads, HD = D / H, HD2 = HD * HD;
    const int E = c.n_experts, EH = c.exp_h, GH = c.gpu_h, V = c.vocab_size;
    const int NE = hydra_effective_layers(c);
    const float inv_hd = 1.0f / sqrtf((float)HD);

    float x[512], h_base[512], xn1[512], xc[512], q[512], kv[512], vv[512], ctx[512], mid[512], xm[512], ga[1024];
    float scores_stack[4096];
    float *scores = (pos < 4096) ? scores_stack : (float *)malloc((size_t)(pos + 1) * sizeof(float));

    int tok = token % V;
    const float *te = m->w + m->off_tok_emb + (size_t)tok * D;
    if (c.no_pos_emb) {
        memcpy(x, te, (size_t)D * sizeof(float));
    } else {
        int p_clamped = pos < c.seq_len ? pos : (c.seq_len - 1);
        const float *pe = m->w + m->off_pos_emb + (size_t)p_clamped * D;
        for (int d = 0; d < D; d++) x[d] = te[d] + pe[d];
    }

    for (int s = 0; s < NE; s++) {
        if (s == c.n_prelude) memcpy(h_base, x, (size_t)D * sizeof(float));
        int kpass = loop_entry_pass(c, s);
        if (kpass > 0) {
            const float *g_raw = m->w + m->off_loop_gates + (size_t)(kpass - 1) * D;
            for (int d = 0; d < D; d++) {
                float g = sigm_(g_raw[d]);
                x[d] = (1.0f - g) * h_base[d] + g * x[d];
            }
        }
        int l = exec_layer_idx(c, s);
        const float *lw = m->w + m->off_layers + (size_t)l * ly.total;
        int slot_idx = st->step_slot[s];

        rmsnorm_fwd_seq(x, lw + ly.ln1, xn1, NULL, 1, D);
        const float *wq = lw + ly.wq, *wk = lw + ly.wk, *wv = lw + ly.wv, *wo = lw + ly.wo;

        if (hydra_is_attn_step(c, s)) {
            /* Hybrid 1-in-N Global RoPE Causal Attention decode */
            for (int o = 0; o < D; o++) {
                q[o]  = dot_f32_neon(wq + (size_t)o * D, xn1, D);
                kv[o] = dot_f32_neon(wk + (size_t)o * D, xn1, D);
                vv[o] = dot_f32_neon(wv + (size_t)o * D, xn1, D);
            }
            apply_rope_vec(q,  pos, H, HD, +1.0f);
            apply_rope_vec(kv, pos, H, HD, +1.0f);

            float *kc_l = st->k_cache + (size_t)slot_idx * st->max_ctx * D;
            float *vc_l = st->v_cache + (size_t)slot_idx * st->max_ctx * D;
            int kpos = pos < st->max_ctx ? pos : (st->max_ctx - 1);
            int attend_len = kpos + 1;
            memcpy(kc_l + (size_t)kpos * D, kv, (size_t)D * sizeof(float));
            memcpy(vc_l + (size_t)kpos * D, vv, (size_t)D * sizeof(float));

            for (int h = 0; h < H; h++) {
                int ho = h * HD;
                const float *qh = q + ho;
                float mx = -1e30f;
                for (int j = 0; j < attend_len; j++) {
                    float sc = dot_f32_neon(qh, kc_l + (size_t)j * D + ho, HD) * inv_hd;
                    scores[j] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (int j = 0; j < attend_len; j++) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
                float inv_s = 1.0f / sum;
                float *ch = ctx + ho;
                memset(ch, 0, (size_t)HD * sizeof(float));
                for (int j = 0; j < attend_len; j++) {
                    float p = scores[j] * inv_s;
                    const float *vs = vc_l + (size_t)j * D + ho;
                    for (int d = 0; d < HD; d++) ch[d] += p * vs[d];
                }
            }
            for (int o = 0; o < D; o++) {
                mid[o] = x[o] + dot_f32_neon(wo + (size_t)o * D, ctx, D);
                x[o] = mid[o];
            }
        } else {
            /* O(1) HYDRA-UMA v2: Ring-Buffer DilConv + Normalized Multi-Scale GLA */
            float *lstate = st->buf + (size_t)slot_idx * st->layer_state_floats;
            float *ring  = lstate;
            float *S_all = ring + (size_t)HYDRA_RING_SZ * D;
            float *Z_all = S_all + (size_t)H * HD2;

            int cur = pos % HYDRA_RING_SZ;
            memcpy(ring + (size_t)cur * D, xn1, (size_t)D * sizeof(float));
            const float *cw = lw + ly.conv;
            for (int d = 0; d < D; d++) {
                float acc = 0.0f;
                for (int k = 0; k < HYDRA_N_TAPS; k++) {
                    if (pos >= TAPS[k]) {
                        int slot = (pos - TAPS[k]) % HYDRA_RING_SZ;
                        acc += cw[(size_t)k * D + d] * ring[(size_t)slot * D + d];
                    }
                }
                xc[d] = xn1[d] + softsign_(acc);
            }

            for (int o = 0; o < D; o++) {
                q[o]  = dot_f32_neon(wq + (size_t)o * D, xc, D);
                kv[o] = dot_f32_neon(wk + (size_t)o * D, xc, D);
                vv[o] = dot_f32_neon(wv + (size_t)o * D, xc, D);
            }

            const float *dec = lw + ly.decay;
            const float *gkan_l = c.gla_kan ? (lw + ly.gla_kan) : NULL;
            if (c.gla_delta) {
                const float *w_beta = lw + ly.w_beta;
                const float *b_beta = lw + ly.b_beta;
                const float beta_scale = (c.gla_delta >= 2) ? 2.0f : 1.0f;
                for (int h = 0; h < H; h++) {
                    int ho = h * HD;
                    float ah = sigm_(dec[h]);
                    float bt = beta_scale * sigm_(dot_f32_neon(w_beta + (size_t)h * D, xc, D) + b_beta[h]);
                    const float *gk_h = gkan_l ? (gkan_l + (size_t)h * HYDRA_PADE_COEFFS) : NULL;
                    float *S = S_all + (size_t)h * HD2;
                    float fq[64], fk[64], vp[64], del[64];
                    float nq2 = 1e-8f, nk2 = 1e-8f;
                    for (int d = 0; d < HD; d++) {
                        float qval = delta_feat_fwd_(q[ho + d], c.gla_delta, gk_h);
                        float kval = delta_feat_fwd_(kv[ho + d], c.gla_delta, gk_h);
                        fq[d] = qval; nq2 += qval * qval;
                        fk[d] = kval; nk2 += kval * kval;
                    }
                    float inv_rq = 1.0f / sqrtf(nq2);
                    float inv_rk = 1.0f / sqrtf(nk2);
                    for (int d = 0; d < HD; d++) { fq[d] *= inv_rq; fk[d] *= inv_rk; }
                    memset(vp, 0, (size_t)HD * sizeof(float));
                    for (int i = 0; i < HD; i++) {
                        float ki = fk[i];
                        const float *Si = S + i * HD;
                        for (int j = 0; j < HD; j++) vp[j] += Si[j] * ki;
                    }
                    for (int j = 0; j < HD; j++) del[j] = vv[ho + j] - ah * vp[j];
                    float *ch = ctx + ho;
                    memset(ch, 0, (size_t)HD * sizeof(float));
                    for (int i = 0; i < HD; i++) {
                        float bki = bt * fk[i];
                        float qi  = fq[i];
                        float *Si = S + i * HD;
                        for (int j = 0; j < HD; j++) {
                            float snew = ah * Si[j] + bki * del[j];
                            Si[j] = snew;
                            ch[j] += qi * snew;
                        }
                    }
                }
            } else {
            for (int h = 0; h < H; h++) {
                int ho = h * HD;
                float ah = sigm_(dec[h]);
                const float *gk_h = gkan_l ? (gkan_l + (size_t)h * HYDRA_PADE_COEFFS) : NULL;
                float *S = S_all + (size_t)h * HD2;
                float *Z = Z_all + (size_t)h * HD;
                float fq[64], fk[64];
                for (int d = 0; d < HD; d++) {
                    fq[d] = (gk_h ? pade_gla_phi_fwd_(q[ho + d], gk_h)  : phi_(q[ho + d]))  * inv_hd;
                    fk[d] = (gk_h ? pade_gla_phi_fwd_(kv[ho + d], gk_h) : phi_(kv[ho + d])) * inv_hd;
                }
                for (int i = 0; i < HD; i++) {
                    float ki = fk[i];
                    Z[i] = ah * Z[i] + ki;
                    float *Si = S + i * HD;
                    for (int j = 0; j < HD; j++) Si[j] = ah * Si[j] + ki * vv[ho + j];
                }
                float inv_den = 1.0f / (1e-4f + dot_f32_neon(fq, Z, HD));
                for (int j = 0; j < HD; j++) {
                    float acc = 0.0f;
                    for (int i = 0; i < HD; i++) acc += fq[i] * S[i * HD + j];
                    ctx[ho + j] = acc * inv_den;
                }
            }
            }

            for (int o = 0; o < D; o++) {
                float gla_o = dot_f32_neon(wo + (size_t)o * D, ctx, D);
                mid[o] = x[o] + (xc[o] - xn1[o]) + gla_o;
                x[o] = mid[o];
            }
        }

        rmsnorm_fwd_seq(mid, lw + ly.ln2, xm, NULL, 1, D);

        /* Branch A (CPU L2): Top-2-of-16 ReLU^2 Micro-MoE (FP32 / INT8 / INT4 / Mixed 4-8 NEON!) */
        const float *rtr = lw + ly.router;
        int e0 = 0, e1 = 1;
        float s0 = -1e30f, s1 = -1e30f;
        for (int e = 0; e < E; e++) {
            float sc = dot_f32_neon(rtr + (size_t)e * D, xm, D);
            if (sc > s0) { s1 = s0; e1 = e0; s0 = sc; e0 = e; }
            else if (sc > s1) { s1 = sc; e1 = e; }
        }
        float mx = s0 > s1 ? s0 : s1;
        float w0 = expf(s0 - mx), w1 = expf(s1 - mx);
        float inv_w = 1.0f / (w0 + w1);
        w0 *= inv_w; w1 *= inv_w;
        int exps[2] = {e0, e1};
        float ews[2] = {w0, w1};

        int layer_q = HYDRA_QUANT_FP32;
        if (quant_mode == HYDRA_QUANT_INT4 && m->q4) layer_q = HYDRA_QUANT_INT4;
        else if (quant_mode == HYDRA_QUANT_MIXED_4_8 && m->q4 && m->q8) {
            /* Inkling 2 style: INT4 for early/middle layers, INT8 for final layer */
            layer_q = (s < NE - 1) ? HYDRA_QUANT_INT4 : HYDRA_QUANT_INT8;
        } else if (quant_mode == HYDRA_QUANT_INT8 && m->q8) {
            layer_q = HYDRA_QUANT_INT8;
        }

        const int in_e = (c.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * D) : D;
        const int g_sz = (is_fwht_mode_(c.kan_mode) ? D : EH) / HYDRA_KAN_GROUPS;
        const float *kan_l = has_pade_experts_(c.kan_mode) ? (lw + ly.kan) : NULL;
        float cheb_in[1536];
        const float *exp_in = xm;
        if (c.kan_mode == HYDRA_KAN_CHEBY3) {
            cheby3_encode_vec(xm, cheb_in, D);
            exp_in = cheb_in;
        }

        if (c.kan_mode == HYDRA_KAN_SOLR_PADE) {
            const float *fd_l = lw + ly.fwht_d;
            const float *ew1 = lw + ly.ew1, *ew2 = lw + ly.ew2;
            float zbuf[512], hbuf[512], a_lr[128];
            for (int k = 0; k < 2; k++) {
                int e = exps[k];
                float ew = ews[k];
                const float *s1 = fd_l + (size_t)e * 3 * D;
                const float *s2 = s1 + D, *s3 = s2 + D;
                const float *w1e = ew1 + (size_t)e * EH * D;
                const float *w2e = ew2 + (size_t)e * D * EH;
                const float *kane = kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                for (int d = 0; d < D; d++) zbuf[d] = s1[d] * xm[d];
                fwht_inplace(zbuf, D);
                for (int d = 0; d < D; d++) {
                    float a_v = pade_fwd_(zbuf[d], kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                    hbuf[d] = s2[d] * a_v;
                }
                fwht_inplace(hbuf, D);
                for (int h = 0; h < EH; h++) {
                    float v = dot_f32_neon(w1e + (size_t)h * D, xm, D);
                    a_lr[h] = pade_fwd_(v, kane + (size_t)(h & 3) * HYDRA_PADE_COEFFS);
                }
                for (int d = 0; d < D; d++) {
                    float y_lr = dot_f32_neon(w2e + (size_t)d * EH, a_lr, EH);
                    x[d] += ew * (s3[d] * hbuf[d] + y_lr);
                }
            }
        } else if (c.kan_mode == HYDRA_KAN_DYN_PADE) {
            const float *ew1 = lw + ly.ew1;
            float ubuf[512], zbuf[512], pbuf[512], hbuf[512];
            for (int k = 0; k < 2; k++) {
                int e = exps[k];
                float ew = ews[k];
                const float *base_d = ew1 + (size_t)e * 6 * D;
                const float *s1 = base_d, *s4 = base_d + D, *s2 = base_d + 2 * D,
                            *s5 = base_d + 3 * D, *s3 = base_d + 4 * D, *sg = base_d + 5 * D;
                const float *kane = kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                for (int d = 0; d < D; d++) ubuf[d] = s1[d] * xm[d];
                fwht_inplace(ubuf, D);
                for (int d = 0; d < D; d++) zbuf[d] = s4[d] * ubuf[d];
                fwht_inplace(zbuf, D);
                for (int d = 0; d < D; d++) {
                    float g_ctx = sg[d] * ubuf[d];
                    float a_v = dyn_pade_fwd_(zbuf[d], g_ctx, kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                    pbuf[d] = s2[d] * a_v;
                }
                fwht_inplace(pbuf, D);
                for (int d = 0; d < D; d++) hbuf[d] = s5[d] * pbuf[d];
                fwht_inplace(hbuf, D);
                for (int d = 0; d < D; d++) x[d] += ew * (s3[d] * hbuf[d]);
            }
        } else if (c.kan_mode == HYDRA_KAN_FWHT2_PADE) {
            const float *ew1 = lw + ly.ew1;
            float ubuf[512], zbuf[512], pbuf[512], hbuf[512];
            for (int k = 0; k < 2; k++) {
                int e = exps[k];
                float ew = ews[k];
                const float *base_d = ew1 + (size_t)e * 5 * D;
                const float *s1 = base_d, *s4 = base_d + D, *s2 = base_d + 2 * D, *s5 = base_d + 3 * D, *s3 = base_d + 4 * D;
                const float *kane = kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
                for (int d = 0; d < D; d++) ubuf[d] = s1[d] * xm[d];
                fwht_inplace(ubuf, D);
                for (int d = 0; d < D; d++) zbuf[d] = s4[d] * ubuf[d];
                fwht_inplace(zbuf, D);
                for (int d = 0; d < D; d++) {
                    float a_v = pade_fwd_(zbuf[d], kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                    pbuf[d] = s2[d] * a_v;
                }
                fwht_inplace(pbuf, D);
                for (int d = 0; d < D; d++) hbuf[d] = s5[d] * pbuf[d];
                fwht_inplace(hbuf, D);
                for (int d = 0; d < D; d++) x[d] += ew * (s3[d] * hbuf[d]);
            }
        } else if (c.kan_mode == HYDRA_KAN_FWHT_RELU2 || c.kan_mode == HYDRA_KAN_FWHT_PADE) {
            const float *ew1 = lw + ly.ew1;
            float zbuf[512], hbuf[512];
            for (int k = 0; k < 2; k++) {
                int e = exps[k];
                float ew = ews[k];
                const float *s1 = ew1 + (size_t)e * 3 * D;
                const float *s2 = s1 + D;
                const float *s3 = s2 + D;
                const float *kane = kan_l ? (kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : NULL;
                for (int d = 0; d < D; d++) zbuf[d] = s1[d] * xm[d];
                fwht_inplace(zbuf, D);
                if (c.kan_mode == HYDRA_KAN_FWHT_PADE) {
                    for (int d = 0; d < D; d++) {
                        float a_v = pade_fwd_(zbuf[d], kane + (size_t)(d / g_sz) * HYDRA_PADE_COEFFS);
                        hbuf[d] = s2[d] * a_v;
                    }
                } else {
                    for (int d = 0; d < D; d++) {
                        float v = zbuf[d];
                        float a_v = v > 0.0f ? (v * v) : 0.0f;
                        hbuf[d] = s2[d] * a_v;
                    }
                }
                fwht_inplace(hbuf, D);
                for (int d = 0; d < D; d++) x[d] += ew * (s3[d] * hbuf[d]);
            }
        } else if (layer_q == HYDRA_QUANT_INT4) {
            size_t g1 = (size_t)(in_e / HYDRA_Q4_GROUP);
            size_t g2 = (size_t)(EH / HYDRA_Q4_GROUP);
            const uint8_t  *q1_l = m->q4->ew1_q4 + (size_t)l * E * EH * (in_e / 2);
            const _Float16 *s1_l = m->q4->ew1_s  + (size_t)l * E * EH * g1;
            const uint8_t  *q2_l = m->q4->ew2_q4 + (size_t)l * E * D * (EH / 2);
            const _Float16 *s2_l = m->q4->ew2_s  + (size_t)l * E * D * g2;
            for (int k = 0; k < 2; k++) {
                int e = exps[k];
                float ew = ews[k];
                const uint8_t  *q1e = q1_l + (size_t)e * EH * (in_e / 2);
                const _Float16 *s1e = s1_l + (size_t)e * EH * g1;
                const uint8_t  *q2e = q2_l + (size_t)e * D * (EH / 2);
                const _Float16 *s2e = s2_l + (size_t)e * D * g2;
                const float *kane = kan_l ? (kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : NULL;
                float act[128];
                for (int h = 0; h < EH; h++) {
                    float v = dot_i4_f32_neon(q1e + (size_t)h * (in_e / 2), s1e + (size_t)h * g1, exp_in, in_e);
                    if (c.kan_mode == HYDRA_KAN_GR_PADE) act[h] = pade_fwd_(v, kane + (size_t)(h / g_sz) * HYDRA_PADE_COEFFS);
                    else if (c.kan_mode == HYDRA_KAN_CHEBY3) act[h] = silu_(v);
                    else act[h] = v > 0.0f ? (v * v) : 0.0f;
                }
                for (int d = 0; d < D; d++) {
                    float v = dot_i4_f32_neon(q2e + (size_t)d * (EH / 2), s2e + (size_t)d * g2, act, EH);
                    x[d] += ew * v;
                }
            }
        } else if (layer_q == HYDRA_QUANT_INT8) {
            const int8_t *q1_l = m->q8->ew1_q + (size_t)l * E * EH * in_e;
            const float  *s1_l = m->q8->ew1_s + (size_t)l * E * EH;
            const int8_t *q2_l = m->q8->ew2_q + (size_t)l * E * D * EH;
            const float  *s2_l = m->q8->ew2_s + (size_t)l * E * D;
            for (int k = 0; k < 2; k++) {
                int e = exps[k];
                float ew = ews[k];
                const int8_t *q1e = q1_l + (size_t)e * EH * in_e;
                const float  *s1e = s1_l + (size_t)e * EH;
                const int8_t *q2e = q2_l + (size_t)e * D * EH;
                const float  *s2e = s2_l + (size_t)e * D;
                const float *kane = kan_l ? (kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : NULL;
                float act[128];
                for (int h = 0; h < EH; h++) {
                    float v = dot_i8_f32_neon(q1e + (size_t)h * in_e, s1e[h], exp_in, in_e);
                    if (c.kan_mode == HYDRA_KAN_GR_PADE) act[h] = pade_fwd_(v, kane + (size_t)(h / g_sz) * HYDRA_PADE_COEFFS);
                    else if (c.kan_mode == HYDRA_KAN_CHEBY3) act[h] = silu_(v);
                    else act[h] = v > 0.0f ? (v * v) : 0.0f;
                }
                for (int d = 0; d < D; d++) {
                    float v = dot_i8_f32_neon(q2e + (size_t)d * EH, s2e[d], act, EH);
                    x[d] += ew * v;
                }
            }
        } else {
            const float *ew1 = lw + ly.ew1, *ew2 = lw + ly.ew2;
            for (int k = 0; k < 2; k++) {
                int e = exps[k];
                float ew = ews[k];
                const float *w1e = ew1 + (size_t)e * EH * in_e;
                const float *w2e = ew2 + (size_t)e * D * EH;
                const float *kane = kan_l ? (kan_l + (size_t)e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS) : NULL;
                float act[128];
                for (int h = 0; h < EH; h++) {
                    float v = dot_f32_neon(w1e + (size_t)h * in_e, exp_in, in_e);
                    if (c.kan_mode == HYDRA_KAN_GR_PADE) act[h] = pade_fwd_(v, kane + (size_t)(h / g_sz) * HYDRA_PADE_COEFFS);
                    else if (c.kan_mode == HYDRA_KAN_CHEBY3) act[h] = silu_(v);
                    else act[h] = v > 0.0f ? (v * v) : 0.0f;
                }
                for (int d = 0; d < D; d++) {
                    x[d] += ew * dot_f32_neon(w2e + (size_t)d * EH, act, EH);
                }
            }
        }

        /* Branch B (Shared Dense SiLU FFN) */
        if (GH > 0) {
            const float *gw1 = lw + ly.gw1, *gw2 = lw + ly.gw2;
            for (int h = 0; h < GH; h++) ga[h] = silu_(dot_f32_neon(gw1 + (size_t)h * D, xm, D));
            for (int d = 0; d < D; d++) x[d] += dot_f32_neon(gw2 + (size_t)d * GH, ga, GH);
        }

        /* Breakthrough #2: Implicit Padé (1,1) Depth Integrator */
        if (c.implicit_pade_res) {
            const float *ir = lw + ly.imp_res;
            for (int d = 0; d < D; d++) {
                float u = x[d];
                float cd = 0.25f * sigm_(ir[d]);
                x[d] = u / (1.0f + cd * sqrtf(u * u + 1e-4f));
            }
        }
    }

    rmsnorm_fwd_seq(x, m->w + m->off_lnf, xn1, NULL, 1, D);
    const float *head = m->w + m->off_head;
    for (int v = 0; v < V; v++) logits_out[v] = dot_f32_neon(head + (size_t)v * D, xn1, D);
    if (scores != scores_stack) free(scores);
}

/* ---- Built-in Verification Gates (Causality + Prefill == Decode + Gradient Check) ---- */
int hydra_run_self_tests(const HydraModel *m) {
    const HydraConfig c = m->cfg;
    const HydraLayerLayout ly = m->layer_lay;
    const int T = c.seq_len, V = c.vocab_size;
    HydraActs *a = hydra_acts_create(c);
    uint8_t *toks = (uint8_t *)malloc((size_t)(T + 1));
    uint32_t rng = 123456u;
    for (int i = 0; i <= T; i++) toks[i] = (uint8_t)(32 + (lcg_u32(&rng) % 90));

    /* Gate A: Prefill == Autoregressive Step-by-Step Decode Equivalence across ALL layers! */
    float *probs_prefill = (float *)malloc((size_t)T * V * sizeof(float));
    hydra_forward_backward(m, a, toks, NULL, 0.0f);
    for (int t = 0; t < T; t++) {
        float *lt = a->logits + (size_t)t * V;
        float sum = 0.0f;
        for (int v = 0; v < V; v++) sum += lt[v];
        for (int v = 0; v < V; v++) probs_prefill[(size_t)t * V + v] = lt[v] / sum;
    }

    /* Gate B: Strict Causality (perturbing token at T/2 must NOT change probabilities for t < T/2) */
    uint8_t *toks_pert = (uint8_t *)malloc((size_t)(T + 1));
    memcpy(toks_pert, toks, (size_t)(T + 1));
    toks_pert[T / 2] = (uint8_t)((toks[T / 2] + 17) % V);
    hydra_forward_backward(m, a, toks_pert, NULL, 0.0f);
    float max_causal_leak = 0.0f;
    for (int t = 0; t < T / 2; t++) {
        float *lt = a->logits + (size_t)t * V;
        float sum = 0.0f;
        for (int v = 0; v < V; v++) sum += lt[v];
        for (int v = 0; v < V; v++) {
            float diff = fabsf((lt[v] / sum) - probs_prefill[(size_t)t * V + v]);
            if (diff > max_causal_leak) max_causal_leak = diff;
        }
    }
    free(toks_pert);

    HydraDecodeState *st = hydra_decode_state_create(m);
    float *step_logits = (float *)malloc((size_t)V * sizeof(float));
    float max_prob_diff = 0.0f;
    for (int t = 0; t < T; t++) {
        hydra_decode_step(m, st, toks[t], t, 0, step_logits);
        float mx = -1e30f;
        for (int v = 0; v < V; v++) if (step_logits[v] > mx) mx = step_logits[v];
        float sum = 0.0f;
        for (int v = 0; v < V; v++) { step_logits[v] = expf(step_logits[v] - mx); sum += step_logits[v]; }
        for (int v = 0; v < V; v++) {
            float diff = fabsf((step_logits[v] / sum) - probs_prefill[(size_t)t * V + v]);
            if (diff > max_prob_diff) max_prob_diff = diff;
        }
    }

    /* Gate C: Analytical vs Numerical Gradient Check covering EVERY component type */
    float *grad = (float *)calloc(m->total_params, sizeof(float));
    hydra_forward_backward_f64(m, a, toks, NULL, grad, 1.0f);
    size_t l0 = m->off_layers;
    size_t l_last = m->off_layers + (size_t)(c.n_layers - 1) * ly.total;
    int active_e = a->top_idx[0];
    size_t probe_idx[] = {
        m->off_tok_emb + (size_t)(toks[0] % V) * c.d_model + 3,
        c.no_pos_emb ? (m->off_tok_emb + (size_t)(toks[1] % V) * c.d_model + 5) : (m->off_pos_emb + 5 * (size_t)c.d_model + 7),
        l0 + ly.ln1 + 4,
        l0 + ly.conv + 2 * (size_t)c.d_model + 5,
        l0 + ly.wq + 3 * (size_t)c.d_model + 9,
        l0 + ly.wk + 4 * (size_t)c.d_model + 2,
        l0 + ly.wv + 1 * (size_t)c.d_model + 6,
        l0 + ly.wo + 5 * (size_t)c.d_model + 1,
        l0 + ly.decay + 0,
        c.gla_kan ? (l0 + ly.gla_kan + 1) : (c.gla_delta ? (l0 + ly.b_beta + 0) : (l0 + ly.ln2 + 8)),
        c.gla_delta ? (l0 + ly.w_beta + 1 * (size_t)c.d_model + 4) : (l0 + ly.ln2 + 8),
        l0 + ly.router + (size_t)active_e * c.d_model + 3,
        (c.kan_mode == HYDRA_KAN_FWHT_RELU2 || c.kan_mode == HYDRA_KAN_FWHT_PADE)
            ? (l0 + ly.ew1 + (size_t)active_e * 3 * (size_t)c.d_model + 11)
            : (c.kan_mode == HYDRA_KAN_FWHT2_PADE
                ? (l0 + ly.ew1 + (size_t)active_e * 5 * (size_t)c.d_model + (size_t)c.d_model + 11)
                : (c.kan_mode == HYDRA_KAN_DYN_PADE
                    ? (l0 + ly.ew1 + (size_t)active_e * 6 * (size_t)c.d_model + 5 * (size_t)c.d_model + 11)
                    : (l0 + ly.ew1 + (size_t)active_e * c.exp_h * ((c.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * (size_t)c.d_model) : (size_t)c.d_model) + 11))),
        (c.kan_mode == HYDRA_KAN_FWHT_RELU2 || c.kan_mode == HYDRA_KAN_FWHT_PADE)
            ? (l0 + ly.ew1 + (size_t)active_e * 3 * (size_t)c.d_model + 2 * (size_t)c.d_model + 13)
            : (c.kan_mode == HYDRA_KAN_FWHT2_PADE
                ? (l0 + ly.ew1 + (size_t)active_e * 5 * (size_t)c.d_model + 4 * (size_t)c.d_model + 13)
                : (c.kan_mode == HYDRA_KAN_DYN_PADE
                    ? (l0 + ly.ew1 + (size_t)active_e * 6 * (size_t)c.d_model + 4 * (size_t)c.d_model + 13)
                    : (l0 + ly.ew2 + (size_t)active_e * c.d_model * c.exp_h + 13))),
        has_pade_experts_(c.kan_mode)
            ? (l0 + ly.kan + (size_t)active_e * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS + 1)
            : (c.gpu_h > 0 ? (l0 + ly.gw1 + 7 * (size_t)c.d_model + 4) : (l0 + ly.ln2 + 1)),
        c.implicit_pade_res
            ? (l0 + ly.imp_res + 5)
            : (c.kan_mode == HYDRA_KAN_SOLR_PADE
                ? (l0 + ly.fwht_d + (size_t)active_e * 3 * (size_t)c.d_model + 7)
                : (c.gpu_h > 0 ? (l0 + ly.gw1 + 7 * (size_t)c.d_model + 4) : (l0 + ly.ln2 + 2))),
        c.gpu_h > 0 ? (l0 + ly.gw2 + 2 * (size_t)c.gpu_h + 9) : (is_fwht_mode_(c.kan_mode) ? (l0 + ly.ew1 + (size_t)active_e * 3 * (size_t)c.d_model + (size_t)c.d_model + 7) : (l0 + ly.ln2 + 3)),
        hydra_is_attn_step(c, c.n_layers - 1) ? (l_last + ly.wq + 3 * (size_t)c.d_model + 7) : (l_last + ly.decay + (size_t)(c.n_heads - 1)),
        (c.n_loops > 1) ? (m->off_loop_gates + 5) : (m->off_lnf + 3),
        m->off_lnf + 6,
        m->off_head + 10 * (size_t)c.d_model + 2
    };
    const char *probe_names[] = {
        "tok_emb", "pos_emb", "ln1", "conv", "wq", "wk", "wv", "wo",
        "decay0", "gla_kan", "ln2", "router", "ew1", "ew2", "kan_a1", "gw1", "gw2", "last_mix", "loop_gate", "lnf", "head"
    };
    int n_probes = (int)(sizeof(probe_idx) / sizeof(probe_idx[0]));
    float max_rel = 0.0f;
    float *w_mut = m->w;
    for (int k = 0; k < n_probes; k++) {
        size_t idx = probe_idx[k];
        if (idx >= m->total_params) continue;
        float orig = w_mut[idx];
        float ana = grad[idx];
        float eps = 2e-4f;
        float num = 0.0f, rel = 0.0f;
        for (int attempt = 0; attempt < 2; attempt++) {
            w_mut[idx] = orig + eps;
            double lp = hydra_forward_backward_f64(m, a, toks, NULL, NULL, 0.0f);
            w_mut[idx] = orig - eps;
            double lm = hydra_forward_backward_f64(m, a, toks, NULL, NULL, 0.0f);
            w_mut[idx] = orig;
            num = (float)((lp - lm) / (2.0 * (double)eps));
            float denom = fmaxf(1e-2f, fmaxf(fabsf(num), fabsf(ana)));
            rel = fabsf(num - ana) / denom;
            if (rel <= 0.05f) break;
            eps = 5e-5f; /* Retry with smaller step in case +/-2e-4 straddled a discrete Top-2 router boundary */
        }
        if (rel > 0.05f) {
            printf("  [GRAD MISMATCH] %-10s (idx=%7zu): num=%+.6f ana=%+.6f rel=%.4f\n",
                   probe_names[k], idx, num, ana, rel);
        }
        if (rel > max_rel) max_rel = rel;
    }

    printf("[SELF-TEST] L=%d(eff=%d,loops=%d,attn=%d,kan=%d) D=%d T=%d params=%.2fM | Causality=%.2e | Prefill==Decode=%.2e | GradCheck(%d probes)=%.4f\n",
           c.n_layers, hydra_effective_layers(c), c.n_loops, c.attn_every, c.kan_mode, c.d_model, c.seq_len, (double)m->total_params / 1e6,
           max_causal_leak, max_prob_diff, n_probes, max_rel);

    int ok = (max_causal_leak < 1e-6f) && (max_prob_diff < 1e-4f) && (max_rel < 0.06f);
    free(grad); free(step_logits); free(probs_prefill); free(toks);
    hydra_decode_state_free(st);
    hydra_acts_free(a);
    return ok;
}
