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
    size_t off = 0;
    l.ln1    = off; off += D;
    l.conv   = off; off += HYDRA_N_TAPS * D;
    l.wq     = off; off += DD;
    l.wk     = off; off += DD;
    l.wv     = off; off += DD;
    l.wo     = off; off += DD;
    l.decay  = off; off += (size_t)c.n_heads;
    l.ln2    = off; off += D;
    l.router = off; off += E * D;
    l.ew1    = off; off += E * EH * D;
    l.ew2    = off; off += E * D * EH;
    l.gw1    = off; off += GH * D;
    l.gw2    = off; off += D * GH;
    l.total  = off;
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

        /* Multi-scale decay logits spanning sigmoid ~ 0.50 .. 0.97 */
        for (int h = 0; h < cfg.n_heads; h++) {
            float frac = cfg.n_heads > 1 ? ((float)h / (float)(cfg.n_heads - 1)) : 0.5f;
            lw[ly.decay + h] = frac * 3.5f;
        }
        for (size_t i = 0; i < (size_t)cfg.n_experts * D; i++) lw[ly.router + i] = rand_unif(&st) * s_d * 0.4f;
        for (size_t i = 0; i < (size_t)cfg.n_experts * cfg.exp_h * D; i++) lw[ly.ew1 + i] = rand_unif(&st) * s_d;
        float s_e2 = (1.0f / sqrtf((float)(cfg.exp_h * 4))) * s_res;
        for (size_t i = 0; i < (size_t)cfg.n_experts * D * cfg.exp_h; i++) lw[ly.ew2 + i] = rand_unif(&st) * s_e2;

        for (size_t i = 0; i < (size_t)cfg.gpu_h * D; i++) lw[ly.gw1 + i] = rand_unif(&st) * s_d;
        float s_g2 = (1.0f / sqrtf((float)(cfg.gpu_h * 4))) * s_res;
        for (size_t i = 0; i < D * (size_t)cfg.gpu_h; i++) lw[ly.gw2 + i] = rand_unif(&st) * s_g2;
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

void hydra_model_free(HydraModel *m) {
    if (!m) return;
    free_int8_experts(m->q8);
    free(m->w);
    free(m);
}

int hydra_model_save(const HydraModel *m, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    uint32_t magic = HYDRA_MAGIC;
    uint32_t ver = 3;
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
        magic != HYDRA_MAGIC || ver != 3) {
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

    size_t n1_rows = L * E * EH;
    size_t n2_rows = L * E * D;
    q->ew1_q = (int8_t *)malloc(n1_rows * D);
    q->ew1_s = (float  *)malloc(n1_rows * sizeof(float));
    q->ew2_q = (int8_t *)malloc(n2_rows * EH);
    q->ew2_s = (float  *)malloc(n2_rows * sizeof(float));
    q->total_bytes = n1_rows * D + n1_rows * sizeof(float) + n2_rows * EH + n2_rows * sizeof(float);

    HydraLayerLayout ly = m->layer_lay;
    for (size_t l = 0; l < L; l++) {
        const float *lw = m->w + m->off_layers + l * ly.total;
        quantize_rows_i8(lw + ly.ew1, q->ew1_q + l * E * EH * D, q->ew1_s + l * E * EH, E * EH, D);
        quantize_rows_i8(lw + ly.ew2, q->ew2_q + l * E * D * EH, q->ew2_s + l * E * D, E * D, EH);
    }
    m->q8 = q;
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
    size_t EH = (size_t)cfg.exp_h;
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
    a->S_hist    = (float *)calloc(NE * H * n_chunks * HD * HD, sizeof(float));
    a->Z_hist    = (float *)calloc(NE * H * n_chunks * HD, sizeof(float));
    a->D_hist    = (float *)calloc(NE * H * T, sizeof(float));
    a->C         = (float *)calloc(NE * T * D, sizeof(float));
    a->mid       = (float *)calloc(NE * T * D, sizeof(float));
    a->xm        = (float *)calloc(NE * T * D, sizeof(float));
    a->inv2      = (float *)calloc(NE * T, sizeof(float));
    a->top_idx   = (int   *)calloc(NE * T * 2, sizeof(int));
    a->top_w     = (float *)calloc(NE * T * 2, sizeof(float));
    a->moe_pre   = (float *)calloc(NE * T * 2 * EH, sizeof(float));
    a->gpu_pre   = (float *)calloc(NE * T * GH, sizeof(float));
    a->gpu_act   = (float *)calloc(NE * T * GH, sizeof(float));
    a->pass_prev = (float *)calloc(NG * T * D, sizeof(float));
    a->lnf_out   = (float *)calloc(T * D, sizeof(float));
    a->lnf_inv   = (float *)calloc(T, sizeof(float));
    a->logits    = (float *)calloc(T * V, sizeof(float));

    /* Scratch buffers for backward pass + d_h_base + grouped-AMX MoE temporary workspaces */
    size_t max_buf = 10 * T * D + T * GH + T * V + T * (size_t)cfg.n_experts + 6 * T * D + 4 * T * EH;
    a->bwd_tmp = (float *)calloc(max_buf, sizeof(float));
    a->bwd_tmp_floats = max_buf;
    return a;
}

void hydra_acts_free(HydraActs *a) {
    if (!a) return;
    free(a->x_in); free(a->xn1); free(a->inv1); free(a->cpre); free(a->xc);
    free(a->Q); free(a->K); free(a->V); free(a->S_hist); free(a->Z_hist); free(a->D_hist);
    free(a->C); free(a->mid); free(a->xm); free(a->inv2);
    free(a->top_idx); free(a->top_w); free(a->moe_pre);
    free(a->gpu_pre); free(a->gpu_act); free(a->pass_prev);
    free(a->lnf_out); free(a->lnf_inv); free(a->logits);
    free(a->bwd_tmp);
    free(a);
}

/* ---- Forward & Exact Analytical Backward (Apple AMX cblas_sgemm accelerated!) ---- */
static double hydra_forward_backward_f64(
    const HydraModel *m,
    HydraActs *a,
    const uint8_t *tokens,
    float *grad_out,
    float grad_scale
) {
    const HydraConfig c = normalize_loop_cfg(m->cfg);
    const HydraLayerLayout ly = m->layer_lay;
    const int T = c.seq_len, D = c.d_model, H = c.n_heads, HD = D / H, HD2 = HD * HD;
    const int E = c.n_experts, EH = c.exp_h, GH = c.gpu_h, V = c.vocab_size;
    const int NE = hydra_effective_layers(c);
    const float inv_hd = 1.0f / sqrtf((float)HD);

    /* 1. Token + Position Embeddings */
    const float *tok_emb = m->w + m->off_tok_emb;
    const float *pos_emb = m->w + m->off_pos_emb;
    for (int t = 0; t < T; t++) {
        int tok = tokens[t] % V;
        const float *te = tok_emb + (size_t)tok * D;
        const float *pe = pos_emb + (size_t)t * D;
        float *dst = a->x_in + (size_t)t * D;
        for (int d = 0; d < D; d++) dst[d] = te[d] + pe[d];
    }

    float *router_scores = a->bwd_tmp; /* [T, E] temporary during forward */

    /* 2. Forward through all NE effective HYDRA-UMA v2 layers (supporting Inkling-style looping!) */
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
        float *mpre   = a->moe_pre + (size_t)s * T * 2 * EH;
        float *gpre   = a->gpu_pre + (size_t)s * T * GH;
        float *gact   = a->gpu_act + (size_t)s * T * GH;

        /* Pre-RMSNorm + DilConv */
        rmsnorm_fwd_seq(x_in, lw + ly.ln1, xn1, inv1, T, D);
        const float *cw = lw + ly.conv;
        for (int t = 0; t < T; t++) {
            const float *xnt = xn1 + (size_t)t * D;
            float *cpt = cpre + (size_t)t * D;
            float *xct = xc   + (size_t)t * D;
            for (int d = 0; d < D; d++) {
                float acc = 0.0f;
                for (int k = 0; k < HYDRA_N_TAPS; k++) {
                    int s = t - TAPS[k];
                    if (s >= 0) acc += cw[(size_t)k * D + d] * xn1[(size_t)s * D + d];
                }
                cpt[d] = acc;
                xct[d] = xnt[d] + softsign_(acc);
            }
        }

        /* AMX BLAS Q, K, V projections */
        matmul_nt(T, D, D, xc, lw + ly.wq, Q, 0.0f);
        matmul_nt(T, D, D, xc, lw + ly.wk, K, 0.0f);
        matmul_nt(T, D, D, xc, lw + ly.wv, Vbuf, 0.0f);

        /* Chunkwise-AMX O(1) Normalized Multi-Scale GLA Recurrence (C=32) */
        const float *dec = lw + ly.decay;
        for (int h = 0; h < H; h++) {
            int ho = h * HD;
            float ah = sigm_(dec[h]);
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
                        float qv = phi_(qrow[d]) * inv_hd;
                        float kv = phi_(krow[d]) * inv_hd;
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
                    for (int s = 0; s <= r; s++) {
                        float v = ar[s] * pow_a[r - s];
                        ar[s] = v;
                        row_sum += v;
                    }
                    for (int s = r + 1; s < Lc; s++) ar[s] = 0.0f;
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

        /* Wo projection -> x_next starts with x_in + (xc - xn1) + gla_out (= mid!) */
        matmul_nt(T, D, D, Cbuf, lw + ly.wo, mid, 0.0f);
        for (size_t i = 0; i < (size_t)T * D; i++) {
            mid[i] = x_in[i] + (xc[i] - xn1[i]) + mid[i];
        }
        memcpy(x_next, mid, (size_t)T * D * sizeof(float));

        /* Post-Mixer RMSNorm2 -> Parallel [CPU L2 Top-2 MoE || GPU Shared Dense FFN] */
        rmsnorm_fwd_seq(mid, lw + ly.ln2, xm, inv2, T, D);

        /* Branch B (GPU Shared Dense SiLU FFN via AMX BLAS) -> accumulates directly into x_next! */
        matmul_nt(T, GH, D, xm, lw + ly.gw1, gpre, 0.0f);
        for (size_t i = 0; i < (size_t)T * GH; i++) gact[i] = silu_(gpre[i]);
        matmul_nt(T, D, GH, gact, lw + ly.gw2, x_next, 1.0f);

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
        float *moe_X   = router_scores + (size_t)T * E; /* [2*T, D] */
        float *moe_Out = moe_X   + (size_t)2 * T * D;   /* [2*T, D] */
        float *moe_Pre = moe_Out + (size_t)2 * T * D;   /* [2*T, EH] */
        float *moe_Act = moe_Pre + (size_t)2 * T * EH;  /* [2*T, EH] */

        for (int e = 0; e < E; e++) {
            int n = e_cnt[e];
            if (n == 0) continue;
            int base = e_off[e];
            for (int i = 0; i < n; i++) {
                int tk = bucket_tk[base + i];
                int t = tk >> 1;
                memcpy(moe_X + (size_t)i * D, xm + (size_t)t * D, (size_t)D * sizeof(float));
            }
            const float *w1e = ew1 + (size_t)e * EH * D;
            const float *w2e = ew2 + (size_t)e * D * EH;
            matmul_nt(n, EH, D, moe_X, w1e, moe_Pre, 0.0f);
            for (int i = 0; i < n; i++) {
                int tk = bucket_tk[base + i];
                const float *pr = moe_Pre + (size_t)i * EH;
                float *dst_pre  = mpre + (size_t)tk * EH;
                float *ar       = moe_Act + (size_t)i * EH;
                for (int h = 0; h < EH; h++) {
                    float s = pr[h];
                    dst_pre[h] = s;
                    ar[h] = s > 0.0f ? (s * s) : 0.0f;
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

    /* 3. Final RMSNorm + AMX BLAS LM Head + Cross-Entropy Loss */
    const float *x_final = a->x_in + (size_t)NE * T * D;
    rmsnorm_fwd_seq(x_final, m->w + m->off_lnf, a->lnf_out, a->lnf_inv, T, D);
    matmul_nt(T, V, D, a->lnf_out, m->w + m->off_head, a->logits, 0.0f);

    double loss = 0.0;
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
        loss -= log(p_tgt > 1e-12 ? p_tgt : 1e-12);
        if (grad_out) {
            float *dlt = d_logits + (size_t)t * V;
            float sc = grad_scale / (float)T;
            for (int v = 0; v < V; v++) {
                dlt[v] = ((float)((double)lt[v] * inv_s) - (v == tgt ? 1.0f : 0.0f)) * sc;
            }
        }
    }
    loss /= (double)T;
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
        const float *mpre = a->moe_pre + (size_t)s * T * 2 * EH;
        const float *gpre = a->gpu_pre + (size_t)s * T * GH;
        const float *gact = a->gpu_act + (size_t)s * T * GH;

        /* GPU Shared Dense FFN backward via AMX BLAS -> d_xm */
        matmul_tn(D, GH, T, d_x, gact, dlw + ly.gw2, 1.0f);
        matmul_nn(T, GH, D, d_x, lw + ly.gw2, d_gh, 0.0f);
        for (size_t i = 0; i < (size_t)T * GH; i++) d_gh[i] *= silu_g_(gpre[i]);
        matmul_tn(GH, D, T, d_gh, xm, dlw + ly.gw1, 1.0f);
        matmul_nn(T, D, GH, d_gh, lw + ly.gw1, d_xm, 0.0f);

        /* CPU Top-2 MoE backward via Grouped AMX sgemm -> accumulates into SAME d_xm */
        const float *rtr = lw + ly.router, *ew1 = lw + ly.ew1, *ew2 = lw + ly.ew2;
        float *drtr = dlw + ly.router, *dew1 = dlw + ly.ew1, *dew2 = dlw + ly.ew2;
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

        float *moe_X     = d_gh      + (size_t)T * GH;       /* [2*T, D] */
        float *moe_dYraw = moe_X     + (size_t)2 * T * D;    /* [2*T, D] (reused as moe_dX) */
        float *moe_dYsc  = moe_dYraw + (size_t)2 * T * D;    /* [2*T, D] */
        float *moe_Act   = moe_dYsc  + (size_t)2 * T * D;    /* [2*T, EH] */
        float *moe_dAct  = moe_Act   + (size_t)2 * T * EH;   /* [2*T, EH] (reused as moe_dPre) */
        float d_ew_all[4096];

        for (int e = 0; e < E; e++) {
            int n = e_cnt[e];
            if (n == 0) continue;
            int base = e_off[e];
            for (int i = 0; i < n; i++) {
                int tk = bucket_tk[base + i];
                int t = tk >> 1;
                float ew = tw[tk];
                const float *xmt = xm + (size_t)t * D;
                const float *dot = d_x + (size_t)t * D;
                memcpy(moe_X + (size_t)i * D, xmt, (size_t)D * sizeof(float));
                memcpy(moe_dYraw + (size_t)i * D, dot, (size_t)D * sizeof(float));
                float *dysc = moe_dYsc + (size_t)i * D;
                for (int d = 0; d < D; d++) dysc[d] = ew * dot[d];
                const float *pre = mpre + (size_t)tk * EH;
                float *ar = moe_Act + (size_t)i * EH;
                for (int h = 0; h < EH; h++) ar[h] = pre[h] > 0.0f ? (pre[h] * pre[h]) : 0.0f;
            }
            const float *w1e = ew1 + (size_t)e * EH * D;
            const float *w2e = ew2 + (size_t)e * D * EH;
            float *dw1e = dew1 + (size_t)e * EH * D;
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
                for (int h = 0; h < EH; h++) {
                    dar[h] = (pre[h] > 0.0f) ? (ew * dar[h] * (2.0f * pre[h])) : 0.0f;
                }
            }
            /* dew1_e += dPre^T @ X_e (AMX); dX_e = dPre @ w1e (AMX, reuses moe_dYraw) */
            matmul_tn(EH, D, n, moe_dAct, moe_X, dw1e, 1.0f);
            matmul_nn(n, D, EH, moe_dAct, w1e, moe_dYraw, 0.0f);

            for (int i = 0; i < n; i++) {
                int tk = bucket_tk[base + i];
                int t = tk >> 1;
                float *dxmt = d_xm + (size_t)t * D;
                const float *dxe = moe_dYraw + (size_t)i * D;
                for (int d = 0; d < D; d++) dxmt[d] += dxe[d];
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

        /* Now d_x holds d_mid! mid = x_in + (xc - xn1) + gla_out */
        matmul_tn(D, D, T, d_x, Cbuf, dlw + ly.wo, 1.0f);
        matmul_nn(T, D, D, d_x, lw + ly.wo, dC, 0.0f);

        /* Exact Chunkwise-AMX BPTT through Normalized Multi-Scale GLA (C=32) */
        memset(dQ, 0, (size_t)T * D * sizeof(float));
        memset(dK, 0, (size_t)T * D * sizeof(float));
        memset(dV, 0, (size_t)T * D * sizeof(float));
        const float *dec = lw + ly.decay;
        float *ddec = dlw + ly.decay;
        for (int h = 0; h < H; h++) {
            int ho = h * HD;
            float ah = sigm_(dec[h]);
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
                        float qv = phi_(qrow[d]) * inv_hd;
                        float kv = phi_(krow[d]) * inv_hd;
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

                /* Recompute G = fq @ fk^T and A = G * causal_decay */
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            Lc, Lc, HD, 1.0f, fq, HD, fk, HD, 0.0f, G_mat, Lc);
                for (int r = 0; r < Lc; r++) {
                    for (int s = 0; s <= r; s++) A_mat[r * Lc + s] = G_mat[r * Lc + s] * pow_a[r - s];
                    for (int s = r + 1; s < Lc; s++) A_mat[r * Lc + s] = 0.0f;
                }

                /* dA = dnum @ v_buf^T + dden * 1^T (causal) */
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            Lc, Lc, HD, 1.0f, dnum, HD, v_buf, HD, 0.0f, dA_mat, Lc);
                for (int r = 0; r < Lc; r++) {
                    float dd = dden[r];
                    for (int s = 0; s <= r; s++) {
                        float da = dA_mat[r * Lc + s] + dd;
                        dG_mat[r * Lc + s] = da * pow_a[r - s];
                        if (r > s) {
                            d_ah += da * G_mat[r * Lc + s] * (float)(r - s) * pow_a[r - s - 1];
                        }
                    }
                    for (int s = r + 1; s < Lc; s++) dG_mat[r * Lc + s] = 0.0f;
                }

                /* dV_c = A^T @ dnum + kt_buf @ dS (2 AMX sgemms) */
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            Lc, HD, Lc, 1.0f, A_mat, Lc, dnum, HD, 0.0f, dV_c, HD);
                if (ci < n_chunks - 1) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                Lc, HD, HD, 1.0f, kt_buf, HD, dS, HD, 1.0f, dV_c, HD);
                }

                /* Intra-chunk dQ_c = dG @ fk, dK_c = dG^T @ fq (2 AMX sgemms) */
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            Lc, HD, Lc, 1.0f, dG_mat, Lc, fk, HD, 0.0f, dQ_c, HD);
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            Lc, HD, Lc, 1.0f, dG_mat, Lc, fq, HD, 0.0f, dK_c, HD);

                /* Inter-chunk dQt = dnum @ Sc^T + dden @ Zc^T (skipped at ci==0 since Sc=Zc=0) */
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

                /* Chunk-transition dKt = v_buf @ dS^T + 1 @ dZ^T (skipped at last chunk since dS=dZ=0) */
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

                /* Write dQ, dK (through phi_g * inv_hd) and dV */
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
                    for (int i = 0; i < HD; i++) {
                        dqt[i] += dqcr[i] * phi_g_(qrow[i]) * inv_hd;
                        dkt[i] += dkcr[i] * phi_g_(krow[i]) * inv_hd;
                        dvt[i] += dvcr[i];
                    }
                }

                /* Propagate dS, dZ across chunk boundary into chunk ci-1 */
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

        /* Q, K, V projections backward via AMX BLAS -> d_xc */
        matmul_tn(D, D, T, dQ, xc, dlw + ly.wq, 1.0f);
        matmul_tn(D, D, T, dK, xc, dlw + ly.wk, 1.0f);
        matmul_tn(D, D, T, dV, xc, dlw + ly.wv, 1.0f);
        matmul_nn(T, D, D, dQ, lw + ly.wq, d_xc, 0.0f);
        matmul_nn(T, D, D, dK, lw + ly.wk, d_xc, 1.0f);
        matmul_nn(T, D, D, dV, lw + ly.wv, d_xc, 1.0f);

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
                    int s = t - TAPS[k];
                    if (s >= 0) {
                        dcw[(size_t)k * D + d] += dcp * xn1[(size_t)s * D + d];
                        d_xn1[(size_t)s * D + d] += dcp * cw[(size_t)k * D + d];
                    }
                }
            }
        }
        rmsnorm_bwd_seq(x_in, lw + ly.ln1, inv1, d_xn1, d_x, dlw + ly.ln1, T, D);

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
        float *dpe = dpos + (size_t)t * D;
        const float *dxt = d_x + (size_t)t * D;
        for (int d = 0; d < D; d++) { dte[d] += dxt[d]; dpe[d] += dxt[d]; }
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
    return (float)hydra_forward_backward_f64(m, a, tokens, grad_out, grad_scale);
}

/* ---- O(1) Autoregressive Single-Token Decode (FP32 or INT8 L2-Resident NEON Experts!) ---- */
HydraDecodeState *hydra_decode_state_create(const HydraModel *m) {
    HydraDecodeState *st = (HydraDecodeState *)calloc(1, sizeof(HydraDecodeState));
    st->n_layers = hydra_effective_layers(m->cfg);
    st->d_model  = m->cfg.d_model;
    st->n_heads  = m->cfg.n_heads;
    st->head_dim = m->cfg.d_model / m->cfg.n_heads;
    st->layer_state_floats = (size_t)HYDRA_RING_SZ * st->d_model
                           + (size_t)st->n_heads * st->head_dim * st->head_dim
                           + (size_t)st->n_heads * st->head_dim;
    st->buf = (float *)calloc((size_t)st->n_layers * st->layer_state_floats, sizeof(float));
    return st;
}

void hydra_decode_state_reset(HydraDecodeState *st) {
    memset(st->buf, 0, (size_t)st->n_layers * st->layer_state_floats * sizeof(float));
}

void hydra_decode_state_free(HydraDecodeState *st) {
    if (!st) return;
    free(st->buf);
    free(st);
}

void hydra_decode_step(
    const HydraModel *m,
    HydraDecodeState *st,
    uint8_t token,
    int pos,
    int use_int8_experts,
    float *logits_out
) {
    const HydraConfig c = normalize_loop_cfg(m->cfg);
    const HydraLayerLayout ly = m->layer_lay;
    const int D = c.d_model, H = c.n_heads, HD = D / H, HD2 = HD * HD;
    const int E = c.n_experts, EH = c.exp_h, GH = c.gpu_h, V = c.vocab_size;
    const int NE = hydra_effective_layers(c);
    const float inv_hd = 1.0f / sqrtf((float)HD);

    float x[512], h_base[512], xn1[512], xc[512], q[512], kv[512], vv[512], ctx[512], mid[512], xm[512], ga[1024];
    int tok = token % V;
    int p_clamped = pos < c.seq_len ? pos : (c.seq_len - 1);
    const float *te = m->w + m->off_tok_emb + (size_t)tok * D;
    const float *pe = m->w + m->off_pos_emb + (size_t)p_clamped * D;
    for (int d = 0; d < D; d++) x[d] = te[d] + pe[d];

    int use_q8 = use_int8_experts && (m->q8 != NULL);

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
        float *lstate = st->buf + (size_t)s * st->layer_state_floats;
        float *ring  = lstate;
        float *S_all = ring + (size_t)HYDRA_RING_SZ * D;
        float *Z_all = S_all + (size_t)H * HD2;

        rmsnorm_fwd_seq(x, lw + ly.ln1, xn1, NULL, 1, D);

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

        const float *wq = lw + ly.wq, *wk = lw + ly.wk, *wv = lw + ly.wv, *wo = lw + ly.wo;
        for (int o = 0; o < D; o++) {
            q[o]  = dot_f32_neon(wq + (size_t)o * D, xc, D);
            kv[o] = dot_f32_neon(wk + (size_t)o * D, xc, D);
            vv[o] = dot_f32_neon(wv + (size_t)o * D, xc, D);
        }

        const float *dec = lw + ly.decay;
        for (int h = 0; h < H; h++) {
            int ho = h * HD;
            float ah = sigm_(dec[h]);
            float *S = S_all + (size_t)h * HD2;
            float *Z = Z_all + (size_t)h * HD;
            float fq[64], fk[64];
            for (int d = 0; d < HD; d++) {
                fq[d] = phi_(q[ho + d]) * inv_hd;
                fk[d] = phi_(kv[ho + d]) * inv_hd;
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

        for (int o = 0; o < D; o++) {
            float gla_o = dot_f32_neon(wo + (size_t)o * D, ctx, D);
            mid[o] = x[o] + (xc[o] - xn1[o]) + gla_o;
            x[o] = mid[o];
        }

        rmsnorm_fwd_seq(mid, lw + ly.ln2, xm, NULL, 1, D);

        /* Branch A (CPU L2): Top-2-of-16 ReLU^2 Micro-MoE (FP32 or INT8 NEON!) */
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

        if (use_q8) {
            const int8_t *q1_l = m->q8->ew1_q + (size_t)l * E * EH * D;
            const float  *s1_l = m->q8->ew1_s + (size_t)l * E * EH;
            const int8_t *q2_l = m->q8->ew2_q + (size_t)l * E * D * EH;
            const float  *s2_l = m->q8->ew2_s + (size_t)l * E * D;
            for (int k = 0; k < 2; k++) {
                int e = exps[k];
                float ew = ews[k];
                const int8_t *q1e = q1_l + (size_t)e * EH * D;
                const float  *s1e = s1_l + (size_t)e * EH;
                const int8_t *q2e = q2_l + (size_t)e * D * EH;
                const float  *s2e = s2_l + (size_t)e * D;
                float act[128];
                for (int h = 0; h < EH; h++) {
                    float s = dot_i8_f32_neon(q1e + (size_t)h * D, s1e[h], xm, D);
                    act[h] = s > 0.0f ? (s * s) : 0.0f;
                }
                for (int d = 0; d < D; d++) {
                    float s = dot_i8_f32_neon(q2e + (size_t)d * EH, s2e[d], act, EH);
                    x[d] += ew * s;
                }
            }
        } else {
            const float *ew1 = lw + ly.ew1, *ew2 = lw + ly.ew2;
            for (int k = 0; k < 2; k++) {
                int e = exps[k];
                float ew = ews[k];
                const float *w1e = ew1 + (size_t)e * EH * D;
                const float *w2e = ew2 + (size_t)e * D * EH;
                float act[128];
                for (int h = 0; h < EH; h++) {
                    float s = dot_f32_neon(w1e + (size_t)h * D, xm, D);
                    act[h] = s > 0.0f ? (s * s) : 0.0f;
                }
                for (int d = 0; d < D; d++) {
                    const float *wd = w2e + (size_t)d * EH;
                    float s = 0.0f;
                    for (int h = 0; h < EH; h++) if (act[h] > 0.0f) s += wd[h] * act[h];
                    x[d] += ew * s;
                }
            }
        }

        /* Branch B (Shared Dense SiLU FFN) */
        const float *gw1 = lw + ly.gw1, *gw2 = lw + ly.gw2;
        for (int h = 0; h < GH; h++) ga[h] = silu_(dot_f32_neon(gw1 + (size_t)h * D, xm, D));
        for (int d = 0; d < D; d++) x[d] += dot_f32_neon(gw2 + (size_t)d * GH, ga, GH);
    }

    rmsnorm_fwd_seq(x, m->w + m->off_lnf, xn1, NULL, 1, D);
    const float *head = m->w + m->off_head;
    for (int v = 0; v < V; v++) logits_out[v] = dot_f32_neon(head + (size_t)v * D, xn1, D);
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
    hydra_forward_backward_f64(m, a, toks, grad, 1.0f);
    size_t l0 = m->off_layers;
    size_t l_last = m->off_layers + (size_t)(c.n_layers - 1) * ly.total;
    int active_e = a->top_idx[0];
    size_t probe_idx[] = {
        m->off_tok_emb + (size_t)(toks[0] % V) * c.d_model + 3,
        m->off_pos_emb + 5 * (size_t)c.d_model + 7,
        l0 + ly.ln1 + 4,
        l0 + ly.conv + 2 * (size_t)c.d_model + 5,
        l0 + ly.wq + 3 * (size_t)c.d_model + 9,
        l0 + ly.wk + 4 * (size_t)c.d_model + 2,
        l0 + ly.wv + 1 * (size_t)c.d_model + 6,
        l0 + ly.wo + 5 * (size_t)c.d_model + 1,
        l0 + ly.decay + 0,
        l0 + ly.ln2 + 8,
        l0 + ly.router + (size_t)active_e * c.d_model + 3,
        l0 + ly.ew1 + (size_t)active_e * c.exp_h * c.d_model + 11,
        l0 + ly.ew2 + (size_t)active_e * c.d_model * c.exp_h + 13,
        l0 + ly.gw1 + 7 * (size_t)c.d_model + 4,
        l0 + ly.gw2 + 2 * (size_t)c.gpu_h + 9,
        l_last + ly.decay + (size_t)(c.n_heads - 1),
        (c.n_loops > 1) ? (m->off_loop_gates + 5) : (m->off_lnf + 3),
        m->off_lnf + 6,
        m->off_head + 10 * (size_t)c.d_model + 2
    };
    const char *probe_names[] = {
        "tok_emb", "pos_emb", "ln1", "conv", "wq", "wk", "wv", "wo",
        "decay0", "ln2", "router", "ew1", "ew2", "gw1", "gw2", "decay_last", "loop_gate", "lnf", "head"
    };
    int n_probes = (int)(sizeof(probe_idx) / sizeof(probe_idx[0]));
    float eps = 2e-4f;
    float max_rel = 0.0f;
    float *w_mut = m->w;
    for (int k = 0; k < n_probes; k++) {
        size_t idx = probe_idx[k];
        if (idx >= m->total_params) continue;
        float orig = w_mut[idx];
        w_mut[idx] = orig + eps;
        double lp = hydra_forward_backward_f64(m, a, toks, NULL, 0.0f);
        w_mut[idx] = orig - eps;
        double lm = hydra_forward_backward_f64(m, a, toks, NULL, 0.0f);
        w_mut[idx] = orig;
        float num = (float)((lp - lm) / (2.0 * (double)eps));
        float ana = grad[idx];
        float denom = fmaxf(1e-2f, fmaxf(fabsf(num), fabsf(ana)));
        float rel = fabsf(num - ana) / denom;
        if (rel > 0.05f) {
            printf("  [GRAD MISMATCH] %-10s (idx=%7zu): num=%+.6f ana=%+.6f rel=%.4f\n",
                   probe_names[k], idx, num, ana, rel);
        }
        if (rel > max_rel) max_rel = rel;
    }

    printf("[SELF-TEST] L=%d(eff=%d,loops=%d) D=%d T=%d params=%.2fM | Causality=%.2e | Prefill==Decode=%.2e | GradCheck(%d probes)=%.4f\n",
           c.n_layers, hydra_effective_layers(c), c.n_loops, c.d_model, c.seq_len, (double)m->total_params / 1e6,
           max_causal_leak, max_prob_diff, n_probes, max_rel);

    int ok = (max_causal_leak < 1e-6f) && (max_prob_diff < 1e-4f) && (max_rel < 0.06f);
    free(grad); free(step_logits); free(probs_prefill); free(toks);
    hydra_decode_state_free(st);
    hydra_acts_free(a);
    return ok;
}
