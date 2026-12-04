/*
 * llama_model.c — Modern Llama-3 Style Transformer Baseline (Pre-RMSNorm + RoPE + MHA + SwiGLU)
 *
 * Built on the EXACT same Apple AMX Accelerate (cblas_sgemm) + ARM64 NEON primitives
 * as HYDRA-UMA v2 for a 100% fair, apples-to-apples 4.4M scaling showdown.
 */
#include "llama_model.h"
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float sigm_(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float silu_(float x) { return x * sigm_(x); }
static inline float silu_g_(float x) { float s = sigm_(x); return s * (1.0f + x * (1.0f - s)); }

static uint32_t lcg_u32(uint32_t *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

static float rand_unif(uint32_t *s) {
    return ((float)(lcg_u32(s) >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
}

/* ---- Apple AMX BLAS Helpers ---- */
static inline void matmul_nt(
    int M, int N, int K,
    const float *X, const float *W, float *Y, float beta
) {
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        M, N, K, 1.0f, X, K, W, K, beta, Y, N
    );
}

static inline void matmul_nn(
    int M, int K, int N,
    const float *dY, const float *W, float *dX, float beta
) {
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        M, K, N, 1.0f, dY, N, W, K, beta, dX, K
    );
}

static inline void matmul_tn(
    int N, int K, int M,
    const float *dY, const float *X, float *dW, float beta
) {
    cblas_sgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        N, K, M, 1.0f, dY, N, X, K, beta, dW, K
    );
}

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

/* ---- RoPE (theta = 10000.0) in-place forward (+1) and backward (-1) ---- */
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
    for (int t = 0; t < T; t++) {
        apply_rope_vec(X + (size_t)t * D, t, H, HD, dir);
    }
}

/* ---- Config & Creation ---- */
LlamaConfig llama_default_config(void) {
    LlamaConfig c;
    c.vocab_size = 256;
    c.seq_len    = 256;
    c.n_layers   = 4;
    c.d_model    = 256;
    c.n_heads    = 8;    /* head_dim = 32 */
    c.ffn_h      = 1056; /* SwiGLU: 4,425,984 total params (matched to HYDRA-UMA v2 4,416,800) */
    return c;
}

static LlamaLayerLayout compute_layer_layout(LlamaConfig c) {
    LlamaLayerLayout l;
    size_t D = (size_t)c.d_model;
    size_t DD = D * D;
    size_t FH = (size_t)c.ffn_h;
    size_t off = 0;
    l.ln1    = off; off += D;
    l.wq     = off; off += DD;
    l.wk     = off; off += DD;
    l.wv     = off; off += DD;
    l.wo     = off; off += DD;
    l.ln2    = off; off += D;
    l.w_gate = off; off += FH * D;
    l.w_up   = off; off += FH * D;
    l.w_down = off; off += D * FH;
    l.total  = off;
    return l;
}

LlamaModel *llama_model_create(LlamaConfig cfg, uint32_t seed) {
    LlamaModel *m = (LlamaModel *)calloc(1, sizeof(LlamaModel));
    m->cfg = cfg;
    m->layer_lay = compute_layer_layout(cfg);

    size_t V = (size_t)cfg.vocab_size;
    size_t D = (size_t)cfg.d_model;
    size_t L = (size_t)cfg.n_layers;

    size_t off = 0;
    m->off_tok_emb = off; off += V * D;
    m->off_layers  = off; off += L * m->layer_lay.total;
    m->off_lnf     = off; off += D;
    m->off_head    = off; off += V * D;
    m->total_params = off;

    m->w = (float *)calloc(off, sizeof(float));

    uint32_t st = seed;
    for (size_t i = 0; i < V * D; i++) m->w[m->off_tok_emb + i] = rand_unif(&st) * 0.04f;

    float s_d = 1.0f / sqrtf((float)D);
    float s_res = 1.0f / sqrtf((float)(2 * cfg.n_layers));
    LlamaLayerLayout ly = m->layer_lay;
    for (int l = 0; l < cfg.n_layers; l++) {
        float *lw = m->w + m->off_layers + (size_t)l * ly.total;
        for (int d = 0; d < cfg.d_model; d++) {
            lw[ly.ln1 + d] = 1.0f;
            lw[ly.ln2 + d] = 1.0f;
        }
        for (size_t i = 0; i < 4 * D * D; i++) lw[ly.wq + i] = rand_unif(&st) * s_d * 0.6f;
        for (size_t i = 0; i < D * D; i++) lw[ly.wo + i] *= s_res;

        size_t FH = (size_t)cfg.ffn_h;
        for (size_t i = 0; i < FH * D; i++) {
            lw[ly.w_gate + i] = rand_unif(&st) * s_d;
            lw[ly.w_up   + i] = rand_unif(&st) * s_d;
        }
        float s_dn = (1.0f / sqrtf((float)(FH * 4))) * s_res;
        for (size_t i = 0; i < D * FH; i++) lw[ly.w_down + i] = rand_unif(&st) * s_dn;
    }

    for (size_t d = 0; d < D; d++) m->w[m->off_lnf + d] = 1.0f;
    for (size_t i = 0; i < V * D; i++) m->w[m->off_head + i] = rand_unif(&st) * 0.04f;
    return m;
}

void llama_model_free(LlamaModel *m) {
    if (!m) return;
    free(m->w);
    free(m);
}

LlamaActs *llama_acts_create(LlamaConfig cfg) {
    LlamaActs *a = (LlamaActs *)calloc(1, sizeof(LlamaActs));
    a->cfg = cfg;
    size_t L  = (size_t)cfg.n_layers;
    size_t T  = (size_t)cfg.seq_len;
    size_t D  = (size_t)cfg.d_model;
    size_t H  = (size_t)cfg.n_heads;
    size_t FH = (size_t)cfg.ffn_h;
    size_t V  = (size_t)cfg.vocab_size;

    a->x_in    = (float *)calloc((L + 1) * T * D, sizeof(float));
    a->xn1     = (float *)calloc(L * T * D, sizeof(float));
    a->inv1    = (float *)calloc(L * T, sizeof(float));
    a->Q       = (float *)calloc(L * T * D, sizeof(float));
    a->K       = (float *)calloc(L * T * D, sizeof(float));
    a->V       = (float *)calloc(L * T * D, sizeof(float));
    a->attn_p  = (float *)calloc(L * H * T * T, sizeof(float));
    a->C       = (float *)calloc(L * T * D, sizeof(float));
    a->mid     = (float *)calloc(L * T * D, sizeof(float));
    a->xm      = (float *)calloc(L * T * D, sizeof(float));
    a->inv2    = (float *)calloc(L * T, sizeof(float));
    a->gate    = (float *)calloc(L * T * FH, sizeof(float));
    a->up      = (float *)calloc(L * T * FH, sizeof(float));
    a->ffn_h   = (float *)calloc(L * T * FH, sizeof(float));
    a->lnf_out = (float *)calloc(T * D, sizeof(float));
    a->lnf_inv = (float *)calloc(T, sizeof(float));
    a->logits  = (float *)calloc(T * V, sizeof(float));

    /* Backward scratch: d_logits(T*V) + d_lnf_out(T*D) + d_x(T*D) + d_xm(T*D)
     * + dC(T*D) + dQ(T*D) + dK(T*D) + dV(T*D) + d_xn1(T*D)
     * + d_h(T*FH) + d_gate(T*FH) + d_up(T*FH) + dS(T*T) */
    size_t max_buf = T * V + 8 * T * D + 3 * T * FH + T * T;
    a->bwd_tmp = (float *)calloc(max_buf, sizeof(float));
    return a;
}

void llama_acts_free(LlamaActs *a) {
    if (!a) return;
    free(a->x_in); free(a->xn1); free(a->inv1);
    free(a->Q); free(a->K); free(a->V); free(a->attn_p); free(a->C);
    free(a->mid); free(a->xm); free(a->inv2);
    free(a->gate); free(a->up); free(a->ffn_h);
    free(a->lnf_out); free(a->lnf_inv); free(a->logits);
    free(a->bwd_tmp);
    free(a);
}

/* ---- Forward & Exact Analytical Backward (AMX cblas_sgemm accelerated) ---- */
static double llama_forward_backward_f64(
    const LlamaModel *m,
    LlamaActs *a,
    const uint8_t *tokens,
    const float *loss_mask,
    float *grad_out,
    float grad_scale
) {
    const LlamaConfig c = m->cfg;
    const LlamaLayerLayout ly = m->layer_lay;
    const int T = c.seq_len, D = c.d_model, H = c.n_heads, HD = D / H;
    const int FH = c.ffn_h, V = c.vocab_size, L = c.n_layers;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);

    /* 1. Token Embeddings (positions encoded via RoPE in every attention layer) */
    const float *tok_emb = m->w + m->off_tok_emb;
    for (int t = 0; t < T; t++) {
        int tok = tokens[t] % V;
        memcpy(a->x_in + (size_t)t * D, tok_emb + (size_t)tok * D, (size_t)D * sizeof(float));
    }

    /* 2. Forward through all L Llama layers */
    for (int l = 0; l < L; l++) {
        const float *lw = m->w + m->off_layers + (size_t)l * ly.total;
        const float *x_in = a->x_in + (size_t)l * T * D;
        float *x_next = a->x_in + (size_t)(l + 1) * T * D;
        float *xn1    = a->xn1  + (size_t)l * T * D;
        float *inv1   = a->inv1 + (size_t)l * T;
        float *Q      = a->Q    + (size_t)l * T * D;
        float *K      = a->K    + (size_t)l * T * D;
        float *Vbuf   = a->V    + (size_t)l * T * D;
        float *P_all  = a->attn_p + (size_t)l * H * T * T;
        float *Cbuf   = a->C    + (size_t)l * T * D;
        float *mid    = a->mid  + (size_t)l * T * D;
        float *xm     = a->xm   + (size_t)l * T * D;
        float *inv2   = a->inv2 + (size_t)l * T;
        float *gate   = a->gate + (size_t)l * T * FH;
        float *up     = a->up   + (size_t)l * T * FH;
        float *ffn_h  = a->ffn_h + (size_t)l * T * FH;

        rmsnorm_fwd_seq(x_in, lw + ly.ln1, xn1, inv1, T, D);

        /* AMX Q, K, V projections + RoPE */
        matmul_nt(T, D, D, xn1, lw + ly.wq, Q, 0.0f);
        matmul_nt(T, D, D, xn1, lw + ly.wk, K, 0.0f);
        matmul_nt(T, D, D, xn1, lw + ly.wv, Vbuf, 0.0f);
        apply_rope_seq(Q, T, H, HD, +1.0f);
        apply_rope_seq(K, T, H, HD, +1.0f);

        /* Causal Multi-Head Attention via AMX strided sgemm */
        for (int h = 0; h < H; h++) {
            int ho = h * HD;
            float *Ph = P_all + (size_t)h * T * T;
            /* Ph[T, T] = (Q[:, ho:ho+HD] @ K[:, ho:ho+HD]^T) * inv_sqrt_hd */
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                T, T, HD, inv_sqrt_hd,
                Q + ho, D, K + ho, D, 0.0f, Ph, T
            );
            /* Causal mask + row-wise softmax */
            for (int t = 0; t < T; t++) {
                float *row = Ph + (size_t)t * T;
                float mx = -1e30f;
                for (int s = 0; s <= t; s++) if (row[s] > mx) mx = row[s];
                float sum = 0.0f;
                for (int s = 0; s <= t; s++) { row[s] = expf(row[s] - mx); sum += row[s]; }
                float inv_s = 1.0f / sum;
                for (int s = 0; s <= t; s++) row[s] *= inv_s;
                for (int s = t + 1; s < T; s++) row[s] = 0.0f;
            }
            /* C[:, ho:ho+HD] = Ph[T, T] @ V[:, ho:ho+HD] */
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasNoTrans,
                T, HD, T, 1.0f,
                Ph, T, Vbuf + ho, D, 0.0f, Cbuf + ho, D
            );
        }

        /* Output projection + residual -> mid */
        memcpy(mid, x_in, (size_t)T * D * sizeof(float));
        matmul_nt(T, D, D, Cbuf, lw + ly.wo, mid, 1.0f);

        /* RMSNorm2 + SwiGLU FFN -> x_next */
        rmsnorm_fwd_seq(mid, lw + ly.ln2, xm, inv2, T, D);
        matmul_nt(T, FH, D, xm, lw + ly.w_gate, gate, 0.0f);
        matmul_nt(T, FH, D, xm, lw + ly.w_up,   up,   0.0f);
        for (size_t i = 0; i < (size_t)T * FH; i++) {
            ffn_h[i] = silu_(gate[i]) * up[i];
        }
        memcpy(x_next, mid, (size_t)T * D * sizeof(float));
        matmul_nt(T, D, FH, ffn_h, lw + ly.w_down, x_next, 1.0f);
    }

    /* 3. Final RMSNorm + LM Head + Cross-Entropy Loss (double accumulation) */
    const float *x_final = a->x_in + (size_t)L * T * D;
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
    float *d_lnf_out = d_logits  + (size_t)T * V;
    float *d_x       = d_lnf_out + (size_t)T * D;
    float *d_xm      = d_x       + (size_t)T * D;
    float *dC        = d_xm      + (size_t)T * D;
    float *dQ        = dC        + (size_t)T * D;
    float *dK        = dQ        + (size_t)T * D;
    float *dV        = dK        + (size_t)T * D;
    float *d_xn1     = dV        + (size_t)T * D;
    float *d_h       = d_xn1     + (size_t)T * D;
    float *d_gate    = d_h       + (size_t)T * FH;
    float *d_up      = d_gate    + (size_t)T * FH;
    float *dS        = d_up      + (size_t)T * FH;

    matmul_tn(V, D, T, d_logits, a->lnf_out, grad_out + m->off_head, 1.0f);
    matmul_nn(T, D, V, d_logits, m->w + m->off_head, d_lnf_out, 0.0f);

    memset(d_x, 0, (size_t)T * D * sizeof(float));
    rmsnorm_bwd_seq(x_final, m->w + m->off_lnf, a->lnf_inv, d_lnf_out, d_x, grad_out + m->off_lnf, T, D);

    /* 5. Backward through all L layers */
    for (int l = L - 1; l >= 0; l--) {
        const float *lw  = m->w + m->off_layers + (size_t)l * ly.total;
        float       *dlw = grad_out + m->off_layers + (size_t)l * ly.total;

        const float *x_in = a->x_in + (size_t)l * T * D;
        const float *xn1  = a->xn1  + (size_t)l * T * D;
        const float *inv1 = a->inv1 + (size_t)l * T;
        const float *Q    = a->Q    + (size_t)l * T * D;
        const float *K    = a->K    + (size_t)l * T * D;
        const float *Vbuf = a->V    + (size_t)l * T * D;
        const float *P_all = a->attn_p + (size_t)l * H * T * T;
        const float *Cbuf = a->C    + (size_t)l * T * D;
        const float *mid  = a->mid  + (size_t)l * T * D;
        const float *xm   = a->xm   + (size_t)l * T * D;
        const float *inv2 = a->inv2 + (size_t)l * T;
        const float *gate = a->gate + (size_t)l * T * FH;
        const float *up   = a->up   + (size_t)l * T * FH;
        const float *ffn_h = a->ffn_h + (size_t)l * T * FH;

        /* SwiGLU FFN backward */
        matmul_tn(D, FH, T, d_x, ffn_h, dlw + ly.w_down, 1.0f);
        matmul_nn(T, FH, D, d_x, lw + ly.w_down, d_h, 0.0f);
        for (size_t i = 0; i < (size_t)T * FH; i++) {
            float g = gate[i];
            float u = up[i];
            float dh = d_h[i];
            d_up[i]   = dh * silu_(g);
            d_gate[i] = dh * u * silu_g_(g);
        }
        matmul_tn(FH, D, T, d_gate, xm, dlw + ly.w_gate, 1.0f);
        matmul_tn(FH, D, T, d_up,   xm, dlw + ly.w_up,   1.0f);
        matmul_nn(T, D, FH, d_gate, lw + ly.w_gate, d_xm, 0.0f);
        matmul_nn(T, D, FH, d_up,   lw + ly.w_up,   d_xm, 1.0f);

        /* RMSNorm2 backward: accumulates directly into d_x (= d_mid) */
        rmsnorm_bwd_seq(mid, lw + ly.ln2, inv2, d_xm, d_x, dlw + ly.ln2, T, D);

        /* Attention Wo backward */
        matmul_tn(D, D, T, d_x, Cbuf, dlw + ly.wo, 1.0f);
        matmul_nn(T, D, D, d_x, lw + ly.wo, dC, 0.0f);

        /* Causal MHA backward via AMX strided sgemm */
        for (int h = 0; h < H; h++) {
            int ho = h * HD;
            const float *Ph = P_all + (size_t)h * T * T;

            /* dV[:, ho] = Ph^T @ dC[:, ho] */
            cblas_sgemm(
                CblasRowMajor, CblasTrans, CblasNoTrans,
                T, HD, T, 1.0f,
                Ph, T, dC + ho, D, 0.0f, dV + ho, D
            );

            /* dP[T, T] = dC[:, ho] @ V[:, ho]^T -> store in dS */
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                T, T, HD, 1.0f,
                dC + ho, D, Vbuf + ho, D, 0.0f, dS, T
            );

            /* Softmax backward in-place: dS[t, s] = P[t, s] * (dP[t, s] - dot_t) * inv_sqrt_hd */
            for (int t = 0; t < T; t++) {
                const float *prow = Ph + (size_t)t * T;
                float *dsrow = dS + (size_t)t * T;
                float dot_t = 0.0f;
                for (int s = 0; s <= t; s++) dot_t += prow[s] * dsrow[s];
                for (int s = 0; s <= t; s++) dsrow[s] = prow[s] * (dsrow[s] - dot_t) * inv_sqrt_hd;
                for (int s = t + 1; s < T; s++) dsrow[s] = 0.0f;
            }

            /* dQ_rope[:, ho] = dS @ K[:, ho] */
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasNoTrans,
                T, HD, T, 1.0f,
                dS, T, K + ho, D, 0.0f, dQ + ho, D
            );
            /* dK_rope[:, ho] = dS^T @ Q[:, ho] */
            cblas_sgemm(
                CblasRowMajor, CblasTrans, CblasNoTrans,
                T, HD, T, 1.0f,
                dS, T, Q + ho, D, 0.0f, dK + ho, D
            );
        }

        /* Inverse RoPE on dQ and dK */
        apply_rope_seq(dQ, T, H, HD, -1.0f);
        apply_rope_seq(dK, T, H, HD, -1.0f);

        /* Q, K, V projections backward -> d_xn1 -> RMSNorm1 -> d_x */
        matmul_tn(D, D, T, dQ, xn1, dlw + ly.wq, 1.0f);
        matmul_tn(D, D, T, dK, xn1, dlw + ly.wk, 1.0f);
        matmul_tn(D, D, T, dV, xn1, dlw + ly.wv, 1.0f);
        matmul_nn(T, D, D, dQ, lw + ly.wq, d_xn1, 0.0f);
        matmul_nn(T, D, D, dK, lw + ly.wk, d_xn1, 1.0f);
        matmul_nn(T, D, D, dV, lw + ly.wv, d_xn1, 1.0f);

        rmsnorm_bwd_seq(x_in, lw + ly.ln1, inv1, d_xn1, d_x, dlw + ly.ln1, T, D);
    }

    /* 6. Token Embeddings backward */
    float *dtok = grad_out + m->off_tok_emb;
    for (int t = 0; t < T; t++) {
        int tok = tokens[t] % V;
        float *dte = dtok + (size_t)tok * D;
        const float *dxt = d_x + (size_t)t * D;
        for (int d = 0; d < D; d++) dte[d] += dxt[d];
    }
    return loss;
}

float llama_forward_backward(
    const LlamaModel *m,
    LlamaActs *a,
    const uint8_t *tokens,
    float *grad_out,
    float grad_scale
) {
    return (float)llama_forward_backward_f64(m, a, tokens, NULL, grad_out, grad_scale);
}

float llama_forward_backward_masked(
    const LlamaModel *m,
    LlamaActs *a,
    const uint8_t *tokens,
    const float *loss_mask,
    float *grad_out,
    float grad_scale
) {
    return (float)llama_forward_backward_f64(m, a, tokens, loss_mask, grad_out, grad_scale);
}

/* ---- O(T) KV-Cache Autoregressive Decode ---- */
LlamaDecodeState *llama_decode_state_create(const LlamaModel *m, int max_ctx) {
    LlamaDecodeState *st = (LlamaDecodeState *)calloc(1, sizeof(LlamaDecodeState));
    st->n_layers = m->cfg.n_layers;
    st->d_model  = m->cfg.d_model;
    st->max_ctx  = max_ctx;
    size_t elems = (size_t)st->n_layers * (size_t)max_ctx * (size_t)st->d_model;
    st->k_cache = (float *)calloc(elems, sizeof(float));
    st->v_cache = (float *)calloc(elems, sizeof(float));
    st->total_bytes = 2 * elems * sizeof(float);
    return st;
}

void llama_decode_state_reset(LlamaDecodeState *st) {
    size_t elems = (size_t)st->n_layers * (size_t)st->max_ctx * (size_t)st->d_model;
    memset(st->k_cache, 0, elems * sizeof(float));
    memset(st->v_cache, 0, elems * sizeof(float));
}

void llama_decode_state_free(LlamaDecodeState *st) {
    if (!st) return;
    free(st->k_cache);
    free(st->v_cache);
    free(st);
}

void llama_decode_step(
    const LlamaModel *m,
    LlamaDecodeState *st,
    uint8_t token,
    int pos,
    float *logits_out
) {
    const LlamaConfig c = m->cfg;
    const LlamaLayerLayout ly = m->layer_lay;
    const int D = c.d_model, H = c.n_heads, HD = D / H, FH = c.ffn_h, V = c.vocab_size, L = c.n_layers;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);

    float x[512], xn1[512], q[512], kvec[512], vvec[512], ctx[512], mid[512], xm[512];
    float hbuf[2048];
    float scores_stack[4096];
    float *scores = (pos < 4096) ? scores_stack : (float *)malloc((size_t)(pos + 1) * sizeof(float));

    int tok = token % V;
    memcpy(x, m->w + m->off_tok_emb + (size_t)tok * D, (size_t)D * sizeof(float));

    int slot = pos < st->max_ctx ? pos : (st->max_ctx - 1);
    int attend_len = slot + 1;

    for (int l = 0; l < L; l++) {
        const float *lw = m->w + m->off_layers + (size_t)l * ly.total;
        float *kc_l = st->k_cache + (size_t)l * st->max_ctx * D;
        float *vc_l = st->v_cache + (size_t)l * st->max_ctx * D;

        rmsnorm_fwd_seq(x, lw + ly.ln1, xn1, NULL, 1, D);

        const float *wq = lw + ly.wq, *wk = lw + ly.wk, *wv = lw + ly.wv, *wo = lw + ly.wo;
        for (int o = 0; o < D; o++) {
            q[o]    = dot_f32_neon(wq + (size_t)o * D, xn1, D);
            kvec[o] = dot_f32_neon(wk + (size_t)o * D, xn1, D);
            vvec[o] = dot_f32_neon(wv + (size_t)o * D, xn1, D);
        }
        apply_rope_vec(q,    pos, H, HD, +1.0f);
        apply_rope_vec(kvec, pos, H, HD, +1.0f);

        memcpy(kc_l + (size_t)slot * D, kvec, (size_t)D * sizeof(float));
        memcpy(vc_l + (size_t)slot * D, vvec, (size_t)D * sizeof(float));

        for (int h = 0; h < H; h++) {
            int ho = h * HD;
            const float *qh = q + ho;
            float mx = -1e30f;
            for (int s = 0; s < attend_len; s++) {
                float sc = dot_f32_neon(qh, kc_l + (size_t)s * D + ho, HD) * inv_sqrt_hd;
                scores[s] = sc;
                if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (int s = 0; s < attend_len; s++) {
                scores[s] = expf(scores[s] - mx);
                sum += scores[s];
            }
            float inv_s = 1.0f / sum;
            float *ch = ctx + ho;
            memset(ch, 0, (size_t)HD * sizeof(float));
            for (int s = 0; s < attend_len; s++) {
                float p = scores[s] * inv_s;
                const float *vs = vc_l + (size_t)s * D + ho;
                for (int d = 0; d < HD; d++) ch[d] += p * vs[d];
            }
        }

        for (int o = 0; o < D; o++) {
            mid[o] = x[o] + dot_f32_neon(wo + (size_t)o * D, ctx, D);
            x[o] = mid[o];
        }

        rmsnorm_fwd_seq(mid, lw + ly.ln2, xm, NULL, 1, D);
        const float *wg = lw + ly.w_gate, *wu = lw + ly.w_up, *wd = lw + ly.w_down;
        for (int i = 0; i < FH; i++) {
            float gv = dot_f32_neon(wg + (size_t)i * D, xm, D);
            float uv = dot_f32_neon(wu + (size_t)i * D, xm, D);
            hbuf[i] = silu_(gv) * uv;
        }
        for (int d = 0; d < D; d++) {
            x[d] += dot_f32_neon(wd + (size_t)d * FH, hbuf, FH);
        }
    }

    rmsnorm_fwd_seq(x, m->w + m->off_lnf, xn1, NULL, 1, D);
    const float *head = m->w + m->off_head;
    for (int v = 0; v < V; v++) logits_out[v] = dot_f32_neon(head + (size_t)v * D, xn1, D);

    if (scores != scores_stack) free(scores);
}

/* ---- Built-in Verification Gates (Causality + Prefill==Decode + Gradient Check) ---- */
int llama_run_self_tests(const LlamaModel *m) {
    const LlamaConfig c = m->cfg;
    const LlamaLayerLayout ly = m->layer_lay;
    const int T = c.seq_len, V = c.vocab_size;
    LlamaActs *a = llama_acts_create(c);
    uint8_t *toks = (uint8_t *)malloc((size_t)(T + 1));
    uint32_t rng = 123456u;
    for (int i = 0; i <= T; i++) toks[i] = (uint8_t)(32 + (lcg_u32(&rng) % 90));

    /* Gate A: Prefill probabilities */
    float *probs_prefill = (float *)malloc((size_t)T * V * sizeof(float));
    llama_forward_backward_f64(m, a, toks, NULL, NULL, 0.0f);
    for (int t = 0; t < T; t++) {
        float *lt = a->logits + (size_t)t * V;
        float sum = 0.0f;
        for (int v = 0; v < V; v++) sum += lt[v];
        for (int v = 0; v < V; v++) probs_prefill[(size_t)t * V + v] = lt[v] / sum;
    }

    /* Gate B: Strict Causality */
    uint8_t *toks_pert = (uint8_t *)malloc((size_t)(T + 1));
    memcpy(toks_pert, toks, (size_t)(T + 1));
    toks_pert[T / 2] = (uint8_t)((toks[T / 2] + 17) % V);
    llama_forward_backward_f64(m, a, toks_pert, NULL, NULL, 0.0f);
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

    /* Gate C: Prefill == KV-Cache Decode */
    LlamaDecodeState *st = llama_decode_state_create(m, T);
    float *step_logits = (float *)malloc((size_t)V * sizeof(float));
    float max_prob_diff = 0.0f;
    for (int t = 0; t < T; t++) {
        llama_decode_step(m, st, toks[t], t, step_logits);
        float mx = -1e30f;
        for (int v = 0; v < V; v++) if (step_logits[v] > mx) mx = step_logits[v];
        float sum = 0.0f;
        for (int v = 0; v < V; v++) { step_logits[v] = expf(step_logits[v] - mx); sum += step_logits[v]; }
        for (int v = 0; v < V; v++) {
            float diff = fabsf((step_logits[v] / sum) - probs_prefill[(size_t)t * V + v]);
            if (diff > max_prob_diff) max_prob_diff = diff;
        }
    }

    /* Gate D: Numerical Gradient Check across every component type */
    float *grad = (float *)calloc(m->total_params, sizeof(float));
    llama_forward_backward_f64(m, a, toks, NULL, grad, 1.0f);
    size_t l0 = m->off_layers;
    size_t l_last = m->off_layers + (size_t)(c.n_layers - 1) * ly.total;
    size_t probe_idx[] = {
        m->off_tok_emb + (size_t)(toks[0] % V) * c.d_model + 3,
        l0 + ly.ln1 + 4,
        l0 + ly.wq + 3 * (size_t)c.d_model + 9,
        l0 + ly.wk + 4 * (size_t)c.d_model + 2,
        l0 + ly.wv + 1 * (size_t)c.d_model + 6,
        l0 + ly.wo + 5 * (size_t)c.d_model + 1,
        l0 + ly.ln2 + 8,
        l0 + ly.w_gate + 7 * (size_t)c.d_model + 4,
        l0 + ly.w_up   + 5 * (size_t)c.d_model + 11,
        l0 + ly.w_down + 2 * (size_t)c.ffn_h + 9,
        l_last + ly.wq + 1 * (size_t)c.d_model + 7,
        l_last + ly.w_down + 3 * (size_t)c.ffn_h + 5,
        m->off_lnf + 6,
        m->off_head + 10 * (size_t)c.d_model + 2
    };
    const char *probe_names[] = {
        "tok_emb", "ln1", "wq", "wk", "wv", "wo", "ln2",
        "w_gate", "w_up", "w_down", "last_wq", "last_wdn", "lnf", "head"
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
        double lp = llama_forward_backward_f64(m, a, toks, NULL, NULL, 0.0f);
        w_mut[idx] = orig - eps;
        double lm = llama_forward_backward_f64(m, a, toks, NULL, NULL, 0.0f);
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

    printf("[SELF-TEST LLAMA] L=%d D=%d T=%d params=%.2fM | Causality=%.2e | Prefill==Decode=%.2e | GradCheck(%d probes)=%.4f\n",
           c.n_layers, c.d_model, c.seq_len, (double)m->total_params / 1e6,
           max_causal_leak, max_prob_diff, n_probes, max_rel);

    int ok = (max_causal_leak < 1e-6f) && (max_prob_diff < 1e-4f) && (max_rel < 0.06f);
    free(grad); free(step_logits); free(probs_prefill); free(toks);
    llama_decode_state_free(st);
    llama_acts_free(a);
    return ok;
}
