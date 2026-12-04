/*
 * hydra_omega_bench.c — Falsification Suite for the HYDRA-Omega Post-Transformer Architecture
 *
 *   HYDRA-Omega unifies our 4 empirically verified non-Transformer pillars:
 *     1. Windowless Streaming Memory: NoPE + DilConv + Multi-Scale Padé-GLA (O(1) RAM)
 *     2. Free Geometry Experts: Zero-Matrix Walsh-Hadamard (FWHT-ODO) + Diverse Padé (E=32..64)
 *     3. Minimal Isometric Core: Dense Q/K/V/O + compact Shared FFN under AMX Muon
 *     4. Compact Depth/Width Reuse: Reinvesting saved MoE bytes into 2L x 2 Loop, 7L Depth, or D=512 Width
 *
 *   --self-test : Verify D=256/E=64 and D=512/H=16/E=32/2Lx2 Causality + Prefill==Decode + GradCheck
 *   --test1     : Unified HYDRA-Omega vs Llama-3 4.43M (Muon) & Dense HYDRA-GR-KAN 4.42M (Muon)
 *                 on enwik8 (10 MB) and big_code_corpus.txt (500 KB)
 *   --test2     : Scaling Law Falsification D = 128 -> 256 -> 512 (Dense GR-KAN vs FWHT+Padé E=16 & E=64)
 */
#include "hydra_model.h"
#include "llama_model.h"
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static uint8_t *load_file_cap(const char *path, size_t cap, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    size_t n = (size_t)sz;
    if (cap > 0 && n > cap) n = cap;
    uint8_t *buf = (uint8_t *)malloc(n);
    *out_len = fread(buf, 1, n, f);
    fclose(f);
    return buf;
}

static inline int is_fwht_kan(int kan_mode) {
    return (kan_mode == HYDRA_KAN_FWHT_RELU2) || (kan_mode == HYDRA_KAN_FWHT_PADE);
}

static inline int has_pade_kan(int kan_mode) {
    return (kan_mode == HYDRA_KAN_GR_PADE) || (kan_mode == HYDRA_KAN_FWHT_PADE);
}

/* ---- AMX 5-Step Quintic Newton-Schulz Muon + AdamW ---- */
static void muon_update_matrix(
    float *W, const float *G, float *M, int R, int C,
    float lr, float wd, float clip, float *X, float *A, float *B, float *Tbuf
) {
    const size_t N = (size_t)R * (size_t)C;
    const float beta = 0.95f;
    double norm2 = 0.0;
    for (size_t i = 0; i < N; i++) {
        float g = G[i] * clip;
        float m = beta * M[i] + g;
        M[i] = m;
        float u = g + beta * m;
        X[i] = u;
        norm2 += (double)u * (double)u;
    }
    float inv_norm = 1.0f / ((float)sqrt(norm2) + 1e-7f);
    for (size_t i = 0; i < N; i++) X[i] *= inv_norm;
    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    if (R <= C) {
        for (int it = 0; it < 5; it++) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, R, R, C, 1.0f, X, C, X, C, 0.0f, A, R);
            memcpy(B, A, (size_t)R * R * sizeof(float));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, R, R, R, c, A, R, A, R, b, B, R);
            memcpy(Tbuf, X, N * sizeof(float));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, R, C, R, 1.0f, B, R, X, C, a, Tbuf, C);
            memcpy(X, Tbuf, N * sizeof(float));
        }
    } else {
        for (int it = 0; it < 5; it++) {
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, C, C, R, 1.0f, X, C, X, C, 0.0f, A, C);
            memcpy(B, A, (size_t)C * C * sizeof(float));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C, C, C, c, A, C, A, C, b, B, C);
            memcpy(Tbuf, X, N * sizeof(float));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, R, C, C, 1.0f, X, C, B, C, a, Tbuf, C);
            memcpy(X, Tbuf, N * sizeof(float));
        }
    }
    int mx_dim = R > C ? R : C;
    float eff_lr = lr * 0.2f * sqrtf((float)mx_dim);
    float decay_mul = 1.0f - lr * wd;
    for (size_t i = 0; i < N; i++) W[i] = W[i] * decay_mul - eff_lr * X[i];
}

static void adamw_range(
    float *w, const float *grad, float *m1, float *m2, size_t off, size_t len,
    float lr, float wd, float clip, float inv_bc1, float inv_bc2
) {
    for (size_t i = off; i < off + len; i++) {
        float g = grad[i] * clip;
        m1[i] = 0.9f * m1[i] + 0.1f * g;
        m2[i] = 0.999f * m2[i] + 0.001f * g * g;
        w[i] -= lr * ((m1[i] * inv_bc1) / (sqrtf(m2[i] * inv_bc2) + 1e-8f) + wd * w[i]);
    }
}

static void hydra_muon_step(
    HydraModel *m, const float *grad_sum, float *m1, float *m2,
    float lr, float wd, int step
) {
    const size_t P = m->total_params;
    double norm2 = 0.0;
    for (size_t i = 0; i < P; i++) norm2 += (double)grad_sum[i] * (double)grad_sum[i];
    float gnorm = (float)sqrt(norm2);
    float clip = gnorm > 1.0f ? (1.0f / gnorm) : 1.0f;
    float inv_bc1 = 1.0f / (1.0f - powf(0.9f, (float)step));
    float inv_bc2 = 1.0f / (1.0f - powf(0.999f, (float)step));

    const HydraConfig c = m->cfg;
    const HydraLayerLayout ly = m->layer_lay;
    const int D = c.d_model, E = c.n_experts, EH = c.exp_h, GH = c.gpu_h;

    adamw_range(m->w, grad_sum, m1, m2, m->off_tok_emb, (size_t)c.vocab_size * D, lr, wd, clip, inv_bc1, inv_bc2);
    if (!c.no_pos_emb) {
        adamw_range(m->w, grad_sum, m1, m2, m->off_pos_emb, (size_t)c.seq_len * D, lr, wd, clip, inv_bc1, inv_bc2);
    }
    if (c.n_loops > 1) {
        adamw_range(m->w, grad_sum, m1, m2, m->off_loop_gates, (size_t)(c.n_loops - 1) * D, lr, wd, clip, inv_bc1, inv_bc2);
    }
    adamw_range(m->w, grad_sum, m1, m2, m->off_lnf,  (size_t)D,                lr, wd, clip, inv_bc1, inv_bc2);
    adamw_range(m->w, grad_sum, m1, m2, m->off_head, (size_t)c.vocab_size * D, lr, wd, clip, inv_bc1, inv_bc2);

    dispatch_apply((size_t)c.n_layers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t l) {
        size_t base = m->off_layers + l * ly.total;
        adamw_range(m->w, grad_sum, m1, m2, base + ly.ln1,    (size_t)D,                lr, wd, clip, inv_bc1, inv_bc2);
        adamw_range(m->w, grad_sum, m1, m2, base + ly.conv,   (size_t)HYDRA_N_TAPS * D, lr, wd, clip, inv_bc1, inv_bc2);
        adamw_range(m->w, grad_sum, m1, m2, base + ly.decay,  (size_t)c.n_heads,        lr, wd, clip, inv_bc1, inv_bc2);
        if (c.gla_kan) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.gla_kan,
                        (size_t)c.n_heads * HYDRA_PADE_COEFFS, lr, wd, clip, inv_bc1, inv_bc2);
        }
        adamw_range(m->w, grad_sum, m1, m2, base + ly.ln2,    (size_t)D,                lr, wd, clip, inv_bc1, inv_bc2);
        adamw_range(m->w, grad_sum, m1, m2, base + ly.router, (size_t)E * D,            lr, wd, clip, inv_bc1, inv_bc2);
        if (has_pade_kan(c.kan_mode)) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.kan,
                        (size_t)E * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS, lr, wd, clip, inv_bc1, inv_bc2);
        }
        if (is_fwht_kan(c.kan_mode)) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.ew1, (size_t)E * 3 * D, lr, wd, clip, inv_bc1, inv_bc2);
        }

        int max_r = GH > D ? GH : D;
        if (EH > max_r) max_r = EH;
        size_t mat_sz = (size_t)max_r * (size_t)D;
        size_t sq_sz  = (size_t)D * (size_t)D;
        float *X    = (float *)malloc((2 * mat_sz + 2 * sq_sz) * sizeof(float));
        float *Tbuf = X + mat_sz;
        float *A    = Tbuf + mat_sz;
        float *B    = A + sq_sz;

        muon_update_matrix(m->w + base + ly.wq, grad_sum + base + ly.wq, m1 + base + ly.wq, D, D, lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wk, grad_sum + base + ly.wk, m1 + base + ly.wk, D, D, lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wv, grad_sum + base + ly.wv, m1 + base + ly.wv, D, D, lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wo, grad_sum + base + ly.wo, m1 + base + ly.wo, D, D, lr, wd, clip, X, A, B, Tbuf);
        if (GH > 0) {
            muon_update_matrix(m->w + base + ly.gw1, grad_sum + base + ly.gw1, m1 + base + ly.gw1, GH, D, lr, wd, clip, X, A, B, Tbuf);
            muon_update_matrix(m->w + base + ly.gw2, grad_sum + base + ly.gw2, m1 + base + ly.gw2, D, GH, lr, wd, clip, X, A, B, Tbuf);
        }
        if (!is_fwht_kan(c.kan_mode)) {
            for (int e = 0; e < E; e++) {
                size_t o1 = base + ly.ew1 + (size_t)e * EH * D;
                size_t o2 = base + ly.ew2 + (size_t)e * D * EH;
                muon_update_matrix(m->w + o1, grad_sum + o1, m1 + o1, EH, D,  lr, wd, clip, X, A, B, Tbuf);
                muon_update_matrix(m->w + o2, grad_sum + o2, m1 + o2, D,  EH, lr, wd, clip, X, A, B, Tbuf);
            }
        }
        free(X);
    });
}

static void llama_muon_step(
    LlamaModel *m, const float *grad_sum, float *m1, float *m2,
    float lr, float wd, int step
) {
    const size_t P = m->total_params;
    double norm2 = 0.0;
    for (size_t i = 0; i < P; i++) norm2 += (double)grad_sum[i] * (double)grad_sum[i];
    float gnorm = (float)sqrt(norm2);
    float clip = gnorm > 1.0f ? (1.0f / gnorm) : 1.0f;
    float inv_bc1 = 1.0f / (1.0f - powf(0.9f, (float)step));
    float inv_bc2 = 1.0f / (1.0f - powf(0.999f, (float)step));

    const LlamaConfig c = m->cfg;
    const LlamaLayerLayout ly = m->layer_lay;
    const int D = c.d_model, FH = c.ffn_h;
    adamw_range(m->w, grad_sum, m1, m2, m->off_tok_emb, (size_t)c.vocab_size * D, lr, wd, clip, inv_bc1, inv_bc2);
    adamw_range(m->w, grad_sum, m1, m2, m->off_lnf,     (size_t)D,                lr, wd, clip, inv_bc1, inv_bc2);
    adamw_range(m->w, grad_sum, m1, m2, m->off_head,    (size_t)c.vocab_size * D, lr, wd, clip, inv_bc1, inv_bc2);

    dispatch_apply((size_t)c.n_layers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t l) {
        size_t base = m->off_layers + l * ly.total;
        adamw_range(m->w, grad_sum, m1, m2, base + ly.ln1, (size_t)D, lr, wd, clip, inv_bc1, inv_bc2);
        adamw_range(m->w, grad_sum, m1, m2, base + ly.ln2, (size_t)D, lr, wd, clip, inv_bc1, inv_bc2);

        float *X = (float *)malloc((2 * (size_t)FH * D + 2 * (size_t)D * D) * sizeof(float));
        float *Tbuf = X + (size_t)FH * D;
        float *A = Tbuf + (size_t)FH * D;
        float *B = A + (size_t)D * D;

        muon_update_matrix(m->w + base + ly.wq,     grad_sum + base + ly.wq,     m1 + base + ly.wq,     D,  D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wk,     grad_sum + base + ly.wk,     m1 + base + ly.wk,     D,  D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wv,     grad_sum + base + ly.wv,     m1 + base + ly.wv,     D,  D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wo,     grad_sum + base + ly.wo,     m1 + base + ly.wo,     D,  D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.w_gate, grad_sum + base + ly.w_gate, m1 + base + ly.w_gate, FH, D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.w_up,   grad_sum + base + ly.w_up,   m1 + base + ly.w_up,   FH, D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.w_down, grad_sum + base + ly.w_down, m1 + base + ly.w_down, D,  FH, lr, wd, clip, X, A, B, Tbuf);
        free(X);
    });
}

/* ---- Train & Eval Helpers ---- */
static void train_hydra(
    HydraModel *m, const uint8_t *tr, size_t tr_len,
    int steps, int batch, float peak_lr, double *out_tok_s, double *out_wall
) {
    const int T = m->cfg.seq_len;
    const size_t P = m->total_params;
    HydraActs **pool = (HydraActs **)malloc((size_t)batch * sizeof(HydraActs *));
    float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
    for (int b = 0; b < batch; b++) {
        pool[b] = hydra_acts_create(m->cfg);
        gpool[b] = (float *)malloc(P * sizeof(float));
    }
    float *gsum = (float *)malloc(P * sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float));
    float *m2 = (float *)calloc(P, sizeof(float));
    uint32_t rng = 2026u;
    size_t max_off = tr_len - (size_t)(T + 1);
    double t0 = now_sec();

    for (int s = 1; s <= steps; s++) {
        size_t offs[16];
        for (int b = 0; b < batch; b++) offs[b] = (size_t)xorshift32(&rng) % max_off;
        size_t *op = offs;
        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(gpool[b], 0, P * sizeof(float));
            hydra_forward_backward(m, pool[b], tr + op[b], gpool[b], 1.0f / (float)batch);
        });
        memset(gsum, 0, P * sizeof(float));
        for (int b = 0; b < batch; b++) {
            const float *gb = gpool[b];
            for (size_t i = 0; i < P; i++) gsum[i] += gb[i];
        }
        float lr = peak_lr;
        int warm = steps / 10;
        if (s < warm) lr = peak_lr * ((float)s / (float)warm);
        else {
            float prog = (float)(s - warm) / (float)(steps - warm + 1);
            lr = peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
        }
        hydra_muon_step(m, gsum, m1, m2, lr, 0.01f, s);
    }
    double dt = now_sec() - t0;
    if (out_wall)  *out_wall  = dt;
    if (out_tok_s) *out_tok_s = (double)steps * batch * T / dt;
    for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); }
    free(pool); free(gpool); free(gsum); free(m1); free(m2);
}

static void train_llama(
    LlamaModel *m, const uint8_t *tr, size_t tr_len,
    int steps, int batch, float peak_lr, double *out_tok_s, double *out_wall
) {
    const int T = m->cfg.seq_len;
    const size_t P = m->total_params;
    LlamaActs **pool = (LlamaActs **)malloc((size_t)batch * sizeof(LlamaActs *));
    float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
    for (int b = 0; b < batch; b++) {
        pool[b] = llama_acts_create(m->cfg);
        gpool[b] = (float *)malloc(P * sizeof(float));
    }
    float *gsum = (float *)malloc(P * sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float));
    float *m2 = (float *)calloc(P, sizeof(float));
    uint32_t rng = 2026u;
    size_t max_off = tr_len - (size_t)(T + 1);
    double t0 = now_sec();

    for (int s = 1; s <= steps; s++) {
        size_t offs[16];
        for (int b = 0; b < batch; b++) offs[b] = (size_t)xorshift32(&rng) % max_off;
        size_t *op = offs;
        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(gpool[b], 0, P * sizeof(float));
            llama_forward_backward(m, pool[b], tr + op[b], gpool[b], 1.0f / (float)batch);
        });
        memset(gsum, 0, P * sizeof(float));
        for (int b = 0; b < batch; b++) {
            const float *gb = gpool[b];
            for (size_t i = 0; i < P; i++) gsum[i] += gb[i];
        }
        float lr = peak_lr;
        int warm = steps / 10;
        if (s < warm) lr = peak_lr * ((float)s / (float)warm);
        else {
            float prog = (float)(s - warm) / (float)(steps - warm + 1);
            lr = peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
        }
        llama_muon_step(m, gsum, m1, m2, lr, 0.01f, s);
    }
    double dt = now_sec() - t0;
    if (out_wall)  *out_wall  = dt;
    if (out_tok_s) *out_tok_s = (double)steps * batch * T / dt;
    for (int b = 0; b < batch; b++) { llama_acts_free(pool[b]); free(gpool[b]); }
    free(pool); free(gpool); free(gsum); free(m1); free(m2);
}

static float eval_hydra(const HydraModel *m, const uint8_t *val, size_t val_len, int n_win) {
    int T = m->cfg.seq_len;
    size_t max_off = val_len - (size_t)(T + 1);
    float losses[32];
    float *lp = losses;
    if (n_win > 32) n_win = 32;
    dispatch_apply((size_t)n_win, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
        size_t off = (w * max_off) / (size_t)(n_win > 1 ? n_win - 1 : 1);
        HydraActs *a = hydra_acts_create(m->cfg);
        lp[w] = hydra_forward_backward(m, a, val + off, NULL, 0.0f);
        hydra_acts_free(a);
    });
    double s = 0.0;
    for (int w = 0; w < n_win; w++) s += losses[w];
    return (float)(s / n_win);
}

static float eval_llama(const LlamaModel *m, const uint8_t *val, size_t val_len, int n_win) {
    int T = m->cfg.seq_len;
    size_t max_off = val_len - (size_t)(T + 1);
    float losses[32];
    float *lp = losses;
    if (n_win > 32) n_win = 32;
    dispatch_apply((size_t)n_win, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
        size_t off = (w * max_off) / (size_t)(n_win > 1 ? n_win - 1 : 1);
        LlamaActs *a = llama_acts_create(m->cfg);
        lp[w] = llama_forward_backward(m, a, val + off, NULL, 0.0f);
        llama_acts_free(a);
    });
    double s = 0.0;
    for (int w = 0; w < n_win; w++) s += losses[w];
    return (float)(s / n_win);
}

static double bench_hydra_decode(const HydraModel *m, int n_tok) {
    HydraDecodeState *st = hydra_decode_state_create(m);
    float logits[256];
    double t0 = now_sec();
    for (int i = 0; i < n_tok; i++) {
        hydra_decode_step(m, st, (uint8_t)('a' + (i % 26)), i, HYDRA_QUANT_FP32, logits);
    }
    double dt = now_sec() - t0;
    hydra_decode_state_free(st);
    return (double)n_tok / dt;
}

static double bench_llama_decode(const LlamaModel *m, int n_tok) {
    LlamaDecodeState *st = llama_decode_state_create(m, n_tok + 16);
    float logits[256];
    double t0 = now_sec();
    for (int i = 0; i < n_tok; i++) {
        llama_decode_step(m, st, (uint8_t)('a' + (i % 26)), i, logits);
    }
    double dt = now_sec() - t0;
    llama_decode_state_free(st);
    return (double)n_tok / dt;
}

/* =========================================================================
 * SELF-TESTS AT D=256/E=64 AND D=512/H=16/E=32/2Lx2
 * ========================================================================= */
static int run_self_tests(void) {
    printf("===============================================================================\n");
    printf("  HYDRA-OMEGA SELF-TESTS (D=256/E=64 & D=512/H=16/E=32/2Lx2)\n");
    printf("===============================================================================\n");
    int ok = 1;
    {
        HydraConfig c = hydra_default_config();
        c.seq_len = 64; c.n_layers = 2; c.d_model = 256; c.n_heads = 8;
        c.n_experts = 64; c.gpu_h = 512;
        c.kan_mode = HYDRA_KAN_FWHT_PADE; c.gla_kan = 1; c.kan_diverse_init = 1;
        c.gla_multiscale = 1; c.no_pos_emb = 1;
        HydraModel *m = hydra_model_create(c, 42u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    {
        HydraConfig c = hydra_looped_config(0, 2, 2, 0);
        c.seq_len = 64; c.d_model = 512; c.n_heads = 16;
        c.n_experts = 32; c.gpu_h = 512;
        c.kan_mode = HYDRA_KAN_FWHT_PADE; c.gla_kan = 1; c.kan_diverse_init = 1;
        c.gla_multiscale = 1; c.no_pos_emb = 1;
        HydraModel *m = hydra_model_create(c, 43u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    printf("Self-tests: %s\n\n", ok ? "ALL PASSED" : "FAILED!");
    return ok;
}

/* =========================================================================
 * TEST 1: UNIFIED HYDRA-OMEGA SHOWDOWN VS LLAMA-3 4.43M & DENSE HYDRA 4.42M
 * ========================================================================= */
static void run_test1_domain(const char *label, const uint8_t *buf, size_t len, int steps) {
    size_t split = (len * 9) / 10;
    const uint8_t *tr = buf, *va = buf + split;
    size_t tr_len = split, va_len = len - split;

    printf("  --- Domain: %s (%.2f MB, %d steps x batch=8 = %.2fM tok, ALL Muon!) ---\n",
           label, (double)len / (1024.0 * 1024.0), steps, (double)steps * 8 * 256 / 1e6);
    printf("  %-34s | %6s | %7s | %7s | %6s | %6s | %7s | %6s | %7s\n",
           "Architecture", "Params", "RAM@8K", "ValLoss", "bpb", "ppl", "Tr tok/s", "Wall", "Dec tok/s");
    printf("  -----------------------------------+--------+---------+---------+--------+--------+---------+--------+---------\n");

    /* 1. Llama-3 4L Dense (Muon) */
    {
        LlamaConfig lc = llama_default_config();
        LlamaModel *lm = llama_model_create(lc, 42u);
        double tps = 0.0, wall = 0.0;
        train_llama(lm, tr, tr_len, steps, 8, 3e-3f, &tps, &wall);
        float vl = eval_llama(lm, va, va_len, 24);
        double dtps = bench_llama_decode(lm, 512);
        LlamaDecodeState *st8 = llama_decode_state_create(lm, 8192);
        double ram_mb = (double)st8->total_bytes / (1024.0 * 1024.0);
        llama_decode_state_free(st8);
        printf("  %-34s | %5.2fM | %4.1f MB | %7.4f | %6.3f | %6.2f | %6.1fk | %5.1fs | %6.1fk\n",
               "Llama-3 4L Dense (RoPE+SwiGLU)", (double)lm->total_params / 1e6, ram_mb,
               vl, vl / logf(2.0f), expf(vl), tps / 1e3, wall, dtps / 1e3);
        llama_model_free(lm);
    }

    struct {
        const char *name;
        int n_core;
        int n_loops;
        int d_model;
        int n_heads;
        int n_experts;
        int exp_h;
        int gpu_h;
        int kan_mode;
        int gla_ms;
        int nope;
    } models[] = {
        /* 2. Previous champion: Dense HYDRA-GR-KAN 4.42M */
        { "HYDRA-GR-KAN 4L Dense (prev best)", 4, 1, 256,  8, 16, 64, 512, HYDRA_KAN_GR_PADE,   0, 0 },
        /* 3. HYDRA-Omega-Lite: 2Lx2 Loop, 64x FWHT-Padé (1.42M = 3.1x smaller!) */
        { "HYDRA-Omega-Lite (2Lx2, E64)",      2, 2, 256,  8, 64, 64, 512, HYDRA_KAN_FWHT_PADE, 1, 1 },
        /* 4. HYDRA-Omega-4L: 4L, 64x FWHT-Padé (2.61M = 1.7x smaller!) */
        { "HYDRA-Omega-4L   (4L,   E64)",      4, 1, 256,  8, 64, 64, 512, HYDRA_KAN_FWHT_PADE, 1, 1 },
        /* 5. HYDRA-Omega-Deep: reinvest saved MoE into 7L depth (4.06M, matched!) */
        { "HYDRA-Omega-Deep (7L,   E32)",      7, 1, 256,  8, 32, 64, 512, HYDRA_KAN_FWHT_PADE, 1, 1 },
        /* 6. HYDRA-Omega-Wide: reinvest saved MoE into D=512 2Lx2 (3.59M!) */
        { "HYDRA-Omega-Wide (D512, 2Lx2,E32)", 2, 2, 512, 16, 32, 64, 512, HYDRA_KAN_FWHT_PADE, 1, 1 }
    };
    int n_m = (int)(sizeof(models) / sizeof(models[0]));

    for (int i = 0; i < n_m; i++) {
        HydraConfig c = hydra_looped_config(0, models[i].n_core, models[i].n_loops, 0);
        c.d_model = models[i].d_model;
        c.n_heads = models[i].n_heads;
        c.n_experts = models[i].n_experts;
        c.exp_h = models[i].exp_h;
        c.gpu_h = models[i].gpu_h;
        c.kan_mode = models[i].kan_mode;
        c.gla_kan = 1;
        c.kan_diverse_init = 1;
        c.gla_multiscale = models[i].gla_ms;
        c.no_pos_emb = models[i].nope;

        HydraModel *m = hydra_model_create(c, 42u);
        double tps = 0.0, wall = 0.0;
        train_hydra(m, tr, tr_len, steps, 8, 3e-3f, &tps, &wall);
        float vl = eval_hydra(m, va, va_len, 24);
        double dtps = bench_hydra_decode(m, 512);
        HydraDecodeState *st8 = hydra_decode_state_create_ctx(m, 8192);
        double ram_kb = (double)st8->total_bytes / 1024.0;
        hydra_decode_state_free(st8);
        printf("  %-34s | %5.2fM | %4.0f KB | %7.4f | %6.3f | %6.2f | %6.1fk | %5.1fs | %6.1fk\n",
               models[i].name, (double)m->total_params / 1e6, ram_kb,
               vl, vl / logf(2.0f), expf(vl), tps / 1e3, wall, dtps / 1e3);
        hydra_model_free(m);
    }
    printf("\n");
}

static void run_test1(void) {
    printf("===============================================================================\n");
    printf("  TEST 1: UNIFIED HYDRA-OMEGA SHOWDOWN (All 4 Pillars vs Llama-3 & Dense HYDRA)\n");
    printf("===============================================================================\n");
    size_t wiki_len = 0;
    uint8_t *wiki = load_file_cap("data/enwik8", 10 * 1024 * 1024, &wiki_len);
    if (wiki) {
        run_test1_domain("enwik8 (10 MB Wikipedia)", wiki, wiki_len, 800);
        free(wiki);
    }
    size_t code_len = 0;
    uint8_t *code = load_file_cap("data/big_code_corpus.txt", 0, &code_len);
    if (code) {
        run_test1_domain("big_code_corpus.txt (Rust+C)", code, code_len, 600);
        free(code);
    }
}

/* =========================================================================
 * TEST 2: SCALING LAW FALSIFICATION (D = 128 -> 256 -> 512 on 10 MB enwik8)
 * ========================================================================= */
static void run_test2(void) {
    printf("===============================================================================\n");
    printf("  TEST 2: SCALING LAW FALSIFICATION (D = 128 -> 256 -> 512 on 10 MB enwik8)\n");
    printf("  Does FWHT+Padé (O(D) params) hold up against Dense GR-KAN (O(D^2)) as D grows?\n");
    printf("===============================================================================\n");

    size_t wiki_len = 0;
    uint8_t *wiki = load_file_cap("data/enwik8", 10 * 1024 * 1024, &wiki_len);
    if (!wiki) { printf("  [ERR] data/enwik8 not found.\n"); return; }
    size_t split = (wiki_len * 9) / 10;
    const uint8_t *tr = wiki, *va = wiki + split;
    size_t tr_len = split, va_len = wiki_len - split;

    printf("  %-34s | %6s | %8s | %7s | %6s | %7s | %7s | %7s\n",
           "Scale & Expert Type (600 steps)", "Params", "ExpBytes", "ValLoss", "ppl", "Gap vs D", "Tr tok/s", "Dec tok/s");
    printf("  -----------------------------------+--------+----------+---------+--------+----------+---------+---------\n");

    int Ds[3]  = { 128, 256, 512 };
    int Hs[3]  = {   4,   8,  16 }; /* constant head_dim = 32 */
    int EHs[3] = {  32,  64, 128 };
    int GHs[3] = { 256, 512, 1024 };

    for (int si = 0; si < 3; si++) {
        int D = Ds[si], H = Hs[si], EH = EHs[si], GH = GHs[si];
        float dense_vl = 0.0f;

        struct { const char *tag; int kan_mode; int E; } variants[3] = {
            { "Dense GR-KAN (E=16)", HYDRA_KAN_GR_PADE,   16 },
            { "FWHT + Padé  (E=16)", HYDRA_KAN_FWHT_PADE, 16 },
            { "FWHT + Padé  (E=64)", HYDRA_KAN_FWHT_PADE, 64 }
        };

        for (int vi = 0; vi < 3; vi++) {
            HydraConfig c = hydra_default_config();
            c.n_layers = 4; c.d_model = D; c.n_heads = H;
            c.n_experts = variants[vi].E; c.exp_h = EH; c.gpu_h = GH;
            c.kan_mode = variants[vi].kan_mode;
            c.gla_kan = 1; c.kan_diverse_init = 1;
            c.gla_multiscale = 1; c.no_pos_emb = 1;

            HydraModel *m = hydra_model_create(c, 42u);
            size_t exp_f = is_fwht_kan(c.kan_mode)
                ? (size_t)c.n_layers * c.n_experts * (3 * (size_t)D + HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS)
                : (size_t)c.n_layers * c.n_experts * (2 * (size_t)EH * D + HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS);
            double exp_kb = (double)exp_f * 4.0 / 1024.0;
            char eb_str[32];
            if (exp_kb >= 1024.0) snprintf(eb_str, sizeof(eb_str), "%5.2f MB", exp_kb / 1024.0);
            else                  snprintf(eb_str, sizeof(eb_str), "%5.1f KB", exp_kb);

            double tps = 0.0, wall = 0.0;
            train_hydra(m, tr, tr_len, 600, 8, 3e-3f, &tps, &wall);
            float vl = eval_hydra(m, va, va_len, 24);
            double dtps = bench_hydra_decode(m, 512);
            if (vi == 0) dense_vl = vl;

            char label[64], gap_str[32];
            snprintf(label, sizeof(label), "D=%3d %s", D, variants[vi].tag);
            if (vi == 0) snprintf(gap_str, sizeof(gap_str), "baseline");
            else         snprintf(gap_str, sizeof(gap_str), "%+.4f", vl - dense_vl);

            printf("  %-34s | %5.2fM | %8s | %7.4f | %6.2f | %8s | %6.1fk | %6.1fk\n",
                   label, (double)m->total_params / 1e6, eb_str, vl, expf(vl), gap_str, tps / 1e3, dtps / 1e3);
            hydra_model_free(m);
        }
        printf("  -----------------------------------+--------+----------+---------+--------+----------+---------+---------\n");
    }
    printf("\n");
    free(wiki);
}

int main(int argc, char **argv) {
    int do_st = 0, do_t1 = 0, do_t2 = 0;
    if (argc <= 1) {
        do_st = do_t1 = do_t2 = 1;
    } else {
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--all") == 0)            { do_st = do_t1 = do_t2 = 1; }
            else if (strcmp(argv[i], "--self-test") == 0) do_st = 1;
            else if (strcmp(argv[i], "--test1") == 0)     do_t1 = 1;
            else if (strcmp(argv[i], "--test2") == 0)     do_t2 = 1;
        }
    }
    if (do_st && !run_self_tests()) return 1;
    if (do_t1) run_test1();
    if (do_t2) run_test2();
    return 0;
}
