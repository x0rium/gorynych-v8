/*
 * research_abc.c — Three Falsifiable Post-Transformer Experiments on HYDRA-UMA
 *
 *   Exp A: Isometric Neural CPU (Deep Recurrence-in-Depth K=1,2,4,8 on 1L core)
 *          Multi-Hop Pointer Chasing (H=1..6 ID, H=7..8 OOD) vs 4L Dense Llama-3
 *          + Muon vs AdamW deep-loop stability (rank & norm across ticks k=1..8).
 *
 *   Exp B: Free Geometry (Zero-Matrix Walsh-Hadamard FWHT + Padé vs Dense MoE)
 *          Controlled comparison on real Rust+C code AND enwik8:
 *          Dense ReLU^2 vs Dense GR-KAN vs FWHT+ReLU^2 vs FWHT+Padé vs Pure FWHT (gpu_h=0).
 *
 *   Exp C: Pure O(1) Multi-Scale Sharp Memory (Zero-Shot 256 -> 8192 Recall)
 *          Multi-Key Associative Recall with REAL code distractors at distances
 *          L = 128, 256, 512, 1024, 2048, 4096, 8192 (32x beyond training length!):
 *          Default GLA vs MultiScale-ELU vs MultiScale-Padé (264 KB O(1)) vs Hybrid 3:1.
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

static uint8_t *load_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    *out_len = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    return buf;
}

static inline float pade_eval_(float x, const float *c) {
    float x2 = x * x, x3 = x2 * x;
    float P = c[0] + c[1] * x + c[2] * x2 + c[3] * x3;
    float q = c[4] * x + c[5] * x2;
    return P / (1.0f + sqrtf(q * q + 1e-4f));
}

static inline float gla_phi_eval_(float x, const float *c) {
    float f = pade_eval_(x, c);
    return f * f + 1e-3f;
}

static inline int is_fwht_kan(int kan_mode) {
    return (kan_mode == HYDRA_KAN_FWHT_RELU2) || (kan_mode == HYDRA_KAN_FWHT_PADE);
}

static inline int has_pade_kan(int kan_mode) {
    return (kan_mode == HYDRA_KAN_GR_PADE) || (kan_mode == HYDRA_KAN_FWHT_PADE);
}

/* ---- Optimizers: AMX 5-step Quintic Newton-Schulz Muon + AdamW ---- */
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

static void hydra_opt_step(
    HydraModel *m, const float *grad_sum, float *m1, float *m2,
    float lr, float wd, int step, int use_muon
) {
    const size_t P = m->total_params;
    double norm2 = 0.0;
    for (size_t i = 0; i < P; i++) norm2 += (double)grad_sum[i] * (double)grad_sum[i];
    float gnorm = (float)sqrt(norm2);
    float clip = gnorm > 1.0f ? (1.0f / gnorm) : 1.0f;
    float inv_bc1 = 1.0f / (1.0f - powf(0.9f, (float)step));
    float inv_bc2 = 1.0f / (1.0f - powf(0.999f, (float)step));

    if (!use_muon) {
        adamw_range(m->w, grad_sum, m1, m2, 0, P, lr, wd, clip, inv_bc1, inv_bc2);
        return;
    }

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
            /* 1D diagonal scaling vectors -> AdamW */
            adamw_range(m->w, grad_sum, m1, m2, base + ly.ew1,
                        (size_t)E * 3 * D, lr, wd, clip, inv_bc1, inv_bc2);
        }

        int max_r = GH > D ? GH : D;
        float *X = (float *)malloc((2 * (size_t)max_r * D + 2 * (size_t)D * D) * sizeof(float));
        float *Tbuf = X + (size_t)max_r * D;
        float *A = Tbuf + (size_t)max_r * D;
        float *B = A + (size_t)D * D;

        muon_update_matrix(m->w + base + ly.wq, grad_sum + base + ly.wq, m1 + base + ly.wq, D, D, lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wk, grad_sum + base + ly.wk, m1 + base + ly.wk, D, D, lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wv, grad_sum + base + ly.wv, m1 + base + ly.wv, D, D, lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wo, grad_sum + base + ly.wo, m1 + base + ly.wo, D, D, lr, wd, clip, X, A, B, Tbuf);
        if (GH > 0) {
            muon_update_matrix(m->w + base + ly.gw1, grad_sum + base + ly.gw1, m1 + base + ly.gw1, GH, D, lr, wd, clip, X, A, B, Tbuf);
            muon_update_matrix(m->w + base + ly.gw2, grad_sum + base + ly.gw2, m1 + base + ly.gw2, D, GH, lr, wd, clip, X, A, B, Tbuf);
        }
        if (!is_fwht_kan(c.kan_mode)) {
            int in_e = (c.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * D) : D;
            for (int e = 0; e < E; e++) {
                size_t o1 = base + ly.ew1 + (size_t)e * EH * in_e;
                size_t o2 = base + ly.ew2 + (size_t)e * D * EH;
                muon_update_matrix(m->w + o1, grad_sum + o1, m1 + o1, EH, in_e, lr, wd, clip, X, A, B, Tbuf);
                muon_update_matrix(m->w + o2, grad_sum + o2, m1 + o2, D,  EH,   lr, wd, clip, X, A, B, Tbuf);
            }
        }
        free(X);
    });
}

static void llama_opt_step(
    LlamaModel *m, const float *grad_sum, float *m1, float *m2,
    float lr, float wd, int step, int use_muon
) {
    const size_t P = m->total_params;
    double norm2 = 0.0;
    for (size_t i = 0; i < P; i++) norm2 += (double)grad_sum[i] * (double)grad_sum[i];
    float gnorm = (float)sqrt(norm2);
    float clip = gnorm > 1.0f ? (1.0f / gnorm) : 1.0f;
    float inv_bc1 = 1.0f / (1.0f - powf(0.9f, (float)step));
    float inv_bc2 = 1.0f / (1.0f - powf(0.999f, (float)step));

    if (!use_muon) {
        adamw_range(m->w, grad_sum, m1, m2, 0, P, lr, wd, clip, inv_bc1, inv_bc2);
        return;
    }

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

/* ---- Generic Training Helper for HYDRA on raw byte buffer ---- */
static float train_hydra_corpus(
    HydraModel *m, const uint8_t *tr, size_t tr_len,
    int steps, int batch, float peak_lr, int use_muon, double *out_tok_s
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
    uint32_t rng = 777u;
    size_t max_off = tr_len - (size_t)(T + 1);
    double t0 = now_sec();
    float last_loss = 0.0f;

    for (int s = 1; s <= steps; s++) {
        size_t offs[16];
        for (int b = 0; b < batch; b++) offs[b] = (size_t)xorshift32(&rng) % max_off;
        float bloss[16];
        float *bp = bloss;
        size_t *op = offs;
        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(gpool[b], 0, P * sizeof(float));
            bp[b] = hydra_forward_backward(m, pool[b], tr + op[b], gpool[b], 1.0f / (float)batch);
        });
        memset(gsum, 0, P * sizeof(float));
        float ml = 0.0f;
        for (int b = 0; b < batch; b++) {
            ml += bloss[b];
            const float *gb = gpool[b];
            for (size_t i = 0; i < P; i++) gsum[i] += gb[i];
        }
        last_loss = ml / (float)batch;

        float lr = peak_lr;
        int warm = steps / 10;
        if (warm < 20) warm = 20;
        if (s < warm) lr = peak_lr * ((float)s / (float)warm);
        else {
            float prog = (float)(s - warm) / (float)(steps - warm + 1);
            lr = peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
        }
        hydra_opt_step(m, gsum, m1, m2, lr, 0.01f, s, use_muon);
    }
    double dt = now_sec() - t0;
    if (out_tok_s) *out_tok_s = (double)steps * batch * T / dt;

    for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); }
    free(pool); free(gpool); free(gsum); free(m1); free(m2);
    return last_loss;
}

static float eval_hydra_windows(const HydraModel *m, const uint8_t *val, size_t val_len, int n_win) {
    int T = m->cfg.seq_len;
    size_t max_off = val_len - (size_t)(T + 1);
    HydraActs **pool = (HydraActs **)malloc(8 * sizeof(HydraActs *));
    for (int i = 0; i < 8; i++) pool[i] = hydra_acts_create(m->cfg);
    float losses[32];
    float *lp = losses;
    if (n_win > 32) n_win = 32;
    dispatch_apply((size_t)n_win, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
        size_t off = (w * max_off) / (size_t)(n_win > 1 ? n_win - 1 : 1);
        HydraActs *a = hydra_acts_create(m->cfg);
        lp[w] = hydra_forward_backward(m, a, val + off, NULL, 0.0f);
        hydra_acts_free(a);
    });
    for (int i = 0; i < 8; i++) hydra_acts_free(pool[i]);
    free(pool);
    double s = 0.0;
    for (int w = 0; w < n_win; w++) s += losses[w];
    return (float)(s / n_win);
}

/* Spectral stable rank of a [R, C] activation/weight matrix via power iteration */
static void compute_mat_stats(const float *M, int R, int C, float *out_rms, float *out_srank) {
    double fro2 = 0.0;
    size_t N = (size_t)R * (size_t)C;
    for (size_t i = 0; i < N; i++) fro2 += (double)M[i] * (double)M[i];
    *out_rms = (float)sqrt(fro2 / (double)N);
    float v[512], u[512];
    for (int j = 0; j < C; j++) v[j] = 1.0f / sqrtf((float)C);
    float sigma = 0.0f;
    for (int it = 0; it < 20; it++) {
        for (int i = 0; i < R; i++) {
            double acc = 0.0;
            const float *row = M + (size_t)i * C;
            for (int j = 0; j < C; j++) acc += (double)row[j] * v[j];
            u[i] = (float)acc;
        }
        double un = 0.0;
        for (int i = 0; i < R; i++) un += (double)u[i] * u[i];
        sigma = (float)sqrt(un);
        if (sigma < 1e-9f) break;
        for (int i = 0; i < R; i++) u[i] /= sigma;
        for (int j = 0; j < C; j++) v[j] = 0.0f;
        for (int i = 0; i < R; i++) {
            const float *row = M + (size_t)i * C;
            float ui = u[i];
            for (int j = 0; j < C; j++) v[j] += ui * row[j];
        }
        double vn = 0.0;
        for (int j = 0; j < C; j++) vn += (double)v[j] * v[j];
        float vnorm = (float)sqrt(vn);
        if (vnorm < 1e-9f) break;
        for (int j = 0; j < C; j++) v[j] /= vnorm;
    }
    *out_srank = (sigma > 1e-9f) ? (float)(fro2 / ((double)sigma * (double)sigma)) : 0.0f;
}

/* =========================================================================
 * SELF-TEST SUITE FOR ALL NEW ENGINE MODES
 * ========================================================================= */
static int run_all_self_tests(void) {
    printf("===========================================================================\n");
    printf("  ENGINE SELF-TESTS (Causality + Prefill==Decode + 21-Probe GradCheck)\n");
    printf("===========================================================================\n");
    int ok = 1;

    /* 1. Deep-Loop Neural CPU (1L x K=6, GR-KAN + GLA-Padé + Diverse) */
    {
        HydraConfig c = hydra_looped_config(0, 1, 6, 0);
        c.seq_len = 64; c.d_model = 128; c.n_heads = 4; c.n_experts = 8; c.exp_h = 32; c.gpu_h = 256;
        c.kan_mode = HYDRA_KAN_GR_PADE; c.gla_kan = 1; c.kan_diverse_init = 1;
        HydraModel *m = hydra_model_create(c, 42u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    /* 2. Zero-Matrix FWHT + ReLU^2 */
    {
        HydraConfig c = hydra_default_config();
        c.n_layers = 2; c.seq_len = 64; c.d_model = 128; c.n_heads = 4; c.n_experts = 8; c.exp_h = 32; c.gpu_h = 256;
        c.kan_mode = HYDRA_KAN_FWHT_RELU2; c.gla_kan = 1;
        HydraModel *m = hydra_model_create(c, 43u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    /* 3. Pure Zero-Dense-FFN FWHT + Padé (gpu_h = 0!) */
    {
        HydraConfig c = hydra_default_config();
        c.n_layers = 2; c.seq_len = 64; c.d_model = 128; c.n_heads = 4; c.n_experts = 8; c.exp_h = 32; c.gpu_h = 0;
        c.kan_mode = HYDRA_KAN_FWHT_PADE; c.gla_kan = 1; c.kan_diverse_init = 1;
        HydraModel *m = hydra_model_create(c, 44u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    /* 4. Multi-Scale Streaming NoPE (gla_multiscale=1, no_pos_emb=1, gla_kan=1) */
    {
        HydraConfig c = hydra_default_config();
        c.n_layers = 2; c.seq_len = 64; c.d_model = 128; c.n_heads = 8; c.n_experts = 8; c.exp_h = 32; c.gpu_h = 256;
        c.kan_mode = HYDRA_KAN_GR_PADE; c.gla_kan = 1; c.gla_multiscale = 1; c.no_pos_emb = 1;
        HydraModel *m = hydra_model_create(c, 45u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    printf("Self-tests status: %s\n\n", ok ? "ALL PASSED" : "FAILED!");
    return ok;
}

/* =========================================================================
 * EXPERIMENT A: ISOMETRIC NEURAL CPU — MULTI-HOP POINTER CHASING (H=1..8)
 * ========================================================================= */
/* Generates one shuffled 3-chain pointer-chasing problem of exact hop depth H:
 * e.g. H=3: 3 disjoint chains of 3 hops each (9 edges total, shuffled randomly),
 * ending in 3 distinct random digits 0..9, followed by |?r0=d0?r1=d1?r2=d2\n.
 * Note: To make every node distinct, H <= 8 -> 3*8 = 24 letters from 'a'..'x'! */
static int gen_pointer_problem(char *dst, int cap, int hops, uint32_t *rng) {
    char alpha[26];
    for (int i = 0; i < 26; i++) alpha[i] = (char)('a' + i);
    for (int i = 25; i > 0; i--) {
        int j = (int)(xorshift32(rng) % (uint32_t)(i + 1));
        char tmp = alpha[i]; alpha[i] = alpha[j]; alpha[j] = tmp;
    }
    char digits[10];
    for (int i = 0; i < 10; i++) digits[i] = (char)('0' + i);
    for (int i = 9; i > 0; i--) {
        int j = (int)(xorshift32(rng) % (uint32_t)(i + 1));
        char tmp = digits[i]; digits[i] = digits[j]; digits[j] = tmp;
    }

    int n_chains = 3;
    int n_edges = n_chains * hops;
    char edge_u[32], edge_v[32];
    char roots[3], ans[3];
    int idx = 0, ei = 0;
    for (int c = 0; c < n_chains; c++) {
        roots[c] = alpha[idx];
        ans[c] = digits[c];
        for (int h = 0; h < hops; h++) {
            edge_u[ei] = alpha[idx];
            edge_v[ei] = (h == hops - 1) ? digits[c] : alpha[idx + 1];
            idx++;
            ei++;
        }
    }
    /* Shuffle edges so causal left-to-right scanning CANNOT solve in 1 pass */
    int perm[32];
    for (int i = 0; i < n_edges; i++) perm[i] = i;
    for (int i = n_edges - 1; i > 0; i--) {
        int j = (int)(xorshift32(rng) % (uint32_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    int pos = 0;
    for (int i = 0; i < n_edges && pos + 5 < cap; i++) {
        int e = perm[i];
        dst[pos++] = edge_u[e];
        dst[pos++] = '>';
        dst[pos++] = edge_v[e];
        dst[pos++] = (i == n_edges - 1) ? '|' : ';';
    }
    /* Query ONLY ONE randomly chosen chain -> ZERO elimination shortcut!
     * Chance = 10.0% (all 10 digits) / 33.3% (3 digits present in problem). */
    int qc = (int)(xorshift32(rng) % 3u);
    if (pos + 5 < cap) {
        dst[pos++] = '?';
        dst[pos++] = roots[qc];
        dst[pos++] = '=';
        dst[pos++] = ans[qc];
    }
    dst[pos++] = '\n';
    dst[pos] = '\0';
    return pos;
}

static void fill_pointer_window(uint8_t *seq, float *mask, int T, int max_hops, uint32_t *rng) {
    memset(mask, 0, (size_t)T * sizeof(float));
    int pos = 0;
    char tmp[256];
    while (pos <= T) {
        int h = 1 + (int)(xorshift32(rng) % (uint32_t)max_hops);
        int n = gen_pointer_problem(tmp, (int)sizeof(tmp), h, rng);
        for (int i = 0; i < n && pos <= T; i++, pos++) {
            seq[pos] = (uint8_t)tmp[i];
            /* Mask ONLY the answer digit prediction (right after '=') */
            if (tmp[i] == '=' && pos < T) mask[pos] = 1.0f;
        }
    }
}

static float train_pointer_hydra(
    HydraModel *m, int steps, int batch, float peak_lr, int use_muon, double *out_tok_s
) {
    const int T = m->cfg.seq_len;
    const size_t P = m->total_params;
    HydraActs **pool = (HydraActs **)malloc((size_t)batch * sizeof(HydraActs *));
    float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
    uint8_t **seqs = (uint8_t **)malloc((size_t)batch * sizeof(uint8_t *));
    float **masks = (float **)malloc((size_t)batch * sizeof(float *));
    for (int b = 0; b < batch; b++) {
        pool[b] = hydra_acts_create(m->cfg);
        gpool[b] = (float *)malloc(P * sizeof(float));
        seqs[b] = (uint8_t *)malloc((size_t)(T + 4));
        masks[b] = (float *)malloc((size_t)T * sizeof(float));
    }
    float *gsum = (float *)malloc(P * sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float));
    float *m2 = (float *)calloc(P, sizeof(float));
    uint32_t rng = 1337u;
    double t0 = now_sec();
    float ema_loss = 2.3f;

    for (int s = 1; s <= steps; s++) {
        for (int b = 0; b < batch; b++) fill_pointer_window(seqs[b], masks[b], T, 6, &rng);
        float bloss[16];
        float *bp = bloss;
        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(gpool[b], 0, P * sizeof(float));
            bp[b] = hydra_forward_backward_masked(m, pool[b], seqs[b], masks[b], gpool[b], 1.0f / (float)batch);
        });
        memset(gsum, 0, P * sizeof(float));
        float ml = 0.0f;
        for (int b = 0; b < batch; b++) {
            ml += bloss[b];
            const float *gb = gpool[b];
            for (size_t i = 0; i < P; i++) gsum[i] += gb[i];
        }
        ema_loss = (s == 1) ? (ml / batch) : (0.95f * ema_loss + 0.05f * (ml / batch));

        float lr = peak_lr;
        int warm = steps / 10;
        if (s < warm) lr = peak_lr * ((float)s / (float)warm);
        else {
            float prog = (float)(s - warm) / (float)(steps - warm + 1);
            lr = peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
        }
        hydra_opt_step(m, gsum, m1, m2, lr, 0.01f, s, use_muon);
    }
    double dt = now_sec() - t0;
    if (out_tok_s) *out_tok_s = (double)steps * batch * T / dt;

    for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); free(seqs[b]); free(masks[b]); }
    free(pool); free(gpool); free(seqs); free(masks); free(gsum); free(m1); free(m2);
    return ema_loss;
}

static float train_pointer_llama(
    LlamaModel *m, int steps, int batch, float peak_lr, int use_muon, double *out_tok_s
) {
    const int T = m->cfg.seq_len;
    const size_t P = m->total_params;
    LlamaActs **pool = (LlamaActs **)malloc((size_t)batch * sizeof(LlamaActs *));
    float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
    uint8_t **seqs = (uint8_t **)malloc((size_t)batch * sizeof(uint8_t *));
    float **masks = (float **)malloc((size_t)batch * sizeof(float *));
    for (int b = 0; b < batch; b++) {
        pool[b] = llama_acts_create(m->cfg);
        gpool[b] = (float *)malloc(P * sizeof(float));
        seqs[b] = (uint8_t *)malloc((size_t)(T + 4));
        masks[b] = (float *)malloc((size_t)T * sizeof(float));
    }
    float *gsum = (float *)malloc(P * sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float));
    float *m2 = (float *)calloc(P, sizeof(float));
    uint32_t rng = 1337u;
    double t0 = now_sec();
    float ema_loss = 2.3f;

    for (int s = 1; s <= steps; s++) {
        for (int b = 0; b < batch; b++) fill_pointer_window(seqs[b], masks[b], T, 6, &rng);
        float bloss[16];
        float *bp = bloss;
        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(gpool[b], 0, P * sizeof(float));
            bp[b] = llama_forward_backward_masked(m, pool[b], seqs[b], masks[b], gpool[b], 1.0f / (float)batch);
        });
        memset(gsum, 0, P * sizeof(float));
        float ml = 0.0f;
        for (int b = 0; b < batch; b++) {
            ml += bloss[b];
            const float *gb = gpool[b];
            for (size_t i = 0; i < P; i++) gsum[i] += gb[i];
        }
        ema_loss = (s == 1) ? (ml / batch) : (0.95f * ema_loss + 0.05f * (ml / batch));

        float lr = peak_lr;
        int warm = steps / 10;
        if (s < warm) lr = peak_lr * ((float)s / (float)warm);
        else {
            float prog = (float)(s - warm) / (float)(steps - warm + 1);
            lr = peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
        }
        llama_opt_step(m, gsum, m1, m2, lr, 0.01f, s, use_muon);
    }
    double dt = now_sec() - t0;
    if (out_tok_s) *out_tok_s = (double)steps * batch * T / dt;

    for (int b = 0; b < batch; b++) { llama_acts_free(pool[b]); free(gpool[b]); free(seqs[b]); free(masks[b]); }
    free(pool); free(gpool); free(seqs); free(masks); free(gsum); free(m1); free(m2);
    return ema_loss;
}

/* Evaluate exact answer-digit accuracy for a fixed hop depth H across n_probs fresh graphs */
static float eval_pointer_hydra(const HydraModel *m, int hops, int n_probs, uint32_t seed) {
    HydraDecodeState *st = hydra_decode_state_create_ctx(m, 256);
    float logits[256];
    uint32_t rng = seed;
    char prob[256];
    int correct = 0, total = 0;
    for (int p = 0; p < n_probs; p++) {
        int len = gen_pointer_problem(prob, (int)sizeof(prob), hops, &rng);
        hydra_decode_state_reset(st);
        for (int i = 0; i < len - 1; i++) {
            hydra_decode_step(m, st, (uint8_t)prob[i], i, HYDRA_QUANT_FP32, logits);
            if (prob[i] == '=') {
                int best = '0';
                float bv = -1e30f;
                for (int d = '0'; d <= '9'; d++) {
                    if (logits[d] > bv) { bv = logits[d]; best = d; }
                }
                if (best == (int)prob[i + 1]) correct++;
                total++;
            }
        }
    }
    hydra_decode_state_free(st);
    return total > 0 ? (100.0f * (float)correct / (float)total) : 0.0f;
}

static float eval_pointer_llama(const LlamaModel *m, int hops, int n_probs, uint32_t seed) {
    LlamaDecodeState *st = llama_decode_state_create(m, 256);
    float logits[256];
    uint32_t rng = seed;
    char prob[256];
    int correct = 0, total = 0;
    for (int p = 0; p < n_probs; p++) {
        int len = gen_pointer_problem(prob, (int)sizeof(prob), hops, &rng);
        llama_decode_state_reset(st);
        for (int i = 0; i < len - 1; i++) {
            llama_decode_step(m, st, (uint8_t)prob[i], i, logits);
            if (prob[i] == '=') {
                int best = '0';
                float bv = -1e30f;
                for (int d = '0'; d <= '9'; d++) {
                    if (logits[d] > bv) { bv = logits[d]; best = d; }
                }
                if (best == (int)prob[i + 1]) correct++;
                total++;
            }
        }
    }
    llama_decode_state_free(st);
    return total > 0 ? (100.0f * (float)correct / (float)total) : 0.0f;
}

static void print_tick_stability(const HydraModel *m, const uint8_t *sample, const char *tag) {
    HydraActs *a = hydra_acts_create(m->cfg);
    hydra_forward_backward(m, a, sample, NULL, 0.0f);
    int NE = hydra_effective_layers(m->cfg);
    int T = m->cfg.seq_len, D = m->cfg.d_model;
    printf("  [%s] Tick bus health (RMS | StableRank/256): ", tag);
    for (int s = 1; s <= NE; s++) {
        float rms = 0.0f, sr = 0.0f;
        compute_mat_stats(a->x_in + (size_t)s * T * D, T, D, &rms, &sr);
        printf("k%d=%.2f/%.1f ", s, rms, sr);
    }
    printf("\n");
    hydra_acts_free(a);
}

static void run_exp_a(void) {
    printf("===========================================================================\n");
    printf("  EXPERIMENT A: ISOMETRIC NEURAL CPU (Deep Loop K=1..8 on Multi-Hop Graph)\n");
    printf("  Task: Shuffled 3-Chain Pointer Chasing (1 query, masked answer loss!)\n");
    printf("  Train H=1..6, OOD H=7..8. Chance: 10.0%% (1/10) / 33.3%% (in-problem)\n");
    printf("===========================================================================\n");

    const int steps = 600, batch = 8;
    uint8_t sample[260];
    float smask[260];
    uint32_t srng = 777u;
    fill_pointer_window(sample, smask, 256, 6, &srng);

    printf("  %-34s | %6s | %5s | %5s | %5s | %5s | %5s | %5s | %5s || %5s | %5s | %6s\n",
           "Model (600 steps, masked loss)", "Params", "Loss", "H=1", "H=2", "H=3", "H=4", "H=5", "H=6", "OOD7", "OOD8", "tok/s");
    printf("  -----------------------------------+--------+-------+-------+-------+-------+-------+-------+-------++-------+-------+-------\n");

    /* 1. Fixed 4-Layer Dense Llama-3 Transformer (Muon) */
    {
        LlamaConfig lc = llama_default_config();
        LlamaModel *lm = llama_model_create(lc, 42u);
        double tps = 0.0;
        float fl = train_pointer_llama(lm, steps, batch, 3e-3f, 1, &tps);
        float acc[9];
        for (int h = 1; h <= 8; h++) acc[h] = eval_pointer_llama(lm, h, 120, 9000u + (uint32_t)h * 17u);
        printf("  %-34s | %5.2fM | %5.2f | %4.1f%% | %4.1f%% | %4.1f%% | %4.1f%% | %4.1f%% | %4.1f%% || %4.1f%% | %4.1f%% | %5.1fk\n",
               "Llama-3 4L Dense (Muon)", (double)lm->total_params / 1e6, fl,
               acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], tps / 1e3);
        llama_model_free(lm);
    }

    /* 2. HYDRA Neural CPU (1 physical layer = 1.25M) x K = 1, 2, 4, 8 (Muon) + K=8 AdamW + Hybrid */
    struct { const char *name; int loops; int use_muon; int attn_every; } cfgs[] = {
        { "HYDRA-CPU 1L x K=1 (Muon)",         1, 1, 0 },
        { "HYDRA-CPU 1L x K=2 (Muon)",         2, 1, 0 },
        { "HYDRA-CPU 1L x K=4 (Muon)",         4, 1, 0 },
        { "HYDRA-CPU 1L x K=8 (Muon)",         8, 1, 0 },
        { "HYDRA-CPU 1L x K=8 (AdamW ablat)",  8, 0, 0 },
        { "HYDRA-CPU 1L x K=8 Hybrid(RoPE)",   8, 1, 4 }
    };
    int n_cfgs = (int)(sizeof(cfgs) / sizeof(cfgs[0]));
    HydraModel *m_k8_muon = NULL, *m_k8_adamw = NULL;

    for (int i = 0; i < n_cfgs; i++) {
        HydraConfig c = hydra_looped_config(0, 1, cfgs[i].loops, 0);
        c.kan_mode = HYDRA_KAN_GR_PADE;
        c.gla_kan = 1;
        c.kan_diverse_init = 1;
        c.attn_every = cfgs[i].attn_every;
        HydraModel *m = hydra_model_create(c, 42u);
        double tps = 0.0;
        float fl = train_pointer_hydra(m, steps, batch, 3e-3f, cfgs[i].use_muon, &tps);
        float acc[9];
        for (int h = 1; h <= 8; h++) acc[h] = eval_pointer_hydra(m, h, 120, 9000u + (uint32_t)h * 17u);
        printf("  %-34s | %5.2fM | %5.2f | %4.1f%% | %4.1f%% | %4.1f%% | %4.1f%% | %4.1f%% | %4.1f%% || %4.1f%% | %4.1f%% | %5.1fk\n",
               cfgs[i].name, (double)m->total_params / 1e6, fl,
               acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], tps / 1e3);
        if (i == 3) m_k8_muon = m;
        else if (i == 4) m_k8_adamw = m;
        else hydra_model_free(m);
    }

    printf("\n  --- Isometric Bus Health Across 8 Ticks (Muon vs AdamW on same 1L core) ---\n");
    if (m_k8_muon)  { print_tick_stability(m_k8_muon,  sample, "K=8 Muon "); hydra_model_free(m_k8_muon); }
    if (m_k8_adamw) { print_tick_stability(m_k8_adamw, sample, "K=8 AdamW"); hydra_model_free(m_k8_adamw); }
    printf("\n");
}

/* Pure single-problem-per-window (T=64, zero cross-problem interference) multi-hop grokking test */
static void fill_single_pointer_seq(uint8_t *seq, float *mask, int T, int max_hops, uint32_t *rng) {
    memset(mask, 0, (size_t)T * sizeof(float));
    memset(seq, '.', (size_t)(T + 1));
    int h = 1 + (int)(xorshift32(rng) % (uint32_t)max_hops);
    char tmp[128];
    int n = gen_pointer_problem(tmp, (int)sizeof(tmp), h, rng);
    for (int i = 0; i < n && i <= T; i++) {
        seq[i] = (uint8_t)tmp[i];
        if (tmp[i] == '=' && i < T) mask[i] = 1.0f;
    }
}

static void run_exp_a_pure(void) {
    printf("===========================================================================\n");
    printf("  EXPERIMENT A-PURE: CLEAN SINGLE-GRAPH MULTI-HOP GROKKING (T=64, 1500 steps)\n");
    printf("  1 isolated 3-chain graph/seq (zero cross-problem noise), train H=1..4, OOD H=5..6\n");
    printf("  Chance: 10.0%% (all digits) / 33.3%% (in-problem digits)\n");
    printf("===========================================================================\n");

    const int T = 64, steps = 1500, batch = 8;
    printf("  %-34s | %6s | %5s | %5s | %5s | %5s | %5s || %5s | %5s\n",
           "Model (1500 steps @ T=64)", "Params", "Loss", "H=1", "H=2", "H=3", "H=4", "OOD5", "OOD6");
    printf("  -----------------------------------+--------+-------+-------+-------+-------+-------++-------+------\n");

    /* 1. 4L Dense Llama-3 (Muon) */
    {
        LlamaConfig lc = llama_default_config();
        lc.seq_len = T;
        LlamaModel *lm = llama_model_create(lc, 42u);
        const size_t P = lm->total_params;
        LlamaActs **pool = (LlamaActs **)malloc((size_t)batch * sizeof(LlamaActs *));
        float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
        uint8_t **seqs = (uint8_t **)malloc((size_t)batch * sizeof(uint8_t *));
        float **masks = (float **)malloc((size_t)batch * sizeof(float *));
        for (int b = 0; b < batch; b++) {
            pool[b] = llama_acts_create(lm->cfg);
            gpool[b] = (float *)malloc(P * sizeof(float));
            seqs[b] = (uint8_t *)malloc((size_t)(T + 4));
            masks[b] = (float *)malloc((size_t)T * sizeof(float));
        }
        float *gsum = (float *)malloc(P * sizeof(float));
        float *m1 = (float *)calloc(P, sizeof(float));
        float *m2 = (float *)calloc(P, sizeof(float));
        uint32_t rng = 4242u;
        float ema = 2.3f;
        for (int s = 1; s <= steps; s++) {
            for (int b = 0; b < batch; b++) fill_single_pointer_seq(seqs[b], masks[b], T, 4, &rng);
            float bloss[16]; float *bp = bloss;
            dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
                memset(gpool[b], 0, P * sizeof(float));
                bp[b] = llama_forward_backward_masked(lm, pool[b], seqs[b], masks[b], gpool[b], 1.0f / (float)batch);
            });
            memset(gsum, 0, P * sizeof(float));
            float ml = 0.0f;
            for (int b = 0; b < batch; b++) { ml += bloss[b]; for (size_t i = 0; i < P; i++) gsum[i] += gpool[b][i]; }
            ema = (s == 1) ? (ml / batch) : (0.95f * ema + 0.05f * (ml / batch));
            float lr = (s < 150) ? (3e-3f * s / 150.0f) : (3e-3f * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * (s - 150) / (float)(steps - 150)))));
            llama_opt_step(lm, gsum, m1, m2, lr, 0.01f, s, 1);
        }
        float acc[7];
        for (int h = 1; h <= 6; h++) acc[h] = eval_pointer_llama(lm, h, 120, 7700u + (uint32_t)h * 19u);
        printf("  %-34s | %5.2fM | %5.2f | %4.1f%% | %4.1f%% | %4.1f%% | %4.1f%% || %4.1f%% | %4.1f%%\n",
               "Llama-3 4L Dense (Muon)", (double)lm->total_params / 1e6, ema,
               acc[1], acc[2], acc[3], acc[4], acc[5], acc[6]);
        for (int b = 0; b < batch; b++) { llama_acts_free(pool[b]); free(gpool[b]); free(seqs[b]); free(masks[b]); }
        free(pool); free(gpool); free(seqs); free(masks); free(gsum); free(m1); free(m2);
        llama_model_free(lm);
    }

    /* 2. HYDRA-CPU 1L core x K=1,2,4,8 (pure O(1) GLA + Hybrid RoPE + AdamW ablation) */
    struct { const char *name; int loops; int use_muon; int attn_every; } cfgs[] = {
        { "HYDRA-CPU 1L x K=1 (pure GLA)",    1, 1, 0 },
        { "HYDRA-CPU 1L x K=2 (pure GLA)",    2, 1, 0 },
        { "HYDRA-CPU 1L x K=4 (pure GLA)",    4, 1, 0 },
        { "HYDRA-CPU 1L x K=8 (pure GLA)",    8, 1, 0 },
        { "HYDRA-CPU 1L x K=8 (AdamW ablat)", 8, 0, 0 },
        { "HYDRA-CPU 1L x K=4 (RoPE loop!)",  4, 1, 1 },
        { "HYDRA-CPU 1L x K=8 (RoPE loop!)",  8, 1, 1 }
    };
    int n_cfgs = (int)(sizeof(cfgs) / sizeof(cfgs[0]));
    for (int ci = 0; ci < n_cfgs; ci++) {
        HydraConfig c = hydra_looped_config(0, 1, cfgs[ci].loops, 0);
        c.seq_len = T;
        c.kan_mode = HYDRA_KAN_GR_PADE;
        c.gla_kan = 1;
        c.kan_diverse_init = 1;
        c.gla_multiscale = 1;
        c.no_pos_emb = 1;
        c.attn_every = cfgs[ci].attn_every;
        HydraModel *m = hydra_model_create(c, 42u);
        const size_t P = m->total_params;
        HydraActs **pool = (HydraActs **)malloc((size_t)batch * sizeof(HydraActs *));
        float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
        uint8_t **seqs = (uint8_t **)malloc((size_t)batch * sizeof(uint8_t *));
        float **masks = (float **)malloc((size_t)batch * sizeof(float *));
        for (int b = 0; b < batch; b++) {
            pool[b] = hydra_acts_create(m->cfg);
            gpool[b] = (float *)malloc(P * sizeof(float));
            seqs[b] = (uint8_t *)malloc((size_t)(T + 4));
            masks[b] = (float *)malloc((size_t)T * sizeof(float));
        }
        float *gsum = (float *)malloc(P * sizeof(float));
        float *m1 = (float *)calloc(P, sizeof(float));
        float *m2 = (float *)calloc(P, sizeof(float));
        uint32_t rng = 4242u;
        float ema = 2.3f;
        for (int s = 1; s <= steps; s++) {
            for (int b = 0; b < batch; b++) fill_single_pointer_seq(seqs[b], masks[b], T, 4, &rng);
            float bloss[16]; float *bp = bloss;
            dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
                memset(gpool[b], 0, P * sizeof(float));
                bp[b] = hydra_forward_backward_masked(m, pool[b], seqs[b], masks[b], gpool[b], 1.0f / (float)batch);
            });
            memset(gsum, 0, P * sizeof(float));
            float ml = 0.0f;
            for (int b = 0; b < batch; b++) { ml += bloss[b]; for (size_t i = 0; i < P; i++) gsum[i] += gpool[b][i]; }
            ema = (s == 1) ? (ml / batch) : (0.95f * ema + 0.05f * (ml / batch));
            float lr = (s < 150) ? (3e-3f * s / 150.0f) : (3e-3f * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * (s - 150) / (float)(steps - 150)))));
            hydra_opt_step(m, gsum, m1, m2, lr, 0.01f, s, cfgs[ci].use_muon);
        }
        float acc[7];
        for (int h = 1; h <= 6; h++) acc[h] = eval_pointer_hydra(m, h, 120, 7700u + (uint32_t)h * 19u);
        printf("  %-34s | %5.2fM | %5.2f | %4.1f%% | %4.1f%% | %4.1f%% | %4.1f%% || %4.1f%% | %4.1f%%\n",
               cfgs[ci].name, (double)m->total_params / 1e6, ema,
               acc[1], acc[2], acc[3], acc[4], acc[5], acc[6]);
        for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); free(seqs[b]); free(masks[b]); }
        free(pool); free(gpool); free(seqs); free(masks); free(gsum); free(m1); free(m2);
        hydra_model_free(m);
    }
    printf("\n");
}

/* Experiment A-Lang: Real-data depth-vs-ticks scaling on enwik8 (1L core x K=1,2,4,8 Muon vs AdamW) */
static void run_exp_a_lang(void) {
    size_t wiki_len = 0;
    uint8_t *wiki = load_file("data/enwik8", &wiki_len);
    if (!wiki) { printf("  [WARN] data/enwik8 not found.\n"); return; }
    size_t use_len = wiki_len > 2000000 ? 2000000 : wiki_len;
    size_t split = (use_len * 9) / 10;
    const uint8_t *tr = wiki, *va = wiki + split;
    size_t tr_len = split, va_len = use_len - split;

    printf("===========================================================================\n");
    printf("  EXPERIMENT A-LANG: ISOMETRIC NEURAL CPU DEPTH SCALING ON ENWIK8 (600 steps)\n");
    printf("  Same 1-layer physical core (1.25M) iterated K = 1, 2, 4, 8 ticks!\n");
    printf("===========================================================================\n");
    printf("  %-34s | %6s | %7s | %6s | %6s | %7s | %s\n",
           "Model (600 steps, enwik8)", "Params", "ValLoss", "bpb", "ppl", "Tr tok/s", "Final RMS / Rank");
    printf("  -----------------------------------+--------+---------+--------+--------+---------+-----------------\n");

    struct { const char *name; int loops; int use_muon; } cfgs[] = {
        { "HYDRA-CPU 1L x K=1 (Muon)",        1, 1 },
        { "HYDRA-CPU 1L x K=2 (Muon)",        2, 1 },
        { "HYDRA-CPU 1L x K=4 (Muon)",        4, 1 },
        { "HYDRA-CPU 1L x K=8 (Muon)",        8, 1 },
        { "HYDRA-CPU 1L x K=8 (AdamW ablat)", 8, 0 }
    };
    int n_cfgs = (int)(sizeof(cfgs) / sizeof(cfgs[0]));
    for (int i = 0; i < n_cfgs; i++) {
        HydraConfig c = hydra_looped_config(0, 1, cfgs[i].loops, 0);
        c.kan_mode = HYDRA_KAN_GR_PADE;
        c.gla_kan = 1;
        c.kan_diverse_init = 1;
        HydraModel *m = hydra_model_create(c, 42u);
        double tps = 0.0;
        train_hydra_corpus(m, tr, tr_len, 600, 8, 3e-3f, cfgs[i].use_muon, &tps);
        float vl = eval_hydra_windows(m, va, va_len, 16);
        HydraActs *a = hydra_acts_create(m->cfg);
        hydra_forward_backward(m, a, va, NULL, 0.0f);
        float rms = 0.0f, sr = 0.0f;
        int NE = hydra_effective_layers(m->cfg);
        compute_mat_stats(a->x_in + (size_t)NE * c.seq_len * c.d_model, c.seq_len, c.d_model, &rms, &sr);
        hydra_acts_free(a);
        printf("  %-34s | %5.2fM | %7.4f | %6.3f | %6.2f | %6.1fk | %.2f / %.1f\n",
               cfgs[i].name, (double)m->total_params / 1e6, vl, vl / logf(2.0f), expf(vl), tps / 1e3, rms, sr);
        hydra_model_free(m);
    }
    printf("\n");
    free(wiki);
}

/* =========================================================================
 * EXPERIMENT B: FREE GEOMETRY (WALSH-HADAMARD FWHT + PADE vs DENSE EXPERTS)
 * ========================================================================= */
static double bench_decode_tps(const HydraModel *m, int n_tok) {
    HydraDecodeState *st = hydra_decode_state_create(m);
    float logits[256];
    double t0 = now_sec();
    for (int i = 0; i < n_tok; i++) {
        hydra_decode_step(m, st, (uint8_t)('a' + (i % 26)), i % m->cfg.seq_len, HYDRA_QUANT_FP32, logits);
    }
    double dt = now_sec() - t0;
    hydra_decode_state_free(st);
    return (double)n_tok / dt;
}

static void run_exp_b_domain(const char *label, const uint8_t *buf, size_t len, int steps) {
    size_t split = (len * 9) / 10;
    const uint8_t *tr = buf, *va = buf + split;
    size_t tr_len = split, va_len = len - split;

    printf("  --- Domain: %s (%d steps, batch=8, Muon) ---\n", label, steps);
    printf("  %-32s | %6s | %8s | %7s | %6s | %6s | %7s | %7s\n",
           "Architecture", "Params", "ExpBytes", "ValLoss", "bpb", "ppl", "Tr tok/s", "Dec tok/s");
    printf("  ---------------------------------+--------+----------+---------+--------+--------+---------+---------\n");

    struct {
        const char *name;
        int kan_mode;
        int gpu_h;
        int gla_kan;
        int diverse;
    } runs[] = {
        { "1. Dense ReLU^2 MoE (baseline)", HYDRA_KAN_NONE,       512, 0, 0 },
        { "2. Dense GR-KAN Padé + GLA-P",   HYDRA_KAN_GR_PADE,    512, 1, 1 },
        { "3. FWHT (0-mat) + ReLU^2 MoE",   HYDRA_KAN_FWHT_RELU2, 512, 1, 0 },
        { "4. FWHT (0-mat) + Padé MoE",     HYDRA_KAN_FWHT_PADE,  512, 1, 1 },
        { "5. Pure FWHT + Padé (gpu_h=0!)", HYDRA_KAN_FWHT_PADE,    0, 1, 1 }
    };
    int n_runs = (int)(sizeof(runs) / sizeof(runs[0]));

    for (int i = 0; i < n_runs; i++) {
        HydraConfig c = hydra_default_config();
        c.kan_mode = runs[i].kan_mode;
        c.gpu_h = runs[i].gpu_h;
        c.gla_kan = runs[i].gla_kan;
        c.kan_diverse_init = runs[i].diverse;
        HydraModel *m = hydra_model_create(c, 42u);
        size_t exp_floats = 0;
        if (is_fwht_kan(c.kan_mode)) {
            exp_floats = (size_t)c.n_layers * (size_t)c.n_experts * (3 * (size_t)c.d_model + (has_pade_kan(c.kan_mode) ? HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS : 0));
        } else {
            exp_floats = (size_t)c.n_layers * (size_t)c.n_experts * (2 * (size_t)c.exp_h * (size_t)c.d_model + (has_pade_kan(c.kan_mode) ? HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS : 0));
        }
        double exp_kb = (double)exp_floats * 4.0 / 1024.0;
        double tr_tps = 0.0;
        train_hydra_corpus(m, tr, tr_len, steps, 8, 3e-3f, 1, &tr_tps);
        float vl = eval_hydra_windows(m, va, va_len, 16);
        double dec_tps = bench_decode_tps(m, 512);
        char eb_str[32];
        if (exp_kb >= 1024.0) snprintf(eb_str, sizeof(eb_str), "%5.2f MB", exp_kb / 1024.0);
        else                  snprintf(eb_str, sizeof(eb_str), "%5.1f KB", exp_kb);
        printf("  %-32s | %5.2fM | %8s | %7.4f | %6.3f | %6.2f | %6.1fk | %6.1fk\n",
               runs[i].name, (double)m->total_params / 1e6, eb_str,
               vl, vl / logf(2.0f), expf(vl), tr_tps / 1e3, dec_tps / 1e3);
        hydra_model_free(m);
    }
    printf("\n");
}

static void run_exp_b(void) {
    printf("===========================================================================\n");
    printf("  EXPERIMENT B: FREE GEOMETRY (Zero-Matrix Walsh-Hadamard FWHT + Padé)\n");
    printf("  Replacing 8.00 MB of dense MoE matrices with O(D log D) FWHT + 198 KB!\n");
    printf("===========================================================================\n");

    size_t code_len = 0;
    uint8_t *code = load_file("data/code_corpus.txt", &code_len);
    if (code) {
        run_exp_b_domain("Rust+C Code", code, code_len, 500);
        free(code);
    } else {
        printf("  [WARN] data/code_corpus.txt not found; skipping code domain.\n");
    }

    size_t wiki_len = 0;
    uint8_t *wiki = load_file("data/enwik8", &wiki_len);
    if (wiki) {
        size_t use_len = wiki_len > 2000000 ? 2000000 : wiki_len;
        run_exp_b_domain("enwik8 (Wikipedia)", wiki, use_len, 600);
        free(wiki);
    } else {
        printf("  [WARN] data/enwik8 not found; skipping enwik8 domain.\n");
    }
}

/* =========================================================================
 * EXPERIMENT C: PURE O(1) MULTI-SCALE SHARP MEMORY (256 -> 8192 RECALL)
 * ========================================================================= */
/* Generates one streaming MQAR sequence:
 *   K:<k0>=<v0>;K:<k1>=<v1>;K:<k2>=<v2>;K:<k3>=<v3>; <gap bytes of REAL C/Rust text> ?<k_p0>=<v_p0>?<k_p1>=<v_p1>?<k_p2>=<v_p2>?<k_p3>=<v_p3>\n
 * Keys are 2-char [a-z][0-9] (260 distinct keys); values are digits '0'..'9'.
 */
static int gen_mqar_stream(
    uint8_t *dst, int gap_bytes, const uint8_t *distractor, size_t dist_len, uint32_t *rng
) {
    char k1[4], k2[4], val[4];
    for (int i = 0; i < 4; i++) {
        int dup;
        do {
            dup = 0;
            k1[i] = (char)('a' + (xorshift32(rng) % 26u));
            k2[i] = (char)('0' + (xorshift32(rng) % 10u));
            for (int j = 0; j < i; j++) if (k1[j] == k1[i] && k2[j] == k2[i]) dup = 1;
        } while (dup);
        val[i] = (char)('0' + (xorshift32(rng) % 10u));
    }
    int pos = 0;
    for (int i = 0; i < 4; i++) {
        dst[pos++] = 'K'; dst[pos++] = ':';
        dst[pos++] = (uint8_t)k1[i]; dst[pos++] = (uint8_t)k2[i];
        dst[pos++] = '='; dst[pos++] = (uint8_t)val[i];
        dst[pos++] = ';';
    }
    /* Real structured distractor text (sanitizing '?' and 'K' so no accidental false bindings) */
    size_t d_off = (size_t)xorshift32(rng) % (dist_len > 1024 ? dist_len - 1024 : 1);
    for (int i = 0; i < gap_bytes; i++) {
        uint8_t ch = distractor[(d_off + (size_t)i) % dist_len];
        if (ch == '?' || ch == 'K' || ch == '=') ch = ' ';
        dst[pos++] = ch;
    }
    int perm[4] = {0, 1, 2, 3};
    for (int i = 3; i > 0; i--) {
        int j = (int)(xorshift32(rng) % (uint32_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    for (int q = 0; q < 4; q++) {
        int idx = perm[q];
        dst[pos++] = '?';
        dst[pos++] = (uint8_t)k1[idx];
        dst[pos++] = (uint8_t)k2[idx];
        dst[pos++] = '=';
        dst[pos++] = (uint8_t)val[idx];
    }
    dst[pos++] = '\n';
    return pos;
}

/* Build packed fixed-window (T+1 = 257) MQAR training batches with 100% masked supervision on the 4 recalled values! */
static float train_mqar_model(
    HydraModel *m, const uint8_t *distractor, size_t dist_len, int steps, int batch, float peak_lr
) {
    const int T = m->cfg.seq_len;
    const size_t P = m->total_params;
    HydraActs **pool = (HydraActs **)malloc((size_t)batch * sizeof(HydraActs *));
    float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
    uint8_t **seqs = (uint8_t **)malloc((size_t)batch * sizeof(uint8_t *));
    float **masks = (float **)malloc((size_t)batch * sizeof(float *));
    for (int b = 0; b < batch; b++) {
        pool[b] = hydra_acts_create(m->cfg);
        gpool[b] = (float *)malloc(P * sizeof(float));
        seqs[b] = (uint8_t *)malloc((size_t)(T + 64));
        masks[b] = (float *)malloc((size_t)T * sizeof(float));
    }
    float *gsum = (float *)malloc(P * sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float));
    float *m2 = (float *)calloc(P, sizeof(float));
    uint32_t rng = 2026u;
    float ema_loss = 2.3f;

    for (int s = 1; s <= steps; s++) {
        for (int b = 0; b < batch; b++) {
            int gap = 16 + (int)(xorshift32(&rng) % (uint32_t)(T - 68));
            int n = gen_mqar_stream(seqs[b], gap, distractor, dist_len, &rng);
            memset(masks[b], 0, (size_t)T * sizeof(float));
            int q_start = 28 + gap;
            for (int t = q_start; t < n - 1 && t < T; t++) {
                if (seqs[b][t] == '=') masks[b][t] = 1.0f;
            }
            while (n <= T) {
                uint8_t ch = distractor[xorshift32(&rng) % dist_len];
                if (ch == '?' || ch == 'K' || ch == '=') ch = ' ';
                seqs[b][n++] = ch;
            }
        }
        float bloss[16];
        float *bp = bloss;
        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(gpool[b], 0, P * sizeof(float));
            bp[b] = hydra_forward_backward_masked(m, pool[b], seqs[b], masks[b], gpool[b], 1.0f / (float)batch);
        });
        memset(gsum, 0, P * sizeof(float));
        float ml = 0.0f;
        for (int b = 0; b < batch; b++) {
            ml += bloss[b];
            const float *gb = gpool[b];
            for (size_t i = 0; i < P; i++) gsum[i] += gb[i];
        }
        ema_loss = (s == 1) ? (ml / batch) : (0.95f * ema_loss + 0.05f * (ml / batch));

        float lr = peak_lr;
        int warm = steps / 10;
        if (s < warm) lr = peak_lr * ((float)s / (float)warm);
        else {
            float prog = (float)(s - warm) / (float)(steps - warm + 1);
            lr = peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
        }
        hydra_opt_step(m, gsum, m1, m2, lr, 0.01f, s, 1);
    }

    for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); free(seqs[b]); free(masks[b]); }
    free(pool); free(gpool); free(seqs); free(masks); free(gsum); free(m1); free(m2);
    return ema_loss;
}

static float eval_mqar_distance(
    const HydraModel *m, int gap_bytes, int n_streams,
    const uint8_t *distractor, size_t dist_len, uint32_t seed, size_t *out_state_bytes
) {
    int max_ctx = gap_bytes + 128;
    int corr_arr[64];
    int tot_arr[64];
    int *cp = corr_arr, *tp = tot_arr;
    if (n_streams > 64) n_streams = 64;

    /* Probe state bytes once */
    if (out_state_bytes) {
        HydraDecodeState *st0 = hydra_decode_state_create_ctx(m, max_ctx);
        *out_state_bytes = st0->total_bytes;
        hydra_decode_state_free(st0);
    }

    dispatch_apply((size_t)n_streams, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t si) {
        uint32_t rng = seed + (uint32_t)si * 9973u;
        uint8_t *buf = (uint8_t *)malloc((size_t)(gap_bytes + 128));
        int len = gen_mqar_stream(buf, gap_bytes, distractor, dist_len, &rng);
        HydraDecodeState *st = hydra_decode_state_create_ctx(m, max_ctx);
        float logits[256];
        int c_ok = 0, c_tot = 0;
        /* Queries start after 28 + gap_bytes */
        int q_start = 28 + gap_bytes;
        for (int i = 0; i < len - 1; i++) {
            hydra_decode_step(m, st, buf[i], i, HYDRA_QUANT_FP32, logits);
            if (i >= q_start && buf[i] == '=') {
                int best = '0';
                float bv = -1e30f;
                for (int d = '0'; d <= '9'; d++) {
                    if (logits[d] > bv) { bv = logits[d]; best = d; }
                }
                if (best == (int)buf[i + 1]) c_ok++;
                c_tot++;
            }
        }
        cp[si] = c_ok;
        tp[si] = c_tot;
        hydra_decode_state_free(st);
        free(buf);
    });

    int sum_c = 0, sum_t = 0;
    for (int i = 0; i < n_streams; i++) { sum_c += corr_arr[i]; sum_t += tot_arr[i]; }
    return sum_t > 0 ? (100.0f * (float)sum_c / (float)sum_t) : 0.0f;
}

static void print_gla_head_telemetry(const HydraModel *m, const char *tag) {
    const HydraConfig c = m->cfg;
    const HydraLayerLayout ly = m->layer_lay;
    printf("  [%s] Layer-0 & Layer-2 GLA head half-lives & kernel contrast phi(+2)/phi(-2):\n", tag);
    int layers[2] = { 0, c.n_layers > 2 ? 2 : c.n_layers - 1 };
    for (int li = 0; li < 2; li++) {
        int l = layers[li];
        const float *lw = m->w + m->off_layers + (size_t)l * ly.total;
        printf("    L%d: ", l);
        for (int h = 0; h < c.n_heads; h++) {
            float alpha = 1.0f / (1.0f + expf(-lw[ly.decay + h]));
            double hl = (alpha < 0.999999f) ? (-log(2.0) / log((double)alpha)) : 999999.0;
            float sharp = 22.17f; /* ELU+1: (2+1)/exp(-2) = 3 / 0.1353 = 22.17 */
            if (c.gla_kan) {
                const float *gc = lw + ly.gla_kan + (size_t)h * HYDRA_PADE_COEFFS;
                float p_pos = gla_phi_eval_(+2.0f, gc);
                float p_neg = gla_phi_eval_(-2.0f, gc);
                sharp = p_pos / (p_neg > 1e-6f ? p_neg : 1e-6f);
            }
            printf("h%d(hl=%.0f,%.0fx) ", h, hl, sharp);
        }
        printf("\n");
    }
}

static void run_exp_c(void) {
    printf("===========================================================================\n");
    printf("  EXPERIMENT C: PURE O(1) MULTI-SCALE SHARP MEMORY (256 -> 8192 RECALL)\n");
    printf("  Train strictly at T=256 (gap 16..188); zero-shot stream up to L=8192!\n");
    printf("  4 keys/stream, REAL C/Rust code distractors. Chance = 10.0%%\n");
    printf("===========================================================================\n");

    size_t dist_len = 0;
    uint8_t *distractor = load_file("data/code_corpus.txt", &dist_len);
    if (!distractor) {
        distractor = load_file("engine/hydra_model.c", &dist_len);
    }
    if (!distractor || dist_len < 16384) {
        printf("  [ERR] Need distractor text file (data/code_corpus.txt or engine/hydra_model.c)\n");
        return;
    }

    const int dists[] = { 128, 256, 512, 1024, 2048, 4096, 8192 };
    const int n_dists = (int)(sizeof(dists) / sizeof(dists[0]));

    printf("  %-32s | %5s | %7s | %6s | %6s | %6s | %6s | %6s | %6s | %6s\n",
           "Model (600 steps @ T=256 masked)", "Loss", "RAM@8K", "L=128", "L=256", "L=512", "L=1024", "L=2048", "L=4096", "L=8192");
    printf("  ---------------------------------+-------+---------+--------+--------+--------+--------+--------+--------+-------\n");

    struct {
        const char *name;
        int gla_kan;
        int gla_multiscale;
        int no_pos_emb;
        int attn_every;
    } runs[] = {
        { "1. Default GLA (ELU, d<=0.97)",  0, 0, 0, 0 },
        { "2. MultiScale + ELU + NoPE",     0, 1, 1, 0 },
        { "3. MultiScale + Padé + NoPE",    1, 1, 1, 0 },
        { "4. Hybrid 3:1 (RoPE KV-cache)",  1, 1, 1, 4 }
    };
    int n_runs = (int)(sizeof(runs) / sizeof(runs[0]));

    HydraModel *m_ms_elu = NULL, *m_ms_pade = NULL;

    for (int i = 0; i < n_runs; i++) {
        HydraConfig c = hydra_default_config();
        c.kan_mode = HYDRA_KAN_GR_PADE;
        c.kan_diverse_init = 1;
        c.gla_kan = runs[i].gla_kan;
        c.gla_multiscale = runs[i].gla_multiscale;
        c.no_pos_emb = runs[i].no_pos_emb;
        c.attn_every = runs[i].attn_every;

        HydraModel *m = hydra_model_create(c, 42u);
        float fl = train_mqar_model(m, distractor, dist_len, 600, 8, 3e-3f);

        float acc[8];
        size_t ram_8k = 0;
        for (int di = 0; di < n_dists; di++) {
            int n_st = (dists[di] >= 4096) ? 16 : 24;
            size_t sb = 0;
            acc[di] = eval_mqar_distance(m, dists[di], n_st, distractor, dist_len,
                                         50000u + (uint32_t)di * 131u, &sb);
            if (di == n_dists - 1) ram_8k = sb;
        }
        char ram_str[32];
        if (ram_8k >= 1024 * 1024) snprintf(ram_str, sizeof(ram_str), "%4.1f MB", (double)ram_8k / (1024.0 * 1024.0));
        else                       snprintf(ram_str, sizeof(ram_str), "%4.0f KB", (double)ram_8k / 1024.0);

        printf("  %-32s | %5.2f | %7s | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%%\n",
               runs[i].name, fl, ram_str,
               acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6]);

        if (i == 1) m_ms_elu = m;
        else if (i == 2) m_ms_pade = m;
        else hydra_model_free(m);
    }

    printf("\n");
    if (m_ms_elu)  { print_gla_head_telemetry(m_ms_elu,  "MultiScale-ELU "); hydra_model_free(m_ms_elu); }
    if (m_ms_pade) { print_gla_head_telemetry(m_ms_pade, "MultiScale-Pade"); hydra_model_free(m_ms_pade); }
    printf("\n");
    free(distractor);
}

int main(int argc, char **argv) {
    int do_st = 0, do_a = 0, do_ap = 0, do_al = 0, do_b = 0, do_c = 0;
    if (argc <= 1) {
        do_st = do_a = do_ap = do_al = do_b = do_c = 1;
    } else {
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--all") == 0)            { do_st = do_a = do_ap = do_al = do_b = do_c = 1; }
            else if (strcmp(argv[i], "--self-test") == 0) do_st = 1;
            else if (strcmp(argv[i], "--expA") == 0)      do_a = 1;
            else if (strcmp(argv[i], "--expA-pure") == 0) do_ap = 1;
            else if (strcmp(argv[i], "--expA-lang") == 0) do_al = 1;
            else if (strcmp(argv[i], "--expB") == 0)      do_b = 1;
            else if (strcmp(argv[i], "--expC") == 0)      do_c = 1;
        }
    }
    if (do_st && !run_all_self_tests()) return 1;
    if (do_a)  run_exp_a();
    if (do_ap) run_exp_a_pure();
    if (do_al) run_exp_a_lang();
    if (do_b)  run_exp_b();
    if (do_c)  run_exp_c();
    return 0;
}
