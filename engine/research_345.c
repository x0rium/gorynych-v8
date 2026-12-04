/*
 * research_345.c — Controlled Empirical Investigation of Directions #3, #4, and #5
 *
 *   #3: Learnable Positive Per-Head Padé Kernel phi_h(x) = F_h(x)^2 + 1e-3 inside GLA
 *   #4: Diverse 4-Archetype Padé Initialization + Mechanistic Router Interpretability
 *   #5: Ultra-Light Online Test-Time Training (TTT) on 6 KB Padé / 134 KB Padé+Router
 *       (99.2%–99.96% of model weights strictly FROZEN!)
 */
#include "hydra_model.h"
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
    adamw_range(m->w, grad_sum, m1, m2, m->off_pos_emb, (size_t)c.seq_len * D,    lr, wd, clip, inv_bc1, inv_bc2);
    adamw_range(m->w, grad_sum, m1, m2, m->off_lnf,     (size_t)D,                lr, wd, clip, inv_bc1, inv_bc2);
    adamw_range(m->w, grad_sum, m1, m2, m->off_head,    (size_t)c.vocab_size * D, lr, wd, clip, inv_bc1, inv_bc2);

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
        if (c.kan_mode == HYDRA_KAN_GR_PADE) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.kan,
                        (size_t)E * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS, lr, wd, clip, inv_bc1, inv_bc2);
        }

        float *X = (float *)malloc((2 * (size_t)GH * D + 2 * (size_t)D * D) * sizeof(float));
        float *Tbuf = X + (size_t)GH * D;
        float *A = Tbuf + (size_t)GH * D;
        float *B = A + (size_t)D * D;

        muon_update_matrix(m->w + base + ly.wq,  grad_sum + base + ly.wq,  m1 + base + ly.wq,  D,  D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wk,  grad_sum + base + ly.wk,  m1 + base + ly.wk,  D,  D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wv,  grad_sum + base + ly.wv,  m1 + base + ly.wv,  D,  D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wo,  grad_sum + base + ly.wo,  m1 + base + ly.wo,  D,  D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.gw1, grad_sum + base + ly.gw1, m1 + base + ly.gw1, GH, D,  lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.gw2, grad_sum + base + ly.gw2, m1 + base + ly.gw2, D,  GH, lr, wd, clip, X, A, B, Tbuf);
        for (int e = 0; e < E; e++) {
            size_t o1 = base + ly.ew1 + (size_t)e * EH * D;
            size_t o2 = base + ly.ew2 + (size_t)e * D * EH;
            muon_update_matrix(m->w + o1, grad_sum + o1, m1 + o1, EH, D,  lr, wd, clip, X, A, B, Tbuf);
            muon_update_matrix(m->w + o2, grad_sum + o2, m1 + o2, D,  EH, lr, wd, clip, X, A, B, Tbuf);
        }
        free(X);
    });
}

static float eval_windows(const HydraModel *m, HydraActs **pool, int n_th, const uint8_t *val, size_t val_len, int n_win) {
    int T = m->cfg.seq_len;
    size_t max_off = val_len - (size_t)(T + 1);
    float losses[32];
    memset(losses, 0, sizeof(losses));
    float *lp = losses;
    int active = n_win < n_th ? n_win : n_th;
    dispatch_apply((size_t)active, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
        for (int w = (int)tid; w < n_win; w += active) {
            size_t off = (n_win > 1) ? ((size_t)w * max_off / (size_t)(n_win - 1)) : 0;
            lp[w] = hydra_forward_backward(m, pool[tid], val + off, NULL, 0.0f);
        }
    });
    float s = 0.0f;
    for (int w = 0; w < n_win; w++) s += losses[w];
    return s / (float)n_win;
}

static HydraModel *train_variant(
    const char *label, HydraConfig cfg,
    const uint8_t *train, size_t train_len, const uint8_t *val, size_t val_len,
    int steps, int batch, float peak_lr, float wd, float *out_best_val, double *out_sec
) {
    HydraModel *m = hydra_model_create(cfg, 42u);
    const size_t P = m->total_params;
    const int T = cfg.seq_len;
    const size_t max_off = train_len - (size_t)(T + 1);

    HydraActs **acts = (HydraActs **)malloc((size_t)batch * sizeof(HydraActs *));
    float **grads = (float **)malloc((size_t)batch * sizeof(float *));
    for (int b = 0; b < batch; b++) {
        acts[b] = hydra_acts_create(cfg);
        grads[b] = (float *)calloc(P, sizeof(float));
    }
    float *gsum = (float *)calloc(P, sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float));
    float *m2 = (float *)calloc(P, sizeof(float));

    uint32_t rng = 42u ^ 0x9e3779b9u;
    double t0 = now_sec();
    float best_val = 1e9f;
    float v200 = 0.0f;

    for (int step = 1; step <= steps; step++) {
        size_t offs[16];
        for (int b = 0; b < batch; b++) offs[b] = (size_t)xorshift32(&rng) % max_off;
        const size_t *op = offs;
        float inv_b = 1.0f / (float)batch;
        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(grads[b], 0, P * sizeof(float));
            hydra_forward_backward(m, acts[b], train + op[b], grads[b], inv_b);
        });
        memset(gsum, 0, P * sizeof(float));
        for (int b = 0; b < batch; b++) for (size_t i = 0; i < P; i++) gsum[i] += grads[b][i];

        float lr = (step <= 25) ? (peak_lr * step / 25.0f)
                 : (peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * (step - 25) / (float)(steps - 25)))));
        hydra_muon_step(m, gsum, m1, m2, lr, wd, step);

        if (step == 200 || step == steps || step % 200 == 0) {
            float v = eval_windows(m, acts, batch, val, val_len, 32);
            if (v < best_val) best_val = v;
            if (step == 200) v200 = v;
        }
    }
    double dt = now_sec() - t0;
    printf("  %-38s | @200=%.4f | Final/Best=%.4f (bpb=%.3f, ppl=%5.2f) | %5.0f tok/s | %.1fs\n",
           label, v200, best_val, best_val / logf(2.0f), expf(best_val),
           (double)(steps * batch * T) / dt, dt);
    fflush(stdout);

    *out_best_val = best_val;
    *out_sec = dt;

    free(m2); free(m1); free(gsum);
    for (int b = 0; b < batch; b++) { hydra_acts_free(acts[b]); free(grads[b]); }
    free(acts); free(grads);
    return m;
}

/* Direction #4B: Mechanistic Router Interpretability (Token Class -> Padé Archetype Matrix) */
static int classify_byte(uint8_t ch) {
    if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') return 0; /* Whitespace/Indent */
    if (ch == '{' || ch == '}' || ch == '(' || ch == ')' || ch == '[' || ch == ']' || ch == ';' || ch == ',') return 1; /* Delimiters */
    if (ch == '=' || ch == '+' || ch == '-' || ch == '*' || ch == '/' || ch == '<' || ch == '>' || ch == '&' || ch == '|' || ch == '!' || ch == ':') return 2; /* Operators */
    if (ch >= '0' && ch <= '9') return 3; /* Digits */
    if (ch >= 'A' && ch <= 'Z') return 4; /* Uppercase/Types */
    return 5; /* Lowercase/Ident */
}

static void inspect_router_interpretability(const HydraModel *m, const uint8_t *val, size_t val_len) {
    HydraActs *a = hydra_acts_create(m->cfg);
    int T = m->cfg.seq_len;
    double mat[6][4];
    double row_tot[6];
    memset(mat, 0, sizeof(mat));
    memset(row_tot, 0, sizeof(row_tot));

    int n_win = 16;
    size_t max_off = val_len - (size_t)(T + 1);
    for (int w = 0; w < n_win; w++) {
        size_t off = (size_t)w * max_off / (size_t)(n_win - 1);
        const uint8_t *toks = val + off;
        hydra_forward_backward(m, a, toks, NULL, 0.0f);
        /* Inspect middle/deep layers (layers 1 & 2) */
        for (int l = 1; l <= 2; l++) {
            const int *tidx = a->top_idx + (size_t)l * T * 2;
            const float *tw = a->top_w   + (size_t)l * T * 2;
            for (int t = 0; t < T; t++) {
                int cls = classify_byte(toks[t]);
                int a0 = tidx[t * 2 + 0] & 3;
                int a1 = tidx[t * 2 + 1] & 3;
                mat[cls][a0] += tw[t * 2 + 0];
                mat[cls][a1] += tw[t * 2 + 1];
                row_tot[cls] += 1.0;
            }
        }
    }

    const char *cls_names[6] = {
        "Whitespace / Indent ",
        "Brackets / Punct    ",
        "Operators (=+-*/<:>)",
        "Digits (0-9)        ",
        "Uppercase / Types   ",
        "Lowercase / Ident   "
    };
    printf("\n=== Direction #4B: Mechanistic Router Affinity (Syntax Class -> 4 Padé Archetypes, Layers 1-2) ===\n");
    printf("  Token Class          | Arch0 (Amp/ReLU3) | Arch1 (SiLU/ReLU) | Arch2 (Even |x|) | Arch3 (Soft Tanh)\n");
    printf("  ---------------------+-------------------+-------------------+------------------+------------------\n");
    for (int c = 0; c < 6; c++) {
        double d = row_tot[c] > 0 ? row_tot[c] : 1.0;
        printf("  %s |      %5.1f%%       |      %5.1f%%       |      %5.1f%%      |      %5.1f%%\n",
               cls_names[c], 100.0 * mat[c][0] / d, 100.0 * mat[c][1] / d,
               100.0 * mat[c][2] / d, 100.0 * mat[c][3] / d);
    }

    /* Also inspect learned GLA Padé kernels if enabled */
    if (m->cfg.gla_kan) {
        const HydraLayerLayout ly = m->layer_lay;
        printf("\n=== Direction #3: Learned Positive GLA Padé Kernels phi_h(x) = F_h(x)^2 + 1e-3 (Layer 1) ===\n");
        const float *gk = m->w + m->off_layers + 1 * ly.total + ly.gla_kan;
        for (int h = 0; h < m->cfg.n_heads; h++) {
            const float *c = gk + (size_t)h * HYDRA_PADE_COEFFS;
            float xs[3] = { -2.0f, 0.0f, +2.0f };
            float ys[3];
            for (int k = 0; k < 3; k++) {
                float x = xs[k], x2 = x * x, x3 = x2 * x;
                float f = (c[0] + c[1]*x + c[2]*x2 + c[3]*x3) / (1.0f + sqrtf((c[4]*x + c[5]*x2)*(c[4]*x + c[5]*x2) + 1e-4f));
                ys[k] = f * f + 1e-3f;
            }
            printf("  Head %d (decay=%.2f): phi(-2)=%5.3f  phi(0)=%5.3f  phi(+2)=%5.2f  | sharpness (+2/-2)=%.1fx\n",
                   h, 1.0f / (1.0f + expf(-m->w[m->off_layers + 1 * ly.total + ly.decay + h])),
                   ys[0], ys[1], ys[2], ys[2] / (ys[0] + 1e-4f));
        }
    }
    hydra_acts_free(a);
}

/* Direction #5: Online Test-Time Training (TTT) on ONLY 6 KB Padé / 134 KB Padé+Router! */
static void run_ttt_benchmark(
    const char *scenario,
    const HydraModel *base_model,
    const uint8_t *target_doc,
    size_t target_len
) {
    const HydraConfig c = base_model->cfg;
    const HydraLayerLayout ly = base_model->layer_lay;
    const size_t P = base_model->total_params;
    const int T = c.seq_len;
    const int D = c.d_model, E = c.n_experts;

    /* Split unseen target document strictly: 1st half = TTT context, 2nd half = held-out eval! */
    size_t adapt_len = target_len / 2;
    const uint8_t *eval_data = target_doc + adapt_len;
    size_t eval_len = target_len - adapt_len;

    HydraActs *act = hydra_acts_create(c);
    HydraActs *pool[1] = { act };
    float zero_shot = eval_windows(base_model, pool, 1, eval_data, eval_len, 16);

    printf("\n=== Direction #5: Online Test-Time Training (TTT) — %s ===\n", scenario);
    printf("  Target doc: %.1f KB (adapt on 1st half %.1f KB -> eval on unseen 2nd half %.1f KB)\n",
           (double)target_len / 1024.0, (double)adapt_len / 1024.0, (double)eval_len / 1024.0);
    printf("  Mode                                 | Active Params (%%) | Adapt Time | Eval Loss (PPL)  | Delta PPL\n");
    printf("  -------------------------------------+-------------------+------------+------------------+----------\n");
    printf("  0. Zero-Shot (no TTT, 100%% frozen)   |      0 KB (0.00%%) |    0.0 ms  | %.4f (%5.2f)   |     —\n",
           zero_shot, expf(zero_shot));

    /* Mode 1: Padé-only (6 KB); Mode 2: Padé+Router (134 KB); Mode 3: Padé+Router+Conv+Norms (167 KB) */
    const char *mnames[3] = {
        "1. TTT Padé Curves Only (GR-KAN)    ",
        "2. TTT Padé + MoE Router            ",
        "3. TTT Padé + Router + Conv + Norms "
    };
    const int ttt_steps = 20;
    const float ttt_lrs[3] = { 2e-2f, 8e-3f, 5e-3f };

    HydraModel *m = hydra_model_create(c, 1u);
    float *grad = (float *)calloc(P, sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float));
    float *m2 = (float *)calloc(P, sizeof(float));

    for (int mode = 1; mode <= 3; mode++) {
        memcpy(m->w, base_model->w, P * sizeof(float));
        memset(m1, 0, P * sizeof(float));
        memset(m2, 0, P * sizeof(float));

        /* Compute exact count of adapted parameters */
        size_t active_p = 0;
        for (int l = 0; l < c.n_layers; l++) {
            if (c.kan_mode == HYDRA_KAN_GR_PADE) active_p += (size_t)E * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
            if (c.gla_kan) active_p += (size_t)c.n_heads * HYDRA_PADE_COEFFS;
            if (mode >= 2) active_p += (size_t)E * D;
            if (mode >= 3) active_p += (size_t)D * 2 + (size_t)HYDRA_N_TAPS * D + (size_t)c.n_heads;
        }
        if (mode >= 3) active_p += (size_t)D;

        size_t max_off = adapt_len - (size_t)(T + 1);
        double t0 = now_sec();
        for (int st = 1; st <= ttt_steps; st++) {
            size_t off = (size_t)(st - 1) * max_off / (size_t)(ttt_steps > 1 ? (ttt_steps - 1) : 1);
            memset(grad, 0, P * sizeof(float));
            hydra_forward_backward(m, act, target_doc + off, grad, 1.0f);

            float inv_bc1 = 1.0f / (1.0f - powf(0.9f, (float)st));
            float inv_bc2 = 1.0f / (1.0f - powf(0.999f, (float)st));
            float lr = ttt_lrs[mode - 1];
            for (int l = 0; l < c.n_layers; l++) {
                size_t base = m->off_layers + (size_t)l * ly.total;
                if (c.kan_mode == HYDRA_KAN_GR_PADE) {
                    adamw_range(m->w, grad, m1, m2, base + ly.kan,
                                (size_t)E * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS, lr, 0.0f, 1.0f, inv_bc1, inv_bc2);
                }
                if (c.gla_kan) {
                    adamw_range(m->w, grad, m1, m2, base + ly.gla_kan,
                                (size_t)c.n_heads * HYDRA_PADE_COEFFS, lr, 0.0f, 1.0f, inv_bc1, inv_bc2);
                }
                if (mode >= 2) {
                    adamw_range(m->w, grad, m1, m2, base + ly.router, (size_t)E * D, lr, 0.0f, 1.0f, inv_bc1, inv_bc2);
                }
                if (mode >= 3) {
                    adamw_range(m->w, grad, m1, m2, base + ly.ln1,   (size_t)D,                lr, 0.0f, 1.0f, inv_bc1, inv_bc2);
                    adamw_range(m->w, grad, m1, m2, base + ly.conv,  (size_t)HYDRA_N_TAPS * D, lr, 0.0f, 1.0f, inv_bc1, inv_bc2);
                    adamw_range(m->w, grad, m1, m2, base + ly.decay, (size_t)c.n_heads,        lr, 0.0f, 1.0f, inv_bc1, inv_bc2);
                    adamw_range(m->w, grad, m1, m2, base + ly.ln2,   (size_t)D,                lr, 0.0f, 1.0f, inv_bc1, inv_bc2);
                }
            }
            if (mode >= 3) {
                adamw_range(m->w, grad, m1, m2, m->off_lnf, (size_t)D, lr, 0.0f, 1.0f, inv_bc1, inv_bc2);
            }
        }
        double ms = (now_sec() - t0) * 1e3;
        float ttt_val = eval_windows(m, pool, 1, eval_data, eval_len, 16);
        double d_ppl = 100.0 * (exp((double)ttt_val) - exp((double)zero_shot)) / exp((double)zero_shot);
        printf("  %s | %6.1f KB (%4.2f%%) | %6.1f ms  | %.4f (%5.2f)   | %+6.1f%%\n",
               mnames[mode - 1], (double)(active_p * 4) / 1024.0,
               100.0 * (double)active_p / (double)P, ms, ttt_val, expf(ttt_val), d_ppl);
    }

    free(m2); free(m1); free(grad);
    hydra_model_free(m);
    hydra_acts_free(act);
}

int main(void) {
    /* 1. Self-test all new variants FIRST */
    HydraConfig c_base = hydra_kan_config(HYDRA_KAN_GR_PADE);
    HydraConfig c_gla  = c_base; c_gla.gla_kan = 1;
    HydraConfig c_div  = c_base; c_div.kan_diverse_init = 1;
    HydraConfig c_both = c_base; c_both.gla_kan = 1; c_both.kan_diverse_init = 1;

    HydraModel *t_gla  = hydra_model_create(c_gla,  42u);
    HydraModel *t_both = hydra_model_create(c_both, 42u);
    int ok1 = hydra_run_self_tests(t_gla);
    int ok2 = hydra_run_self_tests(t_both);
    hydra_model_free(t_gla);
    hydra_model_free(t_both);
    if (!ok1 || !ok2) { fprintf(stderr, "[FATAL] Self-test failed!\n"); return 1; }
    printf("[SELF-TEST] Direction #3 (GLA Positive Padé Kernel) & #4 (Diverse 4-Archetype Init) PASSED!\n\n");

    size_t wiki_len = 0, code_len = 0, cfile_len = 0;
    uint8_t *wiki  = load_file("/Users/x0r/DEV/offcat/hydra-uma/data/enwik8", &wiki_len);
    uint8_t *code  = load_file("/Users/x0r/DEV/offcat/hydra-uma/data/big_code_corpus.txt", &code_len);
    uint8_t *cfile = load_file("/Users/x0r/DEV/offcat/hydra-uma/engine/llama_model.c", &cfile_len);
    if (!wiki || !code || !cfile) { fprintf(stderr, "Missing data files!\n"); return 1; }

    /* 2. Benchmark #3 & #4 on 100 MB enwik8 (800 steps = 1.23M tokens, Muon+AdamW) */
    size_t w_tr = (size_t)((double)wiki_len * 0.85);
    printf("================================================================================================\n");
    printf("  EXPERIMENTS #3 & #4 on 100 MB enwik8 (800 steps, batch=6, Muon+AdamW, 4.42M)\n");
    printf("================================================================================================\n");
    float v_base, v_gla, v_div, v_both;
    double dt;
    HydraModel *mw_base = train_variant("GR-KAN (Uniform, ELU+1 GLA)",         c_base, wiki, w_tr, wiki + w_tr, wiki_len - w_tr, 800, 6, 3e-3f, 0.01f, &v_base, &dt);
    HydraModel *mw_gla  = train_variant("GR-KAN + #3 GLA Padé Kernel",         c_gla,  wiki, w_tr, wiki + w_tr, wiki_len - w_tr, 800, 6, 3e-3f, 0.01f, &v_gla,  &dt);
    HydraModel *mw_div  = train_variant("GR-KAN + #4 Diverse 4-Arch Init",     c_div,  wiki, w_tr, wiki + w_tr, wiki_len - w_tr, 800, 6, 3e-3f, 0.01f, &v_div,  &dt);
    HydraModel *mw_both = train_variant("GR-KAN + #3 GLA Padé + #4 Diverse",   c_both, wiki, w_tr, wiki + w_tr, wiki_len - w_tr, 800, 6, 3e-3f, 0.01f, &v_both, &dt);

    /* 3. Direction #5A: Cross-Domain Online TTT (Wikipedia-trained model -> Unseen C source file!) */
    run_ttt_benchmark("Cross-Domain (enwik8 -> unseen llama_model.c)", mw_both, cfile, cfile_len);

    hydra_model_free(mw_base); hydra_model_free(mw_gla); hydra_model_free(mw_div); hydra_model_free(mw_both);

    /* 4. Benchmark #3 & #4 on Rust+C Systems Code (600 steps = 0.92M tokens, Muon+AdamW) */
    size_t c_tr = (size_t)((double)code_len * 0.85);
    printf("\n================================================================================================\n");
    printf("  EXPERIMENTS #3 & #4 on Rust+C Systems Code (600 steps, batch=6, Muon+AdamW, 4.42M)\n");
    printf("================================================================================================\n");
    HydraModel *mc_base = train_variant("GR-KAN (Uniform, ELU+1 GLA)",         c_base, code, c_tr, code + c_tr, code_len - c_tr, 600, 6, 3e-3f, 0.02f, &v_base, &dt);
    HydraModel *mc_gla  = train_variant("GR-KAN + #3 GLA Padé Kernel",         c_gla,  code, c_tr, code + c_tr, code_len - c_tr, 600, 6, 3e-3f, 0.02f, &v_gla,  &dt);
    HydraModel *mc_div  = train_variant("GR-KAN + #4 Diverse 4-Arch Init",     c_div,  code, c_tr, code + c_tr, code_len - c_tr, 600, 6, 3e-3f, 0.02f, &v_div,  &dt);
    HydraModel *mc_both = train_variant("GR-KAN + #3 GLA Padé + #4 Diverse",   c_both, code, c_tr, code + c_tr, code_len - c_tr, 600, 6, 3e-3f, 0.02f, &v_both, &dt);

    /* 5. Direction #4B & #3 inspection: Router Syntax-to-Archetype Interpretability + Learned GLA Kernels */
    inspect_router_interpretability(mc_both, code + c_tr, code_len - c_tr);

    /* 6. Direction #5B: Within-Domain Online TTT (Rust+C trained model -> Brand-new unseen C file llama_model.c!) */
    run_ttt_benchmark("In-Domain New File (Rust+C -> unseen llama_model.c)", mc_both, cfile, cfile_len);

    hydra_model_free(mc_base); hydra_model_free(mc_gla); hydra_model_free(mc_div); hydra_model_free(mc_both);
    free(cfile); free(code); free(wiki);
    return 0;
}
