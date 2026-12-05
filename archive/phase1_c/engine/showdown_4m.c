/*
 * showdown_4m.c — Apples-to-Apples 4.4M Scaling Showdown on Apple Silicon AMX
 *
 * Compares:
 *   1. Llama-3 Style Transformer (4.43M dense: Pre-RMSNorm + RoPE + Causal MHA + SwiGLU)
 *   2. HYDRA-UMA v2              (4.42M total / ~2.67M active: DilConv + Normalized GLA + Split CPU L2 MoE || Shared FFN)
 *
 * Scientific Fairness Guarantees:
 *   - Identical training windows in identical order (shared RNG seed & offsets)
 *   - Identical held-out 15% validation split (32 deterministic evaluation windows)
 *   - Identical AdamW optimizer, warmup+cosine LR schedule, weight decay, and grad clip=1.0
 *   - Identical Apple AMX Accelerate (cblas_sgemm) + GCD multi-threaded batch execution
 *   - Both models must pass strict Causality, Prefill==Decode, and Numerical GradCheck first
 *   - Followed by O(1) vs O(T) autoregressive decode scaling benchmark at ctx = 256, 1024, 2048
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
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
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
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    *out_len = n;
    return buf;
}

typedef struct {
    const char *name;
    size_t total_params;
    float best_val_loss;
    float final_val_loss;
    float final_ema_train;
    double train_sec;
    double avg_tok_s;
} TrainResult;

static float eval_hydra(
    const HydraModel *m, HydraActs **pool, int n_threads,
    const uint8_t *val, size_t val_len, int n_win
) {
    int T = m->cfg.seq_len;
    size_t max_off = val_len - (size_t)(T + 1);
    float losses[32];
    memset(losses, 0, sizeof(losses));
    float *lp = losses;
    int active = n_win < n_threads ? n_win : n_threads;
    dispatch_apply((size_t)active, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
        for (int w = (int)tid; w < n_win; w += active) {
            size_t off = (size_t)w * max_off / (size_t)(n_win - 1);
            lp[w] = hydra_forward_backward(m, pool[tid], val + off, NULL, 0.0f);
        }
    });
    float sum = 0.0f;
    for (int w = 0; w < n_win; w++) sum += losses[w];
    return sum / (float)n_win;
}

static float eval_llama(
    const LlamaModel *m, LlamaActs **pool, int n_threads,
    const uint8_t *val, size_t val_len, int n_win
) {
    int T = m->cfg.seq_len;
    size_t max_off = val_len - (size_t)(T + 1);
    float losses[32];
    memset(losses, 0, sizeof(losses));
    float *lp = losses;
    int active = n_win < n_threads ? n_win : n_threads;
    dispatch_apply((size_t)active, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
        for (int w = (int)tid; w < n_win; w += active) {
            size_t off = (size_t)w * max_off / (size_t)(n_win - 1);
            lp[w] = llama_forward_backward(m, pool[tid], val + off, NULL, 0.0f);
        }
    });
    float sum = 0.0f;
    for (int w = 0; w < n_win; w++) sum += losses[w];
    return sum / (float)n_win;
}

static void adamw_step(
    float *w, const float *grad_sum, float *m1, float *m2, size_t P,
    float lr, float wd, int step, float *out_gnorm
) {
    double norm2 = 0.0;
    for (size_t i = 0; i < P; i++) norm2 += (double)grad_sum[i] * (double)grad_sum[i];
    float gnorm = (float)sqrt(norm2);
    if (out_gnorm) *out_gnorm = gnorm;
    float clip = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;

    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, (float)step));
    float inv_bc2 = 1.0f / (1.0f - powf(beta2, (float)step));
    for (size_t i = 0; i < P; i++) {
        float g = grad_sum[i] * clip;
        m1[i] = beta1 * m1[i] + (1.0f - beta1) * g;
        m2[i] = beta2 * m2[i] + (1.0f - beta2) * g * g;
        float mh = m1[i] * inv_bc1;
        float vh = m2[i] * inv_bc2;
        w[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * w[i]);
    }
}

/* ---- Muon Optimizer: 5-step Quintic Newton-Schulz Orthogonalization via Apple AMX ----
 * Applies Nesterov momentum (beta=0.95) + 5-step polar orthogonalization (Keller Jordan 2024)
 * with Kimi K2 RMS-matching scale 0.2 * sqrt(max(R, C)) + decoupled weight decay.
 */
static void muon_update_matrix(
    float *W, const float *G, float *M, int R, int C,
    float lr, float wd, float clip,
    float *X, float *A, float *B, float *Tbuf
) {
    const size_t N = (size_t)R * (size_t)C;
    const float beta = 0.95f;
    double norm2 = 0.0;
    for (size_t i = 0; i < N; i++) {
        float g = G[i] * clip;
        float m = beta * M[i] + g;
        M[i] = m;
        float u = g + beta * m; /* Nesterov momentum */
        X[i] = u;
        norm2 += (double)u * (double)u;
    }
    float inv_norm = 1.0f / ((float)sqrt(norm2) + 1e-7f);
    for (size_t i = 0; i < N; i++) X[i] *= inv_norm;

    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    if (R <= C) {
        /* Gram matrix A = X @ X^T is [R, R] */
        for (int it = 0; it < 5; it++) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, R, R, C, 1.0f, X, C, X, C, 0.0f, A, R);
            memcpy(B, A, (size_t)R * R * sizeof(float));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, R, R, R, c, A, R, A, R, b, B, R);
            memcpy(Tbuf, X, N * sizeof(float));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, R, C, R, 1.0f, B, R, X, C, a, Tbuf, C);
            memcpy(X, Tbuf, N * sizeof(float));
        }
    } else {
        /* Gram matrix A = X^T @ X is [C, C] */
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
    for (size_t i = 0; i < N; i++) {
        W[i] = W[i] * decay_mul - eff_lr * X[i];
    }
}

static void adamw_range(
    float *w, const float *grad, float *m1, float *m2, size_t off, size_t len,
    float lr, float wd, float clip, float inv_bc1, float inv_bc2
) {
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    for (size_t i = off; i < off + len; i++) {
        float g = grad[i] * clip;
        m1[i] = beta1 * m1[i] + (1.0f - beta1) * g;
        m2[i] = beta2 * m2[i] + (1.0f - beta2) * g * g;
        float mh = m1[i] * inv_bc1;
        float vh = m2[i] * inv_bc2;
        w[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * w[i]);
    }
}

static void hydra_muon_adamw_step(
    HydraModel *m, const float *grad_sum, float *m1, float *m2,
    float lr, float wd, int step, float *out_gnorm
) {
    const size_t P = m->total_params;
    double norm2 = 0.0;
    for (size_t i = 0; i < P; i++) norm2 += (double)grad_sum[i] * (double)grad_sum[i];
    float gnorm = (float)sqrt(norm2);
    if (out_gnorm) *out_gnorm = gnorm;
    float clip = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;

    float inv_bc1 = 1.0f / (1.0f - powf(0.9f, (float)step));
    float inv_bc2 = 1.0f / (1.0f - powf(0.999f, (float)step));
    const HydraConfig c = m->cfg;
    const HydraLayerLayout ly = m->layer_lay;
    const int D = c.d_model, E = c.n_experts, EH = c.exp_h, GH = c.gpu_h;
    const int IN_E = (c.kan_mode == HYDRA_KAN_CHEBY3) ? (3 * D) : D;

    /* 1. Embeddings, loop gates, final norm, LM head -> AdamW */
    adamw_range(m->w, grad_sum, m1, m2, m->off_tok_emb, (size_t)c.vocab_size * D, lr, wd, clip, inv_bc1, inv_bc2);
    adamw_range(m->w, grad_sum, m1, m2, m->off_pos_emb, (size_t)c.seq_len * D,    lr, wd, clip, inv_bc1, inv_bc2);
    size_t n_gates = (size_t)(c.n_loops > 1 ? (c.n_loops - 1) : 0);
    if (n_gates > 0) adamw_range(m->w, grad_sum, m1, m2, m->off_loop_gates, n_gates * D, lr, wd, clip, inv_bc1, inv_bc2);
    adamw_range(m->w, grad_sum, m1, m2, m->off_lnf,  (size_t)D,                   lr, wd, clip, inv_bc1, inv_bc2);
    adamw_range(m->w, grad_sum, m1, m2, m->off_head, (size_t)c.vocab_size * D,    lr, wd, clip, inv_bc1, inv_bc2);

    /* 2. All L layers in parallel: 1D/router -> AdamW, 2D hidden matrices -> Muon (AMX Newton-Schulz)! */
    dispatch_apply((size_t)c.n_layers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t l) {
        size_t base = m->off_layers + l * ly.total;
        /* 1D & router params -> AdamW */
        adamw_range(m->w, grad_sum, m1, m2, base + ly.ln1,    (size_t)D,               lr, wd, clip, inv_bc1, inv_bc2);
        adamw_range(m->w, grad_sum, m1, m2, base + ly.conv,   (size_t)HYDRA_N_TAPS * D,lr, wd, clip, inv_bc1, inv_bc2);
        adamw_range(m->w, grad_sum, m1, m2, base + ly.decay,  (size_t)c.n_heads,       lr, wd, clip, inv_bc1, inv_bc2);
        if (c.gla_kan) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.gla_kan,
                        (size_t)c.n_heads * HYDRA_PADE_COEFFS, lr, wd, clip, inv_bc1, inv_bc2);
        }
        adamw_range(m->w, grad_sum, m1, m2, base + ly.ln2,    (size_t)D,               lr, wd, clip, inv_bc1, inv_bc2);
        adamw_range(m->w, grad_sum, m1, m2, base + ly.router, (size_t)E * D,           lr, wd, clip, inv_bc1, inv_bc2);
        if (c.kan_mode == HYDRA_KAN_GR_PADE) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.kan,
                        (size_t)E * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS, lr, wd, clip, inv_bc1, inv_bc2);
        }

        /* Scratch buffers for Newton-Schulz (max matrix size: GH*D = 512*256 = 131072, max gram: D*D = 65536) */
        size_t max_mat = (size_t)GH * D;
        if ((size_t)EH * IN_E > max_mat) max_mat = (size_t)EH * IN_E;
        size_t max_g = (size_t)D * D;
        float *X = (float *)malloc((2 * max_mat + 2 * max_g) * sizeof(float));
        float *Tbuf = X + max_mat;
        float *A = Tbuf + max_mat;
        float *B = A + max_g;

        /* 2D Attention / GLA projections -> Muon */
        muon_update_matrix(m->w + base + ly.wq, grad_sum + base + ly.wq, m1 + base + ly.wq, D, D, lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wk, grad_sum + base + ly.wk, m1 + base + ly.wk, D, D, lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wv, grad_sum + base + ly.wv, m1 + base + ly.wv, D, D, lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.wo, grad_sum + base + ly.wo, m1 + base + ly.wo, D, D, lr, wd, clip, X, A, B, Tbuf);

        /* 2D GPU Shared Dense FFN -> Muon */
        muon_update_matrix(m->w + base + ly.gw1, grad_sum + base + ly.gw1, m1 + base + ly.gw1, GH, D, lr, wd, clip, X, A, B, Tbuf);
        muon_update_matrix(m->w + base + ly.gw2, grad_sum + base + ly.gw2, m1 + base + ly.gw2, D, GH, lr, wd, clip, X, A, B, Tbuf);

        /* 2D CPU L2 Micro-Experts (each expert independently orthogonalized!) -> Muon */
        for (int e = 0; e < E; e++) {
            size_t o1 = base + ly.ew1 + (size_t)e * EH * IN_E;
            size_t o2 = base + ly.ew2 + (size_t)e * D * EH;
            muon_update_matrix(m->w + o1, grad_sum + o1, m1 + o1, EH, IN_E, lr, wd, clip, X, A, B, Tbuf);
            muon_update_matrix(m->w + o2, grad_sum + o2, m1 + o2, D,  EH,   lr, wd, clip, X, A, B, Tbuf);
        }
        free(X);
    });
}

static float schedule_lr(float peak_lr, int step, int steps, int warmup) {
    if (step <= warmup) return peak_lr * ((float)step / (float)warmup);
    float prog = (float)(step - warmup) / (float)(steps - warmup > 0 ? (steps - warmup) : 1);
    return peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.1415926535f * prog)));
}

static TrainResult train_llama(
    LlamaModel *m, const uint8_t *train, size_t train_len,
    const uint8_t *val, size_t val_len,
    int steps, int batch, float peak_lr, float wd, uint32_t seed
) {
    const int T = m->cfg.seq_len;
    const size_t P = m->total_params;
    const size_t max_off = train_len - (size_t)(T + 1);
    const int warmup = steps > 40 ? 25 : (steps / 4 + 1);

    LlamaActs **acts = (LlamaActs **)malloc((size_t)batch * sizeof(LlamaActs *));
    float **grads = (float **)malloc((size_t)batch * sizeof(float *));
    for (int b = 0; b < batch; b++) {
        acts[b] = llama_acts_create(m->cfg);
        grads[b] = (float *)calloc(P, sizeof(float));
    }
    float *gsum = (float *)calloc(P, sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float));
    float *m2 = (float *)calloc(P, sizeof(float));

    printf("\n--- Training Llama-3 Style Transformer (%.2fM dense: RoPE + MHA + SwiGLU) ---\n", (double)P / 1e6);
    float init_val = eval_llama(m, acts, batch, val, val_len, 32);
    float best_val = init_val, last_val = init_val, ema = init_val;
    printf("step   0/%d | val=%.4f (bpb=%.3f, ppl=%6.2f)\n", steps, init_val, init_val / logf(2.0f), expf(init_val));
    fflush(stdout);

    uint32_t rng = seed ^ 0x9e3779b9u;
    double t0 = now_sec(), t_last = t0;
    int last_s = 0;
    int log_every = steps >= 200 ? 50 : 25;

    for (int step = 1; step <= steps; step++) {
        size_t offs[16];
        for (int b = 0; b < batch; b++) offs[b] = (size_t)xorshift32(&rng) % max_off;
        float bl[16];
        float *blp = bl;
        const size_t *op = offs;
        float inv_b = 1.0f / (float)batch;

        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(grads[b], 0, P * sizeof(float));
            blp[b] = llama_forward_backward(m, acts[b], train + op[b], grads[b], inv_b);
        });

        float sl = 0.0f;
        for (int b = 0; b < batch; b++) sl += bl[b];
        sl *= inv_b;
        ema = (step == 1) ? sl : (0.9f * ema + 0.1f * sl);

        memset(gsum, 0, P * sizeof(float));
        for (int b = 0; b < batch; b++) {
            const float *gb = grads[b];
            for (size_t i = 0; i < P; i++) gsum[i] += gb[i];
        }
        float lr = schedule_lr(peak_lr, step, steps, warmup);
        float gnorm = 0.0f;
        adamw_step(m->w, gsum, m1, m2, P, lr, wd, step, &gnorm);

        if (step % log_every == 0 || step == steps) {
            double now = now_sec();
            double tok_s = (double)((step - last_s) * batch * T) / (now - t_last);
            last_val = eval_llama(m, acts, batch, val, val_len, 32);
            if (last_val < best_val) best_val = last_val;
            printf("step %3d/%d | train=%.4f (ema=%.4f) | val=%.4f (bpb=%.3f, ppl=%5.2f) | gnorm=%.2f | %6.0f tok/s | %.1fs\n",
                   step, steps, sl, ema, last_val, last_val / logf(2.0f), expf(last_val), gnorm, tok_s, now - t0);
            fflush(stdout);
            t_last = now;
            last_s = step;
        }
    }

    double tot = now_sec() - t0;
    TrainResult res = { "Llama-3 Transformer (RoPE+SwiGLU)", P, best_val, last_val, ema, tot, (double)(steps * batch * T) / tot };
    free(m2); free(m1); free(gsum);
    for (int b = 0; b < batch; b++) { llama_acts_free(acts[b]); free(grads[b]); }
    free(acts); free(grads);
    return res;
}

static TrainResult train_hydra(
    HydraModel *m, const char *label, int use_muon, const uint8_t *train, size_t train_len,
    const uint8_t *val, size_t val_len,
    int steps, int batch, float peak_lr, float wd, uint32_t seed
) {
    const int T = m->cfg.seq_len;
    const size_t P = m->total_params;
    const size_t max_off = train_len - (size_t)(T + 1);
    const int warmup = steps > 40 ? 25 : (steps / 4 + 1);

    HydraActs **acts = (HydraActs **)malloc((size_t)batch * sizeof(HydraActs *));
    float **grads = (float **)malloc((size_t)batch * sizeof(float *));
    for (int b = 0; b < batch; b++) {
        acts[b] = hydra_acts_create(m->cfg);
        grads[b] = (float *)calloc(P, sizeof(float));
    }
    float *gsum = (float *)calloc(P, sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float));
    float *m2 = (float *)calloc(P, sizeof(float));

    printf("\n--- Training %s (%.2fM physical, L=%d -> %d eff, opt=%s) ---\n",
           label, (double)P / 1e6, m->cfg.n_layers, hydra_effective_layers(m->cfg),
           use_muon ? "Muon+AdamW" : "AdamW");
    float init_val = eval_hydra(m, acts, batch, val, val_len, 32);
    float best_val = init_val, last_val = init_val, ema = init_val;
    printf("step   0/%d | val=%.4f (bpb=%.3f, ppl=%6.2f)\n", steps, init_val, init_val / logf(2.0f), expf(init_val));
    fflush(stdout);

    uint32_t rng = seed ^ 0x9e3779b9u;
    double t0 = now_sec(), t_last = t0;
    int last_s = 0;
    int log_every = steps >= 200 ? 50 : 25;

    for (int step = 1; step <= steps; step++) {
        size_t offs[16];
        for (int b = 0; b < batch; b++) offs[b] = (size_t)xorshift32(&rng) % max_off;
        float bl[16];
        float *blp = bl;
        const size_t *op = offs;
        float inv_b = 1.0f / (float)batch;

        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(grads[b], 0, P * sizeof(float));
            blp[b] = hydra_forward_backward(m, acts[b], train + op[b], grads[b], inv_b);
        });

        float sl = 0.0f;
        for (int b = 0; b < batch; b++) sl += bl[b];
        sl *= inv_b;
        ema = (step == 1) ? sl : (0.9f * ema + 0.1f * sl);

        memset(gsum, 0, P * sizeof(float));
        for (int b = 0; b < batch; b++) {
            const float *gb = grads[b];
            for (size_t i = 0; i < P; i++) gsum[i] += gb[i];
        }
        float lr = schedule_lr(peak_lr, step, steps, warmup);
        float gnorm = 0.0f;
        if (use_muon) hydra_muon_adamw_step(m, gsum, m1, m2, lr, wd, step, &gnorm);
        else          adamw_step(m->w, gsum, m1, m2, P, lr, wd, step, &gnorm);

        if (step % log_every == 0 || step == steps) {
            double now = now_sec();
            double tok_s = (double)((step - last_s) * batch * T) / (now - t_last);
            last_val = eval_hydra(m, acts, batch, val, val_len, 32);
            if (last_val < best_val) best_val = last_val;
            printf("step %3d/%d | train=%.4f (ema=%.4f) | val=%.4f (bpb=%.3f, ppl=%5.2f) | gnorm=%.2f | %6.0f tok/s | %.1fs\n",
                   step, steps, sl, ema, last_val, last_val / logf(2.0f), expf(last_val), gnorm, tok_s, now - t0);
            fflush(stdout);
            t_last = now;
            last_s = step;
        }
    }

    double tot = now_sec() - t0;
    TrainResult res = { label, P, best_val, last_val, ema, tot, (double)(steps * batch * T) / tot };
    free(m2); free(m1); free(gsum);
    for (int b = 0; b < batch; b++) { hydra_acts_free(acts[b]); free(grads[b]); }
    free(acts); free(grads);
    return res;
}

static void bench_decode_scaling(LlamaModel *lm, HydraModel *hm) {
    hydra_model_quantize_experts_int8(hm);
    int ctx_lens[] = { 256, 1024, 2048 };
    int n_ctx = 3;
    float logits[256];

    HydraDecodeState *hst = hydra_decode_state_create(hm);
    double h_state_kb = (double)((size_t)hst->n_layers * hst->layer_state_floats * sizeof(float)) / 1024.0;

    printf("\n===========================================================================================\n");
    printf("  O(1) vs O(T) Single-Core CPU Decode Scaling Benchmark (4.4M Params)\n");
    printf("===========================================================================================\n");
    printf("  %-8s | %-24s | %-24s | %-24s | Speedup\n",
           "Context", "Llama-3 (KV-cache)", "HYDRA v2 (FP32)", "HYDRA v2 (INT8 L2)");
    printf("  ---------+--------------------------+--------------------------+--------------------------+--------\n");

    for (int ci = 0; ci < n_ctx; ci++) {
        int C = ctx_lens[ci];
        int measure_tail = 128; /* measure steady-state decode speed near end of context C */
        int prefill_n = C - measure_tail;

        /* Llama-3 KV-cache decode at context C */
        LlamaDecodeState *lst = llama_decode_state_create(lm, C);
        for (int t = 0; t < prefill_n; t++) llama_decode_step(lm, lst, (uint8_t)(32 + (t % 90)), t, logits);
        double t0 = now_sec();
        for (int t = prefill_n; t < C; t++) llama_decode_step(lm, lst, (uint8_t)(32 + (t % 90)), t, logits);
        double dt_l = now_sec() - t0;
        double us_l = (dt_l * 1e6) / (double)measure_tail;
        double kv_kb = (double)lst->total_bytes / 1024.0;
        llama_decode_state_free(lst);

        /* HYDRA-UMA v2 FP32 decode at context C */
        hydra_decode_state_reset(hst);
        for (int t = 0; t < prefill_n; t++) hydra_decode_step(hm, hst, (uint8_t)(32 + (t % 90)), t, 0, logits);
        t0 = now_sec();
        for (int t = prefill_n; t < C; t++) hydra_decode_step(hm, hst, (uint8_t)(32 + (t % 90)), t, 0, logits);
        double dt_hf = now_sec() - t0;
        double us_hf = (dt_hf * 1e6) / (double)measure_tail;

        /* HYDRA-UMA v2 INT8 L2-expert decode at context C */
        hydra_decode_state_reset(hst);
        for (int t = 0; t < prefill_n; t++) hydra_decode_step(hm, hst, (uint8_t)(32 + (t % 90)), t, 1, logits);
        t0 = now_sec();
        for (int t = prefill_n; t < C; t++) hydra_decode_step(hm, hst, (uint8_t)(32 + (t % 90)), t, 1, logits);
        double dt_hi = now_sec() - t0;
        double us_hi = (dt_hi * 1e6) / (double)measure_tail;

        printf("  T=%-6d | %5.1f us (%5.0f t/s) %4.0fKB | %5.1f us (%5.0f t/s) %3.0fKB | %5.1f us (%5.0f t/s) %3.0fKB | %.2fx\n",
               C,
               us_l, 1e6 / us_l, kv_kb,
               us_hf, 1e6 / us_hf, h_state_kb,
               us_hi, 1e6 / us_hi, h_state_kb,
               us_l / us_hi);
    }
    hydra_decode_state_free(hst);
}

int main(int argc, char **argv) {
    const char *corpus_path = NULL;
    int steps = 600;
    int batch = 6;
    float lr = 3e-3f;
    float wd = 0.01f;
    uint32_t seed = 42u;
    int self_test_only = 0;
    int decode_only = 0;
    int run_looped = 0;
    int run_hybrid = 0;
    int run_kan = 0;
    int run_muon = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test-only") == 0) self_test_only = 1;
        else if (strcmp(argv[i], "--decode-only") == 0) decode_only = 1;
        else if (strcmp(argv[i], "--looped") == 0) run_looped = 1;
        else if (strcmp(argv[i], "--hybrid") == 0) run_hybrid = 1;
        else if (strcmp(argv[i], "--kan") == 0) run_kan = 1;
        else if (strcmp(argv[i], "--muon") == 0) run_muon = 1;
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--wd") == 0 && i + 1 < argc) wd = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)atoi(argv[++i]);
        else if (argv[i][0] != '-') corpus_path = argv[i];
    }

    LlamaConfig lcfg = llama_default_config();
    HydraConfig hcfg = hydra_default_config();
    HydraConfig hhyb = hydra_hybrid_config(4, 4);
    HydraConfig hgrk = hydra_kan_config(HYDRA_KAN_GR_PADE);
    HydraConfig hchk = hydra_kan_config(HYDRA_KAN_CHEBY3);
    HydraConfig hloop_half = hydra_looped_config(0, 2, 2, 0);
    HydraConfig hloop_ink  = hydra_looped_config(1, 2, 3, 1);
    LlamaModel *lm = llama_model_create(lcfg, seed);
    HydraModel *hm = hydra_model_create(hcfg, seed);
    HydraModel *hh = hydra_model_create(hhyb, seed);
    HydraModel *hk_gr = hydra_model_create(hgrk, seed);
    HydraModel *hk_ch = hydra_model_create(hchk, seed);
    HydraModel *hl_half = hydra_model_create(hloop_half, seed);
    HydraModel *hl_ink  = hydra_model_create(hloop_ink,  seed);

    printf("===========================================================================================\n");
    printf("  4.4M SCALING SHOWDOWN: Llama-3 vs HYDRA-UMA v2 (+ Hybrid / KAN / Looped on M5 Max AMX)\n");
    printf("===========================================================================================\n");
    printf("  Llama-3 Transformer : %zu params (%.2fM dense, 4L)     | RoPE + 8H MHA + SwiGLU(1056)\n",
           lm->total_params, (double)lm->total_params / 1e6);
    printf("  HYDRA-UMA v2 (ReLU2): %zu params (%.2fM total, 4L)     | 4x [DilConv + GLA + Split MoE]\n",
           hm->total_params, (double)hm->total_params / 1e6);
    if (run_hybrid || self_test_only) {
        printf("  HYDRA-Hybrid 3:1    : %zu params (%.2fM total, 3+1L)   | 3x HYDRA v2 + 1x Global RoPE Attn\n",
               hh->total_params, (double)hh->total_params / 1e6);
    }
    if (run_kan || self_test_only) {
        printf("  HYDRA-GR-KAN (Pade) : %zu params (%.2fM total, 4L)     | 4 Pade rational curves/expert!\n",
               hk_gr->total_params, (double)hk_gr->total_params / 1e6);
        printf("  HYDRA-ChebyKAN (d=3): %zu params (%.2fM total, 4L)     | Edge-wise deg-3 Chebyshev MoE!\n",
               hk_ch->total_params, (double)hk_ch->total_params / 1e6);
    }
    if (run_looped || self_test_only) {
        printf("  HYDRA-Looped-2.3M   : %zu params (%.2fM, 2Lx2 -> 4eff) | HALF weights + Cross-Pass Gate\n",
               hl_half->total_params, (double)hl_half->total_params / 1e6);
        printf("  HYDRA-Inkling-4.4M  : %zu params (%.2fM, 1+2x3+1->8eff)| Inkling 2 Mini 1:2x3:1 ratio!\n",
               hl_ink->total_params, (double)hl_ink->total_params / 1e6);
    }
    printf("===========================================================================================\n");

    int ok_l  = llama_run_self_tests(lm);
    int ok_h  = hydra_run_self_tests(hm);
    int ok_hy = (run_hybrid || self_test_only) ? hydra_run_self_tests(hh) : 1;
    int ok_kg = (run_kan    || self_test_only) ? hydra_run_self_tests(hk_gr) : 1;
    int ok_kc = (run_kan    || self_test_only) ? hydra_run_self_tests(hk_ch) : 1;
    int ok_lh = (run_looped || self_test_only) ? hydra_run_self_tests(hl_half) : 1;
    int ok_li = (run_looped || self_test_only) ? hydra_run_self_tests(hl_ink)  : 1;
    if (!ok_l || !ok_h || !ok_hy || !ok_kg || !ok_kc || !ok_lh || !ok_li) {
        fprintf(stderr, "[FATAL] Self-test failed (llama=%d hydra=%d hybrid=%d grkan=%d cheby=%d half=%d ink=%d)!\n",
                ok_l, ok_h, ok_hy, ok_kg, ok_kc, ok_lh, ok_li);
        llama_model_free(lm); hydra_model_free(hm); hydra_model_free(hh);
        hydra_model_free(hk_gr); hydra_model_free(hk_ch);
        hydra_model_free(hl_half); hydra_model_free(hl_ink);
        return 1;
    }
    printf("[SELF-TEST] ALL MODELS PASSED EVERY MATHEMATICAL GATE.\n");

    if (self_test_only) {
        llama_model_free(lm); hydra_model_free(hm); hydra_model_free(hh);
        hydra_model_free(hk_gr); hydra_model_free(hk_ch);
        hydra_model_free(hl_half); hydra_model_free(hl_ink);
        return 0;
    }

    if (decode_only) {
        bench_decode_scaling(lm, hm);
        llama_model_free(lm); hydra_model_free(hm); hydra_model_free(hh);
        hydra_model_free(hk_gr); hydra_model_free(hk_ch);
        hydra_model_free(hl_half); hydra_model_free(hl_ink);
        return 0;
    }

    if (!corpus_path) {
        fprintf(stderr, "Usage: %s <corpus_path> [--steps N --batch B --lr F --wd F --hybrid --kan --looped]\n", argv[0]);
        llama_model_free(lm); hydra_model_free(hm); hydra_model_free(hh);
        hydra_model_free(hk_gr); hydra_model_free(hk_ch);
        hydra_model_free(hl_half); hydra_model_free(hl_ink);
        return 1;
    }

    size_t data_len = 0;
    uint8_t *data = load_file(corpus_path, &data_len);
    if (!data || data_len < 4096) {
        fprintf(stderr, "Failed to load corpus: %s\n", corpus_path);
        free(data); llama_model_free(lm); hydra_model_free(hm); hydra_model_free(hh);
        hydra_model_free(hk_gr); hydra_model_free(hk_ch);
        hydra_model_free(hl_half); hydra_model_free(hl_ink);
        return 1;
    }

    size_t train_len = (size_t)((double)data_len * 0.85);
    size_t val_len = data_len - train_len;
    printf("[CORPUS] %s | total=%.2f MB (train=%.2f MB, unseen val=%.2f MB) | steps=%d batch=%d (%d tok/step) lr=%.4g\n",
           corpus_path, (double)data_len / (1024.0 * 1024.0),
           (double)train_len / (1024.0 * 1024.0), (double)val_len / (1024.0 * 1024.0),
           steps, batch, batch * hcfg.seq_len, lr);

    TrainResult results[7];
    int n_res = 0;
    if (!run_kan && !run_muon) {
        results[n_res++] = train_llama(lm, data, train_len, data + train_len, val_len, steps, batch, lr, wd, seed);
    }
    results[n_res++] = train_hydra(hm, "HYDRA-UMA v2 (ReLU^2, AdamW)", 0, data, train_len, data + train_len, val_len, steps, batch, lr, wd, seed);
    if (run_muon) {
        HydraModel *hm_muon = hydra_model_create(hcfg, seed);
        HydraModel *hk_muon = hydra_model_create(hgrk, seed);
        results[n_res++] = train_hydra(hm_muon, "HYDRA-UMA v2 (ReLU^2, Muon+AdamW)", 1, data, train_len, data + train_len, val_len, steps, batch, lr, wd, seed);
        results[n_res++] = train_hydra(hk_muon, "HYDRA-GR-KAN (Pade, Muon+AdamW)",   1, data, train_len, data + train_len, val_len, steps, batch, lr, wd, seed);
        hydra_model_free(hm_muon);
        hydra_model_free(hk_muon);
    }
    if (run_hybrid) {
        results[n_res++] = train_hydra(hh, "HYDRA-Hybrid 3:1 (4.42M, 3H+1A)", 0, data, train_len, data + train_len, val_len, steps, batch, lr, wd, seed);
    }
    if (run_kan) {
        results[n_res++] = train_hydra(hk_gr, "HYDRA-GR-KAN (4.42M, Pade MoE)", 0, data, train_len, data + train_len, val_len, steps, batch, lr, wd, seed);
        results[n_res++] = train_hydra(hk_ch, "HYDRA-ChebyKAN (4.42M, deg-3)",  0, data, train_len, data + train_len, val_len, steps, batch, lr, wd, seed);
    }
    if (run_looped) {
        results[n_res++] = train_hydra(hl_half, "HYDRA-Looped-2.3M (2Lx2 -> 4eff)", 0, data, train_len, data + train_len, val_len, steps, batch, lr, wd, seed);
        results[n_res++] = train_hydra(hl_ink,  "HYDRA-Inkling-4.4M (1+2x3+1->8eff)", 0, data, train_len, data + train_len, val_len, steps, batch, lr, wd, seed);
    }

    printf("\n===========================================================================================\n");
    printf("  FINAL SHOWDOWN VERDICT (%s, %d steps = %.2fM tokens)\n",
           corpus_path, steps, (double)(steps * batch * hcfg.seq_len) / 1e6);
    printf("===========================================================================================\n");
    printf("  %-36s | Params | Best Val |   BPB |   PPL | Train Tok/s | Time\n", "Architecture");
    printf("  -------------------------------------+--------+----------+-------+-------+-------------+-------\n");
    for (int i = 0; i < n_res; i++) {
        printf("  %-36s | %5.2fM |   %.4f | %.3f | %5.2f | %9.0f   | %5.1fs\n",
               results[i].name, (double)results[i].total_params / 1e6,
               results[i].best_val_loss, results[i].best_val_loss / logf(2.0f),
               expf(results[i].best_val_loss), results[i].avg_tok_s, results[i].train_sec);
    }
    double ppl_base = exp((double)results[0].best_val_loss);
    printf("  -------------------------------------+--------+----------+-------+-------+-------------+-------\n");
    for (int i = 1; i < n_res; i++) {
        double d_ppl = 100.0 * (exp((double)results[i].best_val_loss) - ppl_base) / ppl_base;
        printf("  vs %-10s | %-32s: %+.4f nats (%+.3f bpb, %+.1f%% ppl)\n",
               (run_kan || run_muon) ? "AdamW" : "Llama-3",
               results[i].name,
               results[i].best_val_loss - results[0].best_val_loss,
               (results[i].best_val_loss - results[0].best_val_loss) / logf(2.0f),
               d_ppl);
    }

    if (run_kan) {
        /* Benchmark INT8 decode speed for GR-KAN and ChebyKAN vs ReLU^2! */
        hydra_model_quantize_experts_int8(hm);
        hydra_model_quantize_experts_int8(hk_gr);
        hydra_model_quantize_experts_int8(hk_ch);
        HydraModel *kmodels[3] = { hm, hk_gr, hk_ch };
        const char *knames[3]  = { "HYDRA-ReLU^2 (INT8)", "HYDRA-GR-KAN Pade (INT8)", "HYDRA-ChebyKAN deg-3 (INT8)" };
        float logits[256];
        printf("\n=== KAN vs ReLU^2 Single-Core CPU INT8 Decode (T=256) ===\n");
        for (int k = 0; k < 3; k++) {
            HydraDecodeState *st = hydra_decode_state_create(kmodels[k]);
            double t0 = now_sec();
            for (int t = 0; t < 256; t++) hydra_decode_step(kmodels[k], st, (uint8_t)(32 + (t % 90)), t, HYDRA_QUANT_INT8, logits);
            double us = ((now_sec() - t0) * 1e6) / 256.0;
            printf("  %-30s | %5.1f us/tok (%5.0f tok/s) | L2 Bank: %.2f MB\n",
                   knames[k], us, 1e6 / us, (double)kmodels[k]->q8->total_bytes / (1024.0 * 1024.0));
            hydra_decode_state_free(st);
        }
    } else {
        bench_decode_scaling(lm, hm);
    }

    if (run_hybrid) {
        /* Benchmark HYDRA-Hybrid 3:1 decode scaling + FP32 / INT8 / INT4-Mixed / INT4-Pure parity! */
        hydra_model_quantize_experts_int8(hh);
        hydra_model_quantize_experts_int4(hh);
        float logits[256], ref_logits[256 * 256];
        int ctx_lens[3] = { 256, 1024, 2048 };
        printf("\n=== HYDRA-Hybrid 3:1 Decode Scaling (4x smaller KV-cache than Llama-3!) ===\n");
        for (int ci = 0; ci < 3; ci++) {
            int C = ctx_lens[ci];
            int pre = C - 128;
            HydraDecodeState *st = hydra_decode_state_create_ctx(hh, C);
            for (int t = 0; t < pre; t++) hydra_decode_step(hh, st, (uint8_t)(32 + (t % 90)), t, HYDRA_QUANT_MIXED_4_8, logits);
            double t0 = now_sec();
            for (int t = pre; t < C; t++) hydra_decode_step(hh, st, (uint8_t)(32 + (t % 90)), t, HYDRA_QUANT_MIXED_4_8, logits);
            double us = ((now_sec() - t0) * 1e6) / 128.0;
            printf("  HYDRA-Hybrid 3:1 (INT4/8 Mixed) @ T=%-4d | %5.1f us/tok (%5.0f tok/s) | State: %6.1f KB\n",
                   C, us, 1e6 / us, (double)st->total_bytes / 1024.0);
            hydra_decode_state_free(st);
        }

        /* Head-to-head quantization parity on trained HYDRA-Hybrid 3:1 weights! */
        HydraDecodeState *st_ref = hydra_decode_state_create_ctx(hh, 256);
        for (int t = 0; t < 256; t++) {
            hydra_decode_step(hh, st_ref, data[train_len + t], t, HYDRA_QUANT_FP32, ref_logits + (size_t)t * 256);
        }
        hydra_decode_state_free(st_ref);

        const int qmodes[4] = { HYDRA_QUANT_FP32, HYDRA_QUANT_INT8, HYDRA_QUANT_MIXED_4_8, HYDRA_QUANT_INT4 };
        const char *qnames[4] = { "FP32 Experts       ", "INT8 Experts       ", "INT4+INT8 Mixed    ", "INT4 Group-32 Pure " };
        size_t fp32_b = (size_t)hh->cfg.n_layers * hh->cfg.n_experts * 2 * hh->cfg.d_model * hh->cfg.exp_h * sizeof(float);
        size_t mixed_b = (hh->q4->total_bytes * 3 + hh->q8->total_bytes) / 4;
        size_t qbytes[4] = { fp32_b, hh->q8->total_bytes, mixed_b, hh->q4->total_bytes };

        printf("\n=== Trained HYDRA-Hybrid 3:1 L2-Expert Quantization Parity (256 unseen tokens) ===\n");
        printf("  Mode                | L2 Bank (Ratio) | Latency (Tok/s)      | MeanDiff | Top-1 Parity\n");
        printf("  --------------------+-----------------+----------------------+----------+-------------\n");
        HydraDecodeState *stq = hydra_decode_state_create_ctx(hh, 256);
        for (int qi = 0; qi < 4; qi++) {
            hydra_decode_state_reset(stq);
            double sdiff = 0.0;
            int top1 = 0;
            double t0 = now_sec();
            for (int t = 0; t < 256; t++) {
                hydra_decode_step(hh, stq, data[train_len + t], t, qmodes[qi], logits);
                const float *rl = ref_logits + (size_t)t * 256;
                int br = 0, bc = 0;
                for (int v = 0; v < 256; v++) {
                    sdiff += fabsf(rl[v] - logits[v]);
                    if (rl[v] > rl[br]) br = v;
                    if (logits[v] > logits[bc]) bc = v;
                }
                if (br == bc) top1++;
            }
            double us = ((now_sec() - t0) * 1e6) / 256.0;
            printf("  %s | %4.2f MB (%4.2fx) | %5.1f us (%5.0f t/s) |  %.4f  | %3d/256 (%5.1f%%)\n",
                   qnames[qi], (double)qbytes[qi] / (1024.0 * 1024.0), (double)fp32_b / (double)qbytes[qi],
                   us, 1e6 / us, sdiff / (256.0 * 256.0), top1, 100.0 * top1 / 256.0);
        }
        hydra_decode_state_free(stq);
    }

    if (run_looped) {
        /* Report O(1) decode speed & state for the looped models too! */
        hydra_model_quantize_experts_int8(hl_half);
        hydra_model_quantize_experts_int8(hl_ink);
        HydraModel *lmodels[2] = { hl_half, hl_ink };
        const char *lnames[2]  = { "HYDRA-Looped-2.3M (INT8, 4eff)", "HYDRA-Inkling-4.4M (INT8, 8eff)" };
        float logits[256];
        printf("\n=== Looped HYDRA-UMA v2 O(1) Decode (T=2048, constant state even across loops!) ===\n");
        for (int k = 0; k < 2; k++) {
            HydraDecodeState *st = hydra_decode_state_create(lmodels[k]);
            double st_kb = (double)st->total_bytes / 1024.0;
            for (int t = 0; t < 1920; t++) hydra_decode_step(lmodels[k], st, (uint8_t)(32 + (t % 90)), t, HYDRA_QUANT_INT8, logits);
            double t0 = now_sec();
            for (int t = 1920; t < 2048; t++) hydra_decode_step(lmodels[k], st, (uint8_t)(32 + (t % 90)), t, HYDRA_QUANT_INT8, logits);
            double us = ((now_sec() - t0) * 1e6) / 128.0;
            printf("  %-34s | %5.1f us/tok (%5.0f tok/s) | O(1) State: %.0f KB (vs 16-32 MB KV-cache!)\n",
                   lnames[k], us, 1e6 / us, st_kb);
            hydra_decode_state_free(st);
        }
    }

    free(data);
    llama_model_free(lm);
    hydra_model_free(hm);
    hydra_model_free(hh);
    hydra_model_free(hk_gr);
    hydra_model_free(hk_ch);
    hydra_model_free(hl_half);
    hydra_model_free(hl_ink);
    return 0;
}
