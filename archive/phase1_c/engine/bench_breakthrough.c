/*
 * bench_breakthrough.c — Mathematical Breakthrough Suite for HYDRA-Omega v3
 *
 *   Primitive 1: Full-Sphere Householder Padé-Delta (gla_delta=3, beta in (0,2), k_hat in S^(HD-1))
 *                -> Cartan-Dieudonné access to O(d) (negative eigenvalues, state-tracking!)
 *   Primitive 2: Context-Controlled Dynamic-Pole Padé (HYDRA_KAN_DYN_PADE, 6 diagonals, 0 dense mats)
 *                -> Divisive rational normalization / dynamic resonance filter
 *   Primitive 3: Implicit Padé (1,1) Depth Integrator (implicit_pade_res=1)
 *                -> Continued-fraction depth contraction bounding activation norm across K ticks
 *
 *   --self-test : Verify all 3 new primitives (Causality, Prefill==Decode, 21-probe GradCheck)
 *   --state     : State-Tracking (Parity Z_2 & Nested Bracket Depth Dyck-2, train L<=60, eval L=32..512)
 *   --lang      : Real Data Showdown (enwik8 10 MB + Rust+C code + Deep-Loop K=1..8 + D=512 v3 check)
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

static inline int has_pade_kan(int km) {
    return (km == HYDRA_KAN_GR_PADE) || (km == HYDRA_KAN_FWHT_PADE) ||
           (km == HYDRA_KAN_FWHT2_PADE) || (km == HYDRA_KAN_SOLR_PADE) ||
           (km == HYDRA_KAN_DYN_PADE);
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
    if (!c.no_pos_emb) adamw_range(m->w, grad_sum, m1, m2, m->off_pos_emb, (size_t)c.seq_len * D, lr, wd, clip, inv_bc1, inv_bc2);
    if (c.n_loops > 1) adamw_range(m->w, grad_sum, m1, m2, m->off_loop_gates, (size_t)(c.n_loops - 1) * D, lr, wd, clip, inv_bc1, inv_bc2);
    adamw_range(m->w, grad_sum, m1, m2, m->off_lnf,  (size_t)D,                lr, wd, clip, inv_bc1, inv_bc2);
    adamw_range(m->w, grad_sum, m1, m2, m->off_head, (size_t)c.vocab_size * D, lr, wd, clip, inv_bc1, inv_bc2);

    dispatch_apply((size_t)c.n_layers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t l) {
        size_t base = m->off_layers + l * ly.total;
        adamw_range(m->w, grad_sum, m1, m2, base + ly.ln1,    (size_t)D,                lr, wd, clip, inv_bc1, inv_bc2);
        adamw_range(m->w, grad_sum, m1, m2, base + ly.conv,   (size_t)HYDRA_N_TAPS * D, lr, wd, clip, inv_bc1, inv_bc2);
        adamw_range(m->w, grad_sum, m1, m2, base + ly.decay,  (size_t)c.n_heads,        lr, wd, clip, inv_bc1, inv_bc2);
        if (c.gla_kan) adamw_range(m->w, grad_sum, m1, m2, base + ly.gla_kan, (size_t)c.n_heads * HYDRA_PADE_COEFFS, lr, wd, clip, inv_bc1, inv_bc2);
        if (c.gla_delta) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.w_beta, (size_t)c.n_heads * D, lr, wd, clip, inv_bc1, inv_bc2);
            adamw_range(m->w, grad_sum, m1, m2, base + ly.b_beta, (size_t)c.n_heads,     lr, wd, clip, inv_bc1, inv_bc2);
        }
        adamw_range(m->w, grad_sum, m1, m2, base + ly.ln2,    (size_t)D,                lr, wd, clip, inv_bc1, inv_bc2);
        adamw_range(m->w, grad_sum, m1, m2, base + ly.router, (size_t)E * D,            lr, wd, clip, inv_bc1, inv_bc2);
        if (has_pade_kan(c.kan_mode)) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.kan, (size_t)E * HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS, lr, wd, clip, inv_bc1, inv_bc2);
        }
        if (c.kan_mode == HYDRA_KAN_FWHT_PADE || c.kan_mode == HYDRA_KAN_FWHT_RELU2) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.ew1, (size_t)E * 3 * D, lr, wd, clip, inv_bc1, inv_bc2);
        } else if (c.kan_mode == HYDRA_KAN_FWHT2_PADE) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.ew1, (size_t)E * 5 * D, lr, wd, clip, inv_bc1, inv_bc2);
        } else if (c.kan_mode == HYDRA_KAN_DYN_PADE) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.ew1, (size_t)E * 6 * D, lr, wd, clip, inv_bc1, inv_bc2);
        } else if (c.kan_mode == HYDRA_KAN_SOLR_PADE) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.fwht_d, (size_t)E * 3 * D, lr, wd, clip, inv_bc1, inv_bc2);
        }
        if (c.implicit_pade_res) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.imp_res, (size_t)D, lr, wd, clip, inv_bc1, inv_bc2);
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
        if (c.kan_mode == HYDRA_KAN_GR_PADE || c.kan_mode == HYDRA_KAN_NONE || c.kan_mode == HYDRA_KAN_SOLR_PADE) {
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

/* =========================================================================
 * SELF-TESTS FOR ALL 3 NEW PRIMITIVES
 * ========================================================================= */
static int run_self_tests(void) {
    printf("================================================================================\n");
    printf("  HYDRA-OMEGA v3 SELF-TESTS (Householder Sphere + Dynamic-Pole + Implicit Padé)\n");
    printf("================================================================================\n");
    int ok = 1;
    /* 1. All 3 combined: Householder Sphere Padé (gla_delta=3) + Dynamic-Pole Padé + Implicit Padé Residual */
    {
        HydraConfig c = hydra_default_config();
        c.seq_len = 64; c.n_layers = 2; c.d_model = 128; c.n_heads = 4; c.n_experts = 8; c.gpu_h = 256;
        c.kan_mode = HYDRA_KAN_DYN_PADE; c.kan_diverse_init = 1;
        c.gla_kan = 1; c.gla_multiscale = 1; c.no_pos_emb = 1;
        c.gla_delta = 3; c.implicit_pade_res = 1;
        HydraModel *m = hydra_model_create(c, 42u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    /* 2. Householder Positive Padé (gla_delta=2) + Looped 1L x K=4 + Implicit Padé Residual */
    {
        HydraConfig c = hydra_looped_config(0, 1, 4, 0);
        c.seq_len = 64; c.d_model = 128; c.n_heads = 4; c.n_experts = 8; c.gpu_h = 256;
        c.kan_mode = HYDRA_KAN_DYN_PADE; c.kan_diverse_init = 1;
        c.gla_kan = 1; c.gla_multiscale = 1; c.no_pos_emb = 1;
        c.gla_delta = 2; c.implicit_pade_res = 1;
        HydraModel *m = hydra_model_create(c, 43u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    /* 3. Householder Sphere SiLU (gla_delta=3, gla_kan=0) */
    {
        HydraConfig c = hydra_default_config();
        c.seq_len = 64; c.n_layers = 2; c.d_model = 128; c.n_heads = 4; c.n_experts = 8; c.gpu_h = 256;
        c.kan_mode = HYDRA_KAN_FWHT2_PADE; c.kan_diverse_init = 1;
        c.gla_kan = 0; c.gla_multiscale = 1; c.no_pos_emb = 1; c.gla_delta = 3;
        HydraModel *m = hydra_model_create(c, 44u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    printf("Self-tests: %s\n\n", ok ? "ALL PASSED" : "FAILED!");
    return ok;
}

/* =========================================================================
 * BENCHMARK 1: STATE-TRACKING (PARITY Z_2 & NESTED BRACKETS DYCK-2 DEPTH)
 * ========================================================================= */
/* Task 0 = Parity (Z_2): stream of '0'/'1' length L, ending with '=' -> '0'/'1' (chance = 50%)
 * Task 1 = Dyck-2 Depth mod 4: valid-ish random bracket stream '(', ')', '[', ']' (clamped depth >=0),
 *          ending with '=' -> '0'..'3' (= depth % 4, chance = 25%) */
static int gen_state_seq(uint8_t *dst, int L, int task, uint32_t *rng) {
    int pos = 0;
    if (task == 0) {
        int par = 0;
        for (int i = 0; i < L; i++) {
            int b = (int)(xorshift32(rng) & 1u);
            par ^= b;
            dst[pos++] = (uint8_t)('0' + b);
        }
        dst[pos++] = '=';
        dst[pos++] = (uint8_t)('0' + par);
    } else {
        int depth = 0;
        for (int i = 0; i < L; i++) {
            int open = (depth == 0) ? 1 : ((depth >= 6) ? 0 : (int)(xorshift32(rng) & 1u));
            int kind = (int)(xorshift32(rng) & 1u);
            if (open) {
                dst[pos++] = kind ? (uint8_t)'(' : (uint8_t)'[';
                depth++;
            } else {
                dst[pos++] = kind ? (uint8_t)')' : (uint8_t)']';
                depth--;
            }
        }
        dst[pos++] = '=';
        dst[pos++] = (uint8_t)('0' + (depth & 3));
    }
    return pos;
}

static float train_state_task(HydraModel *m, int task, int steps, int batch, float peak_lr) {
    const int T = m->cfg.seq_len;
    const size_t P = m->total_params;
    HydraActs **pool = (HydraActs **)malloc((size_t)batch * sizeof(HydraActs *));
    float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
    uint8_t **seqs = (uint8_t **)malloc((size_t)batch * sizeof(uint8_t *));
    float **masks = (float **)malloc((size_t)batch * sizeof(float *));
    for (int b = 0; b < batch; b++) {
        pool[b] = hydra_acts_create(m->cfg);
        gpool[b] = (float *)malloc(P * sizeof(float));
        seqs[b] = (uint8_t *)malloc((size_t)(T + 8));
        masks[b] = (float *)malloc((size_t)T * sizeof(float));
    }
    float *gsum = (float *)malloc(P * sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float)), *m2 = (float *)calloc(P, sizeof(float));
    uint32_t rng = 12345u + (uint32_t)task * 999u;
    float ema = (task == 0) ? 0.693f : 1.386f;

    for (int s = 1; s <= steps; s++) {
        for (int b = 0; b < batch; b++) {
            int L = 2 + (int)(xorshift32(&rng) % (uint32_t)(T - 4));
            int n = gen_state_seq(seqs[b], L, task, &rng);
            memset(masks[b], 0, (size_t)T * sizeof(float));
            masks[b][L] = 1.0f; /* exact answer position right after '=' */
            while (n <= T) seqs[b][n++] = ' ';
        }
        float bloss[32]; float *bp = bloss;
        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(gpool[b], 0, P * sizeof(float));
            bp[b] = hydra_forward_backward_masked(m, pool[b], seqs[b], masks[b], gpool[b], 1.0f / (float)batch);
        });
        memset(gsum, 0, P * sizeof(float));
        float ml = 0.0f;
        for (int b = 0; b < batch; b++) { ml += bloss[b]; for (size_t i = 0; i < P; i++) gsum[i] += gpool[b][i]; }
        ema = (s == 1) ? (ml / batch) : (0.95f * ema + 0.05f * (ml / batch));
        int warm = steps / 10;
        float lr = (s < warm) ? (peak_lr * s / (float)warm) : (peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * (s - warm) / (float)(steps - warm + 1)))));
        hydra_opt_step(m, gsum, m1, m2, lr, 0.01f, s, 1);
    }
    for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); free(seqs[b]); free(masks[b]); }
    free(pool); free(gpool); free(seqs); free(masks); free(gsum); free(m1); free(m2);
    return ema;
}

static float eval_state_len(const HydraModel *m, int task, int L, int n_trials, uint32_t seed) {
    int n_cls = (task == 0) ? 2 : 4;
    int hits[128]; int *hp = hits;
    if (n_trials > 128) n_trials = 128;
    dispatch_apply((size_t)n_trials, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ti) {
        uint32_t rng = seed + (uint32_t)ti * 7919u;
        uint8_t *buf = (uint8_t *)malloc((size_t)(L + 8));
        gen_state_seq(buf, L, task, &rng);
        HydraDecodeState *st = hydra_decode_state_create_ctx(m, L + 16);
        float logits[256];
        for (int i = 0; i <= L; i++) hydra_decode_step(m, st, buf[i], i, HYDRA_QUANT_FP32, logits);
        int best = '0'; float bv = -1e30f;
        for (int c = 0; c < n_cls; c++) {
            int ch = '0' + c;
            if (logits[ch] > bv) { bv = logits[ch]; best = ch; }
        }
        hp[ti] = (best == (int)buf[L + 1]) ? 1 : 0;
        hydra_decode_state_free(st);
        free(buf);
    });
    int ok = 0;
    for (int i = 0; i < n_trials; i++) ok += hits[i];
    return 100.0f * (float)ok / (float)n_trials;
}

static float measure_neg_eig_frac(const HydraModel *m, int task) {
    if (m->cfg.gla_delta < 2) return 0.0f;
    HydraActs *a = hydra_acts_create(m->cfg);
    uint8_t seq[80]; uint32_t rng = 777u;
    gen_state_seq(seq, m->cfg.seq_len - 2, task, &rng);
    hydra_forward_backward(m, a, seq, NULL, 0.0f);
    int NE = hydra_effective_layers(m->cfg), H = m->cfg.n_heads, T = m->cfg.seq_len;
    size_t tot = (size_t)NE * H * T, neg = 0;
    for (size_t i = 0; i < tot; i++) if (a->D_hist[i] > 1.0f) neg++;
    hydra_acts_free(a);
    return 100.0f * (float)neg / (float)tot;
}

static void run_state_benchmark(void) {
    const char *tnames[2] = { "PARITY (Z_2 XOR, chance=50%)", "NESTED BRACKETS (Dyck-2 Depth mod 4, chance=25%)" };
    const int lens[] = { 32, 64, 128, 256, 512 };
    struct { const char *name; int delta; int gla_kan; } runs[] = {
        { "1. Additive + Padé (eig > 0)",       0, 1 },
        { "2. Delta beta in (0,1) + Padé",      1, 1 },
        { "3. Householder (0,2) Pos-Padé",      2, 1 },
        { "4. Householder (0,2) Sphere-Padé!",  3, 1 },
        { "5. Householder (0,2) Sphere-SiLU",   3, 0 }
    };
    for (int task = 0; task < 2; task++) {
        printf("================================================================================\n");
        printf("  BENCHMARK 1.%d: STATE-TRACKING — %s\n", task + 1, tnames[task]);
        printf("  Train strictly L in [2..60] (1200 steps @ T=64, 2L D=128). Zero-shot -> L=512!\n");
        printf("================================================================================\n");
        printf("  %-34s | %5s | %6s | %6s | %6s | %6s | %6s | %6s\n",
               "Memory Mechanism (O(1) RAM)", "Loss", "b>1%", "L=32", "L=64", "L=128", "L=256", "L=512");
        printf("  -----------------------------------+-------+--------+--------+--------+--------+--------+-------\n");
        for (int i = 0; i < 5; i++) {
            HydraConfig c = hydra_default_config();
            c.seq_len = 64; c.n_layers = 2; c.d_model = 128; c.n_heads = 4; c.n_experts = 16; c.gpu_h = 256;
            c.kan_mode = HYDRA_KAN_FWHT2_PADE; c.kan_diverse_init = 1;
            c.gla_multiscale = 1; c.no_pos_emb = 1;
            c.gla_delta = runs[i].delta; c.gla_kan = runs[i].gla_kan;
            HydraModel *m = hydra_model_create(c, 42u);
            float fl = train_state_task(m, task, 1200, 16, 4e-3f);
            float neg_p = measure_neg_eig_frac(m, task);
            float acc[5];
            for (int li = 0; li < 5; li++) acc[li] = eval_state_len(m, task, lens[li], 80, 90000u + (uint32_t)li * 101u);
            printf("  %-34s | %5.3f | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%%\n",
                   runs[i].name, fl, neg_p, acc[0], acc[1], acc[2], acc[3], acc[4]);
            hydra_model_free(m);
        }
        printf("\n");
    }
}

/* =========================================================================
 * BENCHMARK 2: REAL DATA (enwik8 10 MB + Rust+C Code + Deep-Loop + D=512)
 * ========================================================================= */
static float train_eval_lang(
    HydraModel *m, const uint8_t *tr, size_t tr_len, const uint8_t *va, size_t va_len,
    int steps, int batch, float peak_lr, int use_muon, double *out_tps, float *out_rms
) {
    const int T = m->cfg.seq_len;
    const size_t P = m->total_params;
    HydraActs **pool = (HydraActs **)malloc((size_t)batch * sizeof(HydraActs *));
    float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
    for (int b = 0; b < batch; b++) { pool[b] = hydra_acts_create(m->cfg); gpool[b] = (float *)malloc(P * sizeof(float)); }
    float *gsum = (float *)malloc(P * sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float)), *m2 = (float *)calloc(P, sizeof(float));
    uint32_t rng = 2026u;
    size_t max_off = tr_len - (size_t)(T + 1);
    double t0 = now_sec();
    for (int s = 1; s <= steps; s++) {
        size_t offs[16]; for (int b = 0; b < batch; b++) offs[b] = (size_t)xorshift32(&rng) % max_off;
        size_t *op = offs;
        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(gpool[b], 0, P * sizeof(float));
            hydra_forward_backward(m, pool[b], tr + op[b], gpool[b], 1.0f / (float)batch);
        });
        memset(gsum, 0, P * sizeof(float));
        for (int b = 0; b < batch; b++) for (size_t j = 0; j < P; j++) gsum[j] += gpool[b][j];
        int warm = steps / 10;
        float lr = (s < warm) ? (peak_lr * s / (float)warm) : (peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * (s - warm) / (float)(steps - warm + 1)))));
        hydra_opt_step(m, gsum, m1, m2, lr, 0.01f, s, use_muon);
    }
    if (out_tps) *out_tps = (double)steps * batch * T / (now_sec() - t0);
    float losses[24]; float *lp = losses;
    size_t vmax = va_len - (size_t)(T + 1);
    dispatch_apply(24, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
        HydraActs *a = hydra_acts_create(m->cfg);
        lp[w] = hydra_forward_backward(m, a, va + (w * vmax) / 23, NULL, 0.0f);
        hydra_acts_free(a);
    });
    if (out_rms) {
        HydraActs *a = hydra_acts_create(m->cfg);
        hydra_forward_backward(m, a, va, NULL, 0.0f);
        int NE = hydra_effective_layers(m->cfg);
        const float *xf = a->x_in + (size_t)NE * T * m->cfg.d_model;
        double ss = 0.0; size_t N = (size_t)T * m->cfg.d_model;
        for (size_t i = 0; i < N; i++) ss += (double)xf[i] * xf[i];
        *out_rms = (float)sqrt(ss / (double)N);
        hydra_acts_free(a);
    }
    double vs = 0.0; for (int w = 0; w < 24; w++) vs += losses[w];
    for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); }
    free(pool); free(gpool); free(gsum); free(m1); free(m2);
    return (float)(vs / 24.0);
}

static void run_lang_benchmark(int include_d512) {
    size_t wiki_len = 0, code_len = 0;
    uint8_t *wiki = load_file_cap("data/enwik8", 10 * 1024 * 1024, &wiki_len);
    uint8_t *code = load_file_cap("data/big_code_corpus.txt", 0, &code_len);
    if (!wiki) { printf("[ERR] data/enwik8 not found.\n"); return; }

    size_t w_sp = (wiki_len * 9) / 10;
    const uint8_t *w_tr = wiki, *w_va = wiki + w_sp;
    size_t c_sp = code ? (code_len * 9) / 10 : 0;

    printf("================================================================================\n");
    printf("  BENCHMARK 2A: HYDRA-OMEGA v2 -> v3 ABLATIONS (D=256, 4L, 600 steps, Muon)\n");
    printf("================================================================================\n");
    printf("  %-36s | %6s | %15s | %15s | %6s\n",
           "Configuration", "Params", "enwik8 (ppl)", "Rust+C (ppl)", "tok/s");
    printf("  -------------------------------------+--------+-----------------+-----------------+-------\n");

    struct { const char *name; int km; int delta; int gla_kan; int imp; } cfgs[] = {
        { "1. HYDRA-Omega v2 (FWHT2+Delta1)",    HYDRA_KAN_FWHT2_PADE, 1, 1, 0 },
        { "2. + Householder Sphere-Padé (d=3)",  HYDRA_KAN_FWHT2_PADE, 3, 1, 0 },
        { "3. + Dynamic-Pole Padé (kan=7)",      HYDRA_KAN_DYN_PADE,   3, 1, 0 },
        { "4. + Implicit Padé Res (Omega v3!)",  HYDRA_KAN_DYN_PADE,   3, 1, 1 },
        { "5. Ablation: Sphere-SiLU (gla_kan=0)",HYDRA_KAN_DYN_PADE,   3, 0, 1 }
    };
    for (int i = 0; i < 5; i++) {
        HydraConfig c = hydra_default_config();
        c.kan_mode = cfgs[i].km; c.kan_diverse_init = 1;
        c.gla_multiscale = 1; c.no_pos_emb = 1;
        c.gla_delta = cfgs[i].delta; c.gla_kan = cfgs[i].gla_kan;
        c.implicit_pade_res = cfgs[i].imp;

        HydraModel *mw = hydra_model_create(c, 42u);
        double tps = 0.0;
        float w_vl = train_eval_lang(mw, w_tr, w_sp, w_va, wiki_len - w_sp, 600, 8, 3e-3f, 1, &tps, NULL);
        double p_m = (double)mw->total_params / 1e6;
        hydra_model_free(mw);

        float c_vl = 0.0f;
        if (code) {
            HydraModel *mc = hydra_model_create(c, 42u);
            c_vl = train_eval_lang(mc, code, c_sp, code + c_sp, code_len - c_sp, 500, 8, 3e-3f, 1, NULL, NULL);
            hydra_model_free(mc);
        }
        printf("  %-36s | %5.2fM | %6.4f (%5.2f) | %6.4f (%5.2f) | %5.1fk\n",
               cfgs[i].name, p_m, w_vl, expf(w_vl), c_vl, expf(c_vl), tps / 1e3);
    }

    printf("\n================================================================================\n");
    printf("  BENCHMARK 2B: IMPLICIT PADE (1,1) DEPTH INTEGRATOR IN DEEP LOOPS (1L x K=8)\n");
    printf("================================================================================\n");
    printf("  %-36s | %6s | %7s | %6s | %7s | %6s\n",
           "Deep-Loop Config (enwik8 600st)", "Params", "ValLoss", "ppl", "FinalRMS", "tok/s");
    printf("  -------------------------------------+--------+---------+--------+----------+-------\n");
    struct { const char *name; int loops; int imp; int muon; } lcfgs[] = {
        { "1L x K=8 Explicit Res (AdamW)",    8, 0, 0 },
        { "1L x K=8 Implicit Padé (AdamW!)",  8, 1, 0 },
        { "1L x K=4 Implicit Padé (Muon)",    4, 1, 1 },
        { "1L x K=8 Implicit Padé (Muon!)",   8, 1, 1 }
    };
    for (int i = 0; i < 4; i++) {
        HydraConfig c = hydra_looped_config(0, 1, lcfgs[i].loops, 0);
        c.kan_mode = HYDRA_KAN_DYN_PADE; c.kan_diverse_init = 1;
        c.gla_multiscale = 1; c.no_pos_emb = 1;
        c.gla_delta = 3; c.gla_kan = 1;
        c.implicit_pade_res = lcfgs[i].imp;
        HydraModel *m = hydra_model_create(c, 42u);
        double tps = 0.0; float rms = 0.0f;
        float vl = train_eval_lang(m, w_tr, w_sp, w_va, wiki_len - w_sp, 600, 8, 3e-3f, lcfgs[i].muon, &tps, &rms);
        printf("  %-36s | %5.2fM | %7.4f | %6.2f | %8.2f | %5.1fk\n",
               lcfgs[i].name, (double)m->total_params / 1e6, vl, expf(vl), rms, tps / 1e3);
        hydra_model_free(m);
    }

    if (include_d512) {
        printf("\n================================================================================\n");
        printf("  BENCHMARK 2C: SCALE CHECK AT D=512 (HYDRA-Omega v3 vs v2 1.6606 & Dense 1.6647)\n");
        printf("================================================================================\n");
        HydraConfig c = hydra_default_config();
        c.n_layers = 4; c.d_model = 512; c.n_heads = 16; c.n_experts = 16; c.gpu_h = 1024;
        c.kan_mode = HYDRA_KAN_DYN_PADE; c.kan_diverse_init = 1;
        c.gla_multiscale = 1; c.no_pos_emb = 1;
        c.gla_delta = 3; c.gla_kan = 1; c.implicit_pade_res = 1;
        HydraModel *m = hydra_model_create(c, 42u);
        double tps = 0.0; float rms = 0.0f;
        float vl = train_eval_lang(m, w_tr, w_sp, w_va, wiki_len - w_sp, 600, 8, 3e-3f, 1, &tps, &rms);
        printf("  D=512 HYDRA-Omega v3 (9.07M, 774KB exp): ValLoss=%.4f (bpb=%.3f, ppl=%.2f) | %.1fk tok/s | RMS=%.2f\n",
               vl, vl / logf(2.0f), expf(vl), tps / 1e3, rms);
        hydra_model_free(m);
    }
    printf("\n");
    free(wiki);
    if (code) free(code);
}

static void run_best_check(void) {
    size_t wiki_len = 0, code_len = 0;
    uint8_t *wiki = load_file_cap("data/enwik8", 10 * 1024 * 1024, &wiki_len);
    uint8_t *code = load_file_cap("data/big_code_corpus.txt", 0, &code_len);
    if (!wiki) return;
    size_t w_sp = (wiki_len * 9) / 10, c_sp = code ? (code_len * 9) / 10 : 0;

    printf("================================================================================\n");
    printf("  CLEAN WINNER CHECK: Butterfly-2 + Pos-Padé + Householder(d=2) + Implicit Padé\n");
    printf("================================================================================\n");
    printf("  %-38s | %6s | %15s | %15s\n", "Config (D=256, 4L, 600st Muon)", "Params", "enwik8 (ppl)", "Rust+C (ppl)");
    printf("  ---------------------------------------+--------+-----------------+-----------------\n");
    struct { const char *name; int delta; int imp; } cfgs[] = {
        { "A. Omega v2 + Implicit Padé (d=1,i=1)", 1, 1 },
        { "B. Omega v2 + Householder2  (d=2,i=0)", 2, 0 },
        { "C. Omega v2 + HH2 + ImpPadé (d=2,i=1)", 2, 1 }
    };
    for (int i = 0; i < 3; i++) {
        HydraConfig c = hydra_default_config();
        c.kan_mode = HYDRA_KAN_FWHT2_PADE; c.kan_diverse_init = 1;
        c.gla_multiscale = 1; c.no_pos_emb = 1; c.gla_kan = 1;
        c.gla_delta = cfgs[i].delta; c.implicit_pade_res = cfgs[i].imp;
        HydraModel *mw = hydra_model_create(c, 42u);
        float w_vl = train_eval_lang(mw, wiki, w_sp, wiki + w_sp, wiki_len - w_sp, 600, 8, 3e-3f, 1, NULL, NULL);
        double pm = (double)mw->total_params / 1e6;
        hydra_model_free(mw);
        float c_vl = 0.0f;
        if (code) {
            HydraModel *mc = hydra_model_create(c, 42u);
            c_vl = train_eval_lang(mc, code, c_sp, code + c_sp, code_len - c_sp, 500, 8, 3e-3f, 1, NULL, NULL);
            hydra_model_free(mc);
        }
        printf("  %-38s | %5.2fM | %6.4f (%5.2f) | %6.4f (%5.2f)\n",
               cfgs[i].name, pm, w_vl, expf(w_vl), c_vl, expf(c_vl));
    }
    /* Check D=512 on C (Butterfly-2 + Householder Pos-Padé + Implicit Padé) */
    {
        HydraConfig c = hydra_default_config();
        c.n_layers = 4; c.d_model = 512; c.n_heads = 16; c.n_experts = 16; c.gpu_h = 1024;
        c.kan_mode = HYDRA_KAN_FWHT2_PADE; c.kan_diverse_init = 1;
        c.gla_multiscale = 1; c.no_pos_emb = 1; c.gla_kan = 1;
        c.gla_delta = 2; c.implicit_pade_res = 1;
        HydraModel *m = hydra_model_create(c, 42u);
        double tps = 0.0; float rms = 0.0f;
        float vl = train_eval_lang(m, wiki, w_sp, wiki + w_sp, wiki_len - w_sp, 600, 8, 3e-3f, 1, &tps, &rms);
        printf("  D=512 Butterfly-2 + HH2 + ImpPadé (%.2fM, 646KB exp): ValLoss=%.4f (bpb=%.3f, ppl=%.2f) | %.1fk tok/s | RMS=%.2f\n\n",
               (double)m->total_params / 1e6, vl, vl / logf(2.0f), expf(vl), tps / 1e3, rms);
        hydra_model_free(m);
    }
    free(wiki);
    if (code) free(code);
}

int main(int argc, char **argv) {
    int do_st = 0, do_s = 0, do_l = 0, do_512 = 0, do_best = 0;
    if (argc <= 1) { do_st = do_s = do_l = do_512 = 1; }
    else {
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--all") == 0)            { do_st = do_s = do_l = do_512 = 1; }
            else if (strcmp(argv[i], "--self-test") == 0) do_st = 1;
            else if (strcmp(argv[i], "--state") == 0)     do_s = 1;
            else if (strcmp(argv[i], "--lang") == 0)      do_l = 1;
            else if (strcmp(argv[i], "--d512") == 0)      { do_l = 1; do_512 = 1; }
            else if (strcmp(argv[i], "--best") == 0)      do_best = 1;
        }
    }
    if (do_st && !run_self_tests()) return 1;
    if (do_s)    run_state_benchmark();
    if (do_l)    run_lang_benchmark(do_512);
    if (do_best) run_best_check();
    return 0;
}
