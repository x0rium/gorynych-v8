/*
 * bench_solr.c — Closing the +0.03 nat FWHT Gap:
 *   Butterfly-2 (2-Stage FWHT, 0 dense matrices) vs SOLR-Padé (FWHT + Rank-r Low-Rank Spike)
 *   vs Dense GR-KAN at D=256 and D=512 on 10 MB enwik8 (ALL Muon, strictly controlled).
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
           (km == HYDRA_KAN_FWHT2_PADE) || (km == HYDRA_KAN_SOLR_PADE);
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
    if (!c.no_pos_emb) adamw_range(m->w, grad_sum, m1, m2, m->off_pos_emb, (size_t)c.seq_len * D, lr, wd, clip, inv_bc1, inv_bc2);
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
        } else if (c.kan_mode == HYDRA_KAN_SOLR_PADE) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.fwht_d, (size_t)E * 3 * D, lr, wd, clip, inv_bc1, inv_bc2);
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
        /* Dense experts AND SOLR Low-Rank U_e[r, D], V_e[D, r] both get exact Muon orthogonalization! */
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

static int run_self_tests(void) {
    printf("===============================================================================\n");
    printf("  SELF-TESTS: Butterfly-2 (FWHT2) & SOLR-Padé (FWHT + Rank-8 + Delta-Rule)\n");
    printf("===============================================================================\n");
    int ok = 1;
    {
        HydraConfig c = hydra_default_config();
        c.seq_len = 64; c.n_layers = 2; c.d_model = 128; c.n_heads = 4; c.n_experts = 8; c.gpu_h = 256;
        c.kan_mode = HYDRA_KAN_FWHT2_PADE; c.kan_diverse_init = 1;
        c.gla_kan = 1; c.gla_multiscale = 1; c.no_pos_emb = 1;
        HydraModel *m = hydra_model_create(c, 42u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    {
        HydraConfig c = hydra_default_config();
        c.seq_len = 64; c.n_layers = 2; c.d_model = 128; c.n_heads = 4; c.n_experts = 8; c.exp_h = 8; c.gpu_h = 256;
        c.kan_mode = HYDRA_KAN_SOLR_PADE; c.kan_diverse_init = 1;
        c.gla_kan = 1; c.gla_multiscale = 1; c.no_pos_emb = 1; c.gla_delta = 1;
        HydraModel *m = hydra_model_create(c, 43u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    printf("Self-tests: %s\n\n", ok ? "ALL PASSED" : "FAILED!");
    return ok;
}

static double bench_decode(const HydraModel *m, int n_tok) {
    HydraDecodeState *st = hydra_decode_state_create(m);
    float logits[256];
    double t0 = now_sec();
    for (int i = 0; i < n_tok; i++) hydra_decode_step(m, st, (uint8_t)('a' + (i % 26)), i, HYDRA_QUANT_FP32, logits);
    double dt = now_sec() - t0;
    hydra_decode_state_free(st);
    return (double)n_tok / dt;
}

static size_t expert_param_count(HydraConfig c) {
    size_t per_e = 0;
    if (c.kan_mode == HYDRA_KAN_FWHT_PADE)       per_e = 3 * (size_t)c.d_model + HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
    else if (c.kan_mode == HYDRA_KAN_FWHT2_PADE) per_e = 5 * (size_t)c.d_model + HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
    else if (c.kan_mode == HYDRA_KAN_SOLR_PADE)  per_e = (3 + 2 * (size_t)c.exp_h) * (size_t)c.d_model + HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
    else                                         per_e = 2 * (size_t)c.exp_h * (size_t)c.d_model + HYDRA_KAN_GROUPS * HYDRA_PADE_COEFFS;
    return (size_t)c.n_layers * (size_t)c.n_experts * per_e;
}

static void run_bench_scale(const uint8_t *tr, size_t tr_len, const uint8_t *va, size_t va_len, int D, int H, int dense_eh, int GH) {
    printf("  --- Scale D=%d (4L, H=%d, E=16, GH=%d, 600 steps x batch=8 on 10 MB enwik8, Muon) ---\n", D, H, GH);
    printf("  %-34s | %6s | %8s | %6s | %7s | %6s | %8s | %7s | %7s\n",
           "Expert Geometry + Memory", "Params", "ExpBytes", "Comp", "ValLoss", "ppl", "Gap vs D", "Tr tok/s", "Dec tok/s");
    printf("  -----------------------------------+--------+----------+--------+---------+--------+----------+---------+---------\n");

    struct { const char *name; int km; int eh; int delta; } runs[] = {
        { "1. Dense GR-KAN (Additive)",     HYDRA_KAN_GR_PADE,    dense_eh, 0 },
        { "2. 1-Stage FWHT + Padé (Add)",   HYDRA_KAN_FWHT_PADE,  dense_eh, 0 },
        { "3. 2-Stage Butterfly FWHT2",     HYDRA_KAN_FWHT2_PADE, dense_eh, 0 },
        { "4. SOLR-Padé (FWHT + Rank-4)",   HYDRA_KAN_SOLR_PADE,         4, 0 },
        { "5. SOLR-Padé (FWHT + Rank-8)",   HYDRA_KAN_SOLR_PADE,         8, 0 },
        { "6. SOLR-8 + Delta-Rule",         HYDRA_KAN_SOLR_PADE,         8, 1 },
        { "7. Butterfly-2 + Delta (Omega2)",HYDRA_KAN_FWHT2_PADE, dense_eh, 1 }
    };
    int n_r = (int)(sizeof(runs) / sizeof(runs[0]));
    float dense_vl = 0.0f;
    size_t dense_exp = 0;

    for (int i = 0; i < n_r; i++) {
        HydraConfig c = hydra_default_config();
        c.n_layers = 4; c.d_model = D; c.n_heads = H;
        c.n_experts = 16; c.exp_h = runs[i].eh; c.gpu_h = GH;
        c.kan_mode = runs[i].km; c.kan_diverse_init = 1;
        c.gla_kan = 1; c.gla_multiscale = 1; c.no_pos_emb = 1;
        c.gla_delta = runs[i].delta;

        HydraModel *m = hydra_model_create(c, 42u);
        size_t ep = expert_param_count(c);
        if (i == 0) dense_exp = ep;
        double ekb = (double)ep * 4.0 / 1024.0;
        char eb[32];
        if (ekb >= 1024.0) snprintf(eb, sizeof(eb), "%5.2f MB", ekb / 1024.0);
        else               snprintf(eb, sizeof(eb), "%5.1f KB", ekb);

        const int T = c.seq_len, batch = 8, steps = 600;
        const size_t P = m->total_params;
        HydraActs **pool = (HydraActs **)malloc((size_t)batch * sizeof(HydraActs *));
        float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
        for (int b = 0; b < batch; b++) { pool[b] = hydra_acts_create(c); gpool[b] = (float *)malloc(P * sizeof(float)); }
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
            float lr = (s < 60) ? (3e-3f * s / 60.0f) : (3e-3f * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * (s - 60) / 540.0f))));
            hydra_muon_step(m, gsum, m1, m2, lr, 0.01f, s);
        }
        double tr_tps = (double)steps * batch * T / (now_sec() - t0);

        float losses[24]; float *lp = losses;
        size_t vmax = va_len - (size_t)(T + 1);
        dispatch_apply(24, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            HydraActs *a = hydra_acts_create(c);
            lp[w] = hydra_forward_backward(m, a, va + (w * vmax) / 23, NULL, 0.0f);
            hydra_acts_free(a);
        });
        double vs = 0.0; for (int w = 0; w < 24; w++) vs += losses[w];
        float vl = (float)(vs / 24.0);
        if (i == 0) dense_vl = vl;
        double dec_tps = bench_decode(m, 512);

        char gap[32];
        if (i == 0) snprintf(gap, sizeof(gap), "baseline");
        else        snprintf(gap, sizeof(gap), "%+.4f", vl - dense_vl);

        printf("  %-34s | %5.2fM | %8s | %5.1fx | %7.4f | %6.2f | %8s | %6.1fk | %6.1fk\n",
               runs[i].name, (double)P / 1e6, eb, (double)dense_exp / (double)ep,
               vl, expf(vl), gap, tr_tps / 1e3, dec_tps / 1e3);

        for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); }
        free(pool); free(gpool); free(gsum); free(m1); free(m2);
        hydra_model_free(m);
    }
    printf("\n");
}

static void run_omega2_only(const uint8_t *tr, size_t tr_len, const uint8_t *va, size_t va_len) {
    printf("  --- Verification: Butterfly-2 + Delta-Rule (HYDRA-Omega v2, 0 dense MoE mats!) ---\n");
    printf("  %-34s | %6s | %8s | %7s | %6s | %7s | %7s\n",
           "Scale & Config (600 steps)", "Params", "ExpBytes", "ValLoss", "ppl", "Tr tok/s", "Dec tok/s");
    printf("  -----------------------------------+--------+----------+---------+--------+---------+---------\n");
    int Ds[2] = { 256, 512 }, Hs[2] = { 8, 16 }, GHs[2] = { 512, 1024 };
    for (int si = 0; si < 2; si++) {
        int D = Ds[si], H = Hs[si], GH = GHs[si];
        HydraConfig c = hydra_default_config();
        c.n_layers = 4; c.d_model = D; c.n_heads = H; c.n_experts = 16; c.gpu_h = GH;
        c.kan_mode = HYDRA_KAN_FWHT2_PADE; c.kan_diverse_init = 1;
        c.gla_kan = 1; c.gla_multiscale = 1; c.no_pos_emb = 1; c.gla_delta = 1;
        HydraModel *m = hydra_model_create(c, 42u);
        size_t ep = expert_param_count(c);
        const int T = c.seq_len, batch = 8, steps = 600;
        const size_t P = m->total_params;
        HydraActs **pool = (HydraActs **)malloc((size_t)batch * sizeof(HydraActs *));
        float **gpool = (float **)malloc((size_t)batch * sizeof(float *));
        for (int b = 0; b < batch; b++) { pool[b] = hydra_acts_create(c); gpool[b] = (float *)malloc(P * sizeof(float)); }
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
            float lr = (s < 60) ? (3e-3f * s / 60.0f) : (3e-3f * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * (s - 60) / 540.0f))));
            hydra_muon_step(m, gsum, m1, m2, lr, 0.01f, s);
        }
        double tr_tps = (double)steps * batch * T / (now_sec() - t0);
        float losses[24]; float *lp = losses;
        size_t vmax = va_len - (size_t)(T + 1);
        dispatch_apply(24, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            HydraActs *a = hydra_acts_create(c);
            lp[w] = hydra_forward_backward(m, a, va + (w * vmax) / 23, NULL, 0.0f);
            hydra_acts_free(a);
        });
        double vs = 0.0; for (int w = 0; w < 24; w++) vs += losses[w];
        float vl = (float)(vs / 24.0);
        double dec_tps = bench_decode(m, 512);
        char lbl[64]; snprintf(lbl, sizeof(lbl), "D=%d Butterfly-2 + Delta (Omega2)", D);
        printf("  %-34s | %5.2fM | %5.1f KB | %7.4f | %6.2f | %6.1fk | %6.1fk\n",
               lbl, (double)P / 1e6, (double)ep * 4.0 / 1024.0, vl, expf(vl), tr_tps / 1e3, dec_tps / 1e3);
        for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); }
        free(pool); free(gpool); free(gsum); free(m1); free(m2);
        hydra_model_free(m);
    }
    printf("\n");
}

int main(int argc, char **argv) {
    int do_st = 0, do_256 = 0, do_512 = 0, do_o2 = 0;
    if (argc <= 1) { do_st = do_256 = do_512 = 1; }
    else {
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--all") == 0)            { do_st = do_256 = do_512 = 1; }
            else if (strcmp(argv[i], "--self-test") == 0) do_st = 1;
            else if (strcmp(argv[i], "--d256") == 0)      do_256 = 1;
            else if (strcmp(argv[i], "--d512") == 0)      do_512 = 1;
            else if (strcmp(argv[i], "--omega2") == 0)    do_o2 = 1;
        }
    }
    if (do_st && !run_self_tests()) return 1;
    if (!do_256 && !do_512 && !do_o2) return 0;

    size_t wiki_len = 0;
    uint8_t *wiki = load_file_cap("data/enwik8", 10 * 1024 * 1024, &wiki_len);
    if (!wiki) { printf("[ERR] data/enwik8 not found.\n"); return 1; }
    size_t split = (wiki_len * 9) / 10;
    if (do_256) run_bench_scale(wiki, split, wiki + split, wiki_len - split, 256,  8,  64,  512);
    if (do_512) run_bench_scale(wiki, split, wiki + split, wiki_len - split, 512, 16, 128, 1024);
    if (do_o2)  run_omega2_only(wiki, split, wiki + split, wiki_len - split);
    free(wiki);
    return 0;
}
