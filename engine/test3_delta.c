/*
 * test3_delta.c — Test 3: Pure O(1) Multi-Scale Padé + Gated Delta-Rule up to 16K
 *
 *   --self-test : Exact Causality + Prefill==Decode + 21-Probe GradCheck (incl. w_beta, b_beta, gla_kan)
 *   --test3a    : Zero-Shot MQAR Extrapolation 128 -> 16,384 (64x beyond T=256 training!)
 *                 with REAL C/Rust code distractors + write-gate beta telemetry (bindings vs noise)
 *   --test3b    : Zero-Shot Key-Overwrite + Preservation 128 -> 8,192 (erase old key, keep untouched keys)
 *                 + enwik8 10 MB language modeling sanity check (Additive vs Delta-Rule)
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

static inline int is_fwht_kan(int kan_mode) {
    return (kan_mode == HYDRA_KAN_FWHT_RELU2) || (kan_mode == HYDRA_KAN_FWHT_PADE);
}

static inline int has_pade_kan(int kan_mode) {
    return (kan_mode == HYDRA_KAN_GR_PADE) || (kan_mode == HYDRA_KAN_FWHT_PADE);
}

/* ---- AMX 5-Step Quintic Newton-Schulz Muon + AdamW (incl. w_beta / b_beta!) ---- */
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
        if (c.gla_delta) {
            adamw_range(m->w, grad_sum, m1, m2, base + ly.w_beta, (size_t)c.n_heads * D, lr, wd, clip, inv_bc1, inv_bc2);
            adamw_range(m->w, grad_sum, m1, m2, base + ly.b_beta, (size_t)c.n_heads,     lr, wd, clip, inv_bc1, inv_bc2);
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

/* =========================================================================
 * SELF-TESTS FOR DELTA-RULE + PADE & DELTA-RULE + ELU
 * ========================================================================= */
static int run_self_tests(void) {
    printf("===============================================================================\n");
    printf("  TEST 3 SELF-TESTS: Multi-Scale Gated Delta-Rule (Padé & ELU + FWHT)\n");
    printf("===============================================================================\n");
    int ok = 1;
    {
        HydraConfig c = hydra_default_config();
        c.seq_len = 64; c.n_layers = 2; c.d_model = 128; c.n_heads = 4; c.n_experts = 16; c.gpu_h = 256;
        c.kan_mode = HYDRA_KAN_FWHT_PADE; c.kan_diverse_init = 1;
        c.gla_kan = 1; c.gla_multiscale = 1; c.no_pos_emb = 1; c.gla_delta = 1;
        HydraModel *m = hydra_model_create(c, 42u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    {
        HydraConfig c = hydra_default_config();
        c.seq_len = 64; c.n_layers = 2; c.d_model = 128; c.n_heads = 4; c.n_experts = 16; c.gpu_h = 256;
        c.kan_mode = HYDRA_KAN_FWHT_PADE; c.kan_diverse_init = 1;
        c.gla_kan = 0; c.gla_multiscale = 1; c.no_pos_emb = 1; c.gla_delta = 1;
        HydraModel *m = hydra_model_create(c, 43u);
        ok &= hydra_run_self_tests(m);
        hydra_model_free(m);
    }
    printf("Self-tests: %s\n\n", ok ? "ALL PASSED" : "FAILED!");
    return ok;
}

/* =========================================================================
 * TEST 3A: ZERO-SHOT MQAR EXTRAPOLATION 128 -> 16,384 (64x TRAINING LENGTH!)
 * ========================================================================= */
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

static float train_mqar(
    HydraModel *m, const uint8_t *distractor, size_t dist_len, int steps, int batch, float peak_lr, double *out_tps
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
    float ema = 2.3f;
    double t0 = now_sec();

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
        float bloss[16]; float *bp = bloss;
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
        ema = (s == 1) ? (ml / batch) : (0.95f * ema + 0.05f * (ml / batch));
        float lr = peak_lr;
        int warm = steps / 10;
        if (s < warm) lr = peak_lr * ((float)s / (float)warm);
        else {
            float prog = (float)(s - warm) / (float)(steps - warm + 1);
            lr = peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
        }
        hydra_muon_step(m, gsum, m1, m2, lr, 0.01f, s);
    }
    if (out_tps) *out_tps = (double)steps * batch * T / (now_sec() - t0);
    for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); free(seqs[b]); free(masks[b]); }
    free(pool); free(gpool); free(seqs); free(masks); free(gsum); free(m1); free(m2);
    return ema;
}

static float eval_mqar_dist(
    const HydraModel *m, int gap_bytes, int n_streams,
    const uint8_t *distractor, size_t dist_len, uint32_t seed, size_t *out_ram
) {
    int max_ctx = gap_bytes + 128;
    int corr_arr[64], tot_arr[64];
    int *cp = corr_arr, *tp = tot_arr;
    if (n_streams > 64) n_streams = 64;
    if (out_ram) {
        HydraDecodeState *st0 = hydra_decode_state_create_ctx(m, max_ctx);
        *out_ram = st0->total_bytes;
        hydra_decode_state_free(st0);
    }
    dispatch_apply((size_t)n_streams, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t si) {
        uint32_t rng = seed + (uint32_t)si * 9973u;
        uint8_t *buf = (uint8_t *)malloc((size_t)(gap_bytes + 128));
        int len = gen_mqar_stream(buf, gap_bytes, distractor, dist_len, &rng);
        HydraDecodeState *st = hydra_decode_state_create_ctx(m, max_ctx);
        float logits[256];
        int c_ok = 0, c_tot = 0;
        int q_start = 28 + gap_bytes;
        for (int i = 0; i < len - 1; i++) {
            hydra_decode_step(m, st, buf[i], i, HYDRA_QUANT_FP32, logits);
            if (i >= q_start && buf[i] == '=') {
                int best = '0'; float bv = -1e30f;
                for (int d = '0'; d <= '9'; d++) if (logits[d] > bv) { bv = logits[d]; best = d; }
                if (best == (int)buf[i + 1]) c_ok++;
                c_tot++;
            }
        }
        cp[si] = c_ok; tp[si] = c_tot;
        hydra_decode_state_free(st);
        free(buf);
    });
    int sc = 0, st = 0;
    for (int i = 0; i < n_streams; i++) { sc += corr_arr[i]; st += tot_arr[i]; }
    return st > 0 ? (100.0f * (float)sc / (float)st) : 0.0f;
}

static void print_beta_telemetry(const HydraModel *m, const uint8_t *distractor, size_t dist_len, const char *tag) {
    if (!m->cfg.gla_delta) return;
    HydraActs *a = hydra_acts_create(m->cfg);
    uint8_t seq[300];
    uint32_t rng = 999u;
    int gap = 180;
    int n = gen_mqar_stream(seq, gap, distractor, dist_len, &rng);
    while (n <= m->cfg.seq_len) seq[n++] = ' ';
    hydra_forward_backward(m, a, seq, NULL, 0.0f);
    int H = m->cfg.n_heads, T = m->cfg.seq_len;
    printf("  [%s] Learned write gate beta_t (Bindings[0..27] vs Distractors[28..207]) on slow heads h4..h7:\n", tag);
    for (int l = 0; l < m->cfg.n_layers; l += 2) {
        const float *Dh_l = a->D_hist + (size_t)l * H * T;
        printf("    L%d: ", l);
        for (int h = 4; h < H; h++) {
            const float *bh = Dh_l + (size_t)h * T;
            double sb = 0.0, sd = 0.0;
            for (int t = 0; t < 28; t++) sb += bh[t];
            for (int t = 28; t < 208; t++) sd += bh[t];
            double mb = sb / 28.0, md = sd / 180.0;
            printf("h%d(bind=%.3f,dist=%.3f,ratio=%.1fx) ", h, mb, md, mb / (md + 1e-6));
        }
        printf("\n");
    }
    hydra_acts_free(a);
}

static void run_test3a(const uint8_t *distractor, size_t dist_len) {
    printf("===================================================================================\n");
    printf("  TEST 3A: PURE O(1) MULTI-SCALE DELTA-RULE MQAR (128 -> 16,384 = 64x TRAIN LEN!)\n");
    printf("  Canonical HYDRA-Omega (4L, D=256, E=16 FWHT+Padé, NoPE, MultiScale, Muon)\n");
    printf("  Trained strictly @ T=256 (600 steps masked). REAL C/Rust distractors. Chance=10%%\n");
    printf("===================================================================================\n");

    const int dists[] = { 128, 512, 1024, 2048, 4096, 8192, 16384 };
    const int n_dists = (int)(sizeof(dists) / sizeof(dists[0]));

    printf("  %-32s | %5s | %7s | %6s | %6s | %6s | %6s | %6s | %6s | %6s\n",
           "HYDRA-Omega Memory Variant", "Loss", "RAM@16K", "L=128", "L=512", "L=1K", "L=2K", "L=4K", "L=8K", "L=16K");
    printf("  ---------------------------------+-------+---------+--------+--------+--------+--------+--------+--------+-------\n");

    struct { const char *name; int delta; int gla_kan; int attn_every; } runs[] = {
        { "1. Additive + ELU  (O(1))",       0, 0, 0 },
        { "2. Additive + Padé (O(1))",       0, 1, 0 },
        { "3. Delta-Rule + ELU  (O(1))",     1, 0, 0 },
        { "4. Delta-Rule + Padé (O(1)!)",    1, 1, 0 },
        { "5. Hybrid 3:1 (RoPE KV-cache)",   0, 1, 4 }
    };
    int n_runs = (int)(sizeof(runs) / sizeof(runs[0]));
    HydraModel *m_delta_elu = NULL, *m_delta_pade = NULL;

    for (int i = 0; i < n_runs; i++) {
        HydraConfig c = hydra_default_config();
        c.kan_mode = HYDRA_KAN_FWHT_PADE;
        c.kan_diverse_init = 1;
        c.gla_multiscale = 1;
        c.no_pos_emb = 1;
        c.gla_delta = runs[i].delta;
        c.gla_kan = runs[i].gla_kan;
        c.attn_every = runs[i].attn_every;

        HydraModel *m = hydra_model_create(c, 42u);
        double tps = 0.0;
        float fl = train_mqar(m, distractor, dist_len, 600, 8, 3e-3f, &tps);
        float acc[8];
        size_t ram_16k = 0;
        for (int di = 0; di < n_dists; di++) {
            int n_st = (dists[di] >= 16384) ? 12 : (dists[di] >= 4096 ? 16 : 24);
            size_t sb = 0;
            acc[di] = eval_mqar_dist(m, dists[di], n_st, distractor, dist_len, 60000u + (uint32_t)di * 137u, &sb);
            if (di == n_dists - 1) ram_16k = sb;
        }
        char rstr[32];
        if (ram_16k >= 1024 * 1024) snprintf(rstr, sizeof(rstr), "%4.1f MB", (double)ram_16k / (1024.0 * 1024.0));
        else                        snprintf(rstr, sizeof(rstr), "%4.0f KB", (double)ram_16k / 1024.0);
        printf("  %-32s | %5.2f | %7s | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%%\n",
               runs[i].name, fl, rstr, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6]);
        if (i == 2) m_delta_elu = m;
        else if (i == 3) m_delta_pade = m;
        else hydra_model_free(m);
    }
    printf("\n");
    if (m_delta_elu)  { print_beta_telemetry(m_delta_elu,  distractor, dist_len, "Delta+ELU "); hydra_model_free(m_delta_elu); }
    if (m_delta_pade) { print_beta_telemetry(m_delta_pade, distractor, dist_len, "Delta+Pade"); hydra_model_free(m_delta_pade); }
    printf("\n");
}

/* =========================================================================
 * TEST 3B: KEY-OVERWRITE & PRESERVATION (128 -> 8,192) + ENWIK8 SANITY CHECK
 * ========================================================================= */
/* Format:
 *   K:k0=v0;K:k1=v1;K:k2=v2;K:k3=v3; <gap1> K:k0=v0_new;K:k2=v2_new; <gap2> ?q0=ans0?q1=ans1?q2=ans2?q3=ans3\n
 * Keys 0 and 2 are OVERWRITTEN with strictly different digits; Keys 1 and 3 are PRESERVED!
 * Returns total stream length; fills q_start and is_overwritten[4] for each of the 4 queries. */
static int gen_overwrite_stream(
    uint8_t *dst, int total_gap, const uint8_t *distractor, size_t dist_len,
    uint32_t *rng, int *out_q_start, int out_is_ovw[4]
) {
    char k1[4], k2[4], v_init[4], v_final[4];
    for (int i = 0; i < 4; i++) {
        int dup;
        do {
            dup = 0;
            k1[i] = (char)('a' + (xorshift32(rng) % 26u));
            k2[i] = (char)('0' + (xorshift32(rng) % 10u));
            for (int j = 0; j < i; j++) if (k1[j] == k1[i] && k2[j] == k2[i]) dup = 1;
        } while (dup);
        v_init[i] = (char)('0' + (xorshift32(rng) % 10u));
        v_final[i] = v_init[i];
    }
    /* Overwrite keys 0 and 2 with strictly distinct digits */
    v_final[0] = (char)('0' + (((v_init[0] - '0') + 1 + (xorshift32(rng) % 9u)) % 10u));
    v_final[2] = (char)('0' + (((v_init[2] - '0') + 1 + (xorshift32(rng) % 9u)) % 10u));

    int gap1 = total_gap / 2;
    int gap2 = total_gap - gap1;
    int pos = 0;
    for (int i = 0; i < 4; i++) {
        dst[pos++] = 'K'; dst[pos++] = ':';
        dst[pos++] = (uint8_t)k1[i]; dst[pos++] = (uint8_t)k2[i];
        dst[pos++] = '='; dst[pos++] = (uint8_t)v_init[i];
        dst[pos++] = ';';
    }
    size_t d_off = (size_t)xorshift32(rng) % (dist_len > 1024 ? dist_len - 1024 : 1);
    for (int i = 0; i < gap1; i++) {
        uint8_t ch = distractor[(d_off + (size_t)i) % dist_len];
        if (ch == '?' || ch == 'K' || ch == '=') ch = ' ';
        dst[pos++] = ch;
    }
    /* Overwrite 2 keys mid-stream */
    int ovw_idx[2] = {0, 2};
    for (int oi = 0; oi < 2; oi++) {
        int i = ovw_idx[oi];
        dst[pos++] = 'K'; dst[pos++] = ':';
        dst[pos++] = (uint8_t)k1[i]; dst[pos++] = (uint8_t)k2[i];
        dst[pos++] = '='; dst[pos++] = (uint8_t)v_final[i];
        dst[pos++] = ';';
    }
    d_off = (size_t)xorshift32(rng) % (dist_len > 1024 ? dist_len - 1024 : 1);
    for (int i = 0; i < gap2; i++) {
        uint8_t ch = distractor[(d_off + (size_t)i) % dist_len];
        if (ch == '?' || ch == 'K' || ch == '=') ch = ' ';
        dst[pos++] = ch;
    }
    if (out_q_start) *out_q_start = pos;
    int perm[4] = {0, 1, 2, 3};
    for (int i = 3; i > 0; i--) {
        int j = (int)(xorshift32(rng) % (uint32_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    for (int q = 0; q < 4; q++) {
        int idx = perm[q];
        if (out_is_ovw) out_is_ovw[q] = (idx == 0 || idx == 2) ? 1 : 0;
        dst[pos++] = '?';
        dst[pos++] = (uint8_t)k1[idx];
        dst[pos++] = (uint8_t)k2[idx];
        dst[pos++] = '=';
        dst[pos++] = (uint8_t)v_final[idx];
    }
    dst[pos++] = '\n';
    return pos;
}

static float train_overwrite(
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
    uint32_t rng = 3030u;
    float ema = 2.3f;

    for (int s = 1; s <= steps; s++) {
        for (int b = 0; b < batch; b++) {
            int gap = 16 + (int)(xorshift32(&rng) % (uint32_t)(T - 84));
            int q_start = 0, is_ovw[4];
            int n = gen_overwrite_stream(seqs[b], gap, distractor, dist_len, &rng, &q_start, is_ovw);
            memset(masks[b], 0, (size_t)T * sizeof(float));
            for (int t = q_start; t < n - 1 && t < T; t++) {
                if (seqs[b][t] == '=') masks[b][t] = 1.0f;
            }
            while (n <= T) {
                uint8_t ch = distractor[xorshift32(&rng) % dist_len];
                if (ch == '?' || ch == 'K' || ch == '=') ch = ' ';
                seqs[b][n++] = ch;
            }
        }
        float bloss[16]; float *bp = bloss;
        dispatch_apply((size_t)batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(gpool[b], 0, P * sizeof(float));
            bp[b] = hydra_forward_backward_masked(m, pool[b], seqs[b], masks[b], gpool[b], 1.0f / (float)batch);
        });
        memset(gsum, 0, P * sizeof(float));
        float ml = 0.0f;
        for (int b = 0; b < batch; b++) {
            ml += bloss[b];
            for (size_t i = 0; i < P; i++) gsum[i] += gpool[b][i];
        }
        ema = (s == 1) ? (ml / batch) : (0.95f * ema + 0.05f * (ml / batch));
        float lr = peak_lr;
        int warm = steps / 10;
        if (s < warm) lr = peak_lr * ((float)s / (float)warm);
        else {
            float prog = (float)(s - warm) / (float)(steps - warm + 1);
            lr = peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
        }
        hydra_muon_step(m, gsum, m1, m2, lr, 0.01f, s);
    }
    for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); free(seqs[b]); free(masks[b]); }
    free(pool); free(gpool); free(seqs); free(masks); free(gsum); free(m1); free(m2);
    return ema;
}

static void eval_overwrite_dist(
    const HydraModel *m, int total_gap, int n_streams,
    const uint8_t *distractor, size_t dist_len, uint32_t seed,
    float *out_ovw_acc, float *out_keep_acc
) {
    int max_ctx = total_gap + 160;
    int ovw_c[64], ovw_t[64], keep_c[64], keep_t[64];
    int *oc = ovw_c, *ot = ovw_t, *kc = keep_c, *kt = keep_t;
    if (n_streams > 64) n_streams = 64;
    dispatch_apply((size_t)n_streams, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t si) {
        uint32_t rng = seed + (uint32_t)si * 8191u;
        uint8_t *buf = (uint8_t *)malloc((size_t)(total_gap + 160));
        int q_start = 0, is_ovw[4];
        int len = gen_overwrite_stream(buf, total_gap, distractor, dist_len, &rng, &q_start, is_ovw);
        HydraDecodeState *st = hydra_decode_state_create_ctx(m, max_ctx);
        float logits[256];
        int o_ok = 0, o_tot = 0, k_ok = 0, k_tot = 0, qi = 0;
        for (int i = 0; i < len - 1; i++) {
            hydra_decode_step(m, st, buf[i], i, HYDRA_QUANT_FP32, logits);
            if (i >= q_start && buf[i] == '=' && qi < 4) {
                int best = '0'; float bv = -1e30f;
                for (int d = '0'; d <= '9'; d++) if (logits[d] > bv) { bv = logits[d]; best = d; }
                int hit = (best == (int)buf[i + 1]) ? 1 : 0;
                if (is_ovw[qi]) { o_ok += hit; o_tot++; }
                else            { k_ok += hit; k_tot++; }
                qi++;
            }
        }
        oc[si] = o_ok; ot[si] = o_tot; kc[si] = k_ok; kt[si] = k_tot;
        hydra_decode_state_free(st);
        free(buf);
    });
    int so = 0, sto = 0, sk = 0, stk = 0;
    for (int i = 0; i < n_streams; i++) { so += ovw_c[i]; sto += ovw_t[i]; sk += keep_c[i]; stk += keep_t[i]; }
    *out_ovw_acc  = sto > 0 ? (100.0f * (float)so / (float)sto) : 0.0f;
    *out_keep_acc = stk > 0 ? (100.0f * (float)sk / (float)stk) : 0.0f;
}

static void run_test3b(const uint8_t *distractor, size_t dist_len) {
    printf("===================================================================================\n");
    printf("  TEST 3B: ZERO-SHOT VARIABLE OVERWRITE + PRESERVATION (128 -> 8,192)\n");
    printf("  2 keys OVERWRITTEN mid-stream (must ERASE old val!), 2 keys KEPT untouched!\n");
    printf("===================================================================================\n");

    const int dists[] = { 128, 512, 2048, 8192 };
    printf("  %-30s | %5s | %11s | %11s | %11s | %11s\n",
           "HYDRA-Omega (600st @ T=256)", "Loss", "L=128 O/K", "L=512 O/K", "L=2K  O/K", "L=8K  O/K");
    printf("  -------------------------------+-------+-------------+-------------+-------------+------------\n");

    struct { const char *name; int delta; int gla_kan; int attn_every; } runs[] = {
        { "1. Additive + Padé (O(1))",     0, 1, 0 },
        { "2. Delta-Rule + ELU (O(1))",    1, 0, 0 },
        { "3. Delta-Rule + Padé (O(1)!)",  1, 1, 0 },
        { "4. Hybrid 3:1 (RoPE KV)",       0, 1, 4 }
    };
    for (int i = 0; i < 4; i++) {
        HydraConfig c = hydra_default_config();
        c.kan_mode = HYDRA_KAN_FWHT_PADE;
        c.kan_diverse_init = 1;
        c.gla_multiscale = 1;
        c.no_pos_emb = 1;
        c.gla_delta = runs[i].delta;
        c.gla_kan = runs[i].gla_kan;
        c.attn_every = runs[i].attn_every;

        HydraModel *m = hydra_model_create(c, 42u);
        float fl = train_overwrite(m, distractor, dist_len, 600, 8, 3e-3f);
        float oa[4], ka[4];
        for (int di = 0; di < 4; di++) {
            int n_st = (dists[di] >= 4096) ? 16 : 24;
            eval_overwrite_dist(m, dists[di], n_st, distractor, dist_len, 70000u + (uint32_t)di * 193u, &oa[di], &ka[di]);
        }
        printf("  %-30s | %5.2f | %4.0f%%/%4.0f%% | %4.0f%%/%4.0f%% | %4.0f%%/%4.0f%% | %4.0f%%/%4.0f%%\n",
               runs[i].name, fl, oa[0], ka[0], oa[1], ka[1], oa[2], ka[2], oa[3], ka[3]);
        hydra_model_free(m);
    }

    /* Quick enwik8 10 MB sanity check: does Delta-Rule help or hurt normal language modeling? */
    size_t wiki_len = 0;
    uint8_t *wiki = load_file_cap("data/enwik8", 10 * 1024 * 1024, &wiki_len);
    if (wiki) {
        size_t split = (wiki_len * 9) / 10;
        const uint8_t *tr = wiki, *va = wiki + split;
        size_t tr_len = split, va_len = wiki_len - split;
        printf("\n  --- enwik8 10 MB Language Sanity Check (600 steps, batch=8, Muon) ---\n");
        printf("  %-32s | %6s | %7s | %6s | %6s | %7s\n", "HYDRA-Omega Variant", "Params", "ValLoss", "bpb", "ppl", "Tr tok/s");
        printf("  ---------------------------------+--------+---------+--------+--------+---------\n");
        struct { const char *name; int delta; int gla_kan; } lruns[] = {
            { "Additive + Padé (O(1))",   0, 1 },
            { "Delta-Rule + ELU (O(1))",  1, 0 },
            { "Delta-Rule + Padé (O(1))", 1, 1 }
        };
        for (int i = 0; i < 3; i++) {
            HydraConfig c = hydra_default_config();
            c.kan_mode = HYDRA_KAN_FWHT_PADE; c.kan_diverse_init = 1;
            c.gla_multiscale = 1; c.no_pos_emb = 1;
            c.gla_delta = lruns[i].delta; c.gla_kan = lruns[i].gla_kan;
            HydraModel *m = hydra_model_create(c, 42u);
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
            double tps = (double)steps * batch * T / (now_sec() - t0);
            float losses[24]; float *lp = losses;
            size_t vmax = va_len - (size_t)(T + 1);
            dispatch_apply(24, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
                HydraActs *a = hydra_acts_create(c);
                lp[w] = hydra_forward_backward(m, a, va + (w * vmax) / 23, NULL, 0.0f);
                hydra_acts_free(a);
            });
            double vs = 0.0; for (int w = 0; w < 24; w++) vs += losses[w];
            float vl = (float)(vs / 24.0);
            printf("  %-32s | %5.2fM | %7.4f | %6.3f | %6.2f | %6.1fk\n",
                   lruns[i].name, (double)P / 1e6, vl, vl / logf(2.0f), expf(vl), tps / 1e3);
            for (int b = 0; b < batch; b++) { hydra_acts_free(pool[b]); free(gpool[b]); }
            free(pool); free(gpool); free(gsum); free(m1); free(m2);
            hydra_model_free(m);
        }
        free(wiki);
    }
    printf("\n");
}

int main(int argc, char **argv) {
    int do_st = 0, do_3a = 0, do_3b = 0;
    if (argc <= 1) {
        do_st = do_3a = do_3b = 1;
    } else {
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--all") == 0)            { do_st = do_3a = do_3b = 1; }
            else if (strcmp(argv[i], "--self-test") == 0) do_st = 1;
            else if (strcmp(argv[i], "--test3a") == 0)    do_3a = 1;
            else if (strcmp(argv[i], "--test3b") == 0)    do_3b = 1;
        }
    }
    if (do_st && !run_self_tests()) return 1;
    if (!do_3a && !do_3b) return 0;

    size_t dist_len = 0;
    uint8_t *distractor = load_file_cap("data/code_corpus.txt", 0, &dist_len);
    if (!distractor) distractor = load_file_cap("engine/hydra_model.c", 0, &dist_len);
    if (!distractor) { printf("[ERR] No distractor file found.\n"); return 1; }

    if (do_3a) run_test3a(distractor, dist_len);
    if (do_3b) run_test3b(distractor, dist_len);
    free(distractor);
    return 0;
}
