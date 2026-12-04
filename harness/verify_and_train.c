#include "hydra_block.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB 128
#define N_LAYERS 2

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t lcg_next(uint32_t *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

static float rand_normal(uint32_t *s) {
    float sum = 0.0f;
    for (int i = 0; i < 6; i++) {
        sum += (float)(lcg_next(s) >> 8) / (float)(1u << 24);
    }
    return (sum - 3.0f) * 1.41421356f;
}

static int check_finite_array(const float *arr, int n) {
    for (int i = 0; i < n; i++) {
        if (!isfinite(arr[i])) return 0;
    }
    return 1;
}

/* ---- Final RMSNorm ---- */
static void rmsnorm_forward(const float *x, const float *g, float *out, float *inv_rms) {
    for (int t = 0; t < SEQ_LEN; t++) {
        const float *xt = x + t * D_MODEL;
        float *ot = out + t * D_MODEL;
        float ss = 0.0f;
        for (int d = 0; d < D_MODEL; d++) ss += xt[d] * xt[d];
        float inv = 1.0f / sqrtf(ss / (float)D_MODEL + 1e-5f);
        inv_rms[t] = inv;
        for (int d = 0; d < D_MODEL; d++) ot[d] = xt[d] * inv * g[d];
    }
}

static void rmsnorm_backward(
    const float *x, const float *g, const float *inv_rms,
    const float *d_out, float *d_x, float *d_g
) {
    for (int t = 0; t < SEQ_LEN; t++) {
        const float *xt = x + t * D_MODEL;
        const float *dot = d_out + t * D_MODEL;
        float *dxt = d_x + t * D_MODEL;
        float inv = inv_rms[t];
        float dot_xg = 0.0f;
        for (int d = 0; d < D_MODEL; d++) {
            d_g[d] += dot[d] * xt[d] * inv;
            dot_xg += dot[d] * g[d] * xt[d];
        }
        float c = (inv * inv * inv) * dot_xg / (float)D_MODEL;
        for (int d = 0; d < D_MODEL; d++) {
            dxt[d] += dot[d] * g[d] * inv - xt[d] * c;
        }
    }
}

/* ---- Gate 3: Strict Causality ---- */
static int verify_causality(int n_params, float *max_err_out) {
    float *x1 = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *x2 = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *out1 = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *out2 = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *params = (float *)calloc((size_t)(n_params > 0 ? n_params : 1), sizeof(float));
    float *scratch = (float *)calloc(BLOCK_SCRATCH_FLOATS, sizeof(float));

    block_init_params(params, 1337u);
    uint32_t rng = 424242u;
    for (int i = 0; i < SEQ_LEN * D_MODEL; i++) x1[i] = rand_normal(&rng) * 0.5f;

    block_forward(x1, params, out1, scratch);
    if (!check_finite_array(out1, SEQ_LEN * D_MODEL)) {
        *max_err_out = 1e9f;
        free(x1); free(x2); free(out1); free(out2); free(params); free(scratch);
        return 0;
    }

    int cuts[4] = {1, 16, 64, SEQ_LEN - 1};
    float worst = 0.0f;
    for (int c = 0; c < 4; c++) {
        int cut = cuts[c];
        memcpy(x2, x1, SEQ_LEN * D_MODEL * sizeof(float));
        for (int t = cut; t < SEQ_LEN; t++) {
            for (int d = 0; d < D_MODEL; d++) {
                x2[t * D_MODEL + d] = rand_normal(&rng) * 2.0f;
            }
        }
        memset(out2, 0, SEQ_LEN * D_MODEL * sizeof(float));
        block_forward(x2, params, out2, scratch);
        if (!check_finite_array(out2, SEQ_LEN * D_MODEL)) {
            *max_err_out = 1e9f;
            free(x1); free(x2); free(out1); free(out2); free(params); free(scratch);
            return 0;
        }
        for (int t = 0; t < cut; t++) {
            for (int d = 0; d < D_MODEL; d++) {
                float diff = fabsf(out1[t * D_MODEL + d] - out2[t * D_MODEL + d]);
                if (diff > worst) worst = diff;
            }
        }
    }

    free(x1); free(x2); free(out1); free(out2); free(params); free(scratch);
    *max_err_out = worst;
    return worst <= 1e-5f;
}

/* ---- Gate 4: Prefill == Autoregressive Step-by-Step Decode Equivalence ---- */
static int verify_prefill_decode_equiv(int n_params, int n_state, float *max_err_out) {
    float *x = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *out_prefill = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *out_decode = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *params = (float *)calloc((size_t)(n_params > 0 ? n_params : 1), sizeof(float));
    float *scratch = (float *)calloc(BLOCK_SCRATCH_FLOATS, sizeof(float));
    float *state = (float *)calloc((size_t)(n_state > 0 ? n_state : 1), sizeof(float));

    block_init_params(params, 2027u);
    uint32_t rng = 88888u;
    for (int i = 0; i < SEQ_LEN * D_MODEL; i++) x[i] = rand_normal(&rng) * 0.5f;

    block_forward(x, params, out_prefill, scratch);

    block_decode_init(state);
    for (int t = 0; t < SEQ_LEN; t++) {
        block_decode_step(x + t * D_MODEL, t, params, state, out_decode + t * D_MODEL);
    }

    if (!check_finite_array(out_decode, SEQ_LEN * D_MODEL)) {
        *max_err_out = 1e9f;
        free(x); free(out_prefill); free(out_decode); free(params); free(scratch); free(state);
        return 0;
    }

    float worst = 0.0f;
    for (int i = 0; i < SEQ_LEN * D_MODEL; i++) {
        float diff = fabsf(out_prefill[i] - out_decode[i]);
        if (diff > worst) worst = diff;
    }

    free(x); free(out_prefill); free(out_decode); free(params); free(scratch); free(state);
    *max_err_out = worst;
    return worst <= 1e-4f;
}

/* ---- Gate 5: Finite-Difference Gradient Check (supports Top-K / ReLU kinks cleanly) ---- */
static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static int verify_gradients(int n_params, float *err_x_out, float *err_p_out) {
    float *x = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *out = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *out_p = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *out_m = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *d_out = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *d_x = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *params = (float *)calloc((size_t)(n_params > 0 ? n_params : 1), sizeof(float));
    float *d_params = (float *)calloc((size_t)(n_params > 0 ? n_params : 1), sizeof(float));
    float *scratch = (float *)calloc(BLOCK_SCRATCH_FLOATS, sizeof(float));
    float *scratch_tmp = (float *)calloc(BLOCK_SCRATCH_FLOATS, sizeof(float));

    block_init_params(params, 7777u);
    uint32_t rng = 99991u;
    for (int i = 0; i < SEQ_LEN * D_MODEL; i++) {
        x[i] = rand_normal(&rng) * 0.4f;
        d_out[i] = rand_normal(&rng) * 0.4f;
    }

    block_forward(x, params, out, scratch);
    block_backward(x, params, scratch, d_out, d_x, d_params);

    if (!check_finite_array(d_x, SEQ_LEN * D_MODEL) || !check_finite_array(d_params, n_params)) {
        *err_x_out = 1e9f; *err_p_out = 1e9f;
        free(x); free(out); free(out_p); free(out_m); free(d_out); free(d_x);
        free(params); free(d_params); free(scratch); free(scratch_tmp);
        return 0;
    }

    const float eps = 1e-3f;
    const int N_CHK = 16;
    float x_errs[16];
    for (int k = 0; k < N_CHK; k++) {
        int idx = (int)(lcg_next(&rng) % (uint32_t)(SEQ_LEN * D_MODEL));
        float orig = x[idx];
        x[idx] = orig + eps;
        block_forward(x, params, out_p, scratch_tmp);
        x[idx] = orig - eps;
        block_forward(x, params, out_m, scratch_tmp);
        x[idx] = orig;

        double lp = 0.0, lm = 0.0;
        for (int i = 0; i < SEQ_LEN * D_MODEL; i++) {
            lp += (double)out_p[i] * (double)d_out[i];
            lm += (double)out_m[i] * (double)d_out[i];
        }
        float num = (float)((lp - lm) / (2.0 * (double)eps));
        float ana = d_x[idx];
        float denom = fmaxf(3e-2f, fmaxf(fabsf(num), fabsf(ana)));
        x_errs[k] = fabsf(num - ana) / denom;
    }
    qsort(x_errs, N_CHK, sizeof(float), cmp_float);
    /* Allow at most 1 outlier for piecewise Top-K / ReLU routing kink; check 15th of 16 */
    float p94_x = x_errs[N_CHK - 2];

    float p94_p = 0.0f;
    if (n_params > 0) {
        float p_errs[16];
        for (int k = 0; k < N_CHK; k++) {
            int idx = (int)(lcg_next(&rng) % (uint32_t)n_params);
            float orig = params[idx];
            params[idx] = orig + eps;
            block_forward(x, params, out_p, scratch_tmp);
            params[idx] = orig - eps;
            block_forward(x, params, out_m, scratch_tmp);
            params[idx] = orig;

            double lp = 0.0, lm = 0.0;
            for (int i = 0; i < SEQ_LEN * D_MODEL; i++) {
                lp += (double)out_p[i] * (double)d_out[i];
                lm += (double)out_m[i] * (double)d_out[i];
            }
            float num = (float)((lp - lm) / (2.0 * (double)eps));
            float ana = d_params[idx];
            float denom = fmaxf(3e-2f, fmaxf(fabsf(num), fabsf(ana)));
            p_errs[k] = fabsf(num - ana) / denom;
        }
        qsort(p_errs, N_CHK, sizeof(float), cmp_float);
        p94_p = p_errs[N_CHK - 2];
    }

    free(x); free(out); free(out_p); free(out_m); free(d_out); free(d_x);
    free(params); free(d_params); free(scratch); free(scratch_tmp);
    *err_x_out = p94_x;
    *err_p_out = p94_p;
    return (p94_x <= 8e-2f) && (p94_p <= 8e-2f);
}

/* ---- Real ARM64 CPU Autoregressive Decode Benchmark (batch=1, T=128 tokens) ---- */
static double benchmark_decode_us_per_token(int n_params, int n_state) {
    float *x = (float *)calloc(SEQ_LEN * D_MODEL, sizeof(float));
    float *out_t = (float *)calloc(D_MODEL, sizeof(float));
    float *params = (float *)calloc((size_t)(n_params > 0 ? n_params : 1), sizeof(float));
    float *state = (float *)calloc((size_t)(n_state > 0 ? n_state : 1), sizeof(float));

    block_init_params(params, 555u);
    uint32_t rng = 12345u;
    for (int i = 0; i < SEQ_LEN * D_MODEL; i++) x[i] = rand_normal(&rng) * 0.5f;

    /* Warmup */
    for (int r = 0; r < 10; r++) {
        block_decode_init(state);
        for (int t = 0; t < SEQ_LEN; t++) {
            block_decode_step(x + t * D_MODEL, t, params, state, out_t);
        }
    }

    const int runs = 150;
    volatile float sink = 0.0f;
    double t0 = now_sec();
    for (int r = 0; r < runs; r++) {
        block_decode_init(state);
        x[0] += 1e-6f;
        for (int t = 0; t < SEQ_LEN; t++) {
            block_decode_step(x + t * D_MODEL, t, params, state, out_t);
            sink += out_t[0];
        }
    }
    double dt = now_sec() - t0;
    (void)sink;

    free(x); free(out_t); free(params); free(state);
    /* Return microseconds per single generated token (per layer) */
    return (dt / (double)(runs * SEQ_LEN)) * 1e6;
}

/* ---- Micro-LM Backbone (Embeddings + 2 Evolved CPU Blocks + Final RMSNorm + LM Head) ---- */
typedef struct {
    int block_n;
    int total_params;
    float *w;
    float *g;
    float *m;
    float *v;

    int off_tok_emb;
    int off_pos_emb;
    int off_block[N_LAYERS];
    int off_lnf;
    int off_head;
} CpuLM;

static void model_init(CpuLM *lm, int block_n) {
    memset(lm, 0, sizeof(*lm));
    lm->block_n = block_n;
    int off = 0;
    lm->off_tok_emb = off; off += VOCAB * D_MODEL;
    lm->off_pos_emb = off; off += SEQ_LEN * D_MODEL;
    for (int l = 0; l < N_LAYERS; l++) {
        lm->off_block[l] = off;
        off += block_n;
    }
    lm->off_lnf = off;  off += D_MODEL;
    lm->off_head = off; off += VOCAB * D_MODEL;
    lm->total_params = off;

    lm->w = (float *)calloc((size_t)off, sizeof(float));
    lm->g = (float *)calloc((size_t)off, sizeof(float));
    lm->m = (float *)calloc((size_t)off, sizeof(float));
    lm->v = (float *)calloc((size_t)off, sizeof(float));

    uint32_t rng = 20261204u;
    for (int i = 0; i < VOCAB * D_MODEL; i++) lm->w[lm->off_tok_emb + i] = rand_normal(&rng) * 0.04f;
    for (int i = 0; i < SEQ_LEN * D_MODEL; i++) lm->w[lm->off_pos_emb + i] = rand_normal(&rng) * 0.02f;
    for (int l = 0; l < N_LAYERS; l++) {
        if (block_n > 0) {
            block_init_params(lm->w + lm->off_block[l], 1000u + (uint32_t)l * 997u);
        }
    }
    for (int d = 0; d < D_MODEL; d++) lm->w[lm->off_lnf + d] = 1.0f;
    for (int i = 0; i < VOCAB * D_MODEL; i++) lm->w[lm->off_head + i] = rand_normal(&rng) * 0.04f;
}

static void model_free(CpuLM *lm) {
    free(lm->w); free(lm->g); free(lm->m); free(lm->v);
}

typedef struct {
    float x_in[N_LAYERS][SEQ_LEN * D_MODEL];
    float blk_out[N_LAYERS][SEQ_LEN * D_MODEL];
    float blk_scratch[N_LAYERS][BLOCK_SCRATCH_FLOATS];
    float x_final_in[SEQ_LEN * D_MODEL];
    float lnf_out[SEQ_LEN * D_MODEL];
    float lnf_inv[SEQ_LEN];
    float logits[SEQ_LEN * VOCAB];
} Activations;

static float forward_backward_seq(
    CpuLM *lm, Activations *a,
    const uint8_t *tokens, int do_backward, float grad_scale
) {
    for (int t = 0; t < SEQ_LEN; t++) {
        int tok = tokens[t] & 127;
        const float *te = lm->w + lm->off_tok_emb + tok * D_MODEL;
        const float *pe = lm->w + lm->off_pos_emb + t * D_MODEL;
        float *dst = a->x_in[0] + t * D_MODEL;
        for (int d = 0; d < D_MODEL; d++) dst[d] = te[d] + pe[d];
    }

    for (int l = 0; l < N_LAYERS; l++) {
        block_forward(a->x_in[l], lm->w + lm->off_block[l], a->blk_out[l], a->blk_scratch[l]);
        float *next = (l + 1 < N_LAYERS) ? a->x_in[l + 1] : a->x_final_in;
        for (int i = 0; i < SEQ_LEN * D_MODEL; i++) {
            next[i] = a->x_in[l][i] + a->blk_out[l][i];
        }
    }

    rmsnorm_forward(a->x_final_in, lm->w + lm->off_lnf, a->lnf_out, a->lnf_inv);

    float loss = 0.0f;
    float d_x[SEQ_LEN * D_MODEL];
    float d_blk_x[SEQ_LEN * D_MODEL];
    float d_lnf_out[SEQ_LEN * D_MODEL];
    if (do_backward) memset(d_lnf_out, 0, sizeof(d_lnf_out));

    const float *head = lm->w + lm->off_head;
    float *d_head = lm->g + lm->off_head;

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *ht = a->lnf_out + t * D_MODEL;
        float *lt = a->logits + t * VOCAB;
        float max_l = -1e30f;
        for (int v = 0; v < VOCAB; v++) {
            const float *hv = head + v * D_MODEL;
            float s = 0.0f;
            for (int d = 0; d < D_MODEL; d++) s += ht[d] * hv[d];
            lt[v] = s;
            if (s > max_l) max_l = s;
        }
        float sum_exp = 0.0f;
        for (int v = 0; v < VOCAB; v++) {
            lt[v] = expf(lt[v] - max_l);
            sum_exp += lt[v];
        }
        float inv_se = 1.0f / sum_exp;
        int target = tokens[t + 1] & 127;
        float p_tgt = lt[target] * inv_se;
        loss -= logf(p_tgt > 1e-10f ? p_tgt : 1e-10f);

        if (do_backward) {
            float *dht = d_lnf_out + t * D_MODEL;
            float scale = grad_scale / (float)SEQ_LEN;
            for (int v = 0; v < VOCAB; v++) {
                float dl = (lt[v] * inv_se - (v == target ? 1.0f : 0.0f)) * scale;
                const float *hv = head + v * D_MODEL;
                float *dhv = d_head + v * D_MODEL;
                for (int d = 0; d < D_MODEL; d++) {
                    dhv[d] += dl * ht[d];
                    dht[d] += dl * hv[d];
                }
            }
        }
    }

    loss /= (float)SEQ_LEN;
    if (!do_backward) return loss;

    memset(d_x, 0, sizeof(d_x));
    rmsnorm_backward(a->x_final_in, lm->w + lm->off_lnf, a->lnf_inv, d_lnf_out, d_x, lm->g + lm->off_lnf);

    for (int l = N_LAYERS - 1; l >= 0; l--) {
        memset(d_blk_x, 0, sizeof(d_blk_x));
        block_backward(
            a->x_in[l], lm->w + lm->off_block[l], a->blk_scratch[l],
            d_x, d_blk_x, lm->g + lm->off_block[l]
        );
        for (int i = 0; i < SEQ_LEN * D_MODEL; i++) {
            d_x[i] += d_blk_x[i];
        }
    }

    for (int t = 0; t < SEQ_LEN; t++) {
        int tok = tokens[t] & 127;
        float *dte = lm->g + lm->off_tok_emb + tok * D_MODEL;
        float *dpe = lm->g + lm->off_pos_emb + t * D_MODEL;
        const float *dxt = d_x + t * D_MODEL;
        for (int d = 0; d < D_MODEL; d++) {
            dte[d] += dxt[d];
            dpe[d] += dxt[d];
        }
    }
    return loss;
}

static void adamw_step(CpuLM *lm, int step, int max_steps) {
    float lr_max = 5e-3f;
    float lr_min = 5e-4f;
    float lr;
    if (step < 15) {
        lr = lr_max * ((float)(step + 1) / 15.0f);
    } else {
        float progress = (float)(step - 15) / (float)(max_steps - 15);
        lr = lr_min + 0.5f * (lr_max - lr_min) * (1.0f + cosf(3.14159265f * progress));
    }

    double norm_sq = 0.0;
    for (int i = 0; i < lm->total_params; i++) norm_sq += (double)lm->g[i] * (double)lm->g[i];
    float norm = (float)sqrt(norm_sq);
    float clip = norm > 1.0f ? (1.0f / norm) : 1.0f;

    const float b1 = 0.9f, b2 = 0.98f, eps = 1e-8f, wd = 0.01f;
    float bc1 = 1.0f - powf(b1, (float)(step + 1));
    float bc2 = 1.0f - powf(b2, (float)(step + 1));

    for (int i = 0; i < lm->total_params; i++) {
        float grad = lm->g[i] * clip;
        lm->m[i] = b1 * lm->m[i] + (1.0f - b1) * grad;
        lm->v[i] = b2 * lm->v[i] + (1.0f - b2) * grad * grad;
        float m_hat = lm->m[i] / bc1;
        float v_hat = lm->v[i] / bc2;
        lm->w[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + wd * lm->w[i]);
    }
}

int main(int argc, char **argv) {
    const char *corpus_path = argc > 1 ? argv[1] : "arena/corpus.txt";
    int steps = argc > 2 ? atoi(argv[2]) : 220;
    int batch_size = 3;

    int n_params = block_num_params();
    int n_state = block_state_floats();
    if (n_params < 0 || n_params > BLOCK_MAX_PARAMS) {
        printf("{\"status\":\"error\",\"gate\":\"param_budget\",\"message\":\"block_num_params=%d exceeds limit %d\"}\n",
               n_params, BLOCK_MAX_PARAMS);
        return 1;
    }
    if (n_state < 0 || n_state > BLOCK_MAX_STATE) {
        printf("{\"status\":\"error\",\"gate\":\"state_budget\",\"message\":\"block_state_floats=%d exceeds limit %d\"}\n",
               n_state, BLOCK_MAX_STATE);
        return 1;
    }

    /* Gate 3: Strict Causality */
    float caus_err = 0.0f;
    if (!verify_causality(n_params, &caus_err)) {
        printf("{\"status\":\"error\",\"gate\":\"causality\",\"message\":\"CAUSALITY VIOLATION: future token leaked (max_diff=%.6g)\"}\n",
               caus_err);
        return 1;
    }

    /* Gate 4: Prefill == Decode Exact Equivalence */
    float eq_err = 0.0f;
    if (!verify_prefill_decode_equiv(n_params, n_state, &eq_err)) {
        printf("{\"status\":\"error\",\"gate\":\"prefill_decode_equiv\",\"message\":\"PREFILL!=DECODE MISMATCH: block_decode_step differs from block_forward (max_diff=%.6g, limit=1e-4)\"}\n",
               eq_err);
        return 1;
    }

    /* Gate 5: Finite-Difference Gradient Check */
    float gx_err = 0.0f, gp_err = 0.0f;
    if (!verify_gradients(n_params, &gx_err, &gp_err)) {
        printf("{\"status\":\"error\",\"gate\":\"gradient_check\",\"message\":\"GRADIENT CHECK FAILED: backward mismatch (p94_err_x=%.4g, p94_err_params=%.4g, limit=0.06)\"}\n",
               gx_err, gp_err);
        return 1;
    }

    FILE *fp = fopen(corpus_path, "rb");
    if (!fp) {
        printf("{\"status\":\"error\",\"gate\":\"io\",\"message\":\"cannot open corpus %s\"}\n", corpus_path);
        return 1;
    }
    fseek(fp, 0, SEEK_END);
    long fsize = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *data = (uint8_t *)malloc((size_t)fsize);
    if (!data || (long)fread(data, 1, (size_t)fsize, fp) != fsize) {
        fclose(fp); free(data);
        printf("{\"status\":\"error\",\"gate\":\"io\",\"message\":\"failed reading corpus\"}\n");
        return 1;
    }
    fclose(fp);

    long train_len = (fsize * 85) / 100;
    long val_start = train_len;
    long val_len = fsize - val_start;

    CpuLM lm;
    model_init(&lm, n_params);
    Activations *act = (Activations *)calloc(1, sizeof(Activations));

    double t_start = now_sec();
    uint32_t batch_rng = 31415926u;
    float last_train_loss = 0.0f;

    for (int step = 0; step < steps; step++) {
        memset(lm.g, 0, (size_t)lm.total_params * sizeof(float));
        float batch_loss = 0.0f;
        for (int b = 0; b < batch_size; b++) {
            long pos = (long)(lcg_next(&batch_rng) % (uint32_t)(train_len - SEQ_LEN - 1));
            float l = forward_backward_seq(&lm, act, data + pos, 1, 1.0f / (float)batch_size);
            if (!isfinite(l)) {
                printf("{\"status\":\"error\",\"gate\":\"stability\",\"message\":\"NaN/Inf loss at step %d\"}\n", step);
                model_free(&lm); free(act); free(data);
                return 1;
            }
            batch_loss += l;
        }
        last_train_loss = batch_loss / (float)batch_size;
        adamw_step(&lm, step, steps);
    }
    double train_sec = now_sec() - t_start;

    /* Evaluate held-out validation loss on 30 deterministic windows of length SEQ_LEN=128 */
    double val_sum = 0.0;
    int val_windows = 30;
    long stride = (val_len - SEQ_LEN - 1) / val_windows;
    if (stride < 1) stride = 1;
    for (int w = 0; w < val_windows; w++) {
        long pos = val_start + ((long)w * stride) % (val_len - SEQ_LEN - 1);
        float vl = forward_backward_seq(&lm, act, data + pos, 0, 0.0f);
        if (!isfinite(vl)) {
            printf("{\"status\":\"error\",\"gate\":\"stability\",\"message\":\"NaN/Inf val loss\"}\n");
            model_free(&lm); free(act); free(data);
            return 1;
        }
        val_sum += (double)vl;
    }
    double val_loss = val_sum / (double)val_windows;
    double decode_us = benchmark_decode_us_per_token(n_params, n_state);
    double decode_tok_s = decode_us > 0.0 ? (1e6 / (decode_us * (double)N_LAYERS)) : 0.0;

    printf(
        "{\"status\":\"ok\",\"name\":\"%s\",\"params\":%d,\"state_floats\":%d,\"val_loss\":%.6f,\"train_loss\":%.6f,\"decode_us\":%.4f,\"decode_tok_s\":%.1f,\"train_sec\":%.3f,\"causality_err\":%.6g,\"equiv_err\":%.6g,\"grad_x_err\":%.5f,\"grad_p_err\":%.5f}\n",
        block_name(), n_params, n_state, val_loss, last_train_loss, decode_us, decode_tok_s,
        train_sec, caus_err, eq_err, gx_err, gp_err
    );

    model_free(&lm);
    free(act);
    free(data);
    return 0;
}
