#include "hydra_block.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB 128
#define MAX_LOOPS 8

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
    for (int i = 0; i < 6; i++) sum += (float)(lcg_next(s) >> 8) / (float)(1u << 24);
    return (sum - 3.0f) * 1.41421356f;
}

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
        for (int d = 0; d < D_MODEL; d++) dxt[d] += dot[d] * g[d] * inv - xt[d] * c;
    }
}

static void lin_fwd(const float *x, const float *W, float *y) {
    for (int t = 0; t < SEQ_LEN; t++) {
        const float *xt = x + t * D_MODEL;
        float *yt = y + t * D_MODEL;
        for (int o = 0; o < D_MODEL; o++) {
            const float *ro = W + o * D_MODEL;
            float s = 0.0f;
            for (int i = 0; i < D_MODEL; i++) s += xt[i] * ro[i];
            yt[o] = s;
        }
    }
}

static void lin_bwd(const float *x, const float *W, const float *dy, float *dx, float *dW) {
    for (int t = 0; t < SEQ_LEN; t++) {
        const float *xt = x + t * D_MODEL;
        const float *dyt = dy + t * D_MODEL;
        float *dxt = dx + t * D_MODEL;
        for (int o = 0; o < D_MODEL; o++) {
            float g = dyt[o];
            const float *ro = W + o * D_MODEL;
            float *dro = dW + o * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) {
                dro[i] += g * xt[i];
                dxt[i] += g * ro[i];
            }
        }
    }
}

/*
 * Huginn / Ouro Looped Sandwich WITH Deep Supervision across every loop k = 1..K:
 *   x_0 = Prelude(tok_emb + pos_emb)
 *   for k = 0..K-1:
 *       cin_k = 0.5 * (h_k + x_0) + loop_emb[k]
 *       h_{k+1} = h_k + (1/sqrt(K)) * Core(cin_k)
 *       // Deep Supervision (Ouro): Coda + RMSNorm + LM Head loss at EVERY loop depth!
 */
typedef struct {
    int block_n;
    int n_loops;
    int total_params;
    float *w, *g, *m, *v;

    int off_tok_emb;
    int off_pos_emb;
    int off_pre_w;
    int off_loop_emb;
    int off_core;
    int off_coda_w;
    int off_lnf;
    int off_head;
} OuroLM;

static void model_init(OuroLM *lm, int block_n, int n_loops) {
    memset(lm, 0, sizeof(*lm));
    lm->block_n = block_n;
    lm->n_loops = n_loops;
    int off = 0;
    lm->off_tok_emb  = off; off += VOCAB * D_MODEL;
    lm->off_pos_emb  = off; off += SEQ_LEN * D_MODEL;
    lm->off_pre_w    = off; off += D_MODEL * D_MODEL;
    lm->off_loop_emb = off; off += n_loops * D_MODEL;
    lm->off_core     = off; off += block_n;
    lm->off_coda_w   = off; off += D_MODEL * D_MODEL;
    lm->off_lnf      = off; off += D_MODEL;
    lm->off_head     = off; off += VOCAB * D_MODEL;
    lm->total_params = off;

    lm->w = (float *)calloc((size_t)off, sizeof(float));
    lm->g = (float *)calloc((size_t)off, sizeof(float));
    lm->m = (float *)calloc((size_t)off, sizeof(float));
    lm->v = (float *)calloc((size_t)off, sizeof(float));

    uint32_t rng = 20261204u;
    float s_d = 1.0f / sqrtf((float)D_MODEL);
    for (int i = 0; i < VOCAB * D_MODEL; i++) lm->w[lm->off_tok_emb + i] = rand_normal(&rng) * 0.05f;
    for (int i = 0; i < SEQ_LEN * D_MODEL; i++) lm->w[lm->off_pos_emb + i] = rand_normal(&rng) * 0.03f;
    for (int i = 0; i < D_MODEL * D_MODEL; i++) {
        lm->w[lm->off_pre_w + i]  = rand_normal(&rng) * s_d * 0.3f;
        lm->w[lm->off_coda_w + i] = rand_normal(&rng) * s_d * 0.3f;
    }
    for (int d = 0; d < D_MODEL; d++) {
        lm->w[lm->off_pre_w + d * D_MODEL + d]  += 0.8f;
        lm->w[lm->off_coda_w + d * D_MODEL + d] += 0.8f;
    }
    for (int i = 0; i < n_loops * D_MODEL; i++) lm->w[lm->off_loop_emb + i] = rand_normal(&rng) * 0.03f;
    if (block_n > 0) block_init_params(lm->w + lm->off_core, 1000u);
    for (int d = 0; d < D_MODEL; d++) lm->w[lm->off_lnf + d] = 1.0f;
    for (int i = 0; i < VOCAB * D_MODEL; i++) lm->w[lm->off_head + i] = rand_normal(&rng) * 0.04f;
}

static void model_free(OuroLM *lm) {
    free(lm->w); free(lm->g); free(lm->m); free(lm->v);
}

typedef struct {
    float emb[SEQ_LEN * D_MODEL];
    float x0[SEQ_LEN * D_MODEL];
    float h_state[MAX_LOOPS + 1][SEQ_LEN * D_MODEL];
    float core_in[MAX_LOOPS][SEQ_LEN * D_MODEL];
    float core_out[MAX_LOOPS][SEQ_LEN * D_MODEL];
    float core_scratch[MAX_LOOPS][BLOCK_SCRATCH_FLOATS];
    float coda_out[MAX_LOOPS][SEQ_LEN * D_MODEL];
    float lnf_out[MAX_LOOPS][SEQ_LEN * D_MODEL];
    float lnf_inv[MAX_LOOPS][SEQ_LEN];
    float logits[SEQ_LEN * VOCAB];
} OuroActs;

static float head_loss_and_bwd(
    OuroLM *lm, const float *h_in,
    float *coda_out, float *lnf_out, float *lnf_inv, float *logits,
    const uint8_t *tokens, int do_backward, float grad_scale,
    float *d_h_accum, int *ans_ok, int *ans_tot
) {
    lin_fwd(h_in, lm->w + lm->off_coda_w, coda_out);
    rmsnorm_forward(coda_out, lm->w + lm->off_lnf, lnf_out, lnf_inv);

    float loss = 0.0f;
    float d_lnf_out[SEQ_LEN * D_MODEL];
    if (do_backward) memset(d_lnf_out, 0, sizeof(d_lnf_out));
    const float *head = lm->w + lm->off_head;
    float *d_head = lm->g + lm->off_head;

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *ht = lnf_out + t * D_MODEL;
        float *lt = logits + t * VOCAB;
        float max_l = -1e30f;
        int best_v = 0;
        for (int v = 0; v < VOCAB; v++) {
            const float *hv = head + v * D_MODEL;
            float s = 0.0f;
            for (int d = 0; d < D_MODEL; d++) s += ht[d] * hv[d];
            lt[v] = s;
            if (s > max_l) { max_l = s; best_v = v; }
        }
        float sum_exp = 0.0f;
        for (int v = 0; v < VOCAB; v++) { lt[v] = expf(lt[v] - max_l); sum_exp += lt[v]; }
        float inv_se = 1.0f / sum_exp;
        int target = tokens[t + 1] & 127;
        float p_tgt = lt[target] * inv_se;

        int is_ans = (t >= 2 && tokens[t] == '=' && tokens[t - 2] == '?' && target >= '0' && target <= '9');
        float weight = is_ans ? 6.0f : 1.0f;
        loss -= logf(p_tgt > 1e-10f ? p_tgt : 1e-10f);

        if (is_ans && ans_tot && ans_ok) {
            (*ans_tot)++;
            if (best_v == target) (*ans_ok)++;
        }

        if (do_backward) {
            float *dht = d_lnf_out + t * D_MODEL;
            float scale = (grad_scale * weight) / (float)SEQ_LEN;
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
    if (do_backward && d_h_accum) {
        float d_coda[SEQ_LEN * D_MODEL];
        memset(d_coda, 0, sizeof(d_coda));
        rmsnorm_backward(coda_out, lm->w + lm->off_lnf, lnf_inv, d_lnf_out, d_coda, lm->g + lm->off_lnf);
        lin_bwd(h_in, lm->w + lm->off_coda_w, d_coda, d_h_accum, lm->g + lm->off_coda_w);
    }
    return loss;
}

static float forward_backward_seq(
    OuroLM *lm, OuroActs *a,
    const uint8_t *tokens, int do_backward, float grad_scale,
    int deep_sup, int *ans_ok_per_loop, int *ans_tot_per_loop
) {
    const int K = lm->n_loops;
    const float rscale = 1.0f / sqrtf((float)K);

    for (int t = 0; t < SEQ_LEN; t++) {
        int tok = tokens[t] & 127;
        const float *te = lm->w + lm->off_tok_emb + tok * D_MODEL;
        const float *pe = lm->w + lm->off_pos_emb + t * D_MODEL;
        float *dst = a->emb + t * D_MODEL;
        for (int d = 0; d < D_MODEL; d++) dst[d] = te[d] + pe[d];
    }

    lin_fwd(a->emb, lm->w + lm->off_pre_w, a->x0);
    memcpy(a->h_state[0], a->x0, sizeof(a->x0));

    const float *core_w = lm->w + lm->off_core;
    for (int k = 0; k < K; k++) {
        const float *le = lm->w + lm->off_loop_emb + k * D_MODEL;
        for (int t = 0; t < SEQ_LEN; t++) {
            const float *hk = a->h_state[k] + t * D_MODEL;
            const float *x0t = a->x0 + t * D_MODEL;
            float *cin = a->core_in[k] + t * D_MODEL;
            for (int d = 0; d < D_MODEL; d++) cin[d] = 0.5f * (hk[d] + x0t[d]) + le[d];
        }
        block_forward(a->core_in[k], core_w, a->core_out[k], a->core_scratch[k]);
        for (int i = 0; i < SEQ_LEN * D_MODEL; i++) {
            a->h_state[k + 1][i] = a->h_state[k][i] + rscale * a->core_out[k][i];
        }
    }

    if (!do_backward) {
        /* Measure accuracy at EVERY loop depth k = 1..K during validation! */
        float final_loss = 0.0f;
        for (int k = 0; k < K; k++) {
            int *ok_p  = ans_ok_per_loop ? (ans_ok_per_loop + k) : NULL;
            int *tot_p = ans_tot_per_loop ? (ans_tot_per_loop + k) : NULL;
            float lk = head_loss_and_bwd(
                lm, a->h_state[k + 1], a->coda_out[k], a->lnf_out[k], a->lnf_inv[k],
                a->logits, tokens, 0, 0.0f, NULL, ok_p, tot_p
            );
            if (k == K - 1) final_loss = lk;
        }
        return final_loss;
    }

    /* Backward with optional Ouro Deep Supervision across loops 1..K! */
    float d_h[SEQ_LEN * D_MODEL];
    float d_x0[SEQ_LEN * D_MODEL];
    float d_core_out[SEQ_LEN * D_MODEL];
    float d_cin[SEQ_LEN * D_MODEL];
    float d_emb[SEQ_LEN * D_MODEL];
    memset(d_h, 0, sizeof(d_h));
    memset(d_x0, 0, sizeof(d_x0));

    float final_loss = 0.0f;
    float *d_core = lm->g + lm->off_core;
    /* Normalize deep supervision weights so total gradient magnitude stays constant */
    float w_sum = 1.0f + (deep_sup && K > 1 ? 0.35f * (float)(K - 1) : 0.0f);

    for (int k = K - 1; k >= 0; k--) {
        if (k == K - 1 || deep_sup) {
            float lw = (k == K - 1 ? 1.0f : 0.35f) / w_sum;
            float lk = head_loss_and_bwd(
                lm, a->h_state[k + 1], a->coda_out[k], a->lnf_out[k], a->lnf_inv[k],
                a->logits, tokens, 1, grad_scale * lw, d_h, NULL, NULL
            );
            if (k == K - 1) final_loss = lk;
        }

        for (int i = 0; i < SEQ_LEN * D_MODEL; i++) d_core_out[i] = d_h[i] * rscale;
        memset(d_cin, 0, sizeof(d_cin));
        block_backward(a->core_in[k], core_w, a->core_scratch[k], d_core_out, d_cin, d_core);
        float *dle = lm->g + lm->off_loop_emb + k * D_MODEL;
        for (int t = 0; t < SEQ_LEN; t++) {
            const float *dc = d_cin + t * D_MODEL;
            float *dh = d_h + t * D_MODEL;
            float *dx0 = d_x0 + t * D_MODEL;
            for (int d = 0; d < D_MODEL; d++) {
                dle[d] += dc[d];
                dh[d] += 0.5f * dc[d];
                dx0[d] += 0.5f * dc[d];
            }
        }
    }
    for (int i = 0; i < SEQ_LEN * D_MODEL; i++) d_x0[i] += d_h[i];

    memset(d_emb, 0, sizeof(d_emb));
    lin_bwd(a->emb, lm->w + lm->off_pre_w, d_x0, d_emb, lm->g + lm->off_pre_w);

    for (int t = 0; t < SEQ_LEN; t++) {
        int tok = tokens[t] & 127;
        float *dte = lm->g + lm->off_tok_emb + tok * D_MODEL;
        float *dpe = lm->g + lm->off_pos_emb + t * D_MODEL;
        const float *det = d_emb + t * D_MODEL;
        for (int d = 0; d < D_MODEL; d++) {
            dte[d] += det[d];
            dpe[d] += det[d];
        }
    }
    return final_loss;
}

static void adamw_step(OuroLM *lm, int step, int max_steps) {
    float lr_max = 5e-3f, lr_min = 5e-4f;
    float lr = (step < 20)
        ? lr_max * ((float)(step + 1) / 20.0f)
        : lr_min + 0.5f * (lr_max - lr_min) * (1.0f + cosf(3.14159265f * (float)(step - 20) / (float)(max_steps - 20)));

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
        lm->w[i] -= lr * ((lm->m[i] / bc1) / (sqrtf(lm->v[i] / bc2) + eps) + wd * lm->w[i]);
    }
}

int main(int argc, char **argv) {
    const char *corpus_path = argc > 1 ? argv[1] : "data/reasoning_corpus.txt";
    int n_loops = argc > 2 ? atoi(argv[2]) : 2;
    int steps   = argc > 3 ? atoi(argv[3]) : 500;
    int deep_sup = argc > 4 ? atoi(argv[4]) : 1; /* Deep Supervision ON by default! */

    FILE *fp = fopen(corpus_path, "rb");
    if (!fp) return 1;
    fseek(fp, 0, SEEK_END);
    long fsize = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *data = (uint8_t *)malloc((size_t)fsize);
    if (!data || (long)fread(data, 1, (size_t)fsize, fp) != fsize) return 1;
    fclose(fp);

    long train_len = (fsize * 85) / 100;
    long val_start = train_len;
    long val_len = fsize - val_start;

    int n_params = block_num_params();
    OuroLM lm;
    model_init(&lm, n_params, n_loops);
    OuroActs *act = (OuroActs *)calloc(1, sizeof(OuroActs));

    double t0 = now_sec();
    uint32_t rng = 31415926u;
    int batch_size = 4;
    for (int step = 0; step < steps; step++) {
        memset(lm.g, 0, (size_t)lm.total_params * sizeof(float));
        for (int b = 0; b < batch_size; b++) {
            long pos = (long)(lcg_next(&rng) % (uint32_t)(train_len - SEQ_LEN - 1));
            forward_backward_seq(&lm, act, data + pos, 1, 1.0f / (float)batch_size, deep_sup, NULL, NULL);
        }
        adamw_step(&lm, step, steps);
    }
    double train_sec = now_sec() - t0;

    double val_sum = 0.0;
    int ans_ok[MAX_LOOPS] = {0};
    int ans_tot[MAX_LOOPS] = {0};
    int val_windows = 80;
    long stride = (val_len - SEQ_LEN - 1) / val_windows;
    for (int w = 0; w < val_windows; w++) {
        long pos = val_start + ((long)w * stride) % (val_len - SEQ_LEN - 1);
        val_sum += (double)forward_backward_seq(&lm, act, data + pos, 0, 0.0f, deep_sup, ans_ok, ans_tot);
    }
    double val_loss = val_sum / (double)val_windows;
    double final_acc = ans_tot[n_loops - 1] > 0
        ? (100.0 * (double)ans_ok[n_loops - 1] / (double)ans_tot[n_loops - 1])
        : 0.0;

    printf(
        "{\"name\":\"%s\",\"loops\":%d,\"deep_sup\":%d,\"core_params\":%d,\"val_loss\":%.4f,\"ans_acc_pct\":%.1f,\"ans_ok\":%d,\"ans_tot\":%d,\"acc_by_loop\":[",
        block_name(), n_loops, deep_sup, n_params, val_loss, final_acc,
        ans_ok[n_loops - 1], ans_tot[n_loops - 1]
    );
    for (int k = 0; k < n_loops; k++) {
        double ak = ans_tot[k] > 0 ? (100.0 * (double)ans_ok[k] / (double)ans_tot[k]) : 0.0;
        printf("%s%.1f", k > 0 ? "," : "", ak);
    }
    printf("],\"train_sec\":%.2f}\n", train_sec);

    model_free(&lm);
    free(act);
    free(data);
    return 0;
}
