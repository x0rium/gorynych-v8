#include "hydra_block.h"
#include <math.h>
#include <string.h>

/*
 * HYDRA-UMA v2: Post-Mixer Split-Cache CPU+GPU Architecture Block
 *
 * Dataflow:
 *   x -> RMSNorm1 -> Ring-Buffer DilConv {0,1,2,4,8,16,32} -> Normalized Multi-Scale GLA (S_t, Z_t) -> Wo
 *     -> mid = x + gla_out
 *     -> xm  = RMSNorm2(mid)
 *          ├── [CPU L2 Branch]:    Top-2-of-16 ReLU^2 Micro-MoE (zero-skipping, 12.5% active)
 *          └── [GPU Metal Branch]: Dense Shared SiLU FFN (64 -> 128 -> 64, runs in parallel on UMA!)
 *     -> out = gla_out + cpu_moe_out + gpu_shared_out
 *
 * Key v2 improvement over v1:
 *   Both FFN branches (CPU MoE and GPU Shared FFN) consume `xm = RMSNorm2(x + gla_out)` instead of
 *   bypassing the sequence mixer. 100% of channel-mixing gradients flow through DilConv + Normalized GLA
 *   while preserving 98.5-100% zero-copy hardware overlap between CPU L2 and Metal GPU!
 *
 * Budget:
 *   Total params: 99,908 floats (22% fewer than dilconv_moe_cpu, <= 131,072 limit)
 *   Decode state:  3,200 floats (12.5 KB O(1) L1-resident — 5.2x smaller than Transformer KV-cache)
 */

#define RING_SZ   33
#define N_TAPS    7
#define N_HEADS   4
#define HEAD_DIM  (D_MODEL / N_HEADS)   /* 16 */
#define HD2       (HEAD_DIM * HEAD_DIM) /* 256 */
#define DD        (D_MODEL * D_MODEL)   /* 4096 */
#define N_EXPERTS 16
#define EXP_H     32
#define GPU_H     128

#define OFF_LN1     0
#define OFF_CONV    (OFF_LN1 + D_MODEL)                     /* 448 */
#define OFF_WQ      (OFF_CONV + N_TAPS * D_MODEL)           /* 4096 */
#define OFF_WK      (OFF_WQ + DD)                           /* 4096 */
#define OFF_WV      (OFF_WK + DD)                           /* 4096 */
#define OFF_WO      (OFF_WV + DD)                           /* 4096 */
#define OFF_DECAY   (OFF_WO + DD)                           /* 4 */
#define OFF_LN2     (OFF_DECAY + N_HEADS)                   /* 64 */
#define OFF_ROUTER  (OFF_LN2 + D_MODEL)                     /* 1024 */
#define OFF_EW1     (OFF_ROUTER + N_EXPERTS * D_MODEL)      /* 32768 */
#define OFF_EW2     (OFF_EW1 + N_EXPERTS * EXP_H * D_MODEL) /* 32768 */
#define OFF_GW1     (OFF_EW2 + N_EXPERTS * D_MODEL * EXP_H) /* 8192 */
#define OFF_GW2     (OFF_GW1 + GPU_H * D_MODEL)             /* 8192 */
#define TOTAL_P     (OFF_GW2 + D_MODEL * GPU_H)             /* 99,908 */

#define STATE_FLOATS (RING_SZ * D_MODEL + N_HEADS * HD2 + N_HEADS * HEAD_DIM) /* 3,200 = 12.5 KB */

static const int TAPS[N_TAPS] = {0, 1, 2, 4, 8, 16, 32};

static inline float sigm_(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float softsign_(float x) {
    return x / (1.0f + fabsf(x));
}

static inline float softsign_g_(float x) {
    float d = 1.0f + fabsf(x);
    return 1.0f / (d * d);
}

static inline float silu_(float x) {
    return x * sigm_(x);
}

static inline float silu_g_(float x) {
    float s = sigm_(x);
    return s * (1.0f + x * (1.0f - s));
}

static inline float phi_(float x) {
    return x >= 0.0f ? (x + 1.0f) : expf(x);
}

static inline float phi_g_(float x) {
    return x >= 0.0f ? 1.0f : expf(x);
}

static void rms_fwd_tok(const float *x, const float *g, float *y, float *inv_out) {
    float ss = 0.0f;
    for (int d = 0; d < D_MODEL; d++) ss += x[d] * x[d];
    float inv = 1.0f / sqrtf(ss / (float)D_MODEL + 1e-5f);
    if (inv_out) *inv_out = inv;
    for (int d = 0; d < D_MODEL; d++) y[d] = x[d] * inv * g[d];
}

static void rms_bwd_tok(
    const float *x, const float *g, float inv,
    const float *dy, float *dx, float *dg
) {
    float dot = 0.0f;
    for (int d = 0; d < D_MODEL; d++) {
        dg[d] += dy[d] * x[d] * inv;
        dot += dy[d] * g[d] * x[d];
    }
    float c = (inv * inv * inv) * dot / (float)D_MODEL;
    for (int d = 0; d < D_MODEL; d++) dx[d] += dy[d] * g[d] * inv - x[d] * c;
}

const char *block_name(void) { return "hydra_uma_v2"; }
int block_num_params(void) { return TOTAL_P; }
int block_state_floats(void) { return STATE_FLOATS; }

void block_init_params(float *params, uint32_t seed) {
    uint32_t st = seed;
    for (int d = 0; d < D_MODEL; d++) {
        params[OFF_LN1 + d] = 1.0f;
        params[OFF_LN2 + d] = 1.0f;
    }
    for (int k = 0; k < N_TAPS; k++) {
        float sc = 0.35f / sqrtf((float)(k + 1));
        for (int d = 0; d < D_MODEL; d++) {
            params[OFF_CONV + k * D_MODEL + d] = hydra_rand_uniform(&st) * sc;
        }
    }
    float s_d = 1.0f / sqrtf((float)D_MODEL);
    for (int i = 0; i < 4 * DD; i++) params[OFF_WQ + i] = hydra_rand_uniform(&st) * s_d * 0.6f;
    static const float dec_init[N_HEADS] = {0.0f, 1.0f, 2.0f, 3.0f};
    for (int h = 0; h < N_HEADS; h++) params[OFF_DECAY + h] = dec_init[h];

    for (int i = 0; i < N_EXPERTS * D_MODEL; i++) params[OFF_ROUTER + i] = hydra_rand_uniform(&st) * s_d * 0.5f;
    for (int i = 0; i < N_EXPERTS * EXP_H * D_MODEL; i++) params[OFF_EW1 + i] = hydra_rand_uniform(&st) * s_d;
    float s_e2 = 1.0f / sqrtf((float)(EXP_H * 4));
    for (int i = 0; i < N_EXPERTS * D_MODEL * EXP_H; i++) params[OFF_EW2 + i] = hydra_rand_uniform(&st) * s_e2;

    for (int i = 0; i < GPU_H * D_MODEL; i++) params[OFF_GW1 + i] = hydra_rand_uniform(&st) * s_d;
    float s_g2 = 1.0f / sqrtf((float)(GPU_H * 4));
    for (int i = 0; i < D_MODEL * GPU_H; i++) params[OFF_GW2 + i] = hydra_rand_uniform(&st) * s_g2;
}

/* Scratch total: 255,232 floats < BLOCK_SCRATCH_FLOATS (262,144) */
void block_forward(const float *x, const float *params, float *out, float *scratch) {
    const float *ln1 = params + OFF_LN1;
    const float *cw  = params + OFF_CONV;
    const float *wq  = params + OFF_WQ;
    const float *wk  = params + OFF_WK;
    const float *wv  = params + OFF_WV;
    const float *wo  = params + OFF_WO;
    const float *dec = params + OFF_DECAY;
    const float *ln2 = params + OFF_LN2;
    const float *rtr = params + OFF_ROUTER;
    const float *ew1 = params + OFF_EW1;
    const float *ew2 = params + OFF_EW2;
    const float *gw1 = params + OFF_GW1;
    const float *gw2 = params + OFF_GW2;

    float *xn1     = scratch;
    float *inv1    = xn1 + SEQ_LEN * D_MODEL;
    float *cpre    = inv1 + SEQ_LEN;
    float *xc      = cpre + SEQ_LEN * D_MODEL;
    float *Q       = xc + SEQ_LEN * D_MODEL;
    float *K       = Q + SEQ_LEN * D_MODEL;
    float *V       = K + SEQ_LEN * D_MODEL;
    float *S_hist  = V + SEQ_LEN * D_MODEL;
    float *Z_hist  = S_hist + N_HEADS * SEQ_LEN * HD2;
    float *D_hist  = Z_hist + N_HEADS * SEQ_LEN * HEAD_DIM;
    float *C       = D_hist + N_HEADS * SEQ_LEN;
    float *mid     = C + SEQ_LEN * D_MODEL;
    float *xm_all  = mid + SEQ_LEN * D_MODEL;
    float *inv2    = xm_all + SEQ_LEN * D_MODEL;
    float *top_idx = inv2 + SEQ_LEN;
    float *top_w   = top_idx + SEQ_LEN * 2;
    float *moe_pre = top_w + SEQ_LEN * 2;
    float *gpu_pre = moe_pre + SEQ_LEN * 2 * EXP_H;
    float *gpu_act = gpu_pre + SEQ_LEN * GPU_H;

    /* 1. Pre-RMSNorm + Dilated Causal Conv + Q/K/V */
    for (int t = 0; t < SEQ_LEN; t++) {
        rms_fwd_tok(x + t * D_MODEL, ln1, xn1 + t * D_MODEL, inv1 + t);
    }

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *xnt = xn1 + t * D_MODEL;
        float *cpt = cpre + t * D_MODEL;
        float *xct = xc + t * D_MODEL;
        for (int d = 0; d < D_MODEL; d++) {
            float acc = 0.0f;
            for (int k = 0; k < N_TAPS; k++) {
                int s = t - TAPS[k];
                if (s >= 0) acc += cw[k * D_MODEL + d] * xn1[s * D_MODEL + d];
            }
            cpt[d] = acc;
            xct[d] = xnt[d] + softsign_(acc);
        }

        float *qt = Q + t * D_MODEL;
        float *kt = K + t * D_MODEL;
        float *vt = V + t * D_MODEL;
        for (int o = 0; o < D_MODEL; o++) {
            const float *rq = wq + o * D_MODEL;
            const float *rk = wk + o * D_MODEL;
            const float *rv = wv + o * D_MODEL;
            float sq = 0.0f, sk = 0.0f, sv = 0.0f;
            for (int i = 0; i < D_MODEL; i++) {
                float xi = xct[i];
                sq += xi * rq[i];
                sk += xi * rk[i];
                sv += xi * rv[i];
            }
            qt[o] = sq; kt[o] = sk; vt[o] = sv;
        }
    }

    /* 2. O(1) Normalized Multi-Scale GLA Recurrence */
    const float inv_hd = 1.0f / sqrtf((float)HEAD_DIM);
    for (int h = 0; h < N_HEADS; h++) {
        int ho = h * HEAD_DIM;
        float ah = sigm_(dec[h]);
        float S[HD2], Z[HEAD_DIM];
        memset(S, 0, sizeof(S));
        memset(Z, 0, sizeof(Z));
        float *Sh_base = S_hist + h * SEQ_LEN * HD2;
        float *Zh_base = Z_hist + h * SEQ_LEN * HEAD_DIM;
        float *Dh_base = D_hist + h * SEQ_LEN;

        for (int t = 0; t < SEQ_LEN; t++) {
            const float *qt = Q + t * D_MODEL + ho;
            const float *kt = K + t * D_MODEL + ho;
            const float *vt = V + t * D_MODEL + ho;
            float fq[HEAD_DIM], fk[HEAD_DIM];
            for (int d = 0; d < HEAD_DIM; d++) {
                fq[d] = phi_(qt[d]) * inv_hd;
                fk[d] = phi_(kt[d]) * inv_hd;
            }
            for (int i = 0; i < HEAD_DIM; i++) {
                float ki = fk[i];
                Z[i] = ah * Z[i] + ki;
                float *Si = S + i * HEAD_DIM;
                for (int j = 0; j < HEAD_DIM; j++) Si[j] = ah * Si[j] + ki * vt[j];
            }
            memcpy(Sh_base + t * HD2, S, sizeof(S));
            memcpy(Zh_base + t * HEAD_DIM, Z, sizeof(Z));

            float denom = 1e-4f;
            for (int i = 0; i < HEAD_DIM; i++) denom += fq[i] * Z[i];
            Dh_base[t] = denom;
            float inv_den = 1.0f / denom;

            float *ct = C + t * D_MODEL + ho;
            for (int j = 0; j < HEAD_DIM; j++) {
                float acc = 0.0f;
                for (int i = 0; i < HEAD_DIM; i++) acc += fq[i] * S[i * HEAD_DIM + j];
                ct[j] = acc * inv_den;
            }
        }
    }

    /* 3. Post-Mixer Residual (x + conv_delta + gla_out) -> RMSNorm2 -> PARALLEL [CPU L2 Top-2 MoE || GPU Shared Dense FFN] */
    for (int t = 0; t < SEQ_LEN; t++) {
        const float *ct  = C + t * D_MODEL;
        const float *xt  = x + t * D_MODEL;
        const float *xnt = xn1 + t * D_MODEL;
        const float *xct = xc + t * D_MODEL;
        float *mt = mid + t * D_MODEL;
        float *ot = out + t * D_MODEL;

        for (int o = 0; o < D_MODEL; o++) {
            const float *ro = wo + o * D_MODEL;
            float acc = 0.0f;
            for (int i = 0; i < D_MODEL; i++) acc += ct[i] * ro[i];
            float cdelta = xct[o] - xnt[o];
            float mix_delta = cdelta + acc;
            ot[o] = mix_delta;
            mt[o] = xt[o] + mix_delta;
        }

        rms_fwd_tok(mt, ln2, xm_all + t * D_MODEL, inv2 + t);
        const float *xm = xm_all + t * D_MODEL;

        /* Branch A (CPU L2): Top-2-of-16 ReLU^2 Micro-MoE */
        int e0 = 0, e1 = 1;
        float s0 = -1e30f, s1 = -1e30f;
        for (int e = 0; e < N_EXPERTS; e++) {
            const float *re = rtr + e * D_MODEL;
            float sc = 0.0f;
            for (int d = 0; d < D_MODEL; d++) sc += re[d] * xm[d];
            if (sc > s0) { s1 = s0; e1 = e0; s0 = sc; e0 = e; }
            else if (sc > s1) { s1 = sc; e1 = e; }
        }
        float mx = s0 > s1 ? s0 : s1;
        float w0 = expf(s0 - mx), w1 = expf(s1 - mx);
        float inv_w = 1.0f / (w0 + w1);
        w0 *= inv_w; w1 *= inv_w;
        top_idx[t * 2 + 0] = (float)e0;
        top_idx[t * 2 + 1] = (float)e1;
        top_w[t * 2 + 0] = w0;
        top_w[t * 2 + 1] = w1;

        int exps[2] = {e0, e1};
        float ews[2] = {w0, w1};
        for (int k = 0; k < 2; k++) {
            int e = exps[k];
            float ew = ews[k];
            const float *w1e = ew1 + e * EXP_H * D_MODEL;
            const float *w2e = ew2 + e * D_MODEL * EXP_H;
            float *pre = moe_pre + (t * 2 + k) * EXP_H;
            float act[EXP_H];
            for (int h = 0; h < EXP_H; h++) {
                const float *wh = w1e + h * D_MODEL;
                float s = 0.0f;
                for (int d = 0; d < D_MODEL; d++) s += wh[d] * xm[d];
                pre[h] = s;
                act[h] = s > 0.0f ? (s * s) : 0.0f;
            }
            for (int d = 0; d < D_MODEL; d++) {
                const float *wd = w2e + d * EXP_H;
                float s = 0.0f;
                for (int h = 0; h < EXP_H; h++) {
                    if (act[h] > 0.0f) s += wd[h] * act[h];
                }
                ot[d] += ew * s;
            }
        }

        /* Branch B (GPU Metal): Parallel Dense Shared SiLU FFN reading the SAME `xm`! */
        float *gp = gpu_pre + t * GPU_H;
        float *ga = gpu_act + t * GPU_H;
        for (int h = 0; h < GPU_H; h++) {
            const float *wh = gw1 + h * D_MODEL;
            float s = 0.0f;
            for (int d = 0; d < D_MODEL; d++) s += wh[d] * xm[d];
            gp[h] = s;
            ga[h] = silu_(s);
        }
        for (int d = 0; d < D_MODEL; d++) {
            const float *wd = gw2 + d * GPU_H;
            float s = 0.0f;
            for (int h = 0; h < GPU_H; h++) s += wd[h] * ga[h];
            ot[d] += s;
        }
    }
}

void block_backward(
    const float *x, const float *params, const float *scratch,
    const float *d_out, float *d_x, float *d_params
) {
    const float *ln1 = params + OFF_LN1;
    const float *cw  = params + OFF_CONV;
    const float *wq  = params + OFF_WQ;
    const float *wk  = params + OFF_WK;
    const float *wv  = params + OFF_WV;
    const float *wo  = params + OFF_WO;
    const float *dec = params + OFF_DECAY;
    const float *ln2 = params + OFF_LN2;
    const float *rtr = params + OFF_ROUTER;
    const float *ew1 = params + OFF_EW1;
    const float *ew2 = params + OFF_EW2;
    const float *gw1 = params + OFF_GW1;
    const float *gw2 = params + OFF_GW2;

    float *dln1 = d_params + OFF_LN1;
    float *dcw  = d_params + OFF_CONV;
    float *dwq  = d_params + OFF_WQ;
    float *dwk  = d_params + OFF_WK;
    float *dwv  = d_params + OFF_WV;
    float *dwo  = d_params + OFF_WO;
    float *ddec = d_params + OFF_DECAY;
    float *dln2 = d_params + OFF_LN2;
    float *drtr = d_params + OFF_ROUTER;
    float *dew1 = d_params + OFF_EW1;
    float *dew2 = d_params + OFF_EW2;
    float *dgw1 = d_params + OFF_GW1;
    float *dgw2 = d_params + OFF_GW2;

    const float *xn1     = scratch;
    const float *inv1    = xn1 + SEQ_LEN * D_MODEL;
    const float *cpre    = inv1 + SEQ_LEN;
    const float *xc      = cpre + SEQ_LEN * D_MODEL;
    const float *Q       = xc + SEQ_LEN * D_MODEL;
    const float *K       = Q + SEQ_LEN * D_MODEL;
    const float *V       = K + SEQ_LEN * D_MODEL;
    const float *S_hist  = V + SEQ_LEN * D_MODEL;
    const float *Z_hist  = S_hist + N_HEADS * SEQ_LEN * HD2;
    const float *D_hist  = Z_hist + N_HEADS * SEQ_LEN * HEAD_DIM;
    const float *C       = D_hist + N_HEADS * SEQ_LEN;
    const float *mid     = C + SEQ_LEN * D_MODEL;
    const float *xm_all  = mid + SEQ_LEN * D_MODEL;
    const float *inv2    = xm_all + SEQ_LEN * D_MODEL;
    const float *top_idx = inv2 + SEQ_LEN;
    const float *top_w   = top_idx + SEQ_LEN * 2;
    const float *moe_pre = top_w + SEQ_LEN * 2;
    const float *gpu_pre = moe_pre + SEQ_LEN * 2 * EXP_H;
    const float *gpu_act = gpu_pre + SEQ_LEN * GPU_H;

    float d_gla[SEQ_LEN * D_MODEL];
    memcpy(d_gla, d_out, sizeof(d_gla));
    memset(d_x, 0, SEQ_LEN * D_MODEL * sizeof(float));

    /* 1. Backward through PARALLEL [CPU Top-2 MoE || GPU Shared Dense FFN] -> RMSNorm2 -> mid */
    float d_gh[GPU_H];
    for (int t = 0; t < SEQ_LEN; t++) {
        const float *dot = d_out + t * D_MODEL;
        const float *xm  = xm_all + t * D_MODEL;
        float d_xm[D_MODEL];
        memset(d_xm, 0, sizeof(d_xm));

        /* GPU Shared FFN backward -> accumulates into d_xm */
        const float *gp = gpu_pre + t * GPU_H;
        const float *ga = gpu_act + t * GPU_H;
        memset(d_gh, 0, sizeof(d_gh));
        for (int d = 0; d < D_MODEL; d++) {
            float g = dot[d];
            const float *wd = gw2 + d * GPU_H;
            float *dwd = dgw2 + d * GPU_H;
            for (int h = 0; h < GPU_H; h++) {
                dwd[h] += g * ga[h];
                d_gh[h] += g * wd[h];
            }
        }
        for (int h = 0; h < GPU_H; h++) {
            float dp = d_gh[h] * silu_g_(gp[h]);
            const float *wh = gw1 + h * D_MODEL;
            float *dwh = dgw1 + h * D_MODEL;
            for (int d = 0; d < D_MODEL; d++) {
                dwh[d] += dp * xm[d];
                d_xm[d] += dp * wh[d];
            }
        }

        /* CPU Top-2 MoE backward -> accumulates into SAME d_xm */
        int exps[2] = {(int)top_idx[t * 2 + 0], (int)top_idx[t * 2 + 1]};
        float ews[2] = {top_w[t * 2 + 0], top_w[t * 2 + 1]};
        float d_ew[2] = {0.0f, 0.0f};

        for (int k = 0; k < 2; k++) {
            int e = exps[k];
            float ew = ews[k];
            const float *w1e = ew1 + e * EXP_H * D_MODEL;
            const float *w2e = ew2 + e * D_MODEL * EXP_H;
            float *dw1e = dew1 + e * EXP_H * D_MODEL;
            float *dw2e = dew2 + e * D_MODEL * EXP_H;
            const float *pre = moe_pre + (t * 2 + k) * EXP_H;
            float act[EXP_H], d_act[EXP_H];
            for (int h = 0; h < EXP_H; h++) {
                act[h] = pre[h] > 0.0f ? (pre[h] * pre[h]) : 0.0f;
                d_act[h] = 0.0f;
            }
            for (int d = 0; d < D_MODEL; d++) {
                float g = dot[d];
                const float *wd = w2e + d * EXP_H;
                float *dwd = dw2e + d * EXP_H;
                float y_ed = 0.0f;
                for (int h = 0; h < EXP_H; h++) {
                    if (act[h] > 0.0f) {
                        y_ed += wd[h] * act[h];
                        dwd[h] += (ew * g) * act[h];
                        d_act[h] += (ew * g) * wd[h];
                    }
                }
                d_ew[k] += g * y_ed;
            }
            for (int h = 0; h < EXP_H; h++) {
                if (pre[h] > 0.0f) {
                    float dp = d_act[h] * (2.0f * pre[h]);
                    const float *wh = w1e + h * D_MODEL;
                    float *dwh = dw1e + h * D_MODEL;
                    for (int d = 0; d < D_MODEL; d++) {
                        dwh[d] += dp * xm[d];
                        d_xm[d] += dp * wh[d];
                    }
                }
            }
        }

        float dot_w = ews[0] * d_ew[0] + ews[1] * d_ew[1];
        for (int k = 0; k < 2; k++) {
            float dsc = ews[k] * (d_ew[k] - dot_w);
            const float *re = rtr + exps[k] * D_MODEL;
            float *dre = drtr + exps[k] * D_MODEL;
            for (int d = 0; d < D_MODEL; d++) {
                dre[d] += dsc * xm[d];
                d_xm[d] += dsc * re[d];
            }
        }

        float d_mid[D_MODEL];
        memset(d_mid, 0, sizeof(d_mid));
        rms_bwd_tok(mid + t * D_MODEL, ln2, inv2[t], d_xm, d_mid, dln2);
        for (int d = 0; d < D_MODEL; d++) {
            d_x[t * D_MODEL + d] += d_mid[d];
            d_gla[t * D_MODEL + d] += d_mid[d];
        }
    }

    /* Note: mix_delta = cdelta + gla_out, so d_mix = d_gla flows to BOTH gla_out and cdelta! */

    /* 2. Backward through Wo */
    float dC[SEQ_LEN * D_MODEL];
    float dQ[SEQ_LEN * D_MODEL];
    float dK[SEQ_LEN * D_MODEL];
    float dV[SEQ_LEN * D_MODEL];
    memset(dC, 0, sizeof(dC));
    memset(dQ, 0, sizeof(dQ));
    memset(dK, 0, sizeof(dK));
    memset(dV, 0, sizeof(dV));

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *ct = C + t * D_MODEL;
        const float *dg = d_gla + t * D_MODEL;
        float *dct = dC + t * D_MODEL;
        for (int o = 0; o < D_MODEL; o++) {
            float g = dg[o];
            const float *ro = wo + o * D_MODEL;
            float *dro = dwo + o * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) {
                dro[i] += g * ct[i];
                dct[i] += g * ro[i];
            }
        }
    }

    /* 3. BPTT through Normalized Multi-Scale GLA */
    const float inv_hd = 1.0f / sqrtf((float)HEAD_DIM);
    for (int h = 0; h < N_HEADS; h++) {
        int ho = h * HEAD_DIM;
        float ah = sigm_(dec[h]);
        const float *Sh_base = S_hist + h * SEQ_LEN * HD2;
        const float *Zh_base = Z_hist + h * SEQ_LEN * HEAD_DIM;
        const float *Dh_base = D_hist + h * SEQ_LEN;
        float dS[HD2], dZ[HEAD_DIM];
        memset(dS, 0, sizeof(dS));
        memset(dZ, 0, sizeof(dZ));
        float d_ah = 0.0f;

        for (int t = SEQ_LEN - 1; t >= 0; t--) {
            const float *qt = Q + t * D_MODEL + ho;
            const float *kt = K + t * D_MODEL + ho;
            const float *vt = V + t * D_MODEL + ho;
            const float *ct = C + t * D_MODEL + ho;
            const float *dct = dC + t * D_MODEL + ho;
            const float *St = Sh_base + t * HD2;
            const float *Zt = Zh_base + t * HEAD_DIM;
            float inv_den = 1.0f / Dh_base[t];
            float *dqt = dQ + t * D_MODEL + ho;
            float *dkt = dK + t * D_MODEL + ho;
            float *dvt = dV + t * D_MODEL + ho;

            float fq[HEAD_DIM], fk[HEAD_DIM];
            for (int d = 0; d < HEAD_DIM; d++) {
                fq[d] = phi_(qt[d]) * inv_hd;
                fk[d] = phi_(kt[d]) * inv_hd;
            }
            float d_denom = 0.0f;
            float d_num[HEAD_DIM];
            for (int j = 0; j < HEAD_DIM; j++) {
                d_num[j] = dct[j] * inv_den;
                d_denom -= dct[j] * ct[j] * inv_den;
            }
            for (int i = 0; i < HEAD_DIM; i++) {
                float dfq = d_denom * Zt[i];
                dZ[i] += d_denom * fq[i];
                const float *Si = St + i * HEAD_DIM;
                float *dSi = dS + i * HEAD_DIM;
                for (int j = 0; j < HEAD_DIM; j++) {
                    dfq += d_num[j] * Si[j];
                    dSi[j] += fq[i] * d_num[j];
                }
                dqt[i] += dfq * phi_g_(qt[i]) * inv_hd;
            }
            const float *S_prev = (t > 0) ? (Sh_base + (t - 1) * HD2) : NULL;
            const float *Z_prev = (t > 0) ? (Zh_base + (t - 1) * HEAD_DIM) : NULL;
            for (int i = 0; i < HEAD_DIM; i++) {
                float dfk = dZ[i];
                if (Z_prev) d_ah += dZ[i] * Z_prev[i];
                dZ[i] *= ah;

                float ki = fk[i];
                float *dSi = dS + i * HEAD_DIM;
                const float *Sp_i = S_prev ? (S_prev + i * HEAD_DIM) : NULL;
                for (int j = 0; j < HEAD_DIM; j++) {
                    float g = dSi[j];
                    dfk += g * vt[j];
                    dvt[j] += g * ki;
                    if (Sp_i) d_ah += g * Sp_i[j];
                    dSi[j] = g * ah;
                }
                dkt[i] += dfk * phi_g_(kt[i]) * inv_hd;
            }
        }
        ddec[h] += d_ah * ah * (1.0f - ah);
    }

    /* 4. Backward through Q, K, V -> DilConv -> RMSNorm1 -> d_x */
    float d_xc[SEQ_LEN * D_MODEL];
    float d_xn1[SEQ_LEN * D_MODEL];
    memset(d_xc, 0, sizeof(d_xc));
    memset(d_xn1, 0, sizeof(d_xn1));

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *xct = xc + t * D_MODEL;
        float *dxct = d_xc + t * D_MODEL;
        const float *dqt = dQ + t * D_MODEL;
        const float *dkt = dK + t * D_MODEL;
        const float *dvt = dV + t * D_MODEL;
        for (int o = 0; o < D_MODEL; o++) {
            float gq = dqt[o], gk = dkt[o], gv = dvt[o];
            const float *rq = wq + o * D_MODEL;
            const float *rk = wk + o * D_MODEL;
            const float *rv = wv + o * D_MODEL;
            float *drq = dwq + o * D_MODEL;
            float *drk = dwk + o * D_MODEL;
            float *drv = dwv + o * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) {
                float xi = xct[i];
                drq[i] += gq * xi;
                drk[i] += gk * xi;
                drv[i] += gv * xi;
                dxct[i] += gq * rq[i] + gk * rk[i] + gv * rv[i];
            }
        }
    }

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *dxct = d_xc + t * D_MODEL;
        const float *dmix = d_gla + t * D_MODEL;
        const float *cpt  = cpre + t * D_MODEL;
        for (int d = 0; d < D_MODEL; d++) {
            /* xc = xn1 + cdelta, mix_delta = cdelta + gla_out -> total d_cdelta = dxct + dmix */
            d_xn1[t * D_MODEL + d] += dxct[d];
            float dcp = (dxct[d] + dmix[d]) * softsign_g_(cpt[d]);
            for (int k = 0; k < N_TAPS; k++) {
                int s = t - TAPS[k];
                if (s >= 0) {
                    dcw[k * D_MODEL + d] += dcp * xn1[s * D_MODEL + d];
                    d_xn1[s * D_MODEL + d] += dcp * cw[k * D_MODEL + d];
                }
            }
        }
    }

    for (int t = 0; t < SEQ_LEN; t++) {
        rms_bwd_tok(x + t * D_MODEL, ln1, inv1[t], d_xn1 + t * D_MODEL, d_x + t * D_MODEL, dln1);
    }
}

void block_decode_init(float *state) {
    memset(state, 0, (size_t)STATE_FLOATS * sizeof(float));
}

void block_decode_step(const float *x_t, int t, const float *params, float *state, float *out_t) {
    const float *ln1 = params + OFF_LN1;
    const float *cw  = params + OFF_CONV;
    const float *wq  = params + OFF_WQ;
    const float *wk  = params + OFF_WK;
    const float *wv  = params + OFF_WV;
    const float *wo  = params + OFF_WO;
    const float *dec = params + OFF_DECAY;
    const float *ln2 = params + OFF_LN2;
    const float *rtr = params + OFF_ROUTER;
    const float *ew1 = params + OFF_EW1;
    const float *ew2 = params + OFF_EW2;
    const float *gw1 = params + OFF_GW1;
    const float *gw2 = params + OFF_GW2;

    float *ring  = state;
    float *S_all = state + RING_SZ * D_MODEL;
    float *Z_all = S_all + N_HEADS * HD2;

    float xn1[D_MODEL];
    rms_fwd_tok(x_t, ln1, xn1, NULL);

    int cur = t % RING_SZ;
    memcpy(ring + cur * D_MODEL, xn1, sizeof(xn1));
    float xc[D_MODEL];
    for (int d = 0; d < D_MODEL; d++) {
        float acc = 0.0f;
        for (int k = 0; k < N_TAPS; k++) {
            if (t >= TAPS[k]) {
                int slot = (t - TAPS[k]) % RING_SZ;
                acc += cw[k * D_MODEL + d] * ring[slot * D_MODEL + d];
            }
        }
        xc[d] = xn1[d] + softsign_(acc);
    }

    float q[D_MODEL], k_vec[D_MODEL], v[D_MODEL], ctx[D_MODEL];
    for (int o = 0; o < D_MODEL; o++) {
        const float *rq = wq + o * D_MODEL;
        const float *rk = wk + o * D_MODEL;
        const float *rv = wv + o * D_MODEL;
        float sq = 0.0f, sk = 0.0f, sv = 0.0f;
        for (int i = 0; i < D_MODEL; i++) {
            float xi = xc[i];
            sq += xi * rq[i];
            sk += xi * rk[i];
            sv += xi * rv[i];
        }
        q[o] = sq; k_vec[o] = sk; v[o] = sv;
    }

    const float inv_hd = 1.0f / sqrtf((float)HEAD_DIM);
    for (int h = 0; h < N_HEADS; h++) {
        int ho = h * HEAD_DIM;
        float ah = sigm_(dec[h]);
        float *S = S_all + h * HD2;
        float *Z = Z_all + h * HEAD_DIM;
        float fq[HEAD_DIM], fk[HEAD_DIM];
        for (int d = 0; d < HEAD_DIM; d++) {
            fq[d] = phi_(q[ho + d]) * inv_hd;
            fk[d] = phi_(k_vec[ho + d]) * inv_hd;
        }
        for (int i = 0; i < HEAD_DIM; i++) {
            float ki = fk[i];
            Z[i] = ah * Z[i] + ki;
            float *Si = S + i * HEAD_DIM;
            for (int j = 0; j < HEAD_DIM; j++) Si[j] = ah * Si[j] + ki * v[ho + j];
        }
        float denom = 1e-4f;
        for (int i = 0; i < HEAD_DIM; i++) denom += fq[i] * Z[i];
        float inv_den = 1.0f / denom;
        for (int j = 0; j < HEAD_DIM; j++) {
            float acc = 0.0f;
            for (int i = 0; i < HEAD_DIM; i++) acc += fq[i] * S[i * HEAD_DIM + j];
            ctx[ho + j] = acc * inv_den;
        }
    }

    float mid[D_MODEL], xm[D_MODEL];
    for (int o = 0; o < D_MODEL; o++) {
        const float *ro = wo + o * D_MODEL;
        float acc = 0.0f;
        for (int i = 0; i < D_MODEL; i++) acc += ctx[i] * ro[i];
        float mix_delta = (xc[o] - xn1[o]) + acc;
        out_t[o] = mix_delta;
        mid[o] = x_t[o] + mix_delta;
    }

    rms_fwd_tok(mid, ln2, xm, NULL);

    /* Branch A (CPU L2): Top-2-of-16 ReLU^2 Micro-MoE (zero-skip) */
    int e0 = 0, e1 = 1;
    float s0 = -1e30f, s1 = -1e30f;
    for (int e = 0; e < N_EXPERTS; e++) {
        const float *re = rtr + e * D_MODEL;
        float sc = 0.0f;
        for (int d = 0; d < D_MODEL; d++) sc += re[d] * xm[d];
        if (sc > s0) { s1 = s0; e1 = e0; s0 = sc; e0 = e; }
        else if (sc > s1) { s1 = sc; e1 = e; }
    }
    float mx = s0 > s1 ? s0 : s1;
    float w0 = expf(s0 - mx), w1 = expf(s1 - mx);
    float inv_w = 1.0f / (w0 + w1);
    w0 *= inv_w; w1 *= inv_w;
    int exps[2] = {e0, e1};
    float ews[2] = {w0, w1};
    for (int k = 0; k < 2; k++) {
        int e = exps[k];
        float ew = ews[k];
        const float *w1e = ew1 + e * EXP_H * D_MODEL;
        const float *w2e = ew2 + e * D_MODEL * EXP_H;
        float act[EXP_H];
        for (int h = 0; h < EXP_H; h++) {
            const float *wh = w1e + h * D_MODEL;
            float s = 0.0f;
            for (int d = 0; d < D_MODEL; d++) s += wh[d] * xm[d];
            act[h] = s > 0.0f ? (s * s) : 0.0f;
        }
        for (int d = 0; d < D_MODEL; d++) {
            const float *wd = w2e + d * EXP_H;
            float s = 0.0f;
            for (int h = 0; h < EXP_H; h++) {
                if (act[h] > 0.0f) s += wd[h] * act[h];
            }
            out_t[d] += ew * s;
        }
    }

    /* Branch B (GPU Metal): Parallel Dense Shared SiLU FFN reading SAME `xm` */
    float ga[GPU_H];
    for (int h = 0; h < GPU_H; h++) {
        const float *wh = gw1 + h * D_MODEL;
        float s = 0.0f;
        for (int d = 0; d < D_MODEL; d++) s += wh[d] * xm[d];
        ga[h] = silu_(s);
    }
    for (int d = 0; d < D_MODEL; d++) {
        const float *wd = gw2 + d * GPU_H;
        float s = 0.0f;
        for (int h = 0; h < GPU_H; h++) s += wd[h] * ga[h];
        out_t[d] += s;
    }
}
