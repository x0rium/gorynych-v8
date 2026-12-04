#include "hydra_block.h"
#include <math.h>
#include <string.h>

/*
 * Baseline Comparison Block: Standard Pre-RMSNorm Transformer
 *   1. Pre-RMSNorm -> 4-Head Causal Self-Attention (with KV-cache in decode_step) -> Residual
 *   2. Pre-RMSNorm -> Dense GELU MLP (64 -> 192 -> 64) -> Residual
 *   Total params: 41,088 floats (100% active per token)
 *   Decode state: 16,384 floats (64.0 KB KV-cache — grows linearly O(T)!)
 */
#define N_HEADS 4
#define HEAD_DIM (D_MODEL / N_HEADS)
#define MLP_H (3 * D_MODEL)
#define DD (D_MODEL * D_MODEL)
#define DH (MLP_H * D_MODEL)

#define OFF_LN1 0
#define OFF_WQ  (OFF_LN1 + D_MODEL)
#define OFF_WK  (OFF_WQ + DD)
#define OFF_WV  (OFF_WK + DD)
#define OFF_WO  (OFF_WV + DD)
#define OFF_LN2 (OFF_WO + DD)
#define OFF_W1  (OFF_LN2 + D_MODEL)
#define OFF_W2  (OFF_W1 + DH)
#define TOTAL_P (OFF_W2 + DH)

static inline float gelu_f(float x) {
    float c = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(c));
}

static inline float gelu_g(float x) {
    float x2 = x * x;
    float c = 0.7978845608f * (x + 0.044715f * x * x2);
    float th = tanhf(c);
    float dc = 0.7978845608f * (1.0f + 3.0f * 0.044715f * x2);
    return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * dc;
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

const char *block_name(void) { return "baseline_transformer"; }
int block_num_params(void) { return TOTAL_P; }
int block_state_floats(void) { return 2 * SEQ_LEN * D_MODEL; }

void block_init_params(float *params, uint32_t seed) {
    uint32_t st = seed;
    for (int d = 0; d < D_MODEL; d++) {
        params[OFF_LN1 + d] = 1.0f;
        params[OFF_LN2 + d] = 1.0f;
    }
    float s_a = 1.0f / sqrtf((float)D_MODEL);
    for (int i = 0; i < 4 * DD; i++) params[OFF_WQ + i] = hydra_rand_uniform(&st) * s_a;
    for (int i = 0; i < DH; i++) params[OFF_W1 + i] = hydra_rand_uniform(&st) * s_a;
    float s_w2 = 1.0f / sqrtf((float)(MLP_H * 4));
    for (int i = 0; i < DH; i++) params[OFF_W2 + i] = hydra_rand_uniform(&st) * s_w2;
}

void block_forward(const float *x, const float *params, float *out, float *scratch) {
    const float *ln1 = params + OFF_LN1;
    const float *wq  = params + OFF_WQ;
    const float *wk  = params + OFF_WK;
    const float *wv  = params + OFF_WV;
    const float *wo  = params + OFF_WO;
    const float *ln2 = params + OFF_LN2;
    const float *w1  = params + OFF_W1;
    const float *w2  = params + OFF_W2;

    float *xn1  = scratch;
    float *inv1 = xn1 + SEQ_LEN * D_MODEL;
    float *Q    = inv1 + SEQ_LEN;
    float *K    = Q + SEQ_LEN * D_MODEL;
    float *V    = K + SEQ_LEN * D_MODEL;
    float *P    = V + SEQ_LEN * D_MODEL;
    float *C    = P + N_HEADS * SEQ_LEN * SEQ_LEN;
    float *mid  = C + SEQ_LEN * D_MODEL;
    float *xn2  = mid + SEQ_LEN * D_MODEL;
    float *inv2 = xn2 + SEQ_LEN * D_MODEL;
    float *mpre = inv2 + SEQ_LEN;
    float *mact = mpre + SEQ_LEN * MLP_H;

    for (int t = 0; t < SEQ_LEN; t++) {
        rms_fwd_tok(x + t * D_MODEL, ln1, xn1 + t * D_MODEL, inv1 + t);
        const float *xt = xn1 + t * D_MODEL;
        float *qt = Q + t * D_MODEL;
        float *kt = K + t * D_MODEL;
        float *vt = V + t * D_MODEL;
        for (int o = 0; o < D_MODEL; o++) {
            const float *rq = wq + o * D_MODEL;
            const float *rk = wk + o * D_MODEL;
            const float *rv = wv + o * D_MODEL;
            float sq = 0.0f, sk = 0.0f, sv = 0.0f;
            for (int i = 0; i < D_MODEL; i++) {
                float xi = xt[i];
                sq += xi * rq[i]; sk += xi * rk[i]; sv += xi * rv[i];
            }
            qt[o] = sq; kt[o] = sk; vt[o] = sv;
        }
    }

    float scale = 1.0f / sqrtf((float)HEAD_DIM);
    for (int h = 0; h < N_HEADS; h++) {
        int ho = h * HEAD_DIM;
        float *Ph = P + h * SEQ_LEN * SEQ_LEN;
        for (int t = 0; t < SEQ_LEN; t++) {
            const float *qt = Q + t * D_MODEL + ho;
            float *pt = Ph + t * SEQ_LEN;
            float mx = -1e30f;
            for (int s = 0; s <= t; s++) {
                const float *ks = K + s * D_MODEL + ho;
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; d++) dot += qt[d] * ks[d];
                dot *= scale;
                pt[s] = dot;
                if (dot > mx) mx = dot;
            }
            float sum = 0.0f;
            for (int s = 0; s <= t; s++) { pt[s] = expf(pt[s] - mx); sum += pt[s]; }
            float inv = 1.0f / sum;
            for (int s = 0; s <= t; s++) pt[s] *= inv;
            for (int s = t + 1; s < SEQ_LEN; s++) pt[s] = 0.0f;

            float *ct = C + t * D_MODEL + ho;
            for (int d = 0; d < HEAD_DIM; d++) {
                float acc = 0.0f;
                for (int s = 0; s <= t; s++) acc += pt[s] * V[s * D_MODEL + ho + d];
                ct[d] = acc;
            }
        }
    }

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *ct = C + t * D_MODEL;
        const float *xt = x + t * D_MODEL;
        float *mt = mid + t * D_MODEL;
        float *ot = out + t * D_MODEL;
        for (int o = 0; o < D_MODEL; o++) {
            const float *ro = wo + o * D_MODEL;
            float acc = 0.0f;
            for (int i = 0; i < D_MODEL; i++) acc += ct[i] * ro[i];
            mt[o] = xt[o] + acc;
            ot[o] = acc;
        }
        rms_fwd_tok(mt, ln2, xn2 + t * D_MODEL, inv2 + t);
        const float *mxt = xn2 + t * D_MODEL;
        float *pt = mpre + t * MLP_H;
        float *at = mact + t * MLP_H;
        for (int h = 0; h < MLP_H; h++) {
            const float *wh = w1 + h * D_MODEL;
            float s = 0.0f;
            for (int d = 0; d < D_MODEL; d++) s += mxt[d] * wh[d];
            pt[h] = s;
            at[h] = gelu_f(s);
        }
        for (int d = 0; d < D_MODEL; d++) {
            const float *wd = w2 + d * MLP_H;
            float s = 0.0f;
            for (int h = 0; h < MLP_H; h++) s += at[h] * wd[h];
            ot[d] += s;
        }
    }
}

void block_backward(
    const float *x, const float *params, const float *scratch,
    const float *d_out, float *d_x, float *d_params
) {
    const float *ln1 = params + OFF_LN1;
    const float *wq  = params + OFF_WQ;
    const float *wk  = params + OFF_WK;
    const float *wv  = params + OFF_WV;
    const float *wo  = params + OFF_WO;
    const float *ln2 = params + OFF_LN2;
    const float *w1  = params + OFF_W1;
    const float *w2  = params + OFF_W2;

    float *dln1 = d_params + OFF_LN1;
    float *dwq  = d_params + OFF_WQ;
    float *dwk  = d_params + OFF_WK;
    float *dwv  = d_params + OFF_WV;
    float *dwo  = d_params + OFF_WO;
    float *dln2 = d_params + OFF_LN2;
    float *dw1  = d_params + OFF_W1;
    float *dw2  = d_params + OFF_W2;

    const float *xn1  = scratch;
    const float *inv1 = xn1 + SEQ_LEN * D_MODEL;
    const float *Q    = inv1 + SEQ_LEN;
    const float *K    = Q + SEQ_LEN * D_MODEL;
    const float *V    = K + SEQ_LEN * D_MODEL;
    const float *P    = V + SEQ_LEN * D_MODEL;
    const float *C    = P + N_HEADS * SEQ_LEN * SEQ_LEN;
    const float *mid  = C + SEQ_LEN * D_MODEL;
    const float *xn2  = mid + SEQ_LEN * D_MODEL;
    const float *inv2 = xn2 + SEQ_LEN * D_MODEL;
    const float *mpre = inv2 + SEQ_LEN;
    const float *mact = mpre + SEQ_LEN * MLP_H;

    float d_attn[SEQ_LEN * D_MODEL];
    memcpy(d_attn, d_out, sizeof(d_attn));
    memset(d_x, 0, SEQ_LEN * D_MODEL * sizeof(float));

    float d_h[MLP_H], d_xn2[D_MODEL];
    for (int t = 0; t < SEQ_LEN; t++) {
        const float *dot = d_out + t * D_MODEL;
        const float *pt = mpre + t * MLP_H;
        const float *at = mact + t * MLP_H;
        const float *mxt = xn2 + t * D_MODEL;
        memset(d_h, 0, sizeof(d_h));
        for (int d = 0; d < D_MODEL; d++) {
            float g = dot[d];
            const float *wd = w2 + d * MLP_H;
            float *dwd = dw2 + d * MLP_H;
            for (int h = 0; h < MLP_H; h++) { dwd[h] += g * at[h]; d_h[h] += g * wd[h]; }
        }
        memset(d_xn2, 0, sizeof(d_xn2));
        for (int h = 0; h < MLP_H; h++) {
            float dp = d_h[h] * gelu_g(pt[h]);
            const float *wh = w1 + h * D_MODEL;
            float *dwh = dw1 + h * D_MODEL;
            for (int d = 0; d < D_MODEL; d++) { dwh[d] += dp * mxt[d]; d_xn2[d] += dp * wh[d]; }
        }
        float d_mid_t[D_MODEL];
        memset(d_mid_t, 0, sizeof(d_mid_t));
        rms_bwd_tok(mid + t * D_MODEL, ln2, inv2[t], d_xn2, d_mid_t, dln2);
        for (int d = 0; d < D_MODEL; d++) {
            d_x[t * D_MODEL + d] += d_mid_t[d];
            d_attn[t * D_MODEL + d] += d_mid_t[d];
        }
    }

    float dC[SEQ_LEN * D_MODEL], dQ[SEQ_LEN * D_MODEL], dK[SEQ_LEN * D_MODEL], dV[SEQ_LEN * D_MODEL];
    memset(dC, 0, sizeof(dC)); memset(dQ, 0, sizeof(dQ)); memset(dK, 0, sizeof(dK)); memset(dV, 0, sizeof(dV));

    for (int t = 0; t < SEQ_LEN; t++) {
        const float *ct = C + t * D_MODEL;
        const float *dat = d_attn + t * D_MODEL;
        float *dct = dC + t * D_MODEL;
        for (int o = 0; o < D_MODEL; o++) {
            float g = dat[o];
            const float *ro = wo + o * D_MODEL;
            float *dro = dwo + o * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) { dro[i] += g * ct[i]; dct[i] += g * ro[i]; }
        }
    }

    float scale = 1.0f / sqrtf((float)HEAD_DIM);
    float dP_row[SEQ_LEN];
    for (int h = 0; h < N_HEADS; h++) {
        int ho = h * HEAD_DIM;
        const float *Ph = P + h * SEQ_LEN * SEQ_LEN;
        for (int t = 0; t < SEQ_LEN; t++) {
            const float *pt = Ph + t * SEQ_LEN;
            const float *dct = dC + t * D_MODEL + ho;
            float sum_pd = 0.0f;
            for (int s = 0; s <= t; s++) {
                const float *vs = V + s * D_MODEL + ho;
                float *dvs = dV + s * D_MODEL + ho;
                float dp = 0.0f, ps = pt[s];
                for (int d = 0; d < HEAD_DIM; d++) { dp += dct[d] * vs[d]; dvs[d] += ps * dct[d]; }
                dP_row[s] = dp;
                sum_pd += ps * dp;
            }
            const float *qt = Q + t * D_MODEL + ho;
            float *dqt = dQ + t * D_MODEL + ho;
            for (int s = 0; s <= t; s++) {
                float ds = pt[s] * (dP_row[s] - sum_pd) * scale;
                const float *ks = K + s * D_MODEL + ho;
                float *dks = dK + s * D_MODEL + ho;
                for (int d = 0; d < HEAD_DIM; d++) { dqt[d] += ds * ks[d]; dks[d] += ds * qt[d]; }
            }
        }
    }

    float d_xn1[D_MODEL];
    for (int t = 0; t < SEQ_LEN; t++) {
        const float *xt = xn1 + t * D_MODEL;
        const float *dqt = dQ + t * D_MODEL;
        const float *dkt = dK + t * D_MODEL;
        const float *dvt = dV + t * D_MODEL;
        memset(d_xn1, 0, sizeof(d_xn1));
        for (int o = 0; o < D_MODEL; o++) {
            float gq = dqt[o], gk = dkt[o], gv = dvt[o];
            const float *rq = wq + o * D_MODEL;
            const float *rk = wk + o * D_MODEL;
            const float *rv = wv + o * D_MODEL;
            float *drq = dwq + o * D_MODEL;
            float *drk = dwk + o * D_MODEL;
            float *drv = dwv + o * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) {
                float xi = xt[i];
                drq[i] += gq * xi; drk[i] += gk * xi; drv[i] += gv * xi;
                d_xn1[i] += gq * rq[i] + gk * rk[i] + gv * rv[i];
            }
        }
        rms_bwd_tok(x + t * D_MODEL, ln1, inv1[t], d_xn1, d_x + t * D_MODEL, dln1);
    }
}

void block_decode_init(float *state) {
    memset(state, 0, (size_t)block_state_floats() * sizeof(float));
}

void block_decode_step(const float *x_t, int t, const float *params, float *state, float *out_t) {
    const float *ln1 = params + OFF_LN1;
    const float *wq  = params + OFF_WQ;
    const float *wk  = params + OFF_WK;
    const float *wv  = params + OFF_WV;
    const float *wo  = params + OFF_WO;
    const float *ln2 = params + OFF_LN2;
    const float *w1  = params + OFF_W1;
    const float *w2  = params + OFF_W2;

    float *K_cache = state;
    float *V_cache = state + SEQ_LEN * D_MODEL;

    float xn1[D_MODEL], q[D_MODEL];
    float *kt = K_cache + t * D_MODEL;
    float *vt = V_cache + t * D_MODEL;
    rms_fwd_tok(x_t, ln1, xn1, NULL);
    for (int o = 0; o < D_MODEL; o++) {
        const float *rq = wq + o * D_MODEL;
        const float *rk = wk + o * D_MODEL;
        const float *rv = wv + o * D_MODEL;
        float sq = 0.0f, sk = 0.0f, sv = 0.0f;
        for (int i = 0; i < D_MODEL; i++) {
            float xi = xn1[i];
            sq += xi * rq[i]; sk += xi * rk[i]; sv += xi * rv[i];
        }
        q[o] = sq; kt[o] = sk; vt[o] = sv;
    }

    float ctx[D_MODEL], scores[SEQ_LEN];
    float scale = 1.0f / sqrtf((float)HEAD_DIM);
    for (int h = 0; h < N_HEADS; h++) {
        int ho = h * HEAD_DIM;
        float mx = -1e30f;
        for (int s = 0; s <= t; s++) {
            const float *ks = K_cache + s * D_MODEL + ho;
            float dot = 0.0f;
            for (int d = 0; d < HEAD_DIM; d++) dot += q[ho + d] * ks[d];
            dot *= scale;
            scores[s] = dot;
            if (dot > mx) mx = dot;
        }
        float sum = 0.0f;
        for (int s = 0; s <= t; s++) { scores[s] = expf(scores[s] - mx); sum += scores[s]; }
        float inv = 1.0f / sum;
        for (int s = 0; s <= t; s++) scores[s] *= inv;
        for (int d = 0; d < HEAD_DIM; d++) {
            float acc = 0.0f;
            for (int s = 0; s <= t; s++) acc += scores[s] * V_cache[s * D_MODEL + ho + d];
            ctx[ho + d] = acc;
        }
    }

    float mid[D_MODEL], xn2[D_MODEL], h_act[MLP_H];
    for (int o = 0; o < D_MODEL; o++) {
        const float *ro = wo + o * D_MODEL;
        float acc = 0.0f;
        for (int i = 0; i < D_MODEL; i++) acc += ctx[i] * ro[i];
        out_t[o] = acc;
        mid[o] = x_t[o] + acc;
    }

    rms_fwd_tok(mid, ln2, xn2, NULL);
    for (int h = 0; h < MLP_H; h++) {
        const float *wh = w1 + h * D_MODEL;
        float s = 0.0f;
        for (int d = 0; d < D_MODEL; d++) s += xn2[d] * wh[d];
        h_act[h] = gelu_f(s);
    }
    for (int d = 0; d < D_MODEL; d++) {
        const float *wd = w2 + d * MLP_H;
        float s = 0.0f;
        for (int h = 0; h < MLP_H; h++) s += h_act[h] * wd[h];
        out_t[d] += s;
    }
}
