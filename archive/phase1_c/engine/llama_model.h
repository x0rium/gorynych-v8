#ifndef HYDRA_LLAMA_BASELINE_H
#define HYDRA_LLAMA_BASELINE_H

#include <stdint.h>
#include <stddef.h>

#define LLAMA_MAGIC 0x4C4C4D33u /* "LLM3" */

typedef struct {
    int vocab_size;   /* 256 (byte-level) */
    int seq_len;      /* 256 */
    int n_layers;     /* 4 */
    int d_model;      /* 256 */
    int n_heads;      /* 8 (head_dim = 32) */
    int ffn_h;        /* 1056 (SwiGLU -> 4.43M total params, matching HYDRA-UMA v2 4.42M!) */
} LlamaConfig;

typedef struct {
    size_t ln1;
    size_t wq;
    size_t wk;
    size_t wv;
    size_t wo;
    size_t ln2;
    size_t w_gate;
    size_t w_up;
    size_t w_down;
    size_t total;
} LlamaLayerLayout;

typedef struct {
    LlamaConfig cfg;
    LlamaLayerLayout layer_lay;
    size_t off_tok_emb;
    size_t off_layers;
    size_t off_lnf;
    size_t off_head;
    size_t total_params;
    float *w;
} LlamaModel;

typedef struct {
    int n_layers;
    int d_model;
    int max_ctx;
    float *k_cache; /* [L, max_ctx, D] */
    float *v_cache; /* [L, max_ctx, D] */
    size_t total_bytes;
} LlamaDecodeState;

typedef struct {
    LlamaConfig cfg;
    float *x_in;     /* [L+1, T, D] */
    float *xn1;      /* [L, T, D] */
    float *inv1;     /* [L, T] */
    float *Q;        /* [L, T, D] (post-RoPE) */
    float *K;        /* [L, T, D] (post-RoPE) */
    float *V;        /* [L, T, D] */
    float *attn_p;   /* [L, H, T, T] */
    float *C;        /* [L, T, D] */
    float *mid;      /* [L, T, D] */
    float *xm;       /* [L, T, D] */
    float *inv2;     /* [L, T] */
    float *gate;     /* [L, T, FFN_H] */
    float *up;       /* [L, T, FFN_H] */
    float *ffn_h;    /* [L, T, FFN_H] */
    float *lnf_out;  /* [T, D] */
    float *lnf_inv;  /* [T] */
    float *logits;   /* [T, V] */
    float *bwd_tmp;
} LlamaActs;

LlamaConfig llama_default_config(void);
LlamaModel *llama_model_create(LlamaConfig cfg, uint32_t seed);
void llama_model_free(LlamaModel *m);

LlamaActs *llama_acts_create(LlamaConfig cfg);
void llama_acts_free(LlamaActs *a);

float llama_forward_backward(
    const LlamaModel *m,
    LlamaActs *a,
    const uint8_t *tokens,
    float *grad_out,
    float grad_scale
);

float llama_forward_backward_masked(
    const LlamaModel *m,
    LlamaActs *a,
    const uint8_t *tokens,
    const float *loss_mask,
    float *grad_out,
    float grad_scale
);

LlamaDecodeState *llama_decode_state_create(const LlamaModel *m, int max_ctx);
void llama_decode_state_reset(LlamaDecodeState *st);
void llama_decode_state_free(LlamaDecodeState *st);

void llama_decode_step(
    const LlamaModel *m,
    LlamaDecodeState *st,
    uint8_t token,
    int pos,
    float *logits_out
);

int llama_run_self_tests(const LlamaModel *m);

#endif /* HYDRA_LLAMA_BASELINE_H */
