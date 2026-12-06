"""«Горыныч v8» Exact Sparse Flash-TopK Mixer (ported from `exp-pade/sym_fprm.py`).

Drop-in replacement for SlidingWindowAttention / Pre-RoPE BSA on every Nth layer:
  - ZERO RoPE (zero periodic decay at 4x/8x/16x OOD context lengths!).
  - Exact Sparse Top-K Softmax (K = 16): zeroes out ALL L - K distractors to strict 0.000000!
  - Cosine QK-Norm + Role-Split Symmetric QK-Init (`50%` Entity-Binding heads initialized with
    W_k = W_q + gentle long-range `-rec_slope * log1p(dist)`, `50%` asymmetric relational heads).
  - Native 15th Apple Metal Kernel `K15` (O(L) RAM, O(L*K*D) backward!) + exact Prefill == T=1 Decode.
  - Full GQA (`n_kv_heads`) & ResFormer Value-Residual (`v0` / `v_res_logit`) support!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from ..kernels.flash_topk_kernel import flash_topk_cached_fast, flash_topk_causal_fast, flash_topk_causal_reference


@dataclass
class SymTopKCache:
    """Streaming KV cache for exact Sparse Flash-TopK Attention (bit-exact Prefill == T=1 Decode)."""
    k: mx.array                        # [B, H_kv, L, D_qk] L2-normalized cosine keys
    v: mx.array                        # [B, H_kv, L, D_v]
    pos: int = 0
    canon_a: mx.array | None = None
    canon_c: mx.array | None = None


class SymTopKAttention(nn.Module):
    """Exact Sparse Top-K Cosine Attention with Role-Split SymInit & Log-Recency (NO RoPE!)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int = 0,
        top_k: int = 16,
        max_rel_dist: int = 8,
        sym_head_frac: float = 0.5,
        res_scale: float = 1.0,
        use_value_residual: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads > 0 else n_heads
        assert n_heads % self.n_kv_heads == 0
        self.n_rep = n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.top_k = int(top_k)
        self.max_rel_dist = int(max_rel_dist)

        s_d = 0.6 / math.sqrt(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, self.kv_dim, bias=False)
        self.wv = nn.Linear(d_model, self.kv_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.wq.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))
        self.wk.weight = mx.random.uniform(-s_d, s_d, shape=(self.kv_dim, d_model))
        self.wv.weight = mx.random.uniform(-s_d, s_d, shape=(self.kv_dim, d_model))
        self.wo.weight = mx.random.uniform(-s_d * res_scale, s_d * res_scale, shape=(d_model, d_model))

        # Role-Split Symmetric QK-Init (exact exp-pade discovery!):
        # First half of KV-groups start with W_q == W_k so identical entities across 16K tokens
        # immediately achieve cos > 0 at step 0 without dead-routing trap!
        n_sym_kv = max(0, min(self.n_kv_heads, int(round(self.n_kv_heads * sym_head_frac))))
        self.n_sym_heads = n_sym_kv * self.n_rep
        if n_sym_kv > 0:
            # Copy W_k[:n_sym_kv] into corresponding Q heads (works cleanly for both MHA and GQA!)
            wk_sym = self.wk.weight[: n_sym_kv * self.head_dim].reshape(n_sym_kv, self.head_dim, d_model)
            wq_sym = mx.repeat(wk_sym, self.n_rep, axis=0).reshape(self.n_sym_heads * self.head_dim, d_model)
            if self.n_sym_heads < n_heads:
                wq_rest = self.wq.weight[self.n_sym_heads * self.head_dim :]
                self.wq.weight = mx.concatenate([wq_sym, wq_rest], axis=0)
            else:
                self.wq.weight = wq_sym

        init_scale = 6.0 if d_model >= 256 else 4.0
        self.qk_log_scale = mx.full((n_heads,), math.log(init_scale), dtype=mx.float32)
        self.rel_bias = mx.zeros((n_heads, 2 * max_rel_dist + 1), dtype=mx.float32)

        # Gentle long-range log-recency on Entity-SymInit heads; sharper local recency on Relational heads
        raw_slopes = []
        for h in range(n_heads):
            if h < self.n_sym_heads:
                target_y = 0.12 * (0.30 ** h)   # 0.12, 0.036, 0.011, 0.003 -> ultra long-range!
            else:
                r_idx = h - self.n_sym_heads
                target_y = 0.80 * (0.45 ** r_idx)
            raw_slopes.append(math.log(math.expm1(max(target_y, 1e-4))))
        self.recency_slope = mx.array(raw_slopes, dtype=mx.float32)
        self.v_res_logit = mx.full((self.n_kv_heads,), -1.0, dtype=mx.float32) if use_value_residual else None

    def init_cache(self, batch_size: int, dtype=mx.float32) -> SymTopKCache:
        return SymTopKCache(
            k=mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype),
            v=mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype),
            pos=0,
        )

    def __call__(
        self,
        xn1: mx.array,
        cache: SymTopKCache | None = None,
        loop_idx: int = 0,
        v0: mx.array | None = None,
        return_v: bool = False,
    ):
        B, T, D = xn1.shape
        H, H_kv, HD = self.n_heads, self.n_kv_heads, self.head_dim

        q = self.wq(xn1).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
        k = self.wk(xn1).reshape(B, T, H_kv, HD).transpose(0, 2, 1, 3)
        v = self.wv(xn1).reshape(B, T, H_kv, HD).transpose(0, 2, 1, 3)
        v_raw = v if return_v else None
        if v0 is not None and self.v_res_logit is not None:
            v0_m = v0.reshape(B, H_kv, self.n_rep, T, HD).mean(axis=2) if v0.shape[1] != H_kv else v0
            lam = mx.sigmoid(self.v_res_logit.astype(mx.float32))[None, :, None, None].astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0_m.astype(v.dtype)

        # Cosine QK-Norm (scale-free geometry on S^{HD-1}, NO RoPE!)
        q = q * mx.rsqrt(mx.sum(q.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-8).astype(q.dtype)
        k = k * mx.rsqrt(mx.sum(k.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-8).astype(k.dtype)

        scale_vec = mx.exp(mx.clip(self.qk_log_scale.astype(mx.float32), -2.0, 3.5))
        rec_vec = nn.softplus(self.recency_slope.astype(mx.float32))

        if cache is None:
            out = flash_topk_causal_fast(q, k, v, scale_vec, self.rel_bias, rec_vec, top_k=self.top_k)
            new_cache = None
        else:
            l_prev = cache.pos
            l_new = l_prev + T
            k_buf, v_buf = cache.k, cache.v
            cap = k_buf.shape[2]
            if l_new > cap:
                # Grow KV buffer in powers-of-2 / 4096-token blocks (eliminates O(N^2) MLX pool fragmentation!)
                new_cap = max(256, cap * 2)
                while new_cap < l_new:
                    new_cap = new_cap * 2 if new_cap < 8192 else new_cap + 8192
                pad_len = new_cap - cap
                z_k = mx.zeros((B, H_kv, pad_len, HD), dtype=k.dtype)
                z_v = mx.zeros((B, H_kv, pad_len, HD), dtype=v.dtype)
                k_buf = mx.concatenate([k_buf.astype(k.dtype), z_k], axis=2) if cap > 0 else z_k
                v_buf = mx.concatenate([v_buf.astype(v.dtype), z_v], axis=2) if cap > 0 else z_v
            k_buf[:, :, l_prev:l_new, :] = k
            v_buf[:, :, l_prev:l_new, :] = v
            out = flash_topk_cached_fast(
                q, k_buf, v_buf, scale_vec, self.rel_bias, rec_vec,
                top_k=self.top_k, q_offset=l_prev, valid_k=l_new,
            )
            new_cache = SymTopKCache(k=k_buf, v=v_buf, pos=l_new)

        ctx = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        if return_v:
            return self.wo(ctx), mx.zeros_like(xn1), new_cache, v_raw
        return self.wo(ctx), mx.zeros_like(xn1), new_cache
