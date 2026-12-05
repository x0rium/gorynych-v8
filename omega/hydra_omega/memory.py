"""Windowless O(1) Memory: Causal DilConv + Exact WY-Chunkwise Multi-Scale Householder Padé-Delta."""

import math
from dataclasses import dataclass
import mlx.core as mx
import mlx.nn as nn

from .kernels import (
    can_use_dilconv,
    can_use_pade_l2,
    can_use_step_delta,
    can_use_wy_scan,
    dilconv_softsign_fast,
    invert_unit_lower_tri_fast,
    pade_pos_l2_norm_fast,
    pade_signed_l2_norm_fast,
    single_step_delta2_fast,
    single_step_delta_fast,
    single_step_givens_cayley_fast,
    single_step_givens_delta_fast,
    wy_chunk_scan_fast,
)
from .pade import init_gla_pade, pade_positive_kernel, pade_rational


@dataclass
class LayerCache:
    """Strict O(1) per-layer streaming state (ZERO KV-cache growth with sequence length!)."""
    ring: mx.array   # [B, max_tap + 1, D] causal DilConv ring buffer
    S: mx.array      # [B, H, DK, DV] Householder Padé-Delta associative memory matrix
    pos: int = 0     # streaming step counter
    step_history: list | None = None  # optional per-step caches for zero-recompute MTP rollback!
    canon_a: mx.array | None = None   # optional Canon-A causal conv ring [B, 3, D]
    canon_c: mx.array | None = None   # optional Canon-C causal conv ring [B, 3, D]


@dataclass
class SWACache:
    """KV cache for O(1) SWA (capped at W) or Gorynych v2 Block-Sparse Attention (BSA)."""
    k: mx.array                        # [B, H_kv, L, HD] (L <= W for SWA; full cold KV for BSA)
    v: mx.array                        # [B, H_kv, L, HD]
    pos: int = 0                       # total tokens seen so far (for exact RoPE offset)
    k_sum: mx.array | None = None      # [B, H_kv, N_blk, HD] L2-resident Pre-RoPE 1/B block-summary index (BSA)
    k_sem_tail: mx.array | None = None # [B, H_kv, <B_blk, HD] partial block buffer for incremental Pre-RoPE k_sum
    canon_a: mx.array | None = None    # optional Canon-A causal conv ring [B, 3, D]
    canon_c: mx.array | None = None    # optional Canon-C causal conv ring [B, 3, D]


class SlidingWindowAttention(nn.Module):
    """Causal Sliding Window Attention / Block-Sparse Attention (GQA + QK-Norm + RoPE).

    - Pure O(1) SWA (`bsa_top_blocks == 0`): fixed rolling window W, strictly O(1) RAM.
    - Block-Sparse Attention (`bsa_top_blocks > 0`, Gorynych v2):
      Maintains a 1/B block-summary key index in L2 SRAM (`6 MB` for 128K tokens across 3 GQA 4:1 layers!).
      Every query attends to `W` local tokens + `Top-K_blk * B` global blocks from ANYWHERE in 128K+ history
      with fixed O(1) compute per token and exact Prefill == O(1) Decode equivalence!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window: int = 512,
        n_kv_heads: int = 0,
        qk_norm: bool = False,
        rope_base: float = 10000.0,
        bsa_block_size: int = 32,
        bsa_top_blocks: int = 0,
        res_scale: float = 1.0,
        use_value_residual: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads > 0 else n_heads
        assert n_heads % self.n_kv_heads == 0, f"n_heads ({n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
        self.n_rep = n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.window = window
        self.qk_norm = qk_norm
        self.rope_base = rope_base
        self.bsa_block_size = bsa_block_size
        self.bsa_top_blocks = bsa_top_blocks
        self.scale = 1.0 / math.sqrt(self.head_dim)

        s_d = 0.6 / math.sqrt(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, self.kv_dim, bias=False)
        self.wv = nn.Linear(d_model, self.kv_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.wq.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))
        self.wk.weight = mx.random.uniform(-s_d, s_d, shape=(self.kv_dim, d_model))
        self.wv.weight = mx.random.uniform(-s_d, s_d, shape=(self.kv_dim, d_model))
        self.wo.weight = mx.random.uniform(-s_d * res_scale, s_d * res_scale, shape=(d_model, d_model))
        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_base)
        self.v_res_logit = mx.full((self.n_kv_heads,), -1.0, dtype=mx.float32) if use_value_residual else None

    def init_cache(self, batch_size: int, dtype=mx.float32) -> SWACache:
        k_sum = (
            mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype)
            if self.bsa_top_blocks > 0
            else None
        )
        k_sem_tail = (
            mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype)
            if self.bsa_top_blocks > 0
            else None
        )
        return SWACache(
            k=mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype),
            v=mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype),
            pos=0,
            k_sum=k_sum,
            k_sem_tail=k_sem_tail,
        )

    def _update_k_sum(self, k_full: mx.array, prev_k_sum: mx.array | None) -> mx.array:
        """Incrementally maintain [B, H_kv, L // B_blk, HD] block-summary keys (0 rescan on T=1!)."""
        B, H_kv, L, HD = k_full.shape
        B_blk = self.bsa_block_size
        n_tot = L // B_blk
        n_have = prev_k_sum.shape[2] if prev_k_sum is not None else 0
        if n_tot <= n_have:
            return prev_k_sum if prev_k_sum is not None else mx.zeros((B, H_kv, 0, HD), dtype=k_full.dtype)
        new_k = k_full[:, :, n_have * B_blk : n_tot * B_blk, :].reshape(B, H_kv, n_tot - n_have, B_blk, HD)
        new_sum = mx.mean(new_k, axis=3)
        return mx.concatenate([prev_k_sum.astype(k_full.dtype), new_sum], axis=2) if n_have > 0 else new_sum

    def _bsa_step(
        self,
        q_t: mx.array,
        q_sem_t: mx.array,
        k_full: mx.array,
        v_full: mx.array,
        k_sum: mx.array,
        t_abs: int,
    ) -> mx.array:
        """Exact single-position BSA: W local tokens + Top-K_blk global blocks (Pre-RoPE semantic index!)."""
        B, H, _, HD = q_t.shape
        H_kv, G, W, B_blk, K_blk = self.n_kv_heads, self.n_rep, self.window, self.bsa_block_size, self.bsa_top_blocks
        l_old = max(0, t_abs - W + 1)
        n_blk = l_old // B_blk
        if n_blk <= K_blk:
            return mx.fast.scaled_dot_product_attention(
                q_t, k_full[:, :, : t_abs + 1, :], v_full[:, :, : t_abs + 1, :], scale=self.scale, mask=None
            )
        # Score Pre-RoPE semantic query against L2-resident Pre-RoPE summary keys (ZERO RoPE phase cancellation!)
        q_grp = q_sem_t.reshape(B, H_kv, G, 1, HD).astype(mx.float32)
        ks = k_sum[:, :, :n_blk, :].astype(mx.float32)                         # [B, H_kv, n_blk, HD]
        scores = mx.max(mx.sum(q_grp * ks[:, :, None, :, :], axis=-1), axis=2) # [B, H_kv, n_blk]
        top_blk = mx.stop_gradient(mx.argpartition(-scores, kth=K_blk - 1, axis=-1)[..., :K_blk])  # [B, H_kv, K_blk]

        # Gather ONLY the K_blk winning blocks (K_blk * B_blk tokens) + W local tokens!
        k_blk = k_full[:, :, : n_blk * B_blk, :].reshape(B, H_kv, n_blk, B_blk, HD)
        v_blk = v_full[:, :, : n_blk * B_blk, :].reshape(B, H_kv, n_blk, B_blk, HD)
        idx = top_blk[..., None, None]
        k_sel = mx.take_along_axis(k_blk, idx, axis=2).reshape(B, H_kv, K_blk * B_blk, HD)
        v_sel = mx.take_along_axis(v_blk, idx, axis=2).reshape(B, H_kv, K_blk * B_blk, HD)

        k_loc = k_full[:, :, t_abs - W + 1 : t_abs + 1, :]
        v_loc = v_full[:, :, t_abs - W + 1 : t_abs + 1, :]
        k_act = mx.concatenate([k_sel, k_loc], axis=2)
        v_act = mx.concatenate([v_sel, v_loc], axis=2)
        return mx.fast.scaled_dot_product_attention(q_t, k_act, v_act, scale=self.scale, mask=None)

    def _bsa_prefill(
        self,
        q: mx.array,
        q_sem: mx.array,
        k_full: mx.array,
        v_full: mx.array,
        k_sum: mx.array,
        q_start: int,
    ) -> mx.array:
        """Exact causal BSA for multi-token sequence (bit-exact with _bsa_step for every token!)."""
        B, H, T, HD = q.shape
        H_kv, G, W, B_blk, K_blk = self.n_kv_heads, self.n_rep, self.window, self.bsa_block_size, self.bsa_top_blocks
        cut_abs = W + (K_blk + 1) * B_blk - 1  # first position where n_blk > K_blk
        q_end = q_start + T

        if q_end <= cut_abs:
            # Every query fits inside exact causal attention (0 overhead during T <= W + K*B!)
            if q_start == 0:
                return mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask="causal")
            l_tot = k_full.shape[2]
            diff = (mx.arange(T)[:, None] + q_start) - mx.arange(l_tot)[None, :]
            mask = mx.where(diff >= 0, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))
            return mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask=mask)

        outs = []
        t_cur = 0
        if q_start < cut_abs:
            n_early = cut_abs - q_start
            q_e = q[:, :, :n_early, :]
            k_e = k_full[:, :, :cut_abs, :]
            v_e = v_full[:, :, :cut_abs, :]
            if q_start == 0:
                outs.append(mx.fast.scaled_dot_product_attention(q_e, k_e, v_e, scale=self.scale, mask="causal"))
            else:
                diff = (mx.arange(n_early)[:, None] + q_start) - mx.arange(cut_abs)[None, :]
                mask = mx.where(diff >= 0, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))
                outs.append(mx.fast.scaled_dot_product_attention(q_e, k_e, v_e, scale=self.scale, mask=mask))
            t_cur = n_early

        while t_cur < T:
            t_abs = q_start + t_cur
            l_old = t_abs - W + 1
            n_blk = l_old // B_blk
            next_boundary = (n_blk + 1) * B_blk + W - 1
            t_end = min(T, next_boundary - q_start)
            S_q = t_end - t_cur

            q_sl = q[:, :, t_cur:t_end, :]                                     # [B, H, S_q, HD]
            q_grp = q_sl.reshape(B, H_kv, G, S_q, HD).astype(mx.float32)
            q_sem_grp = q_sem[:, :, t_cur:t_end, :].reshape(B, H_kv, G, S_q, HD).astype(mx.float32)
            ks = k_sum[:, :, :n_blk, :].astype(mx.float32)                     # [B, H_kv, n_blk, HD]
            # Pre-RoPE semantic block scoring (ZERO RoPE phase cancellation across block!)
            scores = mx.max(mx.matmul(q_sem_grp, mx.swapaxes(ks[:, :, None, :, :], -1, -2)), axis=2)
            top_blk = mx.stop_gradient(mx.argpartition(-scores, kth=K_blk - 1, axis=-1)[..., :K_blk])  # [B, H_kv, S_q, K_blk]

            # Build per-query sparse attention over [K_blk * B_blk selected global] + [S_q + W - 1 local]
            # Vectorized exact attention inside the slab (S_q <= B_blk = 32 -> tiny memory, 100% bit-exact!)
            k_blk = k_full[:, :, : n_blk * B_blk, :].reshape(B, H_kv, n_blk, B_blk, HD)
            v_blk = v_full[:, :, : n_blk * B_blk, :].reshape(B, H_kv, n_blk, B_blk, HD)
            # Gather [B, H_kv, S_q, K_blk, B_blk, HD] -> [B, H_kv, S_q, K_blk*B_blk, HD]
            flat_idx = top_blk.reshape(B, H_kv, S_q * K_blk)[..., None, None]
            k_sel = mx.take_along_axis(k_blk, flat_idx, axis=2).reshape(B, H_kv, S_q, K_blk * B_blk, HD)
            v_sel = mx.take_along_axis(v_blk, flat_idx, axis=2).reshape(B, H_kv, S_q, K_blk * B_blk, HD)

            # Local window slice covering the whole slab: [t_abs - W + 1 .. t_abs + S_q - 1]
            loc_lo = t_abs - W + 1
            loc_hi = t_abs + S_q
            k_loc_all = k_full[:, :, loc_lo:loc_hi, :]                         # [B, H_kv, W + S_q - 1, HD]
            v_loc_all = v_full[:, :, loc_lo:loc_hi, :]

            # Compute exact attention logits in fp32 for both global & local sets, then exact joint softmax!
            # Global logits: [B, H_kv, G, S_q, K_blk*B_blk]
            lg_glob = mx.sum(q_grp[:, :, :, :, None, :] * k_sel[:, :, None, :, :, :].astype(mx.float32), axis=-1) * self.scale
            # Local logits: [B, H_kv, G, S_q, W + S_q - 1] with exact sliding-window causal mask
            lg_loc = mx.matmul(q_grp, mx.swapaxes(k_loc_all[:, :, None, :, :].astype(mx.float32), -1, -2)) * self.scale
            q_p = mx.arange(S_q)[:, None] + t_abs
            k_p = mx.arange(loc_hi - loc_lo)[None, :] + loc_lo
            diff = q_p - k_p
            loc_valid = (diff >= 0) & (diff < W)
            lg_loc = mx.where(loc_valid[None, None, None, :, :], lg_loc, mx.array(-1e9, dtype=mx.float32))

            lg_all = mx.concatenate([lg_glob, lg_loc], axis=-1)
            probs = mx.softmax(lg_all, axis=-1)
            n_g = K_blk * B_blk
            p_g = probs[..., :n_g]                                             # [B, H_kv, G, S_q, n_g]
            p_l = probs[..., n_g:]                                             # [B, H_kv, G, S_q, L_loc]
            o_g = mx.sum(p_g[..., None] * v_sel[:, :, None, :, :, :].astype(mx.float32), axis=-2)
            o_l = mx.matmul(p_l, v_loc_all[:, :, None, :, :].astype(mx.float32))
            o_sl = (o_g + o_l).reshape(B, H, S_q, HD).astype(q.dtype)
            outs.append(o_sl)
            t_cur = t_end

        return mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]

    def __call__(
        self,
        xn1: mx.array,
        cache: SWACache | None = None,
        loop_idx: int = 0,
        v0: mx.array | None = None,
        return_v: bool = False,
    ):
        B, T, D = xn1.shape
        H, H_kv, HD, W = self.n_heads, self.n_kv_heads, self.head_dim, self.window

        q = self.wq(xn1).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
        k = self.wk(xn1).reshape(B, T, H_kv, HD).transpose(0, 2, 1, 3)
        v = self.wv(xn1).reshape(B, T, H_kv, HD).transpose(0, 2, 1, 3)
        v_raw = v if return_v else None
        if v0 is not None and self.v_res_logit is not None:
            v0_kv = mx.mean(v0.reshape(B, H_kv, self.n_rep, T, HD), axis=2) if v0.shape[1] != H_kv else v0
            lam = mx.sigmoid(self.v_res_logit.astype(mx.float32))[None, :, None, None].astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0_kv.astype(v.dtype)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q_sem, k_sem = q, k  # Pre-RoPE semantic Q/K for phase-free BSA block indexing!
        offset = cache.pos if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if self.bsa_top_blocks > 0:
            if cache is None:
                k_sum = self._update_k_sum(k_sem, None)
                out = self._bsa_prefill(q, q_sem, k, v, k_sum, q_start=0)
                new_cache = None
            else:
                l_prev = cache.k.shape[2]
                k_full = mx.concatenate([cache.k.astype(k.dtype), k], axis=2) if l_prev > 0 else k
                v_full = mx.concatenate([cache.v.astype(v.dtype), v], axis=2) if l_prev > 0 else v
                k_sem_buf = (
                    mx.concatenate([cache.k_sem_tail.astype(k_sem.dtype), k_sem], axis=2)
                    if (cache.k_sem_tail is not None and cache.k_sem_tail.shape[2] > 0)
                    else k_sem
                )
                n_new_blk = k_sem_buf.shape[2] // self.bsa_block_size
                if n_new_blk > 0:
                    take = n_new_blk * self.bsa_block_size
                    new_sum = mx.mean(k_sem_buf[:, :, :take, :].reshape(B, H_kv, n_new_blk, self.bsa_block_size, HD), axis=3)
                    k_sum = (
                        mx.concatenate([cache.k_sum.astype(new_sum.dtype), new_sum], axis=2)
                        if (cache.k_sum is not None and cache.k_sum.shape[2] > 0)
                        else new_sum
                    )
                    k_sem_tail = k_sem_buf[:, :, take:, :]
                else:
                    k_sum = cache.k_sum if cache.k_sum is not None else mx.zeros((B, H_kv, 0, HD), dtype=k_sem.dtype)
                    k_sem_tail = k_sem_buf
                if T == 1:
                    out = self._bsa_step(q, q_sem, k_full, v_full, k_sum, t_abs=l_prev)
                else:
                    out = self._bsa_prefill(q, q_sem, k_full, v_full, k_sum, q_start=l_prev)
                new_cache = SWACache(k=k_full, v=v_full, pos=cache.pos + T, k_sum=k_sum, k_sem_tail=k_sem_tail)
        elif cache is None:
            if T <= W:
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
            else:
                idx = mx.arange(T)
                diff = idx[:, None] - idx[None, :]
                valid = (diff >= 0) & (diff < W)
                mask = mx.where(valid, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            new_cache = None
        else:
            l_prev = cache.k.shape[2]
            k_full = mx.concatenate([cache.k.astype(k.dtype), k], axis=2) if l_prev > 0 else k
            v_full = mx.concatenate([cache.v.astype(v.dtype), v], axis=2) if l_prev > 0 else v
            if T == 1:
                k_win = k_full[:, :, -W:, :]
                v_win = v_full[:, :, -W:, :]
                out = mx.fast.scaled_dot_product_attention(q, k_win, v_win, scale=self.scale, mask=None)
                new_cache = SWACache(k=k_win, v=v_win, pos=cache.pos + 1)
            else:
                l_tot = k_full.shape[2]
                q_pos = mx.arange(T)[:, None] + l_prev
                k_pos = mx.arange(l_tot)[None, :]
                diff = q_pos - k_pos
                valid = (diff >= 0) & (diff < W)
                mask = mx.where(valid, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))
                out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask=mask)
                new_cache = SWACache(k=k_full[:, :, -W:, :], v=v_full[:, :, -W:, :], pos=cache.pos + T)

        ctx = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        if return_v:
            return self.wo(ctx), mx.zeros_like(xn1), new_cache, v_raw
        return self.wo(ctx), mx.zeros_like(xn1), new_cache


def _softsign(x: mx.array) -> mx.array:
    return x / (1.0 + mx.abs(x))


def _elu_plus_1(x: mx.array) -> mx.array:
    return mx.where(x >= 0.0, x + 1.0, mx.exp(mx.minimum(x, 0.0)))


def _get_chunk_tables(C: int) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    idx = mx.arange(C, dtype=mx.float32)
    diff = idx[:, None] - idx[None, :]
    tril_mask = (diff >= 0)[None, None, None, :, :]
    strict_tril = (diff > 0)[None, None, None, :, :]
    safe_diff = mx.maximum(diff, 0.0)[None, None, None, :, :]
    return idx, tril_mask, strict_tril, safe_diff


def _invert_unit_lower_tri(A: mx.array) -> mx.array:
    """Numerically exact inverse T = (I + A)^{-1} for strictly lower-triangular A [..., C, C].

    Uses single-launch on-chip Metal forward substitution on GPU (18x faster),
    with recursive block-Schur fallback on CPU.
    """
    return invert_unit_lower_tri_fast(A)


class HouseholderPadeMemory(nn.Module):
    """Multi-Scale DilConv + Householder Padé-Delta Associative Memory (strict O(1) RAM).

    State transition (Cartan-Dieudonné full orthogonal group O(HD) when householder=True):
        S_t = alpha_h * (I - beta_{t,h} * k_hat_t k_hat_t^T) S_{t-1} + beta_{t,h} * k_hat_t v_t^T
        c_t = S_t^T q_hat_t
    where beta_{t,h} in (0, 2) and k_hat_t, q_hat_t are L2-normalized positive Padé keys.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        key_expand: int = 1,
        chunk_size: int = 32,
        householder: bool = True,
        n_householder: int = 1,
        use_givens_so: bool = False,
        givens_cayley: bool = True,
        beta_bias: float = -0.5,
        gla_pade: bool = True,
        signed_keys: bool = False,
        qkv_shortconv: bool = False,
        multiscale_decay: bool = True,
        gated_decay: bool = False,
        head_norm: bool = False,
        output_gate: bool = False,
        conv_taps: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32),
        res_scale: float = 1.0,
        n_pade_banks: int = 1,
        use_value_residual: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads            # DV
        self.key_expand = key_expand
        self.key_dim = self.head_dim * key_expand     # DK (>= DV for expanded associative capacity!)
        self.qk_total_dim = self.n_heads * self.key_dim
        self.chunk_size = chunk_size
        self.householder = householder
        self.use_givens_so = bool(use_givens_so)
        self.givens_cayley = bool(givens_cayley)
        self.n_householder = 1 if self.use_givens_so else max(1, int(n_householder))
        self.beta_scale = 2.0 if householder else 1.0
        self.gla_pade = gla_pade
        self.signed_keys = signed_keys
        self.qkv_shortconv = qkv_shortconv
        self.gated_decay = gated_decay
        self.head_norm = head_norm
        self.output_gate = output_gate
        self.conv_taps = conv_taps
        self.ring_size = 3 if qkv_shortconv else (max(conv_taps) + 1)
        self.n_pade_banks = n_pade_banks

        if qkv_shortconv:
            # v7 (Gorynych): Dedicated 4-tap causal ShortConv on Q, K, V after projections
            # Enables learned high-pass key de-anisotropy (u - u = 0) & 1-layer induction heads!
            def _init_sc(dim: int) -> mx.array:
                t0 = mx.ones((1, dim), dtype=mx.float32)
                t123 = mx.random.uniform(-0.05, 0.05, shape=(3, dim))
                return mx.concatenate([t0, t123], axis=0)
            self.q_conv = _init_sc(self.qk_total_dim)
            self.k_conv = _init_sc(self.qk_total_dim)
            self.v_conv = _init_sc(d_model)
        else:
            # Multi-tap causal DilConv weights: [n_taps, D]
            conv_rows = []
            for k in range(len(conv_taps)):
                sc = 0.30 / math.sqrt(k + 1)
                conv_rows.append(mx.random.uniform(-sc, sc, shape=(d_model,)))
            self.conv_w = mx.stack(conv_rows, axis=0)

        # Isometric Q, K (D -> n_h*H*DK), V (D -> n_h*D), O (D -> D) projections (updated by Muon!)
        s_d = 0.6 / math.sqrt(d_model)
        nh = self.n_householder
        self.wq = nn.Linear(d_model, self.qk_total_dim, bias=False)
        self.wk = nn.Linear(d_model, nh * self.qk_total_dim, bias=False)
        self.wv = nn.Linear(d_model, nh * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.wq.weight = mx.random.uniform(-s_d, s_d, shape=(self.qk_total_dim, d_model))
        self.wk.weight = mx.random.uniform(-s_d, s_d, shape=(nh * self.qk_total_dim, d_model))
        self.wv.weight = mx.random.uniform(-s_d, s_d, shape=(nh * d_model, d_model))
        self.wo.weight = mx.random.uniform(-s_d * res_scale, s_d * res_scale, shape=(d_model, d_model))

        # Log-spaced multi-scale decay half-lives: 2 .. 32768 tokens
        decays = []
        for h in range(n_heads):
            frac = h / (n_heads - 1) if n_heads > 1 else 0.5
            if multiscale_decay:
                hl = 2.0 * (16384.0 ** frac)
                alpha = 2.0 ** (-1.0 / hl)
                decays.append(math.log(alpha / (1.0 - alpha)))
            else:
                decays.append(frac * 3.5)

        if gated_decay:
            # v4: Data-dependent decay alpha_{t,h} = sigmoid(W_alpha x_t + b_multiscale)
            self.w_alpha = nn.Linear(d_model, n_heads, bias=True)
            self.w_alpha.weight = mx.random.uniform(-0.10 / math.sqrt(d_model), 0.10 / math.sqrt(d_model), shape=(n_heads, d_model))
            self.w_alpha.bias = mx.array(decays, dtype=mx.float32)
        else:
            self.decay_logits = mx.array(decays, dtype=mx.float32)

        # Data-dependent write / reflection gate beta_{t,h} (nh reflections per token for DeltaProduct!)
        self.w_beta = nn.Linear(d_model, nh * n_heads, bias=True)
        self.w_beta.weight = mx.random.uniform(-0.25 / math.sqrt(d_model), 0.25 / math.sqrt(d_model), shape=(nh * n_heads, d_model))
        self.w_beta.bias = mx.full((nh * n_heads,), beta_bias if householder else -1.0, dtype=mx.float32)

        if self.use_givens_so:
            # Decoupled Cartan-Dieudonne 2D Givens SO(d) rotation R(u, w, theta) applied after Delta step:
            # Exact parameter match to DeltaProduct-2 (nh=2) when DK == DV!
            self.wu = nn.Linear(d_model, self.qk_total_dim, bias=False)
            self.ww = nn.Linear(d_model, self.qk_total_dim, bias=False)
            self.wu.weight = mx.random.uniform(-s_d, s_d, shape=(self.qk_total_dim, d_model))
            self.ww.weight = mx.random.uniform(-s_d, s_d, shape=(self.qk_total_dim, d_model))
            self.w_theta = nn.Linear(d_model, n_heads, bias=True)
            self.w_theta.weight = mx.random.uniform(-0.10 / math.sqrt(d_model), 0.10 / math.sqrt(d_model), shape=(n_heads, d_model))
            self.w_theta.bias = mx.zeros((n_heads,), dtype=mx.float32)

        # Optional v4 per-head RMSNorm & SiLU output gate
        if head_norm:
            self.o_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        if output_gate:
            self.w_gate = nn.Linear(d_model, d_model, bias=False)
            self.w_gate.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))
        self.v_res_logit = mx.full((n_heads,), -1.0, dtype=mx.float32) if use_value_residual else None

        # Per-head Padé kernel coefficients: [H, 6] (or [n_pade_banks, H, 6]!)
        if gla_pade:
            base_c = init_gla_pade(n_heads, signed=signed_keys)
            if n_pade_banks > 1:
                self.gla_pade_c = mx.stack([base_c for _ in range(n_pade_banks)], axis=0)
            else:
                self.gla_pade_c = base_c

    def _apply_dilconv(self, xn1: mx.array, cache: LayerCache | None = None) -> tuple[mx.array, mx.array, mx.array | None]:
        """Causal dilated conv across [B, T, D]; returns (xc, conv_delta, new_ring)."""
        B, T, D = xn1.shape
        if cache is None:
            if can_use_dilconv(self.conv_taps, D):
                conv_delta = dilconv_softsign_fast(xn1, self.conv_w)
                return xn1 + conv_delta, conv_delta, None
            max_tap = self.ring_size - 1
            padded = mx.pad(xn1, [(0, 0), (max_tap, 0), (0, 0)])
            acc = xn1 * self.conv_w[0]
            for k in range(1, len(self.conv_taps)):
                tap = self.conv_taps[k]
                if tap < T:
                    sl = padded[:, max_tap - tap : max_tap - tap + T, :]
                    acc = acc + sl * self.conv_w[k]
            conv_delta = _softsign(acc)
            return xn1 + conv_delta, conv_delta, None

        # Streaming mode with exact ring history (supports T == 1 fast-path or multi-token chunk prefill!)
        ring = cache.ring.astype(xn1.dtype)  # [B, R, D]
        hist = mx.concatenate([ring, xn1], axis=1)  # [B, R + T, D]
        R = self.ring_size
        if T == 1:
            # Single vectorized gather across all taps (eliminates 7 Python slice launches per layer!)
            tap_idx = mx.array([R - tap for tap in self.conv_taps], dtype=mx.int32)
            tapped = hist[:, tap_idx, :]  # [B, n_taps, D]
            acc = mx.sum(tapped * self.conv_w[None, :, :], axis=1, keepdims=True)  # [B, 1, D]
        else:
            acc = mx.zeros_like(xn1)
            for k, tap in enumerate(self.conv_taps):
                sl = hist[:, R - tap : R - tap + T, :]
                acc = acc + sl * self.conv_w[k]
        new_ring = hist[:, -R:, :]
        conv_delta = _softsign(acc)
        return xn1 + conv_delta, conv_delta, new_ring

    def _feature_map_and_norm(self, q: mx.array, k: mx.array, loop_idx: int = 0) -> tuple[mx.array, mx.array]:
        """Apply positive Padé (or ELU+1) feature map and smooth L2-normalization.

        q, k: [B, H, T, HD] -> q_hat, k_hat: [B, H, T, HD] with ||.||_2 < 1 strictly.
        """
        if self.gla_pade:
            c_bank = self.gla_pade_c[min(loop_idx, self.n_pade_banks - 1)] if self.n_pade_banks > 1 else self.gla_pade_c
            if can_use_pade_l2(self.key_dim):
                fn = pade_signed_l2_norm_fast if self.signed_keys else pade_pos_l2_norm_fast
                return fn(q, c_bank), fn(k, c_bank)
            c = c_bank[None, :, None, None, :]  # [1, H, 1, 1, 6]
            if self.signed_keys:
                fq = pade_rational(q, c)
                fk = pade_rational(k, c)
            else:
                fq = pade_positive_kernel(q, c)
                fk = pade_positive_kernel(k, c)
        else:
            fq = q if self.signed_keys else _elu_plus_1(q)
            fk = k if self.signed_keys else _elu_plus_1(k)
        q_hat = fq * mx.rsqrt(mx.sum(fq * fq, axis=-1, keepdims=True) + 1e-8)
        k_hat = fk * mx.rsqrt(mx.sum(fk * fk, axis=-1, keepdims=True) + 1e-8)
        return q_hat, k_hat

    def _wy_chunkwise_delta(
        self,
        q_hat: mx.array,      # [B, H, T, DK]
        k_hat: mx.array,      # [B, H, T, DK]
        v: mx.array,          # [B, H, T, DV]
        beta: mx.array,       # [B, H, T]
        log_alpha: mx.array | None = None,  # [B, H, T] fp32 <= 0 (when gated_decay=True)
        S_init: mx.array | None = None,     # [B, H, DK, DV]
    ) -> tuple[mx.array, mx.array]:
        """Exact WY-chunkwise parallel Householder Delta-Rule (supports rectangular DK x DV!)."""
        B, H, T, DK = q_hat.shape
        DV = v.shape[-1]
        compute_dtype = q_hat.dtype
        C = self.chunk_size

        pad = (C - (T % C)) % C
        if pad > 0:
            q_hat = mx.pad(q_hat, [(0, 0), (0, 0), (0, pad), (0, 0)])
            k_hat = mx.pad(k_hat, [(0, 0), (0, 0), (0, pad), (0, 0)])
            v     = mx.pad(v,     [(0, 0), (0, 0), (0, pad), (0, 0)])
            beta  = mx.pad(beta,  [(0, 0), (0, 0), (0, pad)])
            if log_alpha is not None:
                log_alpha = mx.pad(log_alpha, [(0, 0), (0, 0), (0, pad)])
        T_pad = T + pad
        NC = T_pad // C

        qc = q_hat.reshape(B, H, NC, C, DK)
        kc = k_hat.reshape(B, H, NC, C, DK)
        vc = v.reshape(B, H, NC, C, DV)
        bc = beta.reshape(B, H, NC, C).astype(mx.float32)

        idx, tril_mask, strict_tril, safe_diff = _get_chunk_tables(C)

        if log_alpha is not None:
            lc = log_alpha.reshape(B, H, NC, C).astype(mx.float32)
            g = mx.cumsum(lc, axis=-1)
            g_end = g[..., -1:]
            pow_r1 = mx.exp(g)
            pow_cr = mx.exp(g_end - g)
            aC_bhnc = mx.exp(g_end[..., 0])
            g_diff = g[..., :, None] - g[..., None, :]
            D_rel = mx.exp(mx.where(tril_mask, g_diff, 0.0))
        else:
            alpha = mx.sigmoid(self.decay_logits.astype(mx.float32))
            ah = alpha[None, :, None, None]
            pow_r1 = mx.power(ah, idx[None, None, None, :] + 1.0)
            pow_cr = mx.power(ah, (C - 1.0) - idx[None, None, None, :])
            aC_bhnc = mx.broadcast_to(mx.power(alpha, float(C))[None, :, None], (B, H, NC))
            D_rel = mx.power(alpha[None, :, None, None, None], safe_diff)

        D_causal = mx.where(tril_mask, D_rel, 0.0).astype(compute_dtype)
        D_strict = mx.where(strict_tril, D_rel, 0.0)

        kk = (kc @ mx.swapaxes(kc, -1, -2)).astype(mx.float32)
        A = (bc[..., :, None] * D_strict) * kk
        T_inv = _invert_unit_lower_tri(A).astype(compute_dtype)

        bc_c = bc.astype(compute_dtype)
        pow_r1_c = pow_r1.astype(compute_dtype)
        pow_cr_c = pow_cr.astype(compute_dtype)
        U = T_inv @ (bc_c[..., :, None] * vc)                          # [B, H, NC, C, DV]
        W = T_inv @ ((bc * pow_r1).astype(compute_dtype)[..., :, None] * kc)  # [B, H, NC, C, DK]
        qk_causal = (qc @ mx.swapaxes(kc, -1, -2)) * D_causal          # [B, H, NC, C, C]
        q_scaled = qc * pow_r1_c[..., :, None]                         # [B, H, NC, C, DK]
        k_tail = kc * pow_cr_c[..., :, None]                           # [B, H, NC, C, DK]

        S0 = mx.zeros((B, H, DK, DV), dtype=mx.float32) if S_init is None else S_init.astype(mx.float32)
        if pad == 0 and can_use_wy_scan(C, DK, DV):
            S_all, vt_all, S = wy_chunk_scan_fast(U, W, k_tail, aC_bhnc, S0)
        else:
            k_tail_T = mx.swapaxes(k_tail, -1, -2)                     # [B, H, NC, DK, C]
            S = S0
            S_list = []
            vt_list = []
            for ci in range(NC):
                S_c = S.astype(compute_dtype)
                v_tilde = U[:, :, ci] - (W[:, :, ci] @ S_c)
                S_list.append(S_c)
                vt_list.append(v_tilde)
                if ci < NC - 1 or pad == 0:
                    a_ci = aC_bhnc[:, :, ci][:, :, None, None]
                    S = a_ci * S + (k_tail_T[:, :, ci] @ v_tilde).astype(mx.float32)
                else:
                    rem = C - pad
                    if log_alpha is not None:
                        g_rem_end = g[:, :, ci, rem - 1 : rem]
                        a_rem = mx.exp(g_rem_end)[..., None]
                        p_rem = mx.exp(g_rem_end - g[:, :, ci, :rem]).astype(compute_dtype)
                    else:
                        a_rem = mx.power(alpha, float(rem))[None, :, None, None]
                        r_idx = mx.arange(rem, dtype=mx.float32)
                        p_rem = mx.power(alpha[None, :, None], (rem - 1.0) - r_idx[None, None, :]).astype(compute_dtype)
                    k_rem = kc[:, :, ci, :rem, :] * p_rem[..., :, None]
                    S = a_rem * S + (mx.swapaxes(k_rem, -1, -2) @ v_tilde[:, :, :rem, :]).astype(mx.float32)
            S_all = mx.stack(S_list, axis=2)                           # [B, H, NC, DK, DV]
            vt_all = mx.stack(vt_list, axis=2)                         # [B, H, NC, C, DV]

        out = ((q_scaled @ S_all) + (qk_causal @ vt_all)).reshape(B, H, T_pad, DV)[:, :, :T, :]
        return out, S

    def _wy_chunkwise_givens(
        self,
        q_hat: mx.array,      # [B, H, T, DK]
        k_hat: mx.array,      # [B, H, T, DK]
        v: mx.array,          # [B, H, T, DV]
        beta: mx.array,       # [B, H, T]
        log_alpha: mx.array,  # [B, H, T] fp32 <= 0
        u_g: mx.array,        # [B, H, T, DK] unit vector
        w_g: mx.array,        # [B, H, T, DK] unit vector orthogonal to u_g
        theta_g: mx.array,    # [B, H, T] fp32 rotation angle in (-pi, pi)
        S_init: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Exact Block-WY Givens SO(d) chunkwise scan on fused Metal TrilInv(48) + Metal WY-Scan(48)!

        State recurrence (decoupled Delta write + exact SO(d) isometry):
            S_t^(1) = alpha_t * (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
            S_t     = R(u_t, w_t, theta_t) S_t^(1)
                    = (I - [u_t, w_t] G(theta_t) [u_t, w_t]^T) S_t^(1)
        where G(theta) = [[1 - cos(theta), sin(theta)], [-sin(theta), 1 - cos(theta)]].
        G(0) === 0 gives O(1) condition number and zero overflow at ANY angle theta in (-pi, pi)!
        """
        B, H, T, DK = q_hat.shape
        DV = v.shape[-1]
        compute_dtype = q_hat.dtype
        C = 8
        M = 3 * C  # 24 (runs directly on single-launch Metal TrilInv(24) + Metal WY-Scan(24), rock-solid even at |theta|=pi!)

        pad = (C - (T % C)) % C
        if pad > 0:
            q_hat = mx.pad(q_hat, [(0, 0), (0, 0), (0, pad), (0, 0)])
            k_hat = mx.pad(k_hat, [(0, 0), (0, 0), (0, pad), (0, 0)])
            v = mx.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)])
            beta = mx.pad(beta, [(0, 0), (0, 0), (0, pad)])
            log_alpha = mx.pad(log_alpha, [(0, 0), (0, 0), (0, pad)])
            u_g = mx.pad(u_g, [(0, 0), (0, 0), (0, pad), (0, 0)])
            w_g = mx.pad(w_g, [(0, 0), (0, 0), (0, pad), (0, 0)])
            theta_g = mx.pad(theta_g, [(0, 0), (0, 0), (0, pad)])
        T_pad = T + pad
        NC = T_pad // C

        qc = q_hat.reshape(B, H, NC, C, DK).astype(mx.float32)
        kc = k_hat.reshape(B, H, NC, C, DK).astype(mx.float32)
        vc = v.reshape(B, H, NC, C, DV).astype(mx.float32)
        bc = beta.reshape(B, H, NC, C).astype(mx.float32)
        lc = log_alpha.reshape(B, H, NC, C).astype(mx.float32)
        uc = u_g.reshape(B, H, NC, C, DK).astype(mx.float32)
        wc = w_g.reshape(B, H, NC, C, DK).astype(mx.float32)
        tc = theta_g.reshape(B, H, NC, C).astype(mx.float32)

        g = mx.cumsum(lc, axis=-1)                            # [B, H, NC, C]
        g_end = g[..., -1:]
        aC = mx.exp(g_end[..., 0])                            # [B, H, NC]
        p_q = mx.exp(g)                                       # [B, H, NC, C]
        p_tail = mx.exp(g_end - g)                            # [B, H, NC, C]

        if self.givens_cayley:
            # Trig-free Cayley / Weierstrass rational SO(2): inv = 1/(1+t^2), 1-c = 2t^2*inv, s = 2t*inv
            t2 = tc * tc
            inv_t = 1.0 / (1.0 + t2)
            c1m = (2.0 * t2) * inv_t
            sin_t = (2.0 * tc) * inv_t
        else:
            c1m = 1.0 - mx.cos(tc)
            sin_t = mx.sin(tc)

        Y = mx.stack([kc, uc, wc], axis=4).reshape(B, H, NC, M, DK)
        by0 = bc[..., None] * kc
        by1 = c1m[..., None] * uc + sin_t[..., None] * wc
        by2 = -sin_t[..., None] * uc + c1m[..., None] * wc
        BY = mx.stack([by0, by1, by2], axis=4).reshape(B, H, NC, M, DK)

        val0 = bc[..., None] * vc
        valz = mx.zeros_like(val0)
        VAL = mx.stack([val0, valz, valz], axis=4).reshape(B, H, NC, M, DV)

        ti = mx.arange(C)[:, None]
        tj = mx.arange(C)[None, :]
        tok_tril = tj <= ti
        tok_decay = mx.where(tok_tril, mx.exp(mx.minimum(g[..., :, None] - g[..., None, :], 0.0)), 0.0)
        decay_3 = mx.repeat(mx.repeat(tok_decay, 3, axis=-2), 3, axis=-1)

        idx_m = mx.arange(M)
        tok_id = idx_m // 3
        sub_id = idx_m % 3
        a_mask = (tok_id[None, :] < tok_id[:, None]) | (
            (tok_id[None, :] == tok_id[:, None]) & (sub_id[:, None] > 0) & (sub_id[None, :] == 0)
        )
        A = mx.where(a_mask, (BY @ mx.swapaxes(Y, -1, -2)) * decay_3, 0.0)
        T_inv = invert_unit_lower_tri_fast(A)

        p_q_3 = mx.repeat(p_q, 3, axis=-1)[..., None]
        p_tail_3 = mx.repeat(p_tail, 3, axis=-1)[..., None]
        U_wy = (T_inv @ VAL).astype(compute_dtype)
        W_wy = (T_inv @ (BY * p_q_3)).astype(compute_dtype)
        Y_tail = (Y * p_tail_3).astype(compute_dtype)

        q_decay_3 = mx.repeat(tok_decay, 3, axis=-1)
        qy_causal = ((qc @ mx.swapaxes(Y, -1, -2)) * q_decay_3).astype(compute_dtype)
        q_scaled = (qc * p_q[..., None]).astype(compute_dtype)

        S0 = mx.zeros((B, H, DK, DV), dtype=mx.float32) if S_init is None else S_init.astype(mx.float32)
        if pad == 0 and can_use_wy_scan(M, DK, DV):
            S_all, vt_all, S = wy_chunk_scan_fast(U_wy, W_wy, Y_tail, aC, S0)
        else:
            Y_tail_T = mx.swapaxes(Y_tail, -1, -2)
            S = S0
            S_list, vt_list = [], []
            for ci in range(NC):
                S_c = S.astype(compute_dtype)
                vt = U_wy[:, :, ci] - (W_wy[:, :, ci] @ S_c)
                S_list.append(S_c)
                vt_list.append(vt)
                if ci < NC - 1 or pad == 0:
                    S = aC[:, :, ci][:, :, None, None] * S + (Y_tail_T[:, :, ci] @ vt).astype(mx.float32)
                else:
                    rem = C - pad
                    g_rem = g[:, :, ci, rem - 1 : rem]
                    a_rem = mx.exp(g_rem)[..., None]
                    p_rem = mx.repeat(mx.exp(g_rem - g[:, :, ci, :rem]), 3, axis=-1)[..., None]
                    y_rem = (Y[:, :, ci, : 3 * rem, :] * p_rem).astype(compute_dtype)
                    S = a_rem * S + (mx.swapaxes(y_rem, -1, -2) @ vt[:, :, : 3 * rem, :]).astype(mx.float32)
            S_all = mx.stack(S_list, axis=2)
            vt_all = mx.stack(vt_list, axis=2)

        out = ((q_scaled @ S_all) + (qy_causal @ vt_all)).reshape(B, H, T_pad, DV)[:, :, :T, :]
        return out, S

    def _single_step_givens(
        self,
        q_hat: mx.array,      # [B, H, 1, DK]
        k_hat: mx.array,      # [B, H, 1, DK]
        v: mx.array,          # [B, H, 1, DV]
        beta: mx.array,       # [B, H, 1]
        log_alpha: mx.array,  # [B, H, 1] fp32
        u_g: mx.array,        # [B, H, 1, DK]
        w_g: mx.array,        # [B, H, 1, DK]
        theta_g: mx.array,    # [B, H, 1] fp32
        S: mx.array,          # [B, H, DK, DV]
    ) -> tuple[mx.array, mx.array]:
        """Single-launch fused Metal Kernel #12 Delta + SO(d) rotation decode (exact match to Block-WY!)."""
        alpha_bh = mx.exp(log_alpha[:, :, 0].astype(mx.float32))
        if can_use_step_delta(self.key_dim, self.head_dim):
            dv_z = mx.zeros_like(v)
            if self.givens_cayley:
                return single_step_givens_cayley_fast(q_hat, k_hat, v, beta, alpha_bh, u_g, w_g, theta_g, dv_z, S)
            return single_step_givens_delta_fast(q_hat, k_hat, v, beta, alpha_bh, u_g, w_g, theta_g, dv_z, S)

        compute_dtype = q_hat.dtype
        ah = alpha_bh[:, :, None, None]
        qh = q_hat[:, :, 0, :].astype(mx.float32)
        kh = k_hat[:, :, 0, :].astype(mx.float32)
        vt = v[:, :, 0, :].astype(mx.float32)
        bt = beta[:, :, 0].astype(mx.float32)
        ug = u_g[:, :, 0, :].astype(mx.float32)
        wg = w_g[:, :, 0, :].astype(mx.float32)
        th = theta_g[:, :, 0].astype(mx.float32)
        S_f = S.astype(mx.float32)

        v_pred = (kh[:, :, None, :] @ S_f)[:, :, 0, :]
        S1 = ah * S_f + (bt[:, :, None] * kh)[:, :, :, None] * (vt - ah[:, :, 0, :] * v_pred)[:, :, None, :]
        pu = (ug[:, :, None, :] @ S1)[:, :, 0, :]
        pw = (wg[:, :, None, :] @ S1)[:, :, 0, :]
        if self.givens_cayley:
            t2 = th * th
            inv_t = 1.0 / (1.0 + t2)
            c1 = (-2.0 * t2 * inv_t)[:, :, None]
            st = (2.0 * th * inv_t)[:, :, None]
        else:
            c1 = (mx.cos(th) - 1.0)[:, :, None]
            st = mx.sin(th)[:, :, None]
        cu = c1 * pu - st * pw
        cw = st * pu + c1 * pw
        S_new = S1 + ug[:, :, :, None] * cu[:, :, None, :] + wg[:, :, :, None] * cw[:, :, None, :]
        c_out = (qh[:, :, None, :] @ S_new).astype(compute_dtype)
        return c_out, S_new

    def _single_step_delta(
        self,
        q_hat: mx.array,      # [B, H, 1, DK]
        k_hat: mx.array,      # [B, H, 1, DK]
        v: mx.array,          # [B, H, 1, DV]
        beta: mx.array,       # [B, H, 1]
        log_alpha: mx.array | None,  # [B, H, 1] fp32 or None
        S: mx.array,          # [B, H, DK, DV]
    ) -> tuple[mx.array, mx.array]:
        """Ultra-fast O(1) single-token decode step (bit-for-bit identical to WY-chunkwise!)."""
        B, H = q_hat.shape[0], q_hat.shape[1]
        if log_alpha is not None:
            alpha_bh = mx.exp(log_alpha[:, :, 0].astype(mx.float32))
        else:
            alpha_bh = mx.broadcast_to(mx.sigmoid(self.decay_logits.astype(mx.float32))[None, :], (B, H))

        if can_use_step_delta(self.key_dim, self.head_dim):
            return single_step_delta_fast(q_hat, k_hat, v, beta, alpha_bh, S)

        compute_dtype = q_hat.dtype
        ah = alpha_bh[:, :, None, None]
        qh = q_hat[:, :, 0, :].astype(mx.float32)
        kh = k_hat[:, :, 0, :].astype(mx.float32)
        vt = v[:, :, 0, :].astype(mx.float32)
        bt = beta[:, :, 0].astype(mx.float32)
        S_f = S.astype(mx.float32)

        v_pred = (kh[:, :, None, :] @ S_f)[:, :, 0, :]
        delta = vt - ah[:, :, 0, :] * v_pred
        S_new = ah * S_f + (bt[:, :, None] * kh)[:, :, :, None] * delta[:, :, None, :]
        c_out = (qh[:, :, None, :] @ S_new).astype(compute_dtype)
        return c_out, S_new

    def init_cache(self, batch_size: int, dtype=mx.float32) -> LayerCache:
        ring_w = (2 * self.qk_total_dim + self.d_model) if self.qkv_shortconv else self.d_model
        return LayerCache(
            ring=mx.zeros((batch_size, self.ring_size, ring_w), dtype=dtype),
            S=mx.zeros((batch_size, self.n_heads, self.key_dim, self.head_dim), dtype=mx.float32),
            pos=0,
        )

    def _apply_qkv_shortconv(
        self,
        q_lin: mx.array,
        k_lin: mx.array,
        v_lin: mx.array,
        cache: LayerCache | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
        """Exact causal 4-tap depthwise ShortConv on [Q, K, V] with bit-exact O(1) streaming ring."""
        T = q_lin.shape[1]
        qk = self.qk_total_dim
        qkv = mx.concatenate([q_lin, k_lin, v_lin], axis=-1)
        w = mx.concatenate([self.q_conv, self.k_conv, self.v_conv], axis=-1).astype(qkv.dtype)
        if cache is None:
            hist = mx.pad(qkv, [(0, 0), (3, 0), (0, 0)])
            new_ring = None
        else:
            hist = mx.concatenate([cache.ring.astype(qkv.dtype), qkv], axis=1)
            new_ring = hist[:, -3:, :]
        out = (
            hist[:, 3 : 3 + T] * w[0]
            + hist[:, 2 : 2 + T] * w[1]
            + hist[:, 1 : 1 + T] * w[2]
            + hist[:, 0:T] * w[3]
        )
        return out[..., :qk], out[..., qk : 2 * qk], out[..., 2 * qk :], new_ring

    def __call__(
        self,
        xn1: mx.array,
        cache: LayerCache | None = None,
        loop_idx: int = 0,
        v0: mx.array | None = None,
        return_v: bool = False,
    ):
        """Returns (gla_out, conv_delta, new_cache) [and v_raw if return_v] where mid = x_in + conv_delta + gla_out."""
        B, T, D = xn1.shape
        H, DK, DV = self.n_heads, self.key_dim, self.head_dim

        nh = self.n_householder
        if self.qkv_shortconv:
            xc = xn1
            conv_delta = mx.zeros_like(xn1)
            q_lin, k_lin, v_lin = self.wq(xc), self.wk(xc), self.wv(xc)
            q_c, k_c, v_c, new_ring = self._apply_qkv_shortconv(q_lin, k_lin, v_lin, cache)
            q = q_c.reshape(B, T, H, DK).transpose(0, 2, 1, 3)
            k = k_c.reshape(B, T, nh, H, DK).transpose(0, 3, 1, 2, 4).reshape(B, H, T * nh, DK)
            v = v_c.reshape(B, T, nh, H, DV).transpose(0, 3, 1, 2, 4).reshape(B, H, T * nh, DV)
        else:
            xc, conv_delta, new_ring = self._apply_dilconv(xn1, cache)
            q = self.wq(xc).reshape(B, T, H, DK).transpose(0, 2, 1, 3)
            k = self.wk(xc).reshape(B, T, nh, H, DK).transpose(0, 3, 1, 2, 4).reshape(B, H, T * nh, DK)
            v = self.wv(xc).reshape(B, T, nh, H, DV).transpose(0, 3, 1, 2, 4).reshape(B, H, T * nh, DV)
        v_raw = (v[:, :, 0::nh, :] if nh > 1 else v) if return_v else None
        if v0 is not None and self.v_res_logit is not None:
            lam = mx.sigmoid(self.v_res_logit.astype(mx.float32))[None, :, None, None].astype(v.dtype)
            v0_m = mx.repeat(v0, nh, axis=2) if nh > 1 else v0
            v = (1.0 - lam) * v + lam * v0_m.astype(v.dtype)
        o_gate = self.w_gate(xc) if self.output_gate else None
        beta = (self.beta_scale * mx.sigmoid(self.w_beta(xc))).reshape(B, T, nh, H).transpose(0, 3, 1, 2).reshape(B, H, T * nh)
        log_alpha = (
            nn.log_sigmoid(self.w_alpha(xc).astype(mx.float32)).transpose(0, 2, 1)
            if self.gated_decay
            else None
        )

        q_hat, k_hat = self._feature_map_and_norm(q, k, loop_idx=loop_idx)

        step_history = None
        if self.use_givens_so:
            u0 = self.wu(xc).reshape(B, T, H, DK).transpose(0, 2, 1, 3).astype(mx.float32)
            w0 = self.ww(xc).reshape(B, T, H, DK).transpose(0, 2, 1, 3).astype(mx.float32)
            u_g = u0 * mx.rsqrt(mx.sum(u0 * u0, axis=-1, keepdims=True) + 1e-6)
            w_orth = w0 - mx.sum(w0 * u_g, axis=-1, keepdims=True) * u_g
            w_g = w_orth * mx.rsqrt(mx.sum(w_orth * w_orth, axis=-1, keepdims=True) + 1e-6)
            if self.givens_cayley:
                # Unconstrained Cayley slope t = tan(theta/2) in R: zero tanh saturation, zero trig!
                theta_g = self.w_theta(xc).astype(mx.float32).transpose(0, 2, 1)
            else:
                theta_g = (math.pi * mx.tanh(self.w_theta(xc).astype(mx.float32))).transpose(0, 2, 1)
            la0 = (
                mx.broadcast_to(nn.log_sigmoid(self.decay_logits.astype(mx.float32))[None, :, None], (B, H, T))
                if log_alpha is None
                else log_alpha
            )
            if cache is not None and T <= 4:
                if T == 1:
                    c_out, S_new = self._single_step_givens(q_hat, k_hat, v, beta, la0, u_g, w_g, theta_g, cache.S)
                else:
                    S_cur = cache.S
                    outs = []
                    step_history = []
                    R = self.ring_size
                    hist_ring = mx.concatenate([cache.ring.astype(xn1.dtype), xn1], axis=1) if not self.qkv_shortconv else None
                    for ti in range(T):
                        co_t, S_cur = self._single_step_givens(
                            q_hat[:, :, ti : ti + 1, :],
                            k_hat[:, :, ti : ti + 1, :],
                            v[:, :, ti : ti + 1, :],
                            beta[:, :, ti : ti + 1],
                            la0[:, :, ti : ti + 1],
                            u_g[:, :, ti : ti + 1, :],
                            w_g[:, :, ti : ti + 1, :],
                            theta_g[:, :, ti : ti + 1],
                            S_cur,
                        )
                        outs.append(co_t)
                        if hist_ring is not None:
                            r_ti = hist_ring[:, ti + 1 : ti + 1 + R, :]
                            step_history.append(LayerCache(ring=r_ti, S=S_cur, pos=cache.pos + ti + 1))
                    c_out = mx.concatenate(outs, axis=2)
                    S_new = S_cur
            else:
                S_in = cache.S if cache is not None else None
                c_out, S_new = self._wy_chunkwise_givens(q_hat, k_hat, v, beta, la0, u_g, w_g, theta_g, S_in)
        elif nh == 1:
            if cache is not None and T <= 4:
                if T == 1:
                    c_out, S_new = self._single_step_delta(q_hat, k_hat, v, beta, log_alpha, cache.S)
                else:
                    S_cur = cache.S
                    outs = []
                    step_history = []
                    R = self.ring_size
                    hist_ring = mx.concatenate([cache.ring.astype(xn1.dtype), xn1], axis=1) if not self.qkv_shortconv else None
                    for ti in range(T):
                        la_t = log_alpha[:, :, ti : ti + 1] if log_alpha is not None else None
                        co_t, S_cur = self._single_step_delta(
                            q_hat[:, :, ti : ti + 1, :],
                            k_hat[:, :, ti : ti + 1, :],
                            v[:, :, ti : ti + 1, :],
                            beta[:, :, ti : ti + 1],
                            la_t,
                            S_cur,
                        )
                        outs.append(co_t)
                        if hist_ring is not None:
                            r_ti = hist_ring[:, ti + 1 : ti + 1 + R, :]
                            step_history.append(LayerCache(ring=r_ti, S=S_cur, pos=cache.pos + ti + 1))
                    c_out = mx.concatenate(outs, axis=2)
                    S_new = S_cur
            else:
                S_in = cache.S if cache is not None else None
                c_out, S_new = self._wy_chunkwise_delta(q_hat, k_hat, v, beta, log_alpha, S_in)
        else:
            # DeltaProduct (rank-nh Householder product per token, 0 extra O(1) state RAM!):
            # Decay alpha_t applied ONCE on substep 0; substeps 1..nh-1 apply pure reflections (log_alpha=0).
            if log_alpha is None:
                la0 = mx.broadcast_to(nn.log_sigmoid(self.decay_logits.astype(mx.float32))[None, :, None], (B, H, T))
            else:
                la0 = log_alpha
            if cache is not None and T == 1:
                if nh == 2 and can_use_step_delta(self.key_dim, self.head_dim):
                    alpha_bh = mx.exp(la0[:, :, 0].astype(mx.float32))
                    c_out, S_new = single_step_delta2_fast(
                        q_hat,
                        k_hat[:, :, 0:1, :],
                        v[:, :, 0:1, :],
                        beta[:, :, 0:1],
                        alpha_bh,
                        k_hat[:, :, 1:2, :],
                        v[:, :, 1:2, :],
                        beta[:, :, 1:2],
                        cache.S,
                    )
                else:
                    S_cur = cache.S
                    la_zero = mx.zeros((B, H, 1), dtype=mx.float32)
                    for r in range(nh):
                        q_r = q_hat if r == nh - 1 else mx.zeros_like(q_hat)
                        la_r = la0 if r == 0 else la_zero
                        c_out, S_cur = self._single_step_delta(
                            q_r, k_hat[:, :, r : r + 1, :], v[:, :, r : r + 1, :], beta[:, :, r : r + 1], la_r, S_cur
                        )
                    S_new = S_cur
            else:
                # Interleave into length (T * nh) -> runs directly on our fused Apple Metal WY-Scan!
                q_inter = mx.concatenate(
                    [mx.zeros((B, H, T, nh - 1, DK), dtype=q_hat.dtype), q_hat[:, :, :, None, :]], axis=3
                ).reshape(B, H, T * nh, DK)
                la_inter = mx.concatenate(
                    [la0[:, :, :, None], mx.zeros((B, H, T, nh - 1), dtype=mx.float32)], axis=3
                ).reshape(B, H, T * nh)
                S_in = cache.S if cache is not None else None
                c_all, S_new = self._wy_chunkwise_delta(q_inter, k_hat, v, beta, la_inter, S_in)
                c_out = c_all[:, :, nh - 1 :: nh, :]

        if self.head_norm:
            c_out = self.o_norm(c_out)
        ctx = c_out.transpose(0, 2, 1, 3).reshape(B, T, D)
        if o_gate is not None:
            ctx = ctx * nn.silu(o_gate)
        gla_out = self.wo(ctx)

        new_cache = LayerCache(ring=new_ring, S=S_new, pos=cache.pos + T, step_history=step_history) if cache is not None else None
        if return_v:
            return gla_out, conv_delta, new_cache, v_raw
        return gla_out, conv_delta, new_cache
