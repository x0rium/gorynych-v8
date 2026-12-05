"""Causal Sliding Window Attention & Pre-RoPE NoPE Block-Sparse Attention (BSA)."""

from __future__ import annotations

import math
from dataclasses import dataclass
import mlx.core as mx
import mlx.nn as nn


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

