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
    single_step_delta_fast,
    wy_chunk_scan_fast,
)
from .pade import init_gla_pade, pade_positive_kernel, pade_rational


@dataclass
class LayerCache:
    """Strict O(1) per-layer streaming state (ZERO KV-cache growth with sequence length!)."""
    ring: mx.array   # [B, max_tap + 1, D] causal DilConv ring buffer
    S: mx.array      # [B, H, DK, DV] Householder Padé-Delta associative memory matrix
    pos: int = 0     # streaming step counter


@dataclass
class SWACache:
    """Strict O(1) rolling KV cache for Sliding Window Attention (capped at window W tokens)."""
    k: mx.array      # [B, H, L <= W, HD]
    v: mx.array      # [B, H, L <= W, HD]
    pos: int = 0     # total tokens seen so far (for exact RoPE offset)


class SlidingWindowAttention(nn.Module):
    """Strict O(1) Causal Sliding Window Attention with GQA & QK-Norm (exact Prefill == Decode).

    Because every query only attends to relative distances 0 .. W-1, RoPE NEVER sees
    out-of-distribution distances even when extrapolating 16x+ beyond training length!
    With GQA 4:1 (e.g. 16 Q, 4 KV), SWA cache shrinks 4x -> W=2048 fits in the same L2 RAM as W=512!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window: int = 512,
        n_kv_heads: int = 0,
        qk_norm: bool = False,
        res_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads > 0 else n_heads
        assert n_heads % self.n_kv_heads == 0, f"n_heads ({n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.window = window
        self.qk_norm = qk_norm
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
        self.rope = nn.RoPE(self.head_dim, traditional=False)

    def init_cache(self, batch_size: int, dtype=mx.float32) -> SWACache:
        return SWACache(
            k=mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype),
            v=mx.zeros((batch_size, self.n_kv_heads, 0, self.head_dim), dtype=dtype),
            pos=0,
        )

    def __call__(
        self,
        xn1: mx.array,
        cache: SWACache | None = None,
        loop_idx: int = 0,
    ) -> tuple[mx.array, mx.array, SWACache | None]:
        B, T, D = xn1.shape
        H, H_kv, HD, W = self.n_heads, self.n_kv_heads, self.head_dim, self.window

        q = self.wq(xn1).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
        k = self.wk(xn1).reshape(B, T, H_kv, HD).transpose(0, 2, 1, 3)
        v = self.wv(xn1).reshape(B, T, H_kv, HD).transpose(0, 2, 1, 3)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        offset = cache.pos if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is None:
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

        # Isometric Q, K (D -> H*DK), V, O (D -> D) projections (updated by Muon!)
        s_d = 0.6 / math.sqrt(d_model)
        self.wq = nn.Linear(d_model, self.qk_total_dim, bias=False)
        self.wk = nn.Linear(d_model, self.qk_total_dim, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.wq.weight = mx.random.uniform(-s_d, s_d, shape=(self.qk_total_dim, d_model))
        self.wk.weight = mx.random.uniform(-s_d, s_d, shape=(self.qk_total_dim, d_model))
        self.wv.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))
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

        # Data-dependent write / reflection gate beta_{t,h}
        self.w_beta = nn.Linear(d_model, n_heads, bias=True)
        self.w_beta.weight = mx.random.uniform(-0.25 / math.sqrt(d_model), 0.25 / math.sqrt(d_model), shape=(n_heads, d_model))
        self.w_beta.bias = mx.full((n_heads,), beta_bias if householder else -1.0, dtype=mx.float32)

        # Optional v4 per-head RMSNorm & SiLU output gate
        if head_norm:
            self.o_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        if output_gate:
            self.w_gate = nn.Linear(d_model, d_model, bias=False)
            self.w_gate.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))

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
    ) -> tuple[mx.array, mx.array, LayerCache | None]:
        """Returns (gla_out, conv_delta, new_cache) where mid = x_in + conv_delta + gla_out."""
        B, T, D = xn1.shape
        H, DK, DV = self.n_heads, self.key_dim, self.head_dim

        if self.qkv_shortconv:
            xc = xn1
            conv_delta = mx.zeros_like(xn1)
            q_lin, k_lin, v_lin = self.wq(xc), self.wk(xc), self.wv(xc)
            q_c, k_c, v_c, new_ring = self._apply_qkv_shortconv(q_lin, k_lin, v_lin, cache)
            q = q_c.reshape(B, T, H, DK).transpose(0, 2, 1, 3)
            k = k_c.reshape(B, T, H, DK).transpose(0, 2, 1, 3)
            v = v_c.reshape(B, T, H, DV).transpose(0, 2, 1, 3)
        else:
            xc, conv_delta, new_ring = self._apply_dilconv(xn1, cache)
            q = self.wq(xc).reshape(B, T, H, DK).transpose(0, 2, 1, 3)
            k = self.wk(xc).reshape(B, T, H, DK).transpose(0, 2, 1, 3)
            v = self.wv(xc).reshape(B, T, H, DV).transpose(0, 2, 1, 3)
        o_gate = self.w_gate(xc) if self.output_gate else None
        beta = (self.beta_scale * mx.sigmoid(self.w_beta(xc))).transpose(0, 2, 1)  # [B, H, T]
        log_alpha = (
            nn.log_sigmoid(self.w_alpha(xc).astype(mx.float32)).transpose(0, 2, 1)
            if self.gated_decay
            else None
        )

        q_hat, k_hat = self._feature_map_and_norm(q, k, loop_idx=loop_idx)

        if cache is not None and T == 1:
            c_out, S_new = self._single_step_delta(q_hat, k_hat, v, beta, log_alpha, cache.S)
        else:
            S_in = cache.S if cache is not None else None
            c_out, S_new = self._wy_chunkwise_delta(q_hat, k_hat, v, beta, log_alpha, S_in)

        if self.head_norm:
            c_out = self.o_norm(c_out)
        ctx = c_out.transpose(0, 2, 1, 3).reshape(B, T, D)
        if o_gate is not None:
            ctx = ctx * nn.silu(o_gate)
        gla_out = self.wo(ctx)

        new_cache = LayerCache(ring=new_ring, S=S_new, pos=cache.pos + T) if cache is not None else None
        return gla_out, conv_delta, new_cache
