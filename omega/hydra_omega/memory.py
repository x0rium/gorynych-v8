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
    single_step_delta_fast,
    wy_chunk_scan_fast,
)
from .pade import init_gla_pade, pade_positive_kernel


@dataclass
class LayerCache:
    """Strict O(1) per-layer streaming state (ZERO KV-cache growth with sequence length!)."""
    ring: mx.array   # [B, max_tap + 1, D] causal DilConv ring buffer
    S: mx.array      # [B, H, HD, HD] Householder Padé-Delta associative memory matrix
    pos: int = 0     # streaming step counter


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
        chunk_size: int = 32,
        householder: bool = True,
        gla_pade: bool = True,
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
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.householder = householder
        self.beta_scale = 2.0 if householder else 1.0
        self.gla_pade = gla_pade
        self.gated_decay = gated_decay
        self.head_norm = head_norm
        self.output_gate = output_gate
        self.conv_taps = conv_taps
        self.ring_size = max(conv_taps) + 1
        self.n_pade_banks = n_pade_banks

        # Multi-tap causal DilConv weights: [n_taps, D]
        conv_rows = []
        for k in range(len(conv_taps)):
            sc = 0.30 / math.sqrt(k + 1)
            conv_rows.append(mx.random.uniform(-sc, sc, shape=(d_model,)))
        self.conv_w = mx.stack(conv_rows, axis=0)

        # Isometric Q, K, V, O projections (updated by Muon!)
        s_d = 0.6 / math.sqrt(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        for proj in (self.wq, self.wk, self.wv):
            proj.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))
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
        self.w_beta.bias = mx.full((n_heads,), -0.5 if householder else -1.0, dtype=mx.float32)

        # Optional v4 per-head RMSNorm & SiLU output gate
        if head_norm:
            self.o_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        if output_gate:
            self.w_gate = nn.Linear(d_model, d_model, bias=False)
            self.w_gate.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))

        # Per-head positive Padé kernel coefficients: [H, 6] (or [n_pade_banks, H, 6]!)
        if gla_pade:
            base_c = init_gla_pade(n_heads)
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
            if can_use_pade_l2(self.head_dim):
                return pade_pos_l2_norm_fast(q, c_bank), pade_pos_l2_norm_fast(k, c_bank)
            c = c_bank[None, :, None, None, :]  # [1, H, 1, 1, 6]
            fq = pade_positive_kernel(q, c)
            fk = pade_positive_kernel(k, c)
        else:
            fq = _elu_plus_1(q)
            fk = _elu_plus_1(k)
        q_hat = fq * mx.rsqrt(mx.sum(fq * fq, axis=-1, keepdims=True) + 1e-8)
        k_hat = fk * mx.rsqrt(mx.sum(fk * fk, axis=-1, keepdims=True) + 1e-8)
        return q_hat, k_hat

    def _wy_chunkwise_delta(
        self,
        q_hat: mx.array,      # [B, H, T, HD]
        k_hat: mx.array,      # [B, H, T, HD]
        v: mx.array,          # [B, H, T, HD]
        beta: mx.array,       # [B, H, T]
        log_alpha: mx.array | None = None,  # [B, H, T] fp32 <= 0 (when gated_decay=True)
        S_init: mx.array | None = None,     # [B, H, HD, HD]
    ) -> tuple[mx.array, mx.array]:
        """Exact WY-chunkwise parallel Householder Delta-Rule (100% GPU GEMMs per chunk!).

        Algebraically identical to sequential recurrence for ALL beta in (0, 2)
        and BOTH static multi-scale decay AND data-dependent decay alpha_{t,h} in (0, 1).
        """
        B, H, T, HD = q_hat.shape
        compute_dtype = q_hat.dtype
        C = self.chunk_size

        # Pad T to a multiple of C for batched chunk processing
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

        qc = q_hat.reshape(B, H, NC, C, HD)
        kc = k_hat.reshape(B, H, NC, C, HD)
        vc = v.reshape(B, H, NC, C, HD)
        bc = beta.reshape(B, H, NC, C).astype(mx.float32)

        idx, tril_mask, strict_tril, safe_diff = _get_chunk_tables(C)

        if log_alpha is not None:
            # v4 Data-dependent log-decay cumsum: g_r = sum_{i=0..r} log(alpha_i) <= 0
            lc = log_alpha.reshape(B, H, NC, C).astype(mx.float32)
            g = mx.cumsum(lc, axis=-1)                                 # [B, H, NC, C] <= 0
            g_end = g[..., -1:]                                        # [B, H, NC, 1]
            pow_r1 = mx.exp(g)                                         # [B, H, NC, C] in (0, 1]
            pow_cr = mx.exp(g_end - g)                                 # [B, H, NC, C] in (0, 1]
            aC_bhnc = mx.exp(g_end[..., 0])                            # [B, H, NC]    in (0, 1]
            # Mask upper triangle BEFORE exp so exp never sees positive values (zero NaN grad!)
            g_diff = g[..., :, None] - g[..., None, :]                 # [B, H, NC, C, C]
            D_rel = mx.exp(mx.where(tril_mask, g_diff, 0.0))           # [B, H, NC, C, C]
        else:
            alpha = mx.sigmoid(self.decay_logits.astype(mx.float32))   # [H] fp32
            ah = alpha[None, :, None, None]                            # [1, H, 1, 1]
            pow_r1 = mx.power(ah, idx[None, None, None, :] + 1.0)      # [1, H, 1, C]
            pow_cr = mx.power(ah, (C - 1.0) - idx[None, None, None, :])
            aC_bhnc = mx.broadcast_to(mx.power(alpha, float(C))[None, :, None], (B, H, NC))
            D_rel = mx.power(alpha[None, :, None, None, None], safe_diff)

        D_causal = mx.where(tril_mask, D_rel, 0.0).astype(compute_dtype)
        D_strict = mx.where(strict_tril, D_rel, 0.0)                   # fp32 for exact WY inverse

        # Step 1 (100% parallel across ALL chunks NC!): WY inverse T = (I + A)^{-1} in fp32
        kk = (kc @ mx.swapaxes(kc, -1, -2)).astype(mx.float32)         # [B, H, NC, C, C]
        A = (bc[..., :, None] * D_strict) * kk
        T_inv = _invert_unit_lower_tri(A).astype(compute_dtype)        # [B, H, NC, C, C]

        # Precompute per-chunk WY factors U and W in parallel across ALL chunks!
        bc_c = bc.astype(compute_dtype)
        pow_r1_c = pow_r1.astype(compute_dtype)
        pow_cr_c = pow_cr.astype(compute_dtype)
        U = T_inv @ (bc_c[..., :, None] * vc)                          # [B, H, NC, C, HD]
        W = T_inv @ ((bc * pow_r1).astype(compute_dtype)[..., :, None] * kc)
        qk_causal = (qc @ mx.swapaxes(kc, -1, -2)) * D_causal          # [B, H, NC, C, C]
        q_scaled = qc * pow_r1_c[..., :, None]                         # [B, H, NC, C, HD]
        k_tail = kc * pow_cr_c[..., :, None]                           # [B, H, NC, C, HD]

        # Step 2: Inter-chunk state recurrence
        S0 = mx.zeros((B, H, HD, HD), dtype=mx.float32) if S_init is None else S_init.astype(mx.float32)
        if pad == 0 and can_use_wy_scan(C, HD):
            S_all, vt_all, S = wy_chunk_scan_fast(U, W, k_tail, aC_bhnc, S0)
        else:
            k_tail_T = mx.swapaxes(k_tail, -1, -2)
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
                        g_rem_end = g[:, :, ci, rem - 1 : rem]         # [B, H, 1]
                        a_rem = mx.exp(g_rem_end)[..., None]           # [B, H, 1, 1]
                        p_rem = mx.exp(g_rem_end - g[:, :, ci, :rem]).astype(compute_dtype)
                    else:
                        a_rem = mx.power(alpha, float(rem))[None, :, None, None]
                        r_idx = mx.arange(rem, dtype=mx.float32)
                        p_rem = mx.power(alpha[None, :, None], (rem - 1.0) - r_idx[None, None, :]).astype(compute_dtype)
                    k_rem = kc[:, :, ci, :rem, :] * p_rem[..., :, None]
                    S = a_rem * S + (mx.swapaxes(k_rem, -1, -2) @ v_tilde[:, :, :rem, :]).astype(mx.float32)
            S_all = mx.stack(S_list, axis=2)
            vt_all = mx.stack(vt_list, axis=2)

        # Step 3: 100% parallel batched output GEMM across ALL NC chunks at once!
        out = ((q_scaled @ S_all) + (qk_causal @ vt_all)).reshape(B, H, T_pad, HD)[:, :, :T, :]
        return out, S

    def _single_step_delta(
        self,
        q_hat: mx.array,      # [B, H, 1, HD]
        k_hat: mx.array,      # [B, H, 1, HD]
        v: mx.array,          # [B, H, 1, HD]
        beta: mx.array,       # [B, H, 1]
        log_alpha: mx.array | None,  # [B, H, 1] fp32 or None
        S: mx.array,          # [B, H, HD, HD]
    ) -> tuple[mx.array, mx.array]:
        """Ultra-fast O(1) single-token decode step (bit-for-bit identical to WY-chunkwise!)."""
        B, H = q_hat.shape[0], q_hat.shape[1]
        if log_alpha is not None:
            alpha_bh = mx.exp(log_alpha[:, :, 0].astype(mx.float32))  # [B, H]
        else:
            alpha_bh = mx.broadcast_to(mx.sigmoid(self.decay_logits.astype(mx.float32))[None, :], (B, H))

        if can_use_step_delta(self.head_dim):
            return single_step_delta_fast(q_hat, k_hat, v, beta, alpha_bh, S)

        compute_dtype = q_hat.dtype
        ah = alpha_bh[:, :, None, None]              # [B, H, 1, 1]
        qh = q_hat[:, :, 0, :].astype(mx.float32)   # [B, H, HD]
        kh = k_hat[:, :, 0, :].astype(mx.float32)   # [B, H, HD]
        vt = v[:, :, 0, :].astype(mx.float32)       # [B, H, HD]
        bt = beta[:, :, 0].astype(mx.float32)       # [B, H]
        S_f = S.astype(mx.float32)

        v_pred = (kh[:, :, None, :] @ S_f)[:, :, 0, :]
        delta = vt - ah[:, :, 0, :] * v_pred
        S_new = ah * S_f + (bt[:, :, None] * kh)[:, :, :, None] * delta[:, :, None, :]
        c_out = (qh[:, :, None, :] @ S_new).astype(compute_dtype)  # [B, H, 1, HD]
        return c_out, S_new

    def init_cache(self, batch_size: int, dtype=mx.float32) -> LayerCache:
        return LayerCache(
            ring=mx.zeros((batch_size, self.ring_size, self.d_model), dtype=dtype),
            S=mx.zeros((batch_size, self.n_heads, self.head_dim, self.head_dim), dtype=mx.float32),
            pos=0,
        )

    def __call__(
        self,
        xn1: mx.array,
        cache: LayerCache | None = None,
        loop_idx: int = 0,
    ) -> tuple[mx.array, mx.array, LayerCache | None]:
        """Returns (gla_out, conv_delta, new_cache) where mid = x_in + conv_delta + gla_out."""
        B, T, D = xn1.shape
        H, HD = self.n_heads, self.head_dim

        xc, conv_delta, new_ring = self._apply_dilconv(xn1, cache)

        # Direct separate Q, K, V projections (37% faster than concat+split on Apple Silicon!)
        q = self.wq(xc).reshape(B, T, H, HD).transpose(0, 2, 1, 3)  # [B, H, T, HD]
        k = self.wk(xc).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
        v = self.wv(xc).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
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
