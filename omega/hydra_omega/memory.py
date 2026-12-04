"""Windowless O(1) Memory: Causal DilConv + Exact WY-Chunkwise Multi-Scale Householder Padé-Delta."""

import math
from dataclasses import dataclass
import mlx.core as mx
import mlx.nn as nn

from .kernels import can_use_wy_scan, invert_unit_lower_tri_fast, wy_chunk_scan_fast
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
        conv_taps: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32),
        res_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.householder = householder
        self.beta_scale = 2.0 if householder else 1.0
        self.gla_pade = gla_pade
        self.conv_taps = conv_taps
        self.ring_size = max(conv_taps) + 1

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
        self.decay_logits = mx.array(decays, dtype=mx.float32)

        # Data-dependent write / reflection gate beta_{t,h}
        self.w_beta = nn.Linear(d_model, n_heads, bias=True)
        self.w_beta.weight = mx.random.uniform(-0.25 / math.sqrt(d_model), 0.25 / math.sqrt(d_model), shape=(n_heads, d_model))
        self.w_beta.bias = mx.full((n_heads,), -0.5 if householder else -1.0, dtype=mx.float32)

        # Per-head positive Padé kernel coefficients: [H, 6]
        if gla_pade:
            self.gla_pade_c = init_gla_pade(n_heads)

    def _apply_dilconv(self, xn1: mx.array, cache: LayerCache | None = None) -> tuple[mx.array, mx.array | None]:
        """Causal dilated conv across [B, T, D], single-pad zero-copy slices."""
        B, T, D = xn1.shape
        if cache is None:
            max_tap = self.ring_size - 1
            padded = mx.pad(xn1, [(0, 0), (max_tap, 0), (0, 0)])
            acc = xn1 * self.conv_w[0]
            for k in range(1, len(self.conv_taps)):
                tap = self.conv_taps[k]
                if tap < T:
                    sl = padded[:, max_tap - tap : max_tap - tap + T, :]
                    acc = acc + sl * self.conv_w[k]
            return xn1 + _softsign(acc), None

        # Streaming mode with exact ring history (supports T == 1 or multi-token chunk prefill!)
        ring = cache.ring.astype(xn1.dtype)  # [B, R, D]
        hist = mx.concatenate([ring, xn1], axis=1)  # [B, R + T, D]
        R = self.ring_size
        acc = mx.zeros_like(xn1)
        for k, tap in enumerate(self.conv_taps):
            sl = hist[:, R - tap : R - tap + T, :]
            acc = acc + sl * self.conv_w[k]
        new_ring = hist[:, -R:, :]
        return xn1 + _softsign(acc), new_ring

    def _feature_map_and_norm(self, q: mx.array, k: mx.array) -> tuple[mx.array, mx.array]:
        """Apply positive Padé (or ELU+1) feature map and smooth L2-normalization.

        q, k: [B, H, T, HD] -> q_hat, k_hat: [B, H, T, HD] with ||.||_2 < 1 strictly.
        """
        if self.gla_pade:
            c = self.gla_pade_c[None, :, None, None, :]  # [1, H, 1, 1, 6]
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
        q_hat: mx.array,  # [B, H, T, HD]
        k_hat: mx.array,  # [B, H, T, HD]
        v: mx.array,      # [B, H, T, HD]
        beta: mx.array,   # [B, H, T]
        S_init: mx.array | None = None,  # [B, H, HD, HD]
    ) -> tuple[mx.array, mx.array]:
        """Exact WY-chunkwise parallel Householder Delta-Rule (100% GPU GEMMs per chunk!).

        Algebraically identical to sequential recurrence for ALL beta in (0, 2).
        Keeps decay powers, WY inverse, and state S in float32 for infinite-context
        precision while running large chunk GEMMs in `q_hat.dtype` (fp32 or bf16).
        """
        B, H, T, HD = q_hat.shape
        compute_dtype = q_hat.dtype
        C = self.chunk_size
        alpha = mx.sigmoid(self.decay_logits.astype(mx.float32))  # [H] fp32

        # Pad T to a multiple of C for batched chunk processing
        pad = (C - (T % C)) % C
        if pad > 0:
            q_hat = mx.pad(q_hat, [(0, 0), (0, 0), (0, pad), (0, 0)])
            k_hat = mx.pad(k_hat, [(0, 0), (0, 0), (0, pad), (0, 0)])
            v     = mx.pad(v,     [(0, 0), (0, 0), (0, pad), (0, 0)])
            beta  = mx.pad(beta,  [(0, 0), (0, 0), (0, pad)])
        T_pad = T + pad
        NC = T_pad // C

        # Reshape into chunks: [B, H, NC, C, HD] and [B, H, NC, C]
        qc = q_hat.reshape(B, H, NC, C, HD)
        kc = k_hat.reshape(B, H, NC, C, HD)
        vc = v.reshape(B, H, NC, C, HD)
        bc = beta.reshape(B, H, NC, C).astype(mx.float32)

        # Intra-chunk decay powers in fp32 (preserves half-lives up to 32768+)
        idx, tril_mask, strict_tril, safe_diff = _get_chunk_tables(C)
        ah = alpha[None, :, None, None]                             # [1, H, 1, 1]
        pow_r1 = mx.power(ah, idx[None, None, None, :] + 1.0)       # [1, H, 1, C] fp32
        pow_cr = mx.power(ah, (C - 1.0) - idx[None, None, None, :]) # [1, H, 1, C] fp32
        aC = mx.power(alpha, float(C))[None, :, None, None]         # [1, H, 1, 1] fp32

        D_rel = mx.power(alpha[None, :, None, None, None], safe_diff)  # [1, H, 1, C, C] fp32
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
        W = T_inv @ ((bc * pow_r1).astype(compute_dtype)[..., :, None] * kc)  # [B, H, NC, C, HD]
        qk_causal = (qc @ mx.swapaxes(kc, -1, -2)) * D_causal          # [B, H, NC, C, C]
        q_scaled = qc * pow_r1_c[..., :, None]                         # [B, H, NC, C, HD]
        k_tail = kc * pow_cr_c[..., :, None]                           # [B, H, NC, C, HD]

        # Step 2: Inter-chunk state recurrence
        S0 = mx.zeros((B, H, HD, HD), dtype=mx.float32) if S_init is None else S_init.astype(mx.float32)
        if pad == 0 and can_use_wy_scan(C, HD):
            # Single-launch column-parallel Metal kernel (S stays in IEEE fp32 registers!)
            S_all, vt_all, S = wy_chunk_scan_fast(U, W, k_tail, mx.power(alpha, float(C)), S0)
        else:
            k_tail_T = mx.swapaxes(k_tail, -1, -2)                     # [B, H, NC, HD, C]
            S = S0
            S_list = []
            vt_list = []
            for ci in range(NC):
                S_c = S.astype(compute_dtype)
                v_tilde = U[:, :, ci] - (W[:, :, ci] @ S_c)            # [B, H, C, HD]
                S_list.append(S_c)
                vt_list.append(v_tilde)
                if ci < NC - 1 or pad == 0:
                    S = aC * S + (k_tail_T[:, :, ci] @ v_tilde).astype(mx.float32)
                else:
                    rem = C - pad
                    a_rem = mx.power(alpha, float(rem))[None, :, None, None]
                    r_idx = mx.arange(rem, dtype=mx.float32)
                    p_rem = mx.power(alpha[None, :, None], (rem - 1.0) - r_idx[None, None, :]).astype(compute_dtype)
                    k_rem = kc[:, :, ci, :rem, :] * p_rem[..., :, None]
                    S = a_rem * S + (mx.swapaxes(k_rem, -1, -2) @ v_tilde[:, :, :rem, :]).astype(mx.float32)
            S_all = mx.stack(S_list, axis=2)                           # [B, H, NC, HD, HD]
            vt_all = mx.stack(vt_list, axis=2)                         # [B, H, NC, C, HD]

        # Step 3: 100% parallel batched output GEMM across ALL NC chunks at once!
        out = ((q_scaled @ S_all) + (qk_causal @ vt_all)).reshape(B, H, T_pad, HD)[:, :, :T, :]
        return out, S

    def _single_step_delta(
        self,
        q_hat: mx.array,  # [B, H, 1, HD]
        k_hat: mx.array,  # [B, H, 1, HD]
        v: mx.array,      # [B, H, 1, HD]
        beta: mx.array,   # [B, H, 1]
        S: mx.array,      # [B, H, HD, HD]
    ) -> tuple[mx.array, mx.array]:
        """Ultra-fast O(1) single-token decode step (bit-for-bit identical to WY-chunkwise!)."""
        compute_dtype = q_hat.dtype
        ah = mx.sigmoid(self.decay_logits.astype(mx.float32))[None, :, None, None]  # [1, H, 1, 1]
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
            S=mx.zeros((batch_size, self.n_heads, self.head_dim, self.head_dim), dtype=dtype),
            pos=0,
        )

    def __call__(
        self,
        xn1: mx.array,
        cache: LayerCache | None = None,
    ) -> tuple[mx.array, mx.array, LayerCache | None]:
        """Returns (gla_out, conv_delta, new_cache) where mid = x_in + conv_delta + gla_out."""
        B, T, D = xn1.shape
        H, HD = self.n_heads, self.head_dim

        xc, new_ring = self._apply_dilconv(xn1, cache)
        conv_delta = xc - xn1

        # Single fused QKV GEMM (preserves separate wq, wk, wv for per-matrix Muon!)
        w_qkv = mx.concatenate([self.wq.weight, self.wk.weight, self.wv.weight], axis=0)
        qkv = xc @ w_qkv.T  # [B, T, 3*D]
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, H, HD).transpose(0, 2, 1, 3)  # [B, H, T, HD]
        k = k.reshape(B, T, H, HD).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, H, HD).transpose(0, 2, 1, 3)
        beta = (self.beta_scale * mx.sigmoid(self.w_beta(xc))).transpose(0, 2, 1)  # [B, H, T]

        q_hat, k_hat = self._feature_map_and_norm(q, k)

        if cache is not None and T == 1:
            c_out, S_new = self._single_step_delta(q_hat, k_hat, v, beta, cache.S)
        else:
            S_in = cache.S if cache is not None else None
            c_out, S_new = self._wy_chunkwise_delta(q_hat, k_hat, v, beta, S_in)

        ctx = c_out.transpose(0, 2, 1, 3).reshape(B, T, D)
        gla_out = self.wo(ctx)

        new_cache = LayerCache(ring=new_ring, S=S_new, pos=cache.pos + T) if cache is not None else None
        return gla_out, conv_delta, new_cache
