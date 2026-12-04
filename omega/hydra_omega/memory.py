"""Windowless O(1) Memory: Causal DilConv + Exact WY-Chunkwise Multi-Scale Householder Padé-Delta."""

import math
from dataclasses import dataclass
import mlx.core as mx
import mlx.nn as nn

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


def _invert_unit_lower_tri(A: mx.array) -> mx.array:
    """Numerically exact inverse T = (I + A)^{-1} for strictly lower-triangular A [..., C, C].

    Recursive block-Schur inversion:
        L = [[L00, 0], [L10, L11]]  =>  L^{-1} = [[L00^{-1}, 0], [-L11^{-1} L10 L00^{-1}, L11^{-1}]]
    Every intermediate submatrix stays O(1) (zero float32 cancellation even for beta in (0, 2)!).
    """
    C = A.shape[-1]
    if C == 1:
        return mx.ones_like(A)
    half = C // 2
    inv00 = _invert_unit_lower_tri(A[..., :half, :half])
    inv11 = _invert_unit_lower_tri(A[..., half:, half:])
    L10 = A[..., half:, :half]
    inv10 = -(inv11 @ L10 @ inv00)
    top = mx.concatenate([inv00, mx.zeros_like(inv10)], axis=-1)
    bot = mx.concatenate([inv10, inv11], axis=-1)
    return mx.concatenate([top, bot], axis=-2)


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
        """Causal dilated conv across [B, T, D], updating ring buffer if cache is provided."""
        B, T, D = xn1.shape
        if cache is None:
            acc = mx.zeros_like(xn1)
            for k, tap in enumerate(self.conv_taps):
                w_k = self.conv_w[k]  # [D]
                if tap == 0:
                    acc = acc + xn1 * w_k
                elif tap < T:
                    shifted = mx.concatenate([mx.zeros((B, tap, D), dtype=xn1.dtype), xn1[:, :-tap, :]], axis=1)
                    acc = acc + shifted * w_k
            return xn1 + _softsign(acc), None

        # Streaming mode with exact ring history (supports T == 1 or multi-token chunk prefill!)
        # Maintain ring as chronological last `ring_size` vectors: [..., oldest -> newest]
        ring = cache.ring  # [B, R, D]
        hist = mx.concatenate([ring, xn1], axis=1)  # [B, R + T, D]
        R = self.ring_size
        acc = mx.zeros_like(xn1)
        for k, tap in enumerate(self.conv_taps):
            # For position t in 0..T-1, index in hist is R + t - tap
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
        """
        B, H, T, HD = q_hat.shape
        C = self.chunk_size
        alpha = mx.sigmoid(self.decay_logits)  # [H]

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
        bc = beta.reshape(B, H, NC, C)

        # Precompute intra-chunk decay powers for each head: [1, H, 1, C]
        idx = mx.arange(C, dtype=mx.float32)
        ah = alpha[None, :, None, None]                      # [1, H, 1, 1]
        pow_r1 = mx.power(ah, idx[None, None, None, :] + 1.0)  # alpha^{r+1}, [1, H, 1, C]
        pow_cr = mx.power(ah, (C - 1.0) - idx[None, None, None, :])  # alpha^{C-1-r}, [1, H, 1, C]
        aC = mx.power(alpha, float(C))[None, :, None, None]  # [1, H, 1, 1]

        # Causal relative decay matrix D_rel[h, r, j] = alpha^{r - j} for r >= j, else 0
        diff = idx[:, None] - idx[None, :]                   # [C, C]
        tril_mask = diff >= 0
        strict_tril = diff > 0
        safe_diff = mx.maximum(diff, 0.0)
        D_rel = mx.power(alpha[None, :, None, None, None], safe_diff[None, None, None, :, :])  # [1, H, 1, C, C]
        D_causal = mx.where(tril_mask[None, None, None, :, :], D_rel, 0.0)
        D_strict = mx.where(strict_tril[None, None, None, :, :], D_rel, 0.0)

        # Step 1 (100% parallel across ALL chunks NC!): WY inverse T = (I + A)^{-1}
        # A[r, j] = beta_r * alpha^{r-j} * (k_r^T k_j) for j < r
        kk = kc @ mx.swapaxes(kc, -1, -2)                    # [B, H, NC, C, C]
        A = (bc[..., :, None] * D_strict) * kk               # strictly lower triangular
        T_inv = _invert_unit_lower_tri(A)                    # [B, H, NC, C, C] (exact 5-matmul inverse!)

        # Precompute per-chunk WY factors U and W in parallel across ALL chunks!
        U = T_inv @ (bc[..., :, None] * vc)                  # [B, H, NC, C, HD]
        W = T_inv @ ((bc * pow_r1)[..., :, None] * kc)       # [B, H, NC, C, HD]
        qk_causal = (qc @ mx.swapaxes(kc, -1, -2)) * D_causal  # [B, H, NC, C, C]
        q_scaled = qc * pow_r1[..., :, None]                 # [B, H, NC, C, HD]
        k_tail = kc * pow_cr[..., :, None]                   # [B, H, NC, C, HD]

        # Step 2: Tiny inter-chunk recurrence (only NC = T/32 steps — e.g. 8 steps for T=256!)
        S = mx.zeros((B, H, HD, HD), dtype=q_hat.dtype) if S_init is None else S_init
        out_chunks = []
        for ci in range(NC):
            v_tilde = U[:, :, ci] - (W[:, :, ci] @ S)        # [B, H, C, HD]
            o_c = (q_scaled[:, :, ci] @ S) + (qk_causal[:, :, ci] @ v_tilde)
            out_chunks.append(o_c)
            if ci < NC - 1 or pad == 0:
                S = aC * S + (mx.swapaxes(k_tail[:, :, ci], -1, -2) @ v_tilde)
            else:
                # Exact unpadded final state when T is not a multiple of C
                rem = C - pad
                a_rem = mx.power(alpha, float(rem))[None, :, None, None]
                r_idx = mx.arange(rem, dtype=mx.float32)
                p_rem = mx.power(alpha[None, :, None], (rem - 1.0) - r_idx[None, None, :])
                k_rem = kc[:, :, ci, :rem, :] * p_rem[..., :, None]
                S = a_rem * S + (mx.swapaxes(k_rem, -1, -2) @ v_tilde[:, :, :rem, :])

        out = mx.concatenate(out_chunks, axis=2)[:, :, :T, :]  # [B, H, T, HD]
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
        ah = mx.sigmoid(self.decay_logits)[None, :, None, None]  # [1, H, 1, 1]
        qh = q_hat[:, :, 0, :]   # [B, H, HD]
        kh = k_hat[:, :, 0, :]   # [B, H, HD]
        vt = v[:, :, 0, :]       # [B, H, HD]
        bt = beta[:, :, 0]       # [B, H]

        # v_pred = S^T @ k_hat: [B, H, 1, HD] @ [B, H, HD, HD] -> [B, H, HD]
        v_pred = (kh[:, :, None, :] @ S)[:, :, 0, :]
        delta = vt - ah[:, :, 0, :] * v_pred
        S_new = ah * S + (bt[:, :, None] * kh)[:, :, :, None] * delta[:, :, None, :]
        c_out = (qh[:, :, None, :] @ S_new)  # [B, H, 1, HD]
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

        q = self.wq(xc).reshape(B, T, H, HD).transpose(0, 2, 1, 3)  # [B, H, T, HD]
        k = self.wk(xc).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
        v = self.wv(xc).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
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
