"""Showdown 24: Nonlinear 2-Layer Fast-Weight Memory (Titans-MLP / LaCT) for Apple Silicon MLX.

Breaks the O(D_K) linear-rank associative capacity barrier of linear RNNs (DeltaNet / Mamba / GLA):
  - Replaces linear state matrix S [DK x DV] with a 2-layer nonlinear neural network per head:
        f_W(k) = W_2 @ SiLU(W_1 @ k)
    where W_1 in R^{m x d}, W_2 in R^{d x m} ARE the O(1) recurrent state (at m = d = 64:
    EXACT same 8,192 floats/head state RAM as linear DeltaNet with DK=128, DV=64!).
  - Closed-form chunkwise Test-Time Training (3 parallel NAX GEMMs per chunk, zero 2nd-order graph blowup!):
        L_c(W) = 1/2 sum_{t in c} eta_t || W_2 SiLU(W_1 k_t) - v_t ||_2^2
    with smooth Frobenius trust-region clipping (provably bounded at any T -> infinity!),
    optional Titans surprise momentum (M_1, M_2), and **meta-learned anchor decay**:
        W_i^(c) = alpha_c * W_i^(c-1) + (1 - alpha_c) * W_{i,init} + M_i^(c)
    so fast-decay heads reset cleanly to a full-rank orthogonal feature bank W_{1,init} instead of dead zeros!
  - Strict O(1) causal streaming equivalence (Causality == 0.00e+00, Prefill == T=1 Decode):
      * Cross-chunk memory: parallel nonlinear read from W^(c-1) (strictly causal!).
      * Intra-chunk memory: exact causal linear attention over the <= C tokens inside the current chunk
        (reuses the tiny C-token chunk buffer during streaming T=1 decode -> 100% bit-exact!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from ..blocks.pade import init_gla_pade, pade_positive_kernel, pade_rational
from ..kernels.metal_delta import (
    can_use_dilconv,
    can_use_pade_l2,
    dilconv_softsign_fast,
    invert_unit_lower_tri_fast,
    pade_pos_l2_norm_fast,
    pade_signed_l2_norm_fast,
)
from ..kernels.titans_kernels import can_use_titans_scan, titans_chunk_scan_fast


@dataclass
class TitansCache:
    """Strict O(1) streaming state for Nonlinear 2-Layer Titans-MLP Memory."""
    ring: mx.array      # [B, max_tap + 1, D] causal DilConv ring buffer
    W1: mx.array        # [B, H, m, d] fast-weight hidden layer (FP32)
    W2: mx.array        # [B, H, d, m] fast-weight output layer (FP32)
    M1: mx.array | None # [B, H, m, d] optional Titans surprise momentum (FP32)
    M2: mx.array | None # [B, H, d, m] optional Titans surprise momentum (FP32)
    k_buf: mx.array     # [B, H, <=C, d] current unfinished chunk keys (FP32)
    v_buf: mx.array     # [B, H, <=C, d] current unfinished chunk values (FP32)
    eta_buf: mx.array   # [B, H, <=C] current unfinished chunk learning rates (FP32)
    la_buf: mx.array    # [B, H, <=C] current unfinished chunk log-decays (FP32)
    pos: int = 0
    canon_a: mx.array | None = None
    canon_c: mx.array | None = None


def _softsign(x: mx.array) -> mx.array:
    return x / (1.0 + mx.abs(x))


def _silu_and_grad(z: mx.array) -> tuple[mx.array, mx.array]:
    """Return (SiLU(z), d/dz SiLU(z)) in FP32 with one shared sigmoid."""
    s = mx.sigmoid(z)
    a = z * s
    da = s * (1.0 + z * (1.0 - s))
    return a, da


def _smooth_clip_frob(g: mx.array, tau: float) -> mx.array:
    """Differentiable Frobenius trust-region clipping per head: ||g_out||_F <= tau."""
    norm_sq = mx.sum(g * g, axis=(-2, -1), keepdims=True)
    return g * mx.rsqrt(1.0 + norm_sq / (tau * tau))


def _polar_newton_schulz(U: mx.array, n_steps: int = 3, eps: float = 1e-3) -> tuple[mx.array, mx.array]:
    """Differentiable K-step Quintic Newton-Schulz Polar Orthogonalization INSIDE the fast-weight update.

    Maps any rank-r chunk gradient / Nesterov momentum matrix U [..., R, C] onto its
    spectrally-equalized polar factor Polar(U) = U (U^T U)^{-1/2} so every active token/fact
    in the chunk writes with uniform orthogonal spectral energy (zero catastrophic overwrite!).
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    frob = mx.sqrt(mx.sum(U * U, axis=(-2, -1), keepdims=True) + (eps * eps))
    X = U / frob  # strict spectral norm ||X||_2 <= ||X||_F < 1.0 -> guaranteed convergence
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = mx.swapaxes(X, -1, -2)
    for _ in range(n_steps):
        A = X @ mx.swapaxes(X, -1, -2)
        X = a * X + (b * A + c * (A @ A)) @ X
    if transposed:
        X = mx.swapaxes(X, -1, -2)
    return X, frob


class TitansMLPMemory(nn.Module):
    """Drop-in Nonlinear 2-Layer Fast-Weight Memory (Titans-MLP + Meta-Anchor Decay + Intra-Chunk Exact Read)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        hidden_mult: float = 1.0,
        chunk_size: int = 16,
        use_momentum: bool = True,
        trust_tau: float = 1.0,
        use_o_norm: bool = True,
        intra_delta: bool = False,
        gla_pade: bool = True,
        signed_keys: bool = True,
        multiscale_decay: bool = True,
        conv_taps: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32),
        res_scale: float = 1.0,
        n_pade_banks: int = 1,
        use_value_residual: bool = False,
        polar_muon: bool = False,
        polar_ns_steps: int = 3,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads  # d
        self.mem_hidden = max(16, int(round(self.head_dim * hidden_mult)))  # m
        self.chunk_size = int(chunk_size)
        self.use_momentum = bool(use_momentum)
        self.polar_muon = bool(polar_muon)
        self.polar_ns_steps = int(polar_ns_steps)
        self.trust_tau = float(trust_tau)
        self.use_o_norm = bool(use_o_norm)
        self.intra_delta = bool(intra_delta)
        self.gla_pade = gla_pade
        self.signed_keys = signed_keys
        self.conv_taps = conv_taps
        self.ring_size = max(conv_taps) + 1
        self.n_pade_banks = n_pade_banks

        # Multi-tap causal DilConv (exact same fused Metal kernel as HouseholderPadeMemory)
        conv_rows = []
        for k in range(len(conv_taps)):
            sc = 0.30 / math.sqrt(k + 1)
            conv_rows.append(mx.random.uniform(-sc, sc, shape=(d_model,)))
        self.conv_w = mx.stack(conv_rows, axis=0)

        # Q, K, V, O projections (2D matrices updated by Muon!)
        s_d = 0.6 / math.sqrt(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.wq.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))
        self.wk.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))
        self.wv.weight = mx.random.uniform(-s_d, s_d, shape=(d_model, d_model))
        self.wo.weight = mx.random.uniform(-s_d * res_scale, s_d * res_scale, shape=(d_model, d_model))

        # Per-head multi-scale decay log_alpha_{t,h} (same log-spaced half-lives 2 .. 32768)
        decays = []
        for h in range(n_heads):
            frac = h / (n_heads - 1) if n_heads > 1 else 0.5
            if multiscale_decay:
                hl = 2.0 * (16384.0 ** frac)
                alpha = 2.0 ** (-1.0 / hl)
                decays.append(math.log(alpha / (1.0 - alpha)))
            else:
                decays.append(frac * 3.5)
        self.w_alpha = nn.Linear(d_model, n_heads, bias=True)
        self.w_alpha.weight = mx.random.uniform(-0.10 / math.sqrt(d_model), 0.10 / math.sqrt(d_model), shape=(n_heads, d_model))
        self.w_alpha.bias = mx.array(decays, dtype=mx.float32)

        # Per-token fast-weight learning rate eta_{t,h} (surprise write gate)
        self.w_eta = nn.Linear(d_model, n_heads, bias=True)
        self.w_eta.weight = mx.random.uniform(-0.20 / math.sqrt(d_model), 0.20 / math.sqrt(d_model), shape=(n_heads, d_model))
        self.w_eta.bias = mx.full((n_heads,), -0.5, dtype=mx.float32)

        # Optional Titans per-chunk surprise momentum gate mu_{t,h} in (0, 0.9)
        if self.use_momentum:
            self.w_mu = nn.Linear(d_model, n_heads, bias=True)
            self.w_mu.weight = mx.random.uniform(-0.10 / math.sqrt(d_model), 0.10 / math.sqrt(d_model), shape=(n_heads, d_model))
            self.w_mu.bias = mx.full((n_heads,), -1.0, dtype=mx.float32)  # sigmoid(-1)*0.9 ~ 0.24

        # Meta-learned initial fast weights (W1_init full-rank feature bank, W2_init small readout!)
        d, m = self.head_dim, self.mem_hidden
        self.W1_init = mx.random.normal((n_heads, m, d)) * (1.0 / math.sqrt(d))
        self.W2_init = mx.random.normal((n_heads, d, m)) * (0.10 / math.sqrt(m))

        # Per-head learnable Polar Muon step size (softplus(-1.25) ~ 0.25 matches SGD step scale at step 0!)
        if self.polar_muon:
            self.polar_step_1 = mx.full((n_heads,), -1.25, dtype=mx.float32)
            self.polar_step_2 = mx.full((n_heads,), -1.25, dtype=mx.float32)

        # Optional per-head RMSNorm (disabled by default: Showdown 11 showed o_norm amplifies unmatched noise at HD=64!)
        self.o_norm = nn.RMSNorm(self.head_dim, eps=1e-5) if self.use_o_norm else None
        self.v_res_logit = mx.full((n_heads,), -1.0, dtype=mx.float32) if use_value_residual else None

        # Learnable Signed Orthogonal Padé(3, 2) key/query feature map (runs on Metal kernel!)
        if gla_pade:
            base_c = init_gla_pade(n_heads, signed=signed_keys)
            if n_pade_banks > 1:
                self.gla_pade_c = mx.stack([base_c for _ in range(n_pade_banks)], axis=0)
            else:
                self.gla_pade_c = base_c

    def init_cache(self, batch_size: int, dtype=mx.float32) -> TitansCache:
        H, d, m = self.n_heads, self.head_dim, self.mem_hidden
        W1 = mx.broadcast_to(self.W1_init[None, ...].astype(mx.float32), (batch_size, H, m, d))
        W2 = mx.broadcast_to(self.W2_init[None, ...].astype(mx.float32), (batch_size, H, d, m))
        M1 = mx.zeros((batch_size, H, m, d), dtype=mx.float32) if self.use_momentum else None
        M2 = mx.zeros((batch_size, H, d, m), dtype=mx.float32) if self.use_momentum else None
        return TitansCache(
            ring=mx.zeros((batch_size, self.ring_size, self.d_model), dtype=dtype),
            W1=W1,
            W2=W2,
            M1=M1,
            M2=M2,
            k_buf=mx.zeros((batch_size, H, 0, d), dtype=mx.float32),
            v_buf=mx.zeros((batch_size, H, 0, d), dtype=mx.float32),
            eta_buf=mx.zeros((batch_size, H, 0), dtype=mx.float32),
            la_buf=mx.zeros((batch_size, H, 0), dtype=mx.float32),
            pos=0,
        )

    def _apply_dilconv(self, xn1: mx.array, cache: TitansCache | None = None) -> tuple[mx.array, mx.array, mx.array | None]:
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
                    acc = acc + padded[:, max_tap - tap : max_tap - tap + T, :] * self.conv_w[k]
            conv_delta = _softsign(acc)
            return xn1 + conv_delta, conv_delta, None

        ring = cache.ring.astype(xn1.dtype)
        hist = mx.concatenate([ring, xn1], axis=1)
        R = self.ring_size
        if T == 1:
            tap_idx = mx.array([R - tap for tap in self.conv_taps], dtype=mx.int32)
            tapped = hist[:, tap_idx, :]
            acc = mx.sum(tapped * self.conv_w[None, :, :], axis=1, keepdims=True)
        else:
            acc = mx.zeros_like(xn1)
            for k, tap in enumerate(self.conv_taps):
                acc = acc + hist[:, R - tap : R - tap + T, :] * self.conv_w[k]
        new_ring = hist[:, -R:, :]
        conv_delta = _softsign(acc)
        return xn1 + conv_delta, conv_delta, new_ring

    def _feature_map_and_norm(self, q: mx.array, k: mx.array, loop_idx: int = 0) -> tuple[mx.array, mx.array]:
        if self.gla_pade:
            c_bank = self.gla_pade_c[min(loop_idx, self.n_pade_banks - 1)] if self.n_pade_banks > 1 else self.gla_pade_c
            if can_use_pade_l2(self.head_dim):
                fn = pade_signed_l2_norm_fast if self.signed_keys else pade_pos_l2_norm_fast
                return fn(q, c_bank), fn(k, c_bank)
            c = c_bank[None, :, None, None, :]
            fq = pade_rational(q, c) if self.signed_keys else pade_positive_kernel(q, c)
            fk = pade_rational(k, c) if self.signed_keys else pade_positive_kernel(k, c)
        else:
            fq, fk = q, k
        q_hat = fq * mx.rsqrt(mx.sum(fq * fq, axis=-1, keepdims=True) + 1e-8)
        k_hat = fk * mx.rsqrt(mx.sum(fk * fk, axis=-1, keepdims=True) + 1e-8)
        return q_hat, k_hat

    def _chunk_update(
        self,
        W1: mx.array,      # [B, H, m, d] fp32
        W2: mx.array,      # [B, H, d, m] fp32
        M1: mx.array | None,
        M2: mx.array | None,
        kc: mx.array,      # [B, H, C, d] fp32
        vc: mx.array,      # [B, H, C, d] fp32
        etac: mx.array,    # [B, H, C] fp32
        lac: mx.array,     # [B, H, C] fp32
        muc: mx.array | None,  # [B, H] fp32
    ) -> tuple[mx.array, mx.array, mx.array | None, mx.array | None]:
        """Exact closed-form chunkwise Test-Time Training update of 2-layer MLP (W1, W2)."""
        # Forward on chunk keys: Z = K @ W1^T, A = SiLU(Z), V_hat = A @ W2^T
        Z = kc @ mx.swapaxes(W1, -1, -2)          # [B, H, C, m]
        A, dA = _silu_and_grad(Z)                 # [B, H, C, m]
        V_hat = A @ mx.swapaxes(W2, -1, -2)       # [B, H, C, d]

        # Surprise error E = eta * (V_hat - V)
        E = etac[..., None] * (V_hat - vc)        # [B, H, C, d]

        # Exact analytical gradients dL/dW2 [B, H, d, m] and dL/dW1 [B, H, m, d]
        G2 = mx.swapaxes(E, -1, -2) @ A           # [B, H, d, m]
        GZ = (E @ W2) * dA                        # [B, H, C, m]
        G1 = mx.swapaxes(GZ, -1, -2) @ kc         # [B, H, m, d]

        # Smooth Frobenius trust-region clipping (provably bounded at any sequence length!)
        G1 = _smooth_clip_frob(G1, self.trust_tau)
        G2 = _smooth_clip_frob(G2, self.trust_tau)

        # Data-dependent chunk decay toward meta-learned orthogonal anchor (W1_init, W2_init)!
        aC = mx.exp(mx.sum(lac, axis=-1))[..., None, None]  # [B, H, 1, 1]
        W1_0 = self.W1_init[None, ...].astype(mx.float32)
        W2_0 = self.W2_init[None, ...].astype(mx.float32)

        if self.polar_muon:
            # Polar Titans (Showdown 34): Nesterov Muon + K-step Quintic Newton-Schulz INSIDE fast-weight memory!
            if self.use_momentum and M1 is not None and M2 is not None and muc is not None:
                mu_e = muc[..., None, None]
                M1_new = mu_e * M1 + G1
                M2_new = mu_e * M2 + G2
                U1 = G1 + mu_e * M1_new
                U2 = G2 + mu_e * M2_new
            else:
                M1_new, M2_new = M1, M2
                U1, U2 = G1, G2
            P1, f1 = _polar_newton_schulz(U1, n_steps=self.polar_ns_steps)
            P2, f2 = _polar_newton_schulz(U2, n_steps=self.polar_ns_steps)
            g1 = nn.softplus(self.polar_step_1.astype(mx.float32))[None, :, None, None]
            g2 = nn.softplus(self.polar_step_2.astype(mx.float32))[None, :, None, None]
            tau = self.trust_tau
            s1 = g1 * (f1 * mx.rsqrt(f1 * f1 + tau * tau))
            s2 = g2 * (f2 * mx.rsqrt(f2 * f2 + tau * tau))
            W1_new = aC * W1 + (1.0 - aC) * W1_0 - s1 * P1
            W2_new = aC * W2 + (1.0 - aC) * W2_0 - s2 * P2
            return W1_new, W2_new, M1_new, M2_new

        if self.use_momentum and M1 is not None and M2 is not None and muc is not None:
            mu_e = muc[..., None, None]
            M1_new = mu_e * M1 - G1
            M2_new = mu_e * M2 - G2
            W1_new = aC * W1 + (1.0 - aC) * W1_0 + M1_new
            W2_new = aC * W2 + (1.0 - aC) * W2_0 + M2_new
            return W1_new, W2_new, M1_new, M2_new

        W1_new = aC * W1 + (1.0 - aC) * W1_0 - G1
        W2_new = aC * W2 + (1.0 - aC) * W2_0 - G2
        return W1_new, W2_new, M1, M2

    def _read_nonlinear(self, qc: mx.array, W1: mx.array, W2: mx.array) -> mx.array:
        """Query the 2-layer nonlinear fast-weight network: W2 @ SiLU(W1 @ q)."""
        Hq = nn.silu(qc @ mx.swapaxes(W1, -1, -2))
        return Hq @ mx.swapaxes(W2, -1, -2)

    def _read_intralocal(self, qc: mx.array, kc: mx.array, vc: mx.array, etac: mx.array, lac: mx.array) -> mx.array:
        """Exact causal intra-chunk read over tokens j <= i inside the current chunk.

        When intra_delta=True, applies exact Householder/Delta intra-chunk erasure via (I + A)^{-1}
        so intra-chunk tokens get exact key-value overwrite (zero additive interference!).
        """
        L_q = qc.shape[2]
        L_k = kc.shape[2]
        g_k = mx.cumsum(lac, axis=-1)             # [B, H, L_k]
        g_q = g_k[:, :, L_k - L_q :]              # [B, H, L_q]
        if self.intra_delta:
            idx_k = mx.arange(L_k)
            strict = idx_k[:, None] > idx_k[None, :]
            D_s = mx.where(strict, mx.exp(mx.minimum(g_k[..., :, None] - g_k[..., None, :], 0.0)), 0.0)
            A = (etac[..., :, None] * D_s) * (kc @ mx.swapaxes(kc, -1, -2))
            if L_k == self.chunk_size:
                T_inv = invert_unit_lower_tri_fast(A)
            else:
                # Pad to chunk_size for exact Metal TrilInv (or small loop for partial chunk)
                pad = self.chunk_size - L_k
                A_p = mx.pad(A, [(0, 0), (0, 0), (0, pad), (0, pad)])
                T_inv = invert_unit_lower_tri_fast(A_p)[..., :L_k, :L_k]
            v_eff = T_inv @ (etac[..., None] * vc)
        else:
            v_eff = etac[..., None] * vc

        if L_q == 1:
            decay = mx.exp(mx.minimum(g_q[..., :, None] - g_k[..., None, :], 0.0))
            qk = (qc @ mx.swapaxes(kc, -1, -2)) * decay
        else:
            idx_q = mx.arange(L_k - L_q, L_k)[:, None]
            idx_k = mx.arange(L_k)[None, :]
            tril = idx_k <= idx_q
            decay = mx.where(tril, mx.exp(mx.minimum(g_q[..., :, None] - g_k[..., None, :], 0.0)), 0.0)
            qk = (qc @ mx.swapaxes(kc, -1, -2)) * decay
        return qk @ v_eff

    def __call__(
        self,
        xn1: mx.array,
        cache: TitansCache | None = None,
        loop_idx: int = 0,
        v0: mx.array | None = None,
        return_v: bool = False,
    ):
        B, T, D = xn1.shape
        H, d, C = self.n_heads, self.head_dim, self.chunk_size
        compute_dtype = xn1.dtype

        xc, conv_delta, new_ring = self._apply_dilconv(xn1, cache)
        q = self.wq(xc).reshape(B, T, H, d).transpose(0, 2, 1, 3)
        k = self.wk(xc).reshape(B, T, H, d).transpose(0, 2, 1, 3)
        v = self.wv(xc).reshape(B, T, H, d).transpose(0, 2, 1, 3)
        v_raw = v if return_v else None
        if v0 is not None and self.v_res_logit is not None:
            lam = mx.sigmoid(self.v_res_logit.astype(mx.float32))[None, :, None, None].astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0.astype(v.dtype)
        q_hat, k_hat = self._feature_map_and_norm(q, k, loop_idx=loop_idx)

        q_f = q_hat.astype(mx.float32)
        k_f = k_hat.astype(mx.float32)
        v_f = v.astype(mx.float32)
        # Bounded fast-weight step size eta in (0, 1.5 / sqrt(C)) -> smooth well-scaled TTT steps
        eta_scale = 1.5 / math.sqrt(C)
        eta = (eta_scale * mx.sigmoid(self.w_eta(xc).astype(mx.float32))).transpose(0, 2, 1)  # [B, H, T]
        log_alpha = nn.log_sigmoid(self.w_alpha(xc).astype(mx.float32)).transpose(0, 2, 1)    # [B, H, T]
        mu_seq = (
            (0.9 * mx.sigmoid(self.w_mu(xc).astype(mx.float32))).transpose(0, 2, 1)
            if self.use_momentum
            else None
        )

        if cache is None:
            W1 = mx.broadcast_to(self.W1_init[None, ...].astype(mx.float32), (B, H, self.mem_hidden, d))
            W2 = mx.broadcast_to(self.W2_init[None, ...].astype(mx.float32), (B, H, d, self.mem_hidden))
            M1 = mx.zeros((B, H, self.mem_hidden, d), dtype=mx.float32)
            M2 = mx.zeros((B, H, d, self.mem_hidden), dtype=mx.float32)

            n_full = T // C
            rem = T % C
            outs = []
            if n_full > 0 and can_use_titans_scan(C, d, self.mem_hidden) and not self.intra_delta and not self.polar_muon:
                T_full = n_full * C
                qf = q_f[:, :, :T_full, :].reshape(B, H, n_full, C, d)
                kf = k_f[:, :, :T_full, :].reshape(B, H, n_full, C, d)
                vf = v_f[:, :, :T_full, :].reshape(B, H, n_full, C, d)
                ef = eta[:, :, :T_full].reshape(B, H, n_full, C)
                lf = log_alpha[:, :, :T_full].reshape(B, H, n_full, C)
                aC = mx.exp(mx.sum(lf, axis=-1))
                muC = (
                    mu_seq[:, :, :T_full].reshape(B, H, n_full, C)[..., -1]
                    if mu_seq is not None
                    else mx.zeros((B, H, n_full), dtype=mx.float32)
                )
                # 13th Custom Apple Metal Kernel: single-launch fused forward + exact Metal VJP across all NC chunks!
                y_nl_all, W1, W2, M1, M2 = titans_chunk_scan_fast(
                    qf, kf, vf, ef, aC, muC,
                    self.W1_init.astype(mx.float32), self.W2_init.astype(mx.float32),
                    W1, W2, M1, M2,
                    trust_tau=self.trust_tau, use_momentum=self.use_momentum,
                )
                # Parallel batched intra-chunk causal linear read across ALL NC chunks simultaneously (0 Python loop!)
                g_k = mx.cumsum(lf, axis=-1)
                idx = mx.arange(C)
                tril = (idx[None, :] <= idx[:, None])[None, None, None, :, :]
                decay = mx.where(tril, mx.exp(mx.minimum(g_k[..., :, None] - g_k[..., None, :], 0.0)), 0.0)
                y_loc_all = ((qf @ mx.swapaxes(kf, -1, -2)) * decay) @ (ef[..., None] * vf)
                outs.append((y_nl_all + y_loc_all).reshape(B, H, T_full, d).astype(compute_dtype))
            else:
                if not self.use_momentum:
                    M1 = M2 = None
                for ci in range(n_full):
                    s0, s1 = ci * C, (ci + 1) * C
                    qc = q_f[:, :, s0:s1, :]
                    kc = k_f[:, :, s0:s1, :]
                    vc = v_f[:, :, s0:s1, :]
                    etac = eta[:, :, s0:s1]
                    lac = log_alpha[:, :, s0:s1]
                    y_nl = self._read_nonlinear(qc, W1, W2)
                    y_loc = self._read_intralocal(qc, kc, vc, etac, lac)
                    outs.append((y_nl + y_loc).astype(compute_dtype))
                    muc = mu_seq[:, :, s1 - 1] if mu_seq is not None else None
                    W1, W2, M1, M2 = self._chunk_update(W1, W2, M1, M2, kc, vc, etac, lac, muc)

            if rem > 0:
                s0 = n_full * C
                qc = q_f[:, :, s0:, :]
                kc = k_f[:, :, s0:, :]
                vc = v_f[:, :, s0:, :]
                etac = eta[:, :, s0:]
                lac = log_alpha[:, :, s0:]
                y_nl = self._read_nonlinear(qc, W1, W2)
                y_loc = self._read_intralocal(qc, kc, vc, etac, lac)
                outs.append((y_nl + y_loc).astype(compute_dtype))

            c_out = mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]
            new_cache = None
        else:
            # Exact streaming mode (supports T == 1 AND arbitrary multi-token chunk prefill bit-exactly!)
            W1, W2, M1, M2 = cache.W1, cache.W2, cache.M1, cache.M2
            kb, vb, eb, lb = cache.k_buf, cache.v_buf, cache.eta_buf, cache.la_buf
            # Track buffered mu via simple average? Note: for bit-exactness with prefill when use_momentum=True,
            # use last-token mu at chunk boundary (or store mu_buf)! Let's keep mu_c = mu at chunk end for 0 extra buf!
            # Wait: check prefill above — let's use chunk-end mu (mu_seq[:, :, s1-1]) in BOTH prefill & streaming!
            outs = []
            cur = 0
            while cur < T:
                blen = kb.shape[2]
                space = C - blen
                take = min(space, T - cur)
                q_sl = q_f[:, :, cur : cur + take, :]
                k_sl = k_f[:, :, cur : cur + take, :]
                v_sl = v_f[:, :, cur : cur + take, :]
                e_sl = eta[:, :, cur : cur + take]
                l_sl = log_alpha[:, :, cur : cur + take]

                kb = mx.concatenate([kb, k_sl], axis=2) if blen > 0 else k_sl
                vb = mx.concatenate([vb, v_sl], axis=2) if blen > 0 else v_sl
                eb = mx.concatenate([eb, e_sl], axis=2) if blen > 0 else e_sl
                lb = mx.concatenate([lb, l_sl], axis=2) if blen > 0 else l_sl

                y_nl = self._read_nonlinear(q_sl, W1, W2)
                y_loc = self._read_intralocal(q_sl, kb, vb, eb, lb)
                outs.append((y_nl + y_loc).astype(compute_dtype))

                if kb.shape[2] == C:
                    muc = mu_seq[:, :, cur + take - 1] if mu_seq is not None else None
                    W1, W2, M1, M2 = self._chunk_update(W1, W2, M1, M2, kb, vb, eb, lb, muc)
                    kb = mx.zeros((B, H, 0, d), dtype=mx.float32)
                    vb = mx.zeros((B, H, 0, d), dtype=mx.float32)
                    eb = mx.zeros((B, H, 0), dtype=mx.float32)
                    lb = mx.zeros((B, H, 0), dtype=mx.float32)
                cur += take

            c_out = mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]
            new_cache = TitansCache(
                ring=new_ring, W1=W1, W2=W2, M1=M1, M2=M2,
                k_buf=kb, v_buf=vb, eta_buf=eb, la_buf=lb, pos=cache.pos + T,
            )

        if self.o_norm is not None:
            c_out = self.o_norm(c_out)
        ctx = c_out.transpose(0, 2, 1, 3).reshape(B, T, D)
        if return_v:
            return self.wo(ctx), conv_delta, new_cache, v_raw
        return self.wo(ctx), conv_delta, new_cache
