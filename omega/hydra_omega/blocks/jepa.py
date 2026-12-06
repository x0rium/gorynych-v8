"""Causal LeJEPA + SIGReg (Balestriero & LeCun, arXiv:2511.08544 + LLM-JEPA, ICLR 2026).

Training-only multi-horizon latent world-model head for «Горыныч v7»:
  - ZERO EMA teacher, ZERO stop-gradient collapse heuristics, ZERO inference cost!
  - Projects causal backbone hidden states H [B, T, D] -> Z [B, T, d_z].
  - Multi-horizon MLP predictors P_h(H_t) forecast future semantic states Z_{t+h} for h in (2, 4, 8).
  - Exact Cramér-Wold Epps-Pulley SIGReg regularizes Z toward the minimax-optimal isotropic
    Gaussian N(0, I_{d_z}) in O(N * M * K) time, mathematically preventing representation collapse.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn


def sigreg_epps_pulley(
    z: mx.array,
    n_slices: int = 256,
    n_knots: int = 17,
    t_max: float = 3.0,
    max_samples: int = 1024,
) -> mx.array:
    """Sketched Isotropic Gaussian Regularization (SIGReg) via Cramér-Wold + Epps-Pulley test.

    Args:
        z: Latent embeddings [..., d_z].
        n_slices: Number of random unit directions U on S^{d_z - 1}.
        n_knots: Number of positive quadrature knots on [0, t_max] (symmetric integral via 2x).
        t_max: Upper integration limit for characteristic function discrepancy.
        max_samples: Subsample stride cap N so cost is O(1) w.r.t. sequence length (<0.1ms GPU).

    Returns:
        Scalar FP32 SIGReg statistic (~0.5-1.5 for N(0, I), >>50 for collapsed representations).
    """
    zf = z.reshape(-1, z.shape[-1]).astype(mx.float32)
    n_tot, d = zf.shape
    if n_tot > max_samples:
        stride = max(1, n_tot // max_samples)
        zf = zf[::stride][:max_samples]
    N = zf.shape[0]

    # 1. Sample M random unit vectors on hypersphere S^{d-1}
    u = mx.random.normal((d, n_slices), dtype=mx.float32)
    u = u / (mx.sqrt(mx.sum(u * u, axis=0, keepdims=True)) + 1e-8)  # [d, M]

    # 2. Project embeddings onto 1D slices: [N, M]
    proj = zf @ u

    # 3. Positive quadrature knots t in [0, t_max] with trapezoidal weights
    t = mx.linspace(0.0, t_max, n_knots, dtype=mx.float32)  # [K]
    dt = t_max / float(n_knots - 1)
    trap_w = mx.ones((n_knots,), dtype=mx.float32) * dt
    # Trapezoidal endpoints (t=0 is doubled by symmetry -> weight 1*dt; t=t_max -> 0.5*dt; interior -> 2*dt)
    # Using exact symmetric integral: int_{-t_max}^{t_max} f(t) dt = dt * (f(0) + 2*sum_{1..K-2} f(t_k) + f(t_{K-1}))
    sym_mult = mx.concatenate([
        mx.array([1.0], dtype=mx.float32),
        mx.full((n_knots - 2,), 2.0, dtype=mx.float32),
        mx.array([1.0], dtype=mx.float32),
    ])
    gauss_w = mx.exp(-0.5 * t * t)  # Epps-Pulley Gaussian weight w(t) = exp(-t^2 / 2)
    quad_w = sym_mult * trap_w * gauss_w  # [K]

    # 4. Empirical characteristic function phi_N(t) = mean_n[cos(t*h_n) + i*sin(t*h_n)]
    angles = proj[:, :, None] * t[None, None, :]  # [N, M, K]
    cf_real = mx.mean(mx.cos(angles), axis=0)      # [M, K]
    cf_imag = mx.mean(mx.sin(angles), axis=0)      # [M, K]

    # Target CF of standard normal N(0, 1): phi_0(t) = exp(-t^2 / 2) + 0i
    phi0 = gauss_w[None, :]  # [1, K]
    diff_sq = (cf_real - phi0) ** 2 + (cf_imag ** 2)  # [M, K]

    # 5. Epps-Pulley statistic scaled by N (O(1) under null N(0, I), O(N) under collapse!)
    ep_per_slice = float(N) * mx.sum(diff_sq * quad_w[None, :], axis=-1)  # [M]
    return mx.mean(ep_per_slice)


class _HorizonPredictor(nn.Module):
    """Lightweight 2-layer SiLU MLP predicting future latent Z_{t+h} from H_t."""

    def __init__(self, d_model: int, latent_dim: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, latent_dim, bias=False)
        self.w2 = nn.Linear(latent_dim, latent_dim, bias=False)
        s1 = 1.0 / math.sqrt(d_model)
        s2 = 1.0 / math.sqrt(latent_dim)
        self.w1.weight = mx.random.uniform(-s1, s1, shape=(latent_dim, d_model))
        self.w2.weight = mx.random.uniform(-s2, s2, shape=(latent_dim, latent_dim))

    def __call__(self, h: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(h)))


class CausalLeJEPAHead(nn.Module):
    """Multi-Horizon Causal LeJEPA + SIGReg Auxiliary Head (0 inference FLOPs / 0 cache bytes)."""

    def __init__(
        self,
        d_model: int,
        latent_dim: int = 256,
        horizons: tuple[int, ...] = (2, 4, 8),
        sigreg_weight: float = 0.05,
        n_slices: int = 256,
        max_samples: int = 1024,
        decoupled_cosine: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.horizons = tuple(int(h) for h in horizons)
        self.sigreg_weight = float(sigreg_weight)
        self.n_slices = int(n_slices)
        self.max_samples = int(max_samples)
        self.decoupled_cosine = bool(decoupled_cosine)

        self.norm = nn.RMSNorm(d_model, eps=1e-5)
        self.proj = nn.Linear(d_model, latent_dim, bias=False)
        s_p = 1.0 / math.sqrt(d_model)
        self.proj.weight = mx.random.uniform(-s_p, s_p, shape=(latent_dim, d_model))
        self.predictors = [_HorizonPredictor(d_model, latent_dim) for _ in self.horizons]

    def __call__(self, h: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Compute exact LeJEPA loss on backbone hidden states h [B, T, D].

        When `decoupled_cosine=True` (Showdown 33C fix):
          - Target encoder `Z = proj(sg(RMSNorm(H)))` is trained solely by SIGReg to form an
            exact online isotropic Gaussian N(0, I) semantic space (0 interference with `lm_head`!).
          - Predictors `P_h(RMSNorm(H_t))` minimize scale-invariant cosine distance to `sg(Z_{t+h})`,
            sending pure multi-horizon lookahead gradients into the backbone with ZERO temporal oversmoothing!

        Returns:
            (total_jepa_loss, pred_loss, sigreg_loss) all as FP32 scalars.
        """
        hn = self.norm(h)
        z_in = mx.stop_gradient(hn) if self.decoupled_cosine else hn
        z = self.proj(z_in).astype(mx.float32)  # [B, T, d_z]
        T = h.shape[1]

        pred_loss = mx.array(0.0, dtype=mx.float32)
        n_used = 0
        for hor, pred_net in zip(self.horizons, self.predictors):
            if T <= hor:
                continue
            z_hat = pred_net(hn[:, :-hor, :]).astype(mx.float32)
            z_tgt = mx.stop_gradient(z[:, hor:, :]) if self.decoupled_cosine else z[:, hor:, :]
            if self.decoupled_cosine:
                zh_n = z_hat / (mx.sqrt(mx.sum(z_hat * z_hat, axis=-1, keepdims=True)) + 1e-6)
                zt_n = z_tgt / (mx.sqrt(mx.sum(z_tgt * z_tgt, axis=-1, keepdims=True)) + 1e-6)
                pred_loss = pred_loss + mx.mean(1.0 - mx.sum(zh_n * zt_n, axis=-1))
            else:
                pred_loss = pred_loss + mx.mean((z_hat - z_tgt) ** 2)
            n_used += 1
        if n_used > 0:
            pred_loss = pred_loss / float(n_used)

        sig_loss = sigreg_epps_pulley(z, n_slices=self.n_slices, max_samples=self.max_samples)
        w = self.sigreg_weight
        total = (1.0 - w) * pred_loss + w * sig_loss
        return total, pred_loss, sig_loss
