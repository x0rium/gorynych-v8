"""DeepSeek-V4 Manifold-Constrained Hyper-Connections (mHC) on the Birkhoff Polytope.

Implements Xie et al. (DeepSeek, 2025/2026) geometric mHC:
  - Expands the residual highway from [B, T, D] to n parallel streams [B, T, n, D] (n = 4).
  - For every sub-layer (Sequence Mixer or Channel Mixer), computes input-dependent routing:
      * H_pre  in Delta^{n-1}  (exact convex reader via softmax, sum == 1 -> collapses n streams -> 1)
      * H_post in (0, 2)^n     (non-negative writer via 2*sigmoid, init == 1.0)
      * H_res  in B_n          (EXACT doubly-stochastic n x n mixing matrix on the Birkhoff polytope via
                                K14 Metal Sinkhorn-Knopp: row sums == 1.0, col sums == 1.0, ||H_res||_2 <= 1.0!)
  - Zero-shock step-0 initialization: H_res ~ 0.95 * I_n, H_pre = 1/n, H_post = 1.0.
"""

from __future__ import annotations

import math
import mlx.core as mx
import mlx.nn as nn

from ..kernels.sinkhorn_kernel import sinkhorn_knopp


class ManifoldHyperConnection(nn.Module):
    """Single-sublayer Manifold-Constrained Hyper-Connection (mHC) for n parallel residual streams."""

    def __init__(self, d_model: int, n_streams: int = 4, sinkhorn_iters: int = 20):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters

        self.norm = nn.RMSNorm(d_model, eps=1e-5)

        s_init = 0.02 / math.sqrt(d_model)
        self.w_pre = nn.Linear(d_model, n_streams, bias=False)
        self.w_post = nn.Linear(d_model, n_streams, bias=False)
        self.w_res = nn.Linear(d_model, n_streams * n_streams, bias=False)
        self.w_pre.weight = mx.random.uniform(-s_init, s_init, shape=(n_streams, d_model))
        self.w_post.weight = mx.random.uniform(-s_init, s_init, shape=(n_streams, d_model))
        self.w_res.weight = mx.random.uniform(-s_init, s_init, shape=(n_streams * n_streams, d_model))

        # Static learnable biases + small alpha gates (near-identity warm-start on Birkhoff polytope)
        self.alpha_pre = mx.array(0.05, dtype=mx.float32)
        self.alpha_post = mx.array(0.05, dtype=mx.float32)
        self.alpha_res = mx.array(0.05, dtype=mx.float32)

        self.b_pre = mx.zeros((n_streams,), dtype=mx.float32)
        self.b_post = mx.zeros((n_streams,), dtype=mx.float32)
        self.b_res = (4.0 * mx.eye(n_streams, dtype=mx.float32)).reshape(n_streams * n_streams)

    def _compute_gates(self, H: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """H: [B, T, n, D] -> (h_pre [B,T,n], h_post [B,T,n], H_res [B,T,n,n]) in FP32."""
        B, T, n, _ = H.shape
        x_bar = self.norm(mx.mean(H, axis=2))
        pre_lg = self.alpha_pre * self.w_pre(x_bar).astype(mx.float32) + self.b_pre
        post_lg = self.alpha_post * self.w_post(x_bar).astype(mx.float32) + self.b_post
        res_lg = (self.alpha_res * self.w_res(x_bar).astype(mx.float32) + self.b_res).reshape(B, T, n, n)

        h_pre = mx.softmax(pre_lg, axis=-1)
        h_post = 2.0 * mx.sigmoid(post_lg)
        H_res = sinkhorn_knopp(res_lg, n_iters=self.sinkhorn_iters)
        return h_pre, h_post, H_res

    def read(self, H: mx.array) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        """Collapse n streams [B, T, n, D] -> single sublayer input [B, T, D], returning cached (h_post, H_res)."""
        h_pre, h_post, H_res = self._compute_gates(H)
        x_in = mx.sum(h_pre.astype(H.dtype)[..., None] * H, axis=2)
        return x_in, (h_post, H_res)

    def write(self, H: mx.array, y: mx.array, gates: tuple[mx.array, mx.array]) -> mx.array:
        """Mix streams via doubly-stochastic H_res and write sublayer delta y [B, T, D] back via h_post."""
        h_post, H_res = gates
        dt = H.dtype
        H_mix = H_res.astype(dt) @ H
        return H_mix + h_post.astype(dt)[..., None] * y[:, :, None, :]


__all__ = ["ManifoldHyperConnection", "sinkhorn_knopp"]
