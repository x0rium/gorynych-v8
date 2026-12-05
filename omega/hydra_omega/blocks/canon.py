"""Allen-Zhu (2025) Canon-A/C Residual Causal Depthwise Conv1D (k=4, <0.02M params, O(1) ring cache)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class CausalCanonConv1D(nn.Module):
    """Residual causal depthwise Conv1D (k=4) placed before BSA (Canon-A) and FFN/MoE (Canon-C).

    Exact Prefill == O(1) T=1 Decode equivalence via a 3-token ring cache [B, k-1, D].
    """

    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        self.d_model = d_model
        self.k = kernel_size
        self.w = mx.random.uniform(-0.05, 0.05, shape=(kernel_size, d_model))

    def __call__(self, x: mx.array, ring: mx.array | None = None) -> tuple[mx.array, mx.array | None]:
        _, T, _ = x.shape
        k = self.k
        w = self.w.astype(x.dtype)
        if ring is None:
            hist = mx.pad(x, [(0, 0), (k - 1, 0), (0, 0)])
            new_ring = None
        else:
            hist = mx.concatenate([ring.astype(x.dtype), x], axis=1)
            new_ring = hist[:, -(k - 1) :, :]
        delta = hist[:, k - 1 : k - 1 + T, :] * w[0]
        for j in range(1, k):
            delta = delta + hist[:, k - 1 - j : k - 1 - j + T, :] * w[j]
        return x + delta, new_ring
