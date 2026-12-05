"""Shared Dense FFN Anchor (SiLU or param-matched SwiGLU, 2D weights optimized by Muon)."""

from __future__ import annotations

import math
import mlx.core as mx
import mlx.nn as nn


class SharedDenseFFN(nn.Module):
    """Compact dense FFN anchor run in parallel with Butterfly-2 Padé MoE."""

    def __init__(self, d_model: int, hidden_dim: int, res_scale: float = 1.0, use_swiglu: bool = False):
        super().__init__()
        self.use_swiglu = use_swiglu
        if use_swiglu:
            h_g = max(64, ((int(round(hidden_dim * 2.0 / 3.0)) + 31) // 64) * 64)
            self.w1 = nn.Linear(d_model, h_g, bias=False)
            self.w3 = nn.Linear(d_model, h_g, bias=False)
            self.w2 = nn.Linear(h_g, d_model, bias=False)
            s1 = 1.0 / math.sqrt(d_model)
            s2 = (1.0 / math.sqrt(h_g * 4)) * res_scale
            self.w1.weight = mx.random.uniform(-s1, s1, shape=(h_g, d_model))
            self.w3.weight = mx.random.uniform(-s1, s1, shape=(h_g, d_model))
            self.w2.weight = mx.random.uniform(-s2, s2, shape=(d_model, h_g))
        else:
            self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
            self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
            s1 = 1.0 / math.sqrt(d_model)
            s2 = (1.0 / math.sqrt(hidden_dim * 4)) * res_scale
            self.w1.weight = mx.random.uniform(-s1, s1, shape=(hidden_dim, d_model))
            self.w2.weight = mx.random.uniform(-s2, s2, shape=(d_model, hidden_dim))

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_swiglu:
            return self.w2(nn.silu(self.w1(x)) * self.w3(x))
        return self.w2(nn.silu(self.w1(x)))
