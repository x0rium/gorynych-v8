"""Kimi / Inkling 2 Mini Depth Attention Residuals & Cross-Pass Looped Gating (Showdown 32)."""

from __future__ import annotations

import math
import mlx.core as mx
import mlx.nn as nn


class DepthAttnRes(nn.Module):
    """Block Attention Residual across depth (0 KV cache, 100% pointwise causal across tokens)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model, eps=1e-5)
        self.q = mx.random.normal((d_model,), dtype=mx.float32) * 0.02
        self.g = mx.array(0.05, dtype=mx.float32)
        self.inv_sqrt_d = 1.0 / math.sqrt(d_model)

    def __call__(self, hist: list[mx.array]) -> mx.array:
        H = mx.stack(hist, axis=2)  # [B, T, S, D]
        Hn = self.norm(H).astype(mx.float32)
        scores = mx.sum(Hn * self.q, axis=-1) * self.inv_sqrt_d  # [B, T, S]
        alpha = mx.softmax(scores, axis=-1).astype(H.dtype)      # [B, T, S]
        mixed = mx.sum(alpha[..., None] * H, axis=2)             # [B, T, D]
        return self.g.astype(H.dtype) * mixed


class InklingCrossPassGate(nn.Module):
    """Inkling 2 Mini (Thinking Machines 2026) fresh-prelude + near-closed cross-pass message reader."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model, eps=1e-5)
        self.w_msg = nn.Linear(d_model, d_model, bias=False)
        s = 0.6 / math.sqrt(d_model)
        self.w_msg.weight = mx.random.uniform(-s, s, shape=(d_model, d_model))
        # Starts ~98% closed (tanh(0.02) = 0.02) for smooth looped training + non-zero step-1 grads
        self.gate = mx.full((d_model,), 0.02, dtype=mx.float32)

    def __call__(self, h_anchor: mx.array, h_prev: mx.array) -> mx.array:
        msg = self.norm(self.w_msg(h_prev))
        return h_anchor + mx.tanh(self.gate.astype(h_anchor.dtype)) * msg
