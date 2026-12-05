"""Zero-Matrix Fast Walsh-Hadamard Transform (FWHT) & 2-Stage Butterfly Padé MoE."""

import math
import mlx.core as mx
import mlx.nn as nn

from ..kernels.metal_delta import butterfly2_pade_fast, can_use_fused_b2, fwht_fast
from .pade import init_expert_pade, pade_rational


def fwht(x: mx.array) -> mx.array:
    """Normalized orthogonal Fast Walsh-Hadamard Transform along the last dimension.

    Properties: H = H^T = H^{-1}, kappa(H) = 1.0, 0 weight bytes, O(D log D) ops.
    Uses single-launch SIMD+SRAM Metal kernel on Apple GPU (21x-38x faster).
    """
    return fwht_fast(x)


def _rademacher_diag(shape: tuple[int, ...]) -> mx.array:
    """Exact +/-1 isometric diagonal with gentle jitter (singular values ~ 1.0)."""
    u = mx.random.uniform(-1.0, 1.0, shape=shape)
    signs = mx.where(u >= 0.0, 1.0, -1.0)
    return signs * (0.9 + 0.2 * mx.abs(u))


class Butterfly2PadeMoE(nn.Module):
    """Top-K Zero-Matrix 2-Stage Butterfly FWHT + 4-Archetype Padé Operator Bank.

    Per-expert transform (ZERO dense D x D matrices; 50.7x smaller than dense MoE at D=512!):
        y_e(x) = s3 * H( s5 * H( s2 * Pade_e( H( s4 * H( s1 * x ) ) ) ) )
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 16,
        top_k: int = 2,
        n_groups: int = 4,
        diverse_init: bool = True,
        res_scale: float = 1.0,
        n_pade_banks: int = 1,
        moe_balance: bool = False,
    ):
        super().__init__()
        assert d_model % n_groups == 0
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.n_groups = n_groups
        self.group_size = d_model // n_groups
        self.n_pade_banks = n_pade_banks
        self.moe_balance = moe_balance

        # Router: [E, D]
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.router.weight = mx.random.uniform(
            -0.4 / math.sqrt(d_model), 0.4 / math.sqrt(d_model), shape=(n_experts, d_model)
        )
        if moe_balance:
            # DeepSeek-V3 Aux-Loss-Free routing bias (selection only, NEVER backpropagated!)
            self.routing_bias = mx.zeros((n_experts,), dtype=mx.float32)
            self.freeze(keys=["routing_bias"], recurse=False)

        # 5 isometric/residual diagonals per expert: [E, 5, D] = (s1, s4, s2, s5, s3)
        self.s1 = _rademacher_diag((n_experts, d_model))
        self.s4 = _rademacher_diag((n_experts, d_model))
        self.s2 = _rademacher_diag((n_experts, d_model))
        self.s5 = _rademacher_diag((n_experts, d_model))
        self.s3 = mx.random.uniform(-0.35 * res_scale, 0.35 * res_scale, shape=(n_experts, d_model))

        # 4 Padé curves per expert: [E, G, 6] (or [n_pade_banks, E, G, 6] for Loop-Specific Padé!)
        base_pade = init_expert_pade(n_experts, n_groups, diverse=diverse_init)
        if n_pade_banks > 1:
            self.pade = mx.stack([base_pade for _ in range(n_pade_banks)], axis=0)
        else:
            self.pade = base_pade

    def __call__(self, x: mx.array, loop_idx: int = 0) -> mx.array:
        """x: [B, T, D] -> y: [B, T, D]."""
        B, T, D = x.shape
        K = self.top_k
        G = self.n_groups
        GS = self.group_size

        pade_bank = self.pade[min(loop_idx, self.n_pade_banks - 1)] if self.n_pade_banks > 1 else self.pade

        # Top-K routing (DeepSeek-V3 bias affects selection ONLY; combination weights use pure unbiased scores!)
        scores = self.router(x)                                                   # [B, T, E]
        sel_scores = scores + mx.stop_gradient(self.routing_bias.astype(scores.dtype)) if self.moe_balance else scores
        top_idx = mx.stop_gradient(mx.argpartition(-sel_scores, kth=K - 1, axis=-1)[..., :K])  # [B, T, K]
        top_scores = mx.take_along_axis(scores, top_idx, axis=-1)                 # [B, T, K]
        top_w = mx.softmax(top_scores, axis=-1)                                   # [B, T, K]

        if can_use_fused_b2(D, G):
            # Single-launch fused Metal kernel: 4 FWHTs + 5 diagonals + Padé(3,2) in SRAM!
            yk = butterfly2_pade_fast(x, top_idx, self.s1, self.s4, self.s2, self.s5, self.s3, pade_bank)
            return mx.sum(yk * mx.expand_dims(top_w, axis=-1), axis=-2)

        # Pure-MLX fallback (CPU or uncommon D)
        s1 = self.s1[top_idx]
        s4 = self.s4[top_idx]
        s2 = self.s2[top_idx]
        s5 = self.s5[top_idx]
        s3 = self.s3[top_idx]
        c  = pade_bank[top_idx]                                 # [B, T, K, G, 6]

        xk = mx.expand_dims(x, axis=-2)                         # [B, T, 1, D]
        u = fwht(s1 * xk)
        z = fwht(s4 * u)                                        # [B, T, K, D]

        zg = z.reshape(B, T, K, G, GS)
        ag = pade_rational(zg, mx.expand_dims(c, axis=-2))      # [B, T, K, G, GS]
        a = ag.reshape(B, T, K, D)

        p = fwht(s2 * a)
        h = fwht(s5 * p)
        yk = s3 * h                                             # [B, T, K, D]

        return mx.sum(yk * mx.expand_dims(top_w, axis=-1), axis=-2)
