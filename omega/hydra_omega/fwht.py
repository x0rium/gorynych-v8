"""Zero-Matrix Fast Walsh-Hadamard Transform (FWHT) & 2-Stage Butterfly Padé MoE."""

import math
import mlx.core as mx
import mlx.nn as nn

from .pade import init_expert_pade, pade_rational


def fwht(x: mx.array) -> mx.array:
    """Normalized orthogonal Fast Walsh-Hadamard Transform along the last dimension.

    Properties: H = H^T = H^{-1}, kappa(H) = 1.0, 0 weight bytes, O(D log D) ops.
    Requires last dimension D to be a power of 2.
    """
    d = x.shape[-1]
    assert d > 0 and (d & (d - 1)) == 0, f"FWHT requires power-of-2 dim, got {d}"
    orig_shape = x.shape
    h = x.reshape(-1, d)
    n_stages = int(math.log2(d))
    for _ in range(n_stages):
        h = h.reshape(-1, 2, d // 2)
        a = h[:, 0, :]
        b = h[:, 1, :]
        h = mx.stack([a + b, a - b], axis=2).reshape(-1, d)
    return (h * (1.0 / math.sqrt(d))).reshape(orig_shape)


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
    ):
        super().__init__()
        assert d_model % n_groups == 0
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.n_groups = n_groups
        self.group_size = d_model // n_groups

        # Router: [E, D]
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.router.weight = mx.random.uniform(
            -0.4 / math.sqrt(d_model), 0.4 / math.sqrt(d_model), shape=(n_experts, d_model)
        )

        # 5 isometric/residual diagonals per expert: [E, 5, D] = (s1, s4, s2, s5, s3)
        self.s1 = _rademacher_diag((n_experts, d_model))
        self.s4 = _rademacher_diag((n_experts, d_model))
        self.s2 = _rademacher_diag((n_experts, d_model))
        self.s5 = _rademacher_diag((n_experts, d_model))
        self.s3 = mx.random.uniform(-0.35 * res_scale, 0.35 * res_scale, shape=(n_experts, d_model))

        # 4 Padé curves per expert: [E, G, 6]
        self.pade = init_expert_pade(n_experts, n_groups, diverse=diverse_init)

    def __call__(self, x: mx.array) -> mx.array:
        """x: [B, T, D] -> y: [B, T, D]."""
        B, T, D = x.shape
        K = self.top_k
        G = self.n_groups
        GS = self.group_size

        # Top-K routing
        scores = self.router(x)                                                   # [B, T, E]
        top_idx = mx.stop_gradient(mx.argpartition(-scores, kth=K - 1, axis=-1)[..., :K])  # [B, T, K]
        top_scores = mx.take_along_axis(scores, top_idx, axis=-1)        # [B, T, K]
        top_w = mx.softmax(top_scores, axis=-1)                          # [B, T, K]

        # Gather active diagonals & Padé coeffs: [B, T, K, D] and [B, T, K, G, 6]
        s1 = self.s1[top_idx]
        s4 = self.s4[top_idx]
        s2 = self.s2[top_idx]
        s5 = self.s5[top_idx]
        s3 = self.s3[top_idx]
        c  = self.pade[top_idx]                                 # [B, T, K, G, 6]

        # 2-Stage Butterfly FWHT forward (100% parallel across B, T, K on Metal GPU!)
        xk = mx.expand_dims(x, axis=-2)                         # [B, T, 1, D]
        u = fwht(s1 * xk)
        z = fwht(s4 * u)                                        # [B, T, K, D]

        # Group-rational Padé activation: reshape D -> (G, GS)
        zg = z.reshape(B, T, K, G, GS)
        ag = pade_rational(zg, mx.expand_dims(c, axis=-2))      # [B, T, K, G, GS]
        a = ag.reshape(B, T, K, D)

        p = fwht(s2 * a)
        h = fwht(s5 * p)
        yk = s3 * h                                             # [B, T, K, D]

        return mx.sum(yk * mx.expand_dims(top_w, axis=-1), axis=-2)
