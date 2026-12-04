"""GPU-Accelerated 5-Step Quintic Newton-Schulz Muon + AdamW Hybrid Optimizer for MLX."""

import math
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


def newton_schulz_5(G: mx.array, eps: float = 1e-7) -> mx.array:
    """5-step quintic polar orthogonalization (Keller Jordan / Kimi K2 coefficients)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(mx.float32)
    X = X / (mx.sqrt(mx.sum(X * X)) + eps)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.astype(G.dtype)


def _is_muon_param(path: str, param: mx.array) -> bool:
    """Route internal 2D projection matrices to Muon; embeddings, head, router, Padé, diagonals, 1D -> AdamW."""
    if param.ndim != 2:
        return False
    # Exclude embeddings, LM head, MoE router, Butterfly 1D diagonal banks, and small gate vectors
    excluded = ("tok_emb", "lm_head", "router", "w_beta", "s1", "s2", "s3", "s4", "s5", "conv_w", "loop_gates")
    for key in excluded:
        if key in path:
            return False
    return min(param.shape) >= 16


class MuonAdamW:
    """Hybrid Muon (2D isometric matrices) + AdamW (1D, Padé, diagonals, embeddings, router).

    Uses Kimi K2 RMS-matching step scale: eff_lr = lr * 0.2 * sqrt(max(R, C)).
    """

    def __init__(
        self,
        model,
        lr: float = 3e-3,
        weight_decay: float = 0.01,
        muon_momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        grad_clip: float = 1.0,
    ):
        self.lr = lr
        self.weight_decay = weight_decay
        self.muon_momentum = muon_momentum
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.grad_clip = grad_clip
        self.step_count = 0

        flat_params = tree_flatten(model.trainable_parameters())
        self.use_muon: dict[str, bool] = {}
        self.m1: dict[str, mx.array] = {}
        self.m2: dict[str, mx.array] = {}
        for path, p in flat_params:
            is_m = _is_muon_param(path, p)
            self.use_muon[path] = is_m
            self.m1[path] = mx.zeros_like(p)
            if not is_m:
                self.m2[path] = mx.zeros_like(p)

    def update(self, model, grads, lr: float | None = None):
        self.step_count += 1
        cur_lr = self.lr if lr is None else lr
        flat_params = tree_flatten(model.trainable_parameters())
        flat_grads = dict(tree_flatten(grads))

        # Global L2 gradient clipping
        if self.grad_clip > 0.0:
            norm_sq = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for g in flat_grads.values())
            gnorm = mx.sqrt(norm_sq)
            clip = mx.minimum(1.0, self.grad_clip / (gnorm + 1e-8))
        else:
            clip = mx.array(1.0, dtype=mx.float32)

        bc1 = 1.0 - (self.beta1 ** self.step_count)
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        updated = []

        for path, p in flat_params:
            g = flat_grads.get(path)
            if g is None:
                updated.append((path, p))
                continue
            g = g * clip.astype(g.dtype)

            if self.use_muon[path]:
                m = self.muon_momentum * self.m1[path] + g
                self.m1[path] = m
                u = g + self.muon_momentum * m  # Nesterov momentum
                orth = newton_schulz_5(u)
                eff_lr = cur_lr * 0.2 * math.sqrt(max(p.shape))
                p_new = p * (1.0 - cur_lr * self.weight_decay) - eff_lr * orth
            else:
                m1 = self.beta1 * self.m1[path] + (1.0 - self.beta1) * g
                m2 = self.beta2 * self.m2[path] + (1.0 - self.beta2) * (g * g)
                self.m1[path] = m1
                self.m2[path] = m2
                m1_hat = m1 / bc1
                m2_hat = m2 / bc2
                p_new = p - cur_lr * (m1_hat / (mx.sqrt(m2_hat) + self.eps) + self.weight_decay * p)

            updated.append((path, p_new))

        model.update(tree_unflatten(updated))
