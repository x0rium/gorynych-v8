"""GPU-Accelerated 5-Step Quintic Newton-Schulz Muon + AdamW Hybrid Optimizer for MLX.

Supports both pure float32 and mixed-precision bfloat16 training:
  - When model weights are bfloat16, maintains float32 master weights & AdamW
    moments so tiny LR steps never underflow bfloat16 ULP, while running
    quintic Newton-Schulz directly in bfloat16 (Keller Jordan / Kimi K2).
  - Exposes `opt.state` for full-step `@mx.compile(inputs=..., outputs=...)`.
"""

import math
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


def newton_schulz_5(G: mx.array, eps: float = 1e-7) -> mx.array:
    """5-step quintic polar orthogonalization (Keller Jordan / Kimi K2 coefficients).

    Supports both 2D [R, C] matrices and batched 3D [E, R, C] MoE expert weight banks!
    Runs natively in bfloat16 when G is bfloat16 (2x faster on Apple Metal GPU).
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = mx.bfloat16 if G.dtype == mx.bfloat16 else mx.float32
    gf = G.astype(mx.float32)
    norm = mx.sqrt(mx.sum(gf * gf, axis=(-2, -1), keepdims=True)) + eps
    X = (gf / norm).astype(work_dtype)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = mx.swapaxes(X, -1, -2)
    for _ in range(5):
        A = X @ mx.swapaxes(X, -1, -2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = mx.swapaxes(X, -1, -2)
    return X.astype(G.dtype)


def _is_muon_param(path: str, param: mx.array) -> bool:
    """Route internal 2D & batched 3D expert matrices to Muon; embeddings, head, router, Padé, diagonals, 1D -> AdamW."""
    if param.ndim not in (2, 3):
        return False
    excluded = (
        "tok_emb", "lm_head", "router", "w_beta", "w_alpha", "w_theta", "w_eta", "w_mu",
        "w_pre", "w_post", "w_res", "ple.table", "pade",
        "mask_emb", "pos_emb", "ctx_pos_emb", "bos_ctx", "ada_proj", "time_emb", "rel_bias",
        "s1", "s2", "s3", "s4", "s5", "diags", "conv_w", "q_conv", "k_conv", "v_conv", "loop_gates", "routing_bias",
    )
    for key in excluded:
        if key in path:
            return False
    return min(param.shape[-2], param.shape[-1]) >= 16


def _no_weight_decay(path: str, param: mx.array) -> bool:
    """Zero weight decay on 1D params, norms, biases (crucially w_alpha.bias!), Padé curves, conv taps & diagonals."""
    if param.ndim < 2:
        return True
    no_wd_keys = (
        "bias", "ln1", "ln2", "ln_f", "q_norm", "k_norm", "o_norm", "h_norm", "kv_norm", "mhc1.norm", "mhc2.norm",
        "alpha_pre", "alpha_post", "alpha_res", "b_pre", "b_post", "b_res", "ple.table",
        "mask_emb", "pos_emb", "ctx_pos_emb", "bos_ctx", "ln_ctx", "ln_out",
        "qk_log_scale", "rel_bias", "recency_slope", "fprm_eta_logit", "fprm_norm", "halting_routers",
        "pade", "gla_pade_c", "conv_w", "q_conv", "k_conv", "v_conv", "canon_a", "canon_c",
        "s1", "s2", "s3", "s4", "s5", "decay_logits", "imp_res_logits", "loop_gates",
    )
    return any(k in path for k in no_wd_keys)


def _is_butterfly_diag(path: str) -> bool:
    parts = path.split(".")
    return len(parts) > 0 and parts[-1] in ("s1", "s2", "s3", "s4", "s5")


def _stiefel_retract_cubic(X: mx.array, n_steps: int = 2) -> mx.array:
    """Quadratic-convergence cubic Stiefel retraction: X <- 0.5 * (3I - X X^T) X (wide orientation r <= c).

    Supports both 2D [R, C] and batched 3D [E, R, C] matrices. Keeps X on the exact Stiefel manifold
    X X^T === I_r (or X^T X === I_c) to < 1e-6 error in just 2 steps!
    """
    xf = X.astype(mx.float32)
    transposed = xf.shape[-2] > xf.shape[-1]
    if transposed:
        xf = mx.swapaxes(xf, -1, -2)
    r = xf.shape[-2]
    eye = mx.eye(r, dtype=mx.float32)
    for _ in range(n_steps):
        gram = xf @ mx.swapaxes(xf, -1, -2)
        xf = 0.5 * ((3.0 * eye - gram) @ xf)
    if transposed:
        xf = mx.swapaxes(xf, -1, -2)
    return xf


def _stiefel_tangent_project(W_hat: mx.array, U: mx.array) -> mx.array:
    """Exact Riemannian projection of U onto tangent space T_{W_hat} Stiefel (W_hat W_hat^T = I_r)."""
    transposed = W_hat.shape[-2] > W_hat.shape[-1]
    w = mx.swapaxes(W_hat, -1, -2) if transposed else W_hat
    u = mx.swapaxes(U, -1, -2) if transposed else U
    uw = u @ mx.swapaxes(w, -1, -2)
    sym = 0.5 * (uw + mx.swapaxes(uw, -1, -2))
    ut = u - sym @ w
    return mx.swapaxes(ut, -1, -2) if transposed else ut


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
        diag_lr_scale: float = 2.5,
        stiefel_manifold: bool = False,
    ):
        self.lr = lr
        self.weight_decay = weight_decay
        self.muon_momentum = muon_momentum
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.grad_clip = grad_clip
        self.diag_lr_scale = diag_lr_scale
        self.stiefel_manifold = bool(stiefel_manifold)

        flat_params = tree_flatten(model.trainable_parameters())
        self.use_muon: dict[str, bool] = {}
        self.no_wd: dict[str, bool] = {}
        self.lr_mult: dict[str, float] = {}
        self.stiefel_scale: dict[str, float] = {}
        self.m1: dict[str, mx.array] = {}
        self.m2: dict[str, mx.array] = {}
        self.master: dict[str, mx.array] = {}
        self._step = [mx.array(0.0, dtype=mx.float32)]

        init_retracted = []
        for path, p in flat_params:
            is_m = _is_muon_param(path, p)
            self.use_muon[path] = is_m
            self.no_wd[path] = _no_weight_decay(path, p)
            self.lr_mult[path] = self.diag_lr_scale if _is_butterfly_diag(path) else 1.0
            p_cur = p
            if is_m and self.stiefel_manifold:
                pf = p.astype(mx.float32)
                r = min(pf.shape[-2], pf.shape[-1])
                n_b = pf.shape[0] if pf.ndim == 3 else 1
                s0 = max(float(mx.sqrt(mx.sum(pf * pf) / (n_b * r)).item()), 1e-4)
                self.stiefel_scale[path] = s0
                w_init = s0 * _stiefel_retract_cubic(newton_schulz_5(pf), n_steps=3)
                p_cur = w_init.astype(p.dtype)
                init_retracted.append((path, p_cur))
            if p_cur.dtype == mx.bfloat16:
                self.master[path] = p_cur.astype(mx.float32)
            if is_m:
                # Muon momentum buffer matches param compute dtype (bf16 or fp32)
                self.m1[path] = mx.zeros_like(p_cur)
            else:
                # AdamW moments stay in fp32 for exact small-step updates
                self.m1[path] = mx.zeros(p_cur.shape, dtype=mx.float32)
                self.m2[path] = mx.zeros(p_cur.shape, dtype=mx.float32)

        if init_retracted:
            model.update(tree_unflatten(init_retracted))
            mx.eval(model.parameters())

        self._state = {"step": self._step, "m1": self.m1, "m2": self.m2, "master": self.master}

    @property
    def state(self) -> dict:
        """Persistent mutable state tree for `mx.eval` and `@mx.compile(inputs=..., outputs=...)`."""
        return self._state

    def update(self, model, grads, lr: float | mx.array | None = None):
        self._step[0] = self._step[0] + 1.0
        step_arr = self._step[0]
        cur_lr = mx.array(self.lr, dtype=mx.float32) if lr is None else (
            lr if isinstance(lr, mx.array) else mx.array(lr, dtype=mx.float32)
        )
        flat_params = tree_flatten(model.trainable_parameters())
        flat_grads = dict(tree_flatten(grads))

        # Global L2 gradient clipping in fp32
        if self.grad_clip > 0.0:
            norm_sq = mx.array(0.0, dtype=mx.float32)
            for g in flat_grads.values():
                gf = g.astype(mx.float32)
                norm_sq = norm_sq + mx.sum(gf * gf)
            gnorm = mx.sqrt(norm_sq)
            clip = mx.minimum(mx.array(1.0, dtype=mx.float32), self.grad_clip / (gnorm + 1e-8))
        else:
            clip = mx.array(1.0, dtype=mx.float32)

        bc1 = 1.0 - mx.power(mx.array(self.beta1, dtype=mx.float32), step_arr)
        bc2 = 1.0 - mx.power(mx.array(self.beta2, dtype=mx.float32), step_arr)
        wd_scale = 1.0 - cur_lr * self.weight_decay
        updated = []

        for path, p in flat_params:
            g = flat_grads.get(path)
            if g is None:
                updated.append((path, p))
                continue

            if self.use_muon[path]:
                gc = g * clip.astype(g.dtype)
                m = self.muon_momentum * self.m1[path] + gc
                self.m1[path] = m
                u = gc + self.muon_momentum * m  # Nesterov momentum
                eff_lr = cur_lr * (0.2 * math.sqrt(max(p.shape[-2], p.shape[-1])))
                if self.stiefel_manifold:
                    # Thinking Machines: Modular Manifolds (exact Stiefel tangent step + cubic retraction!)
                    s0 = self.stiefel_scale[path]
                    p_f = self.master[path] if path in self.master else p.astype(mx.float32)
                    w_hat = p_f / s0
                    u_tan = _stiefel_tangent_project(w_hat, u.astype(mx.float32))
                    orth = newton_schulz_5(u_tan.astype(p.dtype)).astype(mx.float32)
                    # Exact retraction onto Stiefel manifold ||W_new||_2 === s0 (0 weight decay needed!)
                    w_cand = w_hat - (eff_lr / s0) * orth
                    p_f_new = s0 * _stiefel_retract_cubic(w_cand, n_steps=2)
                    if path in self.master:
                        self.master[path] = p_f_new
                    p_new = p_f_new.astype(p.dtype)
                else:
                    orth = newton_schulz_5(u).astype(mx.float32)
                    if path in self.master:
                        p_f = self.master[path] * wd_scale - eff_lr * orth
                        self.master[path] = p_f
                        p_new = p_f.astype(p.dtype)
                    else:
                        p_new = (p * wd_scale - eff_lr * orth).astype(p.dtype)
            else:
                gf = g.astype(mx.float32) * clip
                m1 = self.beta1 * self.m1[path] + (1.0 - self.beta1) * gf
                m2 = self.beta2 * self.m2[path] + (1.0 - self.beta2) * (gf * gf)
                self.m1[path] = m1
                self.m2[path] = m2
                m1_hat = m1 / bc1
                m2_hat = m2 / bc2
                step_lr = cur_lr * self.lr_mult[path]
                wd = 0.0 if self.no_wd[path] else self.weight_decay
                if path in self.master:
                    p_f = self.master[path]
                    p_f = p_f - step_lr * (m1_hat / (mx.sqrt(m2_hat) + self.eps) + wd * p_f)
                    self.master[path] = p_f
                    p_new = p_f.astype(p.dtype)
                else:
                    p_new = p - step_lr * (m1_hat / (mx.sqrt(m2_hat) + self.eps) + wd * p)

            updated.append((path, p_new))

        model.update(tree_unflatten(updated))
