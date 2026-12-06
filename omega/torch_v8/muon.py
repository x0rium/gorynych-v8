"""PyTorch 5-Step Quintic Newton-Schulz Muon + AdamW Hybrid Optimizer (1:1 with MLX MuonAdamW)."""

from __future__ import annotations

import math
import torch


@torch.no_grad()
def newton_schulz_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic polar orthogonalization (Keller Jordan / Kimi K2 coefficients)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    gf = G.float()
    norm = torch.sqrt(torch.sum(gf * gf, dim=(-2, -1), keepdim=True)) + eps
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = (gf / norm).to(work_dtype)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-1, -2)
    for _ in range(5):
        A = X @ X.transpose(-1, -2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-1, -2)
    return X.float()


def _is_muon_param(name: str, p: torch.Tensor) -> bool:
    if p.ndim not in (2, 3):
        return False
    excluded = (
        "tok_emb", "lm_head", "router", "w_beta", "w_alpha", "w_theta", "w_eta", "w_mu",
        "w_pre", "w_post", "w_res", "ple.table", "pade",
        "mask_emb", "pos_emb", "ctx_pos_emb", "bos_ctx", "ada_proj", "time_emb", "rel_bias",
        "s1", "s2", "s3", "s4", "s5", "diags", "conv_w", "q_conv", "k_conv", "v_conv", "loop_gates", "routing_bias",
    )
    if any(k in name for k in excluded):
        return False
    return min(p.shape[-2], p.shape[-1]) >= 16


def _no_weight_decay(name: str, p: torch.Tensor) -> bool:
    if p.ndim < 2:
        return True
    no_wd = (
        "bias", "ln1", "ln2", "ln_f", "q_norm", "k_norm", "o_norm", "h_norm", "kv_norm",
        "mhc1.norm", "mhc2.norm", "alpha_pre", "alpha_post", "alpha_res", "b_pre", "b_post", "b_res",
        "mask_emb", "pos_emb", "ctx_pos_emb", "bos_ctx", "ln_ctx", "ln_out",
        "qk_log_scale", "rel_bias", "recency_slope", "fprm_eta_logit", "fprm_norm", "halting_routers",
        "pade", "gla_pade_c", "conv_w", "q_conv", "k_conv", "v_conv", "canon_a", "canon_c",
        "s1", "s2", "s3", "s4", "s5", "decay_logits", "imp_res_logits", "loop_gates",
    )
    return any(k in name for k in no_wd)


def _is_butterfly_diag(name: str) -> bool:
    parts = name.split(".")
    return len(parts) > 0 and parts[-1] in ("s1", "s2", "s3", "s4", "s5")


class MuonAdamW:
    """Hybrid Muon (2D/3D hidden matrices) + AdamW (1D, embeddings, routers, Padé, diagonals)."""

    def __init__(
        self,
        model: torch.nn.Module,
        lr: float = 2.5e-3,
        weight_decay: float = 0.01,
        muon_momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        grad_clip: float = 1.0,
        diag_lr_scale: float = 2.5,
    ):
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.muon_momentum = float(muon_momentum)
        self.betas = betas
        self.eps = float(eps)
        self.grad_clip = float(grad_clip)
        self.diag_lr_scale = float(diag_lr_scale)
        self.step_count = 0

        self.muon_params: list[tuple[str, torch.nn.Parameter, bool]] = []
        self.adam_params: list[tuple[str, torch.nn.Parameter, bool, float]] = []
        self.state: dict[int, dict[str, torch.Tensor]] = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            no_wd = _no_weight_decay(name, p)
            if _is_muon_param(name, p):
                self.muon_params.append((name, p, no_wd))
            else:
                lr_mul = self.diag_lr_scale if _is_butterfly_diag(name) else 1.0
                self.adam_params.append((name, p, no_wd, lr_mul))

    def zero_grad(self):
        for _, p, _ in self.muon_params:
            p.grad = None
        for _, p, _, _ in self.adam_params:
            p.grad = None

    @torch.no_grad()
    def step(self, lr: float | None = None):
        self.step_count += 1
        cur_lr = self.lr if lr is None else float(lr)

        # Global gradient clipping
        if self.grad_clip > 0.0:
            all_p = [p for _, p, _ in self.muon_params if p.grad is not None] + [
                p for _, p, _, _ in self.adam_params if p.grad is not None
            ]
            if all_p:
                torch.nn.utils.clip_grad_norm_(all_p, self.grad_clip)

        # 1. Muon update (Nesterov momentum + 5-step quintic Newton-Schulz + Kimi K2 RMS scale)
        mu = self.muon_momentum
        for _, p, no_wd in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad.float()
            st = self.state.setdefault(id(p), {})
            if "buf" not in st:
                st["buf"] = torch.zeros_like(g)
                if p.dtype != torch.float32:
                    st["master"] = p.data.float().clone()
            buf = st["buf"]
            buf.mul_(mu).add_(g)
            u = g.add(buf, alpha=mu)  # Nesterov lookahead
            orth = newton_schulz_5(u)
            rms_scale = 0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))
            eff_lr = cur_lr * rms_scale

            w = st.get("master", p.data)
            if not no_wd and self.weight_decay > 0.0:
                w.mul_(1.0 - cur_lr * self.weight_decay)
            w.add_(orth, alpha=-eff_lr)
            if "master" in st:
                p.data.copy_(w.to(p.dtype))

        # 2. AdamW update
        b1, b2 = self.betas
        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        for _, p, no_wd, lr_mul in self.adam_params:
            if p.grad is None:
                continue
            g = p.grad.float()
            st = self.state.setdefault(id(p), {})
            if "m" not in st:
                st["m"] = torch.zeros_like(g)
                st["v"] = torch.zeros_like(g)
                if p.dtype != torch.float32:
                    st["master"] = p.data.float().clone()
            m, v = st["m"], st["v"]
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            eff_lr = cur_lr * lr_mul
            w = st.get("master", p.data)
            if not no_wd and self.weight_decay > 0.0:
                w.mul_(1.0 - eff_lr * self.weight_decay)
            denom = (v.sqrt() / math.sqrt(bc2)).add_(self.eps)
            w.addcdiv_(m, denom, value=-eff_lr / bc1)
            if "master" in st:
                p.data.copy_(w.to(p.dtype))
