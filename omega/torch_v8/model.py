"""PyTorch + Triton + FLA «Горыныч v8» (1:1 Weight-Compatible with Apple MLX `hydra_omega`).

Full «Горыныч v8» stack accelerated on NVIDIA Tensor Cores:
  - DeltaNet (Householder Padé-Delta): Triton `fla.ops.gated_delta_rule.chunk_gated_delta_rule` + exact WY fallback
  - Cayley Givens SO(d): Exact Block-WY chunkwise scan (trig-free rational SO(2))
  - Polar Titans: 2-layer nonlinear fast-weight MLP + 3-step Quintic Newton-Schulz Nesterov Muon
  - SymTopKAttention (NO RoPE!): Triton O(L) Flash-TopK with Role-Split SymInit & Log-Recency
  - 4-Stream Birkhoff Sinkhorn-Knopp mHC + Allen-Zhu Canon-A/C + ResFormer Value-Residual
  - Butterfly-2 Padé MoE (FWHT) || SharedDenseFFN  OR  FineGrainedSparseMoE (Bucketed Batched GEMM)
  - Optional «Горыныч-BD» Block-Causal Diffusion Decoder
  - Chunked Full-Vocab Cross-Entropy + Exact Full-Denominator Top-K Logit KL (zero [B, T, V] OOM!)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .triton_flash_topk import flash_topk_causal_fast

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gdr

    HAS_FLA = True
except Exception:
    fla_chunk_gdr = None
    HAS_FLA = False


# =============================================================================
# Config (1:1 compatible with hydra_omega.GorynychConfig)
# =============================================================================


@dataclass
class GorynychTorchConfig:
    vocab_size: int = 151936
    d_model: int = 1024
    n_layers: int = 12
    n_heads: int = 16
    key_expand: int = 1
    chunk_size: int = 32
    householder: bool = True
    givens_layers: tuple[int, ...] = (1, 9)
    givens_cayley: bool = True
    titans_layers: tuple[int, ...] = (5,)
    titans_hidden_mult: float = 1.0
    titans_chunk_size: int = 16
    titans_momentum: bool = True
    titans_polar_muon: bool = True
    titans_polar_ns_steps: int = 3
    mhc_streams: int = 4
    value_residual: bool = True
    canon_conv: bool = True
    swa_every: int = 4
    swa_kv_heads: int = 4
    use_sym_topk: bool = True
    sym_topk_k: int = 16
    sym_topk_rel_dist: int = 8
    sym_topk_sym_frac: float = 0.5
    gla_pade: bool = True
    signed_keys: bool = True
    gated_decay: bool = True
    multiscale_decay: bool = True
    conv_taps: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32)
    # Channel mixer: Butterfly2PadeMoE + SharedDenseFFN (default) OR FineGrainedSparseMoE
    sparse_moe: bool = False
    keep_butterfly_moe: bool = False
    n_experts: int = 16
    top_k: int = 2
    sparse_expert_dim: int = 512
    sparse_shared_dim: int = 512
    sparse_pade_glu: bool = True
    pade_groups: int = 4
    diverse_pade_init: bool = True
    moe_balance: bool = True
    shared_ffn_dim: int = 1280
    use_swiglu: bool = False
    embed_scale: bool = False
    tie_embeddings: bool = True
    # Optional Block-Causal Diffusion head & Lossless MTP-K Speculative Decoding heads
    use_block_diff: bool = False
    diff_block_size: int = 16
    diff_layers: int = 2
    diff_ar_weight: float = 0.0
    n_mtp_heads: int = 0
    # Runtime toggles (not part of architecture weights)
    use_fla: bool = True
    grad_checkpointing: bool = False

    def to_mlx_dict(self) -> dict:
        d = asdict(self)
        d.pop("use_fla", None)
        d.pop("grad_checkpointing", None)
        d["ple_layer"] = -1
        d["x0_residual"] = False
        return d


# =============================================================================
# Primitives: RMSNorm, Padé(3, 2), FWHT, Sinkhorn-Knopp, Canon-A/C
# =============================================================================

PADE_ARCHETYPES = [
    [0.00, 0.50, 0.45, 0.14, -0.05, 0.05],
    [0.00, 0.50, 0.35, 0.08,  0.00, 0.12],
    [0.00, 0.25, 0.45, 0.02,  0.00, 0.16],
    [0.00, 0.85, 0.05, 0.02,  0.00, 0.25],
]
PADE_UNIFORM_INIT = [0.00, 0.50, 0.35, 0.08, 0.00, 0.12]
PADE_GLA_INIT = [1.00, 0.50, 0.10, 0.02, 0.00, 0.10]
PADE_SIGNED_INIT = [0.00, 1.00, 0.00, 0.05, 0.00, 0.15]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype)


def pade_rational(x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    a0, a1, a2, a3, b1, b2 = coeffs.unbind(dim=-1)
    num = a0 + x * (a1 + x * (a2 + x * a3))
    q = x * (b1 + x * b2)
    den = 1.0 + torch.sqrt(q * q + 1e-4)
    return num / den


def pade_positive_kernel(x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    f = pade_rational(x, coeffs)
    return f * f + 1e-3


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along last dimension (power-of-2 D)."""
    orig_shape = x.shape
    D = orig_shape[-1]
    assert (D & (D - 1)) == 0, f"FWHT requires power-of-2 dim, got {D}"
    y = x.reshape(-1, D)
    h = 1
    while h < D:
        y = y.view(-1, D // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(-1, D)
        h *= 2
    return (y * (1.0 / math.sqrt(D))).reshape(orig_shape)


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 20, eps: float = 1e-6) -> torch.Tensor:
    """Exact Birkhoff doubly-stochastic projection in FP32 (matching MLX K14)."""
    x = logits.float()
    x = x - x.amax(dim=(-2, -1), keepdim=True)
    M = torch.exp(x) + eps
    for _ in range(n_iters):
        M = M / (M.sum(dim=-1, keepdim=True) + eps)
        M = M / (M.sum(dim=-2, keepdim=True) + eps)
    return M


class CausalCanonConv1D(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        self.d_model = d_model
        self.k = kernel_size
        self.w = nn.Parameter(torch.empty(kernel_size, d_model).uniform_(-0.05, 0.05))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]; exact match with MLX CausalCanonConv1D
        B, T, D = x.shape
        k = self.k
        w = self.w.to(x.dtype)
        # Depthwise conv1d with reversed kernel [w_{k-1}, ..., w_0]
        w_rev = torch.flip(w, dims=[0]).transpose(0, 1).unsqueeze(1)  # [D, 1, k]
        xp = F.pad(x.transpose(1, 2), (k - 1, 0))  # [B, D, T + k - 1]
        delta = F.conv1d(xp, w_rev, groups=D).transpose(1, 2)
        return x + delta


class ManifoldHyperConnection(nn.Module):
    """DeepSeek-V4 4-Stream Birkhoff mHC (1:1 key & math match with MLX)."""

    def __init__(self, d_model: int, n_streams: int = 4, sinkhorn_iters: int = 20):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.norm = RMSNorm(d_model, eps=1e-5)

        s_init = 0.02 / math.sqrt(d_model)
        self.w_pre = nn.Linear(d_model, n_streams, bias=False)
        self.w_post = nn.Linear(d_model, n_streams, bias=False)
        self.w_res = nn.Linear(d_model, n_streams * n_streams, bias=False)
        nn.init.uniform_(self.w_pre.weight, -s_init, s_init)
        nn.init.uniform_(self.w_post.weight, -s_init, s_init)
        nn.init.uniform_(self.w_res.weight, -s_init, s_init)

        self.alpha_pre = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        self.alpha_post = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        self.alpha_res = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

        self.b_pre = nn.Parameter(torch.zeros(n_streams, dtype=torch.float32))
        self.b_post = nn.Parameter(torch.zeros(n_streams, dtype=torch.float32))
        self.b_res = nn.Parameter((4.0 * torch.eye(n_streams, dtype=torch.float32)).reshape(-1))

    def _compute_gates(self, H: torch.Tensor):
        B, T, n, _ = H.shape
        x_bar = self.norm(H.mean(dim=2))
        pre_lg = self.alpha_pre * self.w_pre(x_bar).float() + self.b_pre
        post_lg = self.alpha_post * self.w_post(x_bar).float() + self.b_post
        res_lg = (self.alpha_res * self.w_res(x_bar).float() + self.b_res).reshape(B, T, n, n)
        h_pre = torch.softmax(pre_lg, dim=-1)
        h_post = 2.0 * torch.sigmoid(post_lg)
        H_res = sinkhorn_knopp(res_lg, n_iters=self.sinkhorn_iters)
        return h_pre, h_post, H_res

    def read(self, H: torch.Tensor):
        h_pre, h_post, H_res = self._compute_gates(H)
        x_in = torch.sum(h_pre.to(H.dtype).unsqueeze(-1) * H, dim=2)
        return x_in, (h_post, H_res)

    def write(self, H: torch.Tensor, y: torch.Tensor, gates) -> torch.Tensor:
        h_post, H_res = gates
        dt = H.dtype
        H_mix = torch.matmul(H_res.to(dt), H)
        return H_mix + h_post.to(dt).unsqueeze(-1) * y.unsqueeze(2)


# =============================================================================
# Sequence Mixers: DeltaNet (FLA Triton) + Cayley SO(d) + Polar Titans + SymTopK
# =============================================================================


def _apply_dilconv(xn1: torch.Tensor, conv_w: torch.Tensor, conv_taps: tuple[int, ...]):
    B, T, D = xn1.shape
    w = conv_w.to(xn1.dtype)
    max_tap = max(conv_taps)
    padded = F.pad(xn1, (0, 0, max_tap, 0))
    acc = xn1 * w[0]
    for idx in range(1, len(conv_taps)):
        tap = conv_taps[idx]
        if tap < T:
            sl = padded[:, max_tap - tap : max_tap - tap + T, :]
            acc = acc + sl * w[idx]
    conv_delta = acc / (1.0 + acc.abs())
    return xn1 + conv_delta, conv_delta


def _invert_unit_lower_tri(A: torch.Tensor) -> torch.Tensor:
    """Exact (I + A)^{-1} for strictly lower-triangular A [..., C, C] via nilpotent Euler product.

    Since A^C === 0 strictly, (I + A)^{-1} = (I - A)(I + A^2)(I + A^4)... in ceil(log2(C))
    batched matmuls — zero cuSOLVER sync overhead and 100% torch.compile compatible!
    """
    C = A.shape[-1]
    Af = A.float()
    eye = torch.eye(C, device=A.device, dtype=torch.float32)
    T = eye - Af
    P = torch.matmul(Af, Af)
    power = 2
    while power < C:
        T = torch.matmul(T, eye + P)
        power *= 2
        if power < C:
            P = torch.matmul(P, P)
    return T


class HouseholderPadeMemory(nn.Module):
    """DeltaNet (FLA Triton Tensor-Core kernel!) & Cayley Givens SO(d) Block-WY."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        key_expand: int = 1,
        chunk_size: int = 32,
        householder: bool = True,
        use_givens_so: bool = False,
        givens_cayley: bool = True,
        gla_pade: bool = True,
        signed_keys: bool = True,
        multiscale_decay: bool = True,
        gated_decay: bool = True,
        conv_taps: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32),
        res_scale: float = 1.0,
        use_value_residual: bool = False,
        use_fla: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.key_expand = key_expand
        self.key_dim = self.head_dim * key_expand
        self.qk_total_dim = n_heads * self.key_dim
        self.chunk_size = chunk_size
        self.householder = householder
        self.use_givens_so = use_givens_so
        self.givens_cayley = givens_cayley
        self.beta_scale = 2.0 if householder else 1.0
        self.gla_pade = gla_pade
        self.signed_keys = signed_keys
        self.gated_decay = gated_decay
        self.conv_taps = conv_taps
        self.use_fla = use_fla

        conv_rows = []
        for k in range(len(conv_taps)):
            sc = 0.30 / math.sqrt(k + 1)
            conv_rows.append(torch.empty(d_model).uniform_(-sc, sc))
        self.conv_w = nn.Parameter(torch.stack(conv_rows, dim=0))

        s_d = 0.6 / math.sqrt(d_model)
        self.wq = nn.Linear(d_model, self.qk_total_dim, bias=False)
        self.wk = nn.Linear(d_model, self.qk_total_dim, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        for lin in (self.wq, self.wk, self.wv):
            nn.init.uniform_(lin.weight, -s_d, s_d)
        nn.init.uniform_(self.wo.weight, -s_d * res_scale, s_d * res_scale)

        decays = []
        for h in range(n_heads):
            frac = h / (n_heads - 1) if n_heads > 1 else 0.5
            if multiscale_decay:
                hl = 2.0 * (16384.0 ** frac)
                alpha = 2.0 ** (-1.0 / hl)
                decays.append(math.log(alpha / (1.0 - alpha)))
            else:
                decays.append(frac * 3.5)

        if gated_decay:
            self.w_alpha = nn.Linear(d_model, n_heads, bias=True)
            nn.init.uniform_(self.w_alpha.weight, -0.10 / math.sqrt(d_model), 0.10 / math.sqrt(d_model))
            self.w_alpha.bias.data.copy_(torch.tensor(decays, dtype=torch.float32))
        else:
            self.decay_logits = nn.Parameter(torch.tensor(decays, dtype=torch.float32))

        self.w_beta = nn.Linear(d_model, n_heads, bias=True)
        nn.init.uniform_(self.w_beta.weight, -0.25 / math.sqrt(d_model), 0.25 / math.sqrt(d_model))
        self.w_beta.bias.data.fill_(-0.5 if householder else -1.0)

        if use_givens_so:
            self.wu = nn.Linear(d_model, self.qk_total_dim, bias=False)
            self.ww = nn.Linear(d_model, self.qk_total_dim, bias=False)
            nn.init.uniform_(self.wu.weight, -s_d, s_d)
            nn.init.uniform_(self.ww.weight, -s_d, s_d)
            self.w_theta = nn.Linear(d_model, n_heads, bias=True)
            nn.init.uniform_(self.w_theta.weight, -0.10 / math.sqrt(d_model), 0.10 / math.sqrt(d_model))
            nn.init.zeros_(self.w_theta.bias)

        self.v_res_logit = nn.Parameter(torch.full((n_heads,), -1.0)) if use_value_residual else None
        if gla_pade:
            row = PADE_SIGNED_INIT if signed_keys else PADE_GLA_INIT
            self.gla_pade_c = nn.Parameter(torch.tensor([row for _ in range(n_heads)], dtype=torch.float32))

    def _feature_map_and_norm(self, q: torch.Tensor, k: torch.Tensor):
        if self.gla_pade:
            c = self.gla_pade_c.to(q.dtype)[None, :, None, None, :]
            if self.signed_keys:
                fq = pade_rational(q, c)
                fk = pade_rational(k, c)
            else:
                fq = pade_positive_kernel(q, c)
                fk = pade_positive_kernel(k, c)
        else:
            fq = q if self.signed_keys else F.elu(q) + 1.0
            fk = k if self.signed_keys else F.elu(k) + 1.0
        q_hat = fq * torch.rsqrt(torch.sum(fq.float() ** 2, dim=-1, keepdim=True) + 1e-8).to(fq.dtype)
        k_hat = fk * torch.rsqrt(torch.sum(fk.float() ** 2, dim=-1, keepdim=True) + 1e-8).to(fk.dtype)
        return q_hat, k_hat

    def _wy_delta_reference(self, q_hat, k_hat, v, beta, log_alpha):
        B, H, T, DK = q_hat.shape
        DV = v.shape[-1]
        dt = q_hat.dtype
        C = self.chunk_size
        pad = (C - (T % C)) % C
        if pad > 0:
            q_hat = F.pad(q_hat, (0, 0, 0, pad))
            k_hat = F.pad(k_hat, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            beta = F.pad(beta, (0, pad))
            log_alpha = F.pad(log_alpha, (0, pad))
        T_pad = T + pad
        NC = T_pad // C

        qc = q_hat.reshape(B, H, NC, C, DK)
        kc = k_hat.reshape(B, H, NC, C, DK)
        vc = v.reshape(B, H, NC, C, DV)
        bc = beta.reshape(B, H, NC, C).float()
        lc = log_alpha.reshape(B, H, NC, C).float()

        idx = torch.arange(C, device=q_hat.device)
        tril = (idx[:, None] >= idx[None, :])[None, None, None, :, :]
        strict_tril = (idx[:, None] > idx[None, :])[None, None, None, :, :]

        g = torch.cumsum(lc, dim=-1)
        g_end = g[..., -1:]
        pow_r1 = torch.exp(g)
        pow_cr = torch.exp(g_end - g)
        aC = torch.exp(g_end[..., 0])
        g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)
        D_rel = torch.exp(torch.where(tril, g_diff, torch.zeros_like(g_diff)))
        D_causal = torch.where(tril, D_rel, torch.zeros_like(D_rel)).to(dt)
        D_strict = torch.where(strict_tril, D_rel, torch.zeros_like(D_rel))

        kk = torch.matmul(kc, kc.transpose(-1, -2)).float()
        A = (bc.unsqueeze(-1) * D_strict) * kk
        T_inv = _invert_unit_lower_tri(A).to(dt)

        U = torch.matmul(T_inv, bc.to(dt).unsqueeze(-1) * vc)
        W = torch.matmul(T_inv, (bc * pow_r1).to(dt).unsqueeze(-1) * kc)
        qk_causal = torch.matmul(qc, kc.transpose(-1, -2)) * D_causal
        q_scaled = qc * pow_r1.to(dt).unsqueeze(-1)
        k_tail_T = (kc * pow_cr.to(dt).unsqueeze(-1)).transpose(-1, -2)

        S = torch.zeros((B, H, DK, DV), device=q_hat.device, dtype=torch.float32)
        S_list, vt_list = [], []
        for ci in range(NC):
            S_c = S.to(dt)
            v_tilde = U[:, :, ci] - torch.matmul(W[:, :, ci], S_c)
            S_list.append(S_c)
            vt_list.append(v_tilde)
            S = aC[:, :, ci].unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(k_tail_T[:, :, ci], v_tilde).float()
        S_all = torch.stack(S_list, dim=2)
        vt_all = torch.stack(vt_list, dim=2)
        out = (torch.matmul(q_scaled, S_all) + torch.matmul(qk_causal, vt_all)).reshape(B, H, T_pad, DV)[:, :, :T, :]
        return out

    def _wy_givens(self, q_hat, k_hat, v, beta, log_alpha, u_g, w_g, theta_g):
        B, H, T, DK = q_hat.shape
        DV = v.shape[-1]
        dt = q_hat.dtype
        C = 16
        M = 3 * C
        pad = (C - (T % C)) % C
        if pad > 0:
            q_hat = F.pad(q_hat, (0, 0, 0, pad))
            k_hat = F.pad(k_hat, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            beta = F.pad(beta, (0, pad))
            log_alpha = F.pad(log_alpha, (0, pad))
            u_g = F.pad(u_g, (0, 0, 0, pad))
            w_g = F.pad(w_g, (0, 0, 0, pad))
            theta_g = F.pad(theta_g, (0, pad))
        T_pad = T + pad
        NC = T_pad // C

        qc = q_hat.reshape(B, H, NC, C, DK).float()
        kc = k_hat.reshape(B, H, NC, C, DK).float()
        vc = v.reshape(B, H, NC, C, DV).float()
        bc = beta.reshape(B, H, NC, C).float()
        lc = log_alpha.reshape(B, H, NC, C).float()
        uc = u_g.reshape(B, H, NC, C, DK).float()
        wc = w_g.reshape(B, H, NC, C, DK).float()
        tc = theta_g.reshape(B, H, NC, C).float()

        g = torch.cumsum(lc, dim=-1)
        g_end = g[..., -1:]
        aC = torch.exp(g_end[..., 0])
        p_q = torch.exp(g)
        p_tail = torch.exp(g_end - g)

        if self.givens_cayley:
            t2 = tc * tc
            inv_t = 1.0 / (1.0 + t2)
            c1m = (2.0 * t2) * inv_t
            sin_t = (2.0 * tc) * inv_t
        else:
            c1m = 1.0 - torch.cos(tc)
            sin_t = torch.sin(tc)

        Y = torch.stack([kc, uc, wc], dim=4).reshape(B, H, NC, M, DK)
        by0 = bc.unsqueeze(-1) * kc
        by1 = c1m.unsqueeze(-1) * uc + sin_t.unsqueeze(-1) * wc
        by2 = -sin_t.unsqueeze(-1) * uc + c1m.unsqueeze(-1) * wc
        BY = torch.stack([by0, by1, by2], dim=4).reshape(B, H, NC, M, DK)

        val0 = bc.unsqueeze(-1) * vc
        valz = torch.zeros_like(val0)
        VAL = torch.stack([val0, valz, valz], dim=4).reshape(B, H, NC, M, DV)

        ti = torch.arange(C, device=q_hat.device)[:, None]
        tj = torch.arange(C, device=q_hat.device)[None, :]
        tok_tril = tj <= ti
        g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
        tok_decay = torch.where(tok_tril, torch.exp(g_diff), torch.zeros_like(g_diff))
        decay_3 = tok_decay.repeat_interleave(3, dim=-2).repeat_interleave(3, dim=-1)

        idx_m = torch.arange(M, device=q_hat.device)
        tok_id = idx_m // 3
        sub_id = idx_m % 3
        a_mask = (tok_id[None, :] < tok_id[:, None]) | (
            (tok_id[None, :] == tok_id[:, None]) & (sub_id[:, None] > 0) & (sub_id[None, :] == 0)
        )
        A = torch.where(a_mask, torch.matmul(BY, Y.transpose(-1, -2)) * decay_3, torch.zeros((1,), device=q_hat.device))
        T_inv = _invert_unit_lower_tri(A)

        p_q_3 = p_q.repeat_interleave(3, dim=-1).unsqueeze(-1)
        p_tail_3 = p_tail.repeat_interleave(3, dim=-1).unsqueeze(-1)
        U_wy = torch.matmul(T_inv, VAL).to(dt)
        W_wy = torch.matmul(T_inv, BY * p_q_3).to(dt)
        Y_tail_T = (Y * p_tail_3).to(dt).transpose(-1, -2)

        q_decay_3 = tok_decay.repeat_interleave(3, dim=-1)
        qy_causal = (torch.matmul(qc, Y.transpose(-1, -2)) * q_decay_3).to(dt)
        q_scaled = (qc * p_q.unsqueeze(-1)).to(dt)

        S = torch.zeros((B, H, DK, DV), device=q_hat.device, dtype=torch.float32)
        S_list, vt_list = [], []
        for ci in range(NC):
            S_c = S.to(dt)
            v_tilde = U_wy[:, :, ci] - torch.matmul(W_wy[:, :, ci], S_c)
            S_list.append(S_c)
            vt_list.append(v_tilde)
            S = aC[:, :, ci].unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(Y_tail_T[:, :, ci], v_tilde).float()
        S_all = torch.stack(S_list, dim=2)
        vt_all = torch.stack(vt_list, dim=2)
        out = (torch.matmul(q_scaled, S_all) + torch.matmul(qy_causal, vt_all)).reshape(B, H, T_pad, DV)[:, :, :T, :]
        return out

    def forward(self, xn1: torch.Tensor, v0: torch.Tensor | None = None, return_v: bool = False):
        B, T, D = xn1.shape
        H, DK, DV = self.n_heads, self.key_dim, self.head_dim

        xc, conv_delta = _apply_dilconv(xn1, self.conv_w, self.conv_taps)
        q = self.wq(xc).reshape(B, T, H, DK).transpose(1, 2)
        k = self.wk(xc).reshape(B, T, H, DK).transpose(1, 2)
        v = self.wv(xc).reshape(B, T, H, DV).transpose(1, 2)
        v_raw = v if return_v else None
        if v0 is not None and self.v_res_logit is not None:
            lam = torch.sigmoid(self.v_res_logit.float())[None, :, None, None].to(v.dtype)
            v = (1.0 - lam) * v + lam * v0.to(v.dtype)

        q_hat, k_hat = self._feature_map_and_norm(q, k)
        beta = (self.beta_scale * torch.sigmoid(self.w_beta(xc).float())).transpose(1, 2)  # [B, H, T]
        if self.gated_decay:
            log_alpha = F.logsigmoid(self.w_alpha(xc).float()).transpose(1, 2)
        else:
            log_alpha = F.logsigmoid(self.decay_logits.float())[None, :, None].expand(B, H, T)

        if self.use_givens_so:
            u_raw = self.wu(xc).reshape(B, T, H, DK).transpose(1, 2).float()
            w_raw = self.ww(xc).reshape(B, T, H, DK).transpose(1, 2).float()
            u_g = u_raw * torch.rsqrt((u_raw * u_raw).sum(dim=-1, keepdim=True) + 1e-8)
            w_proj = w_raw - (u_g * w_raw).sum(dim=-1, keepdim=True) * u_g
            w_g = w_proj * torch.rsqrt((w_proj * w_proj).sum(dim=-1, keepdim=True) + 1e-8)
            theta_raw = self.w_theta(xc).float().transpose(1, 2)
            theta_g = theta_raw if self.givens_cayley else (math.pi * torch.tanh(theta_raw))
            out = self._wy_givens(q_hat, k_hat, v, beta, log_alpha, u_g, w_g, theta_g)
        elif self.use_fla and HAS_FLA and xn1.is_cuda:
            # Triton Tensor-Core Gated Delta Rule!
            # fla expects [B, T, H, K], [B, T, H, V], g=[B, T, H], beta=[B, T, H]
            q_bth = q_hat.transpose(1, 2).contiguous()
            k_bth = k_hat.transpose(1, 2).contiguous()
            v_bth = v.transpose(1, 2).contiguous()
            g_bth = log_alpha.transpose(1, 2).contiguous()
            b_bth = beta.transpose(1, 2).contiguous()
            out_bth, _ = fla_chunk_gdr(
                q_bth, k_bth, v_bth, g=g_bth, beta=b_bth, scale=1.0, use_qk_l2norm_in_kernel=False
            )
            out = out_bth.transpose(1, 2)
        else:
            out = self._wy_delta_reference(q_hat, k_hat, v, beta, log_alpha)

        ctx = out.transpose(1, 2).reshape(B, T, D)
        gla_out = self.wo(ctx)
        if return_v:
            return gla_out, conv_delta, v_raw
        return gla_out, conv_delta


def _polar_newton_schulz_3(U: torch.Tensor, n_steps: int = 3, eps: float = 1e-3):
    a, b, c = 3.4445, -4.7750, 2.0315
    frob = torch.sqrt(torch.sum(U * U, dim=(-2, -1), keepdim=True) + eps * eps)
    work_dt = torch.bfloat16 if U.is_cuda else torch.float32
    X = (U / frob).to(work_dt)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-1, -2)
    for _ in range(n_steps):
        A = torch.matmul(X, X.transpose(-1, -2))
        X = a * X + torch.matmul(b * A + c * torch.matmul(A, A), X)
    if transposed:
        X = X.transpose(-1, -2)
    return X.float(), frob


def _polar_titans_step_fn(
    q_i: torch.Tensor,
    k_i: torch.Tensor,
    v_i: torch.Tensor,
    eta_i: torch.Tensor,
    la_i: torch.Tensor,
    mu_i: torch.Tensor,
    W1: torch.Tensor,
    W2: torch.Tensor,
    M1: torch.Tensor,
    M2: torch.Tensor,
    W1_0: torch.Tensor,
    W2_0: torch.Tensor,
    g1_p: torch.Tensor,
    g2_p: torch.Tensor,
    tau: float,
    polar_ns_steps: int,
):
    """Single compiled Polar Titans chunk read + 3-step Quintic NS Muon update (zero loop unroll!)."""
    cross_i = torch.matmul(F.silu(torch.matmul(q_i, W1.transpose(-1, -2))), W2.transpose(-1, -2))
    Z = torch.matmul(k_i, W1.transpose(-1, -2))
    sig = torch.sigmoid(Z)
    A = Z * sig
    dA = sig * (1.0 + Z * (1.0 - sig))
    V_hat = torch.matmul(A, W2.transpose(-1, -2))
    E = eta_i.unsqueeze(-1) * (V_hat - v_i)
    G2 = torch.matmul(E.transpose(-1, -2), A)
    GZ = torch.matmul(E, W2) * dA
    G1 = torch.matmul(GZ.transpose(-1, -2), k_i)

    G1 = G1 * torch.rsqrt(1.0 + torch.sum(G1 * G1, dim=(-2, -1), keepdim=True) / (tau * tau))
    G2 = G2 * torch.rsqrt(1.0 + torch.sum(G2 * G2, dim=(-2, -1), keepdim=True) / (tau * tau))
    aC = torch.exp(la_i.sum(dim=-1))[..., None, None]

    mu_e = mu_i[..., None, None]
    M1_new = mu_e * M1 + G1
    M2_new = mu_e * M2 + G2
    U1 = G1 + mu_e * M1_new
    U2 = G2 + mu_e * M2_new
    P1, f1 = _polar_newton_schulz_3(U1, n_steps=polar_ns_steps)
    P2, f2 = _polar_newton_schulz_3(U2, n_steps=polar_ns_steps)
    s1 = g1_p * (f1 * torch.rsqrt(f1 * f1 + tau * tau))
    s2 = g2_p * (f2 * torch.rsqrt(f2 * f2 + tau * tau))
    W1_new = aC * W1 + (1.0 - aC) * W1_0 - s1 * P1
    W2_new = aC * W2 + (1.0 - aC) * W2_0 - s2 * P2
    return cross_i, W1_new, W2_new, M1_new, M2_new


_polar_titans_step_compiled = torch.compile(_polar_titans_step_fn)


class TitansMLPMemory(nn.Module):
    """Polar Titans: 2-Layer Fast-Weight MLP + 3-Step Quintic Newton-Schulz Muon Inside Memory."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        hidden_mult: float = 1.0,
        chunk_size: int = 16,
        use_momentum: bool = True,
        trust_tau: float = 1.0,
        use_o_norm: bool = True,
        gla_pade: bool = True,
        signed_keys: bool = True,
        multiscale_decay: bool = True,
        conv_taps: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32),
        res_scale: float = 1.0,
        use_value_residual: bool = False,
        polar_muon: bool = True,
        polar_ns_steps: int = 3,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.mem_hidden = max(16, int(round(self.head_dim * hidden_mult)))
        self.chunk_size = chunk_size
        self.use_momentum = use_momentum
        self.polar_muon = polar_muon
        self.polar_ns_steps = polar_ns_steps
        self.trust_tau = trust_tau
        self.gla_pade = gla_pade
        self.signed_keys = signed_keys
        self.conv_taps = conv_taps

        conv_rows = [torch.empty(d_model).uniform_(-0.30 / math.sqrt(k + 1), 0.30 / math.sqrt(k + 1)) for k in range(len(conv_taps))]
        self.conv_w = nn.Parameter(torch.stack(conv_rows, dim=0))

        s_d = 0.6 / math.sqrt(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        for lin in (self.wq, self.wk, self.wv):
            nn.init.uniform_(lin.weight, -s_d, s_d)
        nn.init.uniform_(self.wo.weight, -s_d * res_scale, s_d * res_scale)

        decays = []
        for h in range(n_heads):
            frac = h / (n_heads - 1) if n_heads > 1 else 0.5
            hl = 2.0 * (16384.0 ** frac) if multiscale_decay else 1.0
            alpha = 2.0 ** (-1.0 / hl)
            decays.append(math.log(alpha / (1.0 - alpha)) if multiscale_decay else frac * 3.5)
        self.w_alpha = nn.Linear(d_model, n_heads, bias=True)
        nn.init.uniform_(self.w_alpha.weight, -0.10 / math.sqrt(d_model), 0.10 / math.sqrt(d_model))
        self.w_alpha.bias.data.copy_(torch.tensor(decays, dtype=torch.float32))

        self.w_eta = nn.Linear(d_model, n_heads, bias=True)
        nn.init.uniform_(self.w_eta.weight, -0.20 / math.sqrt(d_model), 0.20 / math.sqrt(d_model))
        self.w_eta.bias.data.fill_(-0.5)

        if use_momentum:
            self.w_mu = nn.Linear(d_model, n_heads, bias=True)
            nn.init.uniform_(self.w_mu.weight, -0.10 / math.sqrt(d_model), 0.10 / math.sqrt(d_model))
            self.w_mu.bias.data.fill_(-1.0)

        d, m = self.head_dim, self.mem_hidden
        self.W1_init = nn.Parameter(torch.randn(n_heads, m, d) * (1.0 / math.sqrt(d)))
        self.W2_init = nn.Parameter(torch.randn(n_heads, d, m) * (0.10 / math.sqrt(m)))

        if polar_muon:
            self.polar_step_1 = nn.Parameter(torch.full((n_heads,), -1.25))
            self.polar_step_2 = nn.Parameter(torch.full((n_heads,), -1.25))

        self.o_norm = RMSNorm(self.head_dim, eps=1e-5) if use_o_norm else None
        self.v_res_logit = nn.Parameter(torch.full((n_heads,), -1.0)) if use_value_residual else None
        if gla_pade:
            row = PADE_SIGNED_INIT if signed_keys else PADE_GLA_INIT
            self.gla_pade_c = nn.Parameter(torch.tensor([row for _ in range(n_heads)], dtype=torch.float32))

    def _feature_map_and_norm(self, q, k):
        if self.gla_pade:
            c = self.gla_pade_c.to(q.dtype)[None, :, None, None, :]
            fq = pade_rational(q, c) if self.signed_keys else pade_positive_kernel(q, c)
            fk = pade_rational(k, c) if self.signed_keys else pade_positive_kernel(k, c)
        else:
            fq, fk = q, k
        q_hat = fq * torch.rsqrt(torch.sum(fq.float() ** 2, dim=-1, keepdim=True) + 1e-8).to(fq.dtype)
        k_hat = fk * torch.rsqrt(torch.sum(fk.float() ** 2, dim=-1, keepdim=True) + 1e-8).to(fk.dtype)
        return q_hat, k_hat

    def forward(self, xn1: torch.Tensor, v0: torch.Tensor | None = None, return_v: bool = False):
        B, T, D = xn1.shape
        H, d, C = self.n_heads, self.head_dim, self.chunk_size
        dt = xn1.dtype

        xc, conv_delta = _apply_dilconv(xn1, self.conv_w, self.conv_taps)
        q = self.wq(xc).reshape(B, T, H, d).transpose(1, 2)
        k = self.wk(xc).reshape(B, T, H, d).transpose(1, 2)
        v = self.wv(xc).reshape(B, T, H, d).transpose(1, 2)
        v_raw = v if return_v else None
        if v0 is not None and self.v_res_logit is not None:
            lam = torch.sigmoid(self.v_res_logit.float())[None, :, None, None].to(v.dtype)
            v = (1.0 - lam) * v + lam * v0.to(v.dtype)

        q_hat, k_hat = self._feature_map_and_norm(q, k)
        qf, kf, vf = q_hat.float(), k_hat.float(), v.float()
        eta = ((1.5 / math.sqrt(C)) * torch.sigmoid(self.w_eta(xc).float())).transpose(1, 2)
        la = F.logsigmoid(self.w_alpha(xc).float()).transpose(1, 2)
        mu_seq = (0.9 * torch.sigmoid(self.w_mu(xc).float())).transpose(1, 2) if self.use_momentum else None

        pad = (C - (T % C)) % C
        if pad > 0:
            qf = F.pad(qf, (0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, pad))
            eta = F.pad(eta, (0, pad))
            la = F.pad(la, (0, pad))
            if mu_seq is not None:
                mu_seq = F.pad(mu_seq, (0, pad))
        T_pad = T + pad
        NC = T_pad // C

        qc = qf.reshape(B, H, NC, C, d)
        kc = kf.reshape(B, H, NC, C, d)
        vc = vf.reshape(B, H, NC, C, d)
        etac = eta.reshape(B, H, NC, C)
        lac = la.reshape(B, H, NC, C)
        muc_all = mu_seq.reshape(B, H, NC, C).mean(dim=-1) if mu_seq is not None else None

        # Parallel intra-chunk exact causal read across all NC chunks simultaneously!
        g_k = torch.cumsum(lac, dim=-1)
        idx = torch.arange(C, device=xn1.device)
        tril = (idx[None, :] <= idx[:, None])[None, None, None, :, :]
        g_diff = (g_k.unsqueeze(-1) - g_k.unsqueeze(-2)).clamp(max=0.0)
        decay = torch.where(tril, torch.exp(g_diff), torch.zeros_like(g_diff))
        intra_all = torch.matmul(torch.matmul(qc, kc.transpose(-1, -2)) * decay, etac.unsqueeze(-1) * vc)

        # Sequential cross-chunk Polar Titans fast-weight scan
        W1_0 = self.W1_init.float().unsqueeze(0)
        W2_0 = self.W2_init.float().unsqueeze(0)
        W1 = W1_0.expand(B, -1, -1, -1).clone()
        W2 = W2_0.expand(B, -1, -1, -1).clone()
        M1 = torch.zeros_like(W1) if self.use_momentum else None
        M2 = torch.zeros_like(W2) if self.use_momentum else None
        tau = self.trust_tau
        g1_p = F.softplus(self.polar_step_1.float())[None, :, None, None] if self.polar_muon else None
        g2_p = F.softplus(self.polar_step_2.float())[None, :, None, None] if self.polar_muon else None

        cross_list = []
        use_fast_polar = self.polar_muon and self.use_momentum and (muc_all is not None) and xn1.is_cuda
        for ci in range(NC):
            if use_fast_polar:
                cross_i, W1, W2, M1, M2 = _polar_titans_step_compiled(
                    qc[:, :, ci], kc[:, :, ci], vc[:, :, ci], etac[:, :, ci], lac[:, :, ci], muc_all[:, :, ci],
                    W1, W2, M1, M2, W1_0, W2_0, g1_p, g2_p, tau, self.polar_ns_steps,
                )
                cross_list.append(cross_i)
                continue
            q_i = qc[:, :, ci]
            cross_list.append(torch.matmul(F.silu(torch.matmul(q_i, W1.transpose(-1, -2))), W2.transpose(-1, -2)))

            k_i, v_i, eta_i, la_i = kc[:, :, ci], vc[:, :, ci], etac[:, :, ci], lac[:, :, ci]
            Z = torch.matmul(k_i, W1.transpose(-1, -2))
            sig = torch.sigmoid(Z)
            A = Z * sig
            dA = sig * (1.0 + Z * (1.0 - sig))
            V_hat = torch.matmul(A, W2.transpose(-1, -2))
            E = eta_i.unsqueeze(-1) * (V_hat - v_i)
            G2 = torch.matmul(E.transpose(-1, -2), A)
            GZ = torch.matmul(E, W2) * dA
            G1 = torch.matmul(GZ.transpose(-1, -2), k_i)

            G1 = G1 * torch.rsqrt(1.0 + torch.sum(G1 * G1, dim=(-2, -1), keepdim=True) / (tau * tau))
            G2 = G2 * torch.rsqrt(1.0 + torch.sum(G2 * G2, dim=(-2, -1), keepdim=True) / (tau * tau))
            aC = torch.exp(la_i.sum(dim=-1))[..., None, None]

            if self.polar_muon:
                if self.use_momentum and M1 is not None and M2 is not None and muc_all is not None:
                    mu_e = muc_all[:, :, ci][..., None, None]
                    M1 = mu_e * M1 + G1
                    M2 = mu_e * M2 + G2
                    U1 = G1 + mu_e * M1
                    U2 = G2 + mu_e * M2
                else:
                    U1, U2 = G1, G2
                P1, f1 = _polar_newton_schulz_3(U1, n_steps=self.polar_ns_steps)
                P2, f2 = _polar_newton_schulz_3(U2, n_steps=self.polar_ns_steps)
                s1 = g1_p * (f1 * torch.rsqrt(f1 * f1 + tau * tau))
                s2 = g2_p * (f2 * torch.rsqrt(f2 * f2 + tau * tau))
                W1 = aC * W1 + (1.0 - aC) * W1_0 - s1 * P1
                W2 = aC * W2 + (1.0 - aC) * W2_0 - s2 * P2
            elif self.use_momentum and M1 is not None and M2 is not None and muc_all is not None:
                mu_e = muc_all[:, :, ci][..., None, None]
                M1 = mu_e * M1 - G1
                M2 = mu_e * M2 - G2
                W1 = aC * W1 + (1.0 - aC) * W1_0 + M1
                W2 = aC * W2 + (1.0 - aC) * W2_0 + M2
            else:
                W1 = aC * W1 + (1.0 - aC) * W1_0 - G1
                W2 = aC * W2 + (1.0 - aC) * W2_0 - G2

        cross_all = torch.stack(cross_list, dim=2)
        out = (cross_all + intra_all).reshape(B, H, T_pad, d)[:, :, :T, :].to(dt)
        if self.o_norm is not None:
            out = self.o_norm(out)
        ctx = out.transpose(1, 2).reshape(B, T, D)
        gla_out = self.wo(ctx)
        if return_v:
            return gla_out, conv_delta, v_raw
        return gla_out, conv_delta


class SymTopKAttention(nn.Module):
    """Exact Sparse Top-K Cosine Attention with Role-Split SymInit & Log-Recency (NO RoPE!)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int = 0,
        top_k: int = 16,
        max_rel_dist: int = 8,
        sym_head_frac: float = 0.5,
        res_scale: float = 1.0,
        use_value_residual: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads > 0 else n_heads
        self.n_rep = n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.top_k = int(top_k)
        self.max_rel_dist = int(max_rel_dist)

        s_d = 0.6 / math.sqrt(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, self.kv_dim, bias=False)
        self.wv = nn.Linear(d_model, self.kv_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        for lin in (self.wq, self.wk, self.wv):
            nn.init.uniform_(lin.weight, -s_d, s_d)
        nn.init.uniform_(self.wo.weight, -s_d * res_scale, s_d * res_scale)

        n_sym_kv = max(0, min(self.n_kv_heads, int(round(self.n_kv_heads * sym_head_frac))))
        self.n_sym_heads = n_sym_kv * self.n_rep
        if n_sym_kv > 0:
            with torch.no_grad():
                wk_sym = self.wk.weight[: n_sym_kv * self.head_dim].reshape(n_sym_kv, self.head_dim, d_model)
                wq_sym = wk_sym.repeat_interleave(self.n_rep, dim=0).reshape(self.n_sym_heads * self.head_dim, d_model)
                self.wq.weight[: self.n_sym_heads * self.head_dim].copy_(wq_sym)

        init_scale = 6.0 if d_model >= 256 else 4.0
        self.qk_log_scale = nn.Parameter(torch.full((n_heads,), math.log(init_scale)))
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 2 * max_rel_dist + 1))

        raw_slopes = []
        for h in range(n_heads):
            if h < self.n_sym_heads:
                target_y = 0.12 * (0.30 ** h)
            else:
                target_y = 0.80 * (0.45 ** (h - self.n_sym_heads))
            raw_slopes.append(math.log(math.expm1(max(target_y, 1e-4))))
        self.recency_slope = nn.Parameter(torch.tensor(raw_slopes, dtype=torch.float32))
        self.v_res_logit = nn.Parameter(torch.full((self.n_kv_heads,), -1.0)) if use_value_residual else None

    def forward(self, xn1: torch.Tensor, v0: torch.Tensor | None = None, return_v: bool = False):
        B, T, D = xn1.shape
        H, H_kv, HD = self.n_heads, self.n_kv_heads, self.head_dim

        q = self.wq(xn1).reshape(B, T, H, HD).transpose(1, 2)
        k = self.wk(xn1).reshape(B, T, H_kv, HD).transpose(1, 2)
        v = self.wv(xn1).reshape(B, T, H_kv, HD).transpose(1, 2)
        v_raw = v if return_v else None
        if v0 is not None and self.v_res_logit is not None:
            v0_m = v0.reshape(B, H_kv, self.n_rep, T, HD).mean(dim=2) if v0.shape[1] != H_kv else v0
            lam = torch.sigmoid(self.v_res_logit.float())[None, :, None, None].to(v.dtype)
            v = (1.0 - lam) * v + lam * v0_m.to(v.dtype)

        q = q * torch.rsqrt(torch.sum(q.float() ** 2, dim=-1, keepdim=True) + 1e-8).to(q.dtype)
        k = k * torch.rsqrt(torch.sum(k.float() ** 2, dim=-1, keepdim=True) + 1e-8).to(k.dtype)

        scale_vec = torch.exp(self.qk_log_scale.float().clamp(-2.0, 3.5))
        rec_vec = F.softplus(self.recency_slope.float())

        out = flash_topk_causal_fast(q, k, v, scale_vec, self.rel_bias, rec_vec, top_k=self.top_k)
        ctx = out.transpose(1, 2).reshape(B, T, D)
        zeros = torch.zeros_like(xn1)
        if return_v:
            return self.wo(ctx), zeros, v_raw
        return self.wo(ctx), zeros


# =============================================================================
# Channel Mixers: Butterfly2PadeMoE, FineGrainedSparseMoE, SharedDenseFFN
# =============================================================================


def _rademacher_diag(shape: tuple[int, ...]) -> torch.Tensor:
    u = torch.empty(shape).uniform_(-1.0, 1.0)
    return torch.where(u >= 0.0, 1.0, -1.0) * (0.9 + 0.2 * u.abs())


class Butterfly2PadeMoE(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_experts: int = 16,
        top_k: int = 2,
        n_groups: int = 4,
        diverse_init: bool = True,
        res_scale: float = 1.0,
        moe_balance: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.n_groups = n_groups
        self.group_size = d_model // n_groups
        self.moe_balance = moe_balance

        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.uniform_(self.router.weight, -0.4 / math.sqrt(d_model), 0.4 / math.sqrt(d_model))
        if moe_balance:
            self.register_buffer("routing_bias", torch.zeros(n_experts, dtype=torch.float32))

        self.s1 = nn.Parameter(_rademacher_diag((n_experts, d_model)))
        self.s4 = nn.Parameter(_rademacher_diag((n_experts, d_model)))
        self.s2 = nn.Parameter(_rademacher_diag((n_experts, d_model)))
        self.s5 = nn.Parameter(_rademacher_diag((n_experts, d_model)))
        self.s3 = nn.Parameter(torch.empty(n_experts, d_model).uniform_(-0.35 * res_scale, 0.35 * res_scale))

        rows = [[PADE_ARCHETYPES[e & 3] if diverse_init else PADE_UNIFORM_INIT for _ in range(n_groups)] for e in range(n_experts)]
        self.pade = nn.Parameter(torch.tensor(rows, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        K, G, GS = self.top_k, self.n_groups, self.group_size
        scores = self.router(x)
        sel = scores + self.routing_bias.to(scores.dtype) if self.moe_balance else scores
        _, top_idx = torch.topk(sel, k=K, dim=-1, sorted=False)
        top_idx = top_idx.detach()
        top_w = torch.softmax(torch.gather(scores, -1, top_idx), dim=-1)

        dt = x.dtype
        s1 = self.s1[top_idx].to(dt)
        s4 = self.s4[top_idx].to(dt)
        s2 = self.s2[top_idx].to(dt)
        s5 = self.s5[top_idx].to(dt)
        s3 = self.s3[top_idx].to(dt)
        c = self.pade[top_idx].to(dt)

        u = fwht(s1 * x.unsqueeze(-2))
        z = fwht(s4 * u)
        ag = pade_rational(z.reshape(B, T, K, G, GS), c.unsqueeze(-2))
        p = fwht(s2 * ag.reshape(B, T, K, D))
        yk = s3 * fwht(s5 * p)
        return torch.sum(yk * top_w.unsqueeze(-1), dim=-2)


class FineGrainedSparseMoE(nn.Module):
    """Vectorized Bucketed Batched GEMM Sparse MoE (1:1 keys with MLX FineGrainedSparseMoE)."""

    def __init__(
        self,
        d_model: int,
        n_experts: int = 16,
        top_k: int = 2,
        expert_dim: int = 512,
        shared_dim: int = 512,
        use_pade_glu: bool = True,
        pade_groups: int = 4,
        diverse_pade_init: bool = True,
        moe_balance: bool = True,
        capacity_factor: float = 1.5,
        res_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.expert_dim = expert_dim
        self.shared_dim = shared_dim
        self.use_pade_glu = use_pade_glu
        self.pade_groups = pade_groups
        self.group_size = expert_dim // pade_groups
        self.moe_balance = moe_balance
        self.capacity_factor = capacity_factor
        self.exact_capacity = False

        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.uniform_(self.router.weight, -0.4 / math.sqrt(d_model), 0.4 / math.sqrt(d_model))
        if moe_balance:
            self.register_buffer("routing_bias", torch.zeros(n_experts, dtype=torch.float32))

        s_in = 1.0 / math.sqrt(d_model)
        s_out = (1.0 / math.sqrt(expert_dim * 4.0)) * res_scale
        self.w_gu = nn.Parameter(torch.empty(n_experts, d_model, 2 * expert_dim).uniform_(-s_in, s_in))
        self.w_down = nn.Parameter(torch.empty(n_experts, expert_dim, d_model).uniform_(-s_out, s_out))

        if use_pade_glu:
            rows = [[PADE_ARCHETYPES[e & 3] if diverse_pade_init else PADE_UNIFORM_INIT for _ in range(pade_groups)] for e in range(n_experts)]
            self.pade = nn.Parameter(torch.tensor(rows, dtype=torch.float32))

        if shared_dim > 0:
            self.sh_gu = nn.Linear(d_model, 2 * shared_dim, bias=False)
            self.sh_down = nn.Linear(shared_dim, d_model, bias=False)
            nn.init.uniform_(self.sh_gu.weight, -s_in, s_in)
            nn.init.uniform_(self.sh_down.weight, -(1.0 / math.sqrt(shared_dim * 4.0)) * res_scale, (1.0 / math.sqrt(shared_dim * 4.0)) * res_scale)
            if use_pade_glu:
                self.sh_pade = nn.Parameter(torch.tensor([PADE_UNIFORM_INIT for _ in range(pade_groups)], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        N, E, K, H, dt = B * T, self.n_experts, self.top_k, self.expert_dim, x.dtype
        x_flat = x.reshape(N, D)

        scores = self.router(x_flat)
        sel = scores + self.routing_bias.to(dt) if self.moe_balance else scores
        _, top_idx = torch.topk(sel, k=K, dim=-1, sorted=False)
        top_idx = top_idx.detach()
        top_w = torch.softmax(torch.gather(scores, -1, top_idx), dim=-1)

        # Bucketed Batched Tensor-Core GEMM [E, C, D] @ [E, D, 2H] -> [E, C, H] @ [E, H, D]
        M = N * K
        with torch.no_grad():
            flat_e = top_idx.reshape(M)
            order = torch.argsort(flat_e)
            e_sorted = flat_e[order]
            counts = torch.bincount(e_sorted, minlength=E)
            if self.training and (not self.exact_capacity):
                C = max(16, int(math.ceil((M / E) * self.capacity_factor)))
            elif N <= 32:
                # Each token picks K distinct experts -> max per-expert count <= N (ZERO drop, ZERO GPU->CPU sync!)
                C = max(1, N)
            else:
                # Exact zero-drop capacity during eval/RLVR (100% causal & MLX-exact!)
                C = max(1, int(counts.max().item()))
            starts = torch.cumsum(counts, dim=0) - counts
            local_pos = torch.arange(M, device=x.device) - starts[e_sorted]
            valid = local_pos < C
            dest = torch.where(valid, e_sorted * C + local_pos.clamp(max=C - 1), torch.full_like(local_pos, E * C))
            tok_sorted = order // K
            tok_b = torch.full((E * C + 1,), N, device=x.device, dtype=torch.long)
            tok_b.scatter_(0, dest, tok_sorted)
            tok_ec = tok_b[: E * C]

        w_sorted = top_w.reshape(M)[order]
        w_b = torch.zeros((E * C + 1,), device=x.device, dtype=dt)
        w_b.scatter_add_(0, dest, torch.where(valid, w_sorted, torch.zeros_like(w_sorted)))
        w_ec = w_b[: E * C].reshape(E, C, 1)

        x_pad = torch.cat([x_flat, torch.zeros((1, D), device=x.device, dtype=dt)], dim=0)
        xb = x_pad[tok_ec].reshape(E, C, D)
        gu = torch.bmm(xb, self.w_gu.to(dt))
        gate, up = gu[..., :H], gu[..., H:]
        if self.use_pade_glu:
            G, HS = self.pade_groups, self.group_size
            act = pade_rational(gate.reshape(E, C, G, HS), self.pade.to(dt)[:, None, :, None, :]).reshape(E, C, H)
        else:
            act = F.silu(gate)
        yb = torch.bmm(act * up, self.w_down.to(dt))
        yb_w = (yb * w_ec).reshape(E * C, D)

        out = torch.zeros((N + 1, D), device=x.device, dtype=dt)
        out.index_add_(0, tok_ec, yb_w)
        out = out[:N]

        if self.shared_dim > 0:
            sgu = self.sh_gu(x_flat)
            sg, su = sgu[..., : self.shared_dim], sgu[..., self.shared_dim :]
            if self.use_pade_glu:
                G = self.pade_groups
                s_act = pade_rational(sg.reshape(N, G, self.shared_dim // G), self.sh_pade.to(dt)[None, :, None, :]).reshape(N, self.shared_dim)
            else:
                s_act = F.silu(sg)
            out = out + self.sh_down(s_act * su)

        return out.reshape(B, T, D)


class SharedDenseFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, res_scale: float = 1.0, use_swiglu: bool = False):
        super().__init__()
        self.use_swiglu = use_swiglu
        s1 = 1.0 / math.sqrt(d_model)
        if use_swiglu:
            h_g = max(64, ((int(round(hidden_dim * 2.0 / 3.0)) + 31) // 64) * 64)
            self.w1 = nn.Linear(d_model, h_g, bias=False)
            self.w3 = nn.Linear(d_model, h_g, bias=False)
            self.w2 = nn.Linear(h_g, d_model, bias=False)
            s2 = (1.0 / math.sqrt(h_g * 4)) * res_scale
            nn.init.uniform_(self.w1.weight, -s1, s1)
            nn.init.uniform_(self.w3.weight, -s1, s1)
            nn.init.uniform_(self.w2.weight, -s2, s2)
        else:
            self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
            self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
            s2 = (1.0 / math.sqrt(hidden_dim * 4)) * res_scale
            nn.init.uniform_(self.w1.weight, -s1, s1)
            nn.init.uniform_(self.w2.weight, -s2, s2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_swiglu:
            return self.w2(F.silu(self.w1(x)) * self.w3(x))
        return self.w2(F.silu(self.w1(x)))


# =============================================================================
# Block-Causal Diffusion Head («Горыныч-BD», 1:1 with MLX BlockDiffusionDecoder)
# =============================================================================


class _SinusoidalTimeEmb(nn.Module):
    def __init__(self, d_model: int, n_freqs: int = 64):
        super().__init__()
        self.register_buffer("_freqs", torch.exp(torch.linspace(0.0, math.log(1000.0), n_freqs)), persistent=False)
        self.w1 = nn.Linear(n_freqs * 2, d_model, bias=True)
        self.w2 = nn.Linear(d_model, d_model, bias=True)
        nn.init.uniform_(self.w1.weight, -1.0 / math.sqrt(n_freqs * 2), 1.0 / math.sqrt(n_freqs * 2))
        nn.init.zeros_(self.w1.bias)
        nn.init.uniform_(self.w2.weight, -1.0 / math.sqrt(d_model), 1.0 / math.sqrt(d_model))
        nn.init.zeros_(self.w2.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        ang = t.float().unsqueeze(-1) * self._freqs.unsqueeze(0) * (2.0 * math.pi)
        feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(self.w1.weight.dtype)
        return self.w2(F.silu(self.w1(feat)))


class BlockDiffusionLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, ffn_dim: int | None = None, res_scale: float = 1.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        ffn_h = ffn_dim if ffn_dim is not None else d_model * 2

        self.ada_proj = nn.Linear(d_model, 9 * d_model, bias=True)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)

        s_d = 0.6 / math.sqrt(d_model)
        self.ln1 = RMSNorm(d_model, eps=1e-5)
        self.sq = nn.Linear(d_model, d_model, bias=False)
        self.sk = nn.Linear(d_model, d_model, bias=False)
        self.sv = nn.Linear(d_model, d_model, bias=False)
        self.so = nn.Linear(d_model, d_model, bias=False)

        self.ln2 = RMSNorm(d_model, eps=1e-5)
        self.ln_ctx = RMSNorm(d_model, eps=1e-5)
        self.cq = nn.Linear(d_model, d_model, bias=False)
        self.ck = nn.Linear(d_model, d_model, bias=False)
        self.cv = nn.Linear(d_model, d_model, bias=False)
        self.co = nn.Linear(d_model, d_model, bias=False)

        for lin in (self.sq, self.sk, self.sv, self.cq, self.ck, self.cv):
            nn.init.uniform_(lin.weight, -s_d, s_d)
        nn.init.uniform_(self.so.weight, -s_d * res_scale, s_d * res_scale)
        nn.init.uniform_(self.co.weight, -s_d * res_scale, s_d * res_scale)

        self.ln3 = RMSNorm(d_model, eps=1e-5)
        self.w1 = nn.Linear(d_model, ffn_h, bias=False)
        self.w3 = nn.Linear(d_model, ffn_h, bias=False)
        self.w2 = nn.Linear(ffn_h, d_model, bias=False)
        nn.init.uniform_(self.w1.weight, -1.0 / math.sqrt(d_model), 1.0 / math.sqrt(d_model))
        nn.init.uniform_(self.w3.weight, -1.0 / math.sqrt(d_model), 1.0 / math.sqrt(d_model))
        nn.init.uniform_(self.w2.weight, -(1.0 / math.sqrt(ffn_h * 4)) * res_scale, (1.0 / math.sqrt(ffn_h * 4)) * res_scale)

    def _mha(self, q_in, k_in, v_in, wq, wk, wv, wo):
        N, Lq, D = q_in.shape
        Lk = k_in.shape[1]
        H, HD = self.n_heads, self.head_dim
        q = wq(q_in).reshape(N, Lq, H, HD).transpose(1, 2)
        k = wk(k_in).reshape(N, Lk, H, HD).transpose(1, 2)
        v = wv(v_in).reshape(N, Lk, H, HD).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return wo(out.transpose(1, 2).reshape(N, Lq, D))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        N, _, D = x.shape
        mods = self.ada_proj(F.silu(t_emb)).reshape(N, 1, 9, D)
        sh1, sc1, g1 = mods[:, :, 0], mods[:, :, 1], mods[:, :, 2]
        sh2, sc2, g2 = mods[:, :, 3], mods[:, :, 4], mods[:, :, 5]
        sh3, sc3, g3 = mods[:, :, 6], mods[:, :, 7], mods[:, :, 8]

        h1 = self.ln1(x) * (1.0 + sc1) + sh1
        x = x + (1.0 + g1) * self._mha(h1, h1, h1, self.sq, self.sk, self.sv, self.so)
        h2 = self.ln2(x) * (1.0 + sc2) + sh2
        cn = self.ln_ctx(ctx)
        x = x + (1.0 + g2) * self._mha(h2, cn, cn, self.cq, self.ck, self.cv, self.co)
        h3 = self.ln3(x) * (1.0 + sc3) + sh3
        x = x + (1.0 + g3) * self.w2(F.silu(self.w1(h3)) * self.w3(h3))
        return x


class BlockDiffusionDecoder(nn.Module):
    def __init__(self, d_model: int, block_size: int = 16, n_layers: int = 2, n_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.block_size = block_size
        self.mask_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.04)
        self.pos_emb = nn.Parameter(torch.randn(1, block_size, d_model) * 0.02)
        self.ctx_pos_emb = nn.Parameter(torch.randn(1, block_size, d_model) * 0.02)
        self.bos_ctx = nn.Parameter(torch.randn(1, block_size, d_model) * 0.04)
        self.time_emb = _SinusoidalTimeEmb(d_model)
        res_scale = 1.0 / math.sqrt(2.0 * max(1, n_layers))
        self.layers = nn.ModuleList([BlockDiffusionLayer(d_model, n_heads=n_heads, res_scale=res_scale) for _ in range(n_layers)])
        self.ln_out = RMSNorm(d_model, eps=1e-5)

    def denoise_hidden(self, noisy_emb: torch.Tensor, ctx: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        dt = noisy_emb.dtype
        x = noisy_emb + self.pos_emb.to(dt)
        c = ctx + self.ctx_pos_emb.to(dt)
        t_e = self.time_emb(t).to(dt)
        for layer in self.layers:
            x = layer(x, c, t_e)
        return self.ln_out(x)


class MTPHead(nn.Module):
    """DeepSeek-V3 style stateless Multi-Token Prediction head (1:1 keys with MLX blocks/mtp.py)."""

    def __init__(self, d_model: int, hidden_dim: int | None = None, res_scale: float = 0.5):
        super().__init__()
        h_dim = hidden_dim if hidden_dim is not None else d_model * 2
        self.h_norm = RMSNorm(d_model, eps=1e-5)
        self.e_norm = RMSNorm(d_model, eps=1e-5)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.ln = RMSNorm(d_model, eps=1e-5)
        self.w1 = nn.Linear(d_model, h_dim, bias=False)
        self.w2 = nn.Linear(h_dim, d_model, bias=False)
        nn.init.uniform_(self.proj.weight, -0.7 / math.sqrt(2 * d_model), 0.7 / math.sqrt(2 * d_model))
        nn.init.uniform_(self.w1.weight, -1.0 / math.sqrt(d_model), 1.0 / math.sqrt(d_model))
        s2 = (1.0 / math.sqrt(h_dim * 4.0)) * res_scale
        nn.init.uniform_(self.w2.weight, -s2, s2)

    def forward(self, h_prev: torch.Tensor, tok_emb_next: torch.Tensor) -> torch.Tensor:
        z = self.proj(torch.cat([self.h_norm(h_prev), self.e_norm(tok_emb_next)], dim=-1))
        return z + self.w2(F.silu(self.w1(self.ln(z))))


# =============================================================================
# Unified «Горыныч v8» Block & Language Model
# =============================================================================


class GorynychBlock(nn.Module):
    def __init__(self, cfg: GorynychTorchConfig, layer_idx: int):
        super().__init__()
        res_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
        use_swa = (cfg.swa_every > 0) and (((layer_idx + 1) % cfg.swa_every) == 0)
        has_v_res = cfg.value_residual and (layer_idx > 0)

        self.canon_a = CausalCanonConv1D(cfg.d_model, 4) if (cfg.canon_conv and use_swa) else None
        self.canon_c = CausalCanonConv1D(cfg.d_model, 4) if cfg.canon_conv else None
        self.ln1 = RMSNorm(cfg.d_model, eps=1e-5)

        if use_swa:
            self.memory = SymTopKAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.swa_kv_heads,
                top_k=cfg.sym_topk_k,
                max_rel_dist=cfg.sym_topk_rel_dist,
                sym_head_frac=cfg.sym_topk_sym_frac,
                res_scale=res_scale,
                use_value_residual=has_v_res,
            )
        elif layer_idx in cfg.titans_layers:
            self.memory = TitansMLPMemory(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                hidden_mult=cfg.titans_hidden_mult,
                chunk_size=cfg.titans_chunk_size,
                use_momentum=cfg.titans_momentum,
                gla_pade=cfg.gla_pade,
                signed_keys=cfg.signed_keys,
                multiscale_decay=cfg.multiscale_decay,
                conv_taps=cfg.conv_taps,
                res_scale=res_scale,
                use_value_residual=has_v_res,
                polar_muon=cfg.titans_polar_muon,
                polar_ns_steps=cfg.titans_polar_ns_steps,
            )
        else:
            use_giv = layer_idx in cfg.givens_layers
            ke = 1 if (use_giv and cfg.key_expand > 1) else cfg.key_expand
            self.memory = HouseholderPadeMemory(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                key_expand=ke,
                chunk_size=cfg.chunk_size,
                householder=cfg.householder,
                use_givens_so=use_giv,
                givens_cayley=cfg.givens_cayley,
                gla_pade=cfg.gla_pade,
                signed_keys=cfg.signed_keys,
                multiscale_decay=cfg.multiscale_decay,
                gated_decay=cfg.gated_decay,
                conv_taps=cfg.conv_taps,
                res_scale=res_scale,
                use_value_residual=has_v_res,
                use_fla=cfg.use_fla,
            )

        self.ln2 = RMSNorm(cfg.d_model, eps=1e-5)
        if cfg.sparse_moe:
            self.moe = FineGrainedSparseMoE(
                d_model=cfg.d_model,
                n_experts=cfg.n_experts,
                top_k=cfg.top_k,
                expert_dim=cfg.sparse_expert_dim,
                shared_dim=cfg.sparse_shared_dim,
                use_pade_glu=cfg.sparse_pade_glu,
                pade_groups=cfg.pade_groups,
                diverse_pade_init=cfg.diverse_pade_init,
                moe_balance=cfg.moe_balance,
                res_scale=res_scale,
            )
            self.butterfly = (
                Butterfly2PadeMoE(
                    d_model=cfg.d_model,
                    n_experts=cfg.n_experts,
                    top_k=cfg.top_k,
                    n_groups=cfg.pade_groups,
                    diverse_init=cfg.diverse_pade_init,
                    res_scale=res_scale * 0.5,
                    moe_balance=cfg.moe_balance,
                )
                if cfg.keep_butterfly_moe
                else None
            )
            self.shared_ffn = None
        else:
            self.moe = Butterfly2PadeMoE(
                d_model=cfg.d_model,
                n_experts=cfg.n_experts,
                top_k=cfg.top_k,
                n_groups=cfg.pade_groups,
                diverse_init=cfg.diverse_pade_init,
                res_scale=res_scale,
                moe_balance=cfg.moe_balance,
            )
            self.butterfly = None
            self.shared_ffn = (
                SharedDenseFFN(cfg.d_model, cfg.shared_ffn_dim, res_scale=res_scale, use_swiglu=cfg.use_swiglu)
                if cfg.shared_ffn_dim > 0
                else None
            )

        self.use_mhc = cfg.mhc_streams > 1
        if self.use_mhc:
            self.mhc1 = ManifoldHyperConnection(cfg.d_model, n_streams=cfg.mhc_streams)
            self.mhc2 = ManifoldHyperConnection(cfg.d_model, n_streams=cfg.mhc_streams)

    def forward(self, x: torch.Tensor, v0: torch.Tensor | None = None, return_v: bool = False):
        if self.use_mhc:
            x_in1, g1 = self.mhc1.read(x)
        else:
            x_in1 = x
        xn1 = self.ln1(x_in1)
        if self.canon_a is not None:
            xn1 = self.canon_a(xn1)
        if return_v:
            gla_out, conv_delta, v_raw = self.memory(xn1, v0=v0, return_v=True)
        else:
            gla_out, conv_delta = self.memory(xn1, v0=v0, return_v=False)
            v_raw = None
        mid = self.mhc1.write(x, conv_delta + gla_out, g1) if self.use_mhc else (x + conv_delta + gla_out)

        if self.use_mhc:
            x_in2, g2 = self.mhc2.read(mid)
        else:
            x_in2 = mid
        xm = self.ln2(x_in2)
        if self.canon_c is not None:
            xm = self.canon_c(xm)
        delta = self.moe(xm)
        if self.butterfly is not None:
            delta = delta + self.butterfly(xm)
        if self.shared_ffn is not None:
            delta = delta + self.shared_ffn(xm)
        out = self.mhc2.write(mid, delta, g2) if self.use_mhc else (mid + delta)
        return (out, v_raw) if return_v else out


class GorynychTorch(nn.Module):
    """100% Autonomous «Горыныч v8» in PyTorch + Triton + FLA (1:1 MLX safetensors parity)."""

    def __init__(self, cfg: GorynychTorchConfig):
        super().__init__()
        self.cfg = cfg
        self.use_mhc = cfg.mhc_streams > 1
        self.embed_scale = math.sqrt(cfg.d_model) if cfg.embed_scale else 1.0

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        emb_r = 0.035 if cfg.embed_scale else 0.04
        nn.init.uniform_(self.tok_emb.weight, -emb_r, emb_r)

        self.layers = nn.ModuleList([GorynychBlock(cfg, i) for i in range(cfg.n_layers)])
        self.ln_f = RMSNorm(cfg.d_model, eps=1e-5)
        self.tie_embeddings = cfg.tie_embeddings
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            nn.init.uniform_(self.lm_head.weight, -0.04, 0.04)

        self.mtp = nn.ModuleList(
            [MTPHead(cfg.d_model, hidden_dim=cfg.d_model * 2, res_scale=0.5) for _ in range(cfg.n_mtp_heads)]
        )

        self.block_diff = (
            BlockDiffusionDecoder(
                d_model=cfg.d_model,
                block_size=cfg.diff_block_size,
                n_layers=cfg.diff_layers,
                n_heads=cfg.n_heads,
            )
            if cfg.use_block_diff
            else None
        )

    def compile_hotpaths(self):
        """Compile compute-heavy PyTorch sub-modules into fused Triton kernels (leaves FLA/Flash-TopK clean)."""
        for layer in self.layers:
            if layer.use_mhc:
                layer.mhc1.read = torch.compile(layer.mhc1.read)
                layer.mhc1.write = torch.compile(layer.mhc1.write)
                layer.mhc2.read = torch.compile(layer.mhc2.read)
                layer.mhc2.write = torch.compile(layer.mhc2.write)
            if layer.canon_a is not None:
                layer.canon_a = torch.compile(layer.canon_a)
            if layer.canon_c is not None:
                layer.canon_c = torch.compile(layer.canon_c)
            layer.moe = torch.compile(layer.moe)
            if layer.butterfly is not None:
                layer.butterfly = torch.compile(layer.butterfly)
            if layer.shared_ffn is not None:
                layer.shared_ffn = torch.compile(layer.shared_ffn)
        if self.block_diff is not None:
            self.block_diff = torch.compile(self.block_diff)
        for i in range(len(self.mtp)):
            self.mtp[i] = torch.compile(self.mtp[i])
        return self

    @property
    def lm_weight(self) -> torch.Tensor:
        return self.tok_emb.weight if self.tie_embeddings else self.lm_head.weight

    def forward_hidden_pre_lnf(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        if self.embed_scale != 1.0:
            x = x * self.embed_scale
        if self.use_mhc:
            x = x.unsqueeze(2).expand(-1, -1, self.cfg.mhc_streams, -1).contiguous()

        v0 = None
        use_ckpt = self.cfg.grad_checkpointing and self.training
        for i, layer in enumerate(self.layers):
            if i == 0 and self.cfg.value_residual:
                x, v0 = layer(x, v0=None, return_v=True)
            else:
                if use_ckpt:
                    x = grad_checkpoint(layer, x, v0, False, use_reentrant=False)
                else:
                    x = layer(x, v0=v0, return_v=False)

        if self.use_mhc:
            x = x.mean(dim=2)
        return x

    def forward_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        return self.ln_f(self.forward_hidden_pre_lnf(idx))

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.lm_weight.to(h.dtype))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.project_logits(self.forward_hidden(idx))

    @torch.no_grad()
    def update_moe_biases(self, idx: torch.Tensor, gamma: float = 0.01):
        """DeepSeek-V3 Aux-Loss-Free MoE load balancing bias nudge."""
        x = self.tok_emb(idx)
        if self.embed_scale != 1.0:
            x = x * self.embed_scale
        if self.use_mhc:
            x = x.unsqueeze(2).expand(-1, -1, self.cfg.mhc_streams, -1).contiguous()
        v0 = None
        for i, layer in enumerate(self.layers):
            if self.use_mhc:
                x_in1, g1 = layer.mhc1.read(x)
            else:
                x_in1 = x
            xn1 = layer.ln1(x_in1)
            if layer.canon_a is not None:
                xn1 = layer.canon_a(xn1)
            if i == 0 and self.cfg.value_residual:
                gla_out, conv_delta, v0 = layer.memory(xn1, v0=None, return_v=True)
            else:
                gla_out, conv_delta = layer.memory(xn1, v0=v0, return_v=False)
            mid = layer.mhc1.write(x, conv_delta + gla_out, g1) if self.use_mhc else (x + conv_delta + gla_out)
            x_in2, g2 = layer.mhc2.read(mid) if self.use_mhc else (mid, None)
            xm = layer.ln2(x_in2)
            if layer.canon_c is not None:
                xm = layer.canon_c(xm)
            for mod in (layer.moe, layer.butterfly):
                if mod is not None and getattr(mod, "moe_balance", False):
                    sc = mod.router(xm) + mod.routing_bias.to(xm.dtype)
                    _, tidx = torch.topk(sc, k=mod.top_k, dim=-1, sorted=False)
                    counts = torch.bincount(tidx.reshape(-1), minlength=mod.n_experts).float()
                    avg = counts.mean()
                    mod.routing_bias.add_(gamma * torch.sign(avg - counts))
                    mod.routing_bias.clamp_(-2.0, 2.0)
            delta = layer.moe(xm)
            if layer.butterfly is not None:
                delta = delta + layer.butterfly(xm)
            if layer.shared_ffn is not None:
                delta = delta + layer.shared_ffn(xm)
            x = layer.mhc2.write(mid, delta, g2) if self.use_mhc else (mid + delta)


# =============================================================================
# Chunked Full-Vocab CE + Exact Full-Denominator Top-K Logit KL (ZERO OOM!)
# =============================================================================


def _chunk_loss_core(
    h_chunk: torch.Tensor,              # [N_c, D]
    w_lm: torch.Tensor,                 # [V, D]
    y_chunk: torch.Tensor,              # [N_c] long
    t_idx_chunk: torch.Tensor | None,   # [N_c, K] long
    t_lp_chunk: torch.Tensor | None,    # [N_c, K] float32 (raw logits OR logprobs!)
    w_ce_t: torch.Tensor,               # 0-D fp32 tensor (no torch.compile guard recompile!)
    w_kl_t: torch.Tensor,               # 0-D fp32 tensor
    inv_t: float = 1.0,
) -> torch.Tensor:
    lg = F.linear(h_chunk, w_lm.to(h_chunk.dtype)).float()  # [N_c, V] FP32
    total = w_ce_t * F.cross_entropy(lg, y_chunk, ignore_index=-100)
    if t_idx_chunk is not None and t_lp_chunk is not None:
        lg_t = lg * inv_t if inv_t != 1.0 else lg
        lse_full = torch.logsumexp(lg_t, dim=-1, keepdim=True)  # [N_c, 1]
        s_top = torch.gather(lg_t, dim=-1, index=t_idx_chunk)   # [N_c, K]
        log_q = s_top - lse_full                                # exact log q_s(i | full V)

        t_raw = t_lp_chunk.float()
        t_valid = torch.isfinite(t_raw)
        t_safe = torch.where(t_valid, t_raw, torch.full_like(t_raw, -1e9))
        t_scaled = t_safe * inv_t if inv_t != 1.0 else t_safe
        log_p = t_scaled - torch.logsumexp(t_scaled, dim=-1, keepdim=True)
        p = torch.where(t_valid, torch.exp(log_p), torch.zeros_like(log_p))
        kl_terms = torch.where(t_valid, p * (log_p - log_q), torch.zeros_like(log_p))
        row_ok = t_valid.any(dim=-1).float()
        kl = (torch.sum(kl_terms, dim=-1) * row_ok).sum() / row_ok.sum().clamp(min=1.0) / (inv_t * inv_t)
        total = total + w_kl_t * kl
    return total


def chunked_ce_and_topk_kl_loss(
    h: torch.Tensor,                      # [B, T, D]
    w_lm: torch.Tensor,                   # [V, D]
    targets: torch.Tensor,                # [B, T] long
    teacher_idx: torch.Tensor | None = None,  # [B, T, K] int32/long
    teacher_val: torch.Tensor | None = None,  # [B, T, K] fp16/fp32
    w_ce: float = 1.0,
    w_kl: float = 0.0,
    temperature: float = 1.0,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Memory-efficient exact full-vocab CE + Top-K KL via token chunking + checkpointing."""
    B, T, D = h.shape
    N = B * T
    h_flat = h.reshape(N, D)
    y_flat = targets.reshape(N).long()
    ti_flat = teacher_idx.reshape(N, -1).long() if (teacher_idx is not None and w_kl > 0.0) else None
    tv_flat = teacher_val.reshape(N, -1) if (teacher_val is not None and w_kl > 0.0) else None
    w_ce_t = torch.tensor(float(w_ce), device=h.device, dtype=torch.float32)
    w_kl_t = torch.tensor(float(w_kl), device=h.device, dtype=torch.float32)
    inv_t = 1.0 / float(temperature)

    total = torch.zeros((), device=h.device, dtype=torch.float32)
    core_fn = _chunk_loss_core_compiled if h.is_cuda else _chunk_loss_core
    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        hc = h_flat[s:e]
        yc = y_flat[s:e]
        tic = ti_flat[s:e] if ti_flat is not None else None
        tvc = tv_flat[s:e] if tv_flat is not None else None
        weight = (e - s) / float(N)
        if h.requires_grad:
            c_loss = grad_checkpoint(
                core_fn, hc, w_lm, yc, tic, tvc, w_ce_t, w_kl_t, inv_t, use_reentrant=False
            )
        else:
            c_loss = core_fn(hc, w_lm, yc, tic, tvc, w_ce_t, w_kl_t, inv_t)
        total = total + weight * c_loss
    return total


_chunk_loss_core_compiled = torch.compile(_chunk_loss_core)
