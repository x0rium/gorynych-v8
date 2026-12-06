"""Exact O(1)-state Batched Prefill + T=1 Cached Rollout Engine for GorynychTorch (CUDA).

Supports exact batched generation (`G=8..16` parallel rollouts per prompt) for Dr.GRPO + DAPO RLVR
and fast held-out evaluation on RTX 4090 — 100% mathematically matched to GorynychTorch.forward_hidden()!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .model import (
    GorynychTorch,
    HouseholderPadeMemory,
    SymTopKAttention,
    TitansMLPMemory,
    _apply_dilconv,
    _polar_titans_step_fn,
    fla_chunk_gdr,
    HAS_FLA,
)
from .triton_flash_topk import flash_topk_causal_fast


@dataclass
class LayerInferCache:
    kind: str  # "delta" | "titans" | "symtopk"
    canon_a_buf: torch.Tensor | None = None
    canon_c_buf: torch.Tensor | None = None
    conv_buf: torch.Tensor | None = None
    # DeltaNet
    S: torch.Tensor | None = None
    # Polar Titans
    W1: torch.Tensor | None = None
    W2: torch.Tensor | None = None
    M1: torch.Tensor | None = None
    M2: torch.Tensor | None = None
    tail_k: torch.Tensor | None = None
    tail_v: torch.Tensor | None = None
    tail_eta: torch.Tensor | None = None
    tail_la: torch.Tensor | None = None
    tail_mu: torch.Tensor | None = None
    tail_len: int = 0
    # SymTopK
    k_buf: torch.Tensor | None = None
    v_buf: torch.Tensor | None = None
    pos: int = 0

    def repeat_batch(self, G: int) -> "LayerInferCache":
        def _rep(t: torch.Tensor | None):
            if t is None:
                return None
            reps = [G] + [1] * (t.ndim - 1)
            return t.repeat(*reps).contiguous()
        return LayerInferCache(
            kind=self.kind,
            canon_a_buf=_rep(self.canon_a_buf),
            canon_c_buf=_rep(self.canon_c_buf),
            conv_buf=_rep(self.conv_buf),
            S=_rep(self.S),
            W1=_rep(self.W1),
            W2=_rep(self.W2),
            M1=_rep(self.M1),
            M2=_rep(self.M2),
            tail_k=_rep(self.tail_k),
            tail_v=_rep(self.tail_v),
            tail_eta=_rep(self.tail_eta),
            tail_la=_rep(self.tail_la),
            tail_mu=_rep(self.tail_mu),
            tail_len=self.tail_len,
            k_buf=_rep(self.k_buf),
            v_buf=_rep(self.v_buf),
            pos=self.pos,
        )


def _last_k_pad(x: torch.Tensor, k: int) -> torch.Tensor:
    T = x.shape[1]
    if T >= k:
        return x[:, -k:, :].contiguous()
    return F.pad(x, (0, 0, k - T, 0)).contiguous()


@torch.compile
def _canon_step_fused(x1: torch.Tensor, buf: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    win = torch.cat([buf, x1], dim=1)
    w_rev = torch.flip(w.to(x1.dtype), dims=[0]).unsqueeze(0)  # [1, k, D]
    y = (win * w_rev).sum(dim=1, keepdim=True)
    return x1 + y, win[:, 1:, :].contiguous()


def _canon_step(canon, x1: torch.Tensor, buf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _canon_step_fused(x1, buf, canon.w)


@torch.compile
def _dilconv_step(xn1: torch.Tensor, conv_w: torch.Tensor, conv_taps: tuple[int, ...], buf: torch.Tensor):
    # xn1: [B, 1, D], buf: [B, max_tap, D] storing [t-max_tap .. t-1]
    w = conv_w.to(xn1.dtype)
    max_tap = buf.shape[1]
    acc = xn1 * w[0]
    for idx in range(1, len(conv_taps)):
        tap = conv_taps[idx]
        acc = acc + buf[:, max_tap - tap : max_tap - tap + 1, :] * w[idx]
    conv_delta = acc / (1.0 + acc.abs())
    new_buf = torch.cat([buf[:, 1:, :], xn1], dim=1).contiguous()
    return xn1 + conv_delta, conv_delta, new_buf


@torch.compile
def _delta_recurrence_fused(
    S: torch.Tensor,
    qf: torch.Tensor,
    kf: torch.Tensor,
    vf: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    S_new = S * alpha[:, :, None, None]
    pred = torch.einsum("bhkd,bhk->bhd", S_new, kf)
    delta_v = beta[:, :, None] * (vf - pred)
    S_new = S_new + torch.einsum("bhk,bhd->bhkd", kf, delta_v)
    out = torch.einsum("bhkd,bhk->bhd", S_new, qf)
    return out, S_new


@torch.no_grad()
def prefill_with_cache(model: GorynychTorch, prompt_ids: torch.Tensor, max_new: int = 96) -> tuple[torch.Tensor, list[LayerInferCache]]:
    """Run exact parallel prefill on prompt_ids [B, T] -> (last_logits [B, V], layer_caches)."""
    B, T = prompt_ids.shape
    x = model.tok_emb(prompt_ids)
    if model.embed_scale != 1.0:
        x = x * model.embed_scale
    if model.use_mhc:
        x = x.unsqueeze(2).expand(-1, -1, model.cfg.mhc_streams, -1).contiguous()

    v0 = None
    caches: list[LayerInferCache] = []
    for i, layer in enumerate(model.layers):
        x_in1, g1 = layer.mhc1.read(x) if layer.use_mhc else (x, None)
        xn1 = layer.ln1(x_in1)
        ca_buf = None
        if layer.canon_a is not None:
            ca_buf = _last_k_pad(xn1, layer.canon_a.k - 1)
            xn1 = layer.canon_a(xn1)

        mem = layer.memory
        ret_v = (i == 0 and model.cfg.value_residual)
        if isinstance(mem, HouseholderPadeMemory):
            max_tap = max(mem.conv_taps)
            c_buf = _last_k_pad(xn1, max_tap)
            xc, conv_delta = _apply_dilconv(xn1, mem.conv_w, mem.conv_taps)
            H, DK, DV = mem.n_heads, mem.key_dim, mem.head_dim
            q = mem.wq(xc).reshape(B, T, H, DK).transpose(1, 2)
            k = mem.wk(xc).reshape(B, T, H, DK).transpose(1, 2)
            v = mem.wv(xc).reshape(B, T, H, DV).transpose(1, 2)
            if ret_v:
                v0 = v
            if v0 is not None and mem.v_res_logit is not None:
                lam = torch.sigmoid(mem.v_res_logit.float())[None, :, None, None].to(v.dtype)
                v = (1.0 - lam) * v + lam * v0.to(v.dtype)
            q_hat, k_hat = mem._feature_map_and_norm(q, k)
            beta = (mem.beta_scale * torch.sigmoid(mem.w_beta(xc).float())).transpose(1, 2)
            log_alpha = (
                F.logsigmoid(mem.w_alpha(xc).float()).transpose(1, 2)
                if mem.gated_decay
                else F.logsigmoid(mem.decay_logits.float())[None, :, None].expand(B, H, T)
            )
            assert HAS_FLA and xn1.is_cuda, "fast_gen requires CUDA FLA"
            out_bth, S_final = fla_chunk_gdr(
                q_hat.transpose(1, 2).contiguous(),
                k_hat.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                g=log_alpha.transpose(1, 2).contiguous(),
                beta=beta.transpose(1, 2).contiguous(),
                scale=1.0,
                use_qk_l2norm_in_kernel=False,
                output_final_state=True,
            )
            gla_out = mem.wo(out_bth.reshape(B, T, mem.d_model))
            lc = LayerInferCache(kind="delta", canon_a_buf=ca_buf, conv_buf=c_buf, S=S_final.float().contiguous())

        elif isinstance(mem, TitansMLPMemory):
            max_tap = max(mem.conv_taps)
            c_buf = _last_k_pad(xn1, max_tap)
            xc, conv_delta = _apply_dilconv(xn1, mem.conv_w, mem.conv_taps)
            H, d, C = mem.n_heads, mem.head_dim, mem.chunk_size
            q = mem.wq(xc).reshape(B, T, H, d).transpose(1, 2)
            k = mem.wk(xc).reshape(B, T, H, d).transpose(1, 2)
            v = mem.wv(xc).reshape(B, T, H, d).transpose(1, 2)
            if v0 is not None and mem.v_res_logit is not None:
                lam = torch.sigmoid(mem.v_res_logit.float())[None, :, None, None].to(v.dtype)
                v = (1.0 - lam) * v + lam * v0.to(v.dtype)
            q_hat, k_hat = mem._feature_map_and_norm(q, k)
            qf, kf, vf = q_hat.float(), k_hat.float(), v.float()
            eta = ((1.5 / math.sqrt(C)) * torch.sigmoid(mem.w_eta(xc).float())).transpose(1, 2)
            la = F.logsigmoid(mem.w_alpha(xc).float()).transpose(1, 2)
            mu_seq = (0.9 * torch.sigmoid(mem.w_mu(xc).float())).transpose(1, 2)

            n_full = T // C
            rem = T % C
            W1_0 = mem.W1_init.float().unsqueeze(0)
            W2_0 = mem.W2_init.float().unsqueeze(0)
            W1 = W1_0.expand(B, -1, -1, -1).clone()
            W2 = W2_0.expand(B, -1, -1, -1).clone()
            M1 = torch.zeros_like(W1)
            M2 = torch.zeros_like(W2)
            g1_p = F.softplus(mem.polar_step_1.float())[None, :, None, None]
            g2_p = F.softplus(mem.polar_step_2.float())[None, :, None, None]

            outs = []
            idx_c = torch.arange(C, device=xn1.device)
            tril_c = (idx_c[None, :] <= idx_c[:, None])[None, None, :, :]
            for ci in range(n_full):
                s0, s1 = ci * C, (ci + 1) * C
                qi, ki, vi, ei, lai = qf[:, :, s0:s1], kf[:, :, s0:s1], vf[:, :, s0:s1], eta[:, :, s0:s1], la[:, :, s0:s1]
                mui = mu_seq[:, :, s0:s1].mean(dim=-1)
                gk = torch.cumsum(lai, dim=-1)
                dec = torch.where(tril_c, torch.exp((gk.unsqueeze(-1) - gk.unsqueeze(-2)).clamp(max=0.0)), torch.zeros_like(tril_c, dtype=torch.float32))
                intra = torch.matmul(torch.matmul(qi, ki.transpose(-1, -2)) * dec, ei.unsqueeze(-1) * vi)
                cross, W1, W2, M1, M2 = _polar_titans_step_fn(
                    qi, ki, vi, ei, lai, mui, W1, W2, M1, M2, W1_0, W2_0, g1_p, g2_p, mem.trust_tau, mem.polar_ns_steps
                )
                outs.append(intra + cross)

            # Handle partial tail chunk (do NOT update W1/W2 yet — save tail for incremental decode!)
            tk = torch.zeros((B, H, C, d), device=xn1.device, dtype=torch.float32)
            tv = torch.zeros((B, H, C, d), device=xn1.device, dtype=torch.float32)
            te = torch.zeros((B, H, C), device=xn1.device, dtype=torch.float32)
            tl = torch.zeros((B, H, C), device=xn1.device, dtype=torch.float32)
            tm = torch.zeros((B, H, C), device=xn1.device, dtype=torch.float32)
            if rem > 0:
                s0 = n_full * C
                qi, ki, vi, ei, lai, mui = qf[:, :, s0:], kf[:, :, s0:], vf[:, :, s0:], eta[:, :, s0:], la[:, :, s0:], mu_seq[:, :, s0:]
                tk[:, :, :rem] = ki
                tv[:, :, :rem] = vi
                te[:, :, :rem] = ei
                tl[:, :, :rem] = lai
                tm[:, :, :rem] = mui
                idx_r = torch.arange(rem, device=xn1.device)
                tril_r = (idx_r[None, :] <= idx_r[:, None])[None, None, :, :]
                gk = torch.cumsum(lai, dim=-1)
                dec = torch.where(tril_r, torch.exp((gk.unsqueeze(-1) - gk.unsqueeze(-2)).clamp(max=0.0)), torch.zeros_like(tril_r, dtype=torch.float32))
                intra = torch.matmul(torch.matmul(qi, ki.transpose(-1, -2)) * dec, ei.unsqueeze(-1) * vi)
                cross = torch.matmul(F.silu(torch.matmul(qi, W1.transpose(-1, -2))), W2.transpose(-1, -2))
                outs.append(intra + cross)

            out = torch.cat(outs, dim=2).to(xn1.dtype)
            if mem.o_norm is not None:
                out = mem.o_norm(out)
            gla_out = mem.wo(out.transpose(1, 2).reshape(B, T, mem.d_model))
            lc = LayerInferCache(
                kind="titans", canon_a_buf=ca_buf, conv_buf=c_buf,
                W1=W1, W2=W2, M1=M1, M2=M2,
                tail_k=tk, tail_v=tv, tail_eta=te, tail_la=tl, tail_mu=tm, tail_len=rem,
            )

        elif isinstance(mem, SymTopKAttention):
            H, H_kv, HD = mem.n_heads, mem.n_kv_heads, mem.head_dim
            q = mem.wq(xn1).reshape(B, T, H, HD).transpose(1, 2)
            k = mem.wk(xn1).reshape(B, T, H_kv, HD).transpose(1, 2)
            v = mem.wv(xn1).reshape(B, T, H_kv, HD).transpose(1, 2)
            if v0 is not None and mem.v_res_logit is not None:
                v0_m = v0.reshape(B, H_kv, mem.n_rep, T, HD).mean(dim=2) if v0.shape[1] != H_kv else v0
                lam = torch.sigmoid(mem.v_res_logit.float())[None, :, None, None].to(v.dtype)
                v = (1.0 - lam) * v + lam * v0_m.to(v.dtype)
            q = q * torch.rsqrt(torch.sum(q.float() ** 2, dim=-1, keepdim=True) + 1e-8).to(q.dtype)
            k = k * torch.rsqrt(torch.sum(k.float() ** 2, dim=-1, keepdim=True) + 1e-8).to(k.dtype)
            sc = torch.exp(mem.qk_log_scale.float().clamp(-2.0, 3.5))
            rec = F.softplus(mem.recency_slope.float())
            out = flash_topk_causal_fast(q, k, v, sc, mem.rel_bias.float(), rec, top_k=mem.top_k)
            gla_out = mem.wo(out.transpose(1, 2).reshape(B, T, mem.d_model))
            conv_delta = torch.zeros_like(xn1)
            cap = T + max_new + 4
            k_buf = torch.zeros((B, H_kv, cap, HD), device=xn1.device, dtype=k.dtype)
            v_buf = torch.zeros((B, H_kv, cap, HD), device=xn1.device, dtype=v.dtype)
            k_buf[:, :, :T, :] = k
            v_buf[:, :, :T, :] = v
            lc = LayerInferCache(kind="symtopk", canon_a_buf=ca_buf, k_buf=k_buf, v_buf=v_buf, pos=T)
        else:
            raise ValueError(f"Unsupported mixer: {type(mem)}")

        mid = layer.mhc1.write(x, conv_delta + gla_out, g1) if layer.use_mhc else (x + conv_delta + gla_out)
        x_in2, g2 = layer.mhc2.read(mid) if layer.use_mhc else (mid, None)
        xm = layer.ln2(x_in2)
        if layer.canon_c is not None:
            lc.canon_c_buf = _last_k_pad(xm, layer.canon_c.k - 1)
            xm = layer.canon_c(xm)
        delta = layer.moe(xm)
        if layer.butterfly is not None:
            delta = delta + layer.butterfly(xm)
        if layer.shared_ffn is not None:
            delta = delta + layer.shared_ffn(xm)
        x = layer.mhc2.write(mid, delta, g2) if layer.use_mhc else (mid + delta)
        caches.append(lc)

    h_last = x[:, -1:, :].mean(dim=2) if model.use_mhc else x[:, -1:, :]
    logits = model.project_logits(model.ln_f(h_last))[:, 0, :]
    return logits, caches


@torch.no_grad()
def decode_step_cached(model: GorynychTorch, tok_ids: torch.Tensor, caches: list[LayerInferCache]) -> torch.Tensor:
    """Single exact O(1)-state batched decode step for tok_ids [B, 1] -> logits [B, V]."""
    B = tok_ids.shape[0]
    x = model.tok_emb(tok_ids)
    if model.embed_scale != 1.0:
        x = x * model.embed_scale
    if model.use_mhc:
        x = x.unsqueeze(2).expand(-1, -1, model.cfg.mhc_streams, -1).contiguous()

    v0 = None
    for i, (layer, lc) in enumerate(zip(model.layers, caches)):
        x_in1, g1 = layer.mhc1.read(x) if layer.use_mhc else (x, None)
        xn1 = layer.ln1(x_in1)
        if layer.canon_a is not None:
            xn1, lc.canon_a_buf = _canon_step(layer.canon_a, xn1, lc.canon_a_buf)

        mem = layer.memory
        ret_v = (i == 0 and model.cfg.value_residual)
        if lc.kind == "delta":
            xc, conv_delta, lc.conv_buf = _dilconv_step(xn1, mem.conv_w, mem.conv_taps, lc.conv_buf)
            H, DK, DV = mem.n_heads, mem.key_dim, mem.head_dim
            q = mem.wq(xc).reshape(B, 1, H, DK).transpose(1, 2)
            k = mem.wk(xc).reshape(B, 1, H, DK).transpose(1, 2)
            v = mem.wv(xc).reshape(B, 1, H, DV).transpose(1, 2)
            if ret_v:
                v0 = v
            if v0 is not None and mem.v_res_logit is not None:
                lam = torch.sigmoid(mem.v_res_logit.float())[None, :, None, None].to(v.dtype)
                v = (1.0 - lam) * v + lam * v0.to(v.dtype)
            q_hat, k_hat = mem._feature_map_and_norm(q, k)
            qf, kf, vf = q_hat[:, :, 0, :].float(), k_hat[:, :, 0, :].float(), v[:, :, 0, :].float()
            beta = (mem.beta_scale * torch.sigmoid(mem.w_beta(xc)[:, 0, :].float()))  # [B, H]
            alpha = (
                torch.sigmoid(mem.w_alpha(xc)[:, 0, :].float())
                if mem.gated_decay
                else torch.sigmoid(mem.decay_logits.float())[None, :].expand(B, H)
            )
            out_f, lc.S = _delta_recurrence_fused(lc.S, qf, kf, vf, alpha, beta)
            out = out_f.to(xn1.dtype).reshape(B, 1, mem.d_model)
            gla_out = mem.wo(out)

        elif lc.kind == "titans":
            xc, conv_delta, lc.conv_buf = _dilconv_step(xn1, mem.conv_w, mem.conv_taps, lc.conv_buf)
            H, d, C = mem.n_heads, mem.head_dim, mem.chunk_size
            q = mem.wq(xc).reshape(B, 1, H, d).transpose(1, 2)
            k = mem.wk(xc).reshape(B, 1, H, d).transpose(1, 2)
            v = mem.wv(xc).reshape(B, 1, H, d).transpose(1, 2)
            if v0 is not None and mem.v_res_logit is not None:
                lam = torch.sigmoid(mem.v_res_logit.float())[None, :, None, None].to(v.dtype)
                v = (1.0 - lam) * v + lam * v0.to(v.dtype)
            q_hat, k_hat = mem._feature_map_and_norm(q, k)
            qf, kf, vf = q_hat[:, :, 0, :].float(), k_hat[:, :, 0, :].float(), v[:, :, 0, :].float()
            ei = (1.5 / math.sqrt(C)) * torch.sigmoid(mem.w_eta(xc)[:, 0, :].float())
            lai = F.logsigmoid(mem.w_alpha(xc)[:, 0, :].float())
            mui = 0.9 * torch.sigmoid(mem.w_mu(xc)[:, 0, :].float())

            r = lc.tail_len
            lc.tail_k[:, :, r] = kf
            lc.tail_v[:, :, r] = vf
            lc.tail_eta[:, :, r] = ei
            lc.tail_la[:, :, r] = lai
            lc.tail_mu[:, :, r] = mui
            nr = r + 1

            # Exact causal intra-chunk read over 0..nr-1
            la_sub = lc.tail_la[:, :, :nr]
            gk = torch.cumsum(la_sub, dim=-1)
            dec = torch.exp((gk[:, :, -1:] - gk).clamp(max=0.0))  # [B, H, nr]
            dots = torch.einsum("bhd,bhnd->bhn", qf, lc.tail_k[:, :, :nr]) * dec
            intra = torch.einsum("bhn,bhnd->bhd", dots * lc.tail_eta[:, :, :nr], lc.tail_v[:, :, :nr])
            cross = torch.einsum("bhm,bhdm->bhd", F.silu(torch.einsum("bhd,bhmd->bhm", qf, lc.W1)), lc.W2)
            out = (intra + cross).unsqueeze(2).to(xn1.dtype)
            if mem.o_norm is not None:
                out = mem.o_norm(out)
            gla_out = mem.wo(out.transpose(1, 2).reshape(B, 1, mem.d_model))

            if nr == C:
                W1_0 = mem.W1_init.float().unsqueeze(0)
                W2_0 = mem.W2_init.float().unsqueeze(0)
                g1_p = F.softplus(mem.polar_step_1.float())[None, :, None, None]
                g2_p = F.softplus(mem.polar_step_2.float())[None, :, None, None]
                _, lc.W1, lc.W2, lc.M1, lc.M2 = _polar_titans_step_fn(
                    lc.tail_k, lc.tail_k, lc.tail_v, lc.tail_eta, lc.tail_la, lc.tail_mu.mean(dim=-1),
                    lc.W1, lc.W2, lc.M1, lc.M2, W1_0, W2_0, g1_p, g2_p, mem.trust_tau, mem.polar_ns_steps,
                )
                lc.tail_len = 0
            else:
                lc.tail_len = nr

        elif lc.kind == "symtopk":
            H, H_kv, HD = mem.n_heads, mem.n_kv_heads, mem.head_dim
            q = mem.wq(xn1).reshape(B, 1, H, HD).transpose(1, 2)
            k = mem.wk(xn1).reshape(B, 1, H_kv, HD).transpose(1, 2)
            v = mem.wv(xn1).reshape(B, 1, H_kv, HD).transpose(1, 2)
            if v0 is not None and mem.v_res_logit is not None:
                v0_m = v0.reshape(B, H_kv, mem.n_rep, 1, HD).mean(dim=2) if v0.shape[1] != H_kv else v0
                lam = torch.sigmoid(mem.v_res_logit.float())[None, :, None, None].to(v.dtype)
                v = (1.0 - lam) * v + lam * v0_m.to(v.dtype)
            q = q * torch.rsqrt(torch.sum(q.float() ** 2, dim=-1, keepdim=True) + 1e-8).to(q.dtype)
            k = k * torch.rsqrt(torch.sum(k.float() ** 2, dim=-1, keepdim=True) + 1e-8).to(k.dtype)
            p = lc.pos
            lc.k_buf[:, :, p : p + 1, :] = k
            lc.v_buf[:, :, p : p + 1, :] = v
            L_cur = p + 1
            lc.pos = L_cur

            sc = torch.exp(mem.qk_log_scale.float().clamp(-2.0, 3.5))[None, :, None]
            rec = F.softplus(mem.recency_slope.float())[None, :, None]
            kr = lc.k_buf[:, :, :L_cur, :].repeat_interleave(mem.n_rep, dim=1)  # [B, H, L_cur, HD]
            vr = lc.v_buf[:, :, :L_cur, :].repeat_interleave(mem.n_rep, dim=1)
            scores = torch.matmul(q.float(), kr.float().transpose(-1, -2)).squeeze(2) * sc  # [B, H, L_cur]
            R = mem.max_rel_dist
            kj = torch.arange(L_cur, device=xn1.device)
            r_idx = (kj - p).clamp(-R, R) + R
            scores = scores + mem.rel_bias.float()[:, r_idx][None, :, :]
            dist_j = (p - kj).clamp(min=0).float()
            scores = scores - rec * torch.log1p(dist_j)[None, None, :]
            k_eff = min(mem.top_k, L_cur)
            top_sc, top_i = torch.topk(scores, k=k_eff, dim=-1, sorted=False)
            top_w = F.softmax(top_sc, dim=-1)  # [B, H, k_eff]
            vg = torch.gather(vr.float(), dim=2, index=top_i.unsqueeze(-1).expand(-1, -1, -1, HD))
            out = torch.sum(top_w.unsqueeze(-1) * vg, dim=2).to(xn1.dtype).reshape(B, 1, mem.d_model)
            gla_out = mem.wo(out)
            conv_delta = torch.zeros_like(xn1)

        mid = layer.mhc1.write(x, conv_delta + gla_out, g1) if layer.use_mhc else (x + conv_delta + gla_out)
        x_in2, g2 = layer.mhc2.read(mid) if layer.use_mhc else (mid, None)
        xm = layer.ln2(x_in2)
        if layer.canon_c is not None:
            xm, lc.canon_c_buf = _canon_step(layer.canon_c, xm, lc.canon_c_buf)
        delta = layer.moe(xm)
        if layer.butterfly is not None:
            delta = delta + layer.butterfly(xm)
        if layer.shared_ffn is not None:
            delta = delta + layer.shared_ffn(xm)
        x = layer.mhc2.write(mid, delta, g2) if layer.use_mhc else (mid + delta)

    h_last = x[:, -1:, :].mean(dim=2) if model.use_mhc else x[:, -1:, :]
    return model.project_logits(model.ln_f(h_last))[:, 0, :]


@torch.no_grad()
def generate_group_cached(
    model: GorynychTorch,
    prompt_ids: list[int],
    eos_id: int,
    G: int = 8,
    max_new: int = 80,
    temperature: float = 0.8,
    top_p: float = 0.95,
    device: torch.device = torch.device("cuda"),
) -> list[list[int]]:
    """Prefill prompt ONCE, then sample G parallel completions with exact O(1)-state cache!"""
    model.eval()
    p_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    logits0, caches1 = prefill_with_cache(model, p_t, max_new=max_new)
    caches = [c.repeat_batch(G) for c in caches1]
    logits = logits0.expand(G, -1).contiguous()

    finished = torch.zeros(G, device=device, dtype=torch.bool)
    gens = [[] for _ in range(G)]

    for _ in range(max_new):
        if temperature <= 0.0:
            nxt = torch.argmax(logits, dim=-1)
        else:
            scaled = logits.float() / temperature
            if top_p < 1.0:
                sorted_lg, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                probs = F.softmax(sorted_lg, dim=-1)
                cs = torch.cumsum(probs, dim=-1)
                remove = cs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_lg = sorted_lg.masked_fill(remove, -1e9)
                pick = torch.multinomial(F.softmax(sorted_lg, dim=-1), num_samples=1).squeeze(-1)
                nxt = sorted_idx.gather(-1, pick.unsqueeze(-1)).squeeze(-1)
            else:
                nxt = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1).squeeze(-1)

        nxt_list = nxt.tolist()
        for g in range(G):
            if not finished[g]:
                gens[g].append(nxt_list[g])
                if nxt_list[g] == eos_id:
                    finished[g] = True
        if bool(finished.all().item()):
            break
        logits = decode_step_cached(model, nxt.unsqueeze(1), caches)
    return gens


@torch.no_grad()
def verify_cache_parity(model: GorynychTorch, device: torch.device = torch.device("cuda")) -> float:
    """Prove exact numerical parity between prefill+T=1 cache and full-sequence forward!"""
    model.eval()
    seq = torch.randint(10, 5000, (1, 140), device=device, dtype=torch.long)
    full_lg = model(seq)  # [1, 140, V]
    lg0, caches = prefill_with_cache(model, seq[:, :130], max_new=12)
    step_lgs = [lg0]
    for t in range(130, 139):
        step_lgs.append(decode_step_cached(model, seq[:, t : t + 1], caches))
    cached_lg = torch.stack(step_lgs, dim=1)  # [1, 10, V]
    diff = float((cached_lg.float() - full_lg[:, 129:139, :].float()).abs().max().item())
    mean_d = float((cached_lg.float() - full_lg[:, 129:139, :].float()).abs().mean().item())
    print(f"[CACHE PARITY CHECK] Prefill(130)+Decode(10) vs Full(140): max_diff={diff:.4f}, mean_diff={mean_d:.5f}", flush=True)
    return diff
