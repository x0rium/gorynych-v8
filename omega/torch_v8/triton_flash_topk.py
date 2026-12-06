"""Exact O(L)-Memory Triton Flash-TopK Causal GQA Attention (CUDA parity with MLX K15).

Computes exact causal Top-K cosine attention (NO RoPE!):
    score(i, j) = dot(q[i], k[j]) * scale[h] + rel_bias[h, clamp(j - i, -R, R) + R]
                  - (rec_slope[h] * log1p(i - j) if i > j else 0)
    out[i] = sum_{j in TopK(score(i, <= i))} softmax(score(i, j)) * v[j]

Zero [B, H, L, L] score matrix is materialized on CUDA:
  1. Triton Tensor-Core tiled kernel finds exact `top_idx [B, H, L, K]` in O(L) memory.
  2. Exact sparse gather / Triton sparse kernel computes forward & exact O(L*K*D) backward
     for all 6 inputs (Q, K, V, scale, rel_bias, rec_slope).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _flash_topk_indices_kernel(
        Q_ptr,
        K_ptr,
        Scale_ptr,
        Rel_ptr,
        Rec_ptr,
        TopI_ptr,
        L,
        H,
        H_KV,
        stride_qb, stride_qh, stride_ql, stride_qd,
        stride_kb, stride_kh, stride_kl, stride_kd,
        stride_ib, stride_ih, stride_il, stride_ik,
        N_REP: tl.constexpr,
        D_QK: tl.constexpr,
        K_TOP: tl.constexpr,
        R: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Find exact causal Top-K key indices per query in O(L) SRAM without allocating [L, L]."""
        pid_q = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        h_kv = h // N_REP

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        d_offs = tl.arange(0, D_QK)
        q_mask = q_offs < L

        sc = tl.load(Scale_ptr + h).to(tl.float32)
        rec = tl.load(Rec_ptr + h).to(tl.float32)

        q_ptrs = Q_ptr + b * stride_qb + h * stride_qh + q_offs[:, None] * stride_ql + d_offs[None, :] * stride_qd
        q_blk = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32) * sc

        # Running top-K buffers per query: [BLOCK_Q, K_TOP]
        # Kept sorted-on-insert via iterative argmax over each tile (K_TOP <= 16, BLOCK_K = 64 -> super fast!)
        best_v = tl.full((BLOCK_Q, K_TOP), -1e20, dtype=tl.float32)
        best_i = tl.full((BLOCK_Q, K_TOP), -1, dtype=tl.int32)
        k_slots = tl.arange(0, K_TOP)

        max_j = tl.minimum(L, (pid_q + 1) * BLOCK_Q)
        n_tiles = (max_j + BLOCK_K - 1) // BLOCK_K
        rel_h_off = h * (2 * R + 1)

        for kt in range(0, n_tiles):
            k_offs = kt * BLOCK_K + tl.arange(0, BLOCK_K)
            k_mask = k_offs < L
            k_ptrs = K_ptr + b * stride_kb + h_kv * stride_kh + k_offs[:, None] * stride_kl + d_offs[None, :] * stride_kd
            k_blk = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)

            # [BLOCK_Q, BLOCK_K] scores via Tensor Cores (tf32/fp32)
            scores = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")

            diff = k_offs[None, :] - q_offs[:, None]  # kj - qi
            r_idx = tl.minimum(tl.maximum(diff, -R), R) + R
            rb = tl.load(Rel_ptr + rel_h_off + r_idx)
            scores = scores + rb

            dist = tl.maximum(-diff, 0).to(tl.float32)
            scores = tl.where(diff < 0, scores - rec * tl.log(1.0 + dist), scores)

            causal_ok = (k_offs[None, :] <= q_offs[:, None]) & k_mask[None, :] & q_mask[:, None]
            scores = tl.where(causal_ok, scores, -1e20)

            # Merge up to K_TOP best candidates from this tile into running (best_v, best_i)
            # Extract top K_TOP from current tile iteratively (guaranteed exact even if all K_TOP are in one tile!)
            tile_s = scores
            k_range = tl.arange(0, BLOCK_K)
            for _ in range(K_TOP):
                t_max, t_pos = tl.max(tile_s, axis=1, return_indices=True)  # [BLOCK_Q]
                t_key = kt * BLOCK_K + t_pos.to(tl.int32)

                # Find current minimum slot in best_v
                cur_min, min_slot = tl.min(best_v, axis=1, return_indices=True)
                replace = t_max > cur_min
                slot_mask = (k_slots[None, :] == min_slot[:, None]) & replace[:, None]
                best_v = tl.where(slot_mask, t_max[:, None], best_v)
                best_i = tl.where(slot_mask, t_key[:, None], best_i)

                # Mask out extracted element from tile_s
                tile_s = tl.where(k_range[None, :] == t_pos[:, None], -1e20, tile_s)

        i_ptrs = TopI_ptr + b * stride_ib + h * stride_ih + q_offs[:, None] * stride_il + k_slots[None, :] * stride_ik
        tl.store(i_ptrs, best_i, mask=q_mask[:, None])


def _sparse_topk_from_indices(
    q: torch.Tensor,          # [B, H, L, D]
    k: torch.Tensor,          # [B, H_kv, L, D]
    v: torch.Tensor,          # [B, H_kv, L, D]
    scale: torch.Tensor,      # [H]
    rel_bias: torch.Tensor,   # [H, 2R+1]
    rec_slope: torch.Tensor,  # [H]
    top_idx: torch.Tensor,    # [B, H, L, K] int32 (detached, -1 for invalid)
    q_offset: int = 0,
) -> torch.Tensor:
    """Exact O(L*K*D) sparse forward & autograd backward over the K winning keys."""
    B, H, L, D = q.shape
    H_kv = k.shape[1]
    n_rep = H // H_kv
    K = top_idx.shape[-1]
    R = (rel_bias.shape[-1] - 1) // 2

    valid = top_idx >= 0
    safe_idx = top_idx.clamp(min=0).long()  # [B, H, L, K]

    # Expand K, V across GQA groups via view/expand (0-copy!) then gather [B, H, L*K, D]
    if n_rep > 1:
        k_exp = k[:, :, None, :, :].expand(B, H_kv, n_rep, k.shape[2], D).reshape(B, H, k.shape[2], D)
        v_exp = v[:, :, None, :, :].expand(B, H_kv, n_rep, v.shape[2], D).reshape(B, H, v.shape[2], D)
    else:
        k_exp, v_exp = k, v

    flat_idx = safe_idx.reshape(B, H, L * K, 1).expand(B, H, L * K, D)
    k_sel = torch.gather(k_exp, dim=2, index=flat_idx).reshape(B, H, L, K, D)
    v_sel = torch.gather(v_exp, dim=2, index=flat_idx).reshape(B, H, L, K, D)

    # Exact FP32 sparse scores
    dots = torch.sum(q.float().unsqueeze(3) * k_sel.float(), dim=-1)  # [B, H, L, K]
    qi = torch.arange(q_offset, q_offset + L, device=q.device, dtype=torch.long)[None, None, :, None]
    diff = safe_idx - qi  # kj - qi <= 0
    r_idx = diff.clamp(-R, R) + R  # [B, H, L, K]

    # Gather rel_bias[h, r_idx]
    rb = rel_bias.float()[None, :, None, :].expand(B, H, L, -1)
    rb_sel = torch.gather(rb, dim=-1, index=r_idx)

    dist = (-diff).clamp(min=0).float()
    rec_pen = torch.where(diff < 0, rec_slope.float()[None, :, None, None] * torch.log1p(dist), torch.zeros_like(dist))

    scores = dots * scale.float()[None, :, None, None] + rb_sel - rec_pen
    scores = scores.masked_fill(~valid, -1e20)
    w = torch.softmax(scores, dim=-1) * valid.float()  # [B, H, L, K]

    out = torch.sum(w.to(v_sel.dtype).unsqueeze(-1) * v_sel, dim=3)  # [B, H, L, D]
    return out.to(q.dtype)


def flash_topk_causal_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: torch.Tensor,
    rel_bias: torch.Tensor,
    rec_slope: torch.Tensor,
    top_k: int = 16,
    q_offset: int = 0,
) -> torch.Tensor:
    """Exact PyTorch reference (used for CPU parity tests and T=1/short cached decode)."""
    B, H, Lq, D = q.shape
    H_kv, Lk = k.shape[1], k.shape[2]
    n_rep = H // H_kv
    R = (rel_bias.shape[-1] - 1) // 2

    if n_rep > 1:
        k_exp = k[:, :, None, :, :].expand(B, H_kv, n_rep, Lk, D).reshape(B, H, Lk, D)
    else:
        k_exp = k

    with torch.no_grad():
        scores = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * scale.float()[None, :, None, None]
        qi = torch.arange(q_offset, q_offset + Lq, device=q.device, dtype=torch.long)[:, None]
        kj = torch.arange(Lk, device=q.device, dtype=torch.long)[None, :]
        diff = kj - qi
        r_idx = diff.clamp(-R, R) + R
        rb = rel_bias.float()[:, r_idx]  # [H, Lq, Lk]
        dist = (-diff).clamp(min=0).float()
        rec_pen = torch.where(
            diff[None, :, :] < 0,
            rec_slope.float()[:, None, None] * torch.log1p(dist)[None, :, :],
            torch.zeros((1, Lq, Lk), device=q.device, dtype=torch.float32),
        )
        scores = scores + (rb - rec_pen)[None, :, :, :]
        scores = scores.masked_fill((kj > qi)[None, None, :, :], -1e20)

        k_eff = min(top_k, Lk)
        _, top_idx = torch.topk(scores, k=k_eff, dim=-1, sorted=False)
        top_idx = top_idx.to(torch.int32)
        if k_eff < top_k:
            pad = torch.full((B, H, Lq, top_k - k_eff), -1, device=q.device, dtype=torch.int32)
            top_idx = torch.cat([top_idx, pad], dim=-1)
        # Mark out-of-bounds causal slots (-1) for early positions qi < top_k - 1
        qi_b = torch.arange(q_offset, q_offset + Lq, device=q.device, dtype=torch.int32)[None, None, :, None]
        top_idx = torch.where(top_idx <= qi_b, top_idx, torch.tensor(-1, device=q.device, dtype=torch.int32))

    return _sparse_topk_from_indices(q, k, v, scale, rel_bias, rec_slope, top_idx, q_offset=q_offset)


def flash_topk_causal_fast(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: torch.Tensor,
    rel_bias: torch.Tensor,
    rec_slope: torch.Tensor,
    top_k: int = 16,
) -> torch.Tensor:
    """O(L)-memory Triton Flash-TopK on CUDA (L >= 64) with exact sparse O(L*K*D) backward."""
    B, H, L, D = q.shape
    H_kv = k.shape[1]
    n_rep = H // H_kv
    R = (rel_bias.shape[-1] - 1) // 2

    if (
        not HAS_TRITON
        or not q.is_cuda
        or L < 64
        or D not in (16, 32, 64, 128)
        or top_k not in (4, 8, 16)
    ):
        return flash_topk_causal_reference(q, k, v, scale, rel_bias, rec_slope, top_k=top_k, q_offset=0)

    qc = q.contiguous()
    kc = k.contiguous()
    sc = scale.contiguous().float()
    rb = rel_bias.contiguous().float()
    rc = rec_slope.contiguous().float()

    with torch.no_grad():
        top_idx = torch.empty((B, H, L, top_k), device=q.device, dtype=torch.int32)
        BLOCK_Q = 32
        BLOCK_K = 64
        grid = (triton.cdiv(L, BLOCK_Q), B * H)
        _flash_topk_indices_kernel[grid](
            qc, kc, sc, rb, rc, top_idx,
            L, H, H_kv,
            qc.stride(0), qc.stride(1), qc.stride(2), qc.stride(3),
            kc.stride(0), kc.stride(1), kc.stride(2), kc.stride(3),
            top_idx.stride(0), top_idx.stride(1), top_idx.stride(2), top_idx.stride(3),
            N_REP=n_rep,
            D_QK=D,
            K_TOP=top_k,
            R=R,
            BLOCK_Q=BLOCK_Q,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=2,
        )

    return _sparse_topk_from_indices(qc, kc, v.contiguous(), sc, rb, rc, top_idx, q_offset=0)
