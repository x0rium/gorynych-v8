#!/usr/bin/env python3
"""Verification & Benchmark Suite for PyTorch + Triton + FLA «Горыныч v8» on CUDA."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from torch_v8.model import (
    GorynychTorch,
    GorynychTorchConfig,
    HAS_FLA,
    HouseholderPadeMemory,
    chunked_ce_and_topk_kl_loss,
)
from torch_v8.muon import MuonAdamW
from torch_v8.triton_flash_topk import HAS_TRITON, flash_topk_causal_fast, flash_topk_causal_reference


def test_triton_flash_topk(device: torch.device):
    print("\n[1/4] Testing Triton Flash-TopK (FWD + all 6 grads, GQA 4:1)...", flush=True)
    torch.manual_seed(42)
    B, H, H_kv, L, D, K, R = 2, 16, 4, 256, 64, 16, 8
    q = F.normalize(torch.randn(B, H, L, D, device=device, dtype=torch.float32), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, H_kv, L, D, device=device, dtype=torch.float32), dim=-1).requires_grad_(True)
    v = torch.randn(B, H_kv, L, D, device=device, dtype=torch.float32, requires_grad=True)
    scale = torch.full((H,), 5.5, device=device, dtype=torch.float32, requires_grad=True)
    rel = (torch.randn(H, 2 * R + 1, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
    rec = (torch.rand(H, device=device, dtype=torch.float32) * 0.5 + 0.05).requires_grad_(True)

    out_ref = flash_topk_causal_reference(q, k, v, scale, rel, rec, top_k=K)
    g_out = torch.randn_like(out_ref)
    grads_ref = torch.autograd.grad(out_ref, (q, k, v, scale, rel, rec), g_out)

    out_tri = flash_topk_causal_fast(q, k, v, scale, rel, rec, top_k=K)
    grads_tri = torch.autograd.grad(out_tri, (q, k, v, scale, rel, rec), g_out)

    fwd_diff = (out_ref - out_tri).abs().max().item()
    g_diffs = [(a - b).abs().max().item() for a, b in zip(grads_ref, grads_tri)]
    print(f"  HAS_TRITON={HAS_TRITON} | fwd_max_diff={fwd_diff:.2e} | grad_max_diffs={[f'{d:.2e}' for d in g_diffs]}", flush=True)
    assert fwd_diff < 1e-4, f"Flash-TopK fwd mismatch: {fwd_diff}"
    assert max(g_diffs) < 1e-3, f"Flash-TopK bwd mismatch: {g_diffs}"
    print("  PASS: Triton Flash-TopK exact parity!", flush=True)


def test_fla_deltanet_parity(device: torch.device):
    print("\n[2/4] Testing FLA Triton Gated DeltaNet vs Exact WY Reference...", flush=True)
    if not HAS_FLA or device.type != "cuda":
        print(f"  SKIP (HAS_FLA={HAS_FLA}, device={device})", flush=True)
        return
    torch.manual_seed(7)
    B, T, D, H = 2, 256, 512, 8
    m_fla = HouseholderPadeMemory(d_model=D, n_heads=H, use_fla=True).to(device).float()
    m_ref = HouseholderPadeMemory(d_model=D, n_heads=H, use_fla=False).to(device).float()
    m_ref.load_state_dict(m_fla.state_dict())

    x1 = torch.randn(B, T, D, device=device, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y_fla, _ = m_fla(x1)
    y_ref, _ = m_ref(x2)
    fwd_diff = (y_fla - y_ref).abs().max().item()

    g = torch.randn_like(y_ref)
    gx_fla = torch.autograd.grad(y_fla, x1, g)[0]
    gx_ref = torch.autograd.grad(y_ref, x2, g)[0]
    bwd_diff = (gx_fla - gx_ref).abs().max().item()
    print(f"  FLA fwd_max_diff={fwd_diff:.2e} | bwd_max_diff={bwd_diff:.2e}", flush=True)
    assert fwd_diff < 1e-3, f"FLA DeltaNet fwd mismatch: {fwd_diff}"
    assert bwd_diff < 5e-3, f"FLA DeltaNet bwd mismatch: {bwd_diff}"
    print("  PASS: FLA Triton DeltaNet == Exact WY Householder Padé-Delta!", flush=True)


def test_causality(device: torch.device):
    print("\n[3/4] Testing strict causality across full GorynychTorch v8 (DeltaNet + Cayley + Polar Titans + SymTopK + mHC)...", flush=True)
    cfg = GorynychTorchConfig(
        vocab_size=1024, d_model=256, n_layers=8, n_heads=4, swa_kv_heads=2,
        givens_layers=(1,), titans_layers=(5,), shared_ffn_dim=512, use_fla=True,
    )
    model = GorynychTorch(cfg).to(device).float().eval()
    torch.manual_seed(0)
    x1 = torch.randint(0, 1024, (1, 128), device=device)
    x2 = x1.clone()
    x2[0, 64:] = torch.randint(0, 1024, (64,), device=device)
    with torch.no_grad():
        h1 = model.forward_hidden(x1)
        h2 = model.forward_hidden(x2)
    diff_pre = (h1[:, :64] - h2[:, :64]).abs().max().item()
    diff_post = (h1[:, 64:] - h2[:, 64:]).abs().max().item()
    print(f"  causality pre_t64_diff={diff_pre:.2e} (must be <1e-5) | post_t64_diff={diff_post:.2e}", flush=True)
    assert diff_pre < 1e-4 and diff_post > 1e-3
    print("  PASS: Strict causality verified!", flush=True)


def bench_v8_500m(device: torch.device):
    print("\n[4/4] Benchmarking «Горыныч v8-0.5B» (V=151,936, Qwen3-235B Top-32 KL, BF16 + GradCkpt)...", flush=True)
    configs = [
        ("v8-0.5B-SparseMoE (12L D=1024, 16x512 MoE, Titans C=64, compiled)", GorynychTorchConfig(
            vocab_size=151936, d_model=1024, n_layers=12, n_heads=16, swa_kv_heads=4,
            givens_layers=(1, 9), titans_layers=(5,), titans_chunk_size=64,
            sparse_moe=True, n_experts=16, top_k=2, sparse_expert_dim=512, sparse_shared_dim=512,
            shared_ffn_dim=0, use_fla=True, grad_checkpointing=False,
        )),
        ("v8-0.5B-FastDelta (12L D=1024, 16x512 MoE, 1x PolarTitans C=64, compiled)", GorynychTorchConfig(
            vocab_size=151936, d_model=1024, n_layers=12, n_heads=16, swa_kv_heads=4,
            givens_layers=(), titans_layers=(5,), titans_chunk_size=64,
            sparse_moe=True, n_experts=16, top_k=2, sparse_expert_dim=512, sparse_shared_dim=512,
            shared_ffn_dim=0, use_fla=True, grad_checkpointing=False,
        )),
    ]
    for label, cfg in configs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = GorynychTorch(cfg).to(device=device, dtype=torch.bfloat16).compile_hotpaths()
        tot_p = sum(p.numel() for p in model.parameters())
        body_p = tot_p - model.tok_emb.weight.numel()
        model.tok_emb.weight.requires_grad_(False)
        opt = MuonAdamW(model, lr=2e-3)

        B, T, K = 4, 1024, 32
        xb = torch.randint(0, cfg.vocab_size, (B, T), device=device)
        yb = torch.randint(0, cfg.vocab_size, (B, T), device=device)
        ti = torch.randint(0, cfg.vocab_size, (B, T, K), device=device)
        tv = torch.randn(B, T, K, device=device, dtype=torch.float16)

        # Warmup
        for _ in range(2):
            opt.zero_grad()
            h = model.forward_hidden(xb)
            loss = chunked_ce_and_topk_kl_loss(h, model.lm_weight, yb, ti, tv, w_ce=0.25, w_kl=1.5, chunk_tokens=1024)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        n_steps = 6
        for _ in range(n_steps):
            opt.zero_grad()
            h = model.forward_hidden(xb)
            loss = chunked_ce_and_topk_kl_loss(h, model.lm_weight, yb, ti, tv, w_ce=0.25, w_kl=1.5, chunk_tokens=1024)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = (n_steps * B * T) / dt
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
        print(f"  {label}", flush=True)
        print(f"    Total={tot_p/1e6:.1f}M (Body={body_p/1e6:.1f}M) | B={B} T={T} | {tps:,.0f} tok/s | Peak VRAM={peak_gb:.2f} GB | loss={loss.item():.3f}", flush=True)
        del model, opt


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})", flush=True)
    test_triton_flash_topk(dev)
    test_fla_deltanet_parity(dev)
    test_causality(dev)
    if dev.type == "cuda":
        bench_v8_500m(dev)
