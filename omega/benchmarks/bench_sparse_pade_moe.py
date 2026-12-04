#!/usr/bin/env python3
"""Showdown 16: Controlled Active-FLOP-Matched FineWeb-Edu A/B Test:
  - Baseline (Showdown 12): Gorynych v2 (45.5M active: Shared SiLU 1024 + Butterfly-2 Padé MoE) -> Val@1K=4.2821 (ppl 72.39)
  - Variant B: Fine-Grained Sparse SwiGLU MoE (46.4M active / 90.4M total + 33.5M PLE: Shared 256 + 16x SwiGLU 256, Top-2)
  - Variant C: Fine-Grained Sparse Padé-SwiGLU MoE (46.4M active / 90.4M total + 33.5M PLE: Shared 256 + 16x Padé(3,2)-GLU 256, Top-2)

Exact same FineWeb-Edu 16.4M tokens (2000 steps x B=8 x T=1024, seed=2026), exact same Batched MuonAdamW,
exact same DeepSeek-V3 Aux-Loss-Free routing bias balancing, and exact same zero-shot IQ suite!
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

OMEGA_DIR = Path(__file__).resolve().parents[1]
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from benchmarks.train_iq_v5 import eval_windows, load_or_tokenize_fineweb
from eval_iq import run_full_iq_suite
from hydra_omega import Gorynych, GorynychConfig, MuonAdamW


def inspect_sparse_moe(model: Gorynych, sample_tokens: mx.array) -> str:
    """Report expert load balance (alive/tot, entropy) and Padé curve divergence across experts."""
    x = model.tok_emb(sample_tokens)
    alive_tot, exp_tot, ent_sum = 0, 0, 0.0
    pade_stds = []
    for idx, blk in enumerate(model.layers):
        if model.ple is not None and idx == model.ple_layer:
            x, _ = model.ple(x, sample_tokens)
        gla_out, conv_d, _ = blk.memory(blk.ln1(x))
        mid = x + conv_d + gla_out
        xm = blk.ln2(mid)
        moe = blk.moe
        scores = moe.router(xm).astype(mx.float32)
        sel = scores + moe.routing_bias if moe.moe_balance else scores
        top_idx = mx.argpartition(-sel, kth=moe.top_k - 1, axis=-1)[..., : moe.top_k]
        E = moe.n_experts
        oh = mx.equal(top_idx[..., None], mx.arange(E, dtype=top_idx.dtype))
        load = mx.mean(oh.astype(mx.float32), axis=(0, 1, 2))
        mx.eval(load)
        alive = int(mx.sum(load > 0).item())
        p = mx.maximum(load, 1e-12)
        ent = float(-mx.sum(p * mx.log(p)).item()) / math.log(E)
        alive_tot += alive
        exp_tot += E
        ent_sum += ent
        if hasattr(moe, "pade"):
            # Std across experts of Padé coeffs -> measures real functional specialization!
            pade_stds.append(float(mx.mean(mx.std(moe.pade.astype(mx.float32), axis=0)).item()))
        x = mid + moe(xm)
        if blk.butterfly is not None:
            x = x + blk.butterfly(xm)
    ent_avg = ent_sum / len(model.layers)
    s = f"MoE alive={alive_tot}/{exp_tot} ent={ent_avg:.3f}"
    if pade_stds:
        s += f" | Padé expert-std={sum(pade_stds)/len(pade_stds):.4f}"
    return s


def bench_decode_tps(model: Gorynych, n_steps: int = 128) -> float:
    cache = model.init_cache(1, dtype=mx.bfloat16)
    prompt = mx.array([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=mx.int32)
    lg, cache = model(prompt, cache)
    mx.eval(lg)
    nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
    for _ in range(8):
        lg, cache = model(nxt, cache)
        nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        lg, cache = model(nxt, cache)
        nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
    return n_steps / (time.perf_counter() - t0)


def run_variant(
    tag: str,
    label: str,
    cfg: GorynychConfig,
    tr: np.ndarray,
    va: np.ndarray,
    enc,
    steps: int,
    batch_size: int,
    seq_len: int,
    peak_lr: float,
    iq_limit: int,
) -> dict:
    mx.random.seed(2026)
    model = Gorynych(cfg)
    model.set_dtype(mx.bfloat16)

    tot_p = sum(v.size for _, v in tree_flatten(model.parameters()))
    ple_p = sum(v.size for _, v in tree_flatten(model.ple.parameters())) if model.ple is not None else 0
    # Compute active params (counting Top-K out of E routed experts!)
    inactive_p = 0
    if cfg.sparse_moe:
        per_exp = 3 * cfg.d_model * cfg.sparse_expert_dim + (cfg.pade_groups * 6 if cfg.sparse_pade_glu else 0)
        inactive_p = cfg.n_layers * (cfg.n_experts - cfg.top_k) * per_exp
    act_p = tot_p - ple_p - inactive_p

    print(f"\n{'='*86}", flush=True)
    print(f"  {label}", flush=True)
    print(f"  Active: {act_p/1e6:.2f}M | Total (w/o PLE): {(tot_p-ple_p)/1e6:.2f}M | PLE: {ple_p/1e6:.2f}M | Total UMA: {tot_p/1e6:.2f}M", flush=True)
    print(f"{'='*86}", flush=True)

    opt = MuonAdamW(model, lr=peak_lr, weight_decay=0.01)

    def loss_fn(m, x, y):
        lg, _ = m(x)
        return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), y))

    lg_fn = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def raw_step(x, y, lr_arr):
        l, g = lg_fn(model, x, y)
        opt.update(model, g, lr=lr_arr)
        return l

    step_fn = mx.compile(raw_step, inputs=state, outputs=state)

    n_avail = (len(tr) - 1) // seq_len
    rng = np.random.default_rng(2026)
    win_order = rng.permutation(n_avail)
    warm = max(50, min(200, steps // 10))

    # Warmup compile
    zlr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        sd = np.stack([tr[i * seq_len : i * seq_len + seq_len + 1] for i in range(batch_size)], axis=0)
        mx.eval(step_fn(mx.array(sd[:, :-1]), mx.array(sd[:, 1:]), zlr), state)
    opt._step[0] = mx.array(0.0, dtype=mx.float32)
    mx.synchronize()

    t0 = time.perf_counter()
    ptr = 0
    ema = None
    log_every = 250
    last_x = None
    for st in range(1, steps + 1):
        idxs = []
        for _ in range(batch_size):
            if ptr >= len(win_order):
                win_order = rng.permutation(n_avail)
                ptr = 0
            idxs.append(int(win_order[ptr]) * seq_len)
            ptr += 1
        seqs = np.stack([tr[o : o + seq_len + 1] for o in idxs], axis=0)
        lr = peak_lr * (st / warm) if st < warm else peak_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
        xb = mx.array(seqs[:, :-1], dtype=mx.int32)
        yb = mx.array(seqs[:, 1:], dtype=mx.int32)
        last_x = xb
        loss = step_fn(xb, yb, mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        if cfg.moe_balance and (st % 16 == 0):
            model.update_moe_biases(xb[:2], gamma=0.01)
        lv = float(loss.item())
        ema = lv if ema is None else (0.95 * ema + 0.05 * lv)

        if st % log_every == 0 or st == steps:
            mx.synchronize()
            dt = time.perf_counter() - t0
            tok_seen = st * batch_size * seq_len
            tps = tok_seen / dt
            vl = eval_windows(model, va, seq_len, 24)
            print(
                f"  step {st:4d}/{steps} ({tok_seen/1e6:5.1f}M tok) | tr_ema={ema:.4f} "
                f"| val@1K={vl:.4f} (ppl {math.exp(vl):6.2f}) | {tps/1e3:5.1f}k tok/s | {dt:5.1f}s",
                flush=True,
            )

    dt_tot = time.perf_counter() - t0
    train_tps = (steps * batch_size * seq_len) / dt_tot
    v1k = eval_windows(model, va, 1024, 24)
    v2k = eval_windows(model, va, 2048, 12)
    v4k = eval_windows(model, va, 4096, 8)
    v8k = eval_windows(model, va, 8192, 4)
    dec_tps = bench_decode_tps(model)
    diag = inspect_sparse_moe(model, last_x[:2])
    print(f"  [Extrapolation] 1K: {math.exp(v1k):.2f} | 2K: {math.exp(v2k):.2f} | 4K: {math.exp(v4k):.2f} | 8K: {math.exp(v8k):.2f}", flush=True)
    print(f"  [Diagnostics  ] decode={dec_tps:.1f} tok/s | {diag}", flush=True)

    iq = run_full_iq_suite(model, enc, limit=iq_limit, label=label) if iq_limit > 0 else {}
    del model, opt
    mx.clear_cache()
    return {
        "tag": tag, "label": label, "active_m": act_p / 1e6, "total_m": (tot_p - ple_p) / 1e6,
        "train_ktps": train_tps / 1e3, "dec_tps": dec_tps,
        "v1k": v1k, "ppl1k": math.exp(v1k), "ppl2k": math.exp(v2k), "ppl4k": math.exp(v4k), "ppl8k": math.exp(v8k),
        "diag": diag, "iq": iq,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000, help="2000 x 8 x 1024 = 16.4M tokens (exact Showdown 12 match!)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--iq-limit", type=int, default=200)
    ap.add_argument("--variants", type=str, default="swiglu_moe,pade_swiglu_moe", help="base,swiglu_moe,pade_swiglu_moe,hybrid_pade_moe")
    args = ap.parse_args()

    ckpt_dir = OMEGA_DIR / "checkpoints" / "fineweb_edu"
    tr, va, enc = load_or_tokenize_fineweb(ckpt_dir)
    V = enc.n_vocab
    chosen = [v.strip() for v in args.variants.split(",") if v.strip()]

    results = []
    for v in chosen:
        cfg = GorynychConfig.gorynych_45m(vocab_size=V)
        if v == "base":
            lbl = "A: Gorynych v2 Baseline (Shared SiLU 1024 + Butterfly-2 Padé MoE)"
        elif v == "swiglu_moe":
            cfg.sparse_moe = True
            cfg.sparse_expert_dim = 256
            cfg.sparse_shared_dim = 256
            cfg.sparse_pade_glu = False
            cfg.keep_butterfly_moe = False
            lbl = "B: Fine-Grained Sparse SwiGLU MoE (Sh256 + 16x256 Top-2, SiLU)"
        elif v == "pade_swiglu_moe":
            cfg.sparse_moe = True
            cfg.sparse_expert_dim = 256
            cfg.sparse_shared_dim = 256
            cfg.sparse_pade_glu = True
            cfg.keep_butterfly_moe = False
            lbl = "C: Fine-Grained Sparse Padé-SwiGLU MoE (Sh256 + 16x256 Top-2, Padé(3,2)!)"
        elif v == "hybrid_pade_moe":
            cfg.sparse_moe = True
            cfg.sparse_expert_dim = 256
            cfg.sparse_shared_dim = 256
            cfg.sparse_pade_glu = True
            cfg.keep_butterfly_moe = True
            lbl = "D: Hybrid Padé-SwiGLU MoE || Butterfly-2 Padé MoE (TTT-ready!)"
        else:
            raise ValueError(f"Unknown variant: {v}")
        results.append(run_variant(v, lbl, cfg, tr, va, enc, args.steps, args.batch, args.seq_len, args.lr, args.iq_limit))

    print("\n" + "=" * 96)
    print("  SHOWDOWN 16 SUMMARY (vs Showdown 12 Gorynych v2: Val@1K=4.2821 / ppl 72.39, 8K=66.04, HS=33.0%)")
    print("=" * 96)
    for r in results:
        hs = r["iq"].get("hellaswag", 0.0)
        ae = r["iq"].get("arc_easy", 0.0)
        ac = r["iq"].get("arc_challenge", 0.0)
        pq = r["iq"].get("piqa", 0.0)
        print(
            f"  {r['tag']:16s} | Act={r['active_m']:4.1f}M Tot={r['total_m']:4.1f}M | {r['train_ktps']:4.1f}k tr / {r['dec_tps']:5.1f} dec "
            f"| Val@1K={r['v1k']:.4f} (ppl {r['ppl1k']:5.2f}) | 8K={r['ppl8k']:5.2f} "
            f"| HS={hs:4.1f}% AE={ae:4.1f}% AC={ac:4.1f}% PIQA={pq:4.1f}% | {r['diag']}"
        )


if __name__ == "__main__":
    main()
