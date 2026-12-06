#!/usr/bin/env python3
"""Showdown 36 (Breakthrough #4): «Мышление по запросу» — Per-Token Adaptive Depth (K = 1..3 -> 8L/12L/16L)!

Trains Inkling-Looped «Горыныч v7» (2P + K*4C + 2D, K_max=3) with PonderNet Per-Token Halting Router
on FineWeb-Edu (fast 600-step benchmark, ~3.5 min on M5 Max) and tests:
  1. Per-exit & Adaptive Perplexity: Always K=1 (8L) vs Adaptive Expected-Exit (K~1.6) vs Always K=3 (16L)!
  2. Real 0-FLOP Early-Exit Wall-Clock Decode Speed (tok/s): Always K=3 vs Adaptive (thresh=0.5)!
  3. Genuine Cognitive Allocation: Pearson correlation between token difficulty (CE_1) and learned
     expected ponder depth E[k_t], PLUS a live visualization of REAL English tokens tagged with [1]/[2]/[3]!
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

from benchmarks.train_iq_v5 import load_or_tokenize_fineweb
from hydra_omega import Gorynych, GorynychConfig, MuonAdamW
from hydra_omega.blocks.adaptive_depth import compute_halting_distribution


def eval_adaptive_metrics(model: Gorynych, va: np.ndarray, enc, seq_len: int = 1024, n_windows: int = 12) -> dict:
    K = model.cfg.n_loops
    ce_k_sum = [0.0] * K
    ce_adapt_sum = 0.0
    ce_hard_sum = 0.0
    k_hard_sum = 0.0
    all_ce1 = []
    all_expk = []
    all_gain = []
    n_toks = 0

    sample_toks = None
    sample_depths = None

    for wi in range(n_windows):
        sq = mx.array(va[wi * seq_len : wi * seq_len + seq_len + 1][None], dtype=mx.int32)
        exits, hps = model.forward_adaptive(sq[:, :-1])
        P, exp_k = compute_halting_distribution(hps)  # P: [1, T, K], exp_k: [1, T]
        ces = [nn.losses.cross_entropy(lg.astype(mx.float32), sq[:, 1:], reduction="none")[0] for lg in exits]
        CE_mat = mx.stack(ces, axis=-1)  # [T, K]
        ce_soft = mx.sum(P[0] * CE_mat, axis=-1)  # [T]

        # Hard early-exit decision (exact match to T=1 generate_adaptive with thresh=0.5!)
        h1 = np.array(hps[0][0])
        h2 = np.array(hps[1][0]) if len(hps) > 1 else np.ones_like(h1)
        hard_k = np.where(h1 >= 0.5, 1, np.where(h2 >= 0.5, 2, 3))
        ce_np = np.array(CE_mat)
        hard_ce = ce_np[np.arange(seq_len), hard_k - 1]

        mx.eval(ce_soft, exp_k)
        for k in range(K):
            ce_k_sum[k] += float(ce_np[:, k].sum())
        ce_adapt_sum += float(mx.sum(ce_soft).item())
        ce_hard_sum += float(hard_ce.sum())
        k_hard_sum += float(hard_k.sum())
        n_toks += seq_len

        all_ce1.append(ce_np[:, 0])
        all_expk.append(np.array(exp_k[0]))
        all_gain.append(ce_np[:, 0] - ce_np[:, -1])  # actual NLL reduction from K=1 -> K=3!

        if wi == 0:
            sample_toks = va[0:64].tolist()
            sample_depths = hard_k[:64].tolist()

    ce1_v = np.concatenate(all_ce1)
    ek_v = np.concatenate(all_expk)
    gain_v = np.concatenate(all_gain)
    corr_ce1 = float(np.corrcoef(ce1_v, ek_v)[0, 1]) if np.std(ek_v) > 1e-6 else 0.0
    corr_gain = float(np.corrcoef(gain_v, ek_v)[0, 1]) if np.std(ek_v) > 1e-6 else 0.0

    return {
        "ppl_by_k": [math.exp(s / n_toks) for s in ce_k_sum],
        "ppl_soft": math.exp(ce_adapt_sum / n_toks),
        "ppl_hard": math.exp(ce_hard_sum / n_toks),
        "mean_k_hard": k_hard_sum / n_toks,
        "mean_k_soft": float(np.mean(ek_v)),
        "std_k_soft": float(np.std(ek_v)),
        "corr_ce1": corr_ce1,
        "corr_gain": corr_gain,
        "sample_toks": sample_toks,
        "sample_depths": sample_depths,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--target-k", type=float, default=1.6)
    ap.add_argument("--budget-w", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()

    tr, va, enc = load_or_tokenize_fineweb(OMEGA_DIR / "checkpoints" / "fineweb_edu")
    V = enc.n_vocab

    mx.random.seed(2026)
    cfg = GorynychConfig.gorynych_v7_looped_45m(vocab_size=V, n_mtp_heads=0)
    cfg.n_loops = 3  # 2P + K*4C + 2D -> 8L (K=1), 12L (K=2), 16L (K=3) per token!
    cfg.adaptive_depth = True
    cfg.adaptive_target_k = args.target_k
    cfg.adaptive_budget_weight = args.budget_w

    model = Gorynych(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    tot_p = sum(v.size for _, v in tree_flatten(model.parameters()))
    ple_p = sum(v.size for _, v in tree_flatten(model.ple.parameters()))
    hr_p = sum(v.size for r in model.halting_routers for _, v in tree_flatten(r.parameters()))
    print("=" * 98, flush=True)
    print(f"  SHOWDOWN 36 (Breakthrough #4) — Per-Token Adaptive Depth (8L/12L/16L, K_target={args.target_k})", flush=True)
    print(f"  Active BB: {(tot_p - ple_p)/1e6:.2f}M | HaltingRouters: {hr_p} floats! | PLE: {ple_p/1e6:.2f}M", flush=True)
    print("=" * 98, flush=True)

    opt = MuonAdamW(model, lr=args.lr, weight_decay=0.01)
    lg_fn = nn.value_and_grad(model, lambda m, s: m.loss_with_adaptive_depth(s[:, :-1], s[:, 1:])[0])
    state = [model.state, opt.state]

    def raw_step(s, lr_arr):
        l, g = lg_fn(model, s)
        opt.update(model, g, lr=lr_arr)
        return l

    step_fn = mx.compile(raw_step, inputs=state, outputs=state)
    n_avail = (len(tr) - 1) // args.seq_len
    rng = np.random.default_rng(2026)
    order = rng.permutation(n_avail)
    warm = max(50, args.steps // 10)

    zlr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        sb = np.stack([tr[i * args.seq_len : i * args.seq_len + args.seq_len + 1] for i in range(args.batch_size)], axis=0)
        mx.eval(step_fn(mx.array(sb, dtype=mx.int32), zlr), state)
    opt._step[0] = mx.array(0.0, dtype=mx.float32)
    mx.synchronize()

    t0 = time.perf_counter()
    ptr = 0
    ema = None
    for st in range(1, args.steps + 1):
        idxs = []
        for _ in range(args.batch_size):
            if ptr >= len(order):
                order = rng.permutation(n_avail)
                ptr = 0
            idxs.append(int(order[ptr]) * args.seq_len)
            ptr += 1
        sb = np.stack([tr[o : o + args.seq_len + 1] for o in idxs], axis=0)
        lr = args.lr * (st / warm) if st < warm else args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, args.steps - warm))))
        s_mx = mx.array(sb, dtype=mx.int32)
        loss = step_fn(s_mx, mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        if st % 16 == 0:
            model.update_moe_biases(s_mx[:1, :-1], gamma=0.01)
        lv = float(loss.item())
        ema = lv if ema is None else (0.95 * ema + 0.05 * lv)
        if st % (args.steps // 4) == 0 or st == args.steps:
            dt = time.perf_counter() - t0
            tok_seen = st * args.batch_size * args.seq_len
            met = eval_adaptive_metrics(model, va, enc, seq_len=args.seq_len, n_windows=4)
            pks = "/".join(f"{p:.1f}" for p in met["ppl_by_k"])
            print(
                f"  step {st:4d}/{args.steps} ({tok_seen/1e6:4.1f}M tok) | ema={ema:.3f} "
                f"| PPL(K1/K2/K3={pks} | Adapt={met['ppl_hard']:.1f}) | K={met['mean_k_hard']:.2f} "
                f"| r(diff,K)={met['corr_ce1']:+.3f} | {tok_seen/dt/1e3:4.1f}k tok/s | {dt:5.1f}s",
                flush=True,
            )

    met = eval_adaptive_metrics(model, va, enc, seq_len=args.seq_len, n_windows=12)
    print("\n  [Per-Token Adaptive Depth Evaluation @ 1K (12 windows)]", flush=True)
    print(f"    Always K=1 (8L):   ppl = {met['ppl_by_k'][0]:6.2f}", flush=True)
    print(f"    Always K=2 (12L):  ppl = {met['ppl_by_k'][1]:6.2f}", flush=True)
    print(f"    Always K=3 (16L):  ppl = {met['ppl_by_k'][2]:6.2f}", flush=True)
    print(f"    Adaptive (soft E): ppl = {met['ppl_soft']:6.2f} (mean K = {met['mean_k_soft']:.2f} +- {met['std_k_soft']:.2f})", flush=True)
    print(f"    Adaptive (hard):   ppl = {met['ppl_hard']:6.2f} (mean K = {met['mean_k_hard']:.2f})", flush=True)
    print(f"    Difficulty Corr:   r(CE_1, E[K]) = {met['corr_ce1']:+.3f} | r(Gain K1->K3, E[K]) = {met['corr_gain']:+.3f}", flush=True)

    # Real 0-FLOP early-exit wall-clock speed: Always K=3 vs Adaptive (thresh=0.5) vs Always K=1!
    prompt = [int(v) for v in va[:64].tolist()]
    # Warmup
    model.generate_adaptive(prompt, max_new_tokens=16, halt_threshold=0.5)
    _, st_k3 = model.generate_adaptive(prompt, max_new_tokens=64, halt_threshold=2.0)   # never halt -> Always K=3 (16L)
    _, st_ad = model.generate_adaptive(prompt, max_new_tokens=64, halt_threshold=0.5)   # Adaptive early-exit!
    _, st_k1 = model.generate_adaptive(prompt, max_new_tokens=64, halt_threshold=-1.0)  # always halt -> Always K=1 (8L)
    print("\n  [Real 0-FLOP Early-Exit Wall-Clock Decode (64 tokens, O(1) RAM, Apple M5 Max)]", flush=True)
    print(f"    Always K=3 (16L):  {st_k3['tok_per_s']:6.1f} tok/s | mean_K={st_k3['mean_depth']:.2f} | exits={st_k3['exit_hist']}", flush=True)
    print(f"    Adaptive (t=0.5):  {st_ad['tok_per_s']:6.1f} tok/s | mean_K={st_ad['mean_depth']:.2f} | exits={st_ad['exit_hist']} ({st_ad['tok_per_s']/max(st_k3['tok_per_s'],1e-6):.2f}x vs K=3!)", flush=True)
    print(f"    Always K=1 (8L):   {st_k1['tok_per_s']:6.1f} tok/s | mean_K={st_k1['mean_depth']:.2f} | exits={st_k1['exit_hist']}", flush=True)

    # Live cognitive trace on real English tokens!
    tagged = " ".join(f"{enc.decode([t]).strip() or repr(enc.decode([t]))}[{d}]" for t, d in zip(met["sample_toks"][:40], met["sample_depths"][:40]))
    print(f"\n  [Live Per-Token Thinking Depth Trace (1=8L, 2=12L, 3=16L)]\n    {tagged}", flush=True)


if __name__ == "__main__":
    main()
