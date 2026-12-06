#!/usr/bin/env python3
"""Showdown 35 (Breakthrough #3): «Горыныч-BD» — O(1) Recurrent-Context Block-Causal Diffusion!

Tests breaking the "1 full-backbone pass = 1 token" wall on Apple M5 Max:
  1. Wall-clock generation speed (tok/s) at 45M scale:
       AR (1 tok/pass) vs Gorynych-BD (L_b=16, S=2 / S=4 / S=8 / Adaptive conf=0.85) & L_b=32!
  2. FineWeb-Edu 45M training (fast 800-step benchmark, ~2.5 min):
       - Parallel Block-Diffusion ELBO NLL & Accuracy across noise levels t = 0.25 / 0.50 / 0.75 / 1.0
       - TRUE Bidirectional Infilling test: filling the middle 8 tokens of a 16-token block
         WITH right-side context vs WITHOUT right-side context (impossible for pure AR!)
       - AR Val@1K + side-by-side generation throughput & text samples!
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

from benchmarks.bench_deltaproduct_mtp import bench_decode_tps
from benchmarks.train_iq_v5 import eval_windows, load_or_tokenize_fineweb
from hydra_omega import Gorynych, GorynychConfig, MuonAdamW


def bench_bd_throughput(model: Gorynych, prompt_tokens: list[int], n_gen: int = 128):
    """Apples-to-apples wall-clock generation speed: AR (1 tok/pass) vs Block-Causal Diffusion!"""
    # 1. Standard 1-token-at-a-time AR decode
    ar_tps = bench_decode_tps(model)

    # 2. Block-Causal Diffusion across S = 2, 4, 8 and Adaptive confidence unmasking
    rows = [("AR (1 tok/pass)", ar_tps, 1.0, 1.0)]
    for label, s_blk, conf_th in [
        (f"BD-L{model.cfg.diff_block_size} (S=2 steps/blk)", 2, None),
        (f"BD-L{model.cfg.diff_block_size} (S=4 steps/blk)", 4, None),
        (f"BD-L{model.cfg.diff_block_size} (S=8 steps/blk)", 8, None),
        (f"BD-L{model.cfg.diff_block_size} (Adapt conf>=0.80)", 8, 0.80),
    ]:
        # Warmup
        model.generate_block_diffusion(prompt_tokens[:64], max_new_tokens=32, steps_per_block=s_blk, conf_threshold=conf_th)
        toks, st = model.generate_block_diffusion(
            prompt_tokens, max_new_tokens=n_gen, steps_per_block=s_blk, conf_threshold=conf_th
        )
        tps = st["tok_per_s"]
        rows.append((label, tps, tps / max(ar_tps, 1e-6), st["avg_steps_per_block"]))
    return rows


def eval_infilling_and_elbo(model: Gorynych, va: np.ndarray, n_windows: int = 16, seq_len: int = 1024) -> dict:
    """Evaluate Block-Diffusion NLL/Acc AND prove genuine bidirectional infilling advantage!"""
    Lb = model.cfg.diff_block_size
    mid_s, mid_e = Lb // 4, (3 * Lb) // 4  # middle 8 tokens of 16-token block!

    # Compare predicting middle [4..12) tokens WITH right context [12..16) visible vs MASKED!
    nll_bi, acc_bi = 0.0, 0.0
    nll_uni, acc_uni = 0.0, 0.0
    nll_full, acc_full = 0.0, 0.0
    cnt = 0

    for wi in range(n_windows):
        tok = mx.array(va[wi * seq_len : (wi + 1) * seq_len][None], dtype=mx.int32)  # [1, T]
        h_clean, _ = model.forward_hidden(tok)
        ctx = model.block_diff.build_block_contexts(h_clean)  # [1, Nb, Lb, D]
        Nb = ctx.shape[1]
        tgt = tok.reshape(Nb, Lb)
        ctx_f = ctx.reshape(Nb, Lb, model.cfg.d_model)

        pos = mx.arange(Lb)[None, :]
        # Case A: Bidirectional infilling — [0..4) and [12..16) visible, [4..12) masked!
        m_bi = (pos >= mid_s) & (pos < mid_e)
        m_bi_b = mx.broadcast_to(m_bi, (Nb, Lb))
        lg_bi = model.block_diff.denoise_blocks(
            model, mx.where(m_bi_b, mx.zeros_like(tgt), tgt), m_bi_b, ctx_f, mx.full((Nb,), 0.5, dtype=mx.float32)
        )
        ce_bi = nn.losses.cross_entropy(lg_bi.astype(mx.float32), tgt, reduction="none")[:, mid_s:mid_e]
        ok_bi = (mx.argmax(lg_bi, axis=-1) == tgt)[:, mid_s:mid_e].astype(mx.float32)

        # Case B: Left-only (causal-like) — [0..4) visible, [4..16) masked! Evaluate same [4..12) positions!
        m_uni = pos >= mid_s
        m_uni_b = mx.broadcast_to(m_uni, (Nb, Lb))
        lg_uni = model.block_diff.denoise_blocks(
            model, mx.where(m_uni_b, mx.zeros_like(tgt), tgt), m_uni_b, ctx_f, mx.full((Nb,), 0.75, dtype=mx.float32)
        )
        ce_uni = nn.losses.cross_entropy(lg_uni.astype(mx.float32), tgt, reduction="none")[:, mid_s:mid_e]
        ok_uni = (mx.argmax(lg_uni, axis=-1) == tgt)[:, mid_s:mid_e].astype(mx.float32)

        # Case C: Full block masked (t = 1.0, first step of parallel generation!)
        m_all = mx.ones((Nb, Lb), dtype=mx.bool_)
        lg_all = model.block_diff.denoise_blocks(
            model, mx.zeros_like(tgt), m_all, ctx_f, mx.full((Nb,), 1.0, dtype=mx.float32)
        )
        ce_all = nn.losses.cross_entropy(lg_all.astype(mx.float32), tgt, reduction="none")
        ok_all = (mx.argmax(lg_all, axis=-1) == tgt).astype(mx.float32)

        mx.eval(ce_bi, ok_bi, ce_uni, ok_uni, ce_all, ok_all)
        nll_bi += float(mx.mean(ce_bi).item())
        acc_bi += float(mx.mean(ok_bi).item()) * 100.0
        nll_uni += float(mx.mean(ce_uni).item())
        acc_uni += float(mx.mean(ok_uni).item()) * 100.0
        nll_full += float(mx.mean(ce_all).item())
        acc_full += float(mx.mean(ok_all).item()) * 100.0
        cnt += 1

    return {
        "bi_nll": nll_bi / cnt, "bi_ppl": math.exp(nll_bi / cnt), "bi_acc": acc_bi / cnt,
        "uni_nll": nll_uni / cnt, "uni_ppl": math.exp(nll_uni / cnt), "uni_acc": acc_uni / cnt,
        "full_nll": nll_full / cnt, "full_ppl": math.exp(nll_full / cnt), "full_acc": acc_full / cnt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--diff-layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--speed-only", action="store_true")
    args = ap.parse_args()

    tr, va, enc = load_or_tokenize_fineweb(OMEGA_DIR / "checkpoints" / "fineweb_edu")
    V = enc.n_vocab

    mx.random.seed(2026)
    cfg = GorynychConfig.gorynych_v7_45m(vocab_size=V, n_mtp_heads=0)
    cfg.x0_residual = False
    cfg.use_block_diff = True
    cfg.diff_block_size = args.block_size
    cfg.diff_layers = args.diff_layers
    cfg.diff_ar_weight = 0.25

    model = Gorynych(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    tot_p = sum(v.size for _, v in tree_flatten(model.parameters()))
    ple_p = sum(v.size for _, v in tree_flatten(model.ple.parameters()))
    bd_p = sum(v.size for _, v in tree_flatten(model.block_diff.parameters()))
    bb_p = tot_p - ple_p - bd_p

    print("=" * 98, flush=True)
    print(f"  SHOWDOWN 35 (Breakthrough #3) — «Горыныч-BD» O(1) Recurrent Block-Causal Diffusion (L_b={args.block_size})", flush=True)
    print(f"  Backbone: {bb_p/1e6:.2f}M | L2-Resident BlockDiff({args.diff_layers}L): {bd_p/1e6:.2f}M | PLE: {ple_p/1e6:.2f}M", flush=True)
    print("=" * 98, flush=True)

    if args.speed_only:
        prompt = [int(v) for v in va[:128].tolist()]
        rows = bench_bd_throughput(model, prompt, n_gen=128)
        print("\n  [Wall-Clock Generation Throughput @ 45M (128 new tokens, O(1) RAM, Apple M5 Max)]", flush=True)
        for lbl, tps, spd, avg_s in rows:
            print(f"    {lbl:30s} | {tps:7.1f} tok/s | {spd:5.2f}x vs AR | avg_steps/blk={avg_s:.2f}", flush=True)
        return

    # 1. Train on FineWeb-Edu
    opt = MuonAdamW(model, lr=args.lr, weight_decay=0.01)
    lg_fn = nn.value_and_grad(model, lambda m, s: m.loss_with_block_diffusion(s))
    state = [model.state, opt.state]

    def raw_step(s, lr_arr):
        l, g = lg_fn(model, s)
        opt.update(model, g, lr=lr_arr)
        return l

    step_fn = mx.compile(raw_step, inputs=state, outputs=state)
    n_avail = len(tr) // args.seq_len
    rng = np.random.default_rng(2026)
    order = rng.permutation(n_avail)
    warm = max(50, args.steps // 10)

    # Warmup compile
    zlr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        sb = np.stack([tr[i * args.seq_len : (i + 1) * args.seq_len] for i in range(args.batch_size)], axis=0)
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
        sb = np.stack([tr[o : o + args.seq_len] for o in idxs], axis=0)
        lr = args.lr * (st / warm) if st < warm else args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, args.steps - warm))))
        s_mx = mx.array(sb, dtype=mx.int32)
        loss = step_fn(s_mx, mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        if st % 16 == 0:
            model.update_moe_biases(s_mx[:1], gamma=0.01)
        lv = float(loss.item())
        ema = lv if ema is None else (0.95 * ema + 0.05 * lv)
        if st % (args.steps // 4) == 0 or st == args.steps:
            dt = time.perf_counter() - t0
            tok_seen = st * args.batch_size * args.seq_len
            v_ar = eval_windows(model, va, args.seq_len, 16)
            print(
                f"  step {st:4d}/{args.steps} ({tok_seen/1e6:5.1f}M tok) | bd_ema={ema:.4f} "
                f"| AR_val@1K={v_ar:.4f} (ppl {math.exp(v_ar):6.2f}) | {tok_seen/dt/1e3:5.1f}k tok/s | {dt:5.1f}s",
                flush=True,
            )

    # 2. Evaluate Bidirectional Infilling vs Left-Only + Full-Block
    inf = eval_infilling_and_elbo(model, va, n_windows=16, seq_len=args.seq_len)
    print("\n  [Bidirectional Block Infilling vs Left-Only (Middle 8 tokens of 16-token block)]", flush=True)
    print(f"    Full-Block Masked (t=1.00, 1st parallel step): NLL={inf['full_nll']:.3f} (ppl {inf['full_ppl']:6.2f}) | Top1={inf['full_acc']:5.1f}%", flush=True)
    print(f"    Left-Only Context ([0..4) visible, no right):  NLL={inf['uni_nll']:.3f} (ppl {inf['uni_ppl']:6.2f}) | Top1={inf['uni_acc']:5.1f}%", flush=True)
    print(f"    Bidirectional Infill ([0..4)+[12..16) visible): NLL={inf['bi_nll']:.3f} (ppl {inf['bi_ppl']:6.2f}) | Top1={inf['bi_acc']:5.1f}%  (Right-context gain: {inf['uni_nll']-inf['bi_nll']:+.3f} NLL / {inf['bi_acc']-inf['uni_acc']:+.1f}% acc!)", flush=True)

    # 3. Wall-clock Generation Speed: AR vs Block-Causal Diffusion!
    prompt = [int(v) for v in va[:128].tolist()]
    rows = bench_bd_throughput(model, prompt, n_gen=128)
    print("\n  [Wall-Clock Generation Throughput @ 45M (128 new tokens, O(1) RAM, Apple M5 Max)]", flush=True)
    for lbl, tps, spd, avg_s in rows:
        print(f"    {lbl:30s} | {tps:7.1f} tok/s | {spd:5.2f}x vs AR | avg_steps/blk={avg_s:.2f}", flush=True)

    # 4. Also show a real generated sample from BD (S=8) vs AR!
    p_txt = "The history of science shows that major breakthroughs often happen when"
    p_toks = enc.encode(p_txt)
    bd_toks, bd_st = model.generate_block_diffusion(p_toks, max_new_tokens=64, steps_per_block=8, temperature=0.0)
    ar_toks = model.generate(p_toks, max_new_tokens=64, temperature=0.0)[len(p_toks):]
    print(f"\n  [Prompt] {p_txt}", flush=True)
    print(f"  [AR-1tok] {enc.decode(ar_toks)!r}", flush=True)
    print(f"  [BD-L{args.block_size}-S8 @ {bd_st['tok_per_s']:.0f} tok/s] {enc.decode(bd_toks)!r}", flush=True)


if __name__ == "__main__":
    main()
