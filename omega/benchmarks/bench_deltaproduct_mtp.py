#!/usr/bin/env python3
"""Showdowns 17 & 18: Controlled FineWeb-Edu A/B Tests on Exact Showdown 12 Baseline (16.4M tok, T=1024, seed=2026):
  - Showdown 17 (DeltaProduct-2):
      * dp2_matched: key_expand=1, n_householder=2 (EXACT same 45.5M active params, 2x smaller S RAM!)
      * dp2_boost:   key_expand=2, n_householder=2 (same S RAM as Gorynych v2, 2x Householder rank!)
  - Showdown 18 (MTP + Lossless Speculative Decoding):
      * mtp2: Gorynych v2 + DeepSeek-V3/Qwen4 2-head Multi-Token Prediction (lambda=0.3) + SpecDecode speed!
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
from eval_iq import eval_needle_haystack, run_full_iq_suite
from hydra_omega import Gorynych, GorynychConfig, MuonAdamW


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
    run_niah: bool,
    mtp_lambda: float = 0.3,
) -> dict:
    mx.random.seed(2026)
    model = Gorynych(cfg)
    model.set_dtype(mx.bfloat16)

    tot_p = sum(v.size for _, v in tree_flatten(model.parameters()))
    ple_p = sum(v.size for _, v in tree_flatten(model.ple.parameters())) if model.ple is not None else 0
    mtp_p = sum(v.size for h in getattr(model, "mtp", []) for _, v in tree_flatten(h.parameters()))
    s_ram = sum(c.S.nbytes for c in model.init_cache(1, dtype=mx.bfloat16) if hasattr(c, "S"))

    print(f"\n{'='*88}", flush=True)
    print(f"  {label}", flush=True)
    print(f"  Active: {(tot_p-ple_p-mtp_p)/1e6:.2f}M | MTP: {mtp_p/1e6:.2f}M | PLE: {ple_p/1e6:.2f}M | DeltaNet S_RAM: {s_ram/1024:.0f} KB", flush=True)
    print(f"{'='*88}", flush=True)

    opt = MuonAdamW(model, lr=peak_lr, weight_decay=0.01)

    has_mtp = getattr(model, "mtp", None) is not None and len(model.mtp) > 0
    if has_mtp:
        def loss_fn(m, seq_full):
            return m.loss_with_mtp(seq_full, mtp_lambda=mtp_lambda)
    else:
        def loss_fn(m, seq_full):
            lg, _ = m(seq_full[:, :-1])
            return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), seq_full[:, 1:]))

    lg_fn = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def raw_step(seq_full, lr_arr):
        l, g = lg_fn(model, seq_full)
        opt.update(model, g, lr=lr_arr)
        return l

    step_fn = mx.compile(raw_step, inputs=state, outputs=state)

    extra_toks = (len(model.mtp) + 1) if has_mtp else 1
    n_avail = (len(tr) - extra_toks) // seq_len
    rng = np.random.default_rng(2026)
    win_order = rng.permutation(n_avail)
    warm = max(50, min(200, steps // 10))

    zlr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        sd = np.stack([tr[i * seq_len : i * seq_len + seq_len + extra_toks] for i in range(batch_size)], axis=0)
        mx.eval(step_fn(mx.array(sd, dtype=mx.int32), zlr), state)
    opt._step[0] = mx.array(0.0, dtype=mx.float32)
    mx.synchronize()

    t0 = time.perf_counter()
    ptr = 0
    ema = None
    log_every = 500
    for st in range(1, steps + 1):
        idxs = []
        for _ in range(batch_size):
            if ptr >= len(win_order):
                win_order = rng.permutation(n_avail)
                ptr = 0
            idxs.append(int(win_order[ptr]) * seq_len)
            ptr += 1
        seqs = np.stack([tr[o : o + seq_len + extra_toks] for o in idxs], axis=0)
        lr = peak_lr * (st / warm) if st < warm else peak_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
        sb = mx.array(seqs, dtype=mx.int32)
        loss = step_fn(sb, mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        if cfg.moe_balance and (st % 16 == 0):
            model.update_moe_biases(sb[:1, :seq_len], gamma=0.01)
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
    print(f"  [Extrapolation] 1K: {math.exp(v1k):.2f} | 2K: {math.exp(v2k):.2f} | 4K: {math.exp(v4k):.2f} | 8K: {math.exp(v8k):.2f} | decode={dec_tps:.1f} tok/s", flush=True)

    iq = run_full_iq_suite(model, enc, limit=iq_limit, label=label) if iq_limit > 0 else {}
    if run_niah:
        eval_needle_haystack(model, enc)

    spec_info = {}
    if has_mtp and hasattr(model, "benchmark_speculative_decode"):
        spec_info = model.benchmark_speculative_decode(va[:512].tolist(), n_tokens=128)
        print(
            f"  [MTP SpecDecode (100% EXACT!)] Greedy={spec_info['base_tps']:.1f} tok/s -> "
            f"MTP-Spec={spec_info['spec_tps']:.1f} tok/s ({spec_info['speedup']:.2f}x!) | "
            f"mean_accept={spec_info['mean_accept']:.2f} tok/step | exact_match={spec_info['exact_match']}",
            flush=True,
        )

    del model, opt
    mx.clear_cache()
    return {
        "tag": tag, "label": label, "active_m": (tot_p - ple_p - mtp_p) / 1e6, "s_kb": s_ram / 1024,
        "train_ktps": train_tps / 1e3, "dec_tps": dec_tps,
        "v1k": v1k, "ppl1k": math.exp(v1k), "ppl2k": math.exp(v2k), "ppl4k": math.exp(v4k), "ppl8k": math.exp(v8k),
        "iq": iq, "spec": spec_info,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--iq-limit", type=int, default=200)
    ap.add_argument("--niah", action="store_true")
    ap.add_argument("--variants", type=str, default="dp2_matched,dp2_boost")
    args = ap.parse_args()

    ckpt_dir = OMEGA_DIR / "checkpoints" / "fineweb_edu"
    tr, va, enc = load_or_tokenize_fineweb(ckpt_dir)
    V = enc.n_vocab
    chosen = [v.strip() for v in args.variants.split(",") if v.strip()]

    results = []
    for v in chosen:
        cfg = GorynychConfig.gorynych_45m(vocab_size=V)
        if v == "dp2_matched":
            cfg.key_expand = 1
            cfg.n_householder = 2
            lbl = "DeltaProduct-2 Matched (DK=64, nh=2: 2x LESS S RAM, same 45.5M params!)"
        elif v == "dp2_boost":
            cfg.key_expand = 2
            cfg.n_householder = 2
            lbl = "DeltaProduct-2+ Boosted (DK=128, nh=2: same S RAM, 2x Householder rank!)"
        elif v == "mtp2":
            cfg.n_mtp_heads = 2
            lbl = "Gorynych v2 + MTP-2 (DeepSeek-V3/Qwen4 2-head Multi-Token Prediction)"
        else:
            raise ValueError(f"Unknown variant: {v}")
        results.append(run_variant(v, lbl, cfg, tr, va, enc, args.steps, args.batch, args.seq_len, args.lr, args.iq_limit, args.niah))

    print("\n" + "=" * 98)
    print("  SUMMARY (vs Showdown 12 Gorynych v2: Val@1K=4.2821 / ppl 72.39, 2K=77.48, 8K=66.04, HS=33.0%)")
    print("=" * 98)
    for r in results:
        hs = r["iq"].get("hellaswag", 0.0)
        ae = r["iq"].get("arc_easy", 0.0)
        ac = r["iq"].get("arc_challenge", 0.0)
        pq = r["iq"].get("piqa", 0.0)
        print(
            f"  {r['tag']:12s} | Act={r['active_m']:4.1f}M S={r['s_kb']:4.0f}KB | {r['train_ktps']:4.1f}k tr / {r['dec_tps']:5.1f} dec "
            f"| Val@1K={r['v1k']:.4f} (ppl {r['ppl1k']:5.2f}) | 2K={r['ppl2k']:5.2f} 8K={r['ppl8k']:5.2f} "
            f"| HS={hs:4.1f}% AE={ae:4.1f}% AC={ac:4.1f}% PIQA={pq:4.1f}%"
        )


if __name__ == "__main__":
    main()
