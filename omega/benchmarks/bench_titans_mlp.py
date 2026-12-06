#!/usr/bin/env python3
"""Showdown 24: Nonlinear 2-Layer Titans-MLP Fast-Weight Memory vs Linear DeltaNet / DeltaProduct-2!

Two rigorous controlled experiments on Apple M5 Max:
  - Part A (--part a): Overloaded Multi-Query Associative Recall (MQAR, #pairs > DK, 0 Attention!):
      Tests whether a 2-layer nonlinear MLP state (W1, W2) breaks the O(DK) linear-rank saturation ceiling
      at the EXACT SAME O(1) state RAM budget (2,048 floats/head: Titans m=d=32 vs DeltaNet DK=64, DV=32)!
  - Part B (--part b): Real 45M From-Scratch FineWeb-Edu LM (EXACT Showdown 12/17/22/23 Setup):
      16.4M tokens, T=1024, 2000 steps, seed=2026, MuonAdamW, Val@1K/2K/4K/8K, decode tok/s, NIAH & Zero-Shot IQ!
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

from hydra_omega import Gorynych, GorynychConfig, MuonAdamW


# ==============================================================================
# Part A: Overloaded Multi-Query Associative Recall (MQAR, #pairs > DK!)
# ==============================================================================

def sample_mqar_batch(
    rng: np.random.Generator,
    B: int,
    n_pairs: int = 96,
    n_queries: int = 32,
    n_keys: int = 256,
    n_vals: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate Overloaded MQAR batch:
      - Vocab layout: 0 = SEP, 1..n_keys = keys, (n_keys+1)..(n_keys+n_vals) = vals.
      - Sequence: [k_0, v_0, k_1, v_1, ..., k_{P-1}, v_{P-1}, SEP, q_0, a_0, q_1, a_1, ..., q_{Q-1}, a_{Q-1}]
      - Next-token loss mask = 1 ONLY at positions predicting a_j (right after q_j)!
    """
    L = 2 * n_pairs + 1 + 2 * n_queries
    seq = np.zeros((B, L), dtype=np.int32)
    mask = np.zeros((B, L - 1), dtype=np.float32)

    for b in range(B):
        keys = rng.choice(n_keys, size=n_pairs, replace=False) + 1
        vals = rng.integers(0, n_vals, size=n_pairs) + (n_keys + 1)
        seq[b, 0 : 2 * n_pairs : 2] = keys
        seq[b, 1 : 2 * n_pairs : 2] = vals
        seq[b, 2 * n_pairs] = 0  # SEP
        q_idx = rng.choice(n_pairs, size=n_queries, replace=False)
        base = 2 * n_pairs + 1
        seq[b, base : base + 2 * n_queries : 2] = keys[q_idx]
        seq[b, base + 1 : base + 2 * n_queries : 2] = vals[q_idx]
        # Target at position (base + 2*j) in seq[:, 1:] is seq[b, base + 2*j + 1] = a_j!
        mask[b, base : base + 2 * n_queries : 2] = 1.0

    return seq[:, :-1], seq[:, 1:], mask


def eval_mqar(model: Gorynych, n_pairs: int, n_queries: int = 32, n_batches: int = 8, B: int = 32) -> float:
    rng = np.random.default_rng(7777 + n_pairs)
    tot_c, tot_n = 0, 0
    for _ in range(n_batches):
        xb, yb, mb = sample_mqar_batch(rng, B, n_pairs=n_pairs, n_queries=n_queries)
        lg, _ = model(mx.array(xb, dtype=mx.int32))
        preds = np.array(mx.argmax(lg, axis=-1))
        ok = (preds == yb) * (mb > 0.5)
        tot_c += int(ok.sum())
        tot_n += int((mb > 0.5).sum())
    return 100.0 * tot_c / max(1, tot_n)


def state_floats_per_head(model: Gorynych) -> int:
    c0 = model.init_cache(1, dtype=mx.float32)[0]
    if hasattr(c0, "W1"):
        tot = c0.W1.size + c0.W2.size
        if c0.M1 is not None:
            tot += c0.M1.size + c0.M2.size
        return tot // c0.W1.shape[1]
    return c0.S.size // c0.S.shape[1]


def run_part_a(steps: int = 1600, batch_size: int = 64, n_pairs: int = 96, n_queries: int = 32, d_model: int = 128, n_layers: int = 2, lr: float = 3e-3, only: list[str] | None = None):
    vocab_sz = 1 + 256 + 256  # 513
    variants = [
        ("DeltaNet-1x (DK=32)",  dict(key_expand=1, n_householder=1, use_titans_mlp=False)),
        ("DeltaNet-2x (DK=64)",  dict(key_expand=2, n_householder=1, use_titans_mlp=False)),
        ("DeltaProd-2 (DK=64)",  dict(key_expand=2, n_householder=2, use_titans_mlp=False)),
        ("Titans-MLP (m=32)",    dict(key_expand=1, use_titans_mlp=True, titans_hidden_mult=1.0, titans_chunk_size=16, titans_momentum=False)),
        ("Titans-Mom (m=32)",    dict(key_expand=1, use_titans_mlp=True, titans_hidden_mult=1.0, titans_chunk_size=16, titans_momentum=True)),
        ("Polar-Titans (m=32)",  dict(key_expand=1, use_titans_mlp=True, titans_hidden_mult=1.0, titans_chunk_size=16, titans_momentum=True, titans_polar_muon=True, titans_polar_ns_steps=3)),
        ("Titans-2x  (m=64)",    dict(key_expand=1, use_titans_mlp=True, titans_hidden_mult=2.0, titans_chunk_size=16, titans_momentum=True)),
        ("Polar-2x   (m=64)",    dict(key_expand=1, use_titans_mlp=True, titans_hidden_mult=2.0, titans_chunk_size=16, titans_momentum=True, titans_polar_muon=True, titans_polar_ns_steps=3)),
    ]
    if only:
        variants = [v for v in variants if any(tok.lower() in v[0].lower() for tok in only)]

    print(f"\n{'='*100}", flush=True)
    print(f"  SHOWDOWN 24A — Overloaded MQAR ({n_pairs} KV pairs > DK=32/64!, {n_queries} queries, 0 Attention!)", flush=True)
    print(f"  D={d_model}, L={n_layers}, H=4 (d=32), steps={steps}, B={batch_size}, lr={lr}", flush=True)
    print(f"{'='*100}", flush=True)

    rows = []
    for name, vkw in variants:
        mx.random.seed(2026)
        cfg = GorynychConfig(
            vocab_size=vocab_sz, d_model=d_model, n_layers=n_layers, n_heads=4,
            swa_every=0, ple_layer=-1, n_experts=8, top_k=2, shared_ffn_dim=d_model * 2,
            moe_balance=True, gated_decay=True, signed_keys=True, tie_embeddings=True,
            conv_taps=(0, 1, 2, 4),
            **vkw,
        )
        model = Gorynych(cfg)
        mx.eval(model.parameters())
        n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
        sfh = state_floats_per_head(model)
        opt = MuonAdamW(model, lr=lr, weight_decay=0.01)

        def loss_fn(m, xb, yb, mb):
            lg, _ = m(xb)
            ce = nn.losses.cross_entropy(lg.astype(mx.float32), yb, reduction="none")
            return mx.sum(ce * mb) / (mx.sum(mb) + 1e-6)

        lg_fn = nn.value_and_grad(model, loss_fn)
        state = [model.state, opt.state]

        def raw_step(xb, yb, mb, lr_arr):
            l, g = lg_fn(model, xb, yb, mb)
            opt.update(model, g, lr=lr_arr)
            return l

        step_fn = mx.compile(raw_step, inputs=state, outputs=state)
        rng = np.random.default_rng(2026)
        warm = max(80, steps // 10)

        t0 = time.perf_counter()
        ema = None
        for st in range(1, steps + 1):
            xb, yb, mb = sample_mqar_batch(rng, batch_size, n_pairs=n_pairs, n_queries=n_queries)
            cur_lr = lr * (st / warm) if st < warm else lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
            loss = step_fn(mx.array(xb, dtype=mx.int32), mx.array(yb, dtype=mx.int32), mx.array(mb, dtype=mx.float32), mx.array(cur_lr, dtype=mx.float32))
            mx.eval(loss, state)
            lv = float(loss.item())
            ema = lv if ema is None else (0.95 * ema + 0.05 * lv)
            if st % (steps // 4) == 0 or st == steps:
                acc = eval_mqar(model, n_pairs=n_pairs, n_queries=n_queries, n_batches=4, B=32)
                print(f"  [{name:19s}] step {st:4d}/{steps} | loss={ema:.4f} | acc@{n_pairs}p={acc:5.1f}% | {time.perf_counter()-t0:5.1f}s", flush=True)

        dt = time.perf_counter() - t0
        a64 = eval_mqar(model, n_pairs=64, n_queries=32)
        a96 = eval_mqar(model, n_pairs=96, n_queries=32)
        a128 = eval_mqar(model, n_pairs=128, n_queries=32)
        rows.append(dict(name=name, params=n_params, sfh=sfh, dt=dt, ema=ema, a64=a64, a96=a96, a128=a128))
        del model, opt
        mx.clear_cache()

    print(f"\n  SUMMARY — Showdown 24A Overloaded MQAR (trained @ {n_pairs} pairs, 0 Attention!):", flush=True)
    print(f"  {'Variant':20s} | {'Params':>7s} | {'State/H':>8s} | {'Time':>6s} | {'Loss':>6s} | {'64 pairs':>9s} | {'96 pairs':>9s} | {'128 pairs':>9s}", flush=True)
    print(f"  {'-'*94}", flush=True)
    for r in rows:
        print(
            f"  {r['name']:20s} | {r['params']/1e3:6.1f}K | {r['sfh']:6d} f | {r['dt']:5.1f}s | {r['ema']:6.4f} "
            f"| {r['a64']:8.1f}% | {r['a96']:8.1f}% | {r['a128']:8.1f}%",
            flush=True,
        )
    return rows


# ==============================================================================
# Part B: Real 45M FineWeb-Edu LM (EXACT Showdowns 12, 17, 22, 23 Setup)
# ==============================================================================

def run_part_b(steps: int = 2000, batch_size: int = 8, seq_len: int = 1024, lr: float = 2.5e-3, iq_limit: int = 200, variants_str: str = "titans_full"):
    from benchmarks.bench_deltaproduct_mtp import run_variant
    from benchmarks.train_iq_v5 import load_or_tokenize_fineweb

    ckpt_dir = OMEGA_DIR / "checkpoints" / "fineweb_edu"
    tr, va, enc = load_or_tokenize_fineweb(ckpt_dir)
    V = enc.n_vocab
    chosen = [v.strip() for v in variants_str.split(",") if v.strip()]

    results = []
    for v in chosen:
        cfg = GorynychConfig.gorynych_45m(vocab_size=V)
        if v == "titans_full":
            cfg.key_expand = 1
            cfg.use_titans_mlp = True
            cfg.titans_hidden_mult = 1.0
            cfg.titans_chunk_size = 16
            cfg.titans_momentum = True
            lbl = "Titans-MLP Full (6x 2L-MLP m=64 + 2x BSA, C=16, Momentum)"
        elif v == "titans_hybrid":
            cfg.key_expand = 2
            cfg.titans_layers = (1, 5)
            cfg.titans_hidden_mult = 1.0
            cfg.titans_chunk_size = 16
            cfg.titans_momentum = True
            lbl = "Gorynych v5 Titans-Hybrid (4x DeltaNet DK=128 + 2x Titans-MLP [L1,L5] + 2x BSA)"
        elif v == "titans_givens_trinity":
            cfg.key_expand = 2
            cfg.givens_layers = (1,)
            cfg.titans_layers = (5,)
            cfg.titans_hidden_mult = 1.0
            cfg.titans_chunk_size = 16
            cfg.titans_momentum = True
            lbl = "Gorynych Trinity (4x DeltaNet DK=128 + 1x Givens-SO(d) [L1] + 1x Titans-MLP [L5] + 2x BSA)"
        else:
            raise ValueError(f"Unknown Part B variant: {v}")
        results.append(run_variant(v, lbl, cfg, tr, va, enc, steps, batch_size, seq_len, lr, iq_limit, run_niah=True))

    print("\n" + "=" * 102, flush=True)
    print("  SHOWDOWN 24B SUMMARY (Exact Same 16.4M FineWeb-Edu, T=1024, seed=2026)", flush=True)
    print("  Ref: Gorynych v2 (DK=128, nh=1) | Act=45.5M S=1536KB | 49.4k tr / 610 dec | Val@1K=4.2821 (72.39) | 2K=77.48 8K=66.04 | HS=33.0%", flush=True)
    print("=" * 102, flush=True)
    for r in results:
        hs = r["iq"].get("hellaswag", 0.0)
        ae = r["iq"].get("arc_easy", 0.0)
        ac = r["iq"].get("arc_challenge", 0.0)
        pq = r["iq"].get("piqa", 0.0)
        print(
            f"  {r['tag']:22s} | Act={r['active_m']:4.1f}M | {r['train_ktps']:4.1f}k tr / {r['dec_tps']:5.1f} dec "
            f"| Val@1K={r['v1k']:.4f} (ppl {r['ppl1k']:5.2f}) | 2K={r['ppl2k']:5.2f} 8K={r['ppl8k']:5.2f} "
            f"| HS={hs:4.1f}% AE={ae:4.1f}% AC={ac:4.1f}% PIQA={pq:4.1f}%",
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "both"], default="a")
    ap.add_argument("--a-steps", type=int, default=1600)
    ap.add_argument("--a-batch", type=int, default=64)
    ap.add_argument("--a-pairs", type=int, default=96)
    ap.add_argument("--a-queries", type=int, default=32)
    ap.add_argument("--a-d", type=int, default=128)
    ap.add_argument("--a-layers", type=int, default=2)
    ap.add_argument("--a-lr", type=float, default=3e-3)
    ap.add_argument("--a-only", type=str, default="")
    ap.add_argument("--b-steps", type=int, default=2000)
    ap.add_argument("--b-batch", type=int, default=8)
    ap.add_argument("--b-seq-len", type=int, default=1024)
    ap.add_argument("--b-lr", type=float, default=2.5e-3)
    ap.add_argument("--b-iq-limit", type=int, default=200)
    ap.add_argument("--b-variants", type=str, default="titans_full")
    args = ap.parse_args()

    if args.part in ("a", "both"):
        only = [s.strip() for s in args.a_only.split(",") if s.strip()] or None
        run_part_a(args.a_steps, args.a_batch, args.a_pairs, args.a_queries, args.a_d, args.a_layers, args.a_lr, only=only)
    if args.part in ("b", "both"):
        run_part_b(args.b_steps, args.b_batch, args.b_seq_len, args.b_lr, args.b_iq_limit, args.b_variants)


if __name__ == "__main__":
    main()
