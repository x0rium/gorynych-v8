#!/usr/bin/env python3
"""Showdown 22: From-Scratch Cartan-Dieudonne Givens SO(d) vs DeltaNet vs DeltaProduct-2!

Two rigorous controlled experiments on Apple M5 Max (exact same seed, data, optimizer, parameter budget):
  - Part A (--part a): Pure Algorithmic State-Tracking Stress Test (0 Attention layers, pure O(1) recurrent memory):
      1. S_5 Non-Solvable Permutation Group Composition (NC^1-complete, Barrington's Theorem; 120 states):
         Train on L=32 -> evaluate ID (L=32) + Zero-Shot Length Extrapolation (L=64, L=128)!
      2. 4-Register Mod-8 StateTrack (ADD / SWAP / NEG ops; train L=32 -> eval L=32, 64, 128)!
      Compares: DeltaNet-Pos (beta in (0,1)), DeltaNet-HH1 (nh=1), DeltaProduct-2 (nh=2), Givens-SO(d)!
  - Part B (--part b): Real 45.4M From-Scratch Language Modeling on FineWeb-Edu
      EXACT Showdowns 12 & 17 setup (D=512, 8L, 16.4M tokens, T=1024, 2000 steps, seed=2026, MuonAdamW):
      Compares Givens-SO(d) Matched (DK=64, 45.4M active, 768 KB S RAM) & Boosted (DK=128) against
      recorded Gorynych v2 (nh=1) and DeltaProduct-2 (nh=2) on Val@1K/2K/4K/8K, decode tok/s, NIAH, and Zero-Shot IQ!
"""

from __future__ import annotations

import argparse
import itertools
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
# Part A: Pure Algorithmic State-Tracking (S_5 Group + Multi-Register StateTrack)
# ==============================================================================

def build_sn_tables(n: int = 5):
    """Build exact Cayley multiplication table for the symmetric group S_n (n! elements)."""
    perms = list(itertools.permutations(range(n)))
    p2i = {p: i for i, p in enumerate(perms)}
    N = len(perms)
    mul = np.zeros((N, N), dtype=np.int32)
    for i, a in enumerate(perms):
        for j, b in enumerate(perms):
            comp = tuple(a[b[k]] for k in range(n))
            mul[i, j] = p2i[comp]
    return mul, N


def sample_s5_batch(rng: np.random.Generator, mul: np.ndarray, B: int, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate batch of S_5 sequences: input g_0..g_{L-1}, target s_t = g_t o ... o g_0."""
    N = mul.shape[0]
    x = rng.integers(0, N, size=(B, L), dtype=np.int32)
    y = np.empty((B, L), dtype=np.int32)
    cur = x[:, 0].copy()
    y[:, 0] = cur
    for t in range(1, L):
        cur = mul[x[:, t], cur]
        y[:, t] = cur
    return x, y


def sample_reg_batch(rng: np.random.Generator, B: int, L: int, n_reg: int = 4, mod: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """4-register Mod-8 StateTrack: ops = INC(r), DEC(r), ADD2(r), NEG(r), SWAP(r1,r2) -> predict sum_r (reg[r] * 8^r)?
    Better: predict active register or (reg0, reg1, reg2, reg3) via single-token state tracking:
    Specifically, 2 registers mod 8 = 64 joint states, updated by 14 ops:
      0..3: INC(0), DEC(0), NEG(0), ADD2(0)
      4..7: INC(1), DEC(1), NEG(1), ADD2(1)
      8:    SWAP(0, 1)
      9:    R0 <- (R0 + R1) mod 8
      10:   R1 <- (R1 + R0) mod 8
      11:   R0 <- (R0 - R1) mod 8
      12:   R1 <- (R1 - R0) mod 8
      13:   NOOP
    Non-abelian affine group on (Z_8)^2 (64 states, mixes swap, shear, negation, modular wrap!).
    """
    n_ops = 14
    x = rng.integers(0, n_ops, size=(B, L), dtype=np.int32)
    y = np.empty((B, L), dtype=np.int32)
    r0 = np.zeros(B, dtype=np.int32)
    r1 = np.zeros(B, dtype=np.int32)
    for t in range(L):
        op = x[:, t]
        # Vectorized state transitions
        r0_n = r0.copy()
        r1_n = r1.copy()
        m = op == 0; r0_n[m] = (r0[m] + 1) % mod
        m = op == 1; r0_n[m] = (r0[m] - 1) % mod
        m = op == 2; r0_n[m] = (-r0[m]) % mod
        m = op == 3; r0_n[m] = (r0[m] + 2) % mod
        m = op == 4; r1_n[m] = (r1[m] + 1) % mod
        m = op == 5; r1_n[m] = (r1[m] - 1) % mod
        m = op == 6; r1_n[m] = (-r1[m]) % mod
        m = op == 7; r1_n[m] = (r1[m] + 2) % mod
        m = op == 8; r0_n[m] = r1[m]; r1_n[m] = r0[m]
        m = op == 9; r0_n[m] = (r0[m] + r1[m]) % mod
        m = op == 10; r1_n[m] = (r1[m] + r0[m]) % mod
        m = op == 11; r0_n[m] = (r0[m] - r1[m]) % mod
        m = op == 12; r1_n[m] = (r1[m] - r0[m]) % mod
        r0, r1 = r0_n, r1_n
        y[:, t] = r0 * mod + r1
    return x, y


def eval_state_task(model: Gorynych, sampler_fn, L: int, n_batches: int = 8, B: int = 32) -> tuple[float, float]:
    """Return (overall token accuracy, final-quarter accuracy) at length L."""
    rng = np.random.default_rng(9999 + L)
    tot_c, tot_n = 0, 0
    tail_c, tail_n = 0, 0
    q3 = (3 * L) // 4
    for _ in range(n_batches):
        xb, yb = sampler_fn(rng, B, L)
        lg, _ = model(mx.array(xb, dtype=mx.int32))
        preds = np.array(mx.argmax(lg, axis=-1))
        ok = (preds == yb)
        tot_c += int(ok.sum())
        tot_n += ok.size
        tail_c += int(ok[:, q3:].sum())
        tail_n += ok[:, q3:].size
    return 100.0 * tot_c / tot_n, 100.0 * tail_c / tail_n


def run_part_a(steps: int = 4000, batch_size: int = 64, train_len: int = 32, d_model: int = 128, n_layers: int = 2, lr: float = 4e-3):
    mul4, n_s4 = build_sn_tables(4)
    mul5, n_s5 = build_sn_tables(5)
    tasks = [
        ("S4-Group (24 states, non-abelian)", n_s4, lambda rng, B, L: sample_s5_batch(rng, mul4, B, L)),
        ("Aff-Z8^2 (64 states, SWAP+SHEAR+MOD)", 64, lambda rng, B, L: sample_reg_batch(rng, B, L)),
        ("S5-Group (120 states, NC^1-complete)", n_s5, lambda rng, B, L: sample_s5_batch(rng, mul5, B, L)),
    ]

    variants = [
        ("DeltaNet-Pos", dict(householder=False, n_householder=1, use_givens_so=False)),
        ("DeltaNet-HH1", dict(householder=True,  n_householder=1, use_givens_so=False)),
        ("DeltaProd-2",  dict(householder=True,  n_householder=2, use_givens_so=False)),
        ("Givens-SO(d)", dict(householder=True,  n_householder=1, use_givens_so=True)),
    ]

    all_res = {}
    for task_name, vocab_sz, sampler in tasks:
        print(f"\n{'='*96}", flush=True)
        print(f"  SHOWDOWN 22A — {task_name} | D={d_model}, L={n_layers} (0 Attention!), train_L={train_len}, steps={steps}", flush=True)
        print(f"{'='*96}", flush=True)
        task_res = []
        for vname, vkw in variants:
            mx.random.seed(2026)
            cfg = GorynychConfig(
                vocab_size=vocab_sz,
                d_model=d_model,
                n_layers=n_layers,
                n_heads=4,
                key_expand=1,
                swa_every=0,           # PURE O(1) recurrent memory — ZERO attention!
                ple_layer=-1,
                n_experts=8,
                top_k=2,
                shared_ffn_dim=d_model * 2,
                moe_balance=True,
                gated_decay=True,
                signed_keys=True,
                tie_embeddings=False,  # Input ops != output states in general!
                conv_taps=(0, 1, 2, 4),
                **vkw,
            )
            model = Gorynych(cfg)
            mx.eval(model.parameters())
            n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
            opt = MuonAdamW(model, lr=lr, weight_decay=0.01)

            def loss_fn(m, xb, yb):
                lg, _ = m(xb)
                return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), yb))

            lg_fn = nn.value_and_grad(model, loss_fn)
            state = [model.state, opt.state]

            def raw_step(xb, yb, lr_arr):
                l, g = lg_fn(model, xb, yb)
                opt.update(model, g, lr=lr_arr)
                return l

            step_fn = mx.compile(raw_step, inputs=state, outputs=state)
            rng = np.random.default_rng(2026)
            warm = max(50, steps // 10)

            t0 = time.perf_counter()
            ema = None
            for st in range(1, steps + 1):
                xb_np, yb_np = sampler(rng, batch_size, train_len)
                cur_lr = lr * (st / warm) if st < warm else lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
                loss = step_fn(mx.array(xb_np, dtype=mx.int32), mx.array(yb_np, dtype=mx.int32), mx.array(cur_lr, dtype=mx.float32))
                mx.eval(loss, state)
                lv = float(loss.item())
                ema = lv if ema is None else (0.95 * ema + 0.05 * lv)
                if st % (steps // 4) == 0 or st == steps:
                    a32, t32 = eval_state_task(model, sampler, train_len, n_batches=4, B=32)
                    print(f"  [{vname:12s}] step {st:4d}/{steps} | loss={ema:.4f} | acc@L{train_len}={a32:5.1f}% (tail={t32:5.1f}%) | {time.perf_counter()-t0:5.1f}s", flush=True)

            dt = time.perf_counter() - t0
            a32, t32 = eval_state_task(model, sampler, 32, n_batches=8, B=32)
            a64, t64 = eval_state_task(model, sampler, 64, n_batches=8, B=32)
            a128, t128 = eval_state_task(model, sampler, 128, n_batches=8, B=32)
            a256, t256 = eval_state_task(model, sampler, 256, n_batches=4, B=32)
            a512, t512 = eval_state_task(model, sampler, 512, n_batches=4, B=32)
            row = dict(
                name=vname, params=n_params, dt=dt, ema=ema,
                a32=a32, t32=t32, a64=a64, t64=t64, a128=a128, t128=t128, a256=a256, t256=t256, a512=a512, t512=t512,
            )
            task_res.append(row)
            del model, opt
            mx.clear_cache()

        all_res[task_name] = task_res
        print(f"\n  SUMMARY — {task_name}:", flush=True)
        print(f"  {'Variant':14s} | {'Params':>8s} | {'Time':>6s} | {'Loss':>6s} | {'L=32 (tail)':>14s} | {'L=64 (tail)':>14s} | {'L=128 (tail)':>14s} | {'L=256 (tail)':>14s} | {'L=512 (tail)':>14s}", flush=True)
        print(f"  {'-'*126}", flush=True)
        for r in task_res:
            print(
                f"  {r['name']:14s} | {r['params']/1e3:7.1f}K | {r['dt']:5.1f}s | {r['ema']:6.4f} "
                f"| {r['a32']:5.1f}%({r['t32']:5.1f}%) | {r['a64']:5.1f}%({r['t64']:5.1f}%) | {r['a128']:5.1f}%({r['t128']:5.1f}%) "
                f"| {r['a256']:5.1f}%({r['t256']:5.1f}%) | {r['a512']:5.1f}%({r['t512']:5.1f}%)",
                flush=True,
            )
    return all_res


# ==============================================================================
# Part B: Real 45.4M From-Scratch FineWeb-Edu LM (EXACT Showdown 12 & 17 Setup)
# ==============================================================================

def run_part_b(steps: int = 2000, batch_size: int = 8, seq_len: int = 1024, lr: float = 2.5e-3, iq_limit: int = 200, variants_str: str = "givens_matched"):
    from benchmarks.bench_deltaproduct_mtp import run_variant
    from benchmarks.train_iq_v5 import load_or_tokenize_fineweb

    ckpt_dir = OMEGA_DIR / "checkpoints" / "fineweb_edu"
    tr, va, enc = load_or_tokenize_fineweb(ckpt_dir)
    V = enc.n_vocab
    chosen = [v.strip() for v in variants_str.split(",") if v.strip()]

    results = []
    for v in chosen:
        cfg = GorynychConfig.gorynych_45m(vocab_size=V)
        if v == "givens_matched":
            cfg.key_expand = 1
            cfg.use_givens_so = True
            lbl = "Givens-SO(d) Matched (DK=64, 45.4M active, 768 KB S RAM — exact param match to DP-2!)"
        elif v == "givens_hybrid":
            cfg.key_expand = 2
            cfg.givens_layers = (1, 5)
            lbl = "Gorynych v5 Hybrid (4x DeltaNet DK=128 + 2x Givens-SO(d) DK=64 [L1,L5] + 2x BSA, 45.5M!)"
        elif v == "givens_boost":
            cfg.key_expand = 2
            cfg.use_givens_so = True
            lbl = "Givens-SO(d) Boosted (DK=128, 1.5 MB S RAM)"
        elif v == "givens_pure_no_bsa":
            cfg.key_expand = 1
            cfg.swa_every = 0
            cfg.use_givens_so = True
            lbl = "Givens-SO(d) Pure-8L (0 Attention, DK=64)"
        elif v == "dp2_pure_no_bsa":
            cfg.key_expand = 1
            cfg.swa_every = 0
            cfg.n_householder = 2
            lbl = "DeltaProduct-2 Pure-8L (0 Attention, DK=64)"
        else:
            raise ValueError(f"Unknown Part B variant: {v}")
        results.append(run_variant(v, lbl, cfg, tr, va, enc, steps, batch_size, seq_len, lr, iq_limit, run_niah=True))

    print("\n" + "=" * 102, flush=True)
    print("  SHOWDOWN 22B SUMMARY (vs Recorded Showdown 12 & 17 Baselines, Exact Same 16.4M FineWeb-Edu, seed=2026)", flush=True)
    print("  Ref: Gorynych v2 (DK=128, nh=1)  | Act=45.5M S=1536KB | 49.4k tr / 610 dec | Val@1K=4.2821 (72.39) | 2K=77.48 8K=66.04 | HS=33.0%", flush=True)
    print("  Ref: DP-2 Matched (DK=64, nh=2)  | Act=45.4M S= 768KB | 51.7k tr / 540 dec | Val@1K=4.2993 (73.65) | 2K=79.13 8K=65.40 | HS=31.0% AE=34.5%", flush=True)
    print("  Ref: DP-2 Boosted (DK=128, nh=2) | Act=50.1M S=1536KB | 43.0k tr / 542 dec | Val@1K=4.2926 (73.16) | 2K=78.57 8K=65.71 | HS=32.5% AE=37.0%", flush=True)
    print("=" * 102, flush=True)
    for r in results:
        hs = r["iq"].get("hellaswag", 0.0)
        ae = r["iq"].get("arc_easy", 0.0)
        ac = r["iq"].get("arc_challenge", 0.0)
        pq = r["iq"].get("piqa", 0.0)
        print(
            f"  {r['tag']:16s} | Act={r['active_m']:4.1f}M S={r['s_kb']:4.0f}KB | {r['train_ktps']:4.1f}k tr / {r['dec_tps']:5.1f} dec "
            f"| Val@1K={r['v1k']:.4f} (ppl {r['ppl1k']:5.2f}) | 2K={r['ppl2k']:5.2f} 8K={r['ppl8k']:5.2f} "
            f"| HS={hs:4.1f}% AE={ae:4.1f}% AC={ac:4.1f}% PIQA={pq:4.1f}%",
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "both"], default="a")
    # Part A args
    ap.add_argument("--a-steps", type=int, default=4000)
    ap.add_argument("--a-batch", type=int, default=64)
    ap.add_argument("--a-len", type=int, default=32)
    ap.add_argument("--a-d", type=int, default=128)
    ap.add_argument("--a-layers", type=int, default=3)
    ap.add_argument("--a-lr", type=float, default=2e-3)
    # Part B args
    ap.add_argument("--b-steps", type=int, default=2000)
    ap.add_argument("--b-batch", type=int, default=8)
    ap.add_argument("--b-seq-len", type=int, default=1024)
    ap.add_argument("--b-lr", type=float, default=2.5e-3)
    ap.add_argument("--b-iq-limit", type=int, default=200)
    ap.add_argument("--b-variants", type=str, default="givens_matched")
    args = ap.parse_args()

    if args.part in ("a", "both"):
        run_part_a(args.a_steps, args.a_batch, args.a_len, args.a_d, args.a_layers, args.a_lr)
    if args.part in ("b", "both"):
        run_part_b(args.b_steps, args.b_batch, args.b_seq_len, args.b_lr, args.b_iq_limit, args.b_variants)


if __name__ == "__main__":
    main()
