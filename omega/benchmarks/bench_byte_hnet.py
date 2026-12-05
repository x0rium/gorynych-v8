#!/usr/bin/env python3
"""Showdown 29: Raw UTF-8 Byte-Level Arena on Canonical `enwik8` (ZERO Tokenizer, V=256)!

1-to-1 controlled comparison at exact ~23.2M active params (+8.5M byte-PLE), seed=2026, MuonAdamW,
T=2048 raw UTF-8 bytes (~512 words), 2000 steps (32.77M bytes) on Apple M5 Max:
  1. `deepseek_v4_byte` (23.35M, 8L D=512 MLA + 4-stream mHC + byte-PLE + SwiGLU)
  2. `gorynych_v6_byte` (23.10M, 8L D=512 Flat Gorynych v6 Hybrid + 4-stream mHC + byte-PLE)
  3. `hnet_v6_byte`     (23.26M, 14L: 2E@256 + 10C@512[R=4.0, Cayley+Titans+BSA+mHC] + 2D@256 + Exact EMA Dechunker)

Measures:
  - Val BPB (bits/byte) @ 2K, 4K, 8K, 16K bytes (8x zero-shot byte extrapolation!)
  - Equal-bytes AND equal-wall-clock efficiency (train kB/s & streaming T=1 decode bytes/s with ~75% 0-FLOP Core skip!)
  - Exact Byte-Level Needle-in-a-Haystack (2K & 8K bytes, 4-way exact acc + NLL gain)
  - Live visualization of learned dynamic byte chunk boundaries on English Wikipedia & Russian UTF-8 text!
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

OMEGA_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = OMEGA_DIR.parent
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from hydra_omega import Gorynych, GorynychConfig, MuonAdamW
from hydra_omega.deepseek_v4_baseline import DeepSeekV4Config, DeepSeekV4Mini
from hydra_omega.hnet import HNetConfig, HNetGorynych

LN2 = math.log(2.0)


def load_enwik8() -> tuple[np.ndarray, np.ndarray]:
    p = REPO_DIR / "data" / "enwik8"
    raw = np.fromfile(p, dtype=np.uint8).astype(np.int32)
    assert len(raw) == 100_000_000, f"Unexpected enwik8 length: {len(raw)}"
    # Canonical Mahoney Hutter Prize split: 90M train / 5M val / 5M test
    return raw[:90_000_000], raw[90_000_000:95_000_000]


def eval_bpb(model, va: np.ndarray, seq_len: int, n_win: int) -> float:
    tot_nll = 0.0
    for i in range(n_win):
        off = i * seq_len
        seq = mx.array(va[off : off + seq_len + 1][None], dtype=mx.int32)
        if hasattr(model, "forward_with_aux"):
            # Uncapped exact cached prefill so eval BPB never truncates concepts at 4K..16K!
            c = model.init_cache(1, dtype=mx.bfloat16)
            lg, _ = model(seq[:, :-1], c)
        else:
            lg, _ = model(seq[:, :-1])
        nll = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), seq[:, 1:]))
        mx.eval(nll)
        tot_nll += float(nll.item())
    return (tot_nll / n_win) / LN2


def bench_byte_decode_bps(model, va: np.ndarray, prompt_len: int = 256, n_steps: int = 256) -> tuple[float, float]:
    """Measure streaming T=1 byte decode speed (bytes/s) and core-skip fraction on real enwik8 prompt."""
    c = model.init_cache(1, dtype=mx.bfloat16)
    prompt = mx.array(va[:prompt_len][None], dtype=mx.int32)
    lg, c = model(prompt, c)
    nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
    mx.eval(nxt)
    # Warmup 8 steps
    for _ in range(8):
        lg, c = model(nxt, c)
        nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
    c_start = getattr(c, "n_concepts", 0)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        lg, c = model(nxt, c)
        nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
    mx.synchronize()
    dt = time.perf_counter() - t0
    c_end = getattr(c, "n_concepts", 0)
    skip_pct = (1.0 - (c_end - c_start) / n_steps) * 100.0 if hasattr(c, "n_concepts") else 0.0
    return n_steps / dt, skip_pct


def eval_byte_niah(model, va: np.ndarray, lengths: tuple[int, ...] = (2048, 8192)) -> dict[int, tuple[float, float]]:
    """Exact 4-way Byte-Level Needle-in-a-Haystack across 10%/50%/90% depths (3 depths x 3 trials = 9 probes/len)."""
    entities = ("Alderbrook", "Briarwood", "Cedarcrest", "Dunhollow", "Elmridge", "Frostvale", "Greystone", "Hawthorn", "Ironcrest")
    codes = ("4821", "7395", "2614", "9058", "6173", "3492", "8506", "1947", "5283")
    distractors = ("1142", "6830", "9517")
    res = {}
    print("  [Byte-NIAH] L | 4-Way Acc (rand=25%) | Avg NLL Gain | 10% / 50% / 90%", flush=True)
    for L in lengths:
        hits, tot = 0, 0
        depth_gains = {0.1: [], 0.5: [], 0.9: []}
        for ti, depth in enumerate((0.1, 0.5, 0.9)):
            for rep in range(3):
                idx = (ti * 3 + rep) % len(entities)
                ent, code = entities[idx], codes[idx]
                needle = f"\nThe secret verification code for {ent} is {code}.\n".encode("utf-8")
                query = f"\nThe secret verification code for {ent} is ".encode("utf-8")
                code_b = code.encode("utf-8")
                base_off = 500_000 + (ti * 3 + rep) * (L + 256)
                hay = bytes(int(b) for b in va[base_off : base_off + L - len(needle) - len(query) - len(code_b)])
                pos = int(len(hay) * depth)
                doc_with = hay[:pos] + needle + hay[pos:] + query
                doc_none = hay + query

                def _score_cand(prefix_b: bytes, cand_b: bytes) -> float:
                    full = np.frombuffer(prefix_b + cand_b, dtype=np.uint8).astype(np.int32)
                    x = mx.array(full[:-1][None], dtype=mx.int32)
                    y = mx.array(full[1:][None], dtype=mx.int32)
                    c = model.init_cache(1, dtype=mx.bfloat16) if hasattr(model, "forward_with_aux") else None
                    lg, _ = model(x, c)
                    nll = nn.losses.cross_entropy(lg[:, -len(cand_b) :, :].astype(mx.float32), y[:, -len(cand_b) :])
                    mx.eval(nll)
                    return float(mx.sum(nll).item())

                nll_true = _score_cand(doc_with, code_b)
                nll_none = _score_cand(doc_none, code_b)
                cands = [nll_true] + [_score_cand(doc_with, d.encode("utf-8")) for d in distractors]
                if int(np.argmin(cands)) == 0:
                    hits += 1
                tot += 1
                depth_gains[depth].append(nll_none - nll_true)
        acc = 100.0 * hits / tot
        g10, g50, g90 = (float(np.mean(depth_gains[d])) for d in (0.1, 0.5, 0.9))
        avg_g = (g10 + g50 + g90) / 3.0
        res[L] = (acc, avg_g)
        print(f"    L={L:5d}B | {acc:5.1f}% | {avg_g:+6.3f} | {g10:+5.2f} / {g50:+5.2f} / {g90:+5.2f}", flush=True)
    return res


def visualize_chunks(model: HNetGorynych, va: np.ndarray) -> None:
    """Print learned dynamic byte boundaries on English Wikipedia (enwik8) AND Russian UTF-8 text."""
    samples = [
        ("EN enwik8", bytes(int(b) for b in va[1200:1360]).decode("utf-8", errors="replace").replace("\n", " ")),
        ("RU UTF-8 ", "Горыныч v6 с динамическим чанкингом учится без токенизатора напрямую на байтах UTF-8!"),
    ]
    print("\n  [Learned Byte Chunk Boundaries (| = boundary sent to 10L Deep Concept Core)]", flush=True)
    for tag, text in samples:
        raw = text.encode("utf-8")
        tok = mx.array(np.frombuffer(raw, dtype=np.uint8).astype(np.int32)[None], dtype=mx.int32)
        _, b = model.inspect_boundaries(tok)
        out_bytes = bytearray()
        for bi, bv in zip(raw, b):
            if bv == 1:
                out_bytes.extend(b"|")
            out_bytes.append(bi)
        vis = out_bytes.decode("utf-8", errors="replace")
        rate = 100.0 * sum(b) / len(b)
        print(f"    [{tag}] ({sum(b)}/{len(b)} = {rate:.1f}%, R={len(b)/max(1,sum(b)):.2f}x): {vis[:220]}", flush=True)


def run_byte_variant(tag: str, label: str, model, tr: np.ndarray, va: np.ndarray, steps: int, batch_size: int, seq_len: int, peak_lr: float) -> dict:
    model.set_dtype(mx.bfloat16)
    tot_p = sum(v.size for _, v in tree_flatten(model.parameters()))
    ple_p = sum(v.size for _, v in tree_flatten(model.ple.parameters())) if getattr(model, "ple", None) is not None else 0

    print(f"\n{'='*96}", flush=True)
    print(f"  {label}", flush=True)
    print(f"  Active: {(tot_p - ple_p)/1e6:.2f}M | Byte-PLE: {ple_p/1e6:.2f}M | T={seq_len}B x B={batch_size} ({steps*batch_size*seq_len/1e6:.1f}M bytes)", flush=True)
    print(f"{'='*96}", flush=True)

    opt = MuonAdamW(model, lr=peak_lr, weight_decay=0.01)
    is_hnet = hasattr(model, "forward_with_aux")
    if is_hnet:
        def loss_fn(m, seq_full):
            lg, _, r_loss, _ = m.forward_with_aux(seq_full[:, :-1], None)
            return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), seq_full[:, 1:])) + m.cfg.ratio_loss_weight * r_loss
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
    n_avail = (len(tr) - 1) // seq_len
    rng = np.random.default_rng(2026)
    win_order = rng.permutation(n_avail)
    warm = max(50, min(200, steps // 10))

    zlr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        sd = np.stack([tr[i * seq_len : i * seq_len + seq_len + 1] for i in range(batch_size)], axis=0)
        mx.eval(step_fn(mx.array(sd, dtype=mx.int32), zlr), state)
    opt._step[0] = mx.array(0.0, dtype=mx.float32)
    mx.synchronize()

    t0 = time.perf_counter()
    ptr = 0
    ema = None
    has_moe_bal = hasattr(model, "update_moe_biases") and getattr(getattr(model, "cfg", None), "moe_balance", False)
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
        sb = mx.array(seqs, dtype=mx.int32)
        loss = step_fn(sb, mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        if has_moe_bal and (st % 16 == 0):
            model.update_moe_biases(sb[:1, :seq_len], gamma=0.01)
        lv = float(loss.item())
        ema = lv if ema is None else (0.95 * ema + 0.05 * lv)
        if st % 500 == 0 or st == steps:
            mx.synchronize()
            dt = time.perf_counter() - t0
            b_seen = st * batch_size * seq_len
            bpb2k = eval_bpb(model, va, seq_len, 16)
            extra = ""
            if is_hnet:
                _, _, _, fr = model.forward_with_aux(mx.array(va[:seq_len][None], dtype=mx.int32), None)
                mx.eval(fr)
                extra = f" | bnd={float(fr.item())*100:4.1f}%"
            print(
                f"  step {st:4d}/{steps} ({b_seen/1e6:5.1f}MB) | tr_bpb={ema/LN2:.4f} "
                f"| val@2K={bpb2k:.4f} bpb | {b_seen/dt/1e3:5.1f} kB/s | {dt:5.1f}s{extra}",
                flush=True,
            )

    dt_tot = time.perf_counter() - t0
    train_kbs = (steps * batch_size * seq_len) / dt_tot / 1e3
    bpb2k = eval_bpb(model, va, 2048, 24)
    bpb4k = eval_bpb(model, va, 4096, 12)
    bpb8k = eval_bpb(model, va, 8192, 6)
    bpb16k = eval_bpb(model, va, 16384, 3)
    dec_bps, skip_pct = bench_byte_decode_bps(model, va)
    print(
        f"  [Extrapolation BPB] 2K: {bpb2k:.4f} | 4K: {bpb4k:.4f} | 8K: {bpb8k:.4f} | 16K: {bpb16k:.4f} "
        f"| decode={dec_bps:.1f} B/s (core_skip={skip_pct:.1f}%)",
        flush=True,
    )
    niah = eval_byte_niah(model, va, lengths=(2048, 8192))
    if is_hnet:
        visualize_chunks(model, va)

    del model, opt
    mx.clear_cache()
    return dict(
        tag=tag, active_m=(tot_p - ple_p) / 1e6, train_kbs=train_kbs, dec_bps=dec_bps, skip_pct=skip_pct,
        dt_tot=dt_tot, bpb2k=bpb2k, bpb4k=bpb4k, bpb8k=bpb8k, bpb16k=bpb16k, niah=niah,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=str, default="hnet_v6_byte,gorynych_v6_byte,deepseek_v4_byte")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    args = ap.parse_args()

    tr, va = load_enwik8()
    results = []
    for v in [s.strip() for s in args.variants.split(",") if s.strip()]:
        mx.random.seed(2026)
        if v == "deepseek_v4_byte":
            cfg = DeepSeekV4Config.mini_45m(vocab_size=256)
            cfg.ple_table_size = 65536
            model = DeepSeekV4Mini(cfg)
            lbl = "DeepSeek-V4-Mini Byte (8L D=512 MLA + 4-stream mHC + Byte-PLE + SwiGLU)"
        elif v == "gorynych_v6_byte":
            cfg = GorynychConfig.gorynych_45m(vocab_size=256)
            cfg.ple_table_size = 65536
            cfg.givens_layers = (1, 5)
            cfg.mhc_streams = 4
            cfg.shared_ffn_dim = 1408
            # Keep BSA in pure fused FlashAttention SDPA at T=2048 (cut_abs=2063 >= 2048) for fair max speed!
            cfg.swa_window = 1024
            cfg.bsa_top_blocks = 64
            model = Gorynych(cfg)
            lbl = "Gorynych v6 Hybrid + mHC Byte (8L D=512: 4xDN + 2xCayley + 2xBSA[W=1024] + 4-stream mHC)"
        elif v == "hnet_v6_byte":
            cfg = HNetConfig.byte_hnet_22m(mhc_streams=4, use_titans=True)
            model = HNetGorynych(cfg)
            lbl = "H-Net Gorynych v6 Trinity + mHC Byte (14L: 2E@256 + 10C@512[R=4.0,EMA] + 2D@256)"
        elif v == "hnet_v6_byte_hyb":
            cfg = HNetConfig.byte_hnet_22m(mhc_streams=4, use_titans=False)
            model = HNetGorynych(cfg)
            lbl = "H-Net Gorynych v6 Hybrid + mHC Byte (14L: 2E@256 + 10C@512[R=4.0,EMA] + 2D@256)"
        else:
            raise ValueError(f"Unknown variant: {v}")
        results.append(run_byte_variant(v, lbl, model, tr, va, args.steps, args.batch, args.seq_len, args.lr))

    print("\n" + "=" * 114, flush=True)
    print(f"  SHOWDOWN 29 SUMMARY — RAW UTF-8 BYTE ARENA (enwik8, V=256, T={args.seq_len}B, {args.steps} steps, seed=2026)", flush=True)
    print("=" * 114, flush=True)
    for r in results:
        n2k = r["niah"][2048]
        n8k = r["niah"][8192]
        print(
            f"  {r['tag']:18s} | Act={r['active_m']:4.1f}M | {r['train_kbs']:5.1f} kB/s ({r['dt_tot']:5.0f}s) "
            f"| {r['dec_bps']:5.1f} B/s (skip {r['skip_pct']:4.1f}%) "
            f"| BPB 2K={r['bpb2k']:.4f} 4K={r['bpb4k']:.4f} 8K={r['bpb8k']:.4f} 16K={r['bpb16k']:.4f} "
            f"| NIAH 2K={n2k[0]:4.1f}%({n2k[1]:+.2f}) 8K={n8k[0]:4.1f}%({n8k[1]:+.2f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
