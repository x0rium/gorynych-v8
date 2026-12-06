#!/usr/bin/env python3
"""Train 100% Autonomous «Горыныч v8» from Offline Qwen4-35B-A3B Top-64 Logit Cache!

Uses our verified Method D («Поэтапное замещение дистилла -> Zero-Teacher Emergence»):
  - Phase 1 (0..60%):  Exact Full-Denominator Top-64 Logit KL from Qwen4-35B-A3B (ZERO 35B RAM!)
  - Phase 2 (60..85%): Smooth cosine replacement of distillation (alpha: 1.0 -> 0.0, CE: 0.25 -> 1.0)
  - Phase 3 (85..100%): 0% Teacher Free Flight — 100% autonomous «Горыныч v8»!
  - Optional `--block-diff`: jointly trains L2-resident Block-Causal Diffusion (13.88x decode speed!).

Architecture: 8L or 12L pure «Горыныч v8» (D=1024, H=16, HD=64):
  DeltaNet + Cayley SO(d) + Polar Titans (Muon in memory!) + K15 Exact Flash-TopK (NO RoPE!)
  + 4-stream Birkhoff mHC (K14) + ResFormer Value-Residual + Allen-Zhu Canon-AC + Butterfly-2 Padé MoE.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

OMEGA_DIR = Path(__file__).resolve().parent
ROOT_DIR = OMEGA_DIR.parent
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map
from tokenizers import Tokenizer

from hydra_omega import Gorynych, GorynychConfig, MuonAdamW
from hydra_omega.optim.grafting import topk_logit_kl_loss


def build_v8_student(
    vocab_size: int,
    n_layers: int = 8,
    d_model: int = 1024,
    polar_titans: bool = True,
    use_block_diff: bool = False,
    init_emb_from: Path | None = None,
) -> Gorynych:
    n_heads = d_model // 64
    giv_layers = (1,) if n_layers <= 8 else (1, 9)
    tit_layers = (5,) if n_layers <= 8 else (5,)
    cfg = GorynychConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        key_expand=1,
        givens_layers=giv_layers,
        titans_layers=tit_layers,
        titans_hidden_mult=1.0,
        titans_chunk_size=16,
        titans_momentum=True,
        titans_polar_muon=polar_titans,
        titans_polar_ns_steps=3,
        mhc_streams=4,
        value_residual=True,
        x0_residual=False,
        canon_conv=True,
        swa_every=4,
        swa_kv_heads=max(2, n_heads // 4),
        use_sym_topk=True,
        sym_topk_k=16,
        sym_topk_rel_dist=8,
        sym_topk_sym_frac=0.5,
        ple_layer=-1,
        n_experts=16,
        top_k=2,
        moe_balance=True,
        shared_ffn_dim=1280 if d_model == 1024 else d_model * 2,
        gated_decay=True,
        signed_keys=True,
        tie_embeddings=True,
        use_block_diff=use_block_diff,
        diff_block_size=16,
        diff_layers=2,
        diff_ar_weight=0.0,
    )
    model = Gorynych(cfg)
    model.set_dtype(mx.bfloat16)

    if init_emb_from is not None and (init_emb_from / "model.safetensors-00001-of-00001.safetensors").exists():
        raw = mx.load(str(init_emb_from / "model.safetensors-00001-of-00001.safetensors"))
        emb_k = "model.language_model.embed_tokens.weight"
        ln_k = "model.language_model.norm.weight"
        if emb_k in raw and raw[emb_k].shape == model.tok_emb.weight.shape:
            model.tok_emb.weight = raw[emb_k].astype(mx.bfloat16)
            if ln_k in raw:
                model.ln_f.weight = (raw[ln_k].astype(mx.float32) + 1.0).astype(mx.bfloat16)
            print(f"Warm-started D={d_model} RU+EN+Code tok_emb + ln_f from {init_emb_from.name}!", flush=True)
    mx.eval(model.parameters())
    return model


def eval_ppl(model: Gorynych, va: np.ndarray, seq_len: int = 512, n_win: int = 8) -> float:
    tot = 0.0
    for i in range(n_win):
        s = mx.array(va[i * seq_len : i * seq_len + seq_len + 1][None], dtype=mx.int32)
        lg, _ = model(s[:, :-1])
        l = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), s[:, 1:]))
        mx.eval(l)
        tot += float(l.item())
    return math.exp(tot / n_win)


def main():
    ap = argparse.ArgumentParser(description="Train 100% autonomous Gorynych v8 from Offline 35B Top-64 Logit Cache")
    ap.add_argument("--cache-dir", type=str, default=str(OMEGA_DIR / "checkpoints" / "cache_35b_top64"))
    ap.add_argument("--out-dir", type=str, default=str(OMEGA_DIR / "checkpoints" / "gorynych_v8_from_35b"))
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--epochs", type=float, default=0.0, help="If >0, overrides --steps to run exact epochs without replacement")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--kl-weight", type=float, default=1.5)
    ap.add_argument("--block-diff", action="store_true", help="Also train Block-Causal Diffusion head (13.88x decode!)")
    ap.add_argument("--freeze-emb", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--unfreeze-emb-at-detach", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-every", type=int, default=250)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((cache_dir / "meta.json").read_text())
    n_seq = int(meta["done_seqs"])
    T = int(meta["seq_len"])
    V = int(meta["vocab_size"])
    assert n_seq >= args.batch_size, f"Need at least {args.batch_size} cached seqs, found {n_seq}"
    if args.epochs > 0.0:
        args.steps = max(1, int(round(args.epochs * n_seq / (args.batch_size * args.grad_accum))))

    mm_tok = np.load(cache_dir / "tokens.npy", mmap_mode="r")[:n_seq]
    mm_idx = np.load(cache_dir / "top_idx.npy", mmap_mode="r")[:n_seq]
    mm_lg = np.load(cache_dir / "top_logits.npy", mmap_mode="r")[:n_seq]
    va_en = np.load(cache_dir / "val_en.npy")
    va_ru = np.load(cache_dir / "val_ru.npy")
    va_cd = np.load(cache_dir / "val_code.npy")

    tok = Tokenizer.from_file(str(ROOT_DIR / "data" / "donors" / "qwen4_35b_4bit" / "tokenizer.json"))
    init_emb = (ROOT_DIR / "data" / "donors" / "qwen35_08b") if (args.d_model == 1024 and not args.resume) else None

    mx.random.seed(2026)
    model = build_v8_student(
        vocab_size=V, n_layers=args.n_layers, d_model=args.d_model,
        polar_titans=True, use_block_diff=args.block_diff, init_emb_from=init_emb,
    )
    if args.resume and (out_dir / "model.safetensors").exists():
        model.load_weights(list(mx.load(str(out_dir / "model.safetensors")).items()), strict=False)
        mx.eval(model.parameters())
        print(f"Resumed weights from {out_dir / 'model.safetensors'}", flush=True)

    if args.freeze_emb:
        model.freeze(keys=["tok_emb", "ln_f"], recurse=False)

    tot_p = sum(v.size for _, v in tree_flatten(model.parameters()))
    tr_p = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print("=" * 100, flush=True)
    print(f"  TRAIN «Горыныч v8» ({args.n_layers}L, D={args.d_model}) from Offline Qwen4-35B-A3B Top-{meta['top_k']} Cache!", flush=True)
    print(f"  Cache: {n_seq} seqs ({n_seq*T/1e6:.2f}M tok, T={T}) | Trainable Body: {tr_p/1e6:.1f}M (Total: {tot_p/1e6:.1f}M)", flush=True)
    print(f"  Teacher 35B Ceiling: {meta.get('teacher_val', {})} | Effective Batch: {args.batch_size*args.grad_accum*T:,} tok/step", flush=True)
    print("=" * 100, flush=True)

    opt = MuonAdamW(model, lr=args.lr, weight_decay=0.01)

    def loss_fn(m, xb, yb, tidx, tlg, w_kl, w_ce):
        h, _ = m.forward_hidden(xb)
        lg = m._project_logits(h)
        total = w_ce * mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), yb))
        total = total + w_kl * topk_logit_kl_loss(lg, tidx, tlg, temperature=1.0)
        if m.block_diff is not None:
            bd_l, _, _ = m.block_diff.loss(m, xb, ar_weight=0.0)
            total = total + 0.5 * bd_l
        return total

    lg_fn = nn.value_and_grad(model, loss_fn)
    warm = max(20, args.steps // 15)
    detach_start = int(args.steps * 0.60)
    detach_end = int(args.steps * 0.85)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(n_seq)
    cursor = 0

    def _next_batch_idx(bsz: int) -> np.ndarray:
        nonlocal perm, cursor
        if cursor + bsz > n_seq:
            rem = perm[cursor:]
            perm = rng.permutation(n_seq)
            need = bsz - len(rem)
            cursor = need
            return np.concatenate([rem, perm[:need]], axis=0) if len(rem) > 0 else perm[:need]
        out = perm[cursor : cursor + bsz]
        cursor += bsz
        return out

    t0 = time.perf_counter()
    ema = None
    best_geo = float("inf")
    unfroze = False

    for st in range(1, args.steps + 1):
        if st <= detach_start:
            alpha_t = 1.0
        elif st <= detach_end:
            prog = (st - detach_start) / max(1, detach_end - detach_start)
            alpha_t = 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            alpha_t = 0.0
            if args.unfreeze_emb_at_detach and not unfroze:
                model.unfreeze(keys=["tok_emb", "ln_f"], recurse=False)
                opt = MuonAdamW(model, lr=args.lr * 0.3, weight_decay=0.01)
                unfroze = True

        w_kl = mx.array(args.kl_weight * alpha_t, dtype=mx.float32)
        w_ce = mx.array(0.25 + 0.75 * (1.0 - alpha_t), dtype=mx.float32)
        lr = args.lr * (st / warm) if st < warm else args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, args.steps - warm))))

        # FP32 gradient accumulation across micro-batches (without replacement per epoch!)
        g_acc = None
        l_acc = 0.0
        last_xb = None
        for _ in range(args.grad_accum):
            pick = _next_batch_idx(args.batch_size)
            btok = np.asarray(mm_tok[pick], dtype=np.int32)
            bidx = np.asarray(mm_idx[pick], dtype=np.int32)
            blg = np.asarray(mm_lg[pick], dtype=np.float16)
            xb = mx.array(btok[:, :-1], dtype=mx.int32)
            yb = mx.array(btok[:, 1:], dtype=mx.int32)
            last_xb = xb
            l_mb, g_mb = lg_fn(model, xb, yb, mx.array(bidx), mx.array(blg), w_kl, w_ce)
            mx.eval(l_mb, g_mb)
            l_acc += float(l_mb.item()) / args.grad_accum
            if g_acc is None:
                g_acc = g_mb
            else:
                g_acc = tree_map(lambda a, b: a + b, g_acc, g_mb)

        if args.grad_accum > 1:
            inv_ga = 1.0 / float(args.grad_accum)
            g_acc = tree_map(lambda a: a * inv_ga, g_acc)

        opt.update(model, g_acc, lr=mx.array(lr, dtype=mx.float32))
        mx.eval(model.state, opt.state)
        if st % 16 == 0 and last_xb is not None:
            model.update_moe_biases(last_xb[:1], gamma=0.01)

        ema = l_acc if ema is None else (0.92 * ema + 0.08 * l_acc)

        if st % args.eval_every == 0 or st == args.steps:
            dt = time.perf_counter() - t0
            tok_seen = st * args.batch_size * args.grad_accum * T
            p_en = eval_ppl(model, va_en, seq_len=T, n_win=6)
            p_ru = eval_ppl(model, va_ru, seq_len=T, n_win=6)
            p_cd = eval_ppl(model, va_cd, seq_len=T, n_win=6)
            geo = (p_en * p_ru * p_cd) ** (1.0 / 3.0)
            print(
                f"  step {st:4d}/{args.steps} ({tok_seen/1e6:5.2f}M tok, a_35B={alpha_t:.2f}) | ema={ema:.4f} "
                f"| EN={p_en:6.2f} RU={p_ru:6.2f} Code={p_cd:6.2f} (Geo={geo:6.2f}) | {tok_seen/dt/1e3:5.2f}k tok/s | {dt:5.1f}s",
                flush=True,
            )
            if geo < best_geo:
                best_geo = geo
                (out_dir / "config.json").write_text(json.dumps(asdict(model.cfg), indent=2))
                mx.save_safetensors(str(out_dir / "model.safetensors"), {k: v for k, v in tree_flatten(model.parameters())})

    # Live generation demo (EN, RU, Code) from 100% autonomous Gorynych v8!
    print("\n  [100% Autonomous «Горыныч v8» Live Generations (ZERO 35B Teacher!)]", flush=True)
    for lbl, pr in [
        ("EN", "The most important breakthrough in modern artificial intelligence is"),
        ("RU", "Искусственный интеллект нового поколения отличается тем, что"),
        ("Code", "def binary_search(arr, target):\n    "),
    ]:
        ids = tok.encode(pr).ids
        out_ids = model.generate(ids, max_new_tokens=36, temperature=0.0)
        print(f"    {lbl:4s}: {tok.decode(out_ids)!r}", flush=True)
    print(f"\nSaved best checkpoint (GeoMean PPL={best_geo:.2f}) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
