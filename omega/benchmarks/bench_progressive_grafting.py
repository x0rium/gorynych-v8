#!/usr/bin/env python3
"""Showdown 38 (Breakthrough #1): «Поэтапное замещение дистилла» (Progressive Architectural Grafting -> Zero-Teacher Emergence)!

Replaces a real pretrained 24-layer Qwen3.5-0.8B teacher (RU + EN + Code, D=1024, V=248,320)
stage-by-stage with a 100% PURE 8-layer «Горыныч v8» (3x fewer layers, ~6.7x smaller body:
DeltaNet + Cayley SO(d) + Polar Titans + K15 Exact Flash-TopK (NO RoPE!) + 4-stream mHC + Canon-AC)!

Strictly apples-to-apples comparison on identical step/token budget (500 steps, B=2, T=512):
  - Teacher (Qwen3.5-0.8B, 24L): ceiling reference Val PPL & decode tok/s
  - Method A (From-Scratch CE):  8L Gorynych v8 trained with pure CE (same frozen tok_emb + ln_f)
  - Method B (One-Shot Distill): 8L Gorynych v8 trained with all 8 layers at once (300 Align+CE + 200 Free-Flight CE)
  - Method C (Progressive Ship-of-Theseus Grafting -> Zero-Teacher Detach):
      Stage 1 (25%, G0..G1 + T6..T23,  75 steps) ->
      Stage 2 (50%, G0..G3 + T12..T23, 75 steps) ->
      Stage 3 (75%, G0..G5 + T18..T23, 75 steps) ->
      Stage 4 (100%, G0..G7, 0 teacher layers, 75 steps) ->
      Stage 5 (Zero-Teacher Free Flight, pure CE, 200 steps)!
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

OMEGA_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = OMEGA_DIR.parent
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pyarrow.parquet as pq
from mlx.utils import tree_flatten
from tokenizers import Tokenizer

from hydra_omega import Gorynych, GorynychConfig, MuonAdamW
from hydra_omega.optim.grafting import (
    extract_teacher_checkpoints,
    forward_grafted_logits,
    forward_student_with_taps,
    graft_stage_loss,
    hidden_align_loss,
    topk_logit_kl_loss,
)
from transplants.gorynych_qwen import load_qwen35_into_gorynych


def load_bilingual_corpus(tok: Tokenizer, max_en_toks: int = 1_000_000, max_ru_toks: int = 1_000_000):
    """Build fast bilingual EN + RU token arrays using Qwen3.5 tokenizer (cached on disk)."""
    cache_dir = OMEGA_DIR / "checkpoints" / "graft_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_p = cache_dir / "en_ru_qwen_tr.npy"
    va_en_p = cache_dir / "en_qwen_va.npy"
    va_ru_p = cache_dir / "ru_qwen_va.npy"

    if tr_p.exists() and va_en_p.exists() and va_ru_p.exists():
        return np.load(tr_p), np.load(va_en_p), np.load(va_ru_p)

    eos = tok.token_to_id("<|endoftext|>") or 248044

    def _harvest(paths: list[Path], limit: int) -> np.ndarray:
        chunks: list[int] = []
        for p in paths:
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["text"])
                for txt in tbl.column("text").to_pylist():
                    if not txt or len(txt) < 120:
                        continue
                    ids = tok.encode(txt).ids
                    chunks.extend(ids)
                    chunks.append(eos)
                    if len(chunks) >= limit:
                        return np.asarray(chunks[:limit], dtype=np.int32)
        return np.asarray(chunks, dtype=np.int32)

    en_files = sorted((ROOT_DIR / "data" / "fineweb_edu").glob("*.parquet"))
    ru_files = sorted((ROOT_DIR / "data" / "ru_corpus" / "20231101.ru").glob("*.parquet"))
    en_all = _harvest(en_files, max_en_toks + 32_768)
    ru_all = _harvest(ru_files, max_ru_toks + 32_768) if ru_files else en_all.copy()

    va_en = en_all[-32_768:]
    va_ru = ru_all[-32_768:]
    tr_en = en_all[:-32_768]
    tr_ru = ru_all[:-32_768]

    # Interleave 4096-token blocks of EN and RU for balanced bilingual training
    blk = 4096
    n_b = min(len(tr_en), len(tr_ru)) // blk
    inter = []
    for i in range(n_b):
        inter.append(tr_en[i * blk : (i + 1) * blk])
        inter.append(tr_ru[i * blk : (i + 1) * blk])
    tr_mix = np.concatenate(inter, axis=0)

    np.save(tr_p, tr_mix)
    np.save(va_en_p, va_en)
    np.save(va_ru_p, va_ru)
    return tr_mix, va_en, va_ru


def build_gorynych_v8_student(teacher) -> Gorynych:
    """Build 100% pure 8L «Горыныч v8» (D=1024) sharing ONLY frozen tok_emb + ln_f at start."""
    V = teacher.cfg.vocab_size
    D = teacher.cfg.d_model
    cfg = GorynychConfig(
        vocab_size=V,
        d_model=D,
        n_layers=8,
        n_heads=16,
        key_expand=1,
        givens_layers=(1,),
        titans_layers=(5,),
        titans_hidden_mult=1.0,
        titans_chunk_size=16,
        titans_momentum=True,
        titans_polar_muon=True,
        titans_polar_ns_steps=3,
        mhc_streams=4,
        value_residual=True,
        x0_residual=False,
        canon_conv=True,
        swa_every=4,
        swa_kv_heads=4,
        use_sym_topk=True,
        sym_topk_k=16,
        sym_topk_rel_dist=8,
        sym_topk_sym_frac=0.5,
        ple_layer=-1,
        n_experts=16,
        top_k=2,
        moe_balance=True,
        shared_ffn_dim=1280,
        gated_decay=True,
        signed_keys=True,
        tie_embeddings=True,
    )
    student = Gorynych(cfg)
    student.set_dtype(mx.bfloat16)
    student.tok_emb.weight = teacher.tok_emb.weight
    student.ln_f.weight = teacher.ln_f.weight
    student.freeze(keys=["tok_emb", "ln_f"], recurse=False)
    mx.eval(student.parameters())
    return student


def eval_ppl_split(eval_fn, va: np.ndarray, seq_len: int = 512, n_win: int = 12) -> float:
    tot = 0.0
    for i in range(n_win):
        s = mx.array(va[i * seq_len : i * seq_len + seq_len + 1][None], dtype=mx.int32)
        lg = eval_fn(s[:, :-1])
        l = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), s[:, 1:]))
        mx.eval(l)
        tot += float(l.item())
    return math.exp(tot / n_win)


def bench_streaming_tps(model, prompt_ids: list[int], n_gen: int = 48) -> float:
    c = model.init_cache(batch_size=1, dtype=mx.bfloat16)
    lg, c = model(mx.array([prompt_ids], dtype=mx.int32), c)
    nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
    mx.eval(nxt)
    t0 = time.perf_counter()
    for _ in range(n_gen):
        lg, c = model(nxt, c)
        nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
    return n_gen / max(time.perf_counter() - t0, 1e-6)


def sample_batches(tr: np.ndarray, rng: np.random.Generator, batch_size: int, seq_len: int) -> mx.array:
    n_avail = (len(tr) - 1) // seq_len
    offs = rng.integers(0, n_avail, size=batch_size) * seq_len
    sb = np.stack([tr[o : o + seq_len + 1] for o in offs], axis=0)
    return mx.array(sb, dtype=mx.int32)


def run_stage_loop(
    tag: str,
    student: Gorynych,
    teacher,
    tr: np.ndarray,
    steps: int,
    batch_size: int,
    seq_len: int,
    peak_lr: float,
    n_student_layers: int,
    teacher_start_layer: int,
    tap_layer: int | None,
    align_weight: float,
    ce_weight: float,
    rng: np.random.Generator,
    opt: MuonAdamW | None = None,
) -> MuonAdamW:
    if opt is None:
        opt = MuonAdamW(student, lr=peak_lr, weight_decay=0.01)

    def loss_fn(s, xb, yb, h_tgt):
        return graft_stage_loss(
            s, teacher, xb, yb,
            n_student_layers=n_student_layers,
            teacher_start_layer=teacher_start_layer,
            h_teacher_target=h_tgt,
            align_weight=align_weight,
            ce_weight=ce_weight,
        )

    lg_fn = nn.value_and_grad(student, loss_fn)
    warm = max(10, steps // 8)
    ema = None
    t0 = time.perf_counter()

    for st in range(1, steps + 1):
        seq = sample_batches(tr, rng, batch_size, seq_len)
        xb, yb = seq[:, :-1], seq[:, 1:]
        h_tgt = extract_teacher_checkpoints(teacher, xb, (tap_layer,))[0] if (tap_layer is not None and align_weight > 0.0) else None
        if h_tgt is not None:
            mx.eval(h_tgt)
        lr = peak_lr * (st / warm) if st < warm else peak_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
        l, g = lg_fn(student, xb, yb, h_tgt)
        opt.update(student, g, lr=mx.array(lr, dtype=mx.float32))
        mx.eval(l, student.state, opt.state)
        lv = float(l.item())
        ema = lv if ema is None else (0.9 * ema + 0.1 * lv)
        if st == steps or (steps >= 150 and st % (steps // 2) == 0):
            dt = time.perf_counter() - t0
            print(f"    [{tag:28s}] step {st:3d}/{steps} | loss={ema:.4f} | {dt:5.1f}s", flush=True)
    return opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400, help="Total training steps per method")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--only-d", action="store_true", help="Run only Method D (Parallel Multi-Stage + Top-64 KL -> Smooth Detach)")
    args = ap.parse_args()

    donor_dir = ROOT_DIR / "data" / "donors" / "qwen35_08b"
    tok = Tokenizer.from_file(str(donor_dir / "tokenizer.json"))
    tr, va_en, va_ru = load_bilingual_corpus(tok)

    teacher = load_qwen35_into_gorynych(donor_dir)
    teacher.freeze()
    mx.eval(teacher.parameters())

    t_tot = sum(v.size for _, v in tree_flatten(teacher.parameters()))
    t_emb = teacher.tok_emb.weight.size
    t_body = t_tot - t_emb

    s_probe = build_gorynych_v8_student(teacher)
    s_body = sum(v.size for _, v in tree_flatten(s_probe.trainable_parameters()))
    del s_probe

    print("=" * 102, flush=True)
    print("  SHOWDOWN 38 (Breakthrough #1) — Progressive Architectural Grafting («Корабль Тесея» -> Zero-Teacher)", flush=True)
    print(f"  Teacher: Qwen3.5-0.8B (24L, body={t_body/1e6:.1f}M) -> Student: 100% Pure 8L «Горыныч v8» (body={s_body/1e6:.1f}M, {t_body/s_body:.1f}x smaller!)", flush=True)
    print(f"  Budget: {args.steps} steps x B={args.batch_size} x T={args.seq_len} ({args.steps*args.batch_size*args.seq_len/1e6:.2f}M EN+RU tok)", flush=True)
    print("=" * 102, flush=True)

    # 0. Teacher Ceiling Baseline
    t_en = eval_ppl_split(lambda x: teacher(x)[0], va_en, seq_len=args.seq_len, n_win=8)
    t_ru = eval_ppl_split(lambda x: teacher(x)[0], va_ru, seq_len=args.seq_len, n_win=8)
    p_en = tok.encode("The future of artificial intelligence depends on").ids
    p_ru = tok.encode("Искусственный интеллект будущего будет основан на").ids
    t_tps = bench_streaming_tps(teacher, p_en, n_gen=32)
    print(f"\n  [Teacher Qwen3.5-0.8B 24L] Val EN={t_en:6.2f} | Val RU={t_ru:6.2f} | Avg={math.sqrt(t_en*t_ru):6.2f} | decode={t_tps:5.1f} tok/s", flush=True)

    results = []

    if not args.only_d:
        # ------------------------------------------------------------------
        # Method A: From-Scratch CE (pure 8L Gorynych v8, same total steps)
        # ------------------------------------------------------------------
        print("\n--- Method A: From-Scratch Pure CE (8L Gorynych v8) ---", flush=True)
        mx.random.seed(2026)
        s_a = build_gorynych_v8_student(teacher)
        rng_a = np.random.default_rng(2026)
        run_stage_loop(
            "A: From-Scratch CE", s_a, teacher, tr, args.steps, args.batch_size, args.seq_len, args.lr,
            n_student_layers=8, teacher_start_layer=24, tap_layer=None, align_weight=0.0, ce_weight=1.0, rng=rng_a,
        )
        a_en = eval_ppl_split(lambda x: s_a(x)[0], va_en, seq_len=args.seq_len, n_win=8)
        a_ru = eval_ppl_split(lambda x: s_a(x)[0], va_ru, seq_len=args.seq_len, n_win=8)
        a_tps = bench_streaming_tps(s_a, p_en, n_gen=32)
        gen_a_ru = tok.decode(s_a.generate(p_ru, max_new_tokens=28, temperature=0.0))
        gen_a_en = tok.decode(s_a.generate(p_en, max_new_tokens=28, temperature=0.0))
        print(f"  => Method A Final: Val EN={a_en:6.2f} | Val RU={a_ru:6.2f} | Avg={math.sqrt(a_en*a_ru):6.2f} | decode={a_tps:5.1f} tok/s", flush=True)
        results.append(("A: From-Scratch CE (8L v8)", a_en, a_ru, a_tps, gen_a_en, gen_a_ru))
        del s_a
        mx.clear_cache()

        # ------------------------------------------------------------------
        # Method B: One-Shot Align+CE -> Free Flight (all 8 layers at once)
        # ------------------------------------------------------------------
        print("\n--- Method B: One-Shot Distill (all 8L at once -> Zero-Teacher Detach) ---", flush=True)
        mx.random.seed(2026)
        s_b = build_gorynych_v8_student(teacher)
        rng_b = np.random.default_rng(2026)
        st_dist = int(args.steps * 0.60)
        st_free = args.steps - st_dist
        opt_b = run_stage_loop(
            "B1: One-Shot Align+CE", s_b, teacher, tr, st_dist, args.batch_size, args.seq_len, args.lr,
            n_student_layers=8, teacher_start_layer=24, tap_layer=23, align_weight=2.0, ce_weight=1.0, rng=rng_b,
        )
        run_stage_loop(
            "B2: Zero-Teacher FreeFlight", s_b, teacher, tr, st_free, args.batch_size, args.seq_len, args.lr * 0.6,
            n_student_layers=8, teacher_start_layer=24, tap_layer=None, align_weight=0.0, ce_weight=1.0, rng=rng_b, opt=opt_b,
        )
        b_en = eval_ppl_split(lambda x: s_b(x)[0], va_en, seq_len=args.seq_len, n_win=8)
        b_ru = eval_ppl_split(lambda x: s_b(x)[0], va_ru, seq_len=args.seq_len, n_win=8)
        b_tps = bench_streaming_tps(s_b, p_en, n_gen=32)
        gen_b_ru = tok.decode(s_b.generate(p_ru, max_new_tokens=28, temperature=0.0))
        gen_b_en = tok.decode(s_b.generate(p_en, max_new_tokens=28, temperature=0.0))
        print(f"  => Method B Final: Val EN={b_en:6.2f} | Val RU={b_ru:6.2f} | Avg={math.sqrt(b_en*b_ru):6.2f} | decode={b_tps:5.1f} tok/s", flush=True)
        results.append(("B: One-Shot Distill (8L v8)", b_en, b_ru, b_tps, gen_b_en, gen_b_ru))
        del s_b, opt_b
        mx.clear_cache()

        # ------------------------------------------------------------------
        # Method C: Progressive Ship-of-Theseus Grafting (25% -> 50% -> 75% -> 100% -> Zero-Teacher!)
        # ------------------------------------------------------------------
        print("\n--- Method C: Progressive Architectural Grafting (25% -> 50% -> 75% -> 100% -> Zero-Teacher Detach!) ---", flush=True)
        mx.random.seed(2026)
        s_c = build_gorynych_v8_student(teacher)
        rng_c = np.random.default_rng(2026)
        s_per_stage = max(20, int(args.steps * 0.15))
        s_free_c = args.steps - 4 * s_per_stage

        stages = [
            ("C1: Graft 25% (2G+18T)", 2, 6, 5),
            ("C2: Graft 50% (4G+12T)", 4, 12, 11),
            ("C3: Graft 75% (6G+ 6T)", 6, 18, 17),
            ("C4: Graft 100% (8G+0T)", 8, 24, 23),
        ]
        opt_c = MuonAdamW(s_c, lr=args.lr, weight_decay=0.01)
        for st_name, n_g, t_start, tap in stages:
            run_stage_loop(
                st_name, s_c, teacher, tr, s_per_stage, args.batch_size, args.seq_len, args.lr,
                n_student_layers=n_g, teacher_start_layer=t_start, tap_layer=tap,
                align_weight=2.0, ce_weight=1.0, rng=rng_c, opt=opt_c,
            )
            en_p = eval_ppl_split(lambda x, _ng=n_g, _ts=t_start: forward_grafted_logits(s_c, teacher, x, _ng, _ts)[0], va_en, seq_len=args.seq_len, n_win=6)
            ru_p = eval_ppl_split(lambda x, _ng=n_g, _ts=t_start: forward_grafted_logits(s_c, teacher, x, _ng, _ts)[0], va_ru, seq_len=args.seq_len, n_win=6)
            print(f"    --> Checkpoint {st_name:22s}: EN={en_p:6.2f} | RU={ru_p:6.2f} | Avg={math.sqrt(en_p*ru_p):6.2f}", flush=True)

        run_stage_loop(
            "C5: Zero-Teacher FreeFlight", s_c, teacher, tr, s_free_c, args.batch_size, args.seq_len, args.lr * 0.6,
            n_student_layers=8, teacher_start_layer=24, tap_layer=None,
            align_weight=0.0, ce_weight=1.0, rng=rng_c, opt=opt_c,
        )
        c_en = eval_ppl_split(lambda x: s_c(x)[0], va_en, seq_len=args.seq_len, n_win=8)
        c_ru = eval_ppl_split(lambda x: s_c(x)[0], va_ru, seq_len=args.seq_len, n_win=8)
        c_tps = bench_streaming_tps(s_c, p_en, n_gen=32)
        gen_c_ru = tok.decode(s_c.generate(p_ru, max_new_tokens=28, temperature=0.0))
        gen_c_en = tok.decode(s_c.generate(p_en, max_new_tokens=28, temperature=0.0))
        print(f"  => Method C Final: Val EN={c_en:6.2f} | Val RU={c_ru:6.2f} | Avg={math.sqrt(c_en*c_ru):6.2f} | decode={c_tps:5.1f} tok/s", flush=True)
        results.append(("C: Progressive Grafting (8L)", c_en, c_ru, c_tps, gen_c_en, gen_c_ru))
        del s_c, opt_c
        mx.clear_cache()

    # ------------------------------------------------------------------
    # Method D: Multi-Layer Parallel Align (L1,L3,L5,L7 <-> T5,T11,T17,T23) + Top-64 Logit KL -> Smooth Teacher Detach (alpha: 1 -> 0)!
    # ------------------------------------------------------------------
    print("\n--- Method D: Multi-Stage Parallel Align + Top-64 Logit KL -> Smooth Teacher Detach (alpha: 1 -> 0) ---", flush=True)
    mx.random.seed(2026)
    s_d = build_gorynych_v8_student(teacher)
    rng_d = np.random.default_rng(2026)
    opt_d = MuonAdamW(s_d, lr=args.lr, weight_decay=0.01)

    s_taps = (1, 3, 5, 7)
    t_taps = (5, 11, 17, 23)

    def loss_d_fn(s, xb, yb, h_tgts, top_idx, top_lg, w_align, w_kl, w_ce):
        lg, s_hs = forward_student_with_taps(s, xb, s_taps)
        total = mx.array(0.0, dtype=mx.float32)
        if w_ce > 0.0:
            total = total + w_ce * mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), yb))
        if w_kl > 0.0 and top_idx is not None:
            total = total + w_kl * topk_logit_kl_loss(lg, top_idx, top_lg, temperature=1.0)
        if w_align > 0.0 and h_tgts is not None:
            al = mx.array(0.0, dtype=mx.float32)
            for hs, ht in zip(s_hs, h_tgts):
                al = al + hidden_align_loss(hs, ht)
            total = total + w_align * (al / float(len(s_hs)))
        return total

    lg_d_fn = nn.value_and_grad(s_d, loss_d_fn)
    warm = max(20, args.steps // 10)
    detach_start = int(args.steps * 0.50)  # steps 1..200: full multi-stage + Top-64 KL
    detach_end = int(args.steps * 0.80)    # steps 201..320: smooth teacher fade alpha: 1 -> 0; 321..400: 0% teacher!
    t0 = time.perf_counter()
    ema = None
    for st in range(1, args.steps + 1):
        seq = sample_batches(tr, rng_d, args.batch_size, args.seq_len)
        xb, yb = seq[:, :-1], seq[:, 1:]
        if st <= detach_start:
            alpha_t = 1.0
        elif st <= detach_end:
            prog = (st - detach_start) / max(1, detach_end - detach_start)
            alpha_t = 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            alpha_t = 0.0

        if alpha_t > 0.0:
            h_tgts, top_idx, top_lg = extract_teacher_checkpoints(teacher, xb, t_taps, return_topk_logits=64)
            mx.eval(h_tgts, top_idx, top_lg)
        else:
            h_tgts = top_idx = top_lg = None

        lr = args.lr * (st / warm) if st < warm else args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, args.steps - warm))))
        w_al = 1.5 * alpha_t
        w_kl = 1.5 * alpha_t
        w_ce = 0.25 + 0.75 * (1.0 - alpha_t)  # smoothly replaces distillation with pure self-supervised CE!
        l, g = lg_d_fn(s_d, xb, yb, h_tgts, top_idx, top_lg, w_al, w_kl, w_ce)
        opt_d.update(s_d, g, lr=mx.array(lr, dtype=mx.float32))
        mx.eval(l, s_d.state, opt_d.state)
        lv = float(l.item())
        ema = lv if ema is None else (0.9 * ema + 0.1 * lv)
        if st in (detach_start, detach_end, args.steps):
            en_p = eval_ppl_split(lambda x: s_d(x)[0], va_en, seq_len=args.seq_len, n_win=6)
            ru_p = eval_ppl_split(lambda x: s_d(x)[0], va_ru, seq_len=args.seq_len, n_win=6)
            print(
                f"    [D: step {st:3d}/{args.steps} alpha_t={alpha_t:.2f}] loss={ema:.4f} "
                f"| EN={en_p:6.2f} | RU={ru_p:6.2f} | Avg={math.sqrt(en_p*ru_p):6.2f} | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    d_en = eval_ppl_split(lambda x: s_d(x)[0], va_en, seq_len=args.seq_len, n_win=8)
    d_ru = eval_ppl_split(lambda x: s_d(x)[0], va_ru, seq_len=args.seq_len, n_win=8)
    d_tps = bench_streaming_tps(s_d, p_en, n_gen=32)
    gen_d_ru = tok.decode(s_d.generate(p_ru, max_new_tokens=28, temperature=0.0))
    gen_d_en = tok.decode(s_d.generate(p_en, max_new_tokens=28, temperature=0.0))
    print(f"  => Method D Final: Val EN={d_en:6.2f} | Val RU={d_ru:6.2f} | Avg={math.sqrt(d_en*d_ru):6.2f} | decode={d_tps:5.1f} tok/s", flush=True)
    results.append(("D: MultiAlign+Top64KL->Detach", d_en, d_ru, d_tps, gen_d_en, gen_d_ru))

    # ------------------------------------------------------------------
    # Final Summary Table & Live RU/EN Generations
    # ------------------------------------------------------------------
    print("\n" + "=" * 102, flush=True)
    print(f"  SHOWDOWN 38 SUMMARY — 24L Qwen3.5-0.8B -> 100% Pure 8L «Горыныч v8» ({args.steps} steps, {args.steps*args.batch_size*args.seq_len/1e6:.2f}M tok)", flush=True)
    print("=" * 102, flush=True)
    print(f"  {'Teacher: Qwen3.5-0.8B (24L)':30s} | EN={t_en:7.2f} | RU={t_ru:7.2f} | GeoMean={math.sqrt(t_en*t_ru):7.2f} | {t_tps:5.1f} tok/s (1.00x)", flush=True)
    for name, en, ru, tps, _, _ in results:
        print(f"  {name:30s} | EN={en:7.2f} | RU={ru:7.2f} | GeoMean={math.sqrt(en*ru):7.2f} | {tps:5.1f} tok/s ({tps/t_tps:4.2f}x)", flush=True)
    print("\n  [Live Generations — EN & RU (100% Autonomous 8L «Горыныч v8», ZERO Teacher!)]", flush=True)
    for name, _, _, _, g_en, g_ru in results:
        print(f"    {name}:", flush=True)
        print(f"      EN: {g_en!r}", flush=True)
        print(f"      RU: {g_ru!r}", flush=True)


if __name__ == "__main__":
    main()
