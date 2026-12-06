#!/usr/bin/env python3
"""Build a Resumable Offline Top-64 Logit Cache from «Горыныч 35B-A3B» (Qwen4-35B-A3B).

Saves ultra-compact mmap arrays (384 bytes/token -> 3.8 GB per 10M tokens!) on SSD:
  - tokens.npy:     [N_seq, T + 1] int32   (input + next-token target)
  - top_idx.npy:    [N_seq, T, 64] int32   (teacher Top-64 vocab indices)
  - top_logits.npy: [N_seq, T, 64] float16 (teacher Top-64 raw logits)
  - val_en.npy / val_ru.npy / val_code.npy (held-out validation sets + 35B ceiling PPL)
  - meta.json:      exact resume state (safe to Ctrl+C and resume anytime with --resume!)

Optimal M5 Max throughput: B=2, T=512 -> ~1,616 tok/s (~10 min / 1M tok, ~3.4 h / 20M tok).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

OMEGA_DIR = Path(__file__).resolve().parent
ROOT_DIR = OMEGA_DIR.parent
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from transplants.gorynych_qwen4 import load_gorynych_35b


def _harvest_parquet(paths: list[Path], tok: Tokenizer, eos: int, limit: int) -> np.ndarray:
    chunks: list[int] = []
    for p in paths:
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["text"])
            for txt in tbl.column("text").to_pylist():
                if not txt or len(txt) < 120:
                    continue
                chunks.extend(tok.encode(txt).ids)
                chunks.append(eos)
                if len(chunks) >= limit:
                    return np.asarray(chunks[:limit], dtype=np.int32)
    return np.asarray(chunks, dtype=np.int32)


def _harvest_code(tok: Tokenizer, eos: int, limit: int) -> np.ndarray:
    chunks: list[int] = []
    sources: list[Path] = []
    big = ROOT_DIR / "data" / "big_code_corpus.txt"
    if big.exists():
        sources.append(big)
    for pat in ("omega/hydra_omega/**/*.py", "omega/transplants/*.py", "omega/benchmarks/*.py", "omega/*.py"):
        sources.extend(sorted(ROOT_DIR.glob(pat)))
    for sp in sources:
        txt = sp.read_text(errors="ignore")
        if len(txt) < 120:
            continue
        chunks.extend(tok.encode(txt).ids)
        chunks.append(eos)
        if len(chunks) >= limit:
            break
    if not chunks:
        return np.zeros((0,), dtype=np.int32)
    arr = np.asarray(chunks, dtype=np.int32)
    if len(arr) < limit:
        reps = (limit + len(arr) - 1) // len(arr)
        arr = np.tile(arr, reps)[:limit]
    return arr[:limit]


def build_trilingual_token_pool(out_dir: Path, tok: Tokenizer, target_tokens: int, seq_len: int):
    """Build or load a balanced 45% EN + 45% RU + 10% Code sequence pool [N_seq, T+1] + held-out vals."""
    pool_p = out_dir / f"pool_T{seq_len}.npy"
    va_en_p = out_dir / "val_en.npy"
    va_ru_p = out_dir / "val_ru.npy"
    va_cd_p = out_dir / "val_code.npy"
    n_seq_needed = max(2, (target_tokens + seq_len - 1) // seq_len)

    if pool_p.exists() and va_en_p.exists() and va_ru_p.exists() and va_cd_p.exists():
        pool = np.load(pool_p, mmap_mode="r")
        if pool.shape[0] >= n_seq_needed and pool.shape[1] == seq_len + 1:
            return pool, np.load(va_en_p), np.load(va_ru_p), np.load(va_cd_p)

    print(f"Tokenizing trilingual EN+RU+Code corpus for >= {target_tokens:,} tokens...", flush=True)
    eos = tok.token_to_id("<|endoftext|>") or 248044
    val_sz = 24_576
    n_en = int(target_tokens * 0.45) + val_sz + seq_len * 4
    n_ru = int(target_tokens * 0.45) + val_sz + seq_len * 4
    n_cd = int(target_tokens * 0.12) + val_sz + seq_len * 4

    en_files = sorted((ROOT_DIR / "data" / "fineweb_edu").glob("*.parquet"))
    ru_files = sorted((ROOT_DIR / "data" / "ru_corpus" / "20231101.ru").glob("*.parquet"))
    en_all = _harvest_parquet(en_files, tok, eos, n_en)
    ru_all = _harvest_parquet(ru_files, tok, eos, n_ru) if ru_files else en_all.copy()
    cd_all = _harvest_code(tok, eos, n_cd)

    # Fixed held-out validation at the prefix [:val_sz] so val never shifts or leaks when expanding target_tokens!
    va_en = en_all[:val_sz]
    va_ru = ru_all[:val_sz]
    va_cd = cd_all[:val_sz] if len(cd_all) >= val_sz else en_all[:val_sz]
    if not va_en_p.exists():
        np.save(va_en_p, va_en)
    if not va_ru_p.exists():
        np.save(va_ru_p, va_ru)
    if not va_cd_p.exists():
        np.save(va_cd_p, va_cd)

    def _to_seqs(arr: np.ndarray) -> np.ndarray:
        n = (len(arr) - 1) // seq_len
        if n <= 0:
            return np.zeros((0, seq_len + 1), dtype=np.int32)
        return np.stack([arr[i * seq_len : i * seq_len + seq_len + 1] for i in range(n)], axis=0)

    s_en = _to_seqs(en_all[val_sz:])
    s_ru = _to_seqs(ru_all[val_sz:])
    s_cd = _to_seqs(cd_all[val_sz:]) if len(cd_all) > val_sz + seq_len else np.zeros((0, seq_len + 1), dtype=np.int32)

    # Prefix-invariant deterministic interleave (45% EN, 45% RU, 10% Code):
    # pool[i] is 100% identical across 1M -> 5M -> 20M -> 50M cache expansions!
    seqs = []
    pe = pr = pc = 0
    for i in range(n_seq_needed):
        r = i % 20
        if r < 9 and len(s_en) > 0:
            seqs.append(s_en[pe % len(s_en)])
            pe += 1
        elif r < 18 and len(s_ru) > 0:
            seqs.append(s_ru[pr % len(s_ru)])
            pr += 1
        elif len(s_cd) > 0:
            seqs.append(s_cd[pc % len(s_cd)])
            pc += 1
        else:
            seqs.append(s_en[pe % len(s_en)])
            pe += 1

    pool = np.stack(seqs, axis=0).astype(np.int32)
    np.save(pool_p, pool)
    print(f"Saved token pool: {pool.shape} ({pool.shape[0]*seq_len/1e6:.2f}M tokens) -> {pool_p}", flush=True)
    return pool, va_en, va_ru, va_cd


def eval_teacher_ppl(teacher, va: np.ndarray, seq_len: int = 512, n_win: int = 6) -> float:
    tot = 0.0
    for i in range(n_win):
        s = mx.array(va[i * seq_len : i * seq_len + seq_len + 1][None], dtype=mx.int32)
        lg, _ = teacher(s[:, :-1])
        l = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), s[:, 1:]))
        mx.eval(l)
        tot += float(l.item())
    return math.exp(tot / n_win)


def main():
    ap = argparse.ArgumentParser(description="Build resumable Offline Top-K Logit Cache from Qwen4-35B-A3B")
    ap.add_argument("--out-dir", type=str, default=str(OMEGA_DIR / "checkpoints" / "cache_35b_top64"))
    ap.add_argument("--target-tokens", type=int, default=1_000_000, help="Total training tokens to cache")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=2, help="Optimal on M5 Max 64GB: B=2 -> ~1616 tok/s")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=32, help="Flush memmaps & meta every N sequences")
    ap.add_argument("--skip-val-eval", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    donor_dir = ROOT_DIR / "data" / "donors" / "qwen4_35b_4bit"
    tok = Tokenizer.from_file(str(donor_dir / "tokenizer.json"))

    T = args.seq_len
    K = args.top_k
    B = args.batch_size
    n_seq = max(B, ((args.target_tokens + T - 1) // T // B) * B)
    pool, va_en, va_ru, va_cd = build_trilingual_token_pool(out_dir, tok, n_seq * T, T)

    meta_p = out_dir / "meta.json"
    tok_p = out_dir / "tokens.npy"
    idx_p = out_dir / "top_idx.npy"
    lg_p = out_dir / "top_logits.npy"

    done_seqs = 0
    teacher_val = {}
    if meta_p.exists() and tok_p.exists() and idx_p.exists() and lg_p.exists():
        meta = json.loads(meta_p.read_text())
        assert meta["seq_len"] == T and meta["top_k"] == K, f"Cache shape mismatch in {meta_p}: {meta}"
        done_seqs = int(meta.get("done_seqs", 0))
        teacher_val = meta.get("teacher_val", {})
        old_n = int(meta["n_seq"])
        if old_n < n_seq:
            # Seamlessly expand memmaps while preserving existing cached sequences!
            print(f"Expanding existing cache from {old_n} -> {n_seq} seqs (done={done_seqs})...", flush=True)
            old_tok = np.load(tok_p, mmap_mode="r")
            old_idx = np.load(idx_p, mmap_mode="r")
            old_lg = np.load(lg_p, mmap_mode="r")
            new_tok = np.lib.format.open_memmap(out_dir / "_tmp_tok.npy", mode="w+", dtype=np.int32, shape=(n_seq, T + 1))
            new_idx = np.lib.format.open_memmap(out_dir / "_tmp_idx.npy", mode="w+", dtype=np.int32, shape=(n_seq, T, K))
            new_lg = np.lib.format.open_memmap(out_dir / "_tmp_lg.npy", mode="w+", dtype=np.float16, shape=(n_seq, T, K))
            new_tok[:done_seqs] = old_tok[:done_seqs]
            new_idx[:done_seqs] = old_idx[:done_seqs]
            new_lg[:done_seqs] = old_lg[:done_seqs]
            new_tok.flush(); new_idx.flush(); new_lg.flush()
            del old_tok, old_idx, old_lg, new_tok, new_idx, new_lg
            (out_dir / "_tmp_tok.npy").replace(tok_p)
            (out_dir / "_tmp_idx.npy").replace(idx_p)
            (out_dir / "_tmp_lg.npy").replace(lg_p)
        else:
            n_seq = old_n
    else:
        mm_tok = np.lib.format.open_memmap(tok_p, mode="w+", dtype=np.int32, shape=(n_seq, T + 1))
        mm_idx = np.lib.format.open_memmap(idx_p, mode="w+", dtype=np.int32, shape=(n_seq, T, K))
        mm_lg = np.lib.format.open_memmap(lg_p, mode="w+", dtype=np.float16, shape=(n_seq, T, K))
        del mm_tok, mm_idx, mm_lg

    if done_seqs >= n_seq:
        print(f"Cache ALREADY COMPLETE: {done_seqs}/{n_seq} seqs ({done_seqs*T/1e6:.2f}M tokens) in {out_dir}", flush=True)
        return

    print(f"Loading Qwen4-35B-A3B teacher from {donor_dir}...", flush=True)
    teacher = load_gorynych_35b(donor_dir)
    teacher.freeze()

    if not args.skip_val_eval and not teacher_val:
        t_en = eval_teacher_ppl(teacher, va_en, seq_len=T, n_win=6)
        t_ru = eval_teacher_ppl(teacher, va_ru, seq_len=T, n_win=6)
        t_cd = eval_teacher_ppl(teacher, va_cd, seq_len=T, n_win=6)
        teacher_val = {"en_ppl": round(t_en, 2), "ru_ppl": round(t_ru, 2), "code_ppl": round(t_cd, 2)}
        print(f"[Teacher Qwen4-35B-A3B Ceiling] EN={t_en:.2f} | RU={t_ru:.2f} | Code={t_cd:.2f}", flush=True)

    mm_tok = np.lib.format.open_memmap(tok_p, mode="r+")
    mm_idx = np.lib.format.open_memmap(idx_p, mode="r+")
    mm_lg = np.lib.format.open_memmap(lg_p, mode="r+")

    def _save_meta(cur_done: int):
        mm_tok.flush(); mm_idx.flush(); mm_lg.flush()
        meta_p.write_text(json.dumps({
            "teacher": "Qwen4-35B-A3B",
            "vocab_size": int(teacher.cfg.vocab_size),
            "seq_len": T,
            "top_k": K,
            "n_seq": n_seq,
            "done_seqs": cur_done,
            "done_tokens": cur_done * T,
            "teacher_val": teacher_val,
        }, indent=2))

    print(
        f"Extracting Top-{K} logits: seqs {done_seqs} -> {n_seq} ({(n_seq-done_seqs)*T/1e6:.2f}M tok remaining, B={B}, T={T})...",
        flush=True,
    )
    t0 = time.perf_counter()
    start_done = done_seqs

    for s in range(done_seqs, n_seq, B):
        e = min(s + B, n_seq)
        batch_np = np.asarray(pool[s:e], dtype=np.int32)
        xb = mx.array(batch_np[:, :-1], dtype=mx.int32)
        lg, _ = teacher(xb)  # [b, T, V]
        top_i = mx.argpartition(-lg, kth=K - 1, axis=-1)[..., :K].astype(mx.int32)
        top_v = mx.take_along_axis(lg, top_i, axis=-1).astype(mx.float16)
        mx.eval(top_i, top_v)

        mm_tok[s:e] = batch_np
        mm_idx[s:e] = np.array(top_i, dtype=np.int32)
        mm_lg[s:e] = np.array(top_v, dtype=np.float16)
        done_seqs = e

        if ((done_seqs - start_done) % args.save_every == 0) or (done_seqs == n_seq):
            _save_meta(done_seqs)
            dt = time.perf_counter() - t0
            tok_done = (done_seqs - start_done) * T
            tps = tok_done / max(dt, 1e-6)
            eta_s = ((n_seq - done_seqs) * T) / max(tps, 1e-6)
            gb = (tok_p.stat().st_size + idx_p.stat().st_size + lg_p.stat().st_size) / 1e9
            print(
                f"  cached {done_seqs:5d}/{n_seq} seqs ({done_seqs*T/1e6:5.2f}M tok) "
                f"| {tps:6.1f} tok/s | elapsed={dt:6.1f}s | ETA={eta_s/60:5.1f}m | disk={gb:.2f} GB",
                flush=True,
            )

    print(f"DONE! Offline 35B Top-{K} Logit Cache ready at: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
