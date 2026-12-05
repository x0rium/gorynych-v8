#!/usr/bin/env python3
"""Honest Real-Wikipedia 32K -> 64K -> 128K -> 400K -> 1M Russian NIAH Benchmark!

Uses UNIQUE real Russian Wikipedia articles (zero repetitive filler!) as the haystack,
plants a Russian secret code needle at 10% depth (up to 900,000 tokens back!), and measures:
  - Exact needle retrieval (`HIT=True/False`)
  - O(L) Chunked BSA Prefill speed (`tok/s` & wall time)
  - Fused Metal Flash-BSA INT8 Decode speed (`tok/s`)
  - Exact KV + DeltaNet cache RAM (MB / GB) & peak Apple Silicon UMA memory
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

OMEGA_DIR = Path(__file__).resolve().parents[1]
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))
ROOT_DIR = OMEGA_DIR.parent

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from hydra_omega.bsa_kernels import PagedINT8BSACache
from hydra_omega.gorynych_qwen import (
    GorynychQwen,
    load_gorynych_adapters,
    load_gorynych_checkpoint,
)


def _eval_caches(caches: list) -> None:
    arrs = []
    for c in caches:
        if isinstance(c, PagedINT8BSACache):
            arrs.extend([c.k_q, c.k_s, c.v_q, c.v_s, c.k_mean_q, c.k_blk_s, c.k_sem_tail])
        elif hasattr(c, "S"):
            arrs.extend([c.S, c.ring])
        elif hasattr(c, "prev_toks"):
            arrs.append(c.prev_toks)
    mx.eval(*arrs)


def _cache_mb(caches: list) -> tuple[float, float]:
    """Return (o1_deltanet_mb, kv_bbox_mb)."""
    o1, kv = 0, 0
    for c in caches:
        if isinstance(c, PagedINT8BSACache):
            kv += c.memory_bytes()
        elif hasattr(c, "S"):
            o1 += c.S.nbytes + c.ring.nbytes
        elif hasattr(c, "prev_toks"):
            o1 += c.prev_toks.nbytes
    return o1 / (1024 * 1024), kv / (1024 * 1024)


def run_wiki_niah(
    model: GorynychQwen,
    tok: Tokenizer,
    wiki_arr: np.ndarray,
    target_len: int,
    depth: float = 0.10,
    chunk_size: int = 2048,
    needle_code: str = "749281",
) -> tuple[bool, float, float, float, float, str]:
    needle_ru = f"\n\nВАЖНЫЙ ФАКТ: секретный код доступа к серверу «Горыныч» — {needle_code}. Запомни это число точно.\n\n"
    question_ru = "\n\nВопрос: какой секретный код доступа к серверу «Горыныч» был указан в тексте выше?\nОтвет: секретный код доступа — "

    needle_ids = tok.encode(needle_ru).ids
    q_ids = tok.encode(question_ru).ids

    n_prefix = int(target_len * depth)
    n_suffix = max(0, target_len - n_prefix - len(needle_ids) - len(q_ids))
    # Strictly unique slices from real Russian Wikipedia!
    prefix_ids = wiki_arr[:n_prefix].astype(np.int32).tolist()
    suffix_ids = wiki_arr[n_prefix : n_prefix + n_suffix].astype(np.int32).tolist()
    ids = prefix_ids + needle_ids + suffix_ids + q_ids
    L = len(ids)
    dist = L - n_prefix

    cap_hint = ((L + 64 + 31) // 32) * 32
    mx.reset_peak_memory()
    caches = model.init_cache(1, dtype=mx.bfloat16, max_seq_len=cap_hint)
    _eval_caches(caches)

    t_pre0 = time.perf_counter()
    # Chunked O(L) prefill; feed the final question in its own tail chunk so the question query is scored cleanly!
    body_len = L - len(q_ids)
    for s in range(0, body_len, chunk_size):
        e = min(s + chunk_size, body_len)
        part = mx.array([ids[s:e]], dtype=mx.int32)
        logits, caches = model(part, caches)
        mx.eval(logits)
        _eval_caches(caches)
    # Final question chunk
    part_q = mx.array([ids[body_len:]], dtype=mx.int32)
    logits, caches = model(part_q, caches)
    mx.eval(logits)
    _eval_caches(caches)
    t_pre = time.perf_counter() - t_pre0

    # Decode 16 tokens with Fused Metal Flash-BSA INT8 kernel!
    gen = []
    nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
    t_dec0 = time.perf_counter()
    for _ in range(16):
        gen.append(int(nxt.item()))
        logits, caches = model(nxt, caches)
        nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
    t_dec = time.perf_counter() - t_dec0

    o1_mb, kv_mb = _cache_mb(caches)
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    ans = tok.decode(gen)
    hit = needle_code in ans
    pre_tps = L / max(t_pre, 1e-6)
    dec_tps = 16 / max(t_dec, 1e-6)

    print(
        f"  L={L:7,d} (dist={dist:7,d} @ {int(depth*100):2d}%) | prefill={pre_tps:6.0f} tok/s ({t_pre:5.1f}s) "
        f"| decode={dec_tps:5.1f} tok/s | cache={o1_mb+kv_mb:6.1f} MB (peak {peak_gb:4.2f} GB) "
        f"| HIT={str(hit):5s} | out={ans.strip()[:42]!r}",
        flush=True,
    )
    del caches
    mx.clear_cache()
    return hit, pre_tps, dec_tps, o1_mb + kv_mb, peak_gb, ans


def main() -> None:
    p = argparse.ArgumentParser(description="Real-Wikipedia 32K -> 1M Russian NIAH Benchmark")
    p.add_argument("--ckpt", type=Path, default=ROOT_DIR / "data/gorynych_065b_ru")
    p.add_argument("--adapter", type=Path, default=None, help="Optional trained RU PLE+MoE adapter")
    p.add_argument("--wiki-npy", type=Path, default=ROOT_DIR / "data/ru_corpus/tok_cache/ru_wiki_train_u32.npy")
    p.add_argument("--lens", type=int, nargs="*", default=[32768, 65536, 131072, 400000])
    p.add_argument("--bsa-top-blocks", type=int, default=32)
    p.add_argument("--bsa-prefill-top-blocks", type=int, default=64)
    p.add_argument("--bsa-block-size", type=int, default=32)
    p.add_argument("--bsa-window", type=int, default=1024)
    p.add_argument("--yarn-factor", type=float, default=1.0, help="YaRN RoPE scaling factor (e.g. 2.0 for 512K, 4.0 for 1M)")
    p.add_argument("--full-prerope", action="store_true", help="Score all 256 Pre-RoPE dims instead of 192 NoPE dims")
    p.add_argument("--depth", type=float, default=0.10)
    args = p.parse_args()

    tok = Tokenizer.from_file(str(args.ckpt / "tokenizer.json"))
    wiki_arr = np.load(args.wiki_npy)
    use_heads = args.adapter is not None and args.adapter.exists()

    model = load_gorynych_checkpoint(
        args.ckpt,
        bsa_top_blocks=args.bsa_top_blocks,
        bsa_window=args.bsa_window,
        bsa_block_size=args.bsa_block_size,
        bsa_int8_paged=True,
        bsa_nope_only=not args.full_prerope,
        bsa_prefill_top_blocks=args.bsa_prefill_top_blocks,
        rope_yarn_factor=args.yarn_factor,
        enable_butterfly_moe=use_heads,
        ple_layer=2 if use_heads else -1,
        adapter_dtype=mx.bfloat16,
    )
    if use_heads:
        load_gorynych_adapters(model, args.adapter, dtype=mx.bfloat16)

    mode_str = "Pre-RoPE 256d" if args.full_prerope else "NoPE-only 192d"
    print(
        f"=== Gorynych-0.65B 1M Engine: Paged INT8 KV + NoPE Mean-Key Flash-BSA ({mode_str}, YaRN={args.yarn_factor}x, "
        f"B={args.bsa_block_size}, Top-{args.bsa_top_blocks} dec / Top-{args.bsa_prefill_top_blocks} pre, W={args.bsa_window}) ===",
        flush=True,
    )
    for L in args.lens:
        run_wiki_niah(model, tok, wiki_arr, L, depth=args.depth)


if __name__ == "__main__":
    main()
