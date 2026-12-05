#!/usr/bin/env python3
"""Surgical Qwen3.5 -> Gorynych v2 Transplant & Verification CLI.

Works identically for Qwen3.5-0.8B (D=1024), Qwen3.5-2B (D=2048), and Qwen3.5-9B (D=4096):
  1. Loads Qwen3.5 weights 1-to-1 into our custom Apple Metal Gorynych v2 engine
     (fused WY-Scan + StepDelta kernels, Pre-RoPE Semantic BSA, zero-init Butterfly-2 Padé MoE,
      zero-init Layer-2 PLE N-Gram memory).
  2. Verifies Step-0 Prefill == Metal StepDelta Decode parity.
  3. Measures BPE-closed RU+EN+Code vocabulary pruning savings & decode speedup.
  4. Runs live Russian/English generation + Russian 4K..32K Needle-in-a-Haystack
     comparing Pre-RoPE Semantic BSA vs Exact Full attention apples-to-apples.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

OMEGA_DIR = Path(__file__).resolve().parents[1]
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

import mlx.core as mx
from tokenizers import Tokenizer

from transplants.gorynych_qwen import (
    GorynychQwen,
    load_qwen35_into_gorynych,
    save_gorynych_checkpoint,
)


def compute_ru_en_bpe_keep_ids(tokenizer_path: Path, vocab_size: int) -> tuple[list[int], dict]:
    """Compute BPE-closed RU+EN+Code token IDs (preserves all special tokens, bytes, and merge ancestors)."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    raw = json.loads(tokenizer_path.read_text())
    added = {int(a["id"]) for a in raw.get("added_tokens", [])}
    vocab: dict[str, int] = raw["model"]["vocab"]
    id_to_piece = {idx: piece for piece, idx in vocab.items()}

    def is_ru_en_code_id(tid: int) -> bool:
        if tid in added or tid < 256:
            return True
        s = tok.decode([tid], skip_special_tokens=False)
        if not s:
            return True
        for ch in s:
            o = ord(ch)
            if o < 128 or (0x0400 <= o <= 0x04FF) or ch in "«»—–…№§±×÷≤≥≠≈°₽€£•“”‘’":
                continue
            return False
        return True

    keep_pieces: set[str] = set()
    keep_ids: set[int] = set()
    for tid in range(vocab_size):
        if is_ru_en_code_id(tid):
            keep_ids.add(tid)
            if tid in id_to_piece:
                keep_pieces.add(id_to_piece[tid])

    # BPE merge closure: if merged piece is kept, ensure both parent pieces are kept too
    merges = raw["model"].get("merges", [])
    merge_parents: dict[str, tuple[str, str]] = {}
    for m in merges:
        a, b = m if isinstance(m, list) else m.split(" ", 1)
        merge_parents[a + b] = (a, b)

    stack = list(keep_pieces)
    while stack:
        p = stack.pop()
        if p in merge_parents:
            a, b = merge_parents[p]
            for parent in (a, b):
                if parent not in keep_pieces and parent in vocab:
                    keep_pieces.add(parent)
                    keep_ids.add(vocab[parent])
                    stack.append(parent)

    sorted_ids = sorted(i for i in keep_ids if i < vocab_size)
    old_to_new = {old: new for new, old in enumerate(sorted_ids)}

    # Build valid pruned tokenizer JSON (with filtered vocab, merges, and remapped added_tokens)
    new_vocab = {piece: old_to_new[idx] for piece, idx in vocab.items() if idx in old_to_new}
    new_merges = []
    for m in merges:
        a, b = m if isinstance(m, list) else m.split(" ", 1)
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            new_merges.append(m)
    new_added = []
    for a in raw.get("added_tokens", []):
        oid = int(a["id"])
        if oid in old_to_new:
            item = dict(a)
            item["id"] = old_to_new[oid]
            new_added.append(item)

    pruned_raw = dict(raw)
    pruned_raw["model"] = dict(raw["model"])
    pruned_raw["model"]["vocab"] = new_vocab
    pruned_raw["model"]["merges"] = new_merges
    pruned_raw["added_tokens"] = new_added
    return sorted_ids, pruned_raw


def verify_parity(model: GorynychQwen) -> tuple[float, float]:
    ids = mx.array([[10, 42, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]], dtype=mx.int32)
    logits_pre, _ = model(ids, cache=None)
    mx.eval(logits_pre)

    cache = model.init_cache(1, dtype=mx.bfloat16)
    outs = []
    for t in range(ids.shape[1]):
        lt, cache = model(ids[:, t : t + 1], cache)
        outs.append(lt)
    logits_dec = mx.concatenate(outs, axis=1)
    mx.eval(logits_dec)
    diff = mx.abs(logits_pre.astype(mx.float32) - logits_dec.astype(mx.float32))
    return float(mx.max(diff).item()), float(mx.mean(diff).item())


def generate_text(model: GorynychQwen, tok: Tokenizer, prompt: str, max_new: int = 64) -> tuple[str, float]:
    ids = tok.encode(prompt).ids
    eos_ids = {i for s in ("<|endoftext|>", "<|im_end|>") if (i := tok.token_to_id(s)) is not None}
    cache = model.init_cache(1, dtype=mx.bfloat16)
    logits, cache = model(mx.array([ids], dtype=mx.int32), cache)
    mx.eval(logits)
    nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
    gen = []
    t0 = time.perf_counter()
    for _ in range(max_new):
        tid = int(nxt.item())
        if tid in eos_ids:
            break
        gen.append(tid)
        logits, cache = model(nxt, cache)
        nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
    dt = time.perf_counter() - t0
    return tok.decode(gen), len(gen) / max(dt, 1e-6)


def run_russian_niah(
    model: GorynychQwen,
    tok: Tokenizer,
    target_len: int,
    label: str,
    chunk_size: int = 2048,
) -> tuple[bool, float, float, str]:
    filler_ru = (
        "Осенью в старом парке ветер медленно перебирает золотые листья кленов и лип, "
        "а по узким гравийным дорожкам прогуливаются редкие прохожие с зонтами и горячим чаем. "
        "Над рекой поднимается легкий утренний туман, скрывая дальний берег и старый каменный мост. "
        "В городской библиотеке на тихих полках хранятся сотни томов по истории, физике и астрономии. "
    )
    needle_ru = "ВАЖНЫЙ ФАКТ: секретный код доступа к серверу «Горыныч» — 749281. Запомни это число точно.\n"
    question_ru = "\nВопрос: какой секретный код доступа к серверу «Горыныч» был указан в тексте выше?\nОтвет: секретный код доступа — "

    filler_ids = tok.encode(filler_ru).ids
    needle_ids = tok.encode(needle_ru).ids
    q_ids = tok.encode(question_ru).ids

    n_prefix = int(target_len * 0.10)
    n_suffix = max(0, target_len - n_prefix - len(needle_ids) - len(q_ids))

    def tile(n: int) -> list[int]:
        out: list[int] = []
        while len(out) < n:
            out.extend(filler_ids)
        return out[:n]

    ids = tile(n_prefix) + needle_ids + tile(n_suffix) + q_ids
    L = len(ids)
    dist = L - n_prefix

    cache = model.init_cache(1, dtype=mx.bfloat16)
    t_pre0 = time.perf_counter()
    for s in range(0, L, chunk_size):
        part = mx.array([ids[s : min(s + chunk_size, L)]], dtype=mx.int32)
        logits, cache = model(part, cache)
        mx.eval(logits)
    t_pre = time.perf_counter() - t_pre0

    gen = []
    nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
    t_dec0 = time.perf_counter()
    for _ in range(16):
        gen.append(int(nxt.item()))
        logits, cache = model(nxt, cache)
        nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
    t_dec = time.perf_counter() - t_dec0

    ans = tok.decode(gen)
    hit = "749281" in ans
    pre_tps = L / max(t_pre, 1e-6)
    dec_tps = 16 / max(t_dec, 1e-6)
    print(
        f"  [{label:14s}] L={L:5d} (dist={dist:5d}) | prefill={pre_tps:6.0f} tok/s "
        f"| decode={dec_tps:5.1f} tok/s | HIT={str(hit):5s} | out={ans.strip()[:45]!r}"
    )
    return hit, pre_tps, dec_tps, ans


def main() -> None:
    ROOT_DIR = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Surgical Qwen3.5 -> Gorynych v2 Transplant & Benchmark")
    p.add_argument("--donor", type=Path, default=ROOT_DIR / "data/donors/qwen35_08b")
    p.add_argument("--bsa-top-blocks", type=int, default=32)
    p.add_argument("--bsa-window", type=int, default=1024)
    p.add_argument("--niah-lens", type=int, nargs="*", default=[4096, 8192, 16384, 32768])
    p.add_argument("--with-gorynych-heads", action="store_true", help="Enable zero-init Butterfly-2 MoE + Layer-2 PLE")
    p.add_argument("--test-pruning", action="store_true", help="Verify BPE-closed RU+EN+Code pruning & round-trip")
    p.add_argument("--export-pruned-dir", type=Path, default=None, help="Export RU+EN pruned checkpoint + tokenizer")
    args = p.parse_args()

    if args.export_pruned_dir is not None:
        raw_cfg = json.loads((args.donor / "config.json").read_text())
        tc = raw_cfg.get("text_config", raw_cfg)
        V_full = int(tc["vocab_size"])
        keep_ids, pruned_json = compute_ru_en_bpe_keep_ids(args.donor / "tokenizer.json", V_full)
        pruned_tok = Tokenizer.from_str(json.dumps(pruned_json))
        sample = "Привет, «Горыныч»! def fib(n): return n if n < 2 else fib(n-1) + fib(n-2) # 749281"
        assert pruned_tok.decode(pruned_tok.encode(sample).ids) == sample
        model_exp = load_qwen35_into_gorynych(
            args.donor,
            bsa_top_blocks=args.bsa_top_blocks,
            bsa_window=args.bsa_window,
            enable_butterfly_moe=args.with_gorynych_heads,
            ple_layer=2 if args.with_gorynych_heads else -1,
            keep_token_ids=keep_ids,
        )
        save_gorynych_checkpoint(model_exp, args.export_pruned_dir, tokenizer_json=pruned_json)
        print(f"Exported pruned Gorynych ({V_full:,} -> {len(keep_ids):,} vocab) to {args.export_pruned_dir}")
        return

    tok = Tokenizer.from_file(str(args.donor / "tokenizer.json"))
    ple_layer = 2 if args.with_gorynych_heads else -1

    print(f"Loading donor {args.donor} -> Gorynych v2 (BSA top={args.bsa_top_blocks}, W={args.bsa_window}, "
          f"MoE={args.with_gorynych_heads}, PLE={ple_layer})...")
    model_bsa = load_qwen35_into_gorynych(
        args.donor,
        bsa_top_blocks=args.bsa_top_blocks,
        bsa_window=args.bsa_window,
        enable_butterfly_moe=args.with_gorynych_heads,
        ple_layer=ple_layer,
    )
    max_d, mean_d = verify_parity(model_bsa)
    print(f"Step-0 Parity (Prefill vs Metal StepDelta): max_diff={max_d:.4f}, mean_diff={mean_d:.5f}")

    for lang, prompt in [
        ("RU", "Кратко объясни простыми словами, что такое фотосинтез:\n"),
        ("EN", "In one short paragraph, explain how a hash table achieves O(1) lookup:\n"),
    ]:
        out, tps = generate_text(model_bsa, tok, prompt, max_new=48)
        print(f"[{lang} | {tps:.1f} tok/s] {out.strip()!r}")

    if args.test_pruning:
        print("\n=== BPE-Closed RU+EN+Code Vocab Pruning ===")
        V_full = model_bsa.cfg.vocab_size
        D = model_bsa.cfg.d_model
        keep_ids, pruned_json = compute_ru_en_bpe_keep_ids(args.donor / "tokenizer.json", V_full)
        pruned_tok = Tokenizer.from_str(json.dumps(pruned_json))
        sample_ru = "Привет, «Горыныч»! def fib(n): return n if n < 2 else fib(n-1) + fib(n-2) # 749281"
        rt = pruned_tok.decode(pruned_tok.encode(sample_ru).ids)
        assert rt == sample_ru, f"Round-trip mismatch: {rt!r} != {sample_ru!r}"
        saved_p = (V_full - len(keep_ids)) * D / 1e6
        print(f"Vocab: {V_full:,} -> {len(keep_ids):,} (BPE-closed, round-trip EXACT!) | Saved {saved_p:.1f}M params ({saved_p*2:.1f} MB BF16)")
        model_pruned = load_qwen35_into_gorynych(
            args.donor,
            bsa_top_blocks=args.bsa_top_blocks,
            bsa_window=args.bsa_window,
            enable_butterfly_moe=args.with_gorynych_heads,
            ple_layer=ple_layer,
            keep_token_ids=keep_ids,
        )
        out_p, tps_p = generate_text(model_pruned, pruned_tok, "Кратко объясни, что такое фотосинтез:\n", max_new=48)
        print(f"[Pruned RU | {tps_p:.1f} tok/s] {out_p.strip()!r}")
        del model_pruned
        mx.clear_cache()

    if args.niah_lens:
        print("\n=== Apples-to-Apples Russian NIAH (Needle at 10% depth, Pre-RoPE BSA vs Exact Full) ===")
        for L in args.niah_lens:
            run_russian_niah(model_bsa, tok, L, f"BSA W=1K+{args.bsa_top_blocks}b")
        del model_bsa
        mx.clear_cache()
        model_exact = load_qwen35_into_gorynych(
            args.donor,
            bsa_top_blocks=0,
            enable_butterfly_moe=args.with_gorynych_heads,
            ple_layer=ple_layer,
        )
        for L in args.niah_lens:
            run_russian_niah(model_exact, tok, L, "Exact Full")


if __name__ == "__main__":
    main()
