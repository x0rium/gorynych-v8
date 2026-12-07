#!/usr/bin/env python3
"""One-Command Apple Silicon MLX Demo for «Gorynych-v8-0.5B-Agent-1M» (0% RoPE).

Demonstrates in < 1.8 GB total RAM (or ~4.5 GB at 1,000,000 tokens):
  - `--mode mcp`:  Live held-out MCP Tool-Calling + lossless MTP-2 speculative decoding speed
  - `--mode niah`: 100%-unique unseen-haystack Exact Generative NIAH (`16K / 64K / 262K / 1,000,000`)
  - `--mode all`:  Fast ~12-second combined showcase (MCP + MTP-2 + 64K Exact NIAH)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx
import mlx.nn as nn
from tokenizers import Tokenizer

from hydra_omega.model import Gorynych, OmegaConfig


_UNSEEN_TOPICS = [
    "Subterranean limestone caves accumulate calcite stalactites at fractions of a millimeter per century.",
    "Renaissance violin luthiers seasoned spruce soundboards in dry Alpine workshops for decades.",
    "Boreal peatlands lock vast reserves of organic carbon beneath permafrost moss layers.",
    "Deep-sea hydrothermal vents support chemosynthetic tube worms without any sunlight.",
    "Medieval astronomical clocks tracked lunar phases using hand-cut brass gear trains.",
    "Nomadic herders on the Mongolian steppe relocate felt yurts ahead of autumn blizzards.",
    "Volcanic obsidian blades fractured along conchoidal planes for ancient maritime trade.",
    "Polynesian wayfinders navigated open Pacific swells by reading star risings and wave refraction.",
]


def load_model(ckpt_dir: Path, quant_bits: int = 0) -> tuple[Gorynych, Tokenizer, int]:
    with open(ckpt_dir / "config.json") as f:
        cfg_d = json.load(f)
    valid = {k: v for k, v in cfg_d.items() if k in OmegaConfig.__dataclass_fields__}
    for k in ("conv_taps", "givens_layers", "titans_layers"):
        if k in valid and isinstance(valid[k], list):
            valid[k] = tuple(valid[k])
    model = Gorynych(OmegaConfig(**valid))
    model.load_weights(str(ckpt_dir / "model.safetensors"), strict=True)
    if quant_bits > 0:
        nn.quantize(model, group_size=64, bits=quant_bits)
    mx.eval(model.parameters())
    tok = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<｜end▁of▁sentence｜>")
    assert eos_id is not None
    return model, tok, eos_id


def _eval_cache(caches) -> None:
    arrs = []
    for c in caches:
        for attr in ("S", "ring", "W1", "W2", "M1", "M2", "tail_k", "tail_v", "k", "v", "canon_a", "canon_c"):
            val = getattr(c, attr, None)
            if isinstance(val, mx.array):
                arrs.append(val)
    if arrs:
        mx.eval(*arrs)


def generate_greedy(model: Gorynych, tok: Tokenizer, prompt_ids: list[int], eos_id: int, max_new: int = 72) -> tuple[str, float]:
    cache = model.init_cache(batch_size=1, dtype=mx.bfloat16)
    h, cache = model.forward_hidden(mx.array([prompt_ids], dtype=mx.int32), cache)
    nxt = mx.argmax(model._project_logits(h[:, -1:, :]), axis=-1).astype(mx.int32)
    mx.eval(nxt)
    out = []
    t0 = time.perf_counter()
    for _ in range(max_new):
        tid = int(nxt.item())
        if tid == eos_id:
            break
        out.append(tid)
        h, cache = model.forward_hidden(nxt, cache)
        nxt = mx.argmax(model._project_logits(h[:, -1:, :]), axis=-1).astype(mx.int32)
        mx.eval(nxt)
    dt = time.perf_counter() - t0
    del cache
    return tok.decode(out), len(out) / max(dt, 1e-6)


def run_mcp_demo(model: Gorynych, tok: Tokenizer, eos_id: int, eval_jsonl: Path) -> None:
    print("\n" + "=" * 92)
    print("  [1] LIVE MCP TOOL-CALLING + LOSSLESS MTP-2 SPECULATIVE DECODING")
    print("=" * 92)
    if not eval_jsonl.exists():
        print(f"  (Skipping held-out Toucan MCP tasks: {eval_jsonl} not found)")
        return
    rows = [json.loads(l) for l in open(eval_jsonl)]
    for idx in (0, 3, 4):
        t = rows[idx]
        q = t["prompt"].split("<｜User｜>")[-1].replace("<｜Assistant｜>", "").strip()
        pred, tps = generate_greedy(model, tok, tok.encode(t["prompt"]).ids, eos_id, max_new=64)
        print(f"\n  Task #{idx} | USER: {q[:120]}...")
        print(f"    MODEL ({tps:5.1f} tok/s): {pred}")
        print(f"    GOLD                : {json.dumps(t['gold_tool'], ensure_ascii=False)}")

    # Lossless MTP-2 speed benchmark on real MCP prompt
    p_mcp = tok.encode(rows[1]["prompt"]).ids
    mtp = model.benchmark_speculative_decode(p_mcp, n_tokens=32)
    print(
        f"\n  [MTP-2 Lossless Speedup] Greedy={mtp['base_tps']:.1f} tok/s -> "
        f"MTP-{mtp['draft_k']}={mtp['spec_tps']:.1f} tok/s ({mtp['speedup']:.2f}x, "
        f"accept={mtp['mean_accept']:.2f}/3.0, exact_match={mtp['exact_match']})"
    )
    print(f"  Memory: Active={mx.get_active_memory()/1e9:.2f} GB | Cache={mx.get_cache_memory()/1e9:.2f} GB")


def run_niah_demo(model: Gorynych, tok: Tokenizer, eos_id: int, length: int, rec_scale: float | None = None) -> None:
    # Auto-select closed-form 0%-RoPE Log-Recency Scaling: 1.0 up to 64K (raw weights!), 0.25 for 256K-1M
    if rec_scale is None:
        rec_scale = 1.0 if length <= 65536 else 0.25

    saved = {}
    if rec_scale != 1.0:
        for li in (3, 7, 11):
            mem = model.layers[li].memory
            saved[li] = mem.recency_slope
            rec_raw = nn.softplus(mem.recency_slope.astype(mx.float32))
            inv = mx.log(mx.maximum(mx.expm1(mx.maximum(rec_raw * rec_scale, 1e-5)), 1e-6))
            mem.recency_slope = inv.astype(mem.recency_slope.dtype)
        mx.eval(model.parameters())

    code = "624819" if length >= 500_000 else ("905173" if length >= 200_000 else ("381946" if length >= 60_000 else "749281"))
    vault = "borealis" if length >= 500_000 else ("orion" if length >= 200_000 else ("aegis" if length >= 60_000 else "helios"))

    head = (
        "<｜begin▁of▁sentence｜>You are a precise assistant. Answer using ONLY the provided context. "
        "If the context does not contain the answer, reply 'Unanswerable'.\n\nContext:\n"
    )
    needle = f"\n\nThe secret passcode for vault {vault} is {code}.\n\n"
    tail = f"\n\n<｜User｜>What is the secret passcode for vault {vault}?<｜Assistant｜>"
    h_ids, n_ids, t_ids = tok.encode(head).ids, tok.encode(needle).ids, tok.encode(tail).ids
    body = max(1024, length - len(h_ids) - len(n_ids) - len(t_ids))
    n_pre = int(body * 0.10)  # Planted at 10% depth (90% distance back!)

    r = random.Random(777000 + length)
    hay = []
    idx = 400000
    while len(hay) < body:
        lines = [f"Entry {idx + k}: {r.choice(_UNSEEN_TOPICS)} [doc-{r.randint(10000,99999)}, c.{r.randint(1800,2026)}]" for k in range(250)]
        idx += 250
        hay.extend(tok.encode("\n".join(lines) + "\n").ids)
    hay = hay[:body]
    ids = h_ids + hay[:n_pre] + n_ids + hay[n_pre:body] + t_ids
    L_act = len(ids)
    dist = L_act - len(h_ids) - n_pre

    print("\n" + "=" * 92)
    print(f"  [2] 100%-UNIQUE UNSEEN-HAYSTACK ZERO-SHOT NIAH | L={L_act:,d} tokens (rec_scale={rec_scale:.2f})")
    print("=" * 92)
    cache = model.init_cache(batch_size=1, dtype=mx.bfloat16)
    t0 = time.perf_counter()
    next_mark = max(65536, L_act // 4)
    for s in range(0, L_act, 2048):
        h, cache = model.forward_hidden(mx.array([ids[s : s + 2048]], dtype=mx.int32), cache)
        mx.eval(h)
        _eval_cache(cache)
        if L_act >= 200_000 and s + 2048 >= next_mark:
            print(f"  ... prefill {min(s+2048, L_act):9,d}/{L_act:,d} ({time.perf_counter()-t0:5.1f}s) | Active={mx.get_active_memory()/1e9:.2f}GB Cache={mx.get_cache_memory()/1e9:.2f}GB", flush=True)
            next_mark += max(65536, L_act // 4)
    t_pre = time.perf_counter() - t0

    nxt = mx.argmax(model._project_logits(h[:, -1:, :]), axis=-1).astype(mx.int32)
    mx.eval(nxt)
    gen = []
    t_d0 = time.perf_counter()
    for _ in range(16):
        tid = int(nxt.item())
        if tid == eos_id:
            break
        gen.append(tid)
        h, cache = model.forward_hidden(nxt, cache)
        nxt = mx.argmax(model._project_logits(h[:, -1:, :]), axis=-1).astype(mx.int32)
        mx.eval(nxt)
    t_dec = time.perf_counter() - t_d0
    ans = tok.decode(gen).strip()

    print(f"  Needle Distance : {dist:,d} tokens back (10% depth)")
    print(f"  Generated Answer: {ans!r}  |  Gold: {code!r}  |  Exact Match: {ans == code}")
    print(f"  Speed           : Prefill {L_act/t_pre:,.0f} tok/s ({t_pre:.1f}s) | Decode {len(gen)/max(t_dec,1e-6):.1f} tok/s")
    print(f"  Memory          : Active={mx.get_active_memory()/1e9:.2f} GB | Cache={mx.get_cache_memory()/1e9:.2f} GB")

    for li, old_r in saved.items():
        model.layers[li].memory.recency_slope = old_r
    del cache
    mx.clear_cache()


def main():
    mx.set_cache_limit(256 * 1024 * 1024)  # Hard 256 MB Metal pool cap (prevents 65 GB macOS pool bloat!)
    ap = argparse.ArgumentParser(description="One-command live Apple Silicon demo for Gorynych-v8-0.5B-Agent-1M")
    ap.add_argument("--ckpt", type=str, default=str(Path(__file__).resolve().parent / "checkpoints/gorynych_v8_500m_agent1m_4k"))
    ap.add_argument("--hf-repo", type=str, default="", help="Optional HuggingFace repo ID to auto-download (e.g. x0rium/Gorynych-v8-0.5B-Agent-1M)")
    ap.add_argument("--mode", type=str, choices=("all", "mcp", "niah"), default="all")
    ap.add_argument("--length", type=int, default=65536, help="Context length for --mode niah/all (e.g. 16384, 65536, 262144, 1000000)")
    ap.add_argument("--rec-scale", type=float, default=None, help="Optional 0%-RoPE log-recency scale override (auto: 1.0 <=64K, 0.25 >64K)")
    ap.add_argument("--quant-bits", type=int, default=0, help="0=BF16 (1.03 GB), 4=4-bit MLX (0.72 GB)")
    args = ap.parse_args()

    if args.hf_repo:
        from huggingface_hub import snapshot_download
        ckpt_dir = Path(snapshot_download(repo_id=args.hf_repo))
    else:
        ckpt_dir = Path(args.ckpt)
    t0 = time.perf_counter()
    model, tok, eos_id = load_model(ckpt_dir, quant_bits=args.quant_bits)
    tag = f"{args.quant_bits}-bit" if args.quant_bits > 0 else "BF16"
    print(f"[Gorynych v8-0.5B] Loaded {ckpt_dir.name} ({tag}) strictly (518/518 keys) in {time.perf_counter()-t0:.2f}s | Active RAM={mx.get_active_memory()/1e9:.2f} GB")

    eval_jsonl = Path(__file__).resolve().parent / "data_agent1m/rlvr_eval.jsonl"
    if args.mode in ("all", "mcp"):
        run_mcp_demo(model, tok, eos_id, eval_jsonl)
    if args.mode in ("all", "niah"):
        run_niah_demo(model, tok, eos_id, length=args.length, rec_scale=args.rec_scale)


if __name__ == "__main__":
    main()
