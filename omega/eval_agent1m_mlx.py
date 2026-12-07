#!/usr/bin/env python3
"""Local Apple Silicon MLX Benchmark & Showcase for «Горыныч v8-0.5B-Agent-1M».

Evaluates ANY PyTorch/MLX checkpoint (`518/518` exact keys, BF16 or 4-bit quantized) on:
  1. Held-out 320-task Agent-1M benchmark (`rlvr_eval.jsonl`: 120 MCP Tool-Calls + 200 Long-Context QA/RULER)
  2. Lossless `MTP-2` speculative decoding wall-clock speed (`tok/s`, `mean_accept`, `exact_match=True`)
  3. Live qualitative samples of MCP Tool-Calling + Long-Context Retrieval!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx
import mlx.nn as nn
from tokenizers import Tokenizer

import importlib.util
from hydra_omega.model import Gorynych, OmegaConfig

_v_spec = importlib.util.spec_from_file_location("verifiers", Path(__file__).resolve().parent / "torch_v8/verifiers.py")
_v_mod = importlib.util.module_from_spec(_v_spec)
_v_spec.loader.exec_module(_v_mod)
score_task = _v_mod.score_task


def load_gorynych_mlx(ckpt_dir: Path, quant_bits: int = 0, quant_group: int = 64) -> tuple[Gorynych, Tokenizer]:
    with open(ckpt_dir / "config.json") as f:
        cfg_d = json.load(f)
    valid = {k: v for k, v in cfg_d.items() if k in OmegaConfig.__dataclass_fields__}
    for k in ("conv_taps", "givens_layers", "titans_layers"):
        if k in valid and isinstance(valid[k], list):
            valid[k] = tuple(valid[k])
    cfg = OmegaConfig(**valid)
    model = Gorynych(cfg)
    model.load_weights(str(ckpt_dir / "model.safetensors"), strict=True)
    if quant_bits > 0:
        nn.quantize(model, group_size=quant_group, bits=quant_bits)
    mx.eval(model.parameters())
    tok = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    return model, tok


def greedy_generate_mlx(model: Gorynych, prompt_ids: list[int], eos_id: int, max_new: int = 80) -> list[int]:
    dt = model.tok_emb.weight.dtype if hasattr(model.tok_emb, "weight") else mx.bfloat16
    if dt not in (mx.float16, mx.bfloat16, mx.float32):
        dt = mx.bfloat16
    cache = model.init_cache(batch_size=1, dtype=dt)
    # Use forward_hidden + last-token projection so prefill NEVER materializes [1, T, 129280] (~1 GB)!
    h, cache = model.forward_hidden(mx.array([prompt_ids], dtype=mx.int32), cache)
    lg = model._project_logits(h[:, -1:, :])
    nxt = mx.argmax(lg, axis=-1).astype(mx.int32)
    mx.eval(nxt)
    out = []
    for _ in range(max_new):
        tid = int(nxt.item())
        out.append(tid)
        if tid == eos_id:
            break
        h, cache = model.forward_hidden(nxt, cache)
        lg = model._project_logits(h[:, -1:, :])
        nxt = mx.argmax(lg, axis=-1).astype(mx.int32)
        mx.eval(nxt)
    return out


def main():
    mx.set_cache_limit(512 * 1024 * 1024)  # Cap MLX Metal pool to 512 MB (default on 64 GB Mac is 65 GB!)
    ap = argparse.ArgumentParser(description="MLX Agent-1M Eval & Showcase")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--eval-jsonl", type=str, default=str(Path(__file__).resolve().parent / "data_agent1m/rlvr_eval.jsonl"))
    ap.add_argument("--max-tasks", type=int, default=320)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--quant-bits", type=int, default=0, help="0=BF16, 4=4-bit MLX (~320MB), 8=8-bit")
    ap.add_argument("--bench-mtp", action="store_true")
    ap.add_argument("--show-samples", type=int, default=4)
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt)
    t_ld = time.perf_counter()
    model, tok = load_gorynych_mlx(ckpt_dir, quant_bits=args.quant_bits)
    eos_id = tok.token_to_id("<｜end▁of▁sentence｜>")
    assert eos_id is not None
    q_tag = f"{args.quant_bits}-bit" if args.quant_bits > 0 else "BF16"
    print(f"[MLX] Loaded {ckpt_dir.name} ({q_tag}) strictly in {time.perf_counter()-t_ld:.2f}s | Active RAM={mx.get_active_memory()/1e9:.2f} GB", flush=True)

    tasks = [json.loads(l) for l in open(args.eval_jsonl)][: args.max_tasks]
    tc_n = tc_json = tc_name = tc_exact = 0
    tc_rew = 0.0
    lq_n = lq_exact = lq_cont = 0
    lq_rew = 0.0
    tot_gen_toks = 0
    samples_shown = {"tool_call": 0, "long_qa": 0}

    t0 = time.perf_counter()
    for idx, t in enumerate(tasks):
        p_ids = tok.encode(t["prompt"]).ids
        if len(p_ids) > 3950:
            continue
        gen = greedy_generate_mlx(model, p_ids, eos_id=eos_id, max_new=args.max_new)
        tot_gen_toks += len(gen)
        pred = tok.decode(gen)
        r, info = score_task(pred, t)

        if t["task_type"] == "tool_call":
            tc_n += 1
            tc_rew += r
            tc_json += int(info.get("valid_json", False))
            tc_name += int(info.get("name_match", False))
            tc_exact += int(info.get("exact_match", False))
        elif t["task_type"] == "long_qa":
            lq_n += 1
            lq_rew += r
            lq_exact += int(info.get("exact_match", False))
            lq_cont += int(info.get("contains_match", False))

        if samples_shown.get(t["task_type"], 99) < args.show_samples // 2:
            samples_shown[t["task_type"]] += 1
            print(f"\n--- Sample [{t['task_type']}/{t.get('source','')}] R={r:.2f} info={info} ---")
            print(f"  PRED: {pred[:220]!r}")
            if t["task_type"] == "tool_call":
                print(f"  GOLD: {t.get('gold_call', t.get('gold_calls'))}")
            else:
                print(f"  GOLD: {t.get('gold_answers')}")

        if (idx + 1) % 64 == 0:
            dt = time.perf_counter() - t0
            print(f"  ... {idx+1}/{len(tasks)} done ({dt:.1f}s, {tot_gen_toks/max(dt,1e-6):.1f} gen tok/s)", flush=True)

    dt = time.perf_counter() - t0
    res = {
        "ckpt": ckpt_dir.name,
        "dtype": q_tag,
        "ram_gb": round(mx.get_active_memory() / 1e9, 2),
        "tool_n": tc_n,
        "tool_valid_json": round(100.0 * tc_json / max(1, tc_n), 2),
        "tool_name_acc": round(100.0 * tc_name / max(1, tc_n), 2),
        "tool_exact_acc": round(100.0 * tc_exact / max(1, tc_n), 2),
        "tool_avg_reward": round(tc_rew / max(1, tc_n), 4),
        "long_n": lq_n,
        "long_exact_acc": round(100.0 * lq_exact / max(1, lq_n), 2),
        "long_contains_acc": round(100.0 * lq_cont / max(1, lq_n), 2),
        "long_avg_reward": round(lq_rew / max(1, lq_n), 4),
        "combined_score": round(0.5 * (tc_rew / max(1, tc_n) + lq_rew / max(1, lq_n)), 4),
        "eval_s": round(dt, 1),
    }

    if args.bench_mtp:
        p_ids = tok.encode(tasks[0]["prompt"]).ids[:256]
        mtp_res = model.benchmark_speculative_decode(p_ids, n_tokens=96)
        res["mtp"] = mtp_res

    print("\n" + "=" * 95)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("=" * 95)


if __name__ == "__main__":
    main()
