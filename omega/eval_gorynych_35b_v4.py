#!/usr/bin/env python3
"""Honest Zero-Shot IQ (ARC-E, ARC-C, PIQA, HellaSwag) + State Tracking + Live ChatML Comparison:
Stock Qwen4-35B-4bit vs Горыныч 35B-A3B v4 (10,240x Padé-SwiGLU + Butterfly-2 + Residual DeltaProduct-2)!
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from hydra_omega.gorynych_qwen4 import Gorynych35B, load_gorynych_35b
from run_gorynych_35b import format_chat, generate
from train_gorynych_35b_v4 import eval_state_tracking

OMEGA_DIR = Path(__file__).resolve().parent
ROOT_DIR = OMEGA_DIR.parent


def _score_continuation(model: Gorynych35B, ctx_ids: list[int], cont_ids: list[int]) -> float:
    """Normalized log-likelihood (lm-eval acc_norm) of continuation tokens given context."""
    full = mx.array([ctx_ids + cont_ids], dtype=mx.int32)
    lg, _ = model(full[:, :-1])
    start = len(ctx_ids) - 1
    c_lg = lg[:, start : start + len(cont_ids), :].astype(mx.float32)
    c_tgt = mx.array([cont_ids], dtype=mx.int32)
    nll = float(mx.mean(nn.losses.cross_entropy(c_lg, c_tgt)).item())
    return -nll


def eval_mc_task(model: Gorynych35B, tok: Tokenizer, items: list[tuple[str, list[str], int]]) -> float:
    correct = 0
    for ctx, choices, label in items:
        c_ids = tok.encode(ctx).ids
        scores = []
        for ch in choices:
            # Tokenize with leading space cleanly
            ch_ids = tok.encode(" " + ch.strip()).ids
            scores.append(_score_continuation(model, c_ids, ch_ids))
        if int(max(range(len(scores)), key=lambda i: scores[i])) == label:
            correct += 1
    mx.clear_cache()
    return correct / max(len(items), 1)


def load_eval_suite(limit: int = 80) -> dict[str, list[tuple[str, list[str], int]]]:
    ev_dir = ROOT_DIR / "data" / "evals"
    suite: dict[str, list[tuple[str, list[str], int]]] = {}

    for name, fname in [("ARC-Easy", "arc_easy_test.parquet"), ("ARC-Chal", "arc_challenge_test.parquet")]:
        tbl = pq.read_table(ev_dir / fname).to_pylist()[:limit]
        items = []
        for row in tbl:
            q = f"Question: {row['question']}\nAnswer:"
            ch = row["choices"]["text"]
            labs = row["choices"]["label"]
            ans = labs.index(row["answerKey"]) if row["answerKey"] in labs else 0
            items.append((q, ch, ans))
        suite[name] = items

    tbl = pq.read_table(ev_dir / "piqa_val.parquet").to_pylist()[:limit]
    suite["PIQA"] = [(f"Question: {r['goal']}\nAnswer:", [r["sol1"], r["sol2"]], int(r["label"])) for r in tbl]

    tbl = pq.read_table(ev_dir / "hellaswag_val.parquet").to_pylist()[:limit]
    suite["HellaSwag"] = [
        (f"{r['ctx']}", list(r["endings"]), int(r["label"]))
        for r in tbl
        if str(r.get("label", "")).isdigit()
    ]
    return suite


def evaluate_config(
    label: str,
    donor: Path,
    tok: Tokenizer,
    suite: dict[str, list[tuple[str, list[str], int]]],
    upgrades_path: Path | None = None,
    use_pade_glu: bool = False,
    use_dp2: bool = False,
    butterfly_layers: int = 0,
    check_eagle: bool = False,
) -> dict[str, float]:
    print("\n" + "=" * 86)
    print(f"EVALUATING: {label}")
    print("=" * 86, flush=True)
    model = load_gorynych_35b(
        donor,
        bsa_int8_paged=True,
        ttt_butterfly_layers=butterfly_layers,
        ttt_dtype=mx.float32,
        n_mtp_heads=2 if check_eagle else 0,
        use_pade_glu=use_pade_glu,
        pade_groups=4,
        use_deltaproduct_2=use_dp2,
        dp2_rank=64,
        eagle_fusion=check_eagle,
        upgrades_path=upgrades_path,
    )

    scores: dict[str, float] = {}
    t0 = time.perf_counter()
    for tname, items in suite.items():
        acc = eval_mc_task(model, tok, items)
        scores[tname] = acc * 100.0
        print(f"  {tname:<12}: {acc * 100:5.1f}% ({len(items)} Qs)", flush=True)
    st_acc, st_nll = eval_state_tracking(model, tok, n_tasks=24)
    scores["StateTrack"] = st_acc * 100.0
    avg_iq = sum(scores[k] for k in ("ARC-Easy", "ARC-Chal", "PIQA", "HellaSwag")) / 4.0
    print(
        f"  StateTrack  : {st_acc * 100:5.1f}% (nll={st_nll:.3f}) | AVG-4-IQ = {avg_iq:.2f}% ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # Live ChatML sanity (RU + Code)
    for tag, user_q in [
        ("RU", "Кто написал «Евгения Онегина» и в чём его главная идея? Ответь в 2 предложениях."),
        ("Code", "Напиши функцию на Python `is_prime(n: int) -> bool` и кратко укажи её сложность."),
    ]:
        txt, pre_tps, dec_tps = generate(model, tok, format_chat(user_q), max_new=96)
        print(f"  [{tag} @ {dec_tps:4.1f} t/s]: {txt.strip()[:260]!r}", flush=True)

    if check_eagle:
        eos_ids = {i for s in ("<|endoftext|>", "<|im_end|>") if (i := tok.token_to_id(s)) is not None}
        p = format_chat("Напиши функцию на Python для быстрого поиска простых чисел решетом Эратосфена.")
        p_ids = tok.encode(p).ids
        b_txt, _, b_tps = generate(model, tok, p, max_new=96)
        s_ids, st = model.speculative_generate(p_ids, max_new_tokens=96, draft_k=1, eos_ids=eos_ids)
        s_txt = tok.decode(s_ids)
        # Find exact first mismatch position if any
        b_ids = tok.encode(b_txt).ids
        first_diff = next((i for i, (a, b) in enumerate(zip(b_ids, s_ids)) if a != b), None)
        print(
            f"  [EAGLE-3 Check K=1] base={b_tps:.1f} t/s, spec={st['tps']:.1f} t/s, acc={st['mean_accept']:.2f}, "
            f"exact={b_txt == s_txt}, first_diff_tok={first_diff}",
            flush=True,
        )
        if first_diff is not None:
            print(f"    base[{first_diff}:]: {tok.decode(b_ids[first_diff:first_diff+12])!r}")
            print(f"    spec[{first_diff}:]: {tok.decode(s_ids[first_diff:first_diff+12])!r}")

    del model
    mx.clear_cache()
    return scores


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--donor", type=Path, default=ROOT_DIR / "data/donors/qwen4_35b_4bit")
    p.add_argument("--limit", type=int, default=60)
    args = p.parse_args()

    tok = Tokenizer.from_file(str(args.donor / "tokenizer.json"))
    suite = load_eval_suite(limit=args.limit)

    s0 = evaluate_config("0. Stock Qwen4-35B-A3B-4bit (Baseline)", args.donor, tok, suite)
    s1 = evaluate_config(
        "1. Горыныч 35B-A3B + Stage 1 (10,240x Padé-SwiGLU + 4x Butterfly-2)",
        args.donor, tok, suite,
        upgrades_path=args.donor / "gorynych_35b_v4_stage1_pade.safetensors",
        use_pade_glu=True, butterfly_layers=4,
    )
    s2 = evaluate_config(
        "2. Горыныч 35B-A3B v4 Full (+ Residual DeltaProduct-2 + EAGLE-3)",
        args.donor, tok, suite,
        upgrades_path=args.donor / "gorynych_35b_v4_upgrades.safetensors",
        use_pade_glu=True, use_dp2=True, butterfly_layers=4, check_eagle=True,
    )

    print("\n" + "=" * 86)
    print("FINAL HONEST ZERO-SHOT IQ + STATE TRACKING SUMMARY")
    print("=" * 86)
    hdr = f"{'Config':<42} | {'ARC-E':>6} | {'ARC-C':>6} | {'PIQA':>6} | {'Hella':>6} | {'AVG-4':>6} | {'State':>6}"
    print(hdr)
    print("-" * len(hdr))
    for name, sc in [("Stock Qwen4-35B-4bit", s0), ("+ Stage 1 (Padé-SwiGLU + Butterfly)", s1), ("+ Stage 2 (DeltaProduct-2 + EAGLE-3)", s2)]:
        avg = sum(sc[k] for k in ("ARC-Easy", "ARC-Chal", "PIQA", "HellaSwag")) / 4.0
        print(f"{name:<42} | {sc['ARC-Easy']:5.1f}% | {sc['ARC-Chal']:5.1f}% | {sc['PIQA']:5.1f}% | {sc['HellaSwag']:5.1f}% | {avg:5.2f}% | {sc['StateTrack']:5.1f}%")


if __name__ == "__main__":
    main()
