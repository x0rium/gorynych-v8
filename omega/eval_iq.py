"""Standard Zero-Shot Artificial IQ Evaluation Suite for HYDRA-Omega (lm-eval-harness methodology).

Evaluates any HYDRA-Omega checkpoint on:
  - HellaSwag (commonsense NLI, acc_norm)
  - ARC-Easy & ARC-Challenge (science/reasoning QA, acc_norm)
  - PIQA (physical commonsense reasoning, acc_norm)
  - LAMBADA OpenAI (long-range final-word prediction acc & ppl)
  - Real Needle-in-a-Haystack (passkey log-prob / exact match at 1K, 4K, 8K)

Compares directly against published Pythia-70M / GPT-2 124M / Pythia-160M baselines!
"""

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pyarrow.parquet as pq
import tiktoken

from generate import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "evals"


def score_choices_norm(model, enc, ctx: str, choices: list[str], n_loops: int | None = None) -> int:
    """Return index of highest length-normalized log-likelihood choice (exact lm-eval acc_norm)."""
    ctx_ids = enc.encode(ctx, disallowed_special=())
    seqs = []
    cont_ranges = []
    char_lens = []
    for ch in choices:
        full = enc.encode(ctx + ch, disallowed_special=())
        # Continuation starts where `full` diverges or at len(ctx_ids)
        start = min(len(ctx_ids), len(full) - 1)
        seqs.append(full)
        cont_ranges.append((start, len(full)))
        char_lens.append(max(1, len(ch.strip())))

    max_l = max(len(s) for s in seqs)
    B = len(seqs)
    arr = np.zeros((B, max_l), dtype=np.int32)
    for b, s in enumerate(seqs):
        arr[b, : len(s)] = s

    x = mx.array(arr[:, :-1], dtype=mx.int32)
    y = mx.array(arr[:, 1:], dtype=mx.int32)
    if n_loops is not None:
        logits, _ = model(x, n_loops=n_loops)
    else:
        logits, _ = model(x)
    # Per-token NLL: [B, max_l - 1]
    nll = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="none")
    mx.eval(nll)
    nll_np = np.array(nll)

    best_idx = 0
    best_score = -1e18
    for b, ((st, en), clen) in enumerate(zip(cont_ranges, char_lens)):
        # Target token at position p in `full` is predicted by logit at p - 1 -> nll index p - 1
        lo = max(0, st - 1)
        hi = max(lo + 1, en - 1)
        logprob = -float(np.sum(nll_np[b, lo:hi]))
        score = logprob / clen
        if score > best_score:
            best_score = score
            best_idx = b
    return best_idx


def eval_hellaswag(model, enc, limit: int = 500, n_loops: int | None = None) -> float:
    path = EVAL_DIR / "hellaswag_val.parquet"
    if not path.exists():
        return float("nan")
    tbl = pq.read_table(path).to_pydict()
    n = min(limit, len(tbl["ctx"]))
    correct = 0
    for i in range(n):
        ctx = tbl["ctx"][i]
        endings = [" " + e.strip() for e in tbl["endings"][i]]
        label = int(tbl["label"][i])
        if score_choices_norm(model, enc, ctx, endings, n_loops=n_loops) == label:
            correct += 1
    return 100.0 * correct / n


def eval_arc(model, enc, fname: str, limit: int = 500, n_loops: int | None = None) -> float:
    path = EVAL_DIR / fname
    if not path.exists():
        return float("nan")
    tbl = pq.read_table(path).to_pydict()
    n = min(limit, len(tbl["question"]))
    correct = 0
    for i in range(n):
        q = tbl["question"][i]
        ch = tbl["choices"][i]
        texts = [" " + t.strip() for t in ch["text"]]
        labels = ch["label"]
        ans_key = tbl["answerKey"][i]
        if ans_key not in labels:
            continue
        gold = labels.index(ans_key)
        ctx = f"Question: {q}\nAnswer:"
        if score_choices_norm(model, enc, ctx, texts, n_loops=n_loops) == gold:
            correct += 1
    return 100.0 * correct / n


def eval_piqa(model, enc, limit: int = 500, n_loops: int | None = None) -> float:
    path = EVAL_DIR / "piqa_val.parquet"
    if not path.exists():
        return float("nan")
    tbl = pq.read_table(path).to_pydict()
    n = min(limit, len(tbl["goal"]))
    correct = 0
    for i in range(n):
        ctx = f"Question: {tbl['goal'][i]}\nAnswer:"
        choices = [" " + tbl["sol1"][i].strip(), " " + tbl["sol2"][i].strip()]
        label = int(tbl["label"][i])
        if score_choices_norm(model, enc, ctx, choices, n_loops=n_loops) == label:
            correct += 1
    return 100.0 * correct / n


def eval_lambada(model, enc, limit: int = 400, n_loops: int | None = None) -> tuple[float, float]:
    path = EVAL_DIR / "lambada_test.parquet"
    if not path.exists():
        return float("nan"), float("nan")
    tbl = pq.read_table(path).to_pydict()
    n = min(limit, len(tbl["text"]))
    correct = 0
    total_nll = 0.0
    total_toks = 0
    for i in range(n):
        text = tbl["text"][i].rstrip()
        sp = text.rfind(" ")
        if sp <= 0:
            continue
        ctx, target_word = text[:sp], text[sp:]
        ctx_ids = enc.encode(ctx, disallowed_special=())
        full_ids = enc.encode(text, disallowed_special=())
        if len(full_ids) <= len(ctx_ids):
            continue
        x = mx.array([full_ids[:-1]], dtype=mx.int32)
        y = mx.array([full_ids[1:]], dtype=mx.int32)
        lg, _ = model(x, n_loops=n_loops) if n_loops is not None else model(x)
        start = len(ctx_ids) - 1
        tail_lg = lg[0, start:, :].astype(mx.float32)
        tail_y = y[0, start:]
        preds = mx.argmax(tail_lg, axis=-1)
        nll = mx.sum(nn.losses.cross_entropy(tail_lg, tail_y, reduction="none"))
        mx.eval(preds, nll)
        if bool(mx.all(preds == tail_y).item()):
            correct += 1
        total_nll += float(nll.item())
        total_toks += int(tail_y.size)
    acc = 100.0 * correct / n
    ppl = math.exp(min(20.0, total_nll / max(1, total_toks)))
    return acc, ppl


def run_full_iq_suite(model, enc, limit: int = 400, n_loops: int | None = None, label: str = "HYDRA-Omega"):
    t0 = time.perf_counter()
    hs = eval_hellaswag(model, enc, limit=limit, n_loops=n_loops)
    arce = eval_arc(model, enc, "arc_easy_test.parquet", limit=limit, n_loops=n_loops)
    arcc = eval_arc(model, enc, "arc_challenge_test.parquet", limit=min(limit, 300), n_loops=n_loops)
    piqa = eval_piqa(model, enc, limit=limit, n_loops=n_loops)
    lam_acc, lam_ppl = eval_lambada(model, enc, limit=limit, n_loops=n_loops)
    dt = time.perf_counter() - t0

    print("\n" + "=" * 96, flush=True)
    print(f"  STANDARD ZERO-SHOT ARTIFICIAL IQ SUITE ({limit} Qs/task, lm-eval acc_norm, eval={dt:.1f}s)", flush=True)
    print("=" * 96, flush=True)
    print(f"  {'Model (Reference vs Ours)':<36s} | {'HellaSwag':>9} | {'ARC-Easy':>8} | {'ARC-Chal':>8} | {'PIQA':>6} | {'LAMBADA':>13}", flush=True)
    print("  " + "-" * 92, flush=True)
    print(f"  {'Random Chance Baseline':<36s} | {'25.0%':>9} | {'25.0%':>8} | {'25.0%':>8} | {'50.0%':>6} | {'0.0%':>13}", flush=True)
    print(f"  {'Pythia-70M  (300B tok, published)':<36s} | {'27.3%':>9} | {'37.4%':>8} | {'21.1%':>8} | {'59.8%':>6} | {'18.6%':>13}", flush=True)
    print(f"  {'GPT-2 124M  ( 40B tok, published)':<36s} | {'31.1%':>9} | {'43.8%':>8} | {'22.7%':>8} | {'62.9%':>6} | {'32.6%':>13}", flush=True)
    print(f"  {'Pythia-160M (300B tok, published)':<36s} | {'30.2%':>9} | {'43.2%':>8} | {'24.1%':>8} | {'61.6%':>6} | {'32.8%':>13}", flush=True)
    print("  " + "-" * 92, flush=True)
    print(
        f"  {label:<36s} | {hs:8.1f}% | {arce:7.1f}% | {arcc:7.1f}% | {piqa:5.1f}% | {lam_acc:5.1f}% (ppl {lam_ppl:.1f})",
        flush=True,
    )
    return {"hellaswag": hs, "arc_easy": arce, "arc_challenge": arcc, "piqa": piqa, "lambada_acc": lam_acc, "lambada_ppl": lam_ppl}


def eval_needle_haystack(
    model,
    enc,
    lengths: tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
    depths: tuple[float, ...] = (0.1, 0.5, 0.9),
    n_trials: int = 3,
    n_loops: int | None = None,
) -> dict[int, dict[str, float]]:
    """Zero-shot Needle-in-a-Haystack retrieval (4-way choice acc + NLL lift over no-needle).

    Tests BOTH inside SWA window (depth=0.9 at L<=2K) and far beyond SWA window (depth=0.1/0.5 at L>=2K),
    directly probing the O(1) KeyExpand Householder Pade-Delta associative memory!
    """
    rng = np.random.default_rng(2026)
    # Build natural English haystack from FineWeb-Edu val tokens (or fallback prose)
    val_npy = Path(__file__).resolve().parent / "checkpoints" / "fineweb_edu" / "fw_valid.npy"
    if val_npy.exists():
        hay_toks = np.load(val_npy).astype(np.int32)
    else:
        hay_text = (
            "The history of science shows how careful observation and experimentation gradually "
            "refine our understanding of nature, mathematics, astronomy, and engineering. "
        ) * 1000
        hay_toks = np.array(enc.encode(hay_text, disallowed_special=()), dtype=np.int32)

    names = [
        ("Alderbrook", "4829"), ("Brambleton", "7391"), ("Cinderfall", "6154"),
        ("Duskwood", "9283"), ("Eldenmoor", "3746"), ("Frosthaven", "8512"),
        ("Glimmerfen", "2967"), ("Hollowspire", "5408"), ("Ironcrest", "1835"),
    ]

    results: dict[int, dict[str, float]] = {}
    print("\n" + "=" * 96, flush=True)
    print("  ZERO-SHOT NEEDLE-IN-A-HAYSTACK (4-way exact-needle acc & NLL gain vs no-needle, O(1) RAM)", flush=True)
    print("=" * 96, flush=True)
    print(f"  {'Context L':>10} | {'4-Way Acc (rand=25%)':>20} | {'NLL Gain (nats)':>16} | {'Depths 10% / 50% / 90%':>26}", flush=True)
    print("  " + "-" * 80, flush=True)

    for L in lengths:
        hits = 0
        total = 0
        nll_gains = []
        depth_hits = {d: [0, 0] for d in depths}
        for t in range(n_trials):
            place, code = names[(t * 3 + L) % len(names)]
            distractors = [f"{rng.integers(1000, 9999)}" for _ in range(3)]
            while code in distractors:
                distractors = [f"{rng.integers(1000, 9999)}" for _ in range(3)]
            needle_str = f"\nImportant note: the verification code for {place} is {code}.\n"
            query_str = f"\nAs noted above, the verification code for {place} is"
            needle_ids = enc.encode(needle_str, disallowed_special=())
            query_ids = enc.encode(query_str, disallowed_special=())
            cand_strs = [" " + code] + [" " + d for d in distractors]
            cand_ids = [enc.encode(c, disallowed_special=()) for c in cand_strs]

            hay_len = max(64, L - len(needle_ids) - len(query_ids) - 8)
            offset = int(rng.integers(0, max(1, len(hay_toks) - hay_len - 1)))
            hay_slice = hay_toks[offset : offset + hay_len].tolist()

            for d in depths:
                ins = int(hay_len * d)
                ctx_ids = hay_slice[:ins] + needle_ids + hay_slice[ins:] + query_ids
                # Prefill ctx once via streaming O(1) cache, then score the 4 short candidates!
                # Actually, run forward on ctx once to get final-position cache? Even simpler & exact:
                # Prefill ctx[:-1] with chunked forward, or single-step?
                # Wait: model.forward() doesn't return cache; step() is O(1) per token, or chunked forward on B=4 is super fast up to 8K!
                # Better: run forward on ctx + each candidate ONLY at the last few tokens?
                # Since candidates are only 1-2 tokens, let's check first token logit at ctx[-1] (single forward pass!)
                # Wait: 4-digit numbers in GPT-2 BPE are 1-2 tokens. Let's check exact candidate log-prob!
                # Fast exact trick: run 1 forward pass on `ctx_ids` for token-0 logit; for 2-token codes, only 1 extra step!
                # Even cleaner: `forward_with_state`? No, B=4 at L=4096 is only 16K tokens = 0.25s on M5 Max!
                # For L=8192, run sequentially over the 4 candidates (B=1) to keep memory tiny: ~0.15s per pass!
                scores = []
                for cids in cand_ids:
                    full = ctx_ids + cids
                    x = mx.array([full[:-1]], dtype=mx.int32)
                    y = mx.array([full[1:]], dtype=mx.int32)
                    lg, _ = model(x, n_loops=n_loops) if n_loops is not None else model(x)
                    st = len(ctx_ids) - 1
                    nll = mx.sum(nn.losses.cross_entropy(lg[0, st:, :].astype(mx.float32), y[0, st:], reduction="none"))
                    mx.eval(nll)
                    scores.append(-float(nll.item()))

                # Baseline without needle (only once per trial/L? No, depth-independent -> compute once at d==depths[0])
                if d == depths[0]:
                    no_needle_ctx = hay_slice + query_ids
                    full_nn = no_needle_ctx + cand_ids[0]
                    x_nn = mx.array([full_nn[:-1]], dtype=mx.int32)
                    y_nn = mx.array([full_nn[1:]], dtype=mx.int32)
                    lg_nn, _ = model(x_nn, n_loops=n_loops) if n_loops is not None else model(x_nn)
                    st_nn = len(no_needle_ctx) - 1
                    nll_nn = mx.sum(nn.losses.cross_entropy(lg_nn[0, st_nn:, :].astype(mx.float32), y_nn[0, st_nn:], reduction="none"))
                    mx.eval(nll_nn)
                    base_score = -float(nll_nn.item())

                nll_gains.append(scores[0] - base_score)
                ok = int(np.argmax(scores) == 0)
                hits += ok
                total += 1
                depth_hits[d][0] += ok
                depth_hits[d][1] += 1

        acc = 100.0 * hits / max(1, total)
        gain = float(np.mean(nll_gains))
        d_str = " / ".join(f"{100.0 * depth_hits[d][0] / max(1, depth_hits[d][1]):4.0f}%" for d in depths)
        print(f"  {L:>10d} | {acc:19.1f}% | {gain:+15.3f} | {d_str:>26}", flush=True)
        results[L] = {"acc": acc, "nll_gain": gain}
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=str)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--loops", type=int, default=None)
    ap.add_argument("--niah", action="store_true", help="Also run zero-shot Needle-in-a-Haystack 512..8K")
    ap.add_argument("--niah-only", action="store_true", help="Run ONLY Needle-in-a-Haystack")
    args = ap.parse_args()
    enc = tiktoken.get_encoding("gpt2")
    model = load_checkpoint(Path(args.checkpoint))
    if not args.niah_only:
        run_full_iq_suite(model, enc, limit=args.limit, n_loops=args.loops, label=Path(args.checkpoint).stem)
    if args.niah or args.niah_only:
        eval_needle_haystack(model, enc, n_loops=args.loops)


if __name__ == "__main__":
    main()
