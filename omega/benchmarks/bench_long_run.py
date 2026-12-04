"""Full Long-Horizon GPT-2 BPE Showdown on Apple M5 Max Metal GPU:
Llama-3 8L (53.0M) vs HYDRA-Omega v4 8L (43.0M) vs HYDRA-Omega v4 12L (51.6M).

Single-pass (< 1 epoch) over 25M real English Wikipedia BPE tokens (full 100 MB enwik8),
identical MuonAdamW + BF16 + @mx.compile + deterministic batch stream, followed by:
  1. Held-out validation convergence curve (every 500 steps)
  2. Zero-shot length extrapolation: T = 512 -> 1024 -> 2048 -> 4096 -> 8192
  3. Live streaming text generation from trained HYDRA-Omega v4 checkpoints
  4. Out-of-distribution TTT-Padé adaptation on unseen C source code
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

OMEGA_DIR = Path(__file__).resolve().parents[1]
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from hydra_omega import (
    HydraOmega,
    LlamaBaseline,
    LlamaConfig,
    MuonAdamW,
    OmegaConfig,
    count_ttt_params,
    restore_ttt_params,
    snapshot_ttt_params,
    ttt_adapt,
)


def count_params(model) -> int:
    return sum(p.size for _, p in tree_flatten(model.trainable_parameters()))


def load_or_tokenize_enwik8(cache_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    if cache_path.exists():
        ids = np.load(cache_path)
    else:
        enwik = OMEGA_DIR.parent / "data" / "enwik8"
        print(f"Tokenizing full {enwik.stat().st_size / 1e6:.1f} MB enwik8 with GPT-2 BPE (one-time cache)...", flush=True)
        t0 = time.perf_counter()
        raw = enwik.read_bytes().decode("utf-8", errors="replace")
        ids = np.array(enc.encode(raw, disallowed_special=()), dtype=np.int32)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, ids)
        print(f"Tokenized {len(ids):,} BPE tokens in {time.perf_counter() - t0:.1f}s -> cached at {cache_path}", flush=True)
    split = int(len(ids) * 0.90)
    return ids[:split], ids[split:], enc.n_vocab


def eval_windows(model, va: np.ndarray, seq_len: int, n_windows: int = 32) -> float:
    max_off = len(va) - seq_len - 1
    assert max_off > 0
    losses = []
    for i in range(n_windows):
        o = (i * max_off) // max(1, n_windows - 1)
        seq = va[o : o + seq_len + 1]
        lg, _ = model(mx.array(seq[:-1][None, :], dtype=mx.int32))
        vl = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), mx.array(seq[1:][None, :], dtype=mx.int32)))
        losses.append(float(vl.item()))
    return sum(losses) / len(losses)


def train_and_eval(
    tag: str,
    name: str,
    model,
    tr: np.ndarray,
    va: np.ndarray,
    steps: int,
    batch_size: int,
    seq_len: int,
    peak_lr: float,
    eval_every: int,
    ckpt_dir: Path,
    ram_16k_str: str,
) -> dict:
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    opt = MuonAdamW(model, lr=peak_lr, weight_decay=0.01)

    def loss_fn(m, x, y):
        logits, _ = m(x)
        return mx.mean(nn.losses.cross_entropy(logits.astype(mx.float32), y))

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def raw_step(x, y, lr_arr):
        l, g = loss_and_grad(model, x, y)
        opt.update(model, g, lr=lr_arr)
        return l

    step_fn = mx.compile(raw_step, inputs=state, outputs=state)
    warm = max(20, min(250, steps // 10))
    pm = count_params(model) / 1e6

    # Deterministic single-pass stream: shuffle non-overlapping windows of length (seq_len + 1)
    n_avail = (len(tr) - 1) // seq_len
    rng = np.random.default_rng(2026)
    win_order = rng.permutation(n_avail)

    # Zero-LR shader warmup (2 steps)
    zlr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        s_dummy = np.stack([tr[i * seq_len : i * seq_len + seq_len + 1] for i in range(batch_size)], axis=0)
        mx.eval(step_fn(mx.array(s_dummy[:, :-1]), mx.array(s_dummy[:, 1:]), zlr), state)
    opt._step[0] = mx.array(0.0, dtype=mx.float32)
    mx.synchronize()

    print(f"\n>>> Training {name} | Params={pm:.2f}M | RAM@16K={ram_16k_str} | Steps={steps} ({steps*batch_size*seq_len/1e6:.2f}M tok)", flush=True)
    curve = []
    t0 = time.perf_counter()
    win_ptr = 0
    tr_loss_ema = None

    for step in range(1, steps + 1):
        # Gather deterministic non-overlapping windows (wraps cleanly if steps * B > n_avail)
        idxs = []
        for _ in range(batch_size):
            if win_ptr >= len(win_order):
                win_order = rng.permutation(n_avail)
                win_ptr = 0
            idxs.append(int(win_order[win_ptr]) * seq_len)
            win_ptr += 1
        seqs = np.stack([tr[o : o + seq_len + 1] for o in idxs], axis=0)

        lr = (
            peak_lr * (step / warm)
            if step < warm
            else peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
        )
        loss = step_fn(mx.array(seqs[:, :-1]), mx.array(seqs[:, 1:]), mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        lv = float(loss.item())
        tr_loss_ema = lv if tr_loss_ema is None else (0.95 * tr_loss_ema + 0.05 * lv)

        if step % eval_every == 0 or step == steps:
            mx.synchronize()
            dt = time.perf_counter() - t0
            tok_seen = step * batch_size * seq_len
            tps = tok_seen / dt
            vl = eval_windows(model, va, seq_len=seq_len, n_windows=32)
            curve.append({"step": step, "tokens": tok_seen, "train_ema": round(tr_loss_ema, 4), "val_loss": round(vl, 4), "val_ppl": round(math.exp(vl), 2), "tps": round(tps, 1), "wall_s": round(dt, 1)})
            print(
                f"  step {step:5d}/{steps} ({tok_seen/1e6:5.2f}M tok) | tr_ema={tr_loss_ema:.4f} | "
                f"val={vl:.4f} (ppl {math.exp(vl):6.2f}) | {tps/1e3:5.1f}k tok/s | {dt:6.1f}s",
                flush=True,
            )

    mx.synchronize()
    total_wall = time.perf_counter() - t0
    final_tps = (steps * batch_size * seq_len) / total_wall

    # Zero-shot length extrapolation: T = 512 -> 1024 -> 2048 -> 4096 -> 8192
    extrap = {}
    for ext_t in (512, 1024, 2048, 4096, 8192):
        nw = 16 if ext_t <= 2048 else 8
        el = eval_windows(model, va, seq_len=ext_t, n_windows=nw)
        extrap[str(ext_t)] = {"loss": round(el, 4), "ppl": round(math.exp(el), 2)}
    ext_str = " | ".join(f"T={k}:{v['ppl']:.1f}" for k, v in extrap.items())
    print(f"  [Extrapolation ppl] {ext_str}", flush=True)

    # Save checkpoint
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{tag}.safetensors"
    model.save_weights(str(ckpt_path))
    print(f"  [Saved] {ckpt_path}", flush=True)

    return {
        "tag": tag,
        "name": name,
        "params_m": round(pm, 2),
        "ram_16k": ram_16k_str,
        "final_val_loss": curve[-1]["val_loss"],
        "final_val_ppl": curve[-1]["val_ppl"],
        "avg_tps": round(final_tps, 1),
        "wall_s": round(total_wall, 1),
        "curve": curve,
        "extrapolation": extrap,
        "checkpoint": str(ckpt_path),
    }


def sample_generations(model: HydraOmega, prompts: list[str], max_new: int = 96):
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    print("\n=== Live O(1) Streaming Generation from Trained HYDRA-Omega v4 ===", flush=True)
    for pr in prompts:
        ids = enc.encode(pr, disallowed_special=())
        mx.random.seed(7)
        out_ids = model.generate(ids, max_new_tokens=max_new, temperature=0.7)
        txt = enc.decode(out_ids).replace("\n", "\\n")
        print(f"  PROMPT: {pr!r}\n  OUTPUT: {txt}\n", flush=True)


def run_post_ttt(model: HydraOmega):
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    code_files = sorted((OMEGA_DIR.parent / "engine").glob("*.c"))
    code_txt = "\n\n".join(f.read_text(errors="replace") for f in code_files)
    va_code = np.array(enc.encode(code_txt, disallowed_special=()), dtype=np.int32)

    def eval_suff(pref, suff):
        cache = model.init_cache(batch_size=1)
        _, cache = model(pref[:, :-1], cache)
        seq = mx.concatenate([pref[:, -1:], suff], axis=1)
        lg, _ = model(seq[:, :-1], cache)
        return float(mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), seq[:, 1:])).item())

    docs = [va_code[i * 2048 : (i + 1) * 2048] for i in range(min(6, len(va_code) // 2048))]
    l_ic = sum(eval_suff(mx.array(d[:1024][None, :]), mx.array(d[1024:][None, :])) for d in docs) / len(docs)
    print(f"\n=== Post-Convergence TTT-Padé on Unseen C Code (6 docs x 1024->1024) ===", flush=True)
    print(f"  Frozen + O(1) Cache             | loss={l_ic:.4f} | ppl={math.exp(l_ic):7.2f} | baseline", flush=True)
    res = {"frozen_ppl": round(math.exp(l_ic), 2)}
    for mode, k_st, lr in [("pade_only", 3, 2e-2), ("pade_butterfly", 5, 1e-2)]:
        _, nb = count_ttt_params(model, mode)
        snap = snapshot_ttt_params(model, mode)
        ls, ts = [], []
        for d in docs:
            p, s = mx.array(d[:1024][None, :]), mx.array(d[1024:][None, :])
            info = ttt_adapt(model, p, mode=mode, steps=k_st, lr=lr, prox_lambda=0.02)
            ls.append(eval_suff(p, s))
            ts.append(info["time_ms"])
            restore_ttt_params(model, snap)
        ml, mt = sum(ls) / len(ls), sum(ts) / len(ts)
        delta = (math.exp(ml) / math.exp(l_ic) - 1.0) * 100.0
        print(f"  TTT-Padé ({mode:<14s}, {nb/1024:5.1f}KB) | loss={ml:.4f} | ppl={math.exp(ml):7.2f} | {delta:+6.2f}% ({mt:.0f}ms)", flush=True)
        res[mode] = {"kb": round(nb / 1024, 1), "ppl": round(math.exp(ml), 2), "delta_pct": round(delta, 2), "ms": round(mt, 1)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6100, help="Steps per model (6100 x 8 x 512 = 25.0M tok)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--models", type=str, default="llama8,hydra8,hydra12", help="Comma-separated subset")
    args = ap.parse_args()

    ckpt_dir = OMEGA_DIR / "checkpoints" / "long_25m"
    tok_cache = OMEGA_DIR / "checkpoints" / "enwik8_gpt2.npy"
    tr, va, V = load_or_tokenize_enwik8(tok_cache)
    print(f"Device={mx.default_device()} | Train={len(tr):,} tok | Val={len(va):,} tok | V={V}", flush=True)

    selected = set(args.models.split(","))
    results = []
    best_hydra = None

    if "llama8" in selected:
        mx.random.seed(42)
        m = LlamaBaseline(LlamaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, tie_embeddings=True))
        r = train_and_eval("llama3_8l_53m", "Llama-3 8L (Tied, RoPE+SwiGLU)", m, tr, va, args.steps, args.batch, args.seq_len, args.lr, args.eval_every, ckpt_dir, "256 MB")
        results.append(r)
        del m

    if "hydra8" in selected:
        mx.random.seed(42)
        m = HydraOmega(OmegaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, shared_ffn_dim=1024, chunk_size=32, gated_decay=True, tie_embeddings=True))
        r = train_and_eval("hydra_v4_8l_43m", "HYDRA-Omega v4 8L (O(1), Tied)", m, tr, va, args.steps, args.batch, args.seq_len, args.lr, args.eval_every, ckpt_dir, "0.76 MB")
        results.append(r)
        best_hydra = m

    if "hydra12" in selected:
        mx.random.seed(42)
        m = HydraOmega(OmegaConfig(vocab_size=V, d_model=512, n_layers=12, n_heads=8, shared_ffn_dim=1024, chunk_size=32, gated_decay=True, tie_embeddings=True))
        r = train_and_eval("hydra_v4_12l_52m", "HYDRA-Omega v4 12L (Matched!)", m, tr, va, args.steps, args.batch, args.seq_len, args.lr, args.eval_every, ckpt_dir, "1.14 MB")
        results.append(r)
        best_hydra = m

    print("\n" + "=" * 96, flush=True)
    print(f"  FINAL 25M-TOKEN SHOWDOWN SUMMARY ({args.steps} steps x B={args.batch} x T={args.seq_len} = {args.steps*args.batch*args.seq_len/1e6:.2f}M tok)", flush=True)
    print("=" * 96, flush=True)
    print(f"  {'Architecture':<32s} | {'Params':>7} | {'RAM@16K':>8} | {'Val512':>7} | {'ppl512':>7} | {'ppl4K':>7} | {'ppl8K':>7} | {'tok/s':>7}", flush=True)
    print("  " + "-" * 92, flush=True)
    for r in results:
        print(
            f"  {r['name']:<32s} | {r['params_m']:6.2f}M | {r['ram_16k']:>8} | "
            f"{r['final_val_loss']:7.4f} | {r['final_val_ppl']:7.2f} | "
            f"{r['extrapolation']['4096']['ppl']:7.2f} | {r['extrapolation']['8192']['ppl']:7.2f} | {r['avg_tps']/1e3:6.1f}k",
            flush=True,
        )

    ttt_res = None
    if best_hydra is not None:
        sample_generations(
            best_hydra,
            [
                "The history of mathematics began when",
                "In computer science, an algorithm is a",
                "During the 20th century, quantum mechanics",
            ],
            max_new=80,
        )
        ttt_res = run_post_ttt(best_hydra)

    summary_path = ckpt_dir / "summary.json"
    summary_path.write_text(json.dumps({"results": results, "ttt_post": ttt_res}, indent=2))
    print(f"\nSaved full JSON report to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
