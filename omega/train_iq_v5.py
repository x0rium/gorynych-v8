"""Train & Evaluate HYDRA-Omega v5 vs v5-Loop+ on FineWeb-Edu (High-IQ Educational Corpus)
against Standard Zero-Shot IQ Benchmarks (HellaSwag, ARC-Easy/Challenge, PIQA, LAMBADA) — NO Llama-3 rerun!"""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pyarrow.parquet as pq
import tiktoken
from mlx.utils import tree_flatten

from eval_iq import eval_needle_haystack, run_full_iq_suite
from generate import stream_generate
from hydra_omega import HydraOmega, MuonAdamW, OmegaConfig

ROOT = Path(__file__).resolve().parents[1]


def load_or_tokenize_fineweb(ckpt_dir: Path, max_train_tokens: int = 60_000_000, max_val_tokens: int = 3_000_000):
    tr_npy = ckpt_dir / "fw_train.npy"
    va_npy = ckpt_dir / "fw_valid.npy"
    enc = tiktoken.get_encoding("gpt2")
    if tr_npy.exists() and va_npy.exists():
        return np.load(tr_npy), np.load(va_npy), enc

    pq_path = ROOT / "data" / "fineweb_edu" / "fineweb_edu_000.parquet"
    print(f"Tokenizing high-IQ FineWeb-Edu from {pq_path.name}...", flush=True)
    t0 = time.perf_counter()
    pf = pq.ParquetFile(pq_path)
    eot = enc.eot_token
    all_ids: list[int] = []
    target_total = max_train_tokens + max_val_tokens

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["text"])
        for txt in tbl["text"].to_pylist():
            if not txt:
                continue
            ids = enc.encode(txt, disallowed_special=())
            all_ids.extend(ids)
            all_ids.append(eot)
            if len(all_ids) >= target_total:
                break
        if len(all_ids) >= target_total:
            break

    arr = np.array(all_ids[:target_total], dtype=np.int32)
    val_n = min(max_val_tokens, max(500_000, len(arr) // 16))
    tr = arr[:-val_n]
    va = arr[-val_n:]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.save(tr_npy, tr)
    np.save(va_npy, va)
    print(f"  -> Cached {len(tr):,} train + {len(va):,} val FineWeb-Edu tokens in {time.perf_counter() - t0:.1f}s", flush=True)
    return tr, va, enc


def eval_windows(model: HydraOmega, va: np.ndarray, seq_len: int, n_windows: int = 24) -> float:
    max_off = len(va) - seq_len - 1
    losses = []
    for i in range(n_windows):
        o = (i * max_off) // max(1, n_windows - 1)
        seq = va[o : o + seq_len + 1]
        lg, _ = model(mx.array(seq[:-1][None, :], dtype=mx.int32))
        vl = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), mx.array(seq[1:][None, :], dtype=mx.int32)))
        losses.append(float(vl.item()))
    return sum(losses) / len(losses)


def train_model(
    tag: str,
    label: str,
    cfg: OmegaConfig,
    tr: np.ndarray,
    va: np.ndarray,
    enc,
    steps: int,
    batch_size: int,
    seq_len: int,
    peak_lr: float,
    multi_exit: bool,
    ckpt_dir: Path,
    iq_limit: int = 400,
    run_niah: bool = False,
):
    mx.random.seed(42)
    model = HydraOmega(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    opt = MuonAdamW(model, lr=peak_lr, weight_decay=0.01)

    n_params = sum(p.size for _, p in tree_flatten(model.trainable_parameters()))
    ram_mb = model.cache_bytes(1, 2) / (1024 * 1024)
    print("\n" + "=" * 96, flush=True)
    print(f"  TRAINING {label} | Params={n_params/1e6:.2f}M | EffL={cfg.n_effective_layers} | O(1) RAM={ram_mb:.2f} MB | {steps*batch_size*seq_len/1e6:.1f}M tok", flush=True)
    print("=" * 96, flush=True)

    if multi_exit and cfg.n_loops > 1:
        K = cfg.n_loops
        w_sum = sum(range(1, K + 1))
        ew = [k / w_sum for k in range(1, K + 1)]
        def loss_fn(m, x, y):
            exits, _ = m(x, return_all_exits=True)
            tot = mx.array(0.0, dtype=mx.float32)
            for wk, lg in zip(ew, exits):
                tot = tot + wk * mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), y))
            return tot
    else:
        def loss_fn(m, x, y):
            lg, _ = m(x)
            return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), y))

    lg_fn = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def raw_step(x, y, lr_arr):
        l, g = lg_fn(model, x, y)
        opt.update(model, g, lr=lr_arr)
        return l

    step_fn = mx.compile(raw_step, inputs=state, outputs=state)
    n_avail = (len(tr) - 1) // seq_len
    rng = np.random.default_rng(2026)
    win_order = rng.permutation(n_avail)
    warm = max(50, min(250, steps // 10))

    # Zero-LR warmup
    zlr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        sd = np.stack([tr[i * seq_len : i * seq_len + seq_len + 1] for i in range(batch_size)], axis=0)
        mx.eval(step_fn(mx.array(sd[:, :-1]), mx.array(sd[:, 1:]), zlr), state)
    opt._step[0] = mx.array(0.0, dtype=mx.float32)
    mx.synchronize()

    t0 = time.perf_counter()
    ptr = 0
    ema = None
    log_every = max(250, steps // 6)
    for st in range(1, steps + 1):
        idxs = []
        for _ in range(batch_size):
            if ptr >= len(win_order):
                win_order = rng.permutation(n_avail)
                ptr = 0
            idxs.append(int(win_order[ptr]) * seq_len)
            ptr += 1
        seqs = np.stack([tr[o : o + seq_len + 1] for o in idxs], axis=0)
        lr = peak_lr * (st / warm) if st < warm else peak_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
        loss = step_fn(mx.array(seqs[:, :-1]), mx.array(seqs[:, 1:]), mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        lv = float(loss.item())
        ema = lv if ema is None else (0.95 * ema + 0.05 * lv)

        if st % log_every == 0 or st == steps:
            mx.synchronize()
            dt = time.perf_counter() - t0
            tok_seen = st * batch_size * seq_len
            tps = tok_seen / dt
            vl = eval_windows(model, va, seq_len, 24)
            print(f"  step {st:5d}/{steps} ({tok_seen/1e6:5.1f}M tok) | tr_ema={ema:.4f} | val={vl:.4f} (ppl {math.exp(vl):6.2f}) | {tps/1e3:5.1f}k tok/s | {dt:5.1f}s", flush=True)

    # Zero-shot length extrapolation on FineWeb-Edu
    v512 = eval_windows(model, va, 512, 24)
    v2k = eval_windows(model, va, 2048, 12)
    v4k = eval_windows(model, va, 4096, 8)
    v8k = eval_windows(model, va, 8192, 4)
    print(f"  [FineWeb-Edu Extrapolation] T=512: ppl {math.exp(v512):.2f} | T=2K: ppl {math.exp(v2k):.2f} | T=4K: ppl {math.exp(v4k):.2f} | T=8K: ppl {math.exp(v8k):.2f}", flush=True)

    # Save checkpoint + config
    ckpt_path = ckpt_dir / f"{tag}.safetensors"
    model.save_weights(str(ckpt_path))
    ckpt_path.with_suffix(".json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"  [Saved] {ckpt_path}", flush=True)

    # Run Standard Zero-Shot Artificial IQ Benchmark Suite!
    iq = run_full_iq_suite(model, enc, limit=iq_limit, label=label)
    if run_niah:
        eval_needle_haystack(model, enc)

    # Quick live educational generation sample
    print("\n  [Live Educational Generation]", flush=True)
    mx.random.seed(42)
    stream_generate(model, enc, "Photosynthesis is the biological process by which plants", max_new_tokens=100, temperature=0.7, top_p=0.9, stop_token=enc.eot_token, print_stream=True)
    return {"label": label, "val512": v512, "ppl512": math.exp(v512), "ppl4k": math.exp(v4k), "ppl8k": math.exp(v8k), "iq": iq}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000, help="3000 x 8 x 512 = 12.3M FineWeb-Edu tokens")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--swa-window", type=int, default=512, help="SlidingWindowAttention window W (recommend <= seq_len/2)")
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--iq-limit", type=int, default=400)
    ap.add_argument("--tag-suffix", type=str, default="", help="Optional suffix for checkpoint filename")
    ap.add_argument("--niah", action="store_true", help="Run zero-shot Needle-in-a-Haystack 512..8K after IQ suite")
    ap.add_argument("--models", type=str, default="v5,v5loop", help="Comma-separated: v5, v5loop")
    args = ap.parse_args()

    ckpt_dir = Path(__file__).resolve().parent / "checkpoints" / "fineweb_edu"
    tr, va, enc = load_or_tokenize_fineweb(ckpt_dir)
    V = enc.n_vocab
    selected = set(args.models.split(","))
    suf = f"_{args.tag_suffix}" if args.tag_suffix else ""

    if "v5" in selected:
        cfg_v5 = OmegaConfig(
            vocab_size=V, d_model=512, n_layers=8, n_heads=8,
            key_expand=2, swa_every=4, swa_window=args.swa_window,
            shared_ffn_dim=1024, gated_decay=True, tie_embeddings=True,
        )
        lbl = f"HYDRA-v5 8L (46M, T={args.seq_len}, W={args.swa_window})"
        train_model(f"hydra_v5_46m{suf}", lbl, cfg_v5, tr, va, enc, args.steps, args.batch, args.seq_len, args.lr, False, ckpt_dir, args.iq_limit, args.niah)

    if "v5loop" in selected:
        # Prelude 2L -> Core 4L (3x KeyExp2 + 1x SWA) x K=2 -> Coda 2L = 12 effective layers, EXACT SAME 46M params!
        cfg_v5l = OmegaConfig(
            vocab_size=V, d_model=512, n_layers=8, n_heads=8,
            key_expand=2, swa_every=4, swa_window=args.swa_window,
            n_prelude=2, n_coda=2, n_loops=2, loop_specific_pade=True,
            shared_ffn_dim=1024, gated_decay=True, tie_embeddings=True,
        )
        lbl = f"HYDRA-v5-Loop+ (46M, K=2, W={args.swa_window})"
        train_model(f"hydra_v5_loop_46m{suf}", lbl, cfg_v5l, tr, va, enc, args.steps, args.batch, args.seq_len, args.lr, True, ckpt_dir, args.iq_limit, args.niah)


if __name__ == "__main__":
    main()
