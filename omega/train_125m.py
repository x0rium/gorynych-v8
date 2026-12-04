"""Flagship 128M HYDRA-Omega v6 Pretraining on Multi-Shard FineWeb-Edu (Apple Silicon Metal GPU).

Architecture:
  - D=1024, 12L, 16 heads (HD=64), 9x Signed-Orthogonal Householder Padé-Delta + 3x O(1) SWA (W=512)
  - 192 zero-matrix Butterfly-2 Padé MoE experts + SharedDenseFFN (1024) + Tied Embeddings
  - 128.53M parameters | 8.83 MB strict O(1) RAM at ANY context length (fits inside 16 MB L2!)
  - MuonAdamW (BF16 + FP32 master + @mx.compile + 7 fused Metal kernels)

Features:
  - Multi-shard uint16 mmap token cache (~160M unique FineWeb-Edu tokens, zero repetition!)
  - Resumable checkpoints (--resume) + periodic Standard Zero-Shot IQ tracking vs GPT-2 124M / Pythia-160M
"""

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
FW_DIR = ROOT / "data" / "fineweb_edu"


def load_or_tokenize_multishard(ckpt_dir: Path, max_val_tokens: int = 3_000_000):
    """Tokenize all fineweb_edu_*.parquet shards into a compact uint16 mmap cache."""
    shards = sorted(FW_DIR.glob("fineweb_edu_*.parquet"))
    assert shards, f"No FineWeb-Edu parquet shards found in {FW_DIR}. Run fetch_iq_data.py first."
    n_shards = len(shards)
    tr_npy = ckpt_dir / f"fw_{n_shards}sh_train.npy"
    va_npy = ckpt_dir / "fw_valid.npy"
    enc = tiktoken.get_encoding("gpt2")

    if tr_npy.exists() and va_npy.exists():
        tr = np.load(tr_npy, mmap_mode="r")
        va = np.load(va_npy, mmap_mode="r")
        print(f"  [Data] Loaded mmap cache: {len(tr):,} train ({n_shards} shards) + {len(va):,} val tokens", flush=True)
        return tr, va, enc

    print(f"Tokenizing {n_shards} FineWeb-Edu shards into uint16 cache...", flush=True)
    t0 = time.perf_counter()
    eot = enc.eot_token
    chunks: list[np.ndarray] = []
    total_toks = 0

    va_arr = None
    for idx, sh in enumerate(shards):
        st0 = time.perf_counter()
        pf = pq.ParquetFile(sh)
        sh_ids: list[int] = []
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["text"])
            for txt in tbl["text"].to_pylist():
                if not txt:
                    continue
                sh_ids.extend(enc.encode(txt, disallowed_special=()))
                sh_ids.append(eot)
        arr = np.array(sh_ids, dtype=np.uint16)
        if idx == 0:
            # Always hold out shard-0 tail for validation (matches existing fw_valid.npy -> ZERO leakage!)
            va_arr = arr[-max_val_tokens:].astype(np.int32)
            arr = arr[:-max_val_tokens]
        chunks.append(arr)
        total_toks += len(arr)
        print(f"  -> {sh.name}: {len(arr):,} train tokens ({time.perf_counter() - st0:.1f}s)", flush=True)

    tr = np.concatenate(chunks, axis=0)
    del chunks
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.save(tr_npy, tr)
    if not va_npy.exists() and va_arr is not None:
        np.save(va_npy, va_arr)
    print(f"  [Data] Cached {len(tr):,} train + {max_val_tokens:,} val tokens in {time.perf_counter() - t0:.1f}s", flush=True)
    return np.load(tr_npy, mmap_mode="r"), np.load(va_npy, mmap_mode="r"), enc


def eval_windows(model: HydraOmega, va: np.ndarray, seq_len: int, n_windows: int = 24) -> float:
    max_off = len(va) - seq_len - 1
    losses = []
    for i in range(n_windows):
        o = (i * max_off) // max(1, n_windows - 1)
        seq = np.asarray(va[o : o + seq_len + 1], dtype=np.int32)
        lg, _ = model(mx.array(seq[:-1][None, :], dtype=mx.int32))
        vl = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), mx.array(seq[1:][None, :], dtype=mx.int32)))
        losses.append(float(vl.item()))
    return sum(losses) / len(losses)


def save_checkpoint(model: HydraOmega, cfg: OmegaConfig, ckpt_path: Path, meta: dict):
    model.save_weights(str(ckpt_path))
    ckpt_path.with_suffix(".json").write_text(json.dumps(asdict(cfg), indent=2))
    ckpt_path.with_name(ckpt_path.stem + "_meta.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens-m", type=float, default=50.0, help="Total training tokens in millions (default: 50M)")
    ap.add_argument("--batch", type=int, default=8, help="Batch size per compiled step (B=8 T=1024 = 23.4k tok/s on M5 Max!)")
    ap.add_argument("--seq-len", type=int, default=1024, help="Training sequence length T")
    ap.add_argument("--swa-window", type=int, default=512, help="O(1) SlidingWindowAttention window W")
    ap.add_argument("--lr", type=float, default=1.8e-3, help="Peak Muon learning rate")
    ap.add_argument("--min-lr-ratio", type=float, default=0.10, help="Cosine decay floor ratio")
    ap.add_argument("--iq-limit", type=int, default=400, help="Questions/task for mid-run IQ checks")
    ap.add_argument("--final-iq-limit", type=int, default=800, help="Questions/task for final low-variance IQ eval")
    ap.add_argument("--tag", type=str, default="hydra_v6_128m", help="Checkpoint name prefix")
    ap.add_argument("--resume", action="store_true", help="Resume weights & step counter from existing checkpoint")
    args = ap.parse_args()

    ckpt_dir = Path(__file__).resolve().parent / "checkpoints" / "fineweb_edu"
    tr, va, enc = load_or_tokenize_multishard(ckpt_dir)
    V = enc.n_vocab

    cfg = OmegaConfig(
        vocab_size=V,
        d_model=1024,
        n_layers=12,
        n_heads=16,
        key_expand=1,
        swa_every=4,
        swa_window=args.swa_window,
        shared_ffn_dim=1024,
        gated_decay=True,
        signed_keys=True,
        tie_embeddings=True,
    )

    mx.random.seed(42)
    model = HydraOmega(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    ckpt_path = ckpt_dir / f"{args.tag}.safetensors"
    meta_path = ckpt_dir / f"{args.tag}_meta.json"
    start_step = 0
    if args.resume and ckpt_path.exists():
        model.load_weights(str(ckpt_path))
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            start_step = int(meta.get("step", 0))
        print(f"  [Resume] Loaded {ckpt_path.name} at step {start_step}", flush=True)

    opt = MuonAdamW(model, lr=args.lr, weight_decay=0.01)

    tok_per_step = args.batch * args.seq_len
    total_steps = max(start_step + 1, int(round((args.tokens_m * 1e6) / tok_per_step)))
    n_params = sum(p.size for _, p in tree_flatten(model.trainable_parameters()))
    ram_mb = model.cache_bytes(1, 2) / (1024 * 1024)

    print("\n" + "=" * 96, flush=True)
    print(
        f"  HYDRA-Omega v6 128M | Params={n_params/1e6:.2f}M | D={cfg.d_model} {cfg.n_layers}L (9H+3SWA W={cfg.swa_window}) "
        f"| O(1) RAM={ram_mb:.2f} MB | {total_steps * tok_per_step / 1e6:.1f}M tok ({total_steps} steps)",
        flush=True,
    )
    print("=" * 96, flush=True)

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

    n_avail = (len(tr) - 1) // args.seq_len
    rng = np.random.default_rng(2026)
    win_order = rng.permutation(n_avail)
    warm = max(100, min(400, total_steps // 20))

    # Zero-LR Metal graph warmup
    zlr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        sd = np.stack([np.asarray(tr[i * args.seq_len : i * args.seq_len + args.seq_len + 1], dtype=np.int32) for i in range(args.batch)], axis=0)
        mx.eval(step_fn(mx.array(sd[:, :-1]), mx.array(sd[:, 1:]), zlr), state)
    opt._step[0] = mx.array(0.0, dtype=mx.float32)
    mx.synchronize()

    # Fast-forward window pointer on resume
    ptr = (start_step * args.batch) % len(win_order)
    t0 = time.perf_counter()
    ema = None
    rem_steps = max(1, total_steps - start_step)
    log_every = max(250, rem_steps // 12)
    if start_step > 0:
        iq_milestones = {start_step + rem_steps // 2}
        re_warm = min(250, max(50, rem_steps // 20))
    else:
        iq_milestones = {total_steps // 3, (2 * total_steps) // 3}
        re_warm = warm
    iq_history = []

    for st in range(start_step + 1, total_steps + 1):
        idxs = []
        for _ in range(args.batch):
            if ptr >= len(win_order):
                win_order = rng.permutation(n_avail)
                ptr = 0
            idxs.append(int(win_order[ptr]) * args.seq_len)
            ptr += 1
        seqs = np.stack([np.asarray(tr[o : o + args.seq_len + 1], dtype=np.int32) for o in idxs], axis=0)
        rel = st - start_step
        if rel <= re_warm:
            lr = args.lr * (rel / re_warm)
        else:
            prog = (rel - re_warm) / max(1, rem_steps - re_warm)
            lr = args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

        loss = step_fn(mx.array(seqs[:, :-1]), mx.array(seqs[:, 1:]), mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        lv = float(loss.item())
        ema = lv if ema is None else (0.95 * ema + 0.05 * lv)

        if st % log_every == 0 or st == total_steps or st in iq_milestones:
            mx.synchronize()
            dt = time.perf_counter() - t0
            tok_run = (st - start_step) * tok_per_step
            tok_total = st * tok_per_step
            tps = tok_run / max(1e-6, dt)
            vl = eval_windows(model, va, args.seq_len, 24)
            print(
                f"  step {st:5d}/{total_steps} ({tok_total/1e6:5.1f}M tok) | lr={lr:.2e} | tr_ema={ema:.4f} | "
                f"val={vl:.4f} (ppl {math.exp(vl):6.2f}) | {tps/1e3:5.1f}k tok/s | {dt/60:5.1f}m",
                flush=True,
            )
            save_checkpoint(model, cfg, ckpt_path, {"step": st, "tokens": tok_total, "val_loss": vl, "val_ppl": math.exp(vl)})

        if st in iq_milestones:
            tok_m = st * tok_per_step / 1e6
            iq_mid = run_full_iq_suite(model, enc, limit=args.iq_limit, label=f"HYDRA-v6 128M ({tok_m:.1f}M tok)")
            iq_history.append({"tokens_m": round(tok_m, 2), **iq_mid})

    # Final extrapolation 512 -> 8K
    v512 = eval_windows(model, va, 512, 24)
    v2k = eval_windows(model, va, 2048, 12)
    v4k = eval_windows(model, va, 4096, 8)
    v8k = eval_windows(model, va, 8192, 4)
    print(
        f"\n  [FineWeb-Edu Extrapolation] T=512: ppl {math.exp(v512):.2f} | T=2K: ppl {math.exp(v2k):.2f} | "
        f"T=4K: ppl {math.exp(v4k):.2f} | T=8K: ppl {math.exp(v8k):.2f}",
        flush=True,
    )

    # Final low-variance Standard Zero-Shot IQ Suite (800 Qs/task!) + Needle-in-a-Haystack
    final_tok_m = total_steps * tok_per_step / 1e6
    iq_final = run_full_iq_suite(model, enc, limit=args.final_iq_limit, label=f"HYDRA-v6 128M ({final_tok_m:.1f}M tok)")
    eval_needle_haystack(model, enc)

    # Save final metadata with full IQ trajectory
    save_checkpoint(
        model,
        cfg,
        ckpt_path,
        {
            "step": total_steps,
            "tokens": total_steps * tok_per_step,
            "ppl512": math.exp(v512),
            "ppl2k": math.exp(v2k),
            "ppl4k": math.exp(v4k),
            "ppl8k": math.exp(v8k),
            "iq_history": iq_history,
            "iq_final": iq_final,
        },
    )
    print(f"  [Saved Final] {ckpt_path}", flush=True)

    # Live educational generation gallery
    print("\n  [Live Educational Generation Gallery]", flush=True)
    for prompt in (
        "Photosynthesis is the biological process by which plants",
        "The theory of general relativity, published by Albert Einstein in 1915, explains that gravity",
        "In computer science, a hash table is a data structure that",
    ):
        print(f"\n  --- Prompt: {prompt!r} ---", flush=True)
        mx.random.seed(42)
        stream_generate(model, enc, prompt, max_new_tokens=110, temperature=0.7, top_p=0.9, stop_token=enc.eot_token, print_stream=True)


if __name__ == "__main__":
    main()
