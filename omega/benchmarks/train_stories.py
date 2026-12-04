"""Train 43M HYDRA-Omega v4 on TinyStories V2 (~41M BPE tokens, ~11 min on M5 Max)
and evaluate learning progression, character/plot coherence, and live O(1) generation."""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

OMEGA_DIR = Path(__file__).resolve().parents[1]
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import tiktoken
from mlx.utils import tree_flatten

from generate import stream_generate
from hydra_omega import HydraOmega, MuonAdamW, OmegaConfig


def load_or_tokenize(txt_path: Path, npy_path: Path, enc) -> np.ndarray:
    if npy_path.exists():
        return np.load(npy_path)
    print(f"Tokenizing {txt_path.name} ({txt_path.stat().st_size / 1e6:.1f} MB)...", flush=True)
    t0 = time.perf_counter()
    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    # Preserve <|endoftext|> as real EOT token 50256 so HYDRA-v4 learns selective reset!
    ids = np.array(enc.encode(raw, allowed_special={"<|endoftext|>"}), dtype=np.int32)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy_path, ids)
    print(f"  -> {len(ids):,} tokens in {time.perf_counter() - t0:.1f}s (cached at {npy_path.name})", flush=True)
    return ids


def eval_loss(model: HydraOmega, va: np.ndarray, seq_len: int, n_windows: int = 32) -> float:
    max_off = len(va) - seq_len - 1
    losses = []
    for i in range(n_windows):
        o = (i * max_off) // max(1, n_windows - 1)
        seq = va[o : o + seq_len + 1]
        lg, _ = model(mx.array(seq[:-1][None, :], dtype=mx.int32))
        vl = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), mx.array(seq[1:][None, :], dtype=mx.int32)))
        losses.append(float(vl.item()))
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000, help="10000 x 8 x 512 = 41.0M tok (~11 min on M5 Max)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-every", type=int, default=2000)
    args = ap.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    root = OMEGA_DIR.parent
    ckpt_dir = OMEGA_DIR / "checkpoints" / "tinystories"
    tr = load_or_tokenize(root / "data" / "tinystories_train.txt", ckpt_dir / "ts_train.npy", enc)
    va = load_or_tokenize(root / "data" / "tinystories_valid.txt", ckpt_dir / "ts_valid.npy", enc)

    cfg = OmegaConfig(
        vocab_size=enc.n_vocab,
        d_model=512,
        n_layers=8,
        n_heads=8,
        n_experts=16,
        shared_ffn_dim=1024,
        chunk_size=32,
        gated_decay=True,
        tie_embeddings=True,
    )
    mx.random.seed(42)
    model = HydraOmega(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    opt = MuonAdamW(model, lr=args.lr, weight_decay=0.01)

    n_params = sum(p.size for _, p in tree_flatten(model.trainable_parameters()))
    print(f"\nHYDRA-Omega v4 8L | Device={mx.default_device()} | Params={n_params/1e6:.2f}M | O(1) Cache={model.cache_bytes(1, 2)/1024:.0f} KB", flush=True)
    print(f"Dataset: Train={len(tr):,} tok | Val={len(va):,} tok | Budget={args.steps*args.batch*args.seq_len/1e6:.1f}M tok\n", flush=True)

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
    warm = min(300, args.steps // 10)

    # Zero-LR shader warmup
    zlr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        sd = np.stack([tr[i * args.seq_len : i * args.seq_len + args.seq_len + 1] for i in range(args.batch)], axis=0)
        mx.eval(step_fn(mx.array(sd[:, :-1]), mx.array(sd[:, 1:]), zlr), state)
    opt._step[0] = mx.array(0.0, dtype=mx.float32)
    mx.synchronize()

    t0 = time.perf_counter()
    ptr = 0
    ema = None
    for st in range(1, args.steps + 1):
        idxs = []
        for _ in range(args.batch):
            if ptr >= len(win_order):
                win_order = rng.permutation(n_avail)
                ptr = 0
            idxs.append(int(win_order[ptr]) * args.seq_len)
            ptr += 1
        seqs = np.stack([tr[o : o + args.seq_len + 1] for o in idxs], axis=0)
        lr = args.lr * (st / warm) if st < warm else args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, args.steps - warm))))
        loss = step_fn(mx.array(seqs[:, :-1]), mx.array(seqs[:, 1:]), mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        lv = float(loss.item())
        ema = lv if ema is None else (0.95 * ema + 0.05 * lv)

        if st % 500 == 0 or st == args.steps:
            mx.synchronize()
            dt = time.perf_counter() - t0
            tok_seen = st * args.batch * args.seq_len
            tps = tok_seen / dt
            if st % args.eval_every == 0 or st == args.steps:
                vl = eval_loss(model, va, args.seq_len, 32)
                print(f"step {st:5d}/{args.steps} ({tok_seen/1e6:5.1f}M tok) | tr_ema={ema:.4f} | val={vl:.4f} (ppl {math.exp(vl):5.2f}) | {tps/1e3:5.1f}k tok/s | {dt:5.1f}s", flush=True)
                mx.random.seed(42)
                txt, _ = stream_generate(
                    model, enc, "Once upon a time, a little robot named Pip",
                    max_new_tokens=90, temperature=0.75, top_p=0.9,
                    stop_token=enc.eot_token, print_stream=False,
                )
                print(f"  [Sample @ {tok_seen/1e6:.1f}M] {txt.replace(chr(10), ' ')}\n", flush=True)
            else:
                print(f"step {st:5d}/{args.steps} ({tok_seen/1e6:5.1f}M tok) | tr_ema={ema:.4f} | {tps/1e3:5.1f}k tok/s | {dt:5.1f}s", flush=True)

    # Save checkpoint + config JSON
    ckpt_path = ckpt_dir / "hydra_v4_stories_43m.safetensors"
    model.save_weights(str(ckpt_path))
    ckpt_path.with_suffix(".json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"\nSaved checkpoint to {ckpt_path}", flush=True)

    # Length extrapolation check
    print("\n=== Held-Out Validation Across Context Lengths (Trained at T=512) ===", flush=True)
    for ext_t in (512, 1024, 2048, 4096):
        el = eval_loss(model, va, ext_t, 16 if ext_t <= 1024 else 8)
        print(f"  T={ext_t:4d} | val_loss={el:.4f} | ppl={math.exp(el):.2f}", flush=True)

    # Full adequacy & character-memory generation gallery!
    print("\n=== Adequacy & Character-Memory Generation Gallery (O(1) Cache = 776 KB) ===", flush=True)
    prompts = [
        "Once upon a time, there was a brave little girl named Clara who loved to paint the stars.",
        "Milo found a glowing silver key buried under the old oak tree in his backyard.",
        "\"Why is the sky turning purple?\" asked Timmy, looking up at the clouds with his dog Buster.",
        "One rainy afternoon, a tiny green dragon knocked on Sara's window and asked for a cup of warm soup.",
        "Two best friends, Leo and Maya, wanted to build the tallest treehouse in the forest, but they only had three wooden boards.",
    ]
    for i, pr in enumerate(prompts, 1):
        print(f"\n--- Story {i} ---", flush=True)
        mx.random.seed(100 + i)
        stream_generate(model, enc, pr, max_new_tokens=200, temperature=0.75, top_p=0.9, rep_penalty=1.08, stop_token=enc.eot_token, print_stream=True)


if __name__ == "__main__":
    main()
