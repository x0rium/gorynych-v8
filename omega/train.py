"""Clean GPU Trainer for HYDRA-Omega v3 on Apple Silicon MLX (Byte or BPE via tiktoken)."""

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from hydra_omega import HydraOmega, MuonAdamW, OmegaConfig


def count_params(model) -> int:
    return sum(p.size for _, p in tree_flatten(model.trainable_parameters()))


def load_corpus(path: str, tokenizer: str, max_bytes: int | None = None) -> tuple[np.ndarray, int]:
    raw = Path(path).read_bytes()
    if max_bytes is not None and len(raw) > max_bytes:
        raw = raw[:max_bytes]
    if tokenizer == "byte":
        return np.frombuffer(raw, dtype=np.uint8).astype(np.int32), 256
    import tiktoken
    enc = tiktoken.get_encoding(tokenizer)
    ids = enc.encode(raw.decode("utf-8", errors="replace"), disallowed_special=())
    return np.array(ids, dtype=np.int32), enc.n_vocab


def make_batch(data: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator) -> tuple[mx.array, mx.array]:
    offs = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    seqs = np.stack([data[o : o + seq_len + 1] for o in offs], axis=0)
    x = mx.array(seqs[:, :-1], dtype=mx.int32)
    y = mx.array(seqs[:, 1:], dtype=mx.int32)
    return x, y


def evaluate(model: HydraOmega, val_data: np.ndarray, seq_len: int, n_batches: int = 16, batch_size: int = 4) -> float:
    max_off = len(val_data) - seq_len - 1
    losses = []
    for i in range(n_batches):
        offs = [((i * batch_size + b) * max_off) // max(1, n_batches * batch_size - 1) for b in range(batch_size)]
        seqs = np.stack([val_data[o : o + seq_len + 1] for o in offs], axis=0)
        logits, _ = model(mx.array(seqs[:, :-1], dtype=mx.int32))
        loss = mx.mean(nn.losses.cross_entropy(logits.astype(mx.float32), mx.array(seqs[:, 1:], dtype=mx.int32)))
        losses.append(float(loss.item()))
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser(description="Train HYDRA-Omega v3 on Apple Silicon MLX GPU")
    ap.add_argument("data", type=str, help="Path to text/code corpus")
    ap.add_argument("--preset", type=str, default="small_9m", choices=["tiny_2m", "small_9m", "medium_45m", "base_125m"])
    ap.add_argument("--tokenizer", type=str, default="byte", help="'byte' or tiktoken encoding (e.g. 'gpt2', 'cl100k_base')")
    ap.add_argument("--max-mb", type=float, default=10.0, help="Max MB of corpus to load (0 = all)")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--fp32", action="store_true", help="Train in pure float32 instead of mixed-precision bfloat16")
    ap.add_argument("--no-compile", action="store_true", help="Disable @mx.compile graph fusion")
    ap.add_argument("--save", type=str, default="", help="Optional path to save .safetensors checkpoint")
    args = ap.parse_args()

    max_bytes = int(args.max_mb * 1024 * 1024) if args.max_mb > 0 else None
    tokens, vocab_size = load_corpus(args.data, args.tokenizer, max_bytes=max_bytes)
    split = int(len(tokens) * 0.9)
    tr_data, va_data = tokens[:split], tokens[split:]

    cfg = getattr(OmegaConfig, args.preset)(vocab_size=vocab_size)
    mx.random.seed(42)
    model = HydraOmega(cfg)
    use_bf16 = not args.fp32
    if use_bf16:
        model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    opt = MuonAdamW(model, lr=args.lr, weight_decay=0.01)

    n_params = count_params(model)
    dtype_str = "bf16" if use_bf16 else "fp32"
    print(f"HYDRA-Omega v3 [{args.preset}] | Device={mx.default_device()} | {dtype_str} | compile={not args.no_compile} | Tok={args.tokenizer} (V={vocab_size})")
    print(f"Params={n_params/1e6:.2f}M | O(1) Cache={model.cache_bytes()/1024:.0f} KB | Train={len(tr_data):,} tok | Val={len(va_data):,} tok")

    def loss_fn(m, x, y):
        logits, _ = m(x)
        return mx.mean(nn.losses.cross_entropy(logits.astype(mx.float32), y))

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def raw_step(x, y, lr_arr):
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads, lr=lr_arr)
        return loss

    step_fn = raw_step if args.no_compile else mx.compile(raw_step, inputs=state, outputs=state)
    rng = np.random.default_rng(2026)
    warm = max(20, args.steps // 10)
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        x, y = make_batch(tr_data, args.batch, args.seq_len, rng)
        lr = args.lr * (step / warm) if step < warm else args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm))))
        loss = step_fn(x, y, mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)

        if step % max(1, args.steps // 6) == 0 or step == args.steps:
            dt = time.perf_counter() - t0
            tps = (step * args.batch * args.seq_len) / dt
            print(f"  step {step:4d}/{args.steps} | train_loss={float(loss.item()):.4f} | lr={lr:.2e} | {tps/1e3:6.1f}k tok/s")

    val_loss = evaluate(model, va_data, args.seq_len)
    print(f"\nFinal Val Loss: {val_loss:.4f} (bpb={val_loss/math.log(2):.3f}, ppl={math.exp(val_loss):.2f})")

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(args.save)
        print(f"Saved weights to {args.save}")


if __name__ == "__main__":
    main()
