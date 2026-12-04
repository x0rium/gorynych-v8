"""Apple M5 Max Metal GPU Showdown: HYDRA-Omega v3 vs Modern Llama-3 (Muon) at Byte & BPE Scales."""

import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from hydra_omega import HydraOmega, LlamaBaseline, LlamaConfig, MuonAdamW, OmegaConfig


def count_params(model) -> int:
    return sum(p.size for _, p in tree_flatten(model.trainable_parameters()))


def bench_model(
    name: str,
    model,
    tr_data: np.ndarray,
    va_data: np.ndarray,
    steps: int,
    batch_size: int,
    seq_len: int,
    peak_lr: float,
    ram_16k_str: str,
) -> dict:
    mx.eval(model.parameters())
    opt = MuonAdamW(model, lr=peak_lr, weight_decay=0.01)

    def loss_fn(m, x, y):
        logits, _ = m(x)
        return mx.mean(nn.losses.cross_entropy(logits, y))

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(2026)
    warm = max(20, steps // 10)

    # Warmup 2 steps for Metal shader compilation
    for _ in range(2):
        offs = rng.integers(0, len(tr_data) - seq_len - 1, size=batch_size)
        seqs = np.stack([tr_data[o : o + seq_len + 1] for o in offs], axis=0)
        l, g = loss_and_grad(model, mx.array(seqs[:, :-1]), mx.array(seqs[:, 1:]))
        mx.eval(l, g)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        offs = rng.integers(0, len(tr_data) - seq_len - 1, size=batch_size)
        seqs = np.stack([tr_data[o : o + seq_len + 1] for o in offs], axis=0)
        lr = (
            peak_lr * (step / warm)
            if step < warm
            else peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
        )
        loss, grads = loss_and_grad(model, mx.array(seqs[:, :-1]), mx.array(seqs[:, 1:]))
        opt.update(model, grads, lr=lr)
        mx.eval(loss, model.parameters(), opt.m1, opt.m2)
    dt = time.perf_counter() - t0
    tr_tps = (steps * batch_size * seq_len) / dt

    # Evaluate on 16 deterministic validation windows
    max_off = len(va_data) - seq_len - 1
    v_losses = []
    for i in range(16):
        o = (i * max_off) // 15
        seq = va_data[o : o + seq_len + 1]
        lg, _ = model(mx.array(seq[:-1][None, :]))
        vl = mx.mean(nn.losses.cross_entropy(lg, mx.array(seq[1:][None, :])))
        v_losses.append(float(vl.item()))
    val_loss = sum(v_losses) / len(v_losses)

    params_m = count_params(model) / 1e6
    print(
        f"  {name:<34} | {params_m:6.2f}M | {ram_16k_str:>8} | {val_loss:7.4f} | "
        f"{math.exp(val_loss):7.2f} | {tr_tps/1e3:7.1f}k | {dt:5.1f}s"
    )
    return {"name": name, "params_m": params_m, "val_loss": val_loss, "tps": tr_tps, "wall": dt}


def run_bpe_scale_showdown():
    enwik_path = Path(__file__).resolve().parents[1] / "data" / "enwik8"
    if not enwik_path.exists():
        print(f"[ERR] Missing {enwik_path}")
        return

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    print(f"Loading 20 MB of enwik8 & tokenizing with GPT-2 BPE (V={enc.n_vocab})...")
    raw = enwik_path.read_bytes()[: 20 * 1024 * 1024].decode("utf-8", errors="replace")
    ids = np.array(enc.encode(raw, disallowed_special=()), dtype=np.int32)
    split = int(len(ids) * 0.9)
    tr, va = ids[:split], ids[split:]
    print(f"Tokenized: {len(tr):,} train tokens | {len(va):,} val tokens | Device={mx.default_device()}\n")

    print("=" * 96)
    print("  GPU SCALE SHOWDOWN 1 (BPE GPT-2, V=50257): ~45M-75M (D=512, 8L-12L, T=512, Muon)")
    print("=" * 96)
    print(f"  {'Architecture (200 steps x B=4 x T=512)':<34} | {'Params':>7} | {'RAM@16K':>8} | {'ValLoss':>7} | {'ppl':>7} | {'Tr tok/s':>8} | {'Wall':>6}")
    print("  " + "-" * 92)

    # 1. Llama-3 ~68M (D=512, 8L, FFN=1536, V=50257)
    mx.random.seed(42)
    lcfg = LlamaConfig(vocab_size=enc.n_vocab, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536)
    lmod = LlamaBaseline(lcfg)
    lram = f"{lmod.kv_cache_bytes(16384)/(1024*1024):.0f} MB"
    bench_model("Llama-3 8L Dense (RoPE+SwiGLU)", lmod, tr, va, steps=200, batch_size=4, seq_len=512, peak_lr=2e-3, ram_16k_str=lram)
    del lmod

    # 2. HYDRA-Omega v3 ~60M (D=512, 8L, E=16 Butterfly-2, Householder Padé-Delta, O(1) RAM!)
    mx.random.seed(42)
    ocfg = OmegaConfig(vocab_size=enc.n_vocab, d_model=512, n_layers=8, n_heads=8, n_experts=16, shared_ffn_dim=1024, chunk_size=32)
    omod = HydraOmega(ocfg)
    oram = f"{omod.cache_bytes()/(1024):.0f} KB"
    bench_model("HYDRA-Omega v3 8L (O(1) GPU!)", omod, tr, va, steps=200, batch_size=4, seq_len=512, peak_lr=2e-3, ram_16k_str=oram)
    del omod

    # 3. HYDRA-Omega v3 12L (~70M — MATCHED to Llama-3 8L params, 50% DEEPER!)
    mx.random.seed(42)
    ocfg12 = OmegaConfig(vocab_size=enc.n_vocab, d_model=512, n_layers=12, n_heads=8, n_experts=16, shared_ffn_dim=1024, chunk_size=32)
    omod12 = HydraOmega(ocfg12)
    oram12 = f"{omod12.cache_bytes()/(1024):.0f} KB"
    bench_model("HYDRA-Omega v3 12L (Matched!)", omod12, tr, va, steps=200, batch_size=4, seq_len=512, peak_lr=2e-3, ram_16k_str=oram12)
    del omod12

    print()
    print("=" * 96)
    print("  GPU SCALE SHOWDOWN 2 (BPE GPT-2, D=1024, ~150M-200M): 12L x T=512, Muon")
    print("=" * 96)
    print(f"  {'Architecture (100 steps x B=2 x T=512)':<34} | {'Params':>7} | {'RAM@16K':>8} | {'ValLoss':>7} | {'ppl':>7} | {'Tr tok/s':>8} | {'Wall':>6}")
    print("  " + "-" * 92)

    mx.random.seed(42)
    lcfg_big = LlamaConfig(vocab_size=enc.n_vocab, d_model=1024, n_layers=10, n_heads=16, ffn_dim=2816)
    lmod_big = LlamaBaseline(lcfg_big)
    lram_big = f"{lmod_big.kv_cache_bytes(16384)/(1024*1024):.0f} MB"
    bench_model("Llama-3 10L D=1024 (RoPE+SwiGLU)", lmod_big, tr, va, steps=100, batch_size=2, seq_len=512, peak_lr=1.5e-3, ram_16k_str=lram_big)
    del lmod_big

    mx.random.seed(42)
    ocfg_big = OmegaConfig(vocab_size=enc.n_vocab, d_model=1024, n_layers=12, n_heads=16, n_experts=16, shared_ffn_dim=2048, chunk_size=32)
    omod_big = HydraOmega(ocfg_big)
    oram_big = f"{omod_big.cache_bytes()/(1024*1024):.1f} MB"
    bench_model("HYDRA-Omega v3 12L D=1024 (O(1))", omod_big, tr, va, steps=100, batch_size=2, seq_len=512, peak_lr=1.5e-3, ram_16k_str=oram_big)
    del omod_big


if __name__ == "__main__":
    run_bpe_scale_showdown()
