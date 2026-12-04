"""Apple M5 Max Metal GPU Showdown: HYDRA-Omega v3 vs Modern Llama-3 (Muon, BF16 + mx.compile)."""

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
    use_bf16: bool = True,
    use_compile: bool = True,
) -> dict:
    if use_bf16:
        model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    opt = MuonAdamW(model, lr=peak_lr, weight_decay=0.01)

    def loss_fn(m, x, y):
        logits, _ = m(x)
        return mx.mean(nn.losses.cross_entropy(logits.astype(mx.float32), y))

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def raw_step(x, y, lr_arr):
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads, lr=lr_arr)
        return loss

    step_fn = mx.compile(raw_step, inputs=state, outputs=state) if use_compile else raw_step
    rng = np.random.default_rng(2026)
    warm = max(20, steps // 10)

    # Warmup 2 steps for Metal shader compilation (with lr=0 so weights stay untouched!)
    zero_lr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        offs = rng.integers(0, len(tr_data) - seq_len - 1, size=batch_size)
        seqs = np.stack([tr_data[o : o + seq_len + 1] for o in offs], axis=0)
        l = step_fn(mx.array(seqs[:, :-1]), mx.array(seqs[:, 1:]), zero_lr)
        mx.eval(l, state)
    # Reset optimizer step counter after zero-lr warmup
    opt._step[0] = mx.array(0.0, dtype=mx.float32)
    mx.synchronize()

    rng = np.random.default_rng(2026)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        offs = rng.integers(0, len(tr_data) - seq_len - 1, size=batch_size)
        seqs = np.stack([tr_data[o : o + seq_len + 1] for o in offs], axis=0)
        lr = (
            peak_lr * (step / warm)
            if step < warm
            else peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
        )
        loss = step_fn(mx.array(seqs[:, :-1]), mx.array(seqs[:, 1:]), mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
    mx.synchronize()
    dt = time.perf_counter() - t0
    tr_tps = (steps * batch_size * seq_len) / dt

    # Evaluate on 16 deterministic validation windows
    max_off = len(va_data) - seq_len - 1
    v_losses = []
    for i in range(16):
        o = (i * max_off) // 15
        seq = va_data[o : o + seq_len + 1]
        lg, _ = model(mx.array(seq[:-1][None, :]))
        vl = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), mx.array(seq[1:][None, :])))
        v_losses.append(float(vl.item()))
    val_loss = sum(v_losses) / len(v_losses)

    params_m = count_params(model) / 1e6
    print(
        f"  {name:<34} | {params_m:6.2f}M | {ram_16k_str:>8} | {val_loss:7.4f} | "
        f"{math.exp(val_loss):7.2f} | {tr_tps/1e3:7.1f}k | {dt:5.1f}s"
    )
    return {"name": name, "params_m": params_m, "val_loss": val_loss, "tps": tr_tps, "wall": dt}


def bench_context_scaling(vocab_size: int):
    """Compare BF16 + mx.compile training step throughput across T = 512 .. 4096."""
    print()
    print("=" * 96)
    print("  GPU CONTEXT-SCALING SHOWDOWN (68M-78M, D=512, 8L, BF16 + mx.compile, constant 4096 tok/step)")
    print("=" * 96)
    print(f"  {'SeqLen T (B x T = 4096 tok)':<30} | {'Llama-3 tok/s':>14} | {'HYDRA-v3 tok/s':>15} | {'HYDRA vs Llama':>15}")
    print("  " + "-" * 84)

    for T in (512, 1024, 2048, 4096):
        B = 4096 // T
        x = mx.random.randint(0, vocab_size, (B, T), dtype=mx.int32)
        y = mx.random.randint(0, vocab_size, (B, T), dtype=mx.int32)
        mx.eval(x, y)

        tps_res = {}
        for tag, mod in [
            ("llama", LlamaBaseline(LlamaConfig(vocab_size=vocab_size, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536))),
            ("hydra", HydraOmega(OmegaConfig(vocab_size=vocab_size, d_model=512, n_layers=8, n_heads=8, n_experts=16, shared_ffn_dim=1024, chunk_size=32))),
        ]:
            mod.set_dtype(mx.bfloat16)
            mx.eval(mod.parameters())
            opt = MuonAdamW(mod, lr=2e-3)
            state = [mod.state, opt.state]
            lg = nn.value_and_grad(mod, lambda m, a, b: mx.mean(nn.losses.cross_entropy(m(a)[0].astype(mx.float32), b)))
            def rstep(a, b, lr):
                l, g = lg(mod, a, b)
                opt.update(mod, g, lr=lr)
                return l
            sfn = mx.compile(rstep, inputs=state, outputs=state)
            lr = mx.array(2e-3, dtype=mx.float32)
            for _ in range(2):
                mx.eval(sfn(x, y, lr), state)
            mx.synchronize()
            iters = 6
            t0 = time.perf_counter()
            for _ in range(iters):
                mx.eval(sfn(x, y, lr), state)
            mx.synchronize()
            tps_res[tag] = (iters * B * T) / (time.perf_counter() - t0)
            del mod, opt

        ratio = tps_res["hydra"] / tps_res["llama"]
        print(f"  T={T:4d} (B={B:1d} x {T:4d})             | {tps_res['llama']/1e3:12.1f}k | {tps_res['hydra']/1e3:13.1f}k | {ratio:13.2f}x")


def run_bpe_scale_showdown():
    enwik_path = OMEGA_DIR.parent / "data" / "enwik8"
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
    print(f"Tokenized: {len(tr):,} train tokens | {len(va):,} val tokens | Device={mx.default_device()} | BF16+compile\n")

    print("=" * 96)
    print("  GPU SCALE SHOWDOWN 1 (BPE GPT-2, V=50257): ~68M-78M (D=512, 8L-12L, T=512, Muon, BF16)")
    print("=" * 96)
    print(f"  {'Architecture (200 steps x B=4 x T=512)':<34} | {'Params':>7} | {'RAM@16K':>8} | {'ValLoss':>7} | {'ppl':>7} | {'Tr tok/s':>8} | {'Wall':>6}")
    print("  " + "-" * 92)

    mx.random.seed(42)
    lcfg = LlamaConfig(vocab_size=enc.n_vocab, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536)
    lmod = LlamaBaseline(lcfg)
    lram = f"{lmod.kv_cache_bytes(16384)/(1024*1024):.0f} MB"
    bench_model("Llama-3 8L Dense (BF16+compile)", lmod, tr, va, steps=200, batch_size=4, seq_len=512, peak_lr=2e-3, ram_16k_str=lram)
    del lmod

    mx.random.seed(42)
    ocfg = OmegaConfig(vocab_size=enc.n_vocab, d_model=512, n_layers=8, n_heads=8, n_experts=16, shared_ffn_dim=1024, chunk_size=32)
    omod = HydraOmega(ocfg)
    oram = f"{omod.cache_bytes()/(1024):.0f} KB"
    bench_model("HYDRA-Omega v3 8L (BF16+Metal!)", omod, tr, va, steps=200, batch_size=4, seq_len=512, peak_lr=2e-3, ram_16k_str=oram)
    del omod

    mx.random.seed(42)
    ocfg12 = OmegaConfig(vocab_size=enc.n_vocab, d_model=512, n_layers=12, n_heads=8, n_experts=16, shared_ffn_dim=1024, chunk_size=32)
    omod12 = HydraOmega(ocfg12)
    oram12 = f"{omod12.cache_bytes()/(1024):.0f} KB"
    bench_model("HYDRA-Omega v3 12L (Matched!)", omod12, tr, va, steps=200, batch_size=4, seq_len=512, peak_lr=2e-3, ram_16k_str=oram12)
    del omod12

    print()
    print("=" * 96)
    print("  GPU SCALE SHOWDOWN 2 (BPE GPT-2, D=1024, ~205M-231M): 10L-12L x T=512, Muon, BF16")
    print("=" * 96)
    print(f"  {'Architecture (100 steps x B=2 x T=512)':<34} | {'Params':>7} | {'RAM@16K':>8} | {'ValLoss':>7} | {'ppl':>7} | {'Tr tok/s':>8} | {'Wall':>6}")
    print("  " + "-" * 92)

    mx.random.seed(42)
    lcfg_big = LlamaConfig(vocab_size=enc.n_vocab, d_model=1024, n_layers=10, n_heads=16, ffn_dim=2816)
    lmod_big = LlamaBaseline(lcfg_big)
    lram_big = f"{lmod_big.kv_cache_bytes(16384)/(1024*1024):.0f} MB"
    bench_model("Llama-3 10L D=1024 (BF16+comp)", lmod_big, tr, va, steps=100, batch_size=2, seq_len=512, peak_lr=1.5e-3, ram_16k_str=lram_big)
    del lmod_big

    mx.random.seed(42)
    ocfg_big = OmegaConfig(vocab_size=enc.n_vocab, d_model=1024, n_layers=12, n_heads=16, n_experts=16, shared_ffn_dim=2048, chunk_size=32)
    omod_big = HydraOmega(ocfg_big)
    oram_big = f"{omod_big.cache_bytes()/(1024*1024):.1f} MB"
    bench_model("HYDRA-Omega v3 12L D=1024 (O(1))", omod_big, tr, va, steps=100, batch_size=2, seq_len=512, peak_lr=1.5e-3, ram_16k_str=oram_big)
    del omod_big

    bench_context_scaling(enc.n_vocab)


if __name__ == "__main__":
    run_bpe_scale_showdown()
