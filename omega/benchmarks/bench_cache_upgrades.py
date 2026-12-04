"""Head-to-Head Apple M5 Max GPU Showdown: L2-Budget Cache Upgrades (#1 KeyExpand, #3 SWA Hybrid, #1+#3).

Tests 5 architectures across 3 axes:
  Axis 1: Real BPE LM (8.2M unique enwik8 tokens, T=512, Muon+BF16) + Zero-Shot 2K/4K/8K Extrapolation
  Axis 2: High-Load Exact Multi-Key Associative Recall (32 KV pairs, T=256 -> Zero-Shot T=1024!)
  Axis 3: Batch=1 Streaming Decode Speed & RAM at 65,536-Token Context (inside M5 Max 16 MB L2!)
"""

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
from hydra_omega.memory import LayerCache, SWACache


def count_params(model) -> int:
    return sum(p.size for _, p in tree_flatten(model.trainable_parameters()))


def eval_windows(model, va: np.ndarray, seq_len: int, n_windows: int = 24) -> float:
    max_off = len(va) - seq_len - 1
    losses = []
    for i in range(n_windows):
        o = (i * max_off) // max(1, n_windows - 1)
        seq = va[o : o + seq_len + 1]
        lg, _ = model(mx.array(seq[:-1][None, :], dtype=mx.int32))
        vl = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), mx.array(seq[1:][None, :], dtype=mx.int32)))
        losses.append(float(vl.item()))
    return sum(losses) / len(losses)


def bench_decode_64k(model, is_llama: bool = False, n_gen: int = 48) -> float:
    """Measure Batch=1 streaming decode tok/s at 65,536-token context."""
    ctx = 65536
    tok = mx.array([[42]], dtype=mx.int32)
    if is_llama:
        H, HD = model.cfg.n_heads, model.cfg.head_dim
        cache = [
            (mx.zeros((1, H, ctx, HD), dtype=mx.bfloat16), mx.zeros((1, H, ctx, HD), dtype=mx.bfloat16))
            for _ in range(model.cfg.n_layers)
        ]
        mx.eval(cache)
        for _ in range(3):
            lg, c_tmp = model(tok, cache)
            mx.eval(lg, c_tmp)
        mx.synchronize()
        t0 = time.perf_counter()
        cur = cache
        for _ in range(n_gen):
            lg, cur = model(tok, cur)
            tok = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
            mx.eval(tok, cur)
        mx.synchronize()
        return n_gen / (time.perf_counter() - t0)

    # Pre-fill O(1) caches to steady-state max size (ring full, SWA window full at W!)
    H, DV, DK = model.cfg.n_heads, model.cfg.head_dim, model.cfg.key_dim
    W = model.cfg.swa_window
    arrs_a, arrs_b, is_swa = [], [], []
    for layer in model.layers:
        if layer.use_swa:
            arrs_a.append(mx.zeros((1, H, W, DV), dtype=mx.bfloat16))
            arrs_b.append(mx.zeros((1, H, W, DV), dtype=mx.bfloat16))
            is_swa.append(True)
        else:
            c = layer.memory.init_cache(1, dtype=mx.bfloat16)
            arrs_a.append(c.ring)
            arrs_b.append(c.S)
            is_swa.append(False)
    mx.eval(arrs_a, arrs_b)

    @mx.compile
    def step(t_in, a_list, b_list):
        cin = [
            SWACache(k=a, v=b, pos=ctx) if swa else LayerCache(ring=a, S=b, pos=ctx)
            for a, b, swa in zip(a_list, b_list, is_swa)
        ]
        lg, cout = model(t_in, cin)
        nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
        oa = [c.k if swa else c.ring for c, swa in zip(cout, is_swa)]
        ob = [c.v if swa else c.S for c, swa in zip(cout, is_swa)]
        return nxt, oa, ob

    for _ in range(5):
        tok, arrs_a, arrs_b = step(tok, arrs_a, arrs_b)
        mx.eval(tok, arrs_a, arrs_b)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_gen):
        tok, arrs_a, arrs_b = step(tok, arrs_a, arrs_b)
        mx.eval(tok, arrs_a, arrs_b)
    mx.synchronize()
    return n_gen / (time.perf_counter() - t0)


def run_axis1_bpe(steps: int = 2000, batch_size: int = 8, seq_len: int = 512, peak_lr: float = 2.5e-3):
    tok_cache = OMEGA_DIR / "checkpoints" / "enwik8_gpt2.npy"
    ids = np.load(tok_cache)
    V = 50257
    split = int(len(ids) * 0.90)
    tr, va = ids[:split], ids[split:]
    n_avail = (len(tr) - 1) // seq_len

    print("=" * 110, flush=True)
    print(f"  AXIS 1 & 3: BPE LM ({steps*batch_size*seq_len/1e6:.2f}M unique tok, T=512, Muon+BF16) + 8K Extrapolation + 64K Decode", flush=True)
    print("=" * 110, flush=True)
    print(f"  {'Model (D=512, 8L, Tied)':<34s} | {'Params':>6} | {'RAM@64K':>8} | {'Val512':>6} | {'ppl512':>6} | {'ppl4K':>6} | {'ppl8K':>6} | {'Tr t/s':>6} | {'Dec64K':>7}", flush=True)
    print("  " + "-" * 106, flush=True)

    specs = [
        ("A0: Llama-3 8L (Full RoPE Attn)", True, lambda: LlamaBaseline(LlamaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, tie_embeddings=True))),
        ("B0: HYDRA-v4 8L (Base DK=64)", False, lambda: HydraOmega(OmegaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, shared_ffn_dim=1024, gated_decay=True, tie_embeddings=True))),
        ("C1: #1 KeyExpand 2x (DK=128)", False, lambda: HydraOmega(OmegaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, key_expand=2, shared_ffn_dim=1024, gated_decay=True, tie_embeddings=True))),
        ("C3: #3 SWA Hybrid (6:2, W=512)", False, lambda: HydraOmega(OmegaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, swa_every=4, swa_window=512, shared_ffn_dim=1024, gated_decay=True, tie_embeddings=True))),
        ("C13: #1+#3 KeyExp2x + SWA 6:2", False, lambda: HydraOmega(OmegaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, key_expand=2, swa_every=4, swa_window=512, shared_ffn_dim=1024, gated_decay=True, tie_embeddings=True))),
    ]

    for name, is_llama, ctor in specs:
        mx.random.seed(42)
        m = ctor()
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
        opt = MuonAdamW(m, lr=peak_lr, weight_decay=0.01)

        def loss_fn(mod, x, y):
            lg, _ = mod(x)
            return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), y))

        lg_fn = nn.value_and_grad(m, loss_fn)
        state = [m.state, opt.state]

        def rstep(x, y, lr_a):
            l, g = lg_fn(m, x, y)
            opt.update(m, g, lr=lr_a)
            return l

        sfn = mx.compile(rstep, inputs=state, outputs=state)
        rng = np.random.default_rng(2026)
        win_order = rng.permutation(n_avail)
        warm = max(50, steps // 10)

        zlr = mx.array(0.0, dtype=mx.float32)
        for _ in range(2):
            sd = np.stack([tr[i * seq_len : i * seq_len + seq_len + 1] for i in range(batch_size)], axis=0)
            mx.eval(sfn(mx.array(sd[:, :-1]), mx.array(sd[:, 1:]), zlr), state)
        opt._step[0] = mx.array(0.0, dtype=mx.float32)
        mx.synchronize()

        t0 = time.perf_counter()
        ptr = 0
        for st in range(1, steps + 1):
            idxs = [int(win_order[(ptr + b) % n_avail]) * seq_len for b in range(batch_size)]
            ptr += batch_size
            seqs = np.stack([tr[o : o + seq_len + 1] for o in idxs], axis=0)
            lr = peak_lr * (st / warm) if st < warm else peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
            l = sfn(mx.array(seqs[:, :-1]), mx.array(seqs[:, 1:]), mx.array(lr, dtype=mx.float32))
            mx.eval(l, state)
        mx.synchronize()
        dt = time.perf_counter() - t0
        tr_tps = (steps * batch_size * seq_len) / dt

        v512 = eval_windows(m, va, 512, 24)
        v4k = eval_windows(m, va, 4096, 8)
        v8k = eval_windows(m, va, 8192, 6)
        dec64k = bench_decode_64k(m, is_llama=is_llama, n_gen=48)
        pm = count_params(m) / 1e6
        ram_mb = (m.kv_cache_bytes(65536, 1, 2) if is_llama else m.cache_bytes(1, 2)) / (1024 * 1024)
        ram_s = f"{ram_mb:6.1f}MB" if ram_mb >= 10 else f"{ram_mb:6.2f}MB"

        print(
            f"  {name:<34s} | {pm:5.2f}M | {ram_s:>8} | {v512:6.4f} | {math.exp(v512):6.2f} | "
            f"{math.exp(v4k):6.2f} | {math.exp(v8k):6.2f} | {tr_tps/1e3:5.1f}k | {dec64k:5.0f}/s",
            flush=True,
        )
        del m, opt


def run_axis2_highload_mqar(steps: int = 800, batch_size: int = 32):
    """High-Load Exact Multi-Key Associative Recall (32 random KV pairs in 256 tok -> Zero-Shot 1024 tok!).

    Keys: 1..96, Values: 97..192, Distractors: 193..250.
    Trains at T=256 (32 KV pairs + 128 distractors + 32 queries = 256 tok).
    Tests at T=256 (in-dist) AND Zero-Shot T=1024 (32 KV pairs + 896 distractors + 32 queries — BEYOND SWA window W=128!).
    """
    print("\n" + "=" * 110, flush=True)
    print(f"  AXIS 2: HIGH-LOAD EXACT ASSOCIATIVE RECALL (32 KV pairs, D=256, 4L, SWA W=128 -> Zero-Shot T=1024!)", flush=True)
    print("=" * 110, flush=True)

    def make_batch(B: int, seq_len: int, n_pairs: int, rng: np.random.Generator):
        xs = np.zeros((B, seq_len), dtype=np.int32)
        ys = np.full((B, seq_len), -100, dtype=np.int32)
        n_dist = seq_len - 4 * n_pairs
        assert n_dist >= 0
        for b in range(B):
            ks = rng.choice(np.arange(1, 97), size=n_pairs, replace=False)
            vs = rng.integers(97, 193, size=n_pairs)
            p = 0
            for k, v in zip(ks, vs):
                xs[b, p], xs[b, p + 1] = k, v
                p += 2
            xs[b, p : p + n_dist] = rng.integers(193, 251, size=n_dist)
            p += n_dist
            order = rng.permutation(n_pairs)
            for idx in order:
                xs[b, p] = ks[idx]
                xs[b, p + 1] = vs[idx]
                ys[b, p] = vs[idx]
                p += 2
        return mx.array(xs), mx.array(ys)

    def eval_mqar(model, seq_len: int, n_pairs: int = 32):
        erng = np.random.default_rng(777)
        xe, ye = make_batch(64, seq_len, n_pairs, erng)
        lg, _ = model(xe)
        preds = mx.argmax(lg, axis=-1)
        mask = (ye != -100)
        return 100.0 * float(mx.sum((preds == ye) & mask).item()) / float(mx.sum(mask).item())

    specs = [
        ("A0: Llama-3 4L (RoPE Attn)", lambda: LlamaBaseline(LlamaConfig(vocab_size=256, d_model=256, n_layers=4, n_heads=4, ffn_dim=704, tie_embeddings=True))),
        ("B0: HYDRA-v4 4L (Base DK=64)", lambda: HydraOmega(OmegaConfig(vocab_size=256, d_model=256, n_layers=4, n_heads=4, n_experts=8, shared_ffn_dim=512, gated_decay=True, tie_embeddings=True))),
        ("C1: #1 KeyExpand 2x (DK=128)", lambda: HydraOmega(OmegaConfig(vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=2, n_experts=8, shared_ffn_dim=512, gated_decay=True, tie_embeddings=True))),
        ("C3: #3 SWA Hybrid (3:1, W=128)", lambda: HydraOmega(OmegaConfig(vocab_size=256, d_model=256, n_layers=4, n_heads=4, swa_every=4, swa_window=128, n_experts=8, shared_ffn_dim=512, gated_decay=True, tie_embeddings=True))),
        ("C13: #1+#3 KeyExp2x + SWA 3:1", lambda: HydraOmega(OmegaConfig(vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=2, swa_every=4, swa_window=128, n_experts=8, shared_ffn_dim=512, gated_decay=True, tie_embeddings=True))),
    ]

    print(f"  {'Model (D=256, 4L, 32 KV pairs)':<34s} | {'Params':>6} | {'Acc@256 (in-dist)':>17} | {'Acc@512 (2x ZS)':>15} | {'Acc@1024 (4x ZS)':>16}", flush=True)
    print("  " + "-" * 98, flush=True)

    for name, ctor in specs:
        mx.random.seed(42)
        m = ctor()
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
        opt = MuonAdamW(m, lr=4e-3, weight_decay=0.01)

        def loss_fn(mod, x, y):
            lg, _ = mod(x)
            mask = (y != -100).astype(mx.float32)
            sy = mx.where(y != -100, y, 0)
            return mx.sum(nn.losses.cross_entropy(lg.astype(mx.float32), sy, reduction="none") * mask) / (mx.sum(mask) + 1e-6)

        lg_fn = nn.value_and_grad(m, loss_fn)
        state = [m.state, opt.state]
        def rstep(x, y, lr_a):
            l, g = lg_fn(m, x, y)
            opt.update(m, g, lr=lr_a)
            return l
        sfn = mx.compile(rstep, inputs=state, outputs=state)
        rng = np.random.default_rng(123)
        warm = 60
        for st in range(1, steps + 1):
            xb, yb = make_batch(batch_size, 256, 32, rng)
            lr = 4e-3 * (st / warm) if st < warm else 4e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
            mx.eval(sfn(xb, yb, mx.array(lr, dtype=mx.float32)), state)
        mx.synchronize()

        a256 = eval_mqar(m, 256, 32)
        a512 = eval_mqar(m, 512, 32)
        a1024 = eval_mqar(m, 1024, 32)
        pm = count_params(m) / 1e6
        print(f"  {name:<34s} | {pm:5.2f}M | {a256:16.1f}% | {a512:14.1f}% | {a1024:15.1f}%", flush=True)
        del m, opt


if __name__ == "__main__":
    run_axis1_bpe(steps=2000, batch_size=8, seq_len=512, peak_lr=2.5e-3)
    run_axis2_highload_mqar(steps=800, batch_size=32)
