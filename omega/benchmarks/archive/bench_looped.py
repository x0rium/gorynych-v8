"""HYDRA-Omega v4-Loop (Ouro/Huginn Looped Sandwich + Loop-Specific Padé + Multi-Exit) Showdowns.

Arena 1 (BPE Language Modeling, 6.14M unique tokens on enwik8, D=512, Muon+BF16):
  - Llama-3 8L (53.0M, Unlooped)
  - HYDRA-Omega v4 8L (43.0M, Unlooped)
  - HYDRA-Omega v4-Loop (43.0M, Sandwich 2+4x3+2 = 16 eff L, Shared Padé, Single-Exit)
  - HYDRA-Omega v4-Loop+ (43.0M, Sandwich 2+4x3+2 = 16 eff L, Loop-Specific Padé + Ouro Multi-Exit)
  Evaluates per-exit ppl (K=1,2,3,4) AND zero-shot context extrapolation (T=512 -> 4K -> 8K).

Arena 2 (Latent Multi-Hop Pointer-Chasing Reasoning — ZERO CoT tokens!):
  - Exact same 4-layer physical param budget (~2.4M, D=256):
    Unlooped Llama-3 4L vs Unlooped HYDRA-v4 4L vs Looped HYDRA-v4-Loop (1+2xK+1, Ouro Multi-Exit).
  - Tests 1-hop..4-hop + ZERO-SHOT 5-hop & 6-hop accuracy as a function of test-time thinking loops K=1..6!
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


def count_params(model) -> int:
    return sum(p.size for _, p in tree_flatten(model.trainable_parameters()))


def eval_bpe_windows(model, va: np.ndarray, seq_len: int, n_windows: int = 24, n_loops: int | None = None) -> float:
    max_off = len(va) - seq_len - 1
    losses = []
    for i in range(n_windows):
        o = (i * max_off) // max(1, n_windows - 1)
        seq = va[o : o + seq_len + 1]
        if isinstance(model, HydraOmega) and n_loops is not None:
            lg, _ = model(mx.array(seq[:-1][None, :], dtype=mx.int32), n_loops=n_loops)
        else:
            lg, _ = model(mx.array(seq[:-1][None, :], dtype=mx.int32))
        vl = mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), mx.array(seq[1:][None, :], dtype=mx.int32)))
        losses.append(float(vl.item()))
    return sum(losses) / len(losses)


def run_arena1_bpe(steps: int = 1500, batch_size: int = 8, seq_len: int = 512, peak_lr: float = 2.5e-3):
    tok_cache = OMEGA_DIR / "checkpoints" / "enwik8_gpt2.npy"
    if not tok_cache.exists():
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        raw = (OMEGA_DIR.parent / "data" / "enwik8").read_bytes().decode("utf-8", errors="replace")
        ids = np.array(enc.encode(raw, disallowed_special=()), dtype=np.int32)
        tok_cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(tok_cache, ids)
    else:
        ids = np.load(tok_cache)
    V = 50257
    split = int(len(ids) * 0.90)
    tr, va = ids[:split], ids[split:]
    n_avail = (len(tr) - 1) // seq_len

    print("=" * 98, flush=True)
    print(f"  ARENA 1: BPE LANGUAGE MODELING ({steps} steps x B={batch_size} x T={seq_len} = {steps*batch_size*seq_len/1e6:.2f}M unique tok, Muon+BF16)", flush=True)
    print("=" * 98, flush=True)
    print(f"  {'Model (D=512, Tied Emb)':<38s} | {'Params':>6} | {'EffL':>4} | {'Val512':>7} | {'ppl512':>6} | {'ppl4K':>6} | {'ppl8K':>6} | {'tok/s':>6}", flush=True)
    print("  " + "-" * 94, flush=True)

    specs = [
        ("Llama-3 8L (Unlooped, 256MB KV)", False, lambda: LlamaBaseline(LlamaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, tie_embeddings=True)), 8),
        ("HYDRA-v4 8L (Unlooped, 0.76MB)", False, lambda: HydraOmega(OmegaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, shared_ffn_dim=1024, gated_decay=True, tie_embeddings=True)), 8),
        ("HYDRA-v4-Loop (2+4x3+2, SingleExit)", False, lambda: HydraOmega(OmegaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, shared_ffn_dim=1024, n_prelude=2, n_coda=2, n_loops=3, loop_specific_pade=False, gated_decay=True, tie_embeddings=True)), 16),
        ("HYDRA-v4-Loop+ (LoopPadé+MultiExit)", True, lambda: HydraOmega(OmegaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, shared_ffn_dim=1024, n_prelude=2, n_coda=2, n_loops=3, loop_specific_pade=True, gated_decay=True, tie_embeddings=True)), 16),
    ]

    for name, multi_exit, ctor, eff_l in specs:
        mx.random.seed(42)
        model = ctor()
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        opt = MuonAdamW(model, lr=peak_lr, weight_decay=0.01)

        if multi_exit:
            # Ouro linearly-weighted deep supervision across exits K=1, 2, 3 (weights 1/6, 2/6, 3/6)
            K = model.cfg.n_loops
            w_sum = sum(range(1, K + 1))
            exit_w = [k / w_sum for k in range(1, K + 1)]

            def loss_fn(m, x, y):
                exits, _ = m(x, return_all_exits=True)
                total = mx.array(0.0, dtype=mx.float32)
                for wk, lg in zip(exit_w, exits):
                    total = total + wk * mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), y))
                return total
        else:
            def loss_fn(m, x, y):
                lg, _ = m(x)
                return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), y))

        lg_fn = nn.value_and_grad(model, loss_fn)
        state = [model.state, opt.state]

        def rstep(x, y, lr_arr):
            l, g = lg_fn(model, x, y)
            opt.update(model, g, lr=lr_arr)
            return l

        sfn = mx.compile(rstep, inputs=state, outputs=state)
        rng = np.random.default_rng(2026)
        win_order = rng.permutation(n_avail)
        warm = max(25, steps // 10)

        # Warmup 2 steps at lr=0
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
        tps = (steps * batch_size * seq_len) / dt

        v512 = eval_bpe_windows(model, va, 512, 24)
        v4k = eval_bpe_windows(model, va, 4096, 8)
        v8k = eval_bpe_windows(model, va, 8192, 6)
        pm = count_params(model) / 1e6
        print(
            f"  {name:<38s} | {pm:5.2f}M | {eff_l:4d} | {v512:7.4f} | {math.exp(v512):6.2f} | "
            f"{math.exp(v4k):6.2f} | {math.exp(v8k):6.2f} | {tps/1e3:5.1f}k",
            flush=True,
        )

        if isinstance(model, HydraOmega) and model.cfg.n_loops > 1:
            per_k = []
            for k_test in (1, 2, 3, 4):
                lk = eval_bpe_windows(model, va, 512, 24, n_loops=k_test)
                per_k.append(f"K={k_test}:{math.exp(lk):.2f}")
            print(f"    -> Test-Time Compute Anytime Exits (ppl@512): {' | '.join(per_k)}", flush=True)
        del model, opt


def run_arena2_multihop(steps: int = 1200, batch_size: int = 64):
    """Pure Latent Multi-Hop Pointer Chasing (ZERO Chain-of-Thought tokens!).

    Graph: random permutation p over 10 nodes (ids 1..10) written cleanly as
      `u <ARROW> v <SEP> ... <QUERY> <HOP_h> start -> target`
    Trained on hops h in {1, 2, 3, 4}; evaluated on {1, 2, 3, 4} AND zero-shot {5, 6}!
    """
    print("\n" + "=" * 98, flush=True)
    print(f"  ARENA 2: LATENT MULTI-HOP POINTER CHASING (ZERO CoT! 4 physical layers, D=256, {steps} steps)", flush=True)
    print("=" * 98, flush=True)

    N_NODES = 10
    ARROW, SEP, QTOK = 20, 21, 22
    # 1..10 = nodes, 30..36 = <HOP_1>..<HOP_6>, 0 = pad
    # Layout: [10 edges x 3 tok (u, ARROW, v) = 30 tok] + [SEP] + [8 queries x 4 tok (QTOK, HOP_h, s, ans) = 32 tok] + [1 pad] = 64 tok!
    SEQ_LEN = 64

    def make_batch(B: int, hops_pool: list[int], rng: np.random.Generator):
        xs = np.zeros((B, SEQ_LEN), dtype=np.int32)
        ys = np.full((B, SEQ_LEN), -100, dtype=np.int32)
        for b in range(B):
            perm = rng.permutation(N_NODES) + 1  # 1..10
            nxt = {i + 1: int(perm[i]) for i in range(N_NODES)}
            edge_order = rng.permutation(N_NODES) + 1
            p = 0
            for u in edge_order:
                xs[b, p] = u
                xs[b, p + 1] = ARROW
                xs[b, p + 2] = nxt[int(u)]
                p += 3
            xs[b, p] = SEP
            p += 1
            for _ in range(8):
                h = int(rng.choice(hops_pool))
                s = int(rng.integers(1, N_NODES + 1))
                cur = s
                for _ in range(h):
                    cur = nxt[cur]
                xs[b, p] = QTOK
                xs[b, p + 1] = 29 + h  # <HOP_h>
                xs[b, p + 2] = s       # start node
                xs[b, p + 3] = cur     # answer
                ys[b, p + 2] = cur     # supervise prediction at position p+2!
                p += 4
        return mx.array(xs), mx.array(ys)

    def eval_hops(model, n_loops=None):
        erng = np.random.default_rng(777)
        accs = {}
        for h in (1, 2, 3, 4, 5, 6):
            xe, ye = make_batch(128, [h], erng)
            if isinstance(model, HydraOmega) and n_loops is not None:
                lg, _ = model(xe, n_loops=n_loops)
            else:
                lg, _ = model(xe)
            preds = mx.argmax(lg, axis=-1)
            mask = (ye != -100)
            accs[h] = 100.0 * float(mx.sum((preds == ye) & mask).item()) / float(mx.sum(mask).item())
        return accs

    models_cfg = [
        ("Llama-3 4L (Unlooped)", False, lambda: LlamaBaseline(LlamaConfig(vocab_size=64, d_model=256, n_layers=4, n_heads=4, ffn_dim=704, tie_embeddings=True))),
        ("HYDRA-v4 4L (Unlooped)", False, lambda: HydraOmega(OmegaConfig(vocab_size=64, d_model=256, n_layers=4, n_heads=4, n_experts=8, shared_ffn_dim=512, chunk_size=32, gated_decay=True, tie_embeddings=True))),
        ("HYDRA-v4-Loop (1+2x4+1, Ouro+LPadé)", True, lambda: HydraOmega(OmegaConfig(vocab_size=64, d_model=256, n_layers=4, n_heads=4, n_experts=8, shared_ffn_dim=512, chunk_size=32, n_prelude=1, n_coda=1, n_loops=4, loop_specific_pade=True, gated_decay=True, tie_embeddings=True))),
    ]

    print(f"  {'Model (4 physical L, ~2.4M)':<38s} | {'Params':>6} | {'1-hop':>6} | {'2-hop':>6} | {'3-hop':>6} | {'4-hop':>6} | {'5-hop*':>6} | {'6-hop*':>6}", flush=True)
    print("  " + "-" * 94, flush=True)

    for name, multi_exit, ctor in models_cfg:
        mx.random.seed(42)
        m = ctor()
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
        opt = MuonAdamW(m, lr=4e-3, weight_decay=0.01)

        def ce_masked(lg, y):
            mask = (y != -100).astype(mx.float32)
            sy = mx.where(y != -100, y, 0)
            return mx.sum(nn.losses.cross_entropy(lg.astype(mx.float32), sy, reduction="none") * mask) / (mx.sum(mask) + 1e-6)

        if multi_exit:
            K = m.cfg.n_loops
            w_sum = sum(range(1, K + 1))
            ew = [k / w_sum for k in range(1, K + 1)]
            def loss_fn(mod, x, y):
                exits, _ = mod(x, return_all_exits=True)
                tot = mx.array(0.0, dtype=mx.float32)
                for wk, lg in zip(ew, exits):
                    tot = tot + wk * ce_masked(lg, y)
                return tot
        else:
            def loss_fn(mod, x, y):
                lg, _ = mod(x)
                return ce_masked(lg, y)

        lg_fn = nn.value_and_grad(m, loss_fn)
        state = [m.state, opt.state]
        def rstep(x, y, lr_a):
            l, g = lg_fn(m, x, y)
            opt.update(m, g, lr=lr_a)
            return l
        sfn = mx.compile(rstep, inputs=state, outputs=state)

        rng = np.random.default_rng(123)
        warm = 80
        for st in range(1, steps + 1):
            xb, yb = make_batch(batch_size, [1, 2, 3, 4], rng)
            lr = 4e-3 * (st / warm) if st < warm else 4e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
            mx.eval(sfn(xb, yb, mx.array(lr, dtype=mx.float32)), state)
        mx.synchronize()

        pm = count_params(m) / 1e6
        accs = eval_hops(m)
        print(
            f"  {name:<38s} | {pm:5.2f}M | {accs[1]:5.1f}% | {accs[2]:5.1f}% | {accs[3]:5.1f}% | "
            f"{accs[4]:5.1f}% | {accs[5]:5.1f}% | {accs[6]:5.1f}%",
            flush=True,
        )
        if multi_exit:
            print("    [Test-Time Compute Scaling K = 1 -> 2 -> 3 -> 4 -> 6 on SAME trained checkpoint!]", flush=True)
            for k_t in (1, 2, 3, 4, 6):
                ak = eval_hops(m, n_loops=k_t)
                print(
                    f"      K={k_t} loops ({2+2*k_t:2d} eff L)              | {'':6s} | "
                    f"{ak[1]:5.1f}% | {ak[2]:5.1f}% | {ak[3]:5.1f}% | {ak[4]:5.1f}% | {ak[5]:5.1f}% | {ak[6]:5.1f}%",
                    flush=True,
                )
        del m, opt


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arena", type=str, default="both", choices=["both", "1", "2"])
    args = ap.parse_args()
    if args.arena in ("both", "1"):
        run_arena1_bpe(steps=1500, batch_size=8, seq_len=512, peak_lr=2.5e-3)
    if args.arena in ("both", "2"):
        run_arena2_multihop(steps=1200, batch_size=64)
