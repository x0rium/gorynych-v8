"""Apple M5 Max Metal GPU Streaming Decode Benchmark: 1K -> 64K Context (HYDRA-Omega v4 vs Llama-3)."""

import sys
import time
from pathlib import Path
import mlx.core as mx

OMEGA_DIR = Path(__file__).resolve().parents[1]
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

from hydra_omega import HydraOmega, LlamaBaseline, LlamaConfig, OmegaConfig


def bench_hydra_decode(model: HydraOmega, ctx_len: int, n_gen: int = 64) -> tuple[float, float]:
    """Measure compiled O(1) single-token decode tok/s and cache MB at context length `ctx_len`."""
    from hydra_omega.mixers import LayerCache
    init_c = model.init_cache(batch_size=1)
    rings = [c.ring for c in init_c]
    states = [c.S for c in init_c]
    mx.eval(rings, states)

    @mx.compile
    def decode_step(tok, rings_in, states_in):
        cache_in = [LayerCache(ring=r, S=s, pos=ctx_len) for r, s in zip(rings_in, states_in)]
        logits, cache_out = model(tok, cache_in)
        nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        return nxt, [c.ring for c in cache_out], [c.S for c in cache_out]

    tok = mx.array([[42]], dtype=mx.int32)
    for _ in range(5):
        tok, rings, states = decode_step(tok, rings, states)
        mx.eval(tok, rings, states)
    mx.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_gen):
        tok, rings, states = decode_step(tok, rings, states)
        mx.eval(tok, rings, states)
    mx.synchronize()
    dt = time.perf_counter() - t0
    ram_mb = model.cache_bytes(batch_size=1, dtype_bytes=2) / (1024 * 1024)
    return n_gen / dt, ram_mb


def bench_llama_decode(model: LlamaBaseline, ctx_len: int, n_gen: int = 64) -> tuple[float, float]:
    """Measure KV-cache single-token decode tok/s and KV-cache MB at context length `ctx_len`."""
    H = model.cfg.n_heads
    HD = model.cfg.head_dim
    cache = [
        (mx.zeros((1, H, ctx_len, HD), dtype=mx.bfloat16), mx.zeros((1, H, ctx_len, HD), dtype=mx.bfloat16))
        for _ in range(model.cfg.n_layers)
    ]
    mx.eval(cache)
    tok = mx.array([[42]], dtype=mx.int32)

    # Warmup 3 steps (keeping cache length at ctx_len so measurement is exact at ctx_len)
    for _ in range(3):
        logits, c_tmp = model(tok, cache)
        mx.eval(logits, c_tmp)
    mx.synchronize()

    t0 = time.perf_counter()
    cur_cache = cache
    for _ in range(n_gen):
        logits, cur_cache = model(tok, cur_cache)
        tok = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(tok, cur_cache)
    mx.synchronize()
    dt = time.perf_counter() - t0
    ram_mb = model.kv_cache_bytes(ctx_len + n_gen, batch_size=1, dtype_bytes=2) / (1024 * 1024)
    return n_gen / dt, ram_mb


def main():
    print(f"Device={mx.default_device()} | Streaming Batch=1 Decode Showdown (BF16, D=512, 8L, V=50257)")
    V = 50257
    h_cfg = OmegaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, shared_ffn_dim=1024, gated_decay=True, tie_embeddings=True)
    l_cfg = LlamaConfig(vocab_size=V, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, tie_embeddings=True)

    hydra = HydraOmega(h_cfg)
    llama = LlamaBaseline(l_cfg)
    hydra.set_dtype(mx.bfloat16)
    llama.set_dtype(mx.bfloat16)
    mx.eval(hydra.parameters(), llama.parameters())

    print("=" * 92)
    print(f"  {'Context Length':<16s} | {'Llama-3 tok/s':>13} | {'Llama KV RAM':>12} | {'HYDRA-v4 tok/s':>14} | {'HYDRA RAM':>10} | {'Speedup':>8}")
    print("  " + "-" * 86)

    for ctx in (1024, 4096, 16384, 32768, 65536):
        l_tps, l_ram = bench_llama_decode(llama, ctx, n_gen=48)
        h_tps, h_ram = bench_hydra_decode(hydra, ctx, n_gen=48)
        print(
            f"  {ctx:>7,d} tokens   | {l_tps:10.1f} t/s | {l_ram:9.1f} MB | {h_tps:11.1f} t/s | {h_ram:7.2f} MB | {h_tps/l_tps:7.2f}x"
        )


if __name__ == "__main__":
    main()
