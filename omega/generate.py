"""Fast Compiled O(1)-RAM Streaming Generator for HYDRA-Omega v4 (Apple Silicon MLX)."""

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import tiktoken

from hydra_omega import HydraOmega, OmegaConfig
from hydra_omega.memory import LayerCache, SWACache
from hydra_omega.ple import PLECache


def _cache_arrays(cache) -> list[mx.array]:
    arrs = []
    for c in cache:
        if isinstance(c, SWACache):
            arrs.extend([c.k, c.v])
            if c.k_sum is not None:
                arrs.append(c.k_sum)
            if c.k_sem_tail is not None:
                arrs.append(c.k_sem_tail)
        elif isinstance(c, PLECache):
            arrs.append(c.prev_toks)
        else:
            arrs.extend([c.ring, c.S])
    return arrs


def sample_top_p(logits: mx.array, temperature: float = 0.8, top_p: float = 0.9, seen_ids: list[int] | None = None, rep_penalty: float = 1.08) -> int:
    """Nucleus (top-p) sampling with gentle repetition penalty."""
    l = logits.astype(mx.float32)
    if seen_ids and rep_penalty > 1.0:
        # Penalize recently generated tokens gently to avoid loops
        recent = list(set(seen_ids[-64:]))
        idx = mx.array(recent, dtype=mx.int32)
        vals = l[idx]
        penalized = mx.where(vals > 0.0, vals / rep_penalty, vals * rep_penalty)
        l = l.at[idx].add(penalized - vals)

    if temperature <= 0.0:
        return int(mx.argmax(l).item())

    probs = mx.softmax(l / temperature, axis=-1)
    sorted_idx = mx.argsort(-probs)
    sorted_probs = probs[sorted_idx]
    cum_probs = mx.cumsum(sorted_probs)
    # Keep smallest prefix whose cumulative probability >= top_p (always keep top-1)
    keep = mx.concatenate([mx.array([True]), cum_probs[:-1] < top_p])
    masked = mx.where(keep, sorted_probs, 0.0)
    masked = masked / mx.sum(masked)
    pick = int(mx.random.categorical(mx.log(masked + 1e-12)).item())
    return int(sorted_idx[pick].item())


def stream_generate(
    model: HydraOmega,
    enc,
    prompt: str,
    max_new_tokens: int = 250,
    temperature: float = 0.8,
    top_p: float = 0.9,
    rep_penalty: float = 1.08,
    stop_token: int | None = None,
    n_loops: int | None = None,
    print_stream: bool = True,
) -> tuple[str, float]:
    """Prefill prompt into O(1) Householder cache, then stream tokens with compiled Metal step."""
    prompt_ids = enc.encode(prompt, allowed_special={"<|endoftext|>"})
    if not prompt_ids:
        prompt_ids = [enc.eot_token]

    cache = model.init_cache(batch_size=1, n_loops=n_loops)
    x = mx.array([prompt_ids], dtype=mx.int32)
    logits, cache = model(x, cache, n_loops=n_loops)
    next_logits = logits[0, -1, :]
    mx.eval(next_logits, _cache_arrays(cache))

    # Only @mx.compile pure LayerCache models; SWA/BSA/PLE rolling steps run directly in Metal!
    has_dynamic = any(isinstance(c, (SWACache, PLECache)) for c in cache)
    if not has_dynamic:
        rings = [c.ring for c in cache]
        states = [c.S for c in cache]

        @mx.compile
        def decode_step(tok_in, rs, ss):
            cin = [LayerCache(ring=r, S=s, pos=len(prompt_ids)) for r, s in zip(rs, ss)]
            lg, cout = model(tok_in, cin, n_loops=n_loops)
            return lg[0, -1, :], [c.ring for c in cout], [c.S for c in cout]

    if print_stream:
        sys.stdout.write(prompt)
        sys.stdout.flush()

    generated: list[int] = []
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        tok = sample_top_p(next_logits, temperature=temperature, top_p=top_p, seen_ids=prompt_ids + generated, rep_penalty=rep_penalty)
        if stop_token is not None and tok == stop_token:
            break
        generated.append(tok)
        if print_stream:
            sys.stdout.write(enc.decode([tok]))
            sys.stdout.flush()
        if not has_dynamic:
            next_logits, rings, states = decode_step(mx.array([[tok]], dtype=mx.int32), rings, states)
            mx.eval(next_logits, rings, states)
        else:
            lg, cache = model(mx.array([[tok]], dtype=mx.int32), cache, n_loops=n_loops)
            next_logits = lg[0, -1, :]
            mx.eval(next_logits, _cache_arrays(cache))

    dt = max(1e-6, time.perf_counter() - t0)
    tps = len(generated) / dt
    if print_stream:
        ram_kb = model.cache_bytes(batch_size=1, dtype_bytes=2, n_loops=n_loops) / 1024.0
        print(f"\n  [{len(generated)} tok | {tps:.0f} tok/s | O(1) cache = {ram_kb:.0f} KB]", flush=True)
    return enc.decode(prompt_ids + generated), tps


def load_checkpoint(ckpt_path: Path) -> HydraOmega:
    meta_path = ckpt_path.with_suffix(".json")
    if meta_path.exists():
        cfg_dict = json.loads(meta_path.read_text())
        if "conv_taps" in cfg_dict:
            cfg_dict["conv_taps"] = tuple(cfg_dict["conv_taps"])
        cfg = OmegaConfig(**cfg_dict)
    else:
        cfg = OmegaConfig(vocab_size=50257, d_model=512, n_layers=8, n_heads=8, shared_ffn_dim=1024, gated_decay=True, tie_embeddings=True)
    model = HydraOmega(cfg)
    model.set_dtype(mx.bfloat16)
    model.load_weights(str(ckpt_path))
    mx.eval(model.parameters())
    return model


def main():
    ap = argparse.ArgumentParser(description="Stream text from a trained HYDRA-Omega v4 checkpoint")
    ap.add_argument("checkpoint", type=str, help="Path to .safetensors weights")
    ap.add_argument("--prompt", type=str, default="Once upon a time, there was a little girl named Lily who")
    ap.add_argument("--tokens", type=int, default=220)
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.08)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    mx.random.seed(args.seed)
    enc = tiktoken.get_encoding("gpt2")
    model = load_checkpoint(Path(args.checkpoint))
    stream_generate(
        model,
        enc,
        args.prompt,
        max_new_tokens=args.tokens,
        temperature=args.temp,
        top_p=args.top_p,
        rep_penalty=args.rep_penalty,
        stop_token=enc.eot_token,
    )


if __name__ == "__main__":
    main()
