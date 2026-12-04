"""Train & Evaluate HYDRA-Omega v5 vs v5-Loop+ on FineWeb-Edu (High-IQ Educational Corpus)
against Standard Zero-Shot IQ Benchmarks (HellaSwag, ARC-Easy/Challenge, PIQA, LAMBADA) — NO Llama-3 rerun!"""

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
import pyarrow.parquet as pq
import tiktoken
from mlx.utils import tree_flatten

from eval_iq import eval_needle_haystack, run_full_iq_suite
from generate import stream_generate
from hydra_omega import HydraOmega, MuonAdamW, OmegaConfig

ROOT = OMEGA_DIR.parent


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


# Strictly DISJOINT from eval_iq.py entities (Alderbrook..Ironcrest) & template ("verification code")!
_TRAIN_ENTITIES = (
    "Alpha", "Beta", "Gamma", "Delta", "Orion", "Vega", "Nova", "Pulsar",
    "Zephyr", "Quartz", "Cobalt", "Amber", "Cedar", "Maple", "Harbor", "Summit",
    "Beacon", "Prism", "Nexus", "Vertex", "Canyon", "Glacier", "Meadow", "Ridge",
    "Solstice", "Horizon", "Vector", "Matrix", "Orbit", "Comet", "Nebula", "Quasar",
)
_TRAIN_TEMPLATES = (
    ("\nRemember that the access PIN for {e} is {c}.\n", "\nThe access PIN for {e} is {c}.\n"),
    ("\nIn our records, the serial ID assigned to {e} is {c}.\n", "\nAccording to our records, the serial ID assigned to {e} is {c}.\n"),
    ("\nNote: project {e} uses reference number {c}.\n", "\nEarlier we noted that project {e} uses reference number {c}.\n"),
    ("\nThe catalog entry for {e} lists token {c}.\n", "\nRecall that the catalog entry for {e} lists token {c}.\n"),
    ("\nArchive key for sector {e}: {c}.\n", "\nRepeating the archive key for sector {e}: {c}.\n"),
)


def inject_long_range_recall(seq: np.ndarray, enc, rng: np.random.Generator, min_dist: int) -> np.ndarray:
    """Splice 2 disjoint (entity, 4-digit code) facts strictly > min_dist tokens before their queries.

    Forces the O(1) KeyExpand 2x Householder Pade-Delta layers to learn genuine multi-key
    associative storage & retrieval beyond SWA window W, while touching only ~5% of the sequence.
    """
    L = len(seq)  # seq_len + 1
    if L < min_dist + 120:
        return seq
    out = seq.copy()
    e_idxs = rng.choice(len(_TRAIN_ENTITIES), size=2, replace=False)
    t_idxs = rng.choice(len(_TRAIN_TEMPLATES), size=2, replace=True)
    pairs = []
    for k in range(2):
        ent = _TRAIN_ENTITIES[int(e_idxs[k])]
        code = f"{int(rng.integers(1000, 9999))}"
        st_tpl, q_tpl = _TRAIN_TEMPLATES[int(t_idxs[k])]
        st_ids = enc.encode(st_tpl.format(e=ent, c=code), disallowed_special=())
        q_ids = enc.encode(q_tpl.format(e=ent, c=code), disallowed_special=())
        pairs.append((st_ids, q_ids))

    # Place queries near the end of the sequence, needles strictly > min_dist tokens earlier!
    q_order = [0, 1] if rng.random() < 0.5 else [1, 0]
    q0, q1 = pairs[q_order[0]][1], pairs[q_order[1]][1]
    q_tot = len(q0) + len(q1)
    q_start = L - q_tot - int(rng.integers(2, 16))
    # Max needle end so EVERY needle -> query distance strictly exceeds min_dist (+32 margin)
    n_limit = max(48, q_start - min_dist - 32)
    n0, n1 = pairs[0][0], pairs[1][0]
    if n_limit <= len(n0) + len(n1) + 8:
        return seq

    p0 = int(rng.integers(4, max(5, n_limit // 2 - len(n0))))
    p1 = int(rng.integers(max(p0 + len(n0) + 2, n_limit // 2), max(p0 + len(n0) + 3, n_limit - len(n1))))
    if p1 + len(n1) >= q_start - min_dist:
        p1 = max(p0 + len(n0) + 1, q_start - min_dist - len(n1) - 4)

    out[p0 : p0 + len(n0)] = n0
    out[p1 : p1 + len(n1)] = n1
    out[q_start : q_start + len(q0)] = q0
    out[q_start + len(q0) : q_start + q_tot] = q1
    return out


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
    retrieval_prob: float = 0.0,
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
    ret_rng = np.random.default_rng(777)
    log_every = max(250, steps // 6)
    for st in range(1, steps + 1):
        idxs = []
        for _ in range(batch_size):
            if ptr >= len(win_order):
                win_order = rng.permutation(n_avail)
                ptr = 0
            idxs.append(int(win_order[ptr]) * seq_len)
            ptr += 1
        batch_list = []
        for o in idxs:
            s = tr[o : o + seq_len + 1]
            if retrieval_prob > 0.0 and ret_rng.random() < retrieval_prob:
                s = inject_long_range_recall(s, enc, ret_rng, min_dist=cfg.swa_window)
            batch_list.append(s)
        seqs = np.stack(batch_list, axis=0)
        lr = peak_lr * (st / warm) if st < warm else peak_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
        loss = step_fn(mx.array(seqs[:, :-1]), mx.array(seqs[:, 1:]), mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        if cfg.moe_balance and (st % 16 == 0):
            model.update_moe_biases(mx.array(seqs[:1, :-1], dtype=mx.int32), gamma=0.01)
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
    ap.add_argument("--signed-keys", action="store_true", help="v6: Full signed S^{DK-1} orthogonal Padé keys")
    ap.add_argument("--gorynych", action="store_true", help="Gorynych v1 (v7): ALL 6 math upgrades (GQA+QK-Norm+ShortConv+Gate+SwiGLU+MoE-Bal+EmbedScale)")
    ap.add_argument("--retrieval-prob", type=float, default=0.0, help="Prob per seq of splicing 2 disjoint long-range recall pairs (> W_swa)")
    ap.add_argument("--niah", action="store_true", help="Run zero-shot Needle-in-a-Haystack 512..8K after IQ suite")
    ap.add_argument("--models", type=str, default="v5,v5loop", help="Comma-separated: v5, v5loop")
    args = ap.parse_args()

    ckpt_dir = OMEGA_DIR / "checkpoints" / "fineweb_edu"
    tr, va, enc = load_or_tokenize_fineweb(ckpt_dir)
    V = enc.n_vocab
    selected = set(args.models.split(","))
    suf = f"_{args.tag_suffix}" if args.tag_suffix else ""
    ver = "gorynych_v1" if args.gorynych else ("v6" if args.signed_keys else "v5")

    if "v5" in selected:
        if args.gorynych:
            cfg_v5 = OmegaConfig.gorynych_45m(vocab_size=V)
            cfg_v5.swa_window = args.swa_window
        else:
            cfg_v5 = OmegaConfig(
                vocab_size=V, d_model=512, n_layers=8, n_heads=8,
                key_expand=2, swa_every=4, swa_window=args.swa_window,
                shared_ffn_dim=1024, gated_decay=True, signed_keys=args.signed_keys, tie_embeddings=True,
            )
        rtag = f", ret={int(args.retrieval_prob*100)}%" if args.retrieval_prob > 0 else ""
        lbl = f"{ver.upper()} 8L (T={args.seq_len}, W={args.swa_window}{rtag})"
        train_model(f"{ver}_46m{suf}", lbl, cfg_v5, tr, va, enc, args.steps, args.batch, args.seq_len, args.lr, False, ckpt_dir, args.iq_limit, args.niah, args.retrieval_prob)

    if "v5loop" in selected:
        # Prelude 2L -> Core 4L (3x KeyExp2 + 1x SWA) x K=2 -> Coda 2L = 12 effective layers, EXACT SAME 46M params!
        cfg_v5l = OmegaConfig(
            vocab_size=V, d_model=512, n_layers=8, n_heads=8,
            key_expand=2, swa_every=4, swa_window=args.swa_window,
            n_prelude=2, n_coda=2, n_loops=2, loop_specific_pade=True,
            shared_ffn_dim=1024, gated_decay=True, signed_keys=args.signed_keys, tie_embeddings=True,
        )
        rtag = f", ret={int(args.retrieval_prob*100)}%" if args.retrieval_prob > 0 else ""
        lbl = f"HYDRA-{ver}-Loop+ (46M, K=2, W={args.swa_window}{rtag})"
        train_model(f"hydra_{ver}_loop_46m{suf}", lbl, cfg_v5l, tr, va, enc, args.steps, args.batch, args.seq_len, args.lr, True, ckpt_dir, args.iq_limit, args.niah, args.retrieval_prob)


if __name__ == "__main__":
    main()
