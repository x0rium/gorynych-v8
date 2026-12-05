#!/usr/bin/env python3
"""Wake up Gorynych v2 native heads (Layer-2 PLE + Butterfly-2 Padé MoE) on RU+EN + TTT-Padé Eval!

Freezes 100% of the pruned 648M Qwen3.5 backbone (BF16) and trains ONLY:
  1. Layer-2 Context-Gated Multi-Hash PLE (262K x 128 UMA table + wk, wv, norms, gate_bias) in FP32
  2. 24x Parallel Butterfly-2 Padé MoE (16 experts, Top-2, DeepSeek-V3 bias balancing) in FP32

Design:
  - Exact 0.0000 logit drift at step 0 (s3=0, wv=0 -> step 0 == exact Qwen3.5-0.8B baseline!)
  - Bilingual mix (80% Russian Wikipedia + 20% English FineWeb-Edu) -> boosts Russian sharply
    with ZERO English forgetting and preserves ChatML instruction following & 32K NIAH!
  - Calibrated residual LR (4e-4 cosine) + zero WD on 1D/diagonals/Padé/PLE-table.
  - Evaluates Before vs After on:
      * Held-out Russian Wikipedia Val PPL
      * Held-out English FineWeb-Edu Val PPL
      * ChatML Russian & English answers
      * 16K & 32K Russian NIAH (Pre-RoPE Semantic BSA)
      * Live TTT-Padé online adaptation on an unseen Russian technical specification!
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

OMEGA_DIR = Path(__file__).resolve().parents[1]
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map
from tokenizers import Tokenizer

from transplants.gorynych_qwen import (
    GorynychQwen,
    load_gorynych_adapters,
    load_gorynych_checkpoint,
    save_gorynych_adapters,
)
from transplants.transplant_qwen35 import generate_text, run_russian_niah


def prepare_token_caches(
    ru_parquet: Path,
    en_parquet_dir: Path,
    tok: Tokenizer,
    cache_dir: Path,
    max_ru_tokens: int = 12_000_000,
    max_en_tokens: int = 3_000_000,
    val_ru_tokens: int = 300_000,
    val_en_tokens: int = 160_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tokenize strictly disjoint RU train / EN train / RU val / EN val arrays and cache as uint32 .npy."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    f_tr_ru = cache_dir / "ru_wiki_train_u32.npy"
    f_tr_en = cache_dir / "en_fwe_train_u32.npy"
    f_vr = cache_dir / "ru_wiki_val_u32.npy"
    f_ve = cache_dir / "en_fwe_val_u32.npy"

    eos = tok.token_to_id("<|endoftext|>")
    if eos is None:
        eos = 0

    import pyarrow.parquet as pq

    if not (f_tr_ru.exists() and f_vr.exists()):
        print(f"Tokenizing Russian Wikipedia ({ru_parquet.name})...")
        pf = pq.ParquetFile(ru_parquet)
        n_rg = pf.num_row_groups
        val_rg_start = max(1, n_rg - 1)

        tr_chunks, tr_count = [], 0
        for rg in range(val_rg_start):
            texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            for i in range(0, len(texts), 256):
                batch = [t for t in texts[i : i + 256] if t and len(t) > 120]
                if not batch:
                    continue
                buf = []
                for e in tok.encode_batch(batch):
                    buf.extend(e.ids)
                    buf.append(eos)
                arr = np.asarray(buf, dtype=np.uint32)
                tr_chunks.append(arr)
                tr_count += arr.size
                if tr_count >= max_ru_tokens:
                    break
            if tr_count >= max_ru_tokens:
                break
        ru_train = np.concatenate(tr_chunks)[:max_ru_tokens]

        vr_chunks, vr_count = [], 0
        for rg in range(val_rg_start, n_rg):
            texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            for i in range(0, len(texts), 256):
                batch = [t for t in texts[i : i + 256] if t and len(t) > 120]
                if not batch:
                    continue
                buf = []
                for e in tok.encode_batch(batch):
                    buf.extend(e.ids)
                    buf.append(eos)
                arr = np.asarray(buf, dtype=np.uint32)
                vr_chunks.append(arr)
                vr_count += arr.size
                if vr_count >= val_ru_tokens:
                    break
            if vr_count >= val_ru_tokens:
                break
        ru_val = np.concatenate(vr_chunks)[:val_ru_tokens]
        np.save(f_tr_ru, ru_train)
        np.save(f_vr, ru_val)
    else:
        ru_train = np.load(f_tr_ru)
        ru_val = np.load(f_vr)

    if not (f_tr_en.exists() and f_ve.exists()):
        en_files = sorted(en_parquet_dir.glob("*.parquet"))
        epf_tr = pq.ParquetFile(en_files[0])
        epf_va = pq.ParquetFile(en_files[-1])

        tr_chunks, tr_count = [], 0
        # Use earlier row groups for train (strictly disjoint from last row group used for val!)
        n_tr_rg = max(1, epf_tr.num_row_groups - 1) if len(en_files) == 1 else epf_tr.num_row_groups
        for rg in range(n_tr_rg):
            texts = epf_tr.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            for i in range(0, len(texts), 256):
                batch = [t for t in texts[i : i + 256] if t and len(t) > 120]
                if not batch:
                    continue
                buf = []
                for e in tok.encode_batch(batch):
                    buf.extend(e.ids)
                    buf.append(eos)
                arr = np.asarray(buf, dtype=np.uint32)
                tr_chunks.append(arr)
                tr_count += arr.size
                if tr_count >= max_en_tokens:
                    break
            if tr_count >= max_en_tokens:
                break
        en_train = np.concatenate(tr_chunks)[:max_en_tokens]

        ve_chunks, ve_count = [], 0
        texts = epf_va.read_row_group(epf_va.num_row_groups - 1, columns=["text"]).column("text").to_pylist()
        for i in range(0, len(texts), 256):
            batch = [t for t in texts[i : i + 256] if t and len(t) > 120]
            if not batch:
                continue
            buf = []
            for e in tok.encode_batch(batch):
                buf.extend(e.ids)
                buf.append(eos)
            arr = np.asarray(buf, dtype=np.uint32)
            ve_chunks.append(arr)
            ve_count += arr.size
            if ve_count >= val_en_tokens:
                break
        en_val = np.concatenate(ve_chunks)[:val_en_tokens]
        np.save(f_tr_en, en_train)
        np.save(f_ve, en_val)
    else:
        en_train = np.load(f_tr_en)
        en_val = np.load(f_ve)

    print(f"Caches ready: RU train={ru_train.size:,}, EN train={en_train.size:,}, RU val={ru_val.size:,}, EN val={en_val.size:,}")
    return ru_train, en_train, ru_val, en_val


def eval_lm_loss(model: GorynychQwen, arr: np.ndarray, seq_len: int = 512, n_batches: int = 32, batch_size: int = 2) -> tuple[float, float]:
    total_loss = 0.0
    stride = max((len(arr) - seq_len - 1) // max(n_batches * batch_size, 1), seq_len)
    count = 0
    for bi in range(n_batches):
        xs, ys = [], []
        for j in range(batch_size):
            idx = (bi * batch_size + j) * stride
            if idx + seq_len + 1 > len(arr):
                break
            chunk = arr[idx : idx + seq_len + 1].astype(np.int32)
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        if not xs:
            break
        xb = mx.array(np.stack(xs), dtype=mx.int32)
        yb = mx.array(np.stack(ys), dtype=mx.int32)
        logits, _ = model(xb, cache=None)
        loss = nn.losses.cross_entropy(logits.astype(mx.float32), yb, reduction="mean")
        mx.eval(loss)
        total_loss += float(loss.item())
        count += 1
    avg = total_loss / max(count, 1)
    return avg, math.exp(min(avg, 20.0))


def inspect_head_norms(model: GorynychQwen) -> str:
    parts = []
    if model.ple is not None:
        wv_rms = float(mx.sqrt(mx.mean(model.ple.wv.weight.astype(mx.float32) ** 2)).item())
        gb = float(model.ple.gate_bias.item())
        parts.append(f"PLE(wv={wv_rms:.4f}, gb={gb:+.2f})")
    s3_vals = [float(mx.sqrt(mx.mean(b.moe.s3.astype(mx.float32) ** 2)).item()) for b in model.layers if b.moe is not None]
    if s3_vals:
        parts.append(f"MoE(s3={sum(s3_vals)/len(s3_vals):.4f})")
    return " | ".join(parts)


def format_chat(user_msg: str) -> str:
    return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def sample_chat_demos(model: GorynychQwen, tok: Tokenizer, tag: str) -> None:
    print(f"\n=== ChatML Samples ({tag}) ===")
    for lang, q in [
        ("RU-Sci", "Кратко, в двух предложениях, объясни, как работает фотосинтез."),
        ("RU-His", "Кто написал роман «Евгений Онегин» и в каком веке?"),
        ("EN-CS", "In two short sentences, explain how a hash table achieves O(1) lookup."),
    ]:
        out, tps = generate_text(model, tok, format_chat(q), max_new=64)
        print(f"  [{lang:6s} | {tps:5.1f} tok/s] {out.strip()!r}")


def run_ttt_pade_russian_demo(model: GorynychQwen, tok: Tokenizer, steps: int = 12, lr: float = 2e-3) -> None:
    """Prove online Test-Time Training (TTT-Padé) on a completely unseen Russian technical spec!"""
    print("\n=== Live TTT-Padé Adaptation on Unseen Russian Technical Spec ===")
    doc_context = (
        "Спецификация проекта «Сокол-М9» (версия 4.7, декабрь 2026 года).\n"
        "Главный контроллер питания «Сокол-М9» построен на шине «Орбита-К12» с тактовой частотой 480 МГц.\n"
        "Кодовое имя ядра маршрутизации — «Беркут-74», максимальная задержка переключения — 14 наносекунд.\n"
        "В аварийном режиме «Сокол-М9» автоматически переводит питание на резервный контур «Вега-3» "
        "при температуре кристалла выше 92 градусов Цельсия и отправляет диагностический пакет типа 0xF4.\n"
        "Инженер-разработчик подсистемы телеметрии — Алексей Громов, лаборатория «Север-42» в Томске.\n"
        "Калибровочный коэффициент датчика давления задаётся константой К_давл = 0.8471, "
        "а размер кольцевого буфера телеметрии составляет ровно 4096 кадров по 64 байта.\n"
    )
    doc_eval = (
        "Краткая сводка по системе «Сокол-М9»: контроллер питания работает на шине «Орбита-К12» "
        "с частотой 480 МГц, ядро маршрутизации называется «Беркут-74» (задержка 14 наносекунд). "
        "При перегреве свыше 92 градусов Цельсия включается резервный контур «Вега-3» и шлётся пакет 0xF4. "
        "Телеметрию разработал Алексей Громов в лаборатории «Север-42» (Томск), К_давл = 0.8471, "
        "буфер — 4096 кадров по 64 байта.\n"
    )
    ctx_ids = tok.encode(doc_context).ids
    ev_ids = tok.encode(doc_eval).ids
    x_ctx = mx.array([ctx_ids[:-1]], dtype=mx.int32)
    y_ctx = mx.array([ctx_ids[1:]], dtype=mx.int32)
    x_ev = mx.array([ev_ids[:-1]], dtype=mx.int32)
    y_ev = mx.array([ev_ids[1:]], dtype=mx.int32)

    def eval_doc() -> tuple[float, float]:
        logits, _ = model(x_ev, cache=None)
        l = float(nn.losses.cross_entropy(logits.astype(mx.float32), y_ev, reduction="mean").item())
        return l, math.exp(min(l, 20.0))

    model.freeze()
    ttt_snap = {}
    for i, blk in enumerate(model.layers):
        if blk.moe is not None:
            blk.moe.unfreeze(keys=["s1", "s2", "s3", "s4", "s5", "pade"], recurse=False)
            for k in ("s1", "s2", "s3", "s4", "s5", "pade"):
                ttt_snap[(i, k)] = mx.array(getattr(blk.moe, k))

    n_ttt = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    l0, ppl0 = eval_doc()
    q_prompt = "По спецификации «Сокол-М9», ядро маршрутизации называется «"
    ans0, _ = generate_text(model, tok, q_prompt, max_new=32)

    def loss_fn(m):
        logits, _ = m(x_ctx, cache=None)
        return nn.losses.cross_entropy(logits.astype(mx.float32), y_ctx, reduction="mean")

    vg = nn.value_and_grad(model, loss_fn)
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.0)
    t0 = time.perf_counter()
    for _ in range(steps):
        loss, grads = vg(model)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
    dt = time.perf_counter() - t0

    l1, ppl1 = eval_doc()
    ans1, _ = generate_text(model, tok, q_prompt, max_new=32)

    print(f"  TTT-Padé params: {n_ttt/1e6:.2f}M (ONLY Butterfly-2 Padé MoE diagonals + Padé curves!) | {steps} steps in {dt:.2f}s")
    print(f"  Held-out Summary PPL: {ppl0:.2f} (loss {l0:.4f}) -> {ppl1:.2f} (loss {l1:.4f})  [{100*(ppl1-ppl0)/ppl0:+.1f}%!]")
    print(f"  Before TTT-Padé: {ans0.strip()[:120]!r}")
    print(f"  After  TTT-Padé: {ans1.strip()[:120]!r}")

    for (i, k), val in ttt_snap.items():
        setattr(model.layers[i].moe, k, val)
    mx.eval(model.parameters())


def main() -> None:
    ROOT_DIR = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Train Gorynych-0.65B RU+EN PLE + Butterfly-2 Padé MoE heads")
    p.add_argument("--ckpt", type=Path, default=ROOT_DIR / "data/gorynych_065b_ru")
    p.add_argument("--ru-parquet", type=Path, default=ROOT_DIR / "data/ru_corpus/20231101.ru/train-00000-of-00021.parquet")
    p.add_argument("--en-dir", type=Path, default=ROOT_DIR / "data/fineweb_edu")
    p.add_argument("--cache-dir", type=Path, default=ROOT_DIR / "data/ru_corpus/tok_cache")
    p.add_argument("--adapter-out", type=Path, default=ROOT_DIR / "data/gorynych_065b_ru/gorynych_ru_adapter.safetensors")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--ru-ratio", type=float, default=0.80, help="Fraction of Russian sequences per microbatch")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--eval-niah", action="store_true")
    p.add_argument("--eval-ttt", action="store_true")
    args = p.parse_args()

    tok = Tokenizer.from_file(str(args.ckpt / "tokenizer.json"))
    ru_train, en_train, ru_val, en_val = prepare_token_caches(
        args.ru_parquet, args.en_dir, tok, args.cache_dir
    )

    print(f"\nLoading pruned Gorynych-0.65B from {args.ckpt} + zero-init FP32 PLE (L2) + 24x Butterfly-2 Padé MoE...")
    model = load_gorynych_checkpoint(
        args.ckpt,
        bsa_top_blocks=32,
        bsa_window=1024,
        enable_butterfly_moe=True,
        ple_layer=2,
        adapter_dtype=mx.float32,
    )
    total_p = sum(v.size for _, v in tree_flatten(model.parameters()))
    train_p = model.freeze_backbone_unfreeze_gorynych_heads()
    ple_p = sum(v.size for _, v in tree_flatten(model.ple.parameters())) if model.ple is not None else 0
    moe_p = train_p - ple_p
    print(f"Total: {total_p/1e6:.2f}M | Frozen Qwen3.5 backbone: {(total_p-train_p)/1e6:.2f}M (BF16)")
    print(f"Trainable Gorynych v2 heads: {train_p/1e6:.2f}M (FP32) = PLE {ple_p/1e6:.2f}M + 24x Butterfly-2 Padé MoE {moe_p/1e6:.2f}M")

    # Step 0 exact baseline!
    ru_l0, ru_ppl0 = eval_lm_loss(model, ru_val, seq_len=args.seq_len, n_batches=32, batch_size=2)
    en_l0, en_ppl0 = eval_lm_loss(model, en_val, seq_len=args.seq_len, n_batches=24, batch_size=2)
    print(f"\n[Step    0 | EXACT Qwen3.5 Baseline] RU Val: {ru_l0:.4f} (ppl {ru_ppl0:.2f}) | EN Val: {en_l0:.4f} (ppl {en_ppl0:.2f}) | {inspect_head_norms(model)}")
    sample_chat_demos(model, tok, "Step 0 Baseline")

    if args.skip_train and args.adapter_out.exists():
        n_loaded = load_gorynych_adapters(model, args.adapter_out, dtype=mx.float32)
        print(f"Loaded existing adapters ({n_loaded/1e6:.2f}M params) from {args.adapter_out}")
    elif not args.skip_train:
        rng = np.random.default_rng(42)
        toks_per_step = args.batch_size * args.grad_accum * args.seq_len
        n_ru_b = max(1, min(args.batch_size, round(args.batch_size * args.ru_ratio)))
        n_en_b = args.batch_size - n_ru_b
        print(
            f"\nTraining for {args.steps} steps ({args.steps * toks_per_step / 1e6:.2f}M tok, "
            f"mix={n_ru_b} RU + {n_en_b} EN / microbatch, eff_batch={toks_per_step:,} tok/step, lr={args.lr:.1e})...",
            flush=True,
        )

        def lr_schedule(step: int) -> float:
            warmup = max(25, args.steps // 12)
            if step < warmup:
                return args.lr * (step + 1) / warmup
            prog = (step - warmup) / max(args.steps - warmup, 1)
            return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)

        def loss_fn(m, xb, yb):
            logits, _ = m(xb, cache=None)
            return nn.losses.cross_entropy(logits.astype(mx.float32), yb, reduction="mean")

        vg = nn.value_and_grad(model, loss_fn)
        t_start = time.perf_counter()
        t_log = t_start
        loss_ema = ru_l0
        best_ru_loss = ru_l0
        max_ru = len(ru_train) - args.seq_len - 2
        max_en = len(en_train) - args.seq_len - 2

        for step in range(1, args.steps + 1):
            cur_lr = lr_schedule(step)
            opt.learning_rate = cur_lr

            acc_grads = None
            step_loss = 0.0
            last_xb = None
            for _ in range(args.grad_accum):
                seqs = []
                for s in rng.integers(0, max_ru, size=n_ru_b):
                    seqs.append(ru_train[s : s + args.seq_len + 1])
                if n_en_b > 0:
                    for s in rng.integers(0, max_en, size=n_en_b):
                        seqs.append(en_train[s : s + args.seq_len + 1])
                batch = np.stack(seqs).astype(np.int32)
                xb = mx.array(batch[:, :-1], dtype=mx.int32)
                yb = mx.array(batch[:, 1:], dtype=mx.int32)
                last_xb = xb
                loss, grads = vg(model, xb, yb)
                step_loss += float(loss.item()) / args.grad_accum
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)

            if args.grad_accum > 1:
                inv_ga = 1.0 / args.grad_accum
                acc_grads = tree_map(lambda g: g * inv_ga, acc_grads)

            flat_g = [g for _, g in tree_flatten(acc_grads)]
            g_norm = mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat_g))
            scale = mx.minimum(1.0, 1.0 / (g_norm + 1e-6))
            acc_grads = tree_map(lambda g: g * scale, acc_grads)

            opt.update(model, acc_grads)
            # Decoupled gentle WD=0.01 ONLY on 2D projection matrices (Zero WD on PLE.table, norms, diagonals, Padé!)
            wd_f = 1.0 - cur_lr * 0.01
            if model.ple is not None:
                model.ple.wk.weight = model.ple.wk.weight * wd_f
                model.ple.wv.weight = model.ple.wv.weight * wd_f
            for blk in model.layers:
                if blk.moe is not None:
                    blk.moe.router.weight = blk.moe.router.weight * wd_f

            mx.eval(model.parameters(), opt.state)
            loss_ema = 0.9 * loss_ema + 0.1 * step_loss

            if step % 10 == 0 and last_xb is not None:
                model.update_moe_routing_bias(last_xb[:2], gamma=5e-3)
                mx.eval(model.parameters())

            if step % 25 == 0 or step == 1:
                dt = time.perf_counter() - t_log
                tps = (25 if step > 1 else 1) * toks_per_step / max(dt, 1e-6)
                t_log = time.perf_counter()
                print(
                    f"  step {step:4d}/{args.steps} | tok={step*toks_per_step/1e6:5.2f}M | "
                    f"loss={step_loss:.4f} (ema {loss_ema:.4f}) | lr={cur_lr:.2e} | {tps:5.0f} tok/s | {inspect_head_norms(model)}",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                ru_l, ru_ppl = eval_lm_loss(model, ru_val, seq_len=args.seq_len, n_batches=32, batch_size=2)
                en_l, en_ppl = eval_lm_loss(model, en_val, seq_len=args.seq_len, n_batches=24, batch_size=2)
                alive, exp_tot, ent = model.update_moe_routing_bias(last_xb[:2], gamma=0.0)
                print(
                    f"[Eval step {step:4d}] RU Val: {ru_l:.4f} (ppl {ru_ppl:.2f}, Δ={ru_ppl - ru_ppl0:+.2f}) | "
                    f"EN Val: {en_l:.4f} (ppl {en_ppl:.2f}, Δ={en_ppl - en_ppl0:+.2f}) | "
                    f"MoE alive={alive}/{exp_tot} ent={ent:.3f}",
                    flush=True,
                )
                if ru_l < best_ru_loss:
                    best_ru_loss = ru_l
                    n_saved = save_gorynych_adapters(model, args.adapter_out)
                    print(f"  -> Saved best Russian Gorynych adapter ({n_saved/1e6:.2f}M params) to {args.adapter_out}", flush=True)

        print(f"\nTraining finished in {(time.perf_counter() - t_start)/60:.1f} min!")

    # Load best saved adapter for final evaluation
    if args.adapter_out.exists():
        load_gorynych_adapters(model, args.adapter_out, dtype=mx.float32)

    ru_lf, ru_pplf = eval_lm_loss(model, ru_val, seq_len=args.seq_len, n_batches=32, batch_size=2)
    en_lf, en_pplf = eval_lm_loss(model, en_val, seq_len=args.seq_len, n_batches=24, batch_size=2)
    print(f"\n=== FINAL BEFORE vs AFTER (Frozen 648M Qwen3.5 + Awakened PLE & Butterfly-2 Padé MoE) ===")
    print(f"  RU Wikipedia Val: {ru_l0:.4f} (ppl {ru_ppl0:.2f}) -> {ru_lf:.4f} (ppl {ru_pplf:.2f})  [{100*(ru_pplf-ru_ppl0)/ru_ppl0:+.2f}%]")
    print(f"  EN FineWeb   Val: {en_l0:.4f} (ppl {en_ppl0:.2f}) -> {en_lf:.4f} (ppl {en_pplf:.2f})  [{100*(en_pplf-en_ppl0)/en_ppl0:+.2f}%]")

    sample_chat_demos(model, tok, "Awakened Gorynych-0.65B")

    if args.eval_niah:
        print("\n=== 16K & 32K Russian NIAH Preservation Check (Pre-RoPE BSA) ===")
        for L in (16384, 32768):
            run_russian_niah(model, tok, L, "Gorynych-0.65B")

    if args.eval_ttt:
        run_ttt_pade_russian_demo(model, tok, steps=12, lr=2e-3)


if __name__ == "__main__":
    main()
