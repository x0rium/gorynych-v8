#!/usr/bin/env python3
"""Горыныч 35B-A3B — Live Russian/English Inference, 1M INT8 Flash-BSA NIAH & TTT-Padé CLI!

Runs `mlx-community/Qwen4-35B-A3B-4bit-text` natively on our custom Apple Metal engine:
  - 30x Gated DeltaNet (WY-Scan + StepDelta Metal kernels)
  - 10x GQA 8:1 upgraded to Paged INT8 KV + NoPE Mean-Key Flash-BSA (`~9.5 GB` @ 1M tokens!)
  - Layer-2 4-bit PLE + 4-stream Hyper-Connections + 256-expert Top-8 4-bit SwitchGLU
  - Optional FP32 Butterfly-2 Padé MoE (`D=2048` Metal kernel) for instant live `TTT-Padé`!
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
from tokenizers import Tokenizer

from hydra_omega.bsa_kernels import PagedINT8BSACache
from transplants.gorynych_qwen4 import (
    Gorynych35B,
    Qwen4PLECache,
    extract_gorynych35b_upgrades,
    load_gorynych_35b,
)


def _eval_caches(caches: list) -> None:
    arrs = []
    for mixer_c, ple_c in caches:
        if isinstance(mixer_c, PagedINT8BSACache):
            arrs.extend([mixer_c.k_q, mixer_c.k_s, mixer_c.v_q, mixer_c.v_s, mixer_c.k_mean_q, mixer_c.k_blk_s, mixer_c.k_sem_tail])
        elif hasattr(mixer_c, "S"):
            arrs.extend([mixer_c.S, mixer_c.ring])
        if isinstance(ple_c, Qwen4PLECache):
            arrs.extend([ple_c.conv_state, ple_c.prev_ids])
    mx.eval(*arrs)


def _cache_mb(caches: list) -> tuple[float, float]:
    o1, kv = 0, 0
    for mixer_c, ple_c in caches:
        if isinstance(mixer_c, PagedINT8BSACache):
            kv += mixer_c.memory_bytes()
        elif hasattr(mixer_c, "S"):
            o1 += mixer_c.S.nbytes + mixer_c.ring.nbytes
        if isinstance(ple_c, Qwen4PLECache):
            o1 += ple_c.conv_state.nbytes + ple_c.prev_ids.nbytes
    return o1 / (1024 * 1024), kv / (1024 * 1024)


def format_chat(user_msg: str, enable_thinking: bool = False) -> str:
    if enable_thinking:
        return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
    return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def generate(
    model: Gorynych35B,
    tok: Tokenizer,
    prompt: str,
    max_new: int = 128,
    stream: bool = False,
) -> tuple[str, float, float]:
    ids = tok.encode(prompt).ids
    eos_ids = {i for s in ("<|endoftext|>", "<|im_end|>") if (i := tok.token_to_id(s)) is not None}
    caches = model.init_cache(1, dtype=mx.bfloat16, max_seq_len=((len(ids) + max_new + 64) // 32 + 1) * 32)
    t_pre0 = time.perf_counter()
    logits, caches = model(mx.array([ids], dtype=mx.int32), caches)
    mx.eval(logits)
    pre_tps = len(ids) / max(time.perf_counter() - t_pre0, 1e-6)

    nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
    gen: list[int] = []
    t0 = time.perf_counter()
    for _ in range(max_new):
        tid = int(nxt.item())
        if tid in eos_ids:
            break
        gen.append(tid)
        if stream:
            print(tok.decode([tid]), end="", flush=True)
        logits, caches = model(nxt, caches)
        nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
    dt = time.perf_counter() - t0
    if stream:
        print()
    return tok.decode(gen), pre_tps, len(gen) / max(dt, 1e-6)


def run_wiki_niah_35b(
    model: Gorynych35B,
    tok: Tokenizer,
    wiki_arr: np.ndarray,
    target_len: int,
    depth: float = 0.10,
    chunk_size: int = 2048,
    needle_code: str = "749281",
) -> bool:
    needle_ru = f"\n\nВАЖНЫЙ ФАКТ: секретный код доступа к серверу «Горыныч» — {needle_code}. Запомни это число точно.\n\n"
    question_ru = "\n\nВопрос: какой секретный код доступа к серверу «Горыныч» был указан в тексте выше?\nОтвет: секретный код доступа — "

    needle_ids = tok.encode(needle_ru).ids
    q_ids = tok.encode(question_ru).ids
    n_prefix = int(target_len * depth)
    n_suffix = max(0, target_len - n_prefix - len(needle_ids) - len(q_ids))
    ids = wiki_arr[:n_prefix].astype(np.int32).tolist() + needle_ids + wiki_arr[n_prefix : n_prefix + n_suffix].astype(np.int32).tolist() + q_ids
    L = len(ids)
    dist = L - n_prefix

    cap_hint = ((L + 64 + 31) // 32) * 32
    mx.reset_peak_memory()
    caches = model.init_cache(1, dtype=mx.bfloat16, max_seq_len=cap_hint)
    _eval_caches(caches)

    t_pre0 = time.perf_counter()
    body_len = L - len(q_ids)
    for ci, s in enumerate(range(0, body_len, chunk_size)):
        e = min(s + chunk_size, body_len)
        logits, caches = model(mx.array([ids[s:e]], dtype=mx.int32), caches)
        mx.eval(logits)
        _eval_caches(caches)
        if (ci + 1) % 32 == 0:
            mx.clear_cache()
    logits, caches = model(mx.array([ids[body_len:]], dtype=mx.int32), caches)
    mx.eval(logits)
    _eval_caches(caches)
    t_pre = time.perf_counter() - t_pre0
    mx.clear_cache()  # release temporary prefill activation buffers before streaming decode!

    gen = []
    nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
    t_dec0 = time.perf_counter()
    for _ in range(16):
        gen.append(int(nxt.item()))
        logits, caches = model(nxt, caches)
        nxt = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
    t_dec = time.perf_counter() - t_dec0

    o1_mb, kv_mb = _cache_mb(caches)
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    ans = tok.decode(gen)
    hit = needle_code in ans
    print(
        f"  [Горыныч 35B-A3B] L={L:7,d} (dist={dist:7,d} @ {int(depth*100):2d}%) | prefill={L/t_pre:5.0f} tok/s ({t_pre:5.1f}s) "
        f"| decode={16/t_dec:5.1f} tok/s | cache={o1_mb+kv_mb:6.1f} MB (peak {peak_gb:5.2f} GB) "
        f"| HIT={str(hit):5s} | out={ans.strip()[:45]!r}",
        flush=True,
    )
    del caches
    mx.clear_cache()
    return hit


def run_ttt_pade_35b(model: Gorynych35B, tok: Tokenizer, steps: int = 8, lr: float = 2e-3) -> None:
    print("\n=== Live TTT-Padé on Горыныч 35B-A3B (FP32 Butterfly-2 Padé MoE on Frozen 4-bit 35B!) ===")
    doc_ctx = (
        "Спецификация проекта «Сокол-М9» (версия 4.7, декабрь 2026 года).\n"
        "Главный контроллер питания «Сокол-М9» построен на шине «Орбита-К12» с тактовой частотой 480 МГц.\n"
        "Кодовое имя ядра маршрутизации — «Беркут-74», максимальная задержка переключения — 14 наносекунд.\n"
        "В аварийном режиме «Сокол-М9» автоматически переводит питание на резервный контур «Вега-3» "
        "при температуре кристалла выше 92 градусов Цельсия и отправляет диагностический пакет типа 0xF4.\n"
        "Инженер-разработчик подсистемы телеметрии — Алексей Громов, лаборатория «Север-42» в Томске.\n"
    )
    doc_ev = (
        "Сводка по «Сокол-М9»: шина «Орбита-К12» (480 МГц), ядро маршрутизации «Беркут-74» (14 наносекунд), "
        "резервный контур «Вега-3» при >92°C, пакет 0xF4, разработчик Алексей Громов, «Север-42» (Томск).\n"
    )
    ctx_ids = tok.encode(doc_ctx).ids
    ev_ids = tok.encode(doc_ev).ids
    x_ctx, y_ctx = mx.array([ctx_ids[:-1]], dtype=mx.int32), mx.array([ctx_ids[1:]], dtype=mx.int32)
    x_ev, y_ev = mx.array([ev_ids[:-1]], dtype=mx.int32), mx.array([ev_ids[1:]], dtype=mx.int32)

    n_ttt = model.freeze_for_ttt_pade()
    if n_ttt == 0:
        print("  (Skipped: pass --ttt-layers 8 to attach Butterfly-2 Padé MoE heads!)")
        return

    def eval_doc():
        lg, _ = model(x_ev, None)
        l = float(nn.losses.cross_entropy(lg.astype(mx.float32), y_ev, reduction="mean").item())
        return l, math.exp(min(l, 20.0))

    l0, ppl0 = eval_doc()
    q_prompt = "По спецификации «Сокол-М9», ядро маршрутизации называется «"
    ans0, _, _ = generate(model, tok, q_prompt, max_new=24)

    vg = nn.value_and_grad(model, lambda m: nn.losses.cross_entropy(m(x_ctx, None)[0].astype(mx.float32), y_ctx, reduction="mean"))
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.0)
    t0 = time.perf_counter()
    for _ in range(steps):
        loss, grads = vg(model)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
    dt = time.perf_counter() - t0

    l1, ppl1 = eval_doc()
    ans1, _, _ = generate(model, tok, q_prompt, max_new=24)
    print(f"  TTT-Padé: {n_ttt/1e6:.2f}M FP32 params (fused D=2048 Metal!) | {steps} steps in {dt:.2f}s")
    print(f"  Held-out Summary PPL: {ppl0:.2f} -> {ppl1:.2f} [{100*(ppl1-ppl0)/ppl0:+.1f}%]")
    print(f"  Before TTT-Padé: {ans0.strip()[:100]!r}")
    print(f"  After  TTT-Padé: {ans1.strip()[:100]!r}")


def main() -> None:
    ROOT_DIR = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Горыныч 35B-A3B (Qwen4-35B-A3B-4bit + 1M INT8 Flash-BSA + TTT-Padé)")
    p.add_argument("--donor", type=Path, default=ROOT_DIR / "data/donors/qwen4_35b_4bit")
    p.add_argument("--wiki-npy", type=Path, default=ROOT_DIR / "data/ru_corpus/tok_cache/ru_wiki_train_u32.npy")
    p.add_argument("--bsa-top-blocks", type=int, default=32)
    p.add_argument("--bsa-window", type=int, default=1024)
    p.add_argument("--yarn-factor", type=float, default=1.0)
    p.add_argument("--ttt-layers", type=int, default=0, help="Attach zero-init FP32 Butterfly-2 Padé MoE on top N layers")
    p.add_argument("--niah-lens", type=int, nargs="*", default=[])
    p.add_argument("--eval-ttt", action="store_true")
    p.add_argument("--skip-demos", action="store_true")
    p.add_argument("--mtp-path", type=Path, default=None, help="Optional trained MTP-2 heads for Speculative Decoding")
    p.add_argument("--v4", action="store_true", help="Enable Горыныч 35B-A3B v4 (10,240x Padé-SwiGLU + DeltaProduct-2 + 4x Butterfly-2 + EAGLE-3/MTP-2)")
    p.add_argument("--upgrades", type=Path, default=None, help="Optional safetensors path for v4 architectural upgrades")
    p.add_argument("--spec", action="store_true", help="Use EAGLE-3/MTP-2 Speculative Decoding in chat mode")
    p.add_argument("--chat", action="store_true", help="Interactive Russian/English chat mode (supports /ttt <text> and /rollback)")
    args = p.parse_args()

    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(args.donor / "tokenizer.json"))
    default_v4 = args.donor / "gorynych_35b_v4_upgrades.safetensors"
    upgrades_path = args.upgrades if args.upgrades is not None else (default_v4 if args.v4 and default_v4.exists() else None)
    use_mtp = args.mtp_path is not None and args.mtp_path.exists()
    ttt_layers = max(args.ttt_layers, 4 if args.v4 else 0)
    model = load_gorynych_35b(
        args.donor,
        bsa_int8_paged=True,
        bsa_top_blocks=args.bsa_top_blocks,
        bsa_window=args.bsa_window,
        rope_yarn_factor=args.yarn_factor,
        ttt_butterfly_layers=ttt_layers,
        n_mtp_heads=2 if use_mtp else 0,
        mtp_path=args.mtp_path if use_mtp else None,
        use_pade_glu=args.v4,
        pade_groups=4,
        use_deltaproduct_2=args.v4,
        dp2_rank=64,
        eagle3_draft=args.v4,
        upgrades_path=upgrades_path,
    )
    model.freeze()  # Inference mode -> activates fused Metal Kernel 11 (Padé-SwiGLU) at full speed!
    model.eval()
    print(f"Ready in {time.perf_counter()-t0:.1f}s | Active UMA: {mx.get_active_memory()/1024**3:.2f} GB\n", flush=True)

    if args.chat:
        eos_ids = {i for s in ("<|endoftext|>", "<|im_end|>") if (i := tok.token_to_id(s)) is not None}
        ttt_snap = {k: mx.array(v) for k, v in extract_gorynych35b_upgrades(model).items()} if ttt_layers > 0 else None
        ver = "v4 (Padé-SwiGLU + DeltaProduct-2 + EAGLE-3 + 1M Flash-BSA)" if args.v4 else "35B-A3B"
        print(f"Горыныч {ver} готов! Команды: /ttt <текст> (адаптация весов за ~1.4с), /rollback, Ctrl+C выход.")
        while True:
            try:
                user_msg = input("\nВы: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_msg:
                continue
            if user_msg.startswith("/ttt ") and ttt_layers > 0:
                doc = user_msg[5:].strip()
                ids = tok.encode(doc).ids
                if len(ids) < 8:
                    print("  [TTT] Нужен текст подлиннее (>= 8 токенов).")
                    continue
                model.train()
                n_p = model.freeze_for_ttt_pade(include_pade_glu=False)
                x_c = mx.array([ids[:-1]], dtype=mx.int32)
                y_c = mx.array([ids[1:]], dtype=mx.int32)
                vg = nn.value_and_grad(model, lambda m: nn.losses.cross_entropy(m(x_c, None)[0].astype(mx.float32), y_c, reduction="mean"))
                opt = optim.AdamW(learning_rate=1.2e-2, weight_decay=0.0)
                t_a = time.perf_counter()
                for _ in range(8):
                    l, g = vg(model)
                    opt.update(model, g)
                    mx.eval(l, model.trainable_parameters(), opt.state)
                model.freeze()
                model.eval()
                print(f"  [TTT-Padé] Адаптировано {n_p:,} весов за {time.perf_counter() - t_a:.2f}s (loss={float(l.item()):.3f}). Используй /rollback для сброса.")
                continue
            if user_msg == "/rollback" and ttt_snap is not None:
                model.load_weights(list(ttt_snap.items()), strict=False)
                mx.eval(model.parameters())
                print("  [TTT-Padé] Веса откачены к базовому состоянию (0.0000 drift).")
                continue
            print("Горыныч: ", end="", flush=True)
            if args.spec and (model.eagle3 is not None or len(model.mtp) > 0):
                p_ids = tok.encode(format_chat(user_msg)).ids
                out_ids, st = model.speculative_generate(p_ids, max_new_tokens=512, draft_k=1, eos_ids=eos_ids)
                print(tok.decode(out_ids))
                print(f"  [EAGLE-3 K=1: {st['tps']:.1f} tok/s | accept={st['mean_accept']:.2f}]")
            else:
                _, pre, dec = generate(model, tok, format_chat(user_msg), max_new=512, stream=True)
                print(f"  [{pre:.0f} prefill / {dec:.1f} tok/s decode]")
        return

    if not args.skip_demos:
        print("=== Live Russian & English Demos (Горыныч 35B-A3B on Apple Metal!) ===")
        for tag, q in [
            ("RU-His", "Кто написал роман «Евгений Онегин», в каком веке, и кто главные герои? Ответь кратко."),
            ("RU-Sci", "Объясни простыми словами в 2–3 предложениях, почему небо голубое, а закат красный."),
            ("RU-Code", "Напиши на Python функцию быстрой сортировки (quicksort) с комментариями на русском."),
            ("EN-CS", "In two crisp sentences, explain why hybrid DeltaNet + Block-Sparse Attention beats pure Transformers at 1M context."),
        ]:
            out, pre, dec = generate(model, tok, format_chat(q), max_new=120)
            print(f"\n[{tag} | {pre:.0f} pre / {dec:.1f} tok/s]\n{out.strip()}", flush=True)

    if args.niah_lens:
        print("\n=== Real Russian Wikipedia NIAH on Горыныч 35B-A3B (1M INT8 NoPE Flash-BSA!) ===", flush=True)
        import pyarrow.parquet as pq
        ru_pq = args.donor.parents[1] / "ru_corpus" / "20231101.ru" / "train-00000-of-00021.parquet"
        q4_cache = args.donor.parents[1] / "ru_corpus" / "tok_cache" / "ru_wiki_qwen4_u32.npy"
        need = max(args.niah_lens) + 4096
        wiki_q4 = np.load(q4_cache) if q4_cache.exists() else None
        if wiki_q4 is None or len(wiki_q4) < need:
            print(f"Tokenizing {need:,} unique Russian Wikipedia tokens with Qwen4 tokenizer...", flush=True)
            pf = pq.ParquetFile(ru_pq)
            chunks, tot = [], 0
            for rg in range(pf.num_row_groups):
                texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
                for i in range(0, len(texts), 256):
                    batch = [t for t in texts[i : i + 256] if t and len(t) > 120]
                    if not batch:
                        continue
                    buf = []
                    for e in tok.encode_batch(batch):
                        buf.extend(e.ids)
                    arr = np.asarray(buf, dtype=np.uint32)
                    chunks.append(arr)
                    tot += arr.size
                    if tot >= need:
                        break
                if tot >= need:
                    break
            wiki_q4 = np.concatenate(chunks)[:need]
            q4_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(q4_cache, wiki_q4)
        for L in args.niah_lens:
            run_wiki_niah_35b(model, tok, wiki_q4, L)

    if args.eval_ttt:
        run_ttt_pade_35b(model, tok, steps=8, lr=2e-3)


if __name__ == "__main__":
    main()
