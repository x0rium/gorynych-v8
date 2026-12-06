#!/usr/bin/env python3
"""Phase 1: Response-Masked SFT + MTP-2 + DCLM Anchor Replay for «Горыныч v8-0.5B-Agent-1M».

Starts from our 1.0B DCLM base checkpoint (`518/518` exact keys), masks all prompt/haystack tokens with `-100`
so gradients focus 100% on crisp MCP tool calls and exact long-context answers, keeps MTP-2 heads aligned,
and replays 15% clean DCLM prose so base lm-eval IQ stays intact!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

from torch_v8.distillkit_stream import load_shard_tensors, shard_filename
from torch_v8.model import GorynychTorch, chunked_ce_and_topk_kl_loss
from torch_v8.muon import MuonAdamW
from torch_v8.train_v8_cuda import build_v8_500m_config, save_mlx_compatible_checkpoint


def masked_ce_fast(h: torch.Tensor, w_lm: torch.Tensor, targets: torch.Tensor, chunk_tokens: int = 512) -> torch.Tensor:
    """Compute exact full-vocab CE ONLY on non-(-100) response positions (zero wasted LM-head VRAM, zero NaN!)."""
    flat_y = targets.reshape(-1)
    mask = flat_y != -100
    n_valid = int(mask.sum().item())
    if n_valid == 0:
        return torch.zeros((), device=h.device, dtype=torch.float32)
    h_val = h.reshape(-1, h.shape[-1])[mask]
    y_val = flat_y[mask].long()
    total = torch.zeros((), device=h.device, dtype=torch.float32)
    for s in range(0, n_valid, chunk_tokens):
        e = min(s + chunk_tokens, n_valid)
        lg = F.linear(h_val[s:e], w_lm.to(h_val.dtype)).float()
        total = total + F.cross_entropy(lg, y_val[s:e], reduction="sum")
    return total / float(n_valid)


def _trim_long_qa_prompt(row: dict, tok: Tokenizer, max_prompt_toks: int) -> list[int] | None:
    """Trim non-target distractor paragraphs so long_qa fits cleanly in max_prompt_toks without losing the needle!"""
    p_ids = tok.encode(row["prompt"]).ids
    if len(p_ids) <= max_prompt_toks:
        return p_ids
    if row.get("task_type") != "long_qa":
        return None
    prompt = row["prompt"]
    if "Context:\n" not in prompt or "\n\n<｜User｜>" not in prompt:
        return None
    head, rest = prompt.split("Context:\n", 1)
    ctx, tail = rest.split("\n\n<｜User｜>", 1)
    paras = [p for p in ctx.split("\n\n") if p.strip()]
    golds = [g.lower() for g in row.get("gold_answers", []) if g]
    # Keep paragraphs that contain any gold answer + enough surrounding distractor paragraphs to reach ~850-950 toks
    must = [i for i, p in enumerate(paras) if any(g in p.lower() for g in golds)]
    keep = set(must)
    # Add distractors from both ends/middle up to budget
    char_budget = max(1200, max_prompt_toks * 3)
    cur_chars = sum(len(paras[i]) for i in keep)
    for i in range(len(paras)):
        if i in keep:
            continue
        if cur_chars + len(paras[i]) <= char_budget:
            keep.add(i)
            cur_chars += len(paras[i])
    new_ctx = "\n\n".join(paras[i] for i in sorted(keep))
    new_prompt = f"{head}Context:\n{new_ctx}\n\n<｜User｜>{tail}"
    new_ids = tok.encode(new_prompt).ids
    return new_ids if len(new_ids) <= max_prompt_toks else None


def encode_sft_dataset(jsonl_path: Path, tok: Tokenizer, max_seq_len: int = 1024) -> list[tuple[list[int], int]]:
    """Return list of (full_token_ids, prompt_len) fitting cleanly in <= max_seq_len + 1."""
    items = []
    skipped = 0
    with open(jsonl_path) as f:
        for line in f:
            row = json.loads(line)
            r_ids = tok.encode(row["response"]).ids
            if not r_ids or len(r_ids) >= max_seq_len // 2:
                skipped += 1
                continue
            p_ids = _trim_long_qa_prompt(row, tok, max_seq_len + 1 - len(r_ids))
            if not p_ids:
                skipped += 1
                continue
            items.append((p_ids + r_ids, len(p_ids)))
    print(f"[SFT] Loaded {len(items):,} examples from {jsonl_path.name} (skipped {skipped} > {max_seq_len} tok)", flush=True)
    return items


def make_fixed_batches(items: list[tuple[list[int], int]], batch_size: int, rng: random.Random) -> list[list[tuple[list[int], int]]]:
    rows = list(items)
    rng.shuffle(rows)
    return [rows[s : s + batch_size] for s in range(0, len(rows) - batch_size + 1, batch_size)]


def collate_sft_batch(batch: list[tuple[list[int], int]], seq_len: int = 2048, pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed shape (B, seq_len) -> ONE single torch.compile graph, zero VRAM fragmentation, zero WDDM spill!"""
    B = len(batch)
    xb = torch.full((B, seq_len), pad_id, dtype=torch.long)
    yb = torch.full((B, seq_len), -100, dtype=torch.long)
    for i, (seq, p_len) in enumerate(batch):
        n = min(len(seq) - 1, seq_len)
        xb[i, :n] = torch.tensor(seq[:n], dtype=torch.long)
        start_y = max(0, p_len - 1)
        if start_y < n:
            yb[i, start_y:n] = torch.tensor(seq[start_y + 1 : n + 1], dtype=torch.long)
    return xb, yb


@torch.no_grad()
def eval_sft_val(model: GorynychTorch, val_batches: list[list[tuple[list[int], int]]], seq_len: int, device: torch.device) -> float:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for b in val_batches:
        xb, yb = collate_sft_batch(b, seq_len=seq_len)
        xb, yb = xb.to(device), yb.to(device)
        n_v = int((yb != -100).sum().item())
        if n_v == 0:
            continue
        h = model.forward_hidden(xb)
        l = masked_ce_fast(h, model.lm_weight, yb)
        tot_loss += float(l.item()) * n_v
        tot_tok += n_v
    model.train()
    return tot_loss / max(tot_tok, 1)


def main():
    ap = argparse.ArgumentParser(description="Phase 1 SFT + MTP-2 + DCLM Replay for Gorynych v8-0.5B-Agent-1M")
    ap.add_argument("--init-ckpt", type=str, default="/home/x0rium/hydra-v8/checkpoints/gorynych_v8_500m_1b_dclm")
    ap.add_argument("--data-dir", type=str, default="/home/x0rium/hydra-v8/data_agent1m")
    ap.add_argument("--out-dir", type=str, default="/home/x0rium/hydra-v8/checkpoints/gorynych_v8_500m_agent1m_sft")
    ap.add_argument("--dclm-shard", type=str, default="/home/x0rium/hydra-v8/shards_dclm/data/train-00000-of-01377.parquet")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--mtp-lambda", type=float, default=0.3)
    ap.add_argument("--dclm-replay-prob", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=100)
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 32

    init_dir = Path(args.init_ckpt)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(init_dir / "tokenizer.json"))
    shutil.copy2(init_dir / "tokenizer.json", out_dir / "tokenizer.json")

    train_items = encode_sft_dataset(data_dir / "sft_train.jsonl", tok, max_seq_len=args.seq_len)
    val_items = encode_sft_dataset(data_dir / "sft_val.jsonl", tok, max_seq_len=args.seq_len)
    rng = random.Random(2026)
    val_batches = make_fixed_batches(val_items, batch_size=args.batch_size, rng=random.Random(7))

    # Optional DCLM anchor replay at EXACT SAME seq_len so torch.compile stays 100% single-shape!
    dclm_toks = None
    dclm_p = Path(args.dclm_shard)
    if dclm_p.exists():
        dclm_toks, _, _ = load_shard_tensors(dclm_p, dataset="dclm", seq_len=args.seq_len, keep_k=32, max_rows=200, device="cuda")
        print(f"[SFT] Loaded DCLM anchor replay: {tuple(dclm_toks.shape)}", flush=True)

    cfg = build_v8_500m_config(vocab_size=129280, n_layers=12, d_model=1024, n_mtp_heads=2, grad_ckpt=False)
    model = GorynychTorch(cfg).to(device=device, dtype=torch.bfloat16)
    sd = load_file(str(init_dir / "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=True)
    print(f"[SFT] Loaded base checkpoint strictly (518/518 keys) from {init_dir}", flush=True)

    # Single fixed shape (B, seq_len) + grad_ckpt=False -> 350W full speed, ~16 GB VRAM, zero WDDM spill!
    model.compile_hotpaths()
    opt = MuonAdamW(model, lr=args.lr, weight_decay=0.01)

    all_batches = []
    for ep in range(args.epochs):
        all_batches.extend(make_fixed_batches(train_items, batch_size=args.batch_size, rng=random.Random(2026 + ep)))
    total_steps = min(args.max_steps, max(1, len(all_batches) // args.grad_accum))
    warm = max(20, total_steps // 12)

    val0 = eval_sft_val(model, val_batches, args.seq_len, device)
    print("=" * 95, flush=True)
    print(f"  PHASE 1 SFT + MTP-2 + DCLM REPLAY | fixed ({args.batch_size}x{args.seq_len}) | {total_steps} steps ({total_steps*args.batch_size*args.grad_accum:,} examples)", flush=True)
    print(f"  Initial Val Response NLL = {val0:.4f} (PPL = {math.exp(min(val0, 20)):.2f})", flush=True)
    print("=" * 95, flush=True)

    best_val = val0
    step = 0
    g_acc = 0
    ema = None
    loss_acc = 0.0
    t0 = time.perf_counter()
    opt.zero_grad()

    for b_idx, batch in enumerate(all_batches):
        if step >= total_steps:
            break
        use_dclm = (dclm_toks is not None) and (rng.random() < args.dclm_replay_prob)
        if use_dclm:
            pick = torch.randint(0, len(dclm_toks), (args.batch_size,))
            bt = dclm_toks[pick].to(device=device, dtype=torch.long)
            xb, yb = bt[:, :-1], bt[:, 1:]
            h_pre = model.forward_hidden_pre_lnf(xb)
            loss = chunked_ce_and_topk_kl_loss(model.ln_f(h_pre), model.lm_weight, yb, w_ce=1.0, w_kl=0.0, chunk_tokens=1024)
        else:
            xb, yb = collate_sft_batch(batch, seq_len=args.seq_len)
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            h_pre = model.forward_hidden_pre_lnf(xb)
            h = model.ln_f(h_pre)
            loss = masked_ce_fast(h, model.lm_weight, yb)
            if len(model.mtp) > 0:
                K_m = len(model.mtp)
                T_m = xb.shape[1] - K_m
                h_cur = h_pre[:, :T_m, :]
                l_mtp = torch.zeros((), device=device, dtype=torch.float32)
                for km, head in enumerate(model.mtp):
                    nxt_ids = xb[:, 1 + km : T_m + 1 + km]
                    e_nxt = model.tok_emb(nxt_ids)
                    if model.embed_scale != 1.0:
                        e_nxt = e_nxt * model.embed_scale
                    h_cur = head(h_cur, e_nxt)
                    y_k = yb[:, 1 + km : T_m + 1 + km]
                    l_mtp = l_mtp + masked_ce_fast(model.ln_f(h_cur), model.lm_weight, y_k)
                loss = loss + (args.mtp_lambda / K_m) * l_mtp

        (loss / args.grad_accum).backward()
        loss_acc += float(loss.item()) / args.grad_accum
        g_acc += 1

        if g_acc == args.grad_accum:
            step += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = args.lr * (step / warm) if step < warm else args.lr * (
                0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
            )
            opt.step(lr=lr)
            opt.zero_grad()
            g_acc = 0
            ema = loss_acc if ema is None else (0.92 * ema + 0.08 * loss_acc)
            loss_acc = 0.0

            if step % 25 == 0:
                torch.cuda.empty_cache()
            if step % 25 == 0 and step % args.eval_every != 0 and step != total_steps:
                dt = time.perf_counter() - t0
                peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
                print(f"  step {step:4d}/{total_steps} | ema={ema:.4f} | lr={lr:.2e} | VRAM={peak_gb:.1f}GB | {dt/60:5.1f}m", flush=True)

            if step % args.eval_every == 0 or step == total_steps:
                v_nll = eval_sft_val(model, val_batches, args.seq_len, device)
                dt = time.perf_counter() - t0
                peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
                print(
                    f"  step {step:4d}/{total_steps} | ema={ema:.4f} | Val Resp NLL={v_nll:.4f} (PPL={math.exp(min(v_nll,20)):5.2f}) "
                    f"| lr={lr:.2e} | VRAM={peak_gb:.1f}GB | {dt/60:5.1f}m",
                    flush=True,
                )
                meta = {"phase": "sft_agent1m", "step": step, "total_steps": total_steps, "val_resp_nll": round(v_nll, 4), "best_val_resp_nll": round(min(best_val, v_nll), 4)}
                if v_nll < best_val:
                    best_val = v_nll
                    save_mlx_compatible_checkpoint(model, out_dir, meta, filename="model.safetensors")
                save_mlx_compatible_checkpoint(model, out_dir, meta, filename="latest.safetensors")

    print(f"\nSFT DONE! Val Response NLL: {val0:.4f} -> {best_val:.4f} | Saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
