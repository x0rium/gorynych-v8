#!/usr/bin/env python3
"""Train 100% Autonomous «Горыныч v8-0.5B» on CUDA from Precomputed DeepSeek-671B DCLM / Reasoning Logits.

Default pipeline (`--dataset dclm`):
  - Model: «Горыныч v8-0.5B» (12L D=1024, 16x512 Padé-GLU SparseMoE, V=129,280 -> 500.3M total, 368M body!)
    DeltaNet (FLA Triton) + Polar Titans (3-step NS Muon inside memory!) + K15 Flash-TopK (NO RoPE!)
    + 4-stream Birkhoff mHC + ResFormer VRes + Allen-Zhu Canon-AC + Optional Block-Causal Diffusion!
  - Teacher: `arcee-ai/DeepSeek-DCLM-Logits-Packed-8192` (1.30B pure DCLM pretraining tokens, ZERO teacher GPU!)
    Followed optionally by Stage 2 `--dataset reasoning` (`arcee-ai/DeepSeek-MixedModeReasoning-Logits-Packed-16384`)!
  - Method D: Exact Full-Denominator Top-32 Logit KL -> Smooth Teacher Detach (alpha: 1 -> 0) -> 0% Teacher Flight!
  - Saves 1:1 Apple MLX `hydra_omega` compatible `model.safetensors` + `config.json`!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from torch_v8.distillkit_stream import DATASET_SPECS, RollingShardStreamer, load_shard_tensors, shard_filename
from torch_v8.model import GorynychTorch, GorynychTorchConfig, chunked_ce_and_topk_kl_loss
from torch_v8.muon import MuonAdamW


def build_v8_500m_config(
    vocab_size: int = 129280,
    n_layers: int = 12,
    d_model: int = 1024,
    use_givens: bool = False,
    use_block_diff: bool = False,
    n_mtp_heads: int = 2,
    grad_ckpt: bool = False,
) -> GorynychTorchConfig:
    return GorynychTorchConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=d_model // 64,
        swa_kv_heads=max(2, (d_model // 64) // 4),
        givens_layers=(1, 9) if use_givens else (),
        titans_layers=(5,) if n_layers <= 12 else (5, 13),
        titans_chunk_size=64,
        titans_momentum=True,
        titans_polar_muon=True,
        titans_polar_ns_steps=3,
        mhc_streams=4,
        value_residual=True,
        canon_conv=True,
        swa_every=4,
        use_sym_topk=True,
        sym_topk_k=16,
        sym_topk_rel_dist=8,
        sym_topk_sym_frac=0.5,
        sparse_moe=True,
        n_experts=16,
        top_k=2,
        sparse_expert_dim=512,
        sparse_shared_dim=512,
        sparse_pade_glu=True,
        moe_balance=True,
        shared_ffn_dim=0,
        tie_embeddings=True,
        use_block_diff=use_block_diff,
        diff_block_size=16,
        diff_layers=2,
        n_mtp_heads=n_mtp_heads,
        use_fla=True,
        grad_checkpointing=grad_ckpt,
    )


@torch.no_grad()
def eval_val_ppl(model: GorynychTorch, val_toks: torch.Tensor, device: torch.device, batch_size: int = 4) -> float:
    model.eval()
    tot_nll = 0.0
    tot_tok = 0
    for s in range(0, len(val_toks), batch_size):
        bt = val_toks[s : s + batch_size].to(device=device, dtype=torch.long)
        xb, yb = bt[:, :-1], bt[:, 1:]
        h = model.forward_hidden(xb)
        loss = chunked_ce_and_topk_kl_loss(h, model.lm_weight, yb, w_ce=1.0, w_kl=0.0, chunk_tokens=1024)
        n = yb.numel()
        tot_nll += float(loss.item()) * n
        tot_tok += n
    model.train()
    return math.exp(min(tot_nll / max(tot_tok, 1), 20.0))


@torch.no_grad()
def greedy_generate(model: GorynychTorch, tok: Tokenizer, prompt: str, max_new: int = 48, device: torch.device = torch.device("cuda")) -> str:
    model.eval()
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], device=device, dtype=torch.long)
    for _ in range(max_new):
        h = model.forward_hidden(x)
        lg = model.project_logits(h[:, -1:, :])
        nxt = torch.argmax(lg[:, -1, :], dim=-1, keepdim=True)
        x = torch.cat([x, nxt], dim=1)
    model.train()
    return tok.decode(x[0].tolist())


def block_diff_loss(model: GorynychTorch, xb: torch.Tensor) -> torch.Tensor:
    bd = model.block_diff
    assert bd is not None
    B, T = xb.shape
    Lb = bd.block_size
    nb = T // Lb
    if nb < 2:
        return torch.zeros((), device=xb.device, dtype=torch.float32)
    x_use = xb[:, : nb * Lb]
    with torch.no_grad():
        h_clean = model.forward_hidden(x_use).detach()
    h_blocks = h_clean.reshape(B, nb, Lb, -1)
    bos = bd.bos_ctx.to(h_clean.dtype).expand(B, 1, Lb, -1)
    ctx = torch.cat([bos, h_blocks[:, :-1]], dim=1).reshape(B * nb, Lb, -1)

    targets = x_use.reshape(B * nb, Lb)
    N = B * nb
    t = torch.rand(N, device=xb.device, dtype=torch.float32).clamp(0.05, 0.95)
    mask = torch.rand(N, Lb, device=xb.device) < t.unsqueeze(1)
    mask[:, 0] = mask[:, 0] | (~mask.any(dim=1))

    clean_emb = model.tok_emb(targets)
    mask_emb = bd.mask_emb.to(clean_emb.dtype).expand_as(clean_emb)
    noisy_emb = torch.where(mask.unsqueeze(-1), mask_emb, clean_emb)
    h_den = bd.denoise_hidden(noisy_emb, ctx, t)
    y_masked = torch.where(mask, targets, torch.full_like(targets, -100))
    return chunked_ce_and_topk_kl_loss(h_den, model.lm_weight, y_masked, w_ce=1.0, w_kl=0.0, chunk_tokens=1024)


def save_mlx_compatible_checkpoint(model: GorynychTorch, out_dir: Path, meta: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_sd = {}
    for k, v in model.state_dict().items():
        clean_k = k.replace("._orig_mod.", ".").replace("_orig_mod.", "")
        raw_sd[clean_k] = v.detach().cpu().contiguous()
    save_file(raw_sd, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(json.dumps(model.cfg.to_mlx_dict(), indent=2))
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Train Gorynych v8-0.5B from DeepSeek-671B DCLM/Reasoning Logits")
    ap.add_argument("--dataset", type=str, default="dclm", choices=["dclm", "reasoning", "qwen235b"])
    ap.add_argument("--out-dir", type=str, default="/home/x0rium/hydra-v8/checkpoints/gorynych_v8_500m_dclm")
    ap.add_argument("--shard-dir", type=str, default="/home/x0rium/hydra-v8/shards_dclm")
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--keep-k", type=int, default=32)
    ap.add_argument("--target-tokens", type=int, default=100_000_000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--kl-weight", type=float, default=1.5)
    ap.add_argument("--detach-start-frac", type=float, default=0.70)
    ap.add_argument("--detach-end-frac", type=float, default=0.90)
    ap.add_argument("--use-givens", action="store_true")
    ap.add_argument("--block-diff", action="store_true")
    ap.add_argument("--n-mtp", type=int, default=2, help="Number of lossless MTP speculative heads (default 2)")
    ap.add_argument("--mtp-lambda", type=float, default=0.3, help="DeepSeek-V3 MTP loss weight")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--start-shard", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional safetensors path to warm-start into a fresh out-dir")
    args = ap.parse_args()

    spec = DATASET_SPECS[args.dataset]
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(args.out_dir)
    shard_dir = Path(args.shard_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    tok_p = hf_hub_download(spec["tokenizer_repo"], "tokenizer.json", local_dir=str(shard_dir))
    tok = Tokenizer.from_file(tok_p)

    # 1. Fixed held-out validation from shard 0 (never trained on!)
    val_p = Path(hf_hub_download(spec["repo_id"], shard_filename(args.dataset, 0), repo_type="dataset", local_dir=str(shard_dir)))
    val_toks, _, _ = load_shard_tensors(val_p, dataset=args.dataset, seq_len=args.seq_len, keep_k=args.keep_k, max_rows=8, device="cuda")
    val_toks = val_toks[:32]
    print(f"Held-out validation ready: {tuple(val_toks.shape)} from {args.dataset} shard 0", flush=True)

    # 2. Build 0.5B model
    cfg = build_v8_500m_config(
        vocab_size=spec["vocab_size"], n_layers=args.n_layers, d_model=args.d_model,
        use_givens=args.use_givens, use_block_diff=args.block_diff, n_mtp_heads=args.n_mtp, grad_ckpt=args.grad_ckpt,
    )
    torch.manual_seed(2026)
    model = GorynychTorch(cfg).to(device=device, dtype=torch.bfloat16)
    init_p = Path(args.init_ckpt) if args.init_ckpt else (out_dir / "model.safetensors" if args.resume else None)
    if init_p is not None and init_p.exists():
        sd = load_file(str(init_p))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"Loaded weights from {init_p} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    model.compile_hotpaths()
    tot_p = sum(p.numel() for p in model.parameters())
    body_p = tot_p - model.tok_emb.weight.numel()

    tok_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = max(1, args.target_tokens // tok_per_step)
    warm = max(20, total_steps // 15)
    detach_start = int(total_steps * args.detach_start_frac)
    detach_end = int(total_steps * args.detach_end_frac)

    print("=" * 100, flush=True)
    print(f"  TRAIN «Горыныч v8-0.5B» ({cfg.n_layers}L, D={cfg.d_model}, V={cfg.vocab_size}) on {spec['repo_id']}!", flush=True)
    print(f"  Total={tot_p/1e6:.1f}M (Body={body_p/1e6:.1f}M) | Target={args.target_tokens/1e6:.1f}M tok ({total_steps} steps @ {tok_per_step:,} tok/step)", flush=True)
    print(f"  Method D: Pure 671B KL (1..{detach_start}) -> Cosine Detach ({detach_start}..{detach_end}) -> 0% Teacher ({detach_end}..{total_steps})", flush=True)
    print("=" * 100, flush=True)

    opt = MuonAdamW(model, lr=args.lr, weight_decay=0.01)

    streamer = RollingShardStreamer(
        dataset=args.dataset,
        cache_dir=shard_dir,
        start_shard=args.start_shard,
        seq_len=args.seq_len,
        keep_k=args.keep_k,
        unpack_device="cuda",
        delete_consumed=True,
    )

    step = 0
    ema = None
    best_ppl = float("inf")
    t0 = time.perf_counter()
    tok_seen = 0
    g_acc_count = 0
    opt.zero_grad()
    step_loss_acc = 0.0
    last_xb = None

    for shard_idx, s_toks, s_idx, s_lp in streamer:
        n_win = len(s_toks)
        perm = torch.randperm(n_win)
        for pos in range(0, n_win - args.batch_size + 1, args.batch_size):
            if step >= total_steps:
                break
            pick = perm[pos : pos + args.batch_size]
            bt = s_toks[pick].to(device=device, dtype=torch.long, non_blocking=True)
            bi = s_idx[pick].to(device=device, dtype=torch.long, non_blocking=True)
            bv = s_lp[pick].to(device=device, dtype=torch.float16, non_blocking=True)
            xb, yb = bt[:, :-1], bt[:, 1:]
            last_xb = xb

            cur_st = step + 1
            if cur_st <= detach_start:
                alpha_t = 1.0
            elif cur_st <= detach_end:
                prog = (cur_st - detach_start) / max(1, detach_end - detach_start)
                alpha_t = 0.5 * (1.0 + math.cos(math.pi * prog))
            else:
                alpha_t = 0.0

            w_kl = args.kl_weight * alpha_t
            w_ce = 0.25 + 0.75 * (1.0 - alpha_t)

            h_pre = model.forward_hidden_pre_lnf(xb)
            h = model.ln_f(h_pre)
            loss = chunked_ce_and_topk_kl_loss(h, model.lm_weight, yb, bi, bv, w_ce=w_ce, w_kl=w_kl, chunk_tokens=1024)
            # DeepSeek-V3 MTP-K heads (exact 1:1 with MLX speculative_generate, distilling from shifted teacher logits!)
            if len(model.mtp) > 0:
                K_m = len(model.mtp)
                T_m = xb.shape[1] - K_m
                h_cur = h_pre[:, :T_m, :]
                l_mtp = torch.zeros((), device=device, dtype=torch.float32)
                for km, head in enumerate(model.mtp):
                    e_nxt = model.tok_emb(yb[:, km : T_m + km])
                    if model.embed_scale != 1.0:
                        e_nxt = e_nxt * model.embed_scale
                    h_cur = head(h_cur, e_nxt)
                    y_k = yb[:, 1 + km : T_m + 1 + km]
                    bi_k = bi[:, 1 + km : T_m + 1 + km]
                    bv_k = bv[:, 1 + km : T_m + 1 + km]
                    l_mtp = l_mtp + chunked_ce_and_topk_kl_loss(
                        model.ln_f(h_cur), model.lm_weight, y_k, bi_k, bv_k, w_ce=w_ce, w_kl=w_kl, chunk_tokens=1024
                    )
                loss = loss + (args.mtp_lambda / K_m) * l_mtp
            if model.block_diff is not None:
                loss = loss + 0.5 * block_diff_loss(model, xb)
            (loss / args.grad_accum).backward()
            step_loss_acc += float(loss.item()) / args.grad_accum
            g_acc_count += 1

            if g_acc_count == args.grad_accum:
                step += 1
                tok_seen += tok_per_step
                lr = args.lr * (step / warm) if step < warm else args.lr * (
                    0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
                )
                opt.step(lr=lr)
                opt.zero_grad()
                g_acc_count = 0

                if step % 16 == 0 and last_xb is not None:
                    model.update_moe_biases(last_xb[:1], gamma=0.01)

                ema = step_loss_acc if ema is None else (0.94 * ema + 0.06 * step_loss_acc)
                step_loss_acc = 0.0

                if step % args.eval_every == 0 or step == total_steps:
                    dt = time.perf_counter() - t0
                    ppl = eval_val_ppl(model, val_toks, device, batch_size=args.batch_size)
                    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
                    print(
                        f"  step {step:5d}/{total_steps} (shard {shard_idx:4d}, {tok_seen/1e6:6.2f}M tok, a_T={alpha_t:.2f}) "
                        f"| ema={ema:.4f} | Val PPL={ppl:6.2f} | {tok_seen/dt:7,.0f} tok/s | VRAM={peak_gb:.1f}GB | {dt/60:5.1f}m",
                        flush=True,
                    )
                    if ppl < best_ppl:
                        best_ppl = ppl
                        save_mlx_compatible_checkpoint(
                            model, out_dir,
                            {"dataset": args.dataset, "step": step, "shard_idx": shard_idx, "tok_seen": tok_seen, "best_val_ppl": round(best_ppl, 3), "alpha_t": round(alpha_t, 3)},
                        )
        if step >= total_steps:
            break

    streamer.close()
    print("\n  [100% Autonomous «Горыныч v8-0.5B» Live Generations]", flush=True)
    for pr in [
        "The most important scientific discovery of the twentieth century was",
        "In computer science, a hash table is a data structure that",
    ]:
        print("   >", repr(greedy_generate(model, tok, pr, max_new=40, device=device)), flush=True)
    print(f"\nDONE! Best Val PPL = {best_ppl:.2f} | Saved 1:1 MLX-compatible checkpoint -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
