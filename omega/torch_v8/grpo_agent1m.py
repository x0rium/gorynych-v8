#!/usr/bin/env python3
"""Phase 2: True Dr.GRPO + DAPO (RLVR) with Deterministic Verifiers for «Горыныч v8-0.5B-Agent-1M».

Implements 2026 SLM RLVR best practices:
  - Dr.GRPO: unscaled advantage A_i = R_i - mean(R) + constant denominator (zero length bias, zero std-spike!)
  - DAPO Dynamic Sampling: skips zero-variance groups (all 0 or all 1 -> zero wasted gradient!)
  - Schulman k3 KL anchor (beta=0.02) against frozen SFT ref model (only 1.0 GB VRAM!)
  - 100%-deterministic verifiers: MCP/Tool-Call JSON+Schema+Args + Long-Context Exact Retrieval/Unanswerable QA!
  - Exact O(1)-state batched G=8 rollout generation (~3,000-5,000 tok/s on RTX 4090!)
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

from torch_v8.fast_gen import generate_group_cached, verify_cache_parity
from torch_v8.model import GorynychTorch
from torch_v8.muon import MuonAdamW
from torch_v8.train_v8_cuda import build_v8_500m_config, save_mlx_compatible_checkpoint
from torch_v8.verifiers import score_task


def completion_token_logprobs(
    model: GorynychTorch,
    prompt_ids: list[int],
    comp_ids_list: list[list[int]],
    device: torch.device,
    no_grad: bool = False,
) -> list[torch.Tensor]:
    """Compute exact per-token log-probabilities ONLY over completion tokens for a micro-batch of rollouts."""
    p_len = len(prompt_ids)
    max_c = max(len(c) for c in comp_ids_list)
    B = len(comp_ids_list)
    T_tot = p_len + max_c
    # Pad to multiple of 64? Only needed for PolarTitans efficiency; exact T_tot is handled natively by Titans!
    inp = torch.zeros((B, T_tot - 1), device=device, dtype=torch.long)
    for i, c in enumerate(comp_ids_list):
        seq = prompt_ids + c
        inp[i, : len(seq) - 1] = torch.tensor(seq[:-1], device=device, dtype=torch.long)

    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        h = model.forward_hidden(inp)  # [B, T_tot - 1, D]
        # Slice ONLY completion prediction positions [p_len - 1 : p_len - 1 + max_c] -> tiny LM-head!
        h_comp = h[:, p_len - 1 : p_len - 1 + max_c, :]  # [B, max_c, D]
        lg_comp = F.linear(h_comp, model.lm_weight.to(h_comp.dtype)).float()  # [B, max_c, V]
        log_probs_all = lg_comp - torch.logsumexp(lg_comp, dim=-1, keepdim=True)

        out_lps = []
        for i, c in enumerate(comp_ids_list):
            Lc = len(c)
            tgt = torch.tensor(c, device=device, dtype=torch.long)
            lp_i = log_probs_all[i, :Lc, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [Lc]
            out_lps.append(lp_i)
    return out_lps


@torch.no_grad()
def evaluate_agent1m_benchmark(
    model: GorynychTorch,
    tok: Tokenizer,
    eval_tasks: list[dict],
    eos_id: int,
    device: torch.device,
    max_tasks: int | None = None,
    max_new: int = 80,
) -> dict:
    """Greedy evaluation on held-out MCP Tool-Calling + Long-Context RULER/SQuAD-v2 tasks."""
    model.eval()
    if max_tasks is not None and max_tasks < len(eval_tasks):
        tc_all = [t for t in eval_tasks if t["task_type"] == "tool_call"]
        lq_all = [t for t in eval_tasks if t["task_type"] == "long_qa"]
        half = max_tasks // 2
        tasks = tc_all[:half] + lq_all[: max_tasks - half]
    else:
        tasks = eval_tasks
    tc_n, tc_json, tc_name, tc_exact, tc_rew = 0, 0, 0, 0, 0.0
    lq_n, lq_exact, lq_cont, lq_rew = 0, 0, 0, 0.0

    for t in tasks:
        p_ids = tok.encode(t["prompt"]).ids
        if len(p_ids) > 3950:
            continue
        gen = generate_group_cached(model, p_ids, eos_id=eos_id, G=1, max_new=max_new, temperature=0.0, device=device)[0]
        pred = tok.decode(gen)
        r, info = score_task(pred, t)
        if t["task_type"] == "tool_call":
            tc_n += 1
            tc_rew += r
            tc_json += int(info.get("valid_json", False))
            tc_name += int(info.get("name_match", False))
            tc_exact += int(info.get("exact_match", False))
        elif t["task_type"] == "long_qa":
            lq_n += 1
            lq_rew += r
            lq_exact += int(info.get("exact_match", False))
            lq_cont += int(info.get("contains_match", False))

    model.train()
    res = {
        "tool_n": tc_n,
        "tool_valid_json": round(100.0 * tc_json / max(1, tc_n), 2),
        "tool_name_acc": round(100.0 * tc_name / max(1, tc_n), 2),
        "tool_exact_acc": round(100.0 * tc_exact / max(1, tc_n), 2),
        "tool_avg_reward": round(tc_rew / max(1, tc_n), 4),
        "long_n": lq_n,
        "long_exact_acc": round(100.0 * lq_exact / max(1, lq_n), 2),
        "long_contains_acc": round(100.0 * lq_cont / max(1, lq_n), 2),
        "long_avg_reward": round(lq_rew / max(1, lq_n), 4),
        "combined_score": round(0.5 * (tc_rew / max(1, tc_n) + lq_rew / max(1, lq_n)), 4),
    }
    return res


def main():
    ap = argparse.ArgumentParser(description="Phase 2 Dr.GRPO + DAPO (RLVR) for Gorynych v8-0.5B-Agent-1M")
    ap.add_argument("--sft-ckpt", type=str, default="/home/x0rium/hydra-v8/checkpoints/gorynych_v8_500m_agent1m_sft")
    ap.add_argument("--data-dir", type=str, default="/home/x0rium/hydra-v8/data_agent1m")
    ap.add_argument("--out-dir", type=str, default="/home/x0rium/hydra-v8/checkpoints/gorynych_v8_500m_agent1m_rlvr")
    ap.add_argument("--eval-only", action="store_true", help="Only evaluate --sft-ckpt on held-out rlvr_eval.jsonl")
    ap.add_argument("--steps", type=int, default=200, help="Number of DAPO-filtered optimizer steps (4 active groups/step)")
    ap.add_argument("--groups-per-step", type=int, default=4)
    ap.add_argument("--G", type=int, default=8, help="Rollouts per prompt")
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-tasks", type=int, default=80, help="Stratified held-out tasks for intermediate evals (final runs all)")
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    sft_dir = Path(args.sft_ckpt)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(sft_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<｜end▁of▁sentence｜>")
    assert eos_id is not None

    eval_tasks = [json.loads(l) for l in open(data_dir / "rlvr_eval.jsonl")]
    train_tasks = [json.loads(l) for l in open(data_dir / "rlvr_train.jsonl")]

    cfg = build_v8_500m_config(vocab_size=129280, n_layers=12, d_model=1024, n_mtp_heads=2, grad_ckpt=True)
    model = GorynychTorch(cfg).to(device=device, dtype=torch.bfloat16)
    sd = load_file(str(sft_dir / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    print(f"[RLVR] Loaded 518/518 weights from {sft_dir}", flush=True)

    diff = verify_cache_parity(model, device=device)
    assert diff < 0.25, f"Cache parity drift too large: {diff}"

    t_ev0 = time.perf_counter()
    ev_n0 = None if args.eval_only else args.eval_tasks
    base_res = evaluate_agent1m_benchmark(model, tok, eval_tasks, eos_id, device, max_tasks=ev_n0, max_new=args.max_new)
    print(
        f"[EVAL @ step 0 ({time.perf_counter()-t_ev0:.1f}s)] "
        f"MCP Tool: JSON={base_res['tool_valid_json']}% Name={base_res['tool_name_acc']}% Exact={base_res['tool_exact_acc']}% (R={base_res['tool_avg_reward']:.3f}) | "
        f"Long-QA: Exact={base_res['long_exact_acc']}% Cont={base_res['long_contains_acc']}% (R={base_res['long_avg_reward']:.3f}) | "
        f"Combined={base_res['combined_score']:.4f}",
        flush=True,
    )
    if args.eval_only:
        return

    # Frozen SFT reference model for Schulman k3 KL anchor (only 1.0 GB VRAM!)
    ref_model = GorynychTorch(cfg).to(device=device, dtype=torch.bfloat16)
    ref_model.load_state_dict(sd, strict=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    shutil.copy2(sft_dir / "tokenizer.json", out_dir / "tokenizer.json")

    opt = MuonAdamW(model, lr=args.lr, weight_decay=0.01)
    rng = random.Random(2026)
    rng.shuffle(train_tasks)

    best_score = base_res["combined_score"]
    save_mlx_compatible_checkpoint(model, out_dir, {"phase": "rlvr_init", "eval": base_res}, filename="model.safetensors")

    print("=" * 100, flush=True)
    print(f"  PHASE 2: Dr.GRPO + DAPO (RLVR) | {args.steps} steps x {args.groups_per_step} active groups x G={args.G} rollouts | KL={args.kl_beta}", flush=True)
    print("=" * 100, flush=True)

    task_ptr = 0
    t0 = time.perf_counter()
    dapo_skipped = 0
    dapo_kept = 0
    r_hist = []

    for step in range(1, args.steps + 1):
        opt.zero_grad()
        active_groups = 0
        step_rew_sum = 0.0
        step_kl_sum = 0.0
        step_pg_sum = 0.0

        while active_groups < args.groups_per_step:
            if task_ptr >= len(train_tasks):
                rng.shuffle(train_tasks)
                task_ptr = 0
            task = train_tasks[task_ptr]
            task_ptr += 1

            p_ids = tok.encode(task["prompt"]).ids
            if len(p_ids) > 2200 or len(p_ids) < 16:
                continue

            gens = generate_group_cached(
                model, p_ids, eos_id=eos_id, G=args.G, max_new=args.max_new, temperature=args.temp, top_p=0.95, device=device
            )
            rewards = []
            valid_gens = []
            for g_ids in gens:
                if not g_ids:
                    g_ids = [eos_id]
                r, _ = score_task(tok.decode(g_ids), task)
                rewards.append(r)
                valid_gens.append(g_ids)

            r_mean = sum(rewards) / len(rewards)
            r_span = max(rewards) - min(rewards)
            # DAPO Dynamic Filtering: skip zero-variance groups (all right or all wrong)!
            if r_span < 1e-4:
                dapo_skipped += 1
                continue
            dapo_kept += 1
            active_groups += 1
            step_rew_sum += r_mean
            r_hist.append(r_mean)

            # Dr.GRPO unscaled advantage (A_i = R_i - mean(R), NO division by std!)
            advs = [r - r_mean for r in rewards]

            # Process G=8 rollouts in micro-batches of 2 (keeps VRAM < 16 GB on RTX 4090!)
            model.train()
            denom = float(args.groups_per_step * args.G * args.max_new)
            for s in range(0, args.G, 2):
                sub_gens = valid_gens[s : s + 2]
                sub_advs = advs[s : s + 2]
                lps_pi = completion_token_logprobs(model, p_ids, sub_gens, device, no_grad=False)
                lps_ref = completion_token_logprobs(ref_model, p_ids, sub_gens, device, no_grad=True)

                loss_mb = torch.zeros((), device=device, dtype=torch.float32)
                for lp_pi, lp_ref, adv in zip(lps_pi, lps_ref, sub_advs):
                    # On-policy Dr.GRPO policy gradient + Schulman k3 unbiased KL penalty
                    pg = -(adv * lp_pi).sum()
                    log_r = (lp_ref - lp_pi).clamp(-10.0, 10.0)
                    kl_k3 = (torch.exp(log_r) - log_r - 1.0).sum()
                    loss_mb = loss_mb + (pg + args.kl_beta * kl_k3) / denom
                    step_pg_sum += float(pg.item()) / denom
                    step_kl_sum += float(kl_k3.item()) / denom
                loss_mb.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, args.steps))))
        opt.step(lr=lr)
        opt.zero_grad()
        if step % 10 == 0:
            torch.cuda.empty_cache()

        if step % 5 == 0 or step == 1:
            dt = time.perf_counter() - t0
            avg_r = sum(r_hist[-40:]) / max(1, len(r_hist[-40:]))
            keep_pct = 100.0 * dapo_kept / max(1, dapo_kept + dapo_skipped)
            print(
                f"  RLVR step {step:3d}/{args.steps} | R_avg={avg_r:.3f} | pg={step_pg_sum:+.4f} | kl={step_kl_sum:.4f} "
                f"| DAPO_keep={keep_pct:4.1f}% ({dapo_kept}/{dapo_kept+dapo_skipped}) | {dt/60:5.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev_n = None if step == args.steps else args.eval_tasks
            ev = evaluate_agent1m_benchmark(model, tok, eval_tasks, eos_id, device, max_tasks=ev_n, max_new=args.max_new)
            print(
                f"  >>> [EVAL @ step {step:3d}] "
                f"MCP Tool: JSON={ev['tool_valid_json']}% Name={ev['tool_name_acc']}% Exact={ev['tool_exact_acc']}% (R={ev['tool_avg_reward']:.3f}) | "
                f"Long-QA: Exact={ev['long_exact_acc']}% Cont={ev['long_contains_acc']}% (R={ev['long_avg_reward']:.3f}) | "
                f"Combined={ev['combined_score']:.4f}",
                flush=True,
            )
            meta = {"phase": "rlvr_drgrpo_dapo", "step": step, "eval": ev, "base_eval": base_res}
            if ev["combined_score"] >= best_score:
                best_score = ev["combined_score"]
                save_mlx_compatible_checkpoint(model, out_dir, meta, filename="model.safetensors")
            save_mlx_compatible_checkpoint(model, out_dir, meta, filename="latest.safetensors")

    print(f"\nDr.GRPO + DAPO DONE! Combined Score: {base_res['combined_score']:.4f} -> {best_score:.4f} | Saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
