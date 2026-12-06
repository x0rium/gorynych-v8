#!/usr/bin/env python3
"""Showdown 26: 2026 Frontier Arena — «Горыныч v6 (mHC + Cayley-K12b + Titans-K13 + BSA)» vs «DeepSeek-V4-Mini (MLA + mHC + Engram)»!

Replaces ancient Llama-3 with the exact 2026 DeepSeek-V4 architectural baseline on identical seed=2026,
identical 16.4M FineWeb-Edu tokens (T=1024, 2000 steps), identical MuonAdamW optimizer, identical 45.5M active budget:
  - Part A (--part a): 45.5M FineWeb-Edu LM (Val@1K/2K/4K/8K, decode tok/s @ 1K & 8K, NIAH 512..8K, 200-Q Zero-Shot IQ)
  - Part B (--part b): Pure S_4 Group State-Tracking (L=32 -> 512, 16x extrapolation!) + Overloaded MQAR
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
import numpy as np
from mlx.utils import tree_flatten

from benchmarks.bench_deltaproduct_mtp import bench_decode_tps
from benchmarks.train_iq_v5 import eval_windows, load_or_tokenize_fineweb
from eval_iq import eval_needle_haystack, run_full_iq_suite
from hydra_omega import Gorynych, GorynychConfig, MuonAdamW
from hydra_omega.baselines import DeepSeekV4Config, DeepSeekV4Mini, HNetConfig, HNetGorynych


def run_lm_model(tag: str, label: str, model, tr: np.ndarray, va: np.ndarray, enc, steps: int, batch_size: int, seq_len: int, peak_lr: float, iq_limit: int, stiefel: bool = False):
    model.set_dtype(mx.bfloat16)
    tot_p = sum(v.size for _, v in tree_flatten(model.parameters()))
    ple_p = sum(v.size for _, v in tree_flatten(model.ple.parameters())) if getattr(model, "ple", None) is not None else 0
    mtp_p = sum(v.size for h in getattr(model, "mtp", []) for _, v in tree_flatten(h.parameters()))
    jepa_p = sum(v.size for _, v in tree_flatten(model.jepa.parameters())) if getattr(model, "jepa", None) is not None else 0
    # Compute exact per-token active backbone params (for FineGrainedSparseMoE, only top_k/E routed experts are active!)
    inactive_moe_p = 0
    for layer in getattr(model, "layers", []):
        moe = getattr(layer, "moe", None)
        if moe is not None and hasattr(moe, "w_gu"):
            routed_tot = moe.w_gu.size + moe.w_down.size
            inactive_moe_p += int(routed_tot * (moe.n_experts - moe.top_k) / moe.n_experts)
    bb_tot = tot_p - ple_p - mtp_p - jepa_p
    bb_act = bb_tot - inactive_moe_p

    print(f"\n{'='*94}", flush=True)
    print(f"  {label}", flush=True)
    print(
        f"  Active: {bb_act/1e6:.2f}M (Total BB: {bb_tot/1e6:.2f}M) | MTP: {mtp_p/1e6:.2f}M | JEPA(train-only): {jepa_p/1e6:.2f}M | Engram/PLE: {ple_p/1e6:.2f}M | Stiefel={stiefel}",
        flush=True,
    )
    print(f"{'='*94}", flush=True)

    opt = MuonAdamW(model, lr=peak_lr, weight_decay=0.01, stiefel_manifold=stiefel)

    is_hnet = hasattr(model, "forward_with_aux")
    has_mtp = getattr(model, "mtp", None) is not None and len(model.mtp) > 0
    has_jepa = getattr(model, "jepa", None) is not None
    if is_hnet:
        def loss_fn(m, seq_full):
            lg, _, r_loss, _ = m.forward_with_aux(seq_full[:, :-1], None)
            return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), seq_full[:, 1:])) + m.cfg.ratio_loss_weight * r_loss
    elif has_mtp:
        def loss_fn(m, seq_full):
            return m.loss_with_mtp(seq_full, mtp_lambda=0.3)
    elif has_jepa:
        def loss_fn(m, seq_full):
            return m.loss_with_jepa(seq_full[:, :-1], seq_full[:, 1:])
    else:
        def loss_fn(m, seq_full):
            lg, _ = m(seq_full[:, :-1])
            return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), seq_full[:, 1:]))

    lg_fn = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def raw_step(seq_full, lr_arr):
        l, g = lg_fn(model, seq_full)
        opt.update(model, g, lr=lr_arr)
        return l

    step_fn = mx.compile(raw_step, inputs=state, outputs=state)
    extra_toks = (len(model.mtp) + 1) if has_mtp else 1
    n_avail = (len(tr) - extra_toks) // seq_len
    rng = np.random.default_rng(2026)
    win_order = rng.permutation(n_avail)
    warm = max(50, min(200, steps // 10))

    zlr = mx.array(0.0, dtype=mx.float32)
    for _ in range(2):
        sd = np.stack([tr[i * seq_len : i * seq_len + seq_len + extra_toks] for i in range(batch_size)], axis=0)
        mx.eval(step_fn(mx.array(sd, dtype=mx.int32), zlr), state)
    opt._step[0] = mx.array(0.0, dtype=mx.float32)
    mx.synchronize()

    t0 = time.perf_counter()
    ptr = 0
    ema = None
    has_moe_bal = hasattr(model, "update_moe_biases") and getattr(getattr(model, "cfg", None), "moe_balance", False)
    for st in range(1, steps + 1):
        idxs = []
        for _ in range(batch_size):
            if ptr >= len(win_order):
                win_order = rng.permutation(n_avail)
                ptr = 0
            idxs.append(int(win_order[ptr]) * seq_len)
            ptr += 1
        seqs = np.stack([tr[o : o + seq_len + extra_toks] for o in idxs], axis=0)
        lr = peak_lr * (st / warm) if st < warm else peak_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
        sb = mx.array(seqs, dtype=mx.int32)
        loss = step_fn(sb, mx.array(lr, dtype=mx.float32))
        mx.eval(loss, state)
        if has_moe_bal and (st % 16 == 0):
            model.update_moe_biases(sb[:1, :seq_len], gamma=0.01)
        lv = float(loss.item())
        ema = lv if ema is None else (0.95 * ema + 0.05 * lv)
        if st % 500 == 0 or st == steps:
            mx.synchronize()
            dt = time.perf_counter() - t0
            tok_seen = st * batch_size * seq_len
            vl = eval_windows(model, va, seq_len, 24)
            extra = ""
            if is_hnet:
                _, _, _, fr = model.forward_with_aux(mx.array(va[:seq_len][None], dtype=mx.int32), None)
                mx.eval(fr)
                extra = f" | bnd={float(fr.item())*100:4.1f}%"
            print(
                f"  step {st:4d}/{steps} ({tok_seen/1e6:5.1f}M tok) | tr_ema={ema:.4f} "
                f"| val@1K={vl:.4f} (ppl {math.exp(vl):6.2f}) | {tok_seen/dt/1e3:5.1f}k tok/s | {dt:5.1f}s{extra}",
                flush=True,
            )

    dt_tot = time.perf_counter() - t0
    train_ktps = (steps * batch_size * seq_len) / dt_tot / 1e3
    v1k = eval_windows(model, va, 1024, 24)
    v2k = eval_windows(model, va, 2048, 12)
    v4k = eval_windows(model, va, 4096, 8)
    v8k = eval_windows(model, va, 8192, 4)
    dec_tps = bench_decode_tps(model)
    print(f"  [Extrapolation] 1K: {math.exp(v1k):.2f} | 2K: {math.exp(v2k):.2f} | 4K: {math.exp(v4k):.2f} | 8K: {math.exp(v8k):.2f} | decode={dec_tps:.1f} tok/s", flush=True)
    if getattr(getattr(model, "cfg", None), "value_residual", False) and hasattr(model, "layers"):
        vr_lams = [round(float(mx.mean(mx.sigmoid(l.memory.v_res_logit)).item()), 3) for l in model.layers if getattr(l.memory, "v_res_logit", None) is not None]
        x0_sc = [round(float(l.x0_scale.item()), 3) for l in model.layers if getattr(l, "x0_scale", None) is not None]
        extra_g = ""
        if getattr(model, "attn_res_blocks", None):
            ar_g = [round(float(b.g.item()), 3) for b in model.attn_res_blocks]
            extra_g += f" | AttnRes_g={ar_g}"
        if hasattr(model, "inkling_gates"):
            ik_g = [round(float(mx.mean(mx.abs(mx.tanh(ig.gate))).item()), 3) for ig in model.inkling_gates]
            extra_g += f" | InklingGate={ik_g}"
        print(f"  [Learned Gates] VRes lambda={vr_lams} | x0_scale={x0_sc}{extra_g}", flush=True)
    if has_jepa:
        h_diag, _ = model.forward_hidden(mx.array(va[:seq_len][None], dtype=mx.int32))
        lj, lp, ls = model.jepa(h_diag)
        z_diag = model.jepa.proj(model.jepa.norm(h_diag)).astype(mx.float32)
        z_std = float(mx.std(z_diag).item())
        mx.eval(lj, lp, ls)
        print(
            f"  [LeJEPA Diagnostics] total={float(lj.item()):.3f} | pred_mse={float(lp.item()):.3f} "
            f"| sigreg={float(ls.item()):.3f} | z_std={z_std:.3f}",
            flush=True,
        )
    if getattr(getattr(model, "cfg", None), "n_loops", 1) > 1:
        # Test dynamic Inkling/varloop test-time depth extrapolation (K=1, K=2, K=3)!
        k_scores = []
        for k_eval in (1, 2, 3):
            tot_l = 0.0
            for wi in range(12):
                sq = mx.array(va[wi * 1024 : wi * 1024 + 1025][None], dtype=mx.int32)
                lg_k, _ = model(sq[:, :-1], None, n_loops=k_eval)
                l_k = mx.mean(nn.losses.cross_entropy(lg_k.astype(mx.float32), sq[:, 1:]))
                mx.eval(l_k)
                tot_l += float(l_k.item())
            k_scores.append(f"K={k_eval}:{math.exp(tot_l / 12):.2f}")
        print(f"  [VarLoop Test-Time Depth @ 1K] {' | '.join(k_scores)}", flush=True)
    if has_mtp and hasattr(model, "benchmark_speculative_decode"):
        sp = model.benchmark_speculative_decode([int(v) for v in va[:128].tolist()], n_tokens=128)
        print(
            f"  [MTP-2 SpecDecode] base={sp['base_tps']:.1f} -> spec={sp['spec_tps']:.1f} tok/s "
            f"({sp['speedup']:.2f}x, K={sp['draft_k']}, acc={sp['mean_accept']:.2f}, exact={sp['exact_match']})",
            flush=True,
        )

    iq = run_full_iq_suite(model, enc, limit=iq_limit, label=label) if iq_limit > 0 else {}
    eval_needle_haystack(model, enc)

    del model, opt
    mx.clear_cache()
    return dict(
        tag=tag, label=label, active_m=bb_act / 1e6, train_ktps=train_ktps, dec_tps=dec_tps,
        v1k=v1k, ppl1k=math.exp(v1k), ppl2k=math.exp(v2k), ppl4k=math.exp(v4k), ppl8k=math.exp(v8k), iq=iq,
    )


def run_part_a(variants: list[str], steps: int = 2000, batch_size: int = 8, seq_len: int = 1024, lr: float = 2.5e-3, iq_limit: int = 200, stiefel: bool = False):
    ckpt_dir = OMEGA_DIR / "checkpoints" / "fineweb_edu"
    tr, va, enc = load_or_tokenize_fineweb(ckpt_dir)
    V = enc.n_vocab

    results = []
    for v in variants:
        mx.random.seed(2026)
        if v == "deepseek_v4_mini":
            cfg = DeepSeekV4Config.mini_45m(vocab_size=V)
            model = DeepSeekV4Mini(cfg)
            lbl = "DeepSeek-V4-Mini (MLA + 4-stream Sinkhorn mHC + Layer-2 Engram/PLE + SwiGLU)"
        elif v == "gorynych_v6_hybrid_mhc":
            cfg = GorynychConfig.gorynych_45m(vocab_size=V)
            cfg.key_expand = 2
            cfg.givens_layers = (1, 5)
            cfg.mhc_streams = 4
            model = Gorynych(cfg)
            lbl = "Gorynych v6 Hybrid + mHC (4x DN DK=128 + 2x Cayley SO(d) + 2x BSA + 4-stream mHC)"
        elif v == "gorynych_v6_trinity_mhc":
            cfg = GorynychConfig.gorynych_45m(vocab_size=V)
            cfg.key_expand = 2
            cfg.givens_layers = (1,)
            cfg.titans_layers = (5,)
            cfg.titans_hidden_mult = 1.0
            cfg.titans_chunk_size = 16
            cfg.titans_momentum = True
            cfg.mhc_streams = 4
            model = Gorynych(cfg)
            lbl = "Gorynych v6 Trinity + mHC (4x DN + 1x Cayley-K12b + 1x Titans-K13 + 2x BSA + 4-stream mHC)"
        elif v == "gorynych_v6_v2_mhc":
            cfg = GorynychConfig.gorynych_45m(vocab_size=V)
            cfg.mhc_streams = 4
            model = Gorynych(cfg)
            lbl = "Gorynych v2 + mHC (6x DN DK=128 + 2x BSA + 4-stream Sinkhorn mHC + PLE)"
        elif v == "hnet_v6":
            cfg = HNetConfig.hnet_45m(vocab_size=V)
            cfg.mhc_streams = 1
            model = HNetGorynych(cfg)
            lbl = "Showdown 28 H-Net Gorynych v6 (2E + 6C@0.5T[Cayley+BSA] + 2D, 10L @ <8L FLOPs)"
        elif v == "hnet_v6_mhc":
            cfg = HNetConfig.hnet_45m(vocab_size=V)
            cfg.mhc_streams = 4
            model = HNetGorynych(cfg)
            lbl = "Showdown 28 H-Net Gorynych v6 + mHC (2E + 6C@0.5T[Cayley+BSA+mHC] + 2D, 10L @ <8L FLOPs)"
        elif v == "gorynych_v6_trinity_vres":
            cfg = GorynychConfig.gorynych_45m(vocab_size=V)
            cfg.key_expand = 2
            cfg.givens_layers = (1,)
            cfg.titans_layers = (5,)
            cfg.titans_hidden_mult = 1.0
            cfg.titans_chunk_size = 16
            cfg.titans_momentum = True
            cfg.mhc_streams = 4
            cfg.value_residual = True
            cfg.x0_residual = True
            model = Gorynych(cfg)
            lbl = "Showdown 30A Gorynych v6 Trinity + mHC + VRes + x0 (Zero-FLOP ResFormer + x0_residual)"
        elif v == "gorynych_v6_trinity_vres_mtp":
            cfg = GorynychConfig.gorynych_45m(vocab_size=V)
            cfg.key_expand = 2
            cfg.givens_layers = (1,)
            cfg.titans_layers = (5,)
            cfg.titans_hidden_mult = 1.0
            cfg.titans_chunk_size = 16
            cfg.titans_momentum = True
            cfg.mhc_streams = 4
            cfg.value_residual = True
            cfg.x0_residual = True
            cfg.n_mtp_heads = 2
            model = Gorynych(cfg)
            lbl = "Showdown 30B Gorynych v6.5 Trinity + mHC + VRes + x0 + MTP-2 (Full Stack + SpecDecode)"
        elif v == "gorynych_v6_hybrid_vres_mtp":
            cfg = GorynychConfig.gorynych_45m(vocab_size=V)
            cfg.key_expand = 2
            cfg.givens_layers = (1, 5)
            cfg.mhc_streams = 4
            cfg.value_residual = True
            cfg.x0_residual = True
            cfg.n_mtp_heads = 2
            model = Gorynych(cfg)
            lbl = "Showdown 30C Gorynych v6.5 Hybrid + mHC + VRes + x0 + MTP-2 (Full Stack + SpecDecode)"
        elif v == "gorynych_v7_canon":
            cfg = GorynychConfig.gorynych_v65_45m(vocab_size=V, n_mtp_heads=0)
            cfg.canon_conv = True
            model = Gorynych(cfg)
            lbl = "Showdown 31A Gorynych v7-Canon (v6.5 Trinity + mHC + VRes + x0 + Allen-Zhu Canon-AC)"
        elif v == "gorynych_v7_canon_mtp":
            cfg = GorynychConfig.gorynych_v65_45m(vocab_size=V, n_mtp_heads=2)
            cfg.canon_conv = True
            model = Gorynych(cfg)
            lbl = "Showdown 31C Gorynych v7 Flagship (Trinity + mHC + VRes + x0 + Canon-AC + MTP-2)"
        elif v == "gorynych_v7_sparse":
            cfg = GorynychConfig.gorynych_v65_45m(vocab_size=V, n_mtp_heads=0)
            cfg.canon_conv = True
            cfg.sparse_moe = True
            cfg.sparse_pade_glu = True
            cfg.n_experts = 16
            cfg.top_k = 2
            cfg.sparse_expert_dim = 256
            cfg.sparse_shared_dim = 256
            cfg.shared_ffn_dim = 0
            model = Gorynych(cfg)
            lbl = "Showdown 31B Gorynych v7 Sparse Padé-SwiGLU MoE (90M-A45M + Canon-AC + VRes + x0 + mHC)"
        elif v == "gorynych_v7_sparse_mtp":
            cfg = GorynychConfig.gorynych_v65_45m(vocab_size=V, n_mtp_heads=2)
            cfg.canon_conv = True
            cfg.sparse_moe = True
            cfg.sparse_pade_glu = True
            cfg.n_experts = 16
            cfg.top_k = 2
            cfg.sparse_expert_dim = 256
            cfg.sparse_shared_dim = 256
            cfg.shared_ffn_dim = 0
            model = Gorynych(cfg)
            lbl = "Showdown 31C Gorynych v7 Flagship (90M-A45M Sparse Padé-MoE + Canon-AC + VRes + x0 + mHC + MTP-2)"
        elif v == "gorynych_v7_attnres":
            cfg = GorynychConfig.gorynych_v7_45m(vocab_size=V, n_mtp_heads=0)
            cfg.x0_residual = False
            cfg.attn_res = True
            model = Gorynych(cfg)
            lbl = "Showdown 32A Gorynych v7 + Block AttnRes (Inkling/Kimi Depth Attention Residuals, 8L flat)"
        elif v == "gorynych_v7_inkling_loop":
            cfg = GorynychConfig.gorynych_v7_45m(vocab_size=V, n_mtp_heads=0)
            cfg.x0_residual = False
            cfg.attn_res = True
            cfg.n_prelude = 2
            cfg.n_coda = 2
            cfg.n_loops = 2
            cfg.inkling_loop = True
            model = Gorynych(cfg)
            lbl = "Showdown 32B Gorynych v7 Inkling-Looped (2P + 2x4C + 2D = 12L from 8L + CrossPass + AttnRes)"
        elif v == "gorynych_v7_jepa":
            cfg = GorynychConfig.gorynych_v7_45m(vocab_size=V, n_mtp_heads=0)
            cfg.x0_residual = False
            cfg.use_jepa = True
            cfg.jepa_dim = 256
            cfg.jepa_horizons = (2, 4, 8)
            cfg.jepa_sigreg_weight = 0.05
            cfg.jepa_lambda = 0.20
            model = Gorynych(cfg)
            lbl = "Showdown 33A Gorynych v7 + Causal LeJEPA (SIGReg, h=(2,4,8), lam=0.20, 0 infer cost)"
        elif v == "gorynych_v7_loop_jepa":
            cfg = GorynychConfig.gorynych_v7_looped_45m(vocab_size=V, n_mtp_heads=0)
            cfg.use_jepa = True
            cfg.jepa_dim = 256
            cfg.jepa_horizons = (2, 4, 8)
            cfg.jepa_sigreg_weight = 0.05
            cfg.jepa_lambda = 0.20
            model = Gorynych(cfg)
            lbl = "Showdown 33B Gorynych v7 Inkling-Looped + Causal LeJEPA (12L from 8L + SIGReg, 0 infer cost)"
        elif v == "gorynych_v7_jepa_v2":
            cfg = GorynychConfig.gorynych_v7_45m(vocab_size=V, n_mtp_heads=0)
            cfg.x0_residual = False
            cfg.use_jepa = True
            cfg.jepa_dim = 256
            cfg.jepa_horizons = (2, 4, 8)
            cfg.jepa_sigreg_weight = 0.05
            cfg.jepa_lambda = 0.15
            model = Gorynych(cfg)
            lbl = "Showdown 33C Gorynych v7 + Decoupled Cosine LeJEPA v2 (SIGReg N(0,I) target, sg(tgt), lam=0.15)"
        elif v == "gorynych_v8_symtopk":
            cfg = GorynychConfig.gorynych_v8_45m(vocab_size=V, n_mtp_heads=0)
            model = Gorynych(cfg)
            lbl = "Showdown 37A Gorynych v8 (DeltaNet + Cayley + Titans + K15 Exact Flash-TopK K=16, NO RoPE!)"
        elif v == "gorynych_v8_fprm":
            cfg = GorynychConfig.gorynych_v8_45m(vocab_size=V, n_mtp_heads=0)
            cfg.attn_res = True
            cfg.n_prelude = 2
            cfg.n_coda = 2
            cfg.n_loops = 2
            cfg.inkling_loop = True
            cfg.fprm_contractive = True
            model = Gorynych(cfg)
            lbl = "Showdown 37B Gorynych v8 FPRM-Hydra (K15 Flash-TopK + FPRM-Damped Fixed-Point 12L from 8L)"
        else:
            raise ValueError(f"Unknown variant: {v}")
        results.append(run_lm_model(v, lbl, model, tr, va, enc, steps, batch_size, seq_len, lr, iq_limit, stiefel=stiefel))

    print("\n" + "=" * 106, flush=True)
    print("  SHOWDOWN 26A SUMMARY — 2026 FRONTIER ARENA (16.4M FineWeb-Edu, T=1024, seed=2026, MuonAdamW)", flush=True)
    print("=" * 106, flush=True)
    for r in results:
        iq = r["iq"]
        print(
            f"  {r['tag']:24s} | Act={r['active_m']:4.1f}M | {r['train_ktps']:4.1f}k tr / {r['dec_tps']:5.1f} dec "
            f"| 1K={r['ppl1k']:5.2f} 2K={r['ppl2k']:5.2f} 4K={r['ppl4k']:5.2f} 8K={r['ppl8k']:5.2f} "
            f"| HS={iq.get('hellaswag',0):4.1f}% AE={iq.get('arc_easy',0):4.1f}% AC={iq.get('arc_challenge',0):4.1f}% PIQA={iq.get('piqa',0):4.1f}%",
            flush=True,
        )
    return results


def run_part_b(steps: int = 4000, lr: float = 4e-3):
    from benchmarks.bench_givens_so import build_sn_tables, eval_state_task, sample_s5_batch

    mul4, n4 = build_sn_tables(4)
    sampler = lambda rng, B, L: sample_s5_batch(rng, mul4, B, L)
    print(f"\n{'='*100}", flush=True)
    print(f"  SHOWDOWN 26B — S_4 Non-Abelian Group (3L, D=128, trained on L=32 -> 16x L=512!): DeepSeek-V4 vs Gorynych v6", flush=True)
    print(f"{'='*100}", flush=True)

    for tag, build_fn in [
        (
            "DeepSeek-V4-Mini (MLA+mHC)",
            lambda: DeepSeekV4Mini(DeepSeekV4Config(
                vocab_size=n4, d_model=128, n_layers=3, n_heads=4,
                kv_lora_rank=32, q_lora_rank=64, qk_nope_head_dim=24, qk_rope_head_dim=8, v_head_dim=32,
                ffn_hidden_dim=256, mhc_streams=4, ple_layer=-1, tie_embeddings=False,
            )),
        ),
        (
            "Gorynych v6 (Hybrid-Cayley+mHC)",
            lambda: Gorynych(GorynychConfig(
                vocab_size=n4, d_model=128, n_layers=3, n_heads=4, key_expand=1, swa_every=0,
                ple_layer=-1, n_experts=8, top_k=2, shared_ffn_dim=256, moe_balance=True,
                gated_decay=True, signed_keys=True, tie_embeddings=False, conv_taps=(0, 1, 2, 4),
                householder=True, n_householder=2, givens_layers=(1,), givens_cayley=True, mhc_streams=4,
            )),
        ),
    ]:
        mx.random.seed(2026)
        m = build_fn()
        mx.eval(m.parameters())
        np_tot = sum(v.size for _, v in tree_flatten(m.parameters()))
        opt = MuonAdamW(m, lr=lr, weight_decay=0.01)
        lg_fn = nn.value_and_grad(m, lambda mod, xb, yb: mx.mean(nn.losses.cross_entropy(mod(xb)[0].astype(mx.float32), yb)))
        state = [m.state, opt.state]
        step_fn = mx.compile(lambda xb, yb, lra: (lambda r: (opt.update(m, r[1], lr=lra), r[0])[1])(lg_fn(m, xb, yb)), inputs=state, outputs=state)
        rng = np.random.default_rng(2026)
        t0 = time.perf_counter()
        for st in range(1, steps + 1):
            xb, yb = sampler(rng, 64, 32)
            cur_lr = lr * (st / 400) if st < 400 else lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - 400) / max(1, steps - 400))))
            loss = step_fn(mx.array(xb, dtype=mx.int32), mx.array(yb, dtype=mx.int32), mx.array(cur_lr, dtype=mx.float32))
            mx.eval(loss, state)
        res = []
        for L in (32, 64, 128, 256, 512):
            a, tl = eval_state_task(m, sampler, L, 4 if L >= 256 else 8, 32)
            res.append(f"L{L}={a:5.1f}%({tl:5.1f}%)")
        print(f"  {tag:32s} | {np_tot/1e3:5.1f}K | loss={float(loss.item()):.4f} | " + " | ".join(res) + f" | {time.perf_counter()-t0:.1f}s", flush=True)
        del m, opt
        mx.clear_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "both"], default="both")
    ap.add_argument("--variants", type=str, default="deepseek_v4_mini,gorynych_v6_hybrid_mhc,gorynych_v6_trinity_mhc")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--iq-limit", type=int, default=200)
    ap.add_argument("--stiefel", action="store_true")
    args = ap.parse_args()

    if args.part in ("b", "both"):
        run_part_b()
    if args.part in ("a", "both"):
        run_part_a([v.strip() for v in args.variants.split(",") if v.strip()], steps=args.steps, iq_limit=args.iq_limit, stiefel=args.stiefel)


if __name__ == "__main__":
    main()
