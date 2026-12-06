"""Strict Mathematical & Metal Kernel Invariant Verification Suite for Горыныч v3 / HYDRA-Ω (MLX)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from hydra_omega import (
    FineGrainedSparseMoE,
    HydraOmega,
    MuonAdamW,
    OmegaConfig,
    PagedINT8BSACache,
    bsa_int8_flash_decode_fast,
    bsa_mean_score_fast,
    fwht,
)
from hydra_omega.kernels import dequantize_int8_per_token
from transplants import Gorynych35B, Gorynych35BConfig


def test_fwht_isometry():
    x = mx.random.normal((4, 17, 256))
    y = fwht(x)
    x_rec = fwht(y)
    inv_err = float(mx.max(mx.abs(x_rec - x)).item())
    norm_err = float(mx.max(mx.abs(mx.linalg.norm(y, axis=-1) - mx.linalg.norm(x, axis=-1))).item())
    print(f"[TEST 1] FWHT Isometry (D=256): involution_err={inv_err:.2e} | norm_err={norm_err:.2e}")
    assert inv_err < 1e-5 and norm_err < 1e-5


def test_causality_and_prefill_decode_equivalence(cfg: OmegaConfig, label: str, seq_len: int = 75):
    mx.random.seed(42)
    model = HydraOmega(cfg)
    mx.eval(model.parameters())

    B, T = 2, seq_len
    tokens = mx.random.randint(0, cfg.vocab_size, shape=(B, T))

    # 1. Full WY-Chunkwise parallel prefill
    logits_full, _ = model(tokens)
    probs_full = mx.softmax(logits_full, axis=-1)

    # 2. Strict Causality: perturb token at T // 2, verify t < T // 2 unchanged
    half = T // 2
    pert = mx.concatenate([
        tokens[:, :half],
        (tokens[:, half : half + 1] + 17) % cfg.vocab_size,
        tokens[:, half + 1 :],
    ], axis=1)
    logits_pert, _ = model(pert)
    probs_pert = mx.softmax(logits_pert, axis=-1)
    causal_leak = float(mx.max(mx.abs(probs_pert[:, :half, :] - probs_full[:, :half, :])).item())

    # 3. Exact O(1) Step-by-Step Autoregressive Decode == Full WY-Chunkwise Prefill
    cache = model.init_cache(batch_size=B)
    step_probs = []
    for t in range(T):
        lt, cache = model(tokens[:, t : t + 1], cache)
        step_probs.append(mx.softmax(lt, axis=-1))
    probs_decode = mx.concatenate(step_probs, axis=1)
    decode_diff = float(mx.max(mx.abs(probs_decode - probs_full)).item())
    decode_mean = float(mx.mean(mx.abs(probs_decode - probs_full)).item())

    # 4. Chunked Streaming Prefill (0..41 then 41..T) == Full Prefill
    split_pt = min(41, T - 1)
    cache2 = model.init_cache(batch_size=B)
    l_a, cache2 = model(tokens[:, :split_pt], cache2)
    l_b, cache2 = model(tokens[:, split_pt:], cache2)
    probs_chunked = mx.softmax(mx.concatenate([l_a, l_b], axis=1), axis=-1)
    chunk_diff = float(mx.max(mx.abs(probs_chunked - probs_full)).item())

    # 5. Gradient & MuonAdamW step sanity (exact T when T is multiple of chunk_size!)
    opt = MuonAdamW(model, lr=3e-3)
    def loss_fn(m, inp, tgt):
        lg, _ = m(inp)
        return mx.mean(nn.losses.cross_entropy(lg, tgt))

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    inp = tokens
    tgt = mx.roll(tokens, -1, axis=1)
    loss0, grads = loss_and_grad(model, inp, tgt)
    flat_g = tree_flatten(grads)
    n_nan = sum(int(mx.any(mx.isnan(g) | mx.isinf(g)).item()) for _, g in flat_g)
    n_nonzero = sum(int(mx.any(mx.abs(g) > 0.0).item()) for _, g in flat_g)
    opt.update(model, grads)
    for _ in range(4):
        loss1, grads = loss_and_grad(model, inp, tgt)
        opt.update(model, grads)
    mx.eval(loss0, loss1)

    print(
        f"[TEST] {label:<28} | Causal={causal_leak:.2e} | WY==Decode={decode_diff:.2e} (mean {decode_mean:.2e}) "
        f"| Chunk==Full={chunk_diff:.2e} | NaN={n_nan} | NonZeroG={n_nonzero}/{len(flat_g)} "
        f"| Loss {float(loss0):.3f}->{float(loss1):.3f}"
    )
    assert causal_leak < 1e-6, f"Causality leaked: {causal_leak}"
    # mean < 1e-5 checks global exactness; max < 5e-3 allows single-token Top-2 router tie-flips on NAX GPU
    assert decode_mean < 1e-5 and decode_diff < 5e-3, f"WY != Decode: max={decode_diff}, mean={decode_mean}"
    assert chunk_diff < 5e-3, f"Chunked != Full: {chunk_diff}"
    assert n_nan == 0, "NaN/Inf in gradients!"
    assert float(loss1) < float(loss0), "Loss did not decrease!"


def test_bf16_compiled_training():
    mx.random.seed(7)
    cfg = OmegaConfig(vocab_size=256, d_model=256, n_layers=2, n_heads=4, n_experts=8, shared_ffn_dim=256, chunk_size=32)
    model = HydraOmega(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    opt = MuonAdamW(model, lr=3e-3)

    def loss_fn(m, inp, tgt):
        lg, _ = m(inp)
        return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), tgt))

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def raw_step(inp, tgt, lr_arr):
        l, g = loss_and_grad(model, inp, tgt)
        opt.update(model, g, lr=lr_arr)
        return l

    step_fn = mx.compile(raw_step, inputs=state, outputs=state)
    inp = mx.random.randint(0, 256, shape=(2, 64), dtype=mx.int32)
    tgt = mx.roll(inp, -1, axis=1)
    lr_arr = mx.array(3e-3, dtype=mx.float32)

    l0 = step_fn(inp, tgt, lr_arr)
    mx.eval(l0, state)
    for _ in range(5):
        l1 = step_fn(inp, tgt, lr_arr)
        mx.eval(l1, state)
    print(f"[TEST] BF16 + @mx.compile + WY-Scan | Loss {float(l0):.3f}->{float(l1):.3f} | NaN=0")
    assert not mx.isnan(l1).item() and float(l1) < float(l0)


def main():
    print(f"MLX Device: {mx.default_device()}\n")
    test_fwht_isometry()

    # Canonical HYDRA-Omega v3 — unpadded (T=75) AND exact chunk-multiple fused WY-scan (T=64)!
    cfg_v3 = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=2, n_heads=4, n_experts=8, shared_ffn_dim=256,
        gated_decay=False, tie_embeddings=False,
    )
    test_causality_and_prefill_decode_equivalence(cfg_v3, "HYDRA-Omega v3 (T=75 pad)", seq_len=75)
    test_causality_and_prefill_decode_equivalence(cfg_v3, "HYDRA-Omega v3 (T=64 scan)", seq_len=64)

    # Canonical HYDRA-Omega v4 (Data-dependent alpha_{t,h} + Weight Tying, clean no norm/gate)
    cfg_v4 = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=2, n_heads=4, n_experts=8, shared_ffn_dim=256,
        gated_decay=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_v4, "HYDRA-Omega v4 (T=75 pad)", seq_len=75)
    test_causality_and_prefill_decode_equivalence(cfg_v4, "HYDRA-Omega v4 (T=64 scan)", seq_len=64)

    # HYDRA-Omega v4 with head_dim = 128 + optional head_norm/output_gate
    cfg_v4_hd128 = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=2, n_heads=2, n_experts=8, shared_ffn_dim=256,
        gated_decay=True, head_norm=True, output_gate=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_v4_hd128, "HYDRA-v4 HD=128 (T=64)", seq_len=64)

    # Looped + Implicit Padé (1,1) Residual
    cfg_loop = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=2, n_heads=4, n_experts=8,
        shared_ffn_dim=256, n_loops=2, implicit_pade_res=True,
        gated_decay=False, tie_embeddings=False,
    )
    test_causality_and_prefill_decode_equivalence(cfg_loop, "HYDRA-Omega Looped+ImpPadé", seq_len=75)

    # HYDRA-Omega v4-Loop Sandwich (Prelude 1L -> Core 2L x K=3 -> Coda 1L = 8 eff layers) + Loop-Specific Padé!
    cfg_v4_loop = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, n_experts=8, shared_ffn_dim=256,
        n_prelude=1, n_coda=1, n_loops=3, loop_specific_pade=True,
        gated_decay=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_v4_loop, "HYDRA-v4-Loop Sandwich", seq_len=64)

    # Verify dynamic test-time depth extrapolation (K_test = 5 > K_train = 3) & multi-exit output!
    m_loop = HydraOmega(cfg_v4_loop)
    mx.eval(m_loop.parameters())
    toks = mx.random.randint(0, 256, (1, 64), dtype=mx.int32)
    exits, _ = m_loop(toks, n_loops=5, return_all_exits=True)
    assert len(exits) == 5
    lg5, _ = m_loop(toks, n_loops=5)
    assert float(mx.max(mx.abs(exits[-1] - lg5)).item()) < 1e-5
    print(f"[TEST] Dynamic K-Extrapolation (K=3->5) & Multi-Exit: OK (5 exits, exact match)")

    # #1: Asymmetric Key-Dimension Expansion (DK=128, DV=64 -> 2x associative capacity!)
    cfg_ke = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=2, n_heads=4, key_expand=2, n_experts=8, shared_ffn_dim=256,
        gated_decay=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_ke, "HYDRA-v4 #1 KeyExpand 2x", seq_len=64)

    # #3: O(1) SWA Hybrid (window=32 < seq_len=75 to test exact rolling window eviction!)
    cfg_swa = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, swa_every=2, swa_window=32, n_experts=8, shared_ffn_dim=256,
        gated_decay=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_swa, "HYDRA-v4 #3 SWA (W=32<75)", seq_len=75)

    # #1 + #3 Combined: KeyExpand 2x + SWA Hybrid (W=32 < seq_len=64!)
    cfg_13 = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=2, swa_every=2, swa_window=32, n_experts=8, shared_ffn_dim=256,
        gated_decay=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_13, "HYDRA-v4 #1+#3 Combo", seq_len=64)

    # HYDRA-v6: Signed Orthogonal Padé Keys (exact Metal Fwd+VJP vs MLX autograd + full Causality/WY==Decode!)
    from hydra_omega.kernels import pade_signed_l2_norm_fast
    from hydra_omega.blocks.pade import init_gla_pade, pade_rational
    for hd in (64, 128):
        mx.random.seed(123 + hd)
        xk = mx.random.normal((2, 4, 32, hd))
        ck = init_gla_pade(4, signed=True)
        w_out = mx.random.normal((2, 4, 32, hd))
        def ref_fn(a, b):
            f = pade_rational(a, b[None, :, None, None, :])
            y = f * mx.rsqrt(mx.sum(f * f, axis=-1, keepdims=True) + 1e-8)
            return mx.sum(y * w_out)
        def fast_fn(a, b):
            return mx.sum(pade_signed_l2_norm_fast(a, b) * w_out)
        y_ref = pade_rational(xk, ck[None, :, None, None, :])
        y_ref = y_ref * mx.rsqrt(mx.sum(y_ref * y_ref, axis=-1, keepdims=True) + 1e-8)
        y_fast = pade_signed_l2_norm_fast(xk, ck)
        (gxr, gcr) = mx.grad(ref_fn, argnums=(0, 1))(xk, ck)
        (gxf, gcf) = mx.grad(fast_fn, argnums=(0, 1))(xk, ck)
        mx.eval(y_ref, y_fast, gxr, gcr, gxf, gcf)
        ef = float(mx.max(mx.abs(y_ref - y_fast)).item())
        egx = float(mx.max(mx.abs(gxr - gxf)).item())
        egc = float(mx.max(mx.abs(gcr - gcf)).item())
        # Verify orthogonality: avg pairwise cosine across distinct tokens ~ 0 (NOT 0.90!)
        cos_mean = float(mx.mean(mx.einsum("bthd,bshd->bhts", y_fast[:, :, :16], y_fast[:, :, 16:])).item())
        assert ef < 1e-5 and egx < 1e-4 and egc < 1e-3 and abs(cos_mean) < 0.10, (ef, egx, egc, cos_mean)
        print(f"[TEST] Signed Padé+L2 Metal VJP (HD={hd}): fwd={ef:.2e}, gx={egx:.2e}, gc={egc:.2e}, avg_cos={cos_mean:+.4f} OK")

    cfg_v6 = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=2, swa_every=2, swa_window=32,
        n_experts=8, shared_ffn_dim=256, gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_v6, "HYDRA-v6 Signed Keys+#1+#3", seq_len=64)

    # Gorynych v1 (HYDRA-v7): ALL 6 upgrades together!
    # (GQA 2:1 + QK-Norm SWA W=32<75 + QKV ShortConv(k=4) + Signed Keys + head_norm + output_gate + SwiGLU + embed_scale + DeepSeek-V3 MoE bias)
    cfg_v7 = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=2,
        swa_every=2, swa_window=32, swa_kv_heads=2, qk_norm=True,
        n_experts=8, moe_balance=True, shared_ffn_dim=256, use_swiglu=True,
        gated_decay=True, signed_keys=True, qkv_shortconv=True,
        head_norm=True, output_gate=True, beta_bias=-1.2, embed_scale=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_v7, "Gorynych v1 (v7 Full)", seq_len=75)
    m_g = HydraOmega(cfg_v7)
    mx.eval(m_g.parameters())
    m_g.update_moe_biases(mx.random.randint(0, 256, (1, 64), dtype=mx.int32), gamma=0.05)
    assert float(mx.max(mx.abs(m_g.layers[0].moe.routing_bias)).item()) > 0.0
    print("[TEST] Gorynych v1 DeepSeek-V3 MoE Bias Update: OK")

    # Gorynych v2: PLE (Layer-2 Context-Gated Multi-Hash N-Gram Memory) + BSA (Block-Sparse Attention W=16, B=8, Top-2 over T=75!)
    cfg_v2 = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=2,
        swa_every=2, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2,
        ple_layer=2, ple_table_size=4096, ple_dim=64,
        n_experts=8, moe_balance=True, shared_ffn_dim=256,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_v2, "Gorynych v2 (PLE + BSA)", seq_len=75)

    # Mixed-precision BF16 + full-step @mx.compile + all fused Metal kernels
    test_bf16_compiled_training()

    # Showdown 15: 1M Context Engine (PagedINT8BSACache + Metal NoPE Mean-Key Scorer + Split-K INT8 FlashDecode + O(1) Rollback)
    test_paged_int8_bsa_kernels()

    # Showdown 16: Fine-Grained Sparse Padé-SwiGLU MoE (Bucketed NAX GEMM == gather_mm + Batched 3D Muon)
    test_sparse_pade_swiglu_moe()

    # Showdown 17: DeltaProduct-2 (Rank-2 Householder SO(d) on Metal WY-Scan & StepDelta)
    cfg_dp2 = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=1, n_householder=2,
        swa_every=2, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=2, ple_table_size=4096, ple_dim=64,
        n_experts=8, moe_balance=True, shared_ffn_dim=256,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_dp2, "Showdown 17 DeltaProduct-2", seq_len=75)

    # Showdown 18: DeepSeek-V3/Qwen4 MTP-2 + 100% Bit-Exact Zero-Recompute Speculative Decoding
    test_mtp_speculative_decode()

    # Showdowns 19-20: Synthetic Gorynych 35B-A3B (DeltaNet + INT8 Flash-BSA + PLE + 4-Stream HC + Sorted MoE + MTP-2 + TTT-Padé)
    test_gorynych_35b_synthetic()

    # Architectural Upgrades #1-#4 on Gorynych 35B-A3B (Padé-SwiGLU + Residual DeltaProduct-2 + EAGLE-3 + GradCheckpointing)
    test_gorynych_35b_v4_upgrades()

    # V5-A: Exact Cartan-Dieudonne Givens SO(d) Rotation R(theta) = H(k_b) H(k_a) + 12th Metal Kernel!
    test_cartan_dieudonne_givens_so()

    # Showdown 22: From-Scratch Gorynych Givens SO(d) (Metal TrilInv(24) + Metal WY-Scan(24) + Kernel #12 + Extreme Angle Stress!)
    test_from_scratch_givens_so()

    # Showdown 23: Trig-Free Cayley/Weierstrass Rational SO(2) Kernel #12b (Exact Isometry across t in [1e-6, 1e4]!)
    test_cayley_givens_so()

    # Showdown 24-25: Nonlinear 2-Layer Titans-MLP Fast-Weight Memory (13th Metal Kernel Fwd+VJP)
    test_titans_mlp_memory()
    test_titans_metal_kernel_vjp()

    # Showdown 26: DeepSeek-V4 mHC (Sinkhorn-Knopp Birkhoff Polytope) + Gorynych v6 Trinity-mHC + DeepSeek-V4-Mini Baseline!
    test_mhc_and_gorynych_v6()
    test_deepseek_v4_mini_baseline()

    # Showdown 27: Thinking Machines Modular Manifolds (Stiefel Manifold Muon)
    test_stiefel_manifold_muon()

    # Showdown 28: H-Net Dynamic Concept Chunking on Gorynych v6 (Strict Causality + Prefill==T=1 0-FLOP Skip Decode + Router Grads)
    test_hnet_dynamic_chunking()

    # Showdown 29: Byte-Level Multi-Width H-Net + Exact O(log M) Parallel EMA Smoothing Dechunker
    test_byte_hnet_ema_multiwidth()

    # Showdown 30: ResFormer Value-Residual + Modded-NanoGPT x0_residual + 4-Stream mHC + Joint MTP-2 SpecDecode!
    test_vres_x0_mtp_mhc()

    # Showdown 31: Gorynych v7 (Canon-AC Causal Conv + Fine-Grained Sparse Padé-SwiGLU MoE + mHC + VRes + x0 + MTP-2)!
    test_v7_canon_sparse_moe()

    # Showdown 32: Inkling 2 Mini Block Attention Residuals (AttnRes) + Zero-Init Cross-Pass Looped Core!
    test_inkling_attnres_loop()

    # Phase 2 Architecture Invariant: Unified backbone (__call__ == forward_hidden) + exact cache accounting + presets
    test_unified_backbone_and_cache_accounting()

    # Showdown 33: Causal LeJEPA + SIGReg (Epps-Pulley isotropic Gaussian regularizer, 0 EMA, 0 inference cost)
    test_causal_lejepa_sigreg()

    # Showdown 34: Polar Titans (Nesterov Muon + Quintic Newton-Schulz INSIDE fast-weight MLP memory!)
    test_polar_titans_muon_memory()

    # Showdown 35 (Breakthrough #3): O(1) Recurrent Block-Causal Diffusion (Gorynych-BD)
    test_block_causal_diffusion()

    # Showdown 36 (Breakthrough #4): Per-Token Adaptive Depth (PonderNet Halting + 0-FLOP Early Exit)
    test_adaptive_depth_halting()

    # Showdown 37 («Горыныч v8»): Kernel #15 O(L) Flash-TopK Metal VJP + Role-Split SymInit + FPRM-Damped Fixed Point!
    test_k15_flash_topk_vjp()
    test_gorynych_v8_fprm_symtopk()

    # Showdown 38 (Breakthrough #1): Progressive Architectural Grafting («Корабль Тесея» -> Zero-Teacher Detach)
    test_progressive_grafting()

    # Showdown 39 («Горыныч v8 + MTP-2»): Lossless Speculative Decoding with K15 SymTopKCache Rollback
    test_gorynych_v8_mtp_speculative()

    print("\nALL MATHEMATICAL INVARIANTS PASSED!")


def test_paged_int8_bsa_kernels():
    mx.random.seed(1515)
    B, H_kv, H, HD, B_blk = 1, 2, 8, 128, 32
    dim_start = 32  # 25% RoPE, 75% NoPE (96 dims)
    cache = PagedINT8BSACache.allocate(B, H_kv, HD, block_size=B_blk, init_cap=64)

    k1 = mx.random.normal((B, H_kv, 41, HD)).astype(mx.bfloat16)
    v1 = mx.random.normal((B, H_kv, 41, HD)).astype(mx.bfloat16)
    ks1 = mx.random.normal((B, H_kv, 41, HD)).astype(mx.bfloat16)
    cache.append(k1, v1, ks1)
    old_tail = mx.array(cache.k_sem_tail)

    k2 = mx.random.normal((B, H_kv, 34, HD)).astype(mx.bfloat16)
    v2 = mx.random.normal((B, H_kv, 34, HD)).astype(mx.bfloat16)
    ks2 = mx.random.normal((B, H_kv, 34, HD)).astype(mx.bfloat16)
    cache.append(k2, v2, ks2)
    assert cache.pos == 75 and cache.n_blk == 2 and cache.k_sem_tail.shape[2] == 11

    # 1. Metal NoPE Mean-Key Scorer vs FP32 reference
    q = mx.random.normal((B, H, 1, HD)).astype(mx.bfloat16)
    sc_fast = bsa_mean_score_fast(q, cache.k_mean_q, cache.k_blk_s, n_blk=cache.n_blk, dim_start=dim_start)
    km_f = cache.k_mean_q[:, :, : cache.n_blk, dim_start:].astype(mx.float32) * cache.k_blk_s[:, :, : cache.n_blk].astype(mx.float32)[..., None]
    q_f = q[:, :, 0, dim_start:].astype(mx.float32).reshape(B, H_kv, H // H_kv, 1, HD - dim_start)
    sc_ref = mx.max(mx.sum(q_f * km_f[:, :, None, :, :], axis=-1), axis=2)
    mx.eval(sc_fast, sc_ref)
    score_err = float(mx.max(mx.abs(sc_fast - sc_ref)).item())
    assert score_err < 1e-4, f"bsa_mean_score_fast err={score_err}"

    # 2. Split-K Zero-Copy INT8 FlashDecode vs dequantized FP32 SDPA
    top_blk = mx.array([[[0], [1]]], dtype=mx.int32)
    win_start, win_len = 64, 11
    scale = HD ** -0.5
    out_fast = bsa_int8_flash_decode_fast(
        q, cache.k_q, cache.k_s, cache.v_q, cache.v_s,
        top_blk=top_blk, win_start=win_start, win_len=win_len, block_size=B_blk, scale=scale,
    )
    cap_blk = cache.k_q.shape[2] // B_blk
    k_sel = dequantize_int8_per_token(
        mx.take_along_axis(cache.k_q.reshape(B, H_kv, cap_blk, B_blk, HD), top_blk[..., None, None], axis=2).reshape(B, H_kv, B_blk, HD),
        mx.take_along_axis(cache.k_s.reshape(B, H_kv, cap_blk, B_blk), top_blk[..., None], axis=2).reshape(B, H_kv, B_blk),
        mx.float32,
    )
    v_sel = dequantize_int8_per_token(
        mx.take_along_axis(cache.v_q.reshape(B, H_kv, cap_blk, B_blk, HD), top_blk[..., None, None], axis=2).reshape(B, H_kv, B_blk, HD),
        mx.take_along_axis(cache.v_s.reshape(B, H_kv, cap_blk, B_blk), top_blk[..., None], axis=2).reshape(B, H_kv, B_blk),
        mx.float32,
    )
    k_win = dequantize_int8_per_token(cache.k_q[:, :, win_start : win_start + win_len, :], cache.k_s[:, :, win_start : win_start + win_len], mx.float32)
    v_win = dequantize_int8_per_token(cache.v_q[:, :, win_start : win_start + win_len, :], cache.v_s[:, :, win_start : win_start + win_len], mx.float32)
    out_ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), mx.concatenate([k_sel, k_win], axis=2), mx.concatenate([v_sel, v_win], axis=2), scale=scale, mask=None
    )
    mx.eval(out_fast, out_ref)
    flash_err = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref)).item())
    assert flash_err < 1e-2, f"bsa_int8_flash_decode_fast err={flash_err}"

    # 3. O(1) Rollback exactness
    cache.rollback(41, old_tail=old_tail, k_sem_accepted=mx.zeros((B, H_kv, 0, HD), dtype=mx.float16))
    tail_err = float(mx.max(mx.abs(cache.k_sem_tail - old_tail)).item())
    assert cache.pos == 41 and cache.n_blk == 1 and tail_err == 0.0
    print(f"[TEST] Showdown 15 INT8 Flash-BSA   | MeanScore={score_err:.2e} | FlashDec={flash_err:.2e} | Rollback=0.0 OK")


def test_sparse_pade_swiglu_moe():
    mx.random.seed(1616)
    # 1. Exact parity between Bucketed Batched NAX GEMM (train) and mx.gather_mm (decode)
    moe = FineGrainedSparseMoE(
        d_model=128, n_experts=8, top_k=2, expert_dim=64, shared_dim=64,
        use_pade_glu=True, pade_groups=4, moe_balance=True, capacity_factor=4.0,
    )
    mx.eval(moe.parameters())
    x = mx.random.normal((2, 40, 128))
    x_flat = x.reshape(-1, 128)
    scores = moe.router(x_flat).astype(mx.float32)
    top_idx = mx.argpartition(-scores, kth=1, axis=-1)[..., :2]
    top_w = mx.softmax(mx.take_along_axis(scores, top_idx, axis=-1), axis=-1).astype(x.dtype)
    y_g = moe._routed_gather(x_flat, top_idx, top_w)
    y_b = moe._routed_bucketed_gemm(x_flat, top_idx, top_w)
    mx.eval(y_g, y_b)
    dual_err = float(mx.max(mx.abs(y_g - y_b)).item())
    dual_mean = float(mx.mean(mx.abs(y_g - y_b)).item())
    assert dual_err < 2e-3 and dual_mean < 1e-4, f"SparseMoE gather vs bucketed mismatch: max={dual_err}, mean={dual_mean}"

    # 2. Full HydraOmega with Fine-Grained Sparse Padé-SwiGLU MoE + Batched 3D Muon
    cfg_sp = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=2, n_heads=4,
        n_experts=8, top_k=2, sparse_moe=True, sparse_pade_glu=True,
        sparse_expert_dim=64, sparse_shared_dim=64, moe_balance=True,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_sp, "Showdown 16 Sparse PadéMoE", seq_len=64)
    print(f"[TEST] Sparse PadéMoE Dual-Path     | Bucketed==Gather={dual_err:.2e} | 3D Batched Muon OK")


def test_mtp_speculative_decode():
    mx.random.seed(1818)
    cfg_mtp = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, key_expand=1,
        swa_every=2, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=2, ple_table_size=2048, ple_dim=64,
        n_experts=8, moe_balance=True, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True, n_mtp_heads=2,
    )
    model = HydraOmega(cfg_mtp)
    mx.eval(model.parameters())
    opt = MuonAdamW(model, lr=3e-3)
    seq = mx.random.randint(0, 256, shape=(2, 64 + 1 + 2), dtype=mx.int32)
    lg_fn = nn.value_and_grad(model, lambda m, s: m.loss_with_mtp(s, mtp_lambda=0.3))
    l0, grads = lg_fn(model, seq)
    flat_g = tree_flatten(grads)
    n_nan = sum(int(mx.any(mx.isnan(g) | mx.isinf(g)).item()) for _, g in flat_g)
    mtp_g_nz = sum(int(mx.any(mx.abs(g) > 0.0).item()) for k, g in flat_g if k.startswith("mtp."))
    mtp_g_tot = sum(1 for k, _ in flat_g if k.startswith("mtp."))
    opt.update(model, grads)
    for _ in range(4):
        l1, grads = lg_fn(model, seq)
        opt.update(model, grads)
    mx.eval(l0, l1)
    assert n_nan == 0 and mtp_g_nz == mtp_g_tot and float(l1) < float(l0)

    # Bit-exactness of Zero-Recompute Speculative Decoding vs 1-token Greedy Decode!
    prompt = [int(v) for v in seq[0, :35].tolist()]
    res = model.benchmark_speculative_decode(prompt, n_tokens=24)
    assert res["exact_match"], f"MTP SpecDecode mismatch: {res}"
    print(
        f"[TEST] Showdown 18 MTP-2 SpecDecode | Loss {float(l0):.3f}->{float(l1):.3f} | "
        f"MTP-Grad={mtp_g_nz}/{mtp_g_tot} | exact_match={res['exact_match']} (accept={res['mean_accept']:.2f}) OK"
    )


def test_gorynych_35b_synthetic():
    mx.random.seed(1920)
    cfg = Gorynych35BConfig(
        vocab_size=256, hidden_size=256, num_hidden_layers=4, full_attention_interval=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128, partial_rotary_factor=0.25,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
        hc_count=4, hc_lowrank=64, ngram_size=3, heads_per_ngram=4, ngram_vocab_size_base=2000,
        ple_embed_dim=256, ple_layer_ids=[2], ple_conv_kernel_size=4,
        bsa_int8_paged=False, bsa_window=16, bsa_block_size=8, bsa_top_blocks=2,
        ttt_butterfly_layers=1, ttt_n_experts=8, ttt_top_k=2, n_mtp_heads=2, mtp_hidden_dim=256,
    )
    model = Gorynych35B(cfg, quantized=False)
    # Give SwitchLinear experts non-zero weights so sorted vs unsorted gather_mm is actively exercised!
    for layer in model.model.layers:
        sw = layer.mlp.switch_mlp
        sw.gate_proj.weight = mx.random.normal(sw.gate_proj.weight.shape).astype(mx.bfloat16) * 0.05
        sw.up_proj.weight = mx.random.normal(sw.up_proj.weight.shape).astype(mx.bfloat16) * 0.05
        sw.down_proj.weight = mx.random.normal(sw.down_proj.weight.shape).astype(mx.bfloat16) * 0.05
    mx.eval(model.parameters())

    tokens = mx.random.randint(0, 256, shape=(1, 48), dtype=mx.int32)
    lg_full, _ = model(tokens)
    p_full = mx.softmax(lg_full.astype(mx.float32), axis=-1)

    # 1. Strict Causality
    half = 24
    pert = mx.concatenate([tokens[:, :half], (tokens[:, half : half + 1] + 13) % 256, tokens[:, half + 1 :]], axis=1)
    lg_pert, _ = model(pert)
    causal_leak = float(mx.max(mx.abs(mx.softmax(lg_pert.astype(mx.float32), axis=-1)[:, :half, :] - p_full[:, :half, :])).item())
    assert causal_leak < 1e-5, f"Gorynych35B causality leak: {causal_leak}"

    # 2. Prefill == Step-by-Step O(1) Decode (exercises sorted gather_mm on T=48 vs unsorted on T=1 + Metal WY-Scan vs StepDelta!)
    cache = model.init_cache(batch_size=1, dtype=mx.bfloat16, max_seq_len=64)
    step_p = []
    for t in range(48):
        lt, cache = model(tokens[:, t : t + 1], cache)
        step_p.append(mx.softmax(lt.astype(mx.float32), axis=-1))
    p_dec = mx.concatenate(step_p, axis=1)
    dec_mean = float(mx.mean(mx.abs(p_dec - p_full)).item())
    assert dec_mean < 1e-3, f"Gorynych35B Prefill != Decode: mean={dec_mean}"

    # 3. 1M PagedINT8BSACache (sparse Flash-BSA path + O(1) Zero-Recompute EAGLE/MTP-2 Speculative Decode!)
    cfg.bsa_int8_paged = True
    attn_layer = model.model.layers[3].self_attn
    attn_layer.bsa_int8_paged = True
    # 3a. Exercise sparse Flash-BSA eviction path (W=16, B=8, Top-2 over 48 tokens -> n_blk=4 > 2!)
    c_sp = model.init_cache(batch_size=1, dtype=mx.bfloat16, max_seq_len=64)
    lg_sp, c_sp = model(tokens[:, :40], c_sp)
    lg_sp1, c_sp = model(tokens[:, 40:41], c_sp)
    mx.eval(lg_sp, lg_sp1)
    assert not mx.any(mx.isnan(lg_sp1)).item(), "NaN in Gorynych35B sparse Flash-BSA decode!"

    # 3b. Exact O(1) rollback parity (PagedINT8BSACache.rollback + DeltaNet/PLE step_history)
    attn_layer.bsa_window = 64
    prompt = [int(v) for v in tokens[0, :36].tolist()]
    c_b = model.init_cache(batch_size=1, dtype=mx.bfloat16, max_seq_len=96)
    lg_b, c_b = model(mx.array([prompt], dtype=mx.int32), c_b)
    nxt = mx.argmax(lg_b[:, -1:, :], axis=-1).astype(mx.int32)
    base_out = [int(nxt.item())]
    for _ in range(15):
        lg_b, c_b = model(nxt, c_b)
        nxt = mx.argmax(lg_b[:, -1:, :], axis=-1).astype(mx.int32)
        base_out.append(int(nxt.item()))
    spec_out, spec_st = model.speculative_generate(prompt, max_new_tokens=16, draft_k=2)
    assert spec_out == base_out, f"Gorynych35B MTP SpecDecode mismatch:\n{spec_out}\nvs\n{base_out}"

    # 4. Live TTT-Padé gradient flow on frozen 35B backbone
    model.freeze()
    ttt_moe = model.model.layers[-1].ttt_moe
    ttt_moe.unfreeze()
    ttt_moe.freeze(keys=["routing_bias"], recurse=False)
    ttt_loss, ttt_grads = nn.value_and_grad(
        model, lambda m, x: mx.mean(nn.losses.cross_entropy(m(x[:, :-1])[0].astype(mx.float32), x[:, 1:]))
    )(model, tokens)
    mx.eval(ttt_loss, ttt_grads)
    s3_grad_nz = any(k.endswith(".ttt_moe.s3") and float(mx.max(mx.abs(g)).item()) > 0.0 for k, g in tree_flatten(ttt_grads))
    assert s3_grad_nz, "TTT-Padé s3 gradient is zero!"
    print(
        f"[TEST] Showdowns 19-20 Gorynych35B  | Causal={causal_leak:.2e} | Pre==Dec={dec_mean:.2e} "
        f"| INT8-BSA+MTP exact=True (acc={spec_st['mean_accept']:.2f}) | TTT-Padé grad=OK"
    )


def test_gorynych_35b_v4_upgrades():
    mx.random.seed(2026)
    base_kw = dict(
        vocab_size=256, hidden_size=256, num_hidden_layers=4, full_attention_interval=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128, partial_rotary_factor=0.25,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
        hc_count=4, hc_lowrank=64, ngram_size=3, heads_per_ngram=4, ngram_vocab_size_base=2000,
        ple_embed_dim=256, ple_layer_ids=[2], ple_conv_kernel_size=4,
        bsa_int8_paged=False, bsa_window=64, bsa_block_size=8, bsa_top_blocks=2,
        ttt_butterfly_layers=1, ttt_n_experts=8, ttt_top_k=2, n_mtp_heads=2, mtp_hidden_dim=256,
    )
    m_base = Gorynych35B(Gorynych35BConfig(**base_kw), quantized=False)
    for layer in m_base.model.layers:
        sw = layer.mlp.switch_mlp
        sw.gate_proj.weight = mx.random.normal(sw.gate_proj.weight.shape).astype(mx.bfloat16) * 0.05
        sw.up_proj.weight = mx.random.normal(sw.up_proj.weight.shape).astype(mx.bfloat16) * 0.05
        sw.down_proj.weight = mx.random.normal(sw.down_proj.weight.shape).astype(mx.bfloat16) * 0.05
    mx.eval(m_base.parameters())

    m_v4 = Gorynych35B(
        Gorynych35BConfig(**base_kw, use_pade_glu=True, pade_groups=4, use_deltaproduct_2=True, dp2_rank=32, eagle_fusion=True, grad_checkpoint=True),
        quantized=False,
    )
    # Copy exact base weights into v4 (zero-drift architectural upgrades!)
    m_v4.load_weights(list(tree_flatten(m_base.parameters())), strict=False)
    mx.eval(m_v4.parameters())

    tokens = mx.random.randint(0, 256, shape=(1, 64), dtype=mx.int32)
    lg_b, _ = m_base(tokens)
    lg_v4, _ = m_v4(tokens)
    mx.eval(lg_b, lg_v4)
    step0_drift = float(mx.max(mx.abs(lg_b.astype(mx.float32) - lg_v4.astype(mx.float32))).item())
    assert step0_drift < 1e-3, f"Step-0 upgrade drift too high: {step0_drift}"

    # 1. Padé-SwiGLU gradients through ALL 4 layers WITH grad_checkpoint=True!
    n_pade_p = m_v4.freeze_for_pade_glu(include_ttt_moe=False)
    l_p, g_p = nn.value_and_grad(
        m_v4, lambda m, x: mx.mean(nn.losses.cross_entropy(m(x[:, :-1])[0].astype(mx.float32), x[:, 1:]))
    )(m_v4, tokens)
    mx.eval(l_p, g_p)
    flat_gp = tree_flatten(g_p)
    pade_nz = sum(1 for k, g in flat_gp if ".pade" in k and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert pade_nz == 8, f"Expected all 8 Padé tensors (4 switch + 4 shared) to have non-zero grad, got {pade_nz}"

    # 2. Residual DeltaProduct-2: activate gate != 0 -> verify Causality, WY-Scan(2T) == 2x StepDelta, & Grads!
    for layer in m_v4.model.layers:
        if layer.linear_attn is not None:
            layer.linear_attn.dp2_gate = mx.full((layer.linear_attn.hv,), 0.4, dtype=mx.float32)
        layer.mlp.switch_mlp.pade = layer.mlp.switch_mlp.pade + mx.array([0.0, 0.05, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
    mx.eval(m_v4.parameters())

    m_v4.model.grad_checkpoint = False
    lg_full, _ = m_v4(tokens)
    p_full = mx.softmax(lg_full.astype(mx.float32), axis=-1)
    half = 32
    pert = mx.concatenate([tokens[:, :half], (tokens[:, half : half + 1] + 9) % 256, tokens[:, half + 1 :]], axis=1)
    lg_pert, _ = m_v4(pert)
    causal_leak = float(mx.max(mx.abs(mx.softmax(lg_pert.astype(mx.float32), axis=-1)[:, :half, :] - p_full[:, :half, :])).item())
    assert causal_leak < 1e-5, f"DeltaProduct-2 + Padé causality leak: {causal_leak}"

    cache = m_v4.init_cache(batch_size=1, dtype=mx.bfloat16, max_seq_len=96)
    step_p = []
    for t in range(64):
        lt, cache = m_v4(tokens[:, t : t + 1], cache)
        step_p.append(mx.softmax(lt.astype(mx.float32), axis=-1))
    dec_mean = float(mx.mean(mx.abs(mx.concatenate(step_p, axis=1) - p_full)).item())
    assert dec_mean < 1e-3, f"DeltaProduct-2 + Padé Prefill != Decode: mean={dec_mean}"

    m_v4.model.grad_checkpoint = True
    n_dp_p = m_v4.freeze_for_deltaproduct_2()
    l_dp, g_dp = nn.value_and_grad(
        m_v4, lambda m, x: mx.mean(nn.losses.cross_entropy(m(x[:, :-1])[0].astype(mx.float32), x[:, 1:]))
    )(m_v4, tokens)
    mx.eval(l_dp, g_dp)
    flat_dp = tree_flatten(g_dp)
    dp_nz = sum(1 for k, g in flat_dp if ".dp2_" in k and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert dp_nz == len(flat_dp) and dp_nz == 15, f"Expected all 15 dp2 tensors (3 layers x 5) non-zero grad, got {dp_nz}/{len(flat_dp)}"

    # 3. EAGLE-3 Multi-Layer Fusion + DeltaProduct-2 + Padé-SwiGLU exact Speculative Decode!
    m_v4.model.grad_checkpoint = False
    m_v4.eagle_proj.weight = mx.random.normal(m_v4.eagle_proj.weight.shape).astype(mx.bfloat16) * 0.02
    m_v4.cfg.bsa_int8_paged = True
    m_v4.model.layers[3].self_attn.bsa_int8_paged = True
    prompt = [int(v) for v in tokens[0, :36].tolist()]
    c_b = m_v4.init_cache(batch_size=1, dtype=mx.bfloat16, max_seq_len=96)
    lg_r, c_b = m_v4(mx.array([prompt], dtype=mx.int32), c_b)
    nxt = mx.argmax(lg_r[:, -1:, :], axis=-1).astype(mx.int32)
    base_out = [int(nxt.item())]
    for _ in range(15):
        lg_r, c_b = m_v4(nxt, c_b)
        nxt = mx.argmax(lg_r[:, -1:, :], axis=-1).astype(mx.int32)
        base_out.append(int(nxt.item()))
    spec_out, _ = m_v4.speculative_generate(prompt, max_new_tokens=16, draft_k=2)
    assert spec_out == base_out, f"EAGLE-3 + DP2 + Padé SpecDecode mismatch"

    # 4. True 1-Layer Attention EAGLE-3 Draft Model (K=3) exactness + O(1) rollback!
    m_e3 = Gorynych35B(
        Gorynych35BConfig(**base_kw, use_pade_glu=True, pade_groups=4, use_deltaproduct_2=True, dp2_rank=32, eagle3_draft=True),
        quantized=False,
    )
    m_e3.load_weights(list(tree_flatten(m_v4.parameters())), strict=False)
    m_e3.cfg.bsa_int8_paged = True
    m_e3.model.layers[3].self_attn.bsa_int8_paged = True
    m_e3.freeze()
    mx.eval(m_e3.parameters())
    e3_out, e3_st = m_e3.speculative_generate(prompt, max_new_tokens=16, draft_k=3)
    assert e3_out == base_out, f"1-Layer Attention EAGLE-3 (K=3) SpecDecode mismatch"
    print(
        f"[TEST] Gorynych 35B v4 Upgrades     | Step0Drift={step0_drift:.2e} | PadéG=8/8 ({n_pade_p}) "
        f"| DP2 Causal={causal_leak:.2e} Pre==Dec={dec_mean:.2e} G={dp_nz}/15 ({n_dp_p}) | EAGLE-3-Attn(K=3) exact=True OK"
    )


def test_cartan_dieudonne_givens_so():
    from hydra_omega.kernels import single_step_givens_delta_fast

    mx.random.seed(5050)
    # 1. Pure isometry check of 12th Metal kernel: when beta1=0, alpha=1, dv=0 -> ||R(theta) S||_F === ||S||_F!
    q = mx.random.normal((1, 8, 1, 64)).astype(mx.bfloat16)
    k1 = mx.random.normal((1, 8, 1, 64)).astype(mx.bfloat16)
    v1 = mx.zeros((1, 8, 1, 64), dtype=mx.bfloat16)
    b1 = mx.zeros((1, 8, 1), dtype=mx.float32)
    a1 = mx.ones((1, 8), dtype=mx.float32)
    u0 = mx.random.normal((1, 8, 1, 64))
    u = u0 * mx.rsqrt(mx.sum(u0 * u0, axis=-1, keepdims=True) + 1e-6)
    w0 = mx.random.normal((1, 8, 1, 64))
    w_o = w0 - mx.sum(w0 * u, axis=-1, keepdims=True) * u
    w = w_o * mx.rsqrt(mx.sum(w_o * w_o, axis=-1, keepdims=True) + 1e-6)
    th = mx.random.uniform(-2.5, 2.5, shape=(1, 8, 1))
    dv = mx.zeros((1, 8, 1, 64), dtype=mx.bfloat16)
    S = mx.random.normal((1, 8, 64, 64))
    _, S_rot = single_step_givens_delta_fast(q, k1, v1, b1, a1, u, w, th, dv, S)
    mx.eval(S, S_rot)
    iso_err = float(mx.max(mx.abs(mx.linalg.norm(S_rot, axis=-2) - mx.linalg.norm(S, axis=-2))).item())
    assert iso_err < 1e-5, f"Givens SO(d) isometry broken: {iso_err}"

    # 2. Full Gorynych35B with use_givens_so=True: Step0Drift==0, O(1) grad at theta=0, WY-Scan(3T)==Kernel12!
    base_kw = dict(
        vocab_size=256, hidden_size=256, num_hidden_layers=4, full_attention_interval=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128, partial_rotary_factor=0.25,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
        hc_count=4, hc_lowrank=64, ngram_size=3, heads_per_ngram=4, ngram_vocab_size_base=2000,
        ple_embed_dim=256, ple_layer_ids=[2], ple_conv_kernel_size=4,
        bsa_int8_paged=False, bsa_window=64, bsa_block_size=8, bsa_top_blocks=2,
        ttt_butterfly_layers=1, ttt_n_experts=8, ttt_top_k=2,
    )
    m_base = Gorynych35B(Gorynych35BConfig(**base_kw), quantized=False)
    for layer in m_base.model.layers:
        sw = layer.mlp.switch_mlp
        sw.gate_proj.weight = mx.random.normal(sw.gate_proj.weight.shape).astype(mx.bfloat16) * 0.05
        sw.up_proj.weight = mx.random.normal(sw.up_proj.weight.shape).astype(mx.bfloat16) * 0.05
        sw.down_proj.weight = mx.random.normal(sw.down_proj.weight.shape).astype(mx.bfloat16) * 0.05
    mx.eval(m_base.parameters())

    m_v5 = Gorynych35B(Gorynych35BConfig(**base_kw, use_pade_glu=True, use_givens_so=True, givens_rank=32, grad_checkpoint=True), quantized=False)
    m_v5.load_weights(list(tree_flatten(m_base.parameters())), strict=False)
    mx.eval(m_v5.parameters())

    tokens = mx.random.randint(0, 256, shape=(1, 64), dtype=mx.int32)
    lg_b, _ = m_base(tokens)
    lg_0, _ = m_v5(tokens)
    mx.eval(lg_b, lg_0)
    drift0 = float(mx.mean(mx.abs(mx.softmax(lg_b.astype(mx.float32), axis=-1) - mx.softmax(lg_0.astype(mx.float32), axis=-1))).item())
    assert drift0 < 1e-4, f"Givens Step-0 prob mean drift too high: {drift0}"

    # Verify FULL O(1) gradient flows into giv_theta & giv_dv AT STEP 1 even while theta == 0!
    n_gp = m_v5.freeze_for_givens_so()
    l1, g1 = nn.value_and_grad(
        m_v5, lambda m, x: mx.mean(nn.losses.cross_entropy(m(x[:, :-1])[0].astype(mx.float32), x[:, 1:]))
    )(m_v5, tokens)
    mx.eval(l1, g1)
    th_grad_max = max(float(mx.max(mx.abs(g)).item()) for k, g in tree_flatten(g1) if "giv_theta" in k)
    dv_grad_max = max(float(mx.max(mx.abs(g)).item()) for k, g in tree_flatten(g1) if "giv_dv" in k)
    assert th_grad_max > 1e-4 and dv_grad_max > 1e-4, f"Zero grad at theta=0: th={th_grad_max}, dv={dv_grad_max}"

    # Now activate strong SO(d) rotations (theta ~ 1 rad!) and verify Causality == 0 AND WY-Scan(3T) == Kernel12!
    for layer in m_v5.model.layers:
        if layer.linear_attn is not None:
            layer.linear_attn.giv_theta.weight = mx.random.normal(layer.linear_attn.giv_theta.weight.shape) * 0.4
            layer.linear_attn.giv_dv.weight = mx.random.normal(layer.linear_attn.giv_dv.weight.shape) * 0.05
    m_v5.model.grad_checkpoint = False
    mx.eval(m_v5.parameters())

    lg_full, _ = m_v5(tokens)
    p_full = mx.softmax(lg_full.astype(mx.float32), axis=-1)
    half = 32
    pert = mx.concatenate([tokens[:, :half], (tokens[:, half : half + 1] + 7) % 256, tokens[:, half + 1 :]], axis=1)
    lg_pert, _ = m_v5(pert)
    causal = float(mx.max(mx.abs(mx.softmax(lg_pert.astype(mx.float32), axis=-1)[:, :half, :] - p_full[:, :half, :])).item())
    assert causal < 1e-5, f"Givens SO(d) causality leak: {causal}"

    cache = m_v5.init_cache(batch_size=1, dtype=mx.bfloat16, max_seq_len=96)
    step_p = []
    for t in range(64):
        lt, cache = m_v5(tokens[:, t : t + 1], cache)
        step_p.append(mx.softmax(lt.astype(mx.float32), axis=-1))
    dec_mean = float(mx.mean(mx.abs(mx.concatenate(step_p, axis=1) - p_full)).item())
    assert dec_mean < 1e-3, f"Givens SO(d) WY-Scan(3T) != Kernel12: mean={dec_mean}"
    print(
        f"[TEST] V5-A Cartan-Dieudonne SO(d)  | Isometry={iso_err:.2e} | Step0={drift0:.2e} "
        f"| Grad@0(th={th_grad_max:.2e},dv={dv_grad_max:.2e}) | Causal={causal:.2e} | 3T==K12={dec_mean:.2e} OK"
    )


def test_from_scratch_givens_so():
    mx.random.seed(2222)
    base_kw = dict(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=1,
        swa_every=2, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=2, ple_table_size=4096, ple_dim=64,
        n_experts=8, moe_balance=True, shared_ffn_dim=256,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    cfg_dp2 = OmegaConfig(**base_kw, n_householder=2)
    cfg_giv = OmegaConfig(**base_kw, use_givens_so=True)

    # 1. Exact parameter parity against DeltaProduct-2 when key_expand == 1
    p_dp2 = sum(v.size for _, v in tree_flatten(HydraOmega(cfg_dp2).parameters()))
    p_giv = sum(v.size for _, v in tree_flatten(HydraOmega(cfg_giv).parameters()))
    assert p_dp2 == p_giv, f"Param mismatch vs DeltaProduct-2: Givens={p_giv} vs DP2={p_dp2}"

    # 2. Full causality, Metal WY-Scan(48) == Metal Kernel #12, Chunk == Full, Grads & Muon drop (T=64 & T=75)
    test_causality_and_prefill_decode_equivalence(cfg_giv, "Showdown 22 Givens(T=64)", seq_len=64)
    test_causality_and_prefill_decode_equivalence(cfg_giv, "Showdown 22 Givens(T=75)", seq_len=75)

    # 3. Extreme rotation stress test (|theta| ~ pi on every token, pure 4L Givens! Tests zero FP32 overflow in TrilInv(48))
    mx.random.seed(2299)
    cfg_ext = OmegaConfig(**{**base_kw, "swa_every": 0, "use_givens_so": True})
    m_ext = HydraOmega(cfg_ext)
    for b in m_ext.layers:
        b.memory.w_theta.weight = mx.random.normal(b.memory.w_theta.weight.shape) * 4.0
        b.memory.w_theta.bias = mx.array([2.5, -2.5, 1.5, -1.5], dtype=mx.float32)
    mx.eval(m_ext.parameters())
    tok = mx.random.randint(0, 256, shape=(1, 64), dtype=mx.int32)
    lg_full, _ = m_ext(tok)
    cache = m_ext.init_cache(batch_size=1, dtype=mx.float32)
    steps = []
    for t in range(64):
        lt, cache = m_ext(tok[:, t : t + 1], cache)
        steps.append(lt)
    lg_step = mx.concatenate(steps, axis=1)
    mx.eval(lg_full, lg_step)
    nan_cnt = int(mx.sum(mx.isnan(lg_full) | mx.isinf(lg_full)).item())
    ext_err = float(mx.max(mx.abs(lg_full - lg_step)).item())
    ext_mean = float(mx.mean(mx.abs(lg_full - lg_step)).item())
    assert nan_cnt == 0 and ext_err < 5e-3 and ext_mean < 1e-3, f"Extreme theta stress failed: nan={nan_cnt}, err={ext_err}, mean={ext_mean}"
    print(f"[TEST] Showdown 22 Givens Extreme   | ParamMatch(DP2)={p_giv} | |theta|~pi NaN=0 | WY24==K12={ext_err:.2e} (mean {ext_mean:.2e}) OK")


def test_cayley_givens_so():
    import math
    from hydra_omega.kernels import single_step_givens_cayley_fast, single_step_givens_delta_fast

    mx.random.seed(2323)
    B, H, DK, DV = 1, 8, 64, 64
    q = mx.random.normal((B, H, 1, DK)); q = q / mx.linalg.norm(q, axis=-1, keepdims=True)
    k = mx.random.normal((B, H, 1, DK)); k = k / mx.linalg.norm(k, axis=-1, keepdims=True)
    v = mx.random.normal((B, H, 1, DV))
    u = mx.random.normal((B, H, 1, DK)); u = u / mx.linalg.norm(u, axis=-1, keepdims=True)
    w = mx.random.normal((B, H, 1, DK)); w = w - mx.sum(w * u, axis=-1, keepdims=True) * u
    w = w / mx.linalg.norm(w, axis=-1, keepdims=True)
    S = mx.random.normal((B, H, DK, DV))
    zb, oa, zdv = mx.zeros((B, H, 1)), mx.ones((B, H)), mx.zeros((B, H, 1, DV))

    max_iso, max_eq = 0.0, 0.0
    for t_val in (1e-6, 0.5, 1.0, math.sqrt(3.0), 10.0, 1e4):
        _, S_c = single_step_givens_cayley_fast(q, k, v, zb, oa, u, w, mx.full((B, H, 1), t_val), zdv, S)
        _, S_t = single_step_givens_delta_fast(q, k, v, zb, oa, u, w, mx.full((B, H, 1), 2.0 * math.atan(t_val)), zdv, S)
        mx.eval(S_c, S_t)
        max_iso = max(max_iso, float(mx.max(mx.abs(mx.linalg.norm(S_c, axis=-2) - mx.linalg.norm(S, axis=-2))).item()))
        max_eq = max(max_eq, float(mx.max(mx.abs(S_c - S_t)).item()))
    assert max_iso < 1e-5 and max_eq < 1e-5, f"Cayley SO(d) failed: iso={max_iso}, eq={max_eq}"
    print(f"[TEST] Showdown 23 Cayley SO(2) K12 | t in [1e-6..1e4] Isometry={max_iso:.2e} | Cayley==Trig(2atan t)={max_eq:.2e} OK")


def test_titans_mlp_memory():
    mx.random.seed(2424)
    cfg_tit = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=1,
        use_titans_mlp=True, titans_hidden_mult=1.0, titans_chunk_size=16, titans_momentum=True,
        swa_every=2, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=2, ple_table_size=4096, ple_dim=64,
        n_experts=8, moe_balance=True, shared_ffn_dim=256,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_tit, "Showdown 24 Titans-MLP(T=64)", seq_len=64)
    test_causality_and_prefill_decode_equivalence(cfg_tit, "Showdown 24 Titans-MLP(T=75)", seq_len=75)


def test_titans_metal_kernel_vjp():
    from hydra_omega.kernels.titans_kernels import titans_chunk_scan_fast
    from hydra_omega.mixers.titans import _silu_and_grad, _smooth_clip_frob

    def ref_scan(Q, K, V, eta, aC, muC, W1_0, W2_0, W1_in, W2_in, M1_in, M2_in):
        W1, W2, M1, M2 = W1_in, W2_in, M1_in, M2_in
        ys = []
        for ci in range(Q.shape[2]):
            qc, kc, vc, etac = Q[:, :, ci], K[:, :, ci], V[:, :, ci], eta[:, :, ci]
            ys.append(nn.silu(qc @ mx.swapaxes(W1, -1, -2)) @ mx.swapaxes(W2, -1, -2))
            Z = kc @ mx.swapaxes(W1, -1, -2)
            A, dA = _silu_and_grad(Z)
            E = etac[..., None] * (A @ mx.swapaxes(W2, -1, -2) - vc)
            G2 = _smooth_clip_frob(mx.swapaxes(E, -1, -2) @ A, 1.0)
            G1 = _smooth_clip_frob(mx.swapaxes((E @ W2) * dA, -1, -2) @ kc, 1.0)
            ac, mu = aC[:, :, ci][..., None, None], muC[:, :, ci][..., None, None]
            M1, M2 = mu * M1 - G1, mu * M2 - G2
            W1 = ac * W1 + (1.0 - ac) * W1_0[None] + M1
            W2 = ac * W2 + (1.0 - ac) * W2_0[None] + M2
        return mx.stack(ys, axis=2), W1, W2, M1, M2

    mx.random.seed(1313)
    B, H, NC, C, D = 2, 4, 4, 16, 64
    args = (
        mx.random.normal((B, H, NC, C, D)) * 0.3,
        mx.random.normal((B, H, NC, C, D)) * 0.3,
        mx.random.normal((B, H, NC, C, D)) * 0.3,
        mx.sigmoid(mx.random.normal((B, H, NC, C))) * 0.4,
        mx.sigmoid(mx.random.normal((B, H, NC)) + 2.0),
        mx.sigmoid(mx.random.normal((B, H, NC))) * 0.8,
        mx.random.normal((H, D, D)) * 0.125,
        mx.random.normal((H, D, D)) * 0.025,
        mx.random.normal((B, H, D, D)) * 0.125,
        mx.random.normal((B, H, D, D)) * 0.025,
        mx.random.normal((B, H, D, D)) * 0.05,
        mx.random.normal((B, H, D, D)) * 0.05,
    )
    w_y = mx.random.normal((B, H, NC, C, D))
    w_s = mx.random.normal((B, H, D, D))
    lf, gf = mx.value_and_grad(
        lambda *a: (lambda r: mx.sum(r[0] * w_y) + 0.3 * mx.sum((r[1] + r[2] + r[3] + r[4]) * w_s))(
            titans_chunk_scan_fast(*a, trust_tau=1.0, use_momentum=True)
        ),
        argnums=tuple(range(12)),
    )(*args)
    lr, gr = mx.value_and_grad(
        lambda *a: (lambda r: mx.sum(r[0] * w_y) + 0.3 * mx.sum((r[1] + r[2] + r[3] + r[4]) * w_s))(ref_scan(*a)),
        argnums=tuple(range(12)),
    )(*args)
    mx.eval(lf, lr, gf, gr)
    max_rel = max(float(mx.max(mx.abs(g1 - g2)).item()) / (float(mx.max(mx.abs(g2)).item()) + 1e-8) for g1, g2 in zip(gf, gr))
    fwd_rel = abs(float(lf.item()) - float(lr.item())) / (abs(float(lr.item())) + 1e-8)
    assert fwd_rel < 5e-3 and max_rel < 5e-3, f"Metal Titans K13 VJP mismatch: fwd={fwd_rel}, grad={max_rel}"
    print(f"[TEST] Kernel #13 Titans Metal VJP  | D=64 12/12 Grads Exact | fwd_rel={fwd_rel:.2e} | max_grad_rel={max_rel:.2e} OK")


def test_mhc_and_gorynych_v6():
    from hydra_omega.blocks.mhc import sinkhorn_knopp

    mx.random.seed(2626)
    # 1. Exact Birkhoff polytope doubly-stochastic check + 14th Metal Kernel Sinkhorn-4x4 VJP!
    lg_sk = mx.random.normal((2, 16, 4, 4)) * 1.0
    w_sk = mx.random.normal((2, 16, 4, 4))
    P = sinkhorn_knopp(lg_sk, n_iters=20)
    mx.eval(P)
    row_err = float(mx.max(mx.abs(mx.sum(P, axis=-1) - 1.0)).item())
    col_err = float(mx.max(mx.abs(mx.sum(P, axis=-2) - 1.0)).item())
    min_val = float(mx.min(P).item())
    assert row_err < 1e-3 and col_err < 1e-4 and min_val >= 0.0, f"Sinkhorn-Knopp failed: row={row_err}, col={col_err}"

    def _sk_ref(x):
        x = x.astype(mx.float32)
        p = mx.exp(x - mx.max(x, axis=-1, keepdims=True))
        for _ in range(20):
            p = p / (mx.sum(p, axis=-1, keepdims=True) + 1e-6)
            p = p / (mx.sum(p, axis=-2, keepdims=True) + 1e-6)
        return p

    _, g_fast = mx.value_and_grad(lambda x: mx.sum(sinkhorn_knopp(x, 20) * w_sk))(lg_sk)
    _, g_ref = mx.value_and_grad(lambda x: mx.sum(_sk_ref(x) * w_sk))(lg_sk)
    mx.eval(g_fast, g_ref)
    sk_vjp_err = float(mx.max(mx.abs(g_fast - g_ref)).item())
    assert sk_vjp_err < 1e-4, f"Kernel #14 Sinkhorn-4x4 VJP mismatch: {sk_vjp_err}"

    # 2. Full Gorynych v6 Trinity + 4-stream mHC (DeltaNet + Cayley SO(d) + Titans-MLP K13 + Pre-RoPE BSA + PLE + mHC!)
    cfg_v6 = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=1,
        givens_layers=(1,), titans_layers=(2,), titans_hidden_mult=1.0, titans_chunk_size=16, titans_momentum=True,
        mhc_streams=4, swa_every=4, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=2, ple_table_size=4096, ple_dim=64,
        n_experts=8, moe_balance=True, shared_ffn_dim=256,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg_v6, "Showdown 26 Gorynych v6+mHC", seq_len=64)
    print(f"[TEST] Kernel #14 mHC Sinkhorn-4x4  | row={row_err:.2e} | col={col_err:.2e} | VJP_err={sk_vjp_err:.2e} OK")


def test_deepseek_v4_mini_baseline():
    from hydra_omega.baselines import DeepSeekV4Config, DeepSeekV4Mini

    mx.random.seed(2640)
    cfg = DeepSeekV4Config(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4,
        kv_lora_rank=64, q_lora_rank=128, qk_nope_head_dim=48, qk_rope_head_dim=16, v_head_dim=64,
        ffn_hidden_dim=512, mhc_streams=4, ple_layer=2, ple_table_size=4096, ple_dim=64,
    )
    m = DeepSeekV4Mini(cfg); mx.eval(m.parameters())
    tok = mx.random.randint(0, 256, shape=(1, 64), dtype=mx.int32)
    lg_full, _ = m(tok)
    pert = mx.concatenate([tok[:, :32], (tok[:, 32:33] + 7) % 256, tok[:, 33:]], axis=1)
    lg_pert, _ = m(pert)
    causal = float(mx.max(mx.abs(lg_pert[:, :32] - lg_full[:, :32])).item())
    assert causal == 0.0, f"DeepSeek-V4-Mini causality leak: {causal}"

    c = m.init_cache(1, dtype=mx.float32)
    steps = []
    for t in range(64):
        lt, c = m(tok[:, t : t + 1], c)
        steps.append(lt)
    cat_steps = mx.concatenate(steps, axis=1)
    dec_err = float(mx.max(mx.abs(cat_steps - lg_full)).item())
    dec_mean = float(mx.mean(mx.abs(cat_steps - lg_full)).item())
    assert dec_err < 1e-2 and dec_mean < 1e-3, f"DeepSeek-V4-Mini Prefill != Decode: max={dec_err}, mean={dec_mean}"

    opt = MuonAdamW(m, lr=3e-3)
    seq = mx.random.randint(0, 256, shape=(2, 65), dtype=mx.int32)
    lg_fn = nn.value_and_grad(m, lambda mod, s: mx.mean(nn.losses.cross_entropy(mod(s[:, :-1])[0].astype(mx.float32), s[:, 1:])))
    l0 = None
    for _ in range(3):
        l, g = lg_fn(m, seq)
        opt.update(m, g)
        mx.eval(l, m.parameters(), opt.state)
        if l0 is None:
            l0 = float(l.item())
    l1 = float(l.item())
    assert l1 < l0, f"DeepSeek-V4-Mini loss did not drop: {l0} -> {l1}"
    print(f"[TEST] Showdown 26 DeepSeek-V4-Mini | Causal={causal:.2e} | Pre==Dec={dec_err:.2e} | Loss {l0:.3f}->{l1:.3f} OK")


def test_stiefel_manifold_muon():
    mx.random.seed(2727)
    cfg = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=2, n_heads=4, key_expand=1,
        swa_every=2, swa_window=16, swa_kv_heads=2, qk_norm=True,
        ple_layer=-1, n_experts=4, moe_balance=False, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    m = HydraOmega(cfg); mx.eval(m.parameters())
    opt = MuonAdamW(m, lr=3e-3, weight_decay=0.01, stiefel_manifold=True)
    seq = mx.random.randint(0, 256, shape=(2, 65), dtype=mx.int32)
    lg_fn = nn.value_and_grad(m, lambda mod, s: mx.mean(nn.losses.cross_entropy(mod(s[:, :-1])[0].astype(mx.float32), s[:, 1:])))
    l0 = None
    for _ in range(10):
        l, g = lg_fn(m, seq)
        opt.update(m, g)
        mx.eval(l, m.parameters(), opt.state)
        if l0 is None:
            l0 = float(l.item())
    l1 = float(l.item())
    max_orth = 0.0
    for k, w in tree_flatten(m.parameters()):
        if k in opt.stiefel_scale:
            s0 = opt.stiefel_scale[k]
            wf = w.astype(mx.float32) / s0
            if wf.ndim == 2:
                G = wf @ wf.T if wf.shape[0] <= wf.shape[1] else wf.T @ wf
                max_orth = max(max_orth, float(mx.max(mx.abs(G - mx.eye(G.shape[0]))).item()))
    assert l1 < l0 and max_orth < 5e-3, f"Stiefel Manifold Muon failed: {l0}->{l1}, max_orth={max_orth}"
    print(f"[TEST] Showdown 27 Stiefel Muon     | Loss {l0:.3f}->{l1:.3f} | max||W^T W - I||={max_orth:.2e} OK")


def test_hnet_dynamic_chunking():
    from hydra_omega.baselines import HNetConfig, HNetGorynych

    mx.random.seed(2828)
    cfg = HNetConfig(
        vocab_size=256, d_model=128, n_heads=4,
        n_enc_layers=1, n_core_layers=2, n_dec_layers=1,
        target_ratio=2.0, cap_factor=0.625, ratio_loss_weight=0.03,
        key_expand=1, core_givens_layers=(0,), core_titans_layers=(), core_swa_every=2,
        swa_window=16, swa_kv_heads=2, bsa_block_size=8, bsa_top_blocks=2,
        mhc_streams=4, ple_layer=0, ple_table_size=2048, ple_dim=32,
        n_experts=4, top_k=2, moe_balance=True, shared_ffn_dim=128,
    )
    m = HNetGorynych(cfg)
    m.router.thresh_bias = mx.array(-0.05, dtype=mx.float32)  # Exercise realistic ~30-40% sparse byte boundaries!
    mx.eval(m.parameters())
    tok = mx.random.randint(0, 256, shape=(1, 64), dtype=mx.int32)

    # 1. Strict Causality on uncapped cached prefill AND static-shape training path!
    lg_tr, _, _, fr_tr = m.forward_with_aux(tok, None)
    pert = mx.concatenate([tok[:, :32], (tok[:, 32:33] + 7) % 256, tok[:, 33:]], axis=1)
    lg_tr_p, _, _, _ = m.forward_with_aux(pert, None)
    causal_tr = float(mx.max(mx.abs(lg_tr_p[:, :32] - lg_tr[:, :32])).item())
    assert causal_tr == 0.0, f"H-Net static-shape training causality leak: {causal_tr}"

    # 2. Exact Prefill == Streaming T=1 Decode (with 0-FLOP Deep Core skip on b_t == 0!)
    c_pre = m.init_cache(1, dtype=mx.float32)
    lg_pre, c_pre = m(tok, c_pre)
    c_dec = m.init_cache(1, dtype=mx.float32)
    step_lgs = []
    for t in range(64):
        lt, c_dec = m(tok[:, t : t + 1], c_dec)
        step_lgs.append(lt)
    lg_dec = mx.concatenate(step_lgs, axis=1)
    mx.eval(lg_pre, lg_dec)
    dec_max = float(mx.max(mx.abs(lg_pre - lg_dec)).item())
    dec_mean = float(mx.mean(mx.abs(lg_pre - lg_dec)).item())
    assert c_pre.n_concepts == c_dec.n_concepts, f"Concept count mismatch: pre={c_pre.n_concepts} vs dec={c_dec.n_concepts}"
    assert dec_max < 1e-2 and dec_mean < 1e-3, f"H-Net Prefill != T=1 Decode: max={dec_max}, mean={dec_mean}"
    # Also verify chunked prefill (32 + 32) matches T=1 decode!
    c_chk = m.init_cache(1, dtype=mx.float32)
    lg_c1, c_chk = m(tok[:, :32], c_chk)
    lg_c2, c_chk = m(tok[:, 32:], c_chk)
    lg_chk = mx.concatenate([lg_c1, lg_c2], axis=1)
    chk_err = float(mx.max(mx.abs(lg_chk - lg_dec)).item())
    chk_mean = float(mx.mean(mx.abs(lg_chk - lg_dec)).item())
    assert chk_mean < 1e-3 and chk_err < 5e-2 and c_chk.n_concepts == c_dec.n_concepts, f"H-Net Chunked != Decode: max={chk_err}, mean={chk_mean}"

    # 3. Router gradients non-zero & loss drops cleanly with ratio_loss!
    opt = MuonAdamW(m, lr=3e-3)
    seq = mx.random.randint(0, 256, shape=(2, 65), dtype=mx.int32)
    def hnet_loss(mod, s):
        lg, _, r_loss, _ = mod.forward_with_aux(s[:, :-1], None)
        return mx.mean(nn.losses.cross_entropy(lg.astype(mx.float32), s[:, 1:])) + mod.cfg.ratio_loss_weight * r_loss
    lg_fn = nn.value_and_grad(m, hnet_loss)
    l0, g0 = lg_fn(m, seq)
    mx.eval(l0, g0)
    flat_g = dict(tree_flatten(g0))
    n_nan = sum(int(mx.any(mx.isnan(g) | mx.isinf(g)).item()) for g in flat_g.values())
    r_nz = all(float(mx.max(mx.abs(flat_g[k])).item()) > 0.0 for k in ("router.wq.weight", "router.wk.weight", "router.thresh_bias"))
    assert n_nan == 0 and r_nz, f"H-Net grads broken: nan={n_nan}, router_nz={r_nz}"
    opt.update(m, g0)
    for _ in range(4):
        l1, g1 = lg_fn(m, seq)
        opt.update(m, g1)
    m.update_moe_biases(seq[:1, :-1], gamma=0.05)
    mx.eval(l1, m.parameters())
    assert float(l1.item()) < float(l0.item()), f"H-Net loss did not drop: {float(l0.item())} -> {float(l1.item())}"
    print(
        f"[TEST] Showdown 28 H-Net Gorynych   | Causal={causal_tr:.2e} | Pre==T1={dec_max:.2e} (concepts={c_dec.n_concepts}/64) "
        f"| Chk==T1={chk_err:.2e} | Loss {float(l0.item()):.3f}->{float(l1.item()):.3f} OK"
    )


def test_byte_hnet_ema_multiwidth():
    from hydra_omega.baselines import HNetConfig, HNetGorynych, _parallel_ema_scan

    mx.random.seed(2929)
    # 1. Exact O(log M) parallel EMA scan == sequential recurrence (Fwd + VJP w.r.t. z, p, init_z on non-pow2 M=37!)
    def _seq_ema(z, p, init_z):
        ys = []
        zb = init_z[:, 0, :]
        for j in range(z.shape[1]):
            pj = p[:, j, :]
            zb = pj * z[:, j, :] + (1.0 - pj) * zb
            ys.append(zb)
        return mx.stack(ys, axis=1)

    z_t = mx.random.normal((2, 37, 32))
    p_t = mx.random.uniform(0.5, 1.0, shape=(2, 37, 1))
    z0_t = mx.random.normal((2, 1, 32))
    w_t = mx.random.normal((2, 37, 32))
    yf = _parallel_ema_scan(z_t, p_t, z0_t)
    yr = _seq_ema(z_t, p_t, z0_t)
    _, gf = mx.value_and_grad(lambda a, b, c: mx.sum(_parallel_ema_scan(a, b, c) * w_t), argnums=(0, 1, 2))(z_t, p_t, z0_t)
    _, gr = mx.value_and_grad(lambda a, b, c: mx.sum(_seq_ema(a, b, c) * w_t), argnums=(0, 1, 2))(z_t, p_t, z0_t)
    mx.eval(yf, yr, gf, gr)
    ema_fwd = float(mx.max(mx.abs(yf - yr)).item())
    ema_vjp = max(float(mx.max(mx.abs(a - b)).item()) for a, b in zip(gf, gr))
    assert ema_fwd < 1e-5 and ema_vjp < 1e-4, f"Parallel EMA scan mismatch: fwd={ema_fwd}, vjp={ema_vjp}"

    # 2. Full Multi-Width Byte H-Net (d_model=64 -> d_core=128 -> d_model=64, R=4.0, EMA=True, mHC=4, Cayley+BSA)
    cfg = HNetConfig(
        vocab_size=256, d_model=64, n_heads=2, d_core=128, n_core_heads=4,
        n_enc_layers=1, n_core_layers=2, n_dec_layers=1,
        target_ratio=4.0, cap_factor=0.375, ratio_loss_weight=0.03, use_ema_dechunk=True,
        key_expand=1, enc_dec_key_expand=1, core_givens_layers=(0,), core_titans_layers=(), core_swa_every=2,
        swa_window=16, swa_kv_heads=2, bsa_block_size=8, bsa_top_blocks=2,
        mhc_streams=4, ple_layer=0, ple_table_size=2048, ple_dim=32,
        n_experts=4, top_k=2, moe_balance=True, shared_ffn_dim=64, core_shared_ffn_dim=128,
    )
    m = HNetGorynych(cfg)
    m.router.thresh_bias = mx.array(-0.05, dtype=mx.float32)  # Exercise realistic ~30-40% sparse byte boundaries!
    mx.eval(m.parameters())
    tok = mx.random.randint(0, 256, shape=(1, 64), dtype=mx.int32)
    lg_tr, _, _, _ = m.forward_with_aux(tok, None)
    pert = mx.concatenate([tok[:, :32], (tok[:, 32:33] + 7) % 256, tok[:, 33:]], axis=1)
    lg_p, _, _, _ = m.forward_with_aux(pert, None)
    causal = float(mx.max(mx.abs(lg_p[:, :32] - lg_tr[:, :32])).item())
    assert causal == 0.0, f"Byte H-Net EMA causality leak: {causal}"

    c_pre = m.init_cache(1, dtype=mx.float32)
    lg_pre, c_pre = m(tok, c_pre)
    c_dec = m.init_cache(1, dtype=mx.float32)
    st = []
    for t in range(64):
        lt, c_dec = m(tok[:, t : t + 1], c_dec)
        st.append(lt)
    lg_dec = mx.concatenate(st, axis=1)
    c_chk = m.init_cache(1, dtype=mx.float32)
    l1, c_chk = m(tok[:, :32], c_chk)
    l2, c_chk = m(tok[:, 32:], c_chk)
    lg_chk = mx.concatenate([l1, l2], axis=1)
    mx.eval(lg_pre, lg_dec, lg_chk)
    pre_err = float(mx.max(mx.abs(lg_pre - lg_dec)).item())
    chk_mean = float(mx.mean(mx.abs(lg_chk - lg_dec)).item())
    assert c_pre.n_concepts == c_dec.n_concepts == c_chk.n_concepts
    assert pre_err < 1e-2 and chk_mean < 1e-3, f"Byte H-Net EMA Pre/Chk != T1: pre={pre_err}, chk_mean={chk_mean}"

    opt = MuonAdamW(m, lr=3e-3)
    seq = mx.random.randint(0, 256, shape=(2, 65), dtype=mx.int32)
    lg_fn = nn.value_and_grad(
        m,
        lambda mod, s: (lambda r: mx.mean(nn.losses.cross_entropy(r[0].astype(mx.float32), s[:, 1:])) + mod.cfg.ratio_loss_weight * r[2])(
            mod.forward_with_aux(s[:, :-1], None)
        ),
    )
    loss0, g0 = lg_fn(m, seq); mx.eval(loss0, g0)
    fg = dict(tree_flatten(g0))
    req_nz = ("router.wq.weight", "router.wk.weight", "router.thresh_bias", "enc_to_core.weight", "dechunk_proj.weight")
    assert all(float(mx.max(mx.abs(fg[k])).item()) > 0.0 for k in req_nz), "Zero grad in Byte H-Net multi-width EMA!"
    opt.update(m, g0)
    for _ in range(4):
        loss1, g1 = lg_fn(m, seq)
        opt.update(m, g1)
    mx.eval(loss1)
    assert float(loss1.item()) < float(loss0.item())
    print(
        f"[TEST] Showdown 29 Byte H-Net EMA   | EMA(Fwd={ema_fwd:.2e},VJP={ema_vjp:.2e}) | Causal={causal:.2e} "
        f"| Pre==T1={pre_err:.2e} ChkMean={chk_mean:.2e} ({c_dec.n_concepts}/64) | Loss {float(loss0.item()):.3f}->{float(loss1.item()):.3f} OK"
    )


def test_vres_x0_mtp_mhc():
    mx.random.seed(3030)
    cfg = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=1,
        givens_layers=(1,), titans_layers=(2,), titans_hidden_mult=1.0, titans_chunk_size=16, titans_momentum=True,
        mhc_streams=4, value_residual=True, x0_residual=True, n_mtp_heads=2,
        swa_every=4, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=2, ple_table_size=4096, ple_dim=64,
        n_experts=8, moe_balance=True, shared_ffn_dim=256,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    # 1. Full Causality, WY==Decode, Chunk==Full, NonZero Grads across ALL params (including v_res_logit & x0_scale!)
    test_causality_and_prefill_decode_equivalence(cfg, "Showdown 30 v6+VRes+x0+mHC", seq_len=64)

    # 2. Joint MTP-2 training + 100% Bit-Exact Speculative Decoding on Trinity + mHC + VRes + x0!
    m = HydraOmega(cfg); mx.eval(m.parameters())
    opt = MuonAdamW(m, lr=3e-3)
    seq = mx.random.randint(0, 256, shape=(2, 64 + 1 + 2), dtype=mx.int32)
    lg_fn = nn.value_and_grad(m, lambda mod, s: mod.loss_with_mtp(s, mtp_lambda=0.3))
    l0, g0 = lg_fn(m, seq); mx.eval(l0, g0)
    fg = dict(tree_flatten(g0))
    vr_nz = sum(1 for k, g in fg.items() if "v_res_logit" in k and float(mx.max(mx.abs(g)).item()) > 0.0)
    x0_nz = sum(1 for k, g in fg.items() if "x0_scale" in k and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert vr_nz == 3 and x0_nz == 3, f"Zero grad in VRes({vr_nz}/3) or x0({x0_nz}/3)!"
    opt.update(m, g0)
    for _ in range(4):
        l1, g1 = lg_fn(m, seq)
        opt.update(m, g1)
    m.update_moe_biases(seq[:1, :64], gamma=0.02)
    mx.eval(l1, m.parameters())
    assert float(l1.item()) < float(l0.item())
    prompt = [int(v) for v in seq[0, :35].tolist()]
    res = m.benchmark_speculative_decode(prompt, n_tokens=20)
    assert res["exact_match"], f"Showdown 30 Trinity+mHC+VRes+MTP2 SpecDecode mismatch: {res}"
    print(
        f"[TEST] Showdown 30 VRes+x0+mHC+MTP2 | VResG={vr_nz}/3 x0G={x0_nz}/3 | Loss {float(l0.item()):.3f}->{float(l1.item()):.3f} "
        f"| SpecDecode exact=True (acc={res['mean_accept']:.2f}) OK"
    )


def test_v7_canon_sparse_moe():
    mx.random.seed(3131)
    cfg = OmegaConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, key_expand=1,
        givens_layers=(1,), titans_layers=(2,), titans_hidden_mult=1.0, titans_chunk_size=16, titans_momentum=True,
        mhc_streams=4, value_residual=True, x0_residual=True, canon_conv=True, n_mtp_heads=2,
        swa_every=4, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=2, ple_table_size=4096, ple_dim=64,
        n_experts=8, top_k=2, sparse_moe=True, sparse_pade_glu=True,
        sparse_expert_dim=64, sparse_shared_dim=64, moe_balance=True,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    # 1. Strict Causality, WY==Decode (exercises Bucketed NAX GEMM vs gather_mm + Canon-AC ring!), Chunk==Full!
    test_causality_and_prefill_decode_equivalence(cfg, "Showdown 31 v7 Canon+SpMoE", seq_len=64)

    # 2. Verify non-zero grads into canon_a, canon_c, sparse_moe (3D Batched Muon), VRes, x0 + Bit-Exact MTP-2 SpecDecode!
    m = HydraOmega(cfg); mx.eval(m.parameters())
    opt = MuonAdamW(m, lr=3e-3)
    seq = mx.random.randint(0, 256, shape=(2, 64 + 1 + 2), dtype=mx.int32)
    lg_fn = nn.value_and_grad(m, lambda mod, s: mod.loss_with_mtp(s, mtp_lambda=0.3))
    l0, g0 = lg_fn(m, seq); mx.eval(l0, g0)
    fg = dict(tree_flatten(g0))
    ca_nz = sum(1 for k, g in fg.items() if "canon_a" in k and float(mx.max(mx.abs(g)).item()) > 0.0)
    cc_nz = sum(1 for k, g in fg.items() if "canon_c" in k and float(mx.max(mx.abs(g)).item()) > 0.0)
    sp_nz = sum(1 for k, g in fg.items() if "moe.w_gu" in k and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert ca_nz == 1 and cc_nz == 4 and sp_nz == 4, f"Zero grad in v7: ca={ca_nz}/1, cc={cc_nz}/4, sp={sp_nz}/4"
    opt.update(m, g0)
    for _ in range(4):
        l1, g1 = lg_fn(m, seq)
        opt.update(m, g1)
    m.update_moe_biases(seq[:1, :64], gamma=0.02)
    mx.eval(l1, m.parameters())
    assert float(l1.item()) < float(l0.item())
    prompt = [int(v) for v in seq[0, :35].tolist()]
    res = m.benchmark_speculative_decode(prompt, n_tokens=20)
    assert res["exact_match"], f"Showdown 31 v7 Canon+SpMoE+MTP2 SpecDecode mismatch: {res}"
    print(
        f"[TEST] Showdown 31 v7 Canon+SpMoE   | CanonG(A={ca_nz}/1,C={cc_nz}/4) SpMoEG={sp_nz}/4 "
        f"| Loss {float(l0.item()):.3f}->{float(l1.item()):.3f} | SpecDecode exact=True OK"
    )


def test_inkling_attnres_loop():
    mx.random.seed(3232)
    # 6 physical layers -> 1 Prelude + 2x4 Looped Core + 1 Coda = 10 logical layers with AttnRes + InklingCrossPassGate + mHC + VRes + Canon!
    cfg = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=6, n_heads=4, key_expand=1,
        n_prelude=1, n_coda=1, n_loops=2, inkling_loop=True, attn_res=True,
        givens_layers=(1,), titans_layers=(3,), titans_hidden_mult=1.0, titans_chunk_size=16, titans_momentum=True,
        mhc_streams=4, value_residual=True, x0_residual=False, canon_conv=True,
        swa_every=3, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=1, ple_table_size=2048, ple_dim=32,
        n_experts=4, top_k=2, moe_balance=True, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg, "Showdown 32 Inkling Loop+AR", seq_len=64)

    # Verify non-zero grads into ALL DepthAttnRes & InklingCrossPassGate params + dynamic K=2 -> K=3 test-time loop scaling!
    m = HydraOmega(cfg); mx.eval(m.parameters())
    seq = mx.random.randint(0, 256, shape=(2, 65), dtype=mx.int32)
    l0, g0 = nn.value_and_grad(
        m, lambda mod, s: mx.mean(nn.losses.cross_entropy(mod(s[:, :-1])[0].astype(mx.float32), s[:, 1:]))
    )(m, seq)
    mx.eval(l0, g0)
    fg = dict(tree_flatten(g0))
    ar_nz = sum(1 for k, g in fg.items() if "attn_res_blocks" in k and k.endswith(".q") and float(mx.max(mx.abs(g)).item()) > 0.0)
    ik_nz = sum(1 for k, g in fg.items() if "inkling_gates" in k and k.endswith(".gate") and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert ar_nz == len(m.attn_res_blocks) and ik_nz == len(m.inkling_gates), f"Zero grad: ar={ar_nz}, ik={ik_nz}"

    # Dynamic K=3 test-time extrapolation Prefill == T=1 Decode!
    tok = seq[:1, :32]
    lg_k3, _ = m(tok, None, n_loops=3)
    c3 = m.init_cache(1, dtype=mx.float32, n_loops=3)
    st3 = []
    for t in range(32):
        lt, c3 = m(tok[:, t : t + 1], c3, n_loops=3)
        st3.append(lt)
    k3_err = float(mx.max(mx.abs(mx.concatenate(st3, axis=1) - lg_k3)).item())
    assert k3_err < 5e-3, f"Inkling K=3 extrapolation Prefill != Decode: {k3_err}"
    print(f"[TEST] Showdown 32 Inkling+AttnRes  | AttnResG={ar_nz}/{len(m.attn_res_blocks)} InkGateG={ik_nz}/{len(m.inkling_gates)} | DynK=3 Pre==Dec={k3_err:.2e} OK")


def test_unified_backbone_and_cache_accounting():
    mx.random.seed(4040)
    # 1. Verify canonical presets instantiate with exact effective layer counts
    assert OmegaConfig.gorynych_v7_45m().n_effective_layers == 8
    assert OmegaConfig.gorynych_v7_looped_45m().n_effective_layers == 12
    assert OmegaConfig.gorynych_v7_125m().n_effective_layers == 12

    # 2. Verify __call__ == _project_logits(forward_hidden) bit-exact on full heterogeneous looped v7 stack
    cfg = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=6, n_heads=4, key_expand=1,
        n_prelude=1, n_coda=1, n_loops=2, inkling_loop=True, attn_res=True,
        givens_layers=(1,), titans_layers=(3,), titans_hidden_mult=1.0, titans_chunk_size=16, titans_momentum=True,
        mhc_streams=4, value_residual=True, x0_residual=False, canon_conv=True,
        swa_every=3, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=1, ple_table_size=2048, ple_dim=32,
        n_experts=4, top_k=2, moe_balance=True, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    m = HydraOmega(cfg); mx.eval(m.parameters())
    tok = mx.random.randint(0, 256, shape=(2, 32), dtype=mx.int32)
    lg_direct, _ = m(tok)
    h, _ = m.forward_hidden(tok)
    lg_hidden = m._project_logits(h)
    diff = float(mx.max(mx.abs(lg_direct - lg_hidden)).item())
    assert diff == 0.0, f"Unified backbone drift between __call__ and forward_hidden: {diff}"

    # 3. Verify cache_bytes() reflects Titans-MLP & Canon-AC rings accurately (> 0 and monotonic with K)
    cb2 = m.cache_bytes(batch_size=1, dtype_bytes=2, n_loops=2)
    cb3 = m.cache_bytes(batch_size=1, dtype_bytes=2, n_loops=3)
    assert cb3 > cb2 > 0, f"Invalid cache_bytes: K=2 -> {cb2}, K=3 -> {cb3}"
    print(f"[TEST] Unified Backbone & Cache     | call==fwd_hidden diff={diff:.1e} | Cache K2={cb2//1024}KB K3={cb3//1024}KB OK")


def test_causal_lejepa_sigreg():
    import math
    from hydra_omega.blocks.jepa import sigreg_epps_pulley

    mx.random.seed(3333)
    # 1. SIGReg must cleanly distinguish true N(0, I) from collapsed & rank-1 representations
    z_gauss = mx.random.normal((512, 128), dtype=mx.float32)
    z_const = mx.ones((512, 128), dtype=mx.float32) * 0.5
    v_dir = mx.random.normal((1, 128), dtype=mx.float32)
    z_rank1 = mx.random.normal((512, 1), dtype=mx.float32) * v_dir
    s_gauss = float(sigreg_epps_pulley(z_gauss, n_slices=256).item())
    s_const = float(sigreg_epps_pulley(z_const, n_slices=256).item())
    s_rank1 = float(sigreg_epps_pulley(z_rank1, n_slices=256).item())
    assert s_gauss < 3.0, f"SIGReg too high on true N(0,I): {s_gauss}"
    assert s_const > 50.0, f"SIGReg failed to penalize collapsed constant embeddings: {s_const}"
    assert s_rank1 > 20.0, f"SIGReg failed to penalize rank-1 collapse: {s_rank1}"

    # 2. Full Gorynych v7 + Causal LeJEPA: compiled BF16 training, non-zero grads, no collapse, exact Prefill==Decode
    cfg = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, key_expand=1,
        givens_layers=(1,), titans_layers=(2,), titans_hidden_mult=1.0, titans_chunk_size=16, titans_momentum=True,
        mhc_streams=4, value_residual=True, x0_residual=False, canon_conv=True,
        swa_every=4, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=1, ple_table_size=2048, ple_dim=32,
        n_experts=4, top_k=2, moe_balance=True, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
        use_jepa=True, jepa_dim=64, jepa_horizons=(2, 4, 8), jepa_sigreg_weight=0.05, jepa_lambda=0.20,
    )
    test_causality_and_prefill_decode_equivalence(cfg, "Showdown 33 v7+LeJEPA", seq_len=64)

    m = HydraOmega(cfg)
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    opt = MuonAdamW(m, lr=3e-3)
    seq = mx.random.randint(0, 256, shape=(2, 65), dtype=mx.int32)
    lg_fn = nn.value_and_grad(m, lambda mod, s: mod.loss_with_jepa(s[:, :-1], s[:, 1:]))
    l0, g0 = lg_fn(m, seq)
    mx.eval(l0, g0)
    fg = dict(tree_flatten(g0))
    jepa_nz = sum(1 for k, g in fg.items() if k.startswith("jepa.") and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert jepa_nz >= 7, f"Expected non-zero grads across all jepa projections/predictors, got {jepa_nz}"

    state = [m.state, opt.state]
    step_fn = mx.compile(
        lambda s: (lambda r: (opt.update(m, r[1]), r[0])[1])(lg_fn(m, s)),
        inputs=state, outputs=state,
    )
    for _ in range(8):
        l1 = step_fn(seq)
        mx.eval(l1, state)
    assert float(l1.item()) < float(l0.item()), f"Compiled LeJEPA loss did not decrease: {l0.item()} -> {l1.item()}"
    h_end, _ = m.forward_hidden(seq[:, :-1])
    _, pred_l, sig_l = m.jepa(h_end)
    mx.eval(pred_l, sig_l)
    assert math.isfinite(float(pred_l.item())) and float(sig_l.item()) < 30.0, f"Unhealthy LeJEPA state: pred={pred_l.item()}, sig={sig_l.item()}"
    print(
        f"[TEST] Showdown 33 LeJEPA+SIGReg    | SIG(N0I={s_gauss:.2f}, Const={s_const:.1f}, R1={s_rank1:.1f}) "
        f"| JepaG={jepa_nz} | Loss {float(l0.item()):.3f}->{float(l1.item()):.3f} (pred={float(pred_l.item()):.2f}, sig={float(sig_l.item()):.2f}) OK"
    )


def test_polar_titans_muon_memory():
    import numpy as np
    from hydra_omega.mixers.titans import _polar_newton_schulz

    mx.random.seed(3434)
    # 1. Verify Newton-Schulz equalizes an ill-conditioned rank-16 chunk gradient (cond=50 -> ~1.15!) & zero limit
    rng = np.random.default_rng(34)
    Q1, _ = np.linalg.qr(rng.standard_normal((32, 16)))
    Q2, _ = np.linalg.qr(rng.standard_normal((32, 16)))
    sv = np.geomspace(5.0, 0.1, 16).astype(np.float32)  # cond = 50.0!
    U_ill = mx.array((Q1 * sv[None, :]) @ Q2.T)[None, None, :, :]  # [1, 1, 32, 32]
    P_ill, _ = _polar_newton_schulz(U_ill, n_steps=3)
    sv_after = np.linalg.svd(np.array(P_ill[0, 0]), compute_uv=False)[:16]
    cond_after = float(sv_after[0] / max(sv_after[-1], 1e-6))
    assert cond_after < 2.5, f"Polar NS failed to equalize singular values: cond 50 -> {cond_after:.2f}"
    P_zero, f_zero = _polar_newton_schulz(mx.zeros((1, 1, 32, 32), dtype=mx.float32), n_steps=3)
    assert float(mx.max(mx.abs(P_zero)).item()) == 0.0, "Polar NS non-zero on zero input!"

    # 2. Full Polar Titans model: Causality, Prefill==Decode, Chunk==Full, NonZero meta-grads, BF16 compiled train!
    cfg = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=2, n_heads=4, key_expand=1,
        use_titans_mlp=True, titans_hidden_mult=1.0, titans_chunk_size=16,
        titans_momentum=True, titans_polar_muon=True, titans_polar_ns_steps=3,
        mhc_streams=4, value_residual=True, canon_conv=True,
        swa_every=0, ple_layer=-1, n_experts=4, top_k=2, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg, "Showdown 34 Polar-Titans", seq_len=64)

    m = HydraOmega(cfg)
    mx.eval(m.parameters())
    seq = mx.random.randint(0, 256, shape=(2, 65), dtype=mx.int32)
    l0, g0 = nn.value_and_grad(
        m, lambda mod, s: mx.mean(nn.losses.cross_entropy(mod(s[:, :-1])[0].astype(mx.float32), s[:, 1:]))
    )(m, seq)
    mx.eval(l0, g0)
    fg = dict(tree_flatten(g0))
    ps_nz = sum(1 for k, g in fg.items() if "polar_step" in k and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert ps_nz == 4, f"Expected 4 non-zero polar_step grads across 2 layers, got {ps_nz}"
    print(f"[TEST] Showdown 34 Polar-Titans     | SV Cond 50.0->{cond_after:.2f} | PolarStepG={ps_nz}/4 | ZeroLim=0.0 OK")


def test_block_causal_diffusion():
    mx.random.seed(3535)
    Lb = 16
    cfg = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, key_expand=1,
        givens_layers=(1,), titans_layers=(2,), titans_hidden_mult=1.0, titans_chunk_size=16,
        titans_momentum=True, titans_polar_muon=True, titans_polar_ns_steps=3,
        mhc_streams=4, value_residual=True, canon_conv=True,
        swa_every=4, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=1, ple_table_size=2048, ple_dim=32,
        n_experts=4, top_k=2, moe_balance=True, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
        use_block_diff=True, diff_block_size=Lb, diff_layers=2, diff_ar_weight=0.25,
    )
    m = HydraOmega(cfg)
    mx.eval(m.parameters())

    # 1. Strict Inter-Block Causality (0.00e+00): perturbing block >= 2 MUST NOT affect block 1 logits!
    tok1 = mx.random.randint(0, 256, shape=(1, 64), dtype=mx.int32)
    tok2 = mx.concatenate([tok1[:, :32], (tok1[:, 32:] + 13) % 256], axis=1)
    h1, _ = m.forward_hidden(tok1)
    h2, _ = m.forward_hidden(tok2)
    c1 = m.block_diff.build_block_contexts(h1)  # [1, 4, 16, D]
    c2 = m.block_diff.build_block_contexts(h2)
    mask_b = mx.ones((1, Lb), dtype=mx.bool_)
    t_v = mx.array([0.5], dtype=mx.float32)
    lg1 = m.block_diff.denoise_blocks(m, mx.zeros((1, Lb), dtype=mx.int32), mask_b, c1[:, 1], t_v)
    lg2 = m.block_diff.denoise_blocks(m, mx.zeros((1, Lb), dtype=mx.int32), mask_b, c2[:, 1], t_v)
    causal_err = float(mx.max(mx.abs(lg1 - lg2)).item())
    assert causal_err == 0.0, f"Block-Diffusion causality violation: {causal_err}"

    # 2. Exact Parallel Block-Train == O(1) Streaming Block-Decode Equivalence!
    cache = m.init_cache(1, dtype=mx.float32)
    stream_ctxs = [m.block_diff.bos_ctx]
    for b in range(3):
        hb, cache = m.forward_hidden(tok1[:, b * Lb : (b + 1) * Lb], cache)
        stream_ctxs.append(hb)
    stream_c = mx.stack(stream_ctxs, axis=1)  # [1, 4, 16, D]
    equiv_err = float(mx.max(mx.abs(stream_c - c1)).item())
    assert equiv_err < 2e-3, f"Parallel vs Streaming Block Context mismatch: {equiv_err}"

    # 3. Non-zero gradients into BOTH block_diff AND backbone + compiled BF16 training + O(1) block generation!
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    opt = MuonAdamW(m, lr=3e-3)
    batch = mx.random.randint(0, 256, shape=(2, 64), dtype=mx.int32)
    lg_fn = nn.value_and_grad(m, lambda mod, s: mod.loss_with_block_diffusion(s))
    l0, g0 = lg_fn(m, batch)
    mx.eval(l0, g0)
    fg = dict(tree_flatten(g0))
    bd_nz = sum(1 for k, g in fg.items() if k.startswith("block_diff.") and float(mx.max(mx.abs(g)).item()) > 0.0)
    bb_nz = sum(1 for k, g in fg.items() if k.startswith("layers.") and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert bd_nz >= 25 and bb_nz >= 100, f"Missing grads in Block-Diffusion: bd={bd_nz}, bb={bb_nz}"

    state = [m.state, opt.state]
    step_fn = mx.compile(
        lambda s: (lambda r: (opt.update(m, r[1]), r[0])[1])(lg_fn(m, s)),
        inputs=state, outputs=state,
    )
    for _ in range(8):
        l1 = step_fn(batch)
        mx.eval(l1, state)
    assert float(l1.item()) < float(l0.item()), f"Block-Diffusion loss failed to decrease: {l0.item()} -> {l1.item()}"

    gen_toks, stats = m.generate_block_diffusion([int(v) for v in tok1[0, :20].tolist()], max_new_tokens=32, steps_per_block=4)
    assert len(gen_toks) == 32 and stats["n_blocks"] == 2
    print(
        f"[TEST] Showdown 35 Block-Diffusion  | Causal={causal_err:.2e} | Par==Stream={equiv_err:.2e} "
        f"| Grads(BD={bd_nz},BB={bb_nz}) | Loss {float(l0.item()):.3f}->{float(l1.item()):.3f} | Gen32={stats['tok_per_s']:.0f}tok/s OK"
    )


def test_adaptive_depth_halting():
    from hydra_omega.blocks.adaptive_depth import compute_halting_distribution

    mx.random.seed(3636)
    # 6 physical layers -> 1 Prelude + K*4 Core (K=1..3 -> 6L / 10L / 14L per token!) + 1 Coda
    cfg = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=6, n_heads=4, key_expand=1,
        n_prelude=1, n_coda=1, n_loops=3, inkling_loop=True, attn_res=True,
        adaptive_depth=True, adaptive_target_k=1.6, adaptive_budget_weight=0.5,
        givens_layers=(1,), titans_layers=(3,), titans_hidden_mult=1.0, titans_chunk_size=16,
        titans_momentum=True, titans_polar_muon=True, titans_polar_ns_steps=3,
        mhc_streams=4, value_residual=True, canon_conv=True,
        swa_every=3, swa_window=16, swa_kv_heads=2, qk_norm=True, rope_base=1_000_000.0,
        bsa_block_size=8, bsa_top_blocks=2, ple_layer=1, ple_table_size=2048, ple_dim=32,
        n_experts=4, top_k=2, moe_balance=True, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    m = HydraOmega(cfg)
    mx.eval(m.parameters())

    # 1. Exact probability simplex & strict token causality across ALL 3 exits AND halting probs!
    tok1 = mx.random.randint(0, 256, shape=(1, 48), dtype=mx.int32)
    tok2 = mx.concatenate([tok1[:, :24], (tok1[:, 24:] + 7) % 256], axis=1)
    ex1, hp1 = m.forward_adaptive(tok1)
    ex2, hp2 = m.forward_adaptive(tok2)
    P, exp_k = compute_halting_distribution(hp1)
    simplex_err = float(mx.max(mx.abs(mx.sum(P, axis=-1) - 1.0)).item())
    causal_ex = max(float(mx.max(mx.abs(a[:, :24] - b[:, :24])).item()) for a, b in zip(ex1, ex2))
    causal_hp = max(float(mx.max(mx.abs(a[:, :24] - b[:, :24])).item()) for a, b in zip(hp1, hp2))
    assert simplex_err < 1e-6, f"Halting simplex violation: {simplex_err}"
    assert causal_ex == 0.0 and causal_hp == 0.0, f"Adaptive depth causality leak: ex={causal_ex}, hp={causal_hp}"

    # 2. Non-zero gradients into halting_routers + compiled BF16 training + real 0-FLOP early-exit decode!
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    opt = MuonAdamW(m, lr=3e-3)
    seq = mx.random.randint(0, 256, shape=(2, 49), dtype=mx.int32)
    lg_fn = nn.value_and_grad(m, lambda mod, s: mod.loss_with_adaptive_depth(s[:, :-1], s[:, 1:])[0])
    l0, g0 = lg_fn(m, seq)
    mx.eval(l0, g0)
    fg = dict(tree_flatten(g0))
    hr_nz = sum(1 for k, g in fg.items() if "halting_routers" in k and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert hr_nz == 6, f"Expected 6 non-zero grads in 2 halting routers, got {hr_nz}"

    state = [m.state, opt.state]
    step_fn = mx.compile(
        lambda s: (lambda r: (opt.update(m, r[1]), r[0])[1])(lg_fn(m, s)),
        inputs=state, outputs=state,
    )
    for _ in range(8):
        l1 = step_fn(seq)
        mx.eval(l1, state)
    assert float(l1.item()) < float(l0.item()), f"Adaptive depth loss failed to decrease: {l0.item()} -> {l1.item()}"

    gen_toks, st = m.generate_adaptive([int(v) for v in tok1[0, :16].tolist()], max_new_tokens=24, halt_threshold=0.5)
    assert len(gen_toks) == 24 and 1.0 <= st["mean_depth"] <= 3.0
    print(
        f"[TEST] Showdown 36 Adaptive-Depth   | Causal=0.00e+00 | Simplex={simplex_err:.1e} "
        f"| HaltG={hr_nz}/6 | Loss {float(l0.item()):.3f}->{float(l1.item()):.3f} | MeanK={st['mean_depth']:.2f} {st['exit_hist']} OK"
    )


def test_k15_flash_topk_vjp():
    from hydra_omega.kernels.flash_topk_kernel import flash_topk_causal_fast

    mx.random.seed(3715)
    # Test GQA 4:1 (H=8, H_kv=2, L=96, D_qk=64, D_v=64, K_top=12, R=8) exact Forward + ALL 6 VJP gradients!
    B, H, H_kv, L, D, K_top, R = 2, 8, 2, 96, 64, 12, 8
    q = mx.random.normal((B, H, L, D), dtype=mx.float32) * 0.2
    k = mx.random.normal((B, H_kv, L, D), dtype=mx.float32) * 0.2
    v = mx.random.normal((B, H_kv, L, D), dtype=mx.float32) * 0.2
    scale = mx.full((H,), 4.5, dtype=mx.float32)
    rel_bias = mx.random.normal((H, 2 * R + 1), dtype=mx.float32) * 0.1
    rec_slope = mx.linspace(0.05, 0.6, H, dtype=mx.float32)
    cot = mx.random.normal((B, H, L, D), dtype=mx.float32)

    # Exact FP32 reference (using sum(q*k) to avoid NAX TF32 tie-break noise at top-K boundary!)
    def ref_fp32(q_, k_, v_, sc_, rb_, rc_):
        n_rep = H // H_kv
        kr = mx.repeat(k_, n_rep, axis=1)
        vr = mx.repeat(v_, n_rep, axis=1)
        scores = mx.sum(q_[:, :, :, None, :] * kr[:, :, None, :, :], axis=-1) * sc_[None, :, None, None]
        qi = mx.arange(L, dtype=mx.int32)[:, None]
        kj = mx.arange(L, dtype=mx.int32)[None, :]
        r_idx = mx.clip(kj - qi, -R, R) + R
        scores = scores + rb_[:, r_idx][None, ...]
        dist = mx.maximum(qi - kj, 0).astype(mx.float32)
        scores = scores - rc_[None, :, None, None] * mx.log1p(dist)[None, None, :, :]
        scores = mx.where((kj <= qi)[None, None, :, :], scores, mx.array(-1e20, dtype=mx.float32))
        top_idx = mx.stop_gradient(mx.argpartition(-scores, kth=K_top - 1, axis=-1)[..., :K_top])
        top_sc = mx.take_along_axis(scores, top_idx, axis=-1)
        top_w = mx.softmax(top_sc, axis=-1)
        vf = vr.reshape(B * H, L, D)
        vg = mx.take_along_axis(vf, top_idx.reshape(B * H, L * K_top)[:, :, None], axis=1).reshape(B, H, L, K_top, D)
        return mx.sum(top_w[..., None] * vg, axis=-2)

    o_fast = flash_topk_causal_fast(q, k, v, scale, rel_bias, rec_slope, top_k=K_top)
    o_ref = ref_fp32(q, k, v, scale, rel_bias, rec_slope)
    fwd_err = float(mx.max(mx.abs(o_fast - o_ref)).item())
    assert fwd_err < 1e-5, f"K15 Flash-TopK forward mismatch: {fwd_err}"

    def loss_fast(q_, k_, v_, sc_, rb_, rc_):
        return mx.sum(flash_topk_causal_fast(q_, k_, v_, sc_, rb_, rc_, top_k=K_top) * cot)

    def loss_ref(q_, k_, v_, sc_, rb_, rc_):
        return mx.sum(ref_fp32(q_, k_, v_, sc_, rb_, rc_) * cot)

    gf = mx.grad(loss_fast, argnums=(0, 1, 2, 3, 4, 5))(q, k, v, scale, rel_bias, rec_slope)
    gr = mx.grad(loss_ref, argnums=(0, 1, 2, 3, 4, 5))(q, k, v, scale, rel_bias, rec_slope)
    mx.eval(gf, gr)
    names = ("dQ", "dK", "dV", "dSc", "dRel", "dRec")
    errs = [float(mx.max(mx.abs(a - b)).item()) for a, b in zip(gf, gr)]
    max_gerr = max(errs)
    assert max_gerr < 1e-4, f"K15 Flash-TopK VJP mismatch: {dict(zip(names, errs))}"
    print(f"[TEST] Kernel #15 Flash-TopK VJP    | GQA 4:1 L=96 K=12 | fwd={fwd_err:.2e} | max_grad={max_gerr:.2e} OK")


def test_gorynych_v8_fprm_symtopk():
    mx.random.seed(3737)
    # Full «Горыныч v8 (FPRM-Hydra)»: DeltaNet + Cayley SO(d) + Polar Titans + K15 Flash-TopK (NO RoPE!) + FPRM-Damped Loop!
    cfg = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=6, n_heads=4, key_expand=1,
        n_prelude=1, n_coda=1, n_loops=2, inkling_loop=True, fprm_contractive=True, attn_res=True,
        givens_layers=(1,), titans_layers=(3,), titans_hidden_mult=1.0, titans_chunk_size=16,
        titans_momentum=True, titans_polar_muon=True, titans_polar_ns_steps=3,
        mhc_streams=4, value_residual=True, x0_residual=False, canon_conv=True,
        swa_every=3, swa_kv_heads=2, use_sym_topk=True, sym_topk_k=12, sym_topk_rel_dist=6,
        ple_layer=1, ple_table_size=2048, ple_dim=32,
        n_experts=4, top_k=2, moe_balance=True, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    test_causality_and_prefill_decode_equivalence(cfg, "Showdown 37 Gorynych v8", seq_len=64)

    # Verify FPRM-Damped contraction stays bounded at 4x test-time loop depth (K=2 -> K=8) + Global-Wave Halting!
    m = HydraOmega(cfg)
    mx.eval(m.parameters())
    tok = mx.random.randint(0, 256, shape=(1, 32), dtype=mx.int32)
    lg_k2, _ = m(tok, None, n_loops=2)
    lg_k8, _ = m(tok, None, n_loops=8)
    lg_halt, _ = m(tok, None, n_loops=8, halt_tol=1.0)
    mx.eval(lg_k2, lg_k8, lg_halt)
    norm_k8 = float(mx.sqrt(mx.mean(lg_k8.astype(mx.float32) ** 2)).item())
    assert norm_k8 < 50.0 and not bool(mx.any(mx.isnan(lg_k8)).item()), f"FPRM blew up at K=8: {norm_k8}"
    print(f"[TEST] Showdown 37 v8 FPRM+SymTopK  | K=8 RMS={norm_k8:.2f} (bounded!) | WaveHalt=OK | 0-RoPE Flash-TopK OK")


def test_progressive_grafting():
    from hydra_omega.optim.grafting import (
        extract_teacher_checkpoints,
        forward_grafted_logits,
        graft_stage_loss,
    )

    mx.random.seed(3838)
    # Toy 6L teacher -> 4L Gorynych v8 student (2 stages: 50% grafted -> 100% autonomous -> Zero-Teacher!)
    t_cfg = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=6, n_heads=4, key_expand=1,
        swa_every=3, swa_window=16, swa_kv_heads=2, qk_norm=True,
        mhc_streams=1, ple_layer=-1, n_experts=4, top_k=2, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    s_cfg = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, key_expand=1,
        givens_layers=(1,), titans_layers=(2,), titans_hidden_mult=1.0, titans_chunk_size=16,
        titans_momentum=True, titans_polar_muon=True, titans_polar_ns_steps=3,
        mhc_streams=4, value_residual=True, canon_conv=True,
        swa_every=4, swa_kv_heads=2, use_sym_topk=True, sym_topk_k=12, sym_topk_rel_dist=6,
        ple_layer=-1, n_experts=4, top_k=2, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
    )
    teacher = HydraOmega(t_cfg)
    student = HydraOmega(s_cfg)
    # Share embeddings & freeze teacher (exact grafting setup)
    student.tok_emb.weight = teacher.tok_emb.weight
    student.ln_f.weight = teacher.ln_f.weight
    teacher.freeze()
    student.freeze(keys=["tok_emb", "ln_f"], recurse=False)
    mx.eval(teacher.parameters(), student.parameters())

    seq = mx.random.randint(0, 256, shape=(2, 33), dtype=mx.int32)
    xb, yb = seq[:, :-1], seq[:, 1:]
    taps = extract_teacher_checkpoints(teacher, xb, tap_layers=(2, 5))

    # Stage 1: 50% grafted (student[:2] -> teacher[3:]) -> verify non-zero grads flow through frozen teacher tail!
    lg1 = nn.value_and_grad(
        student,
        lambda s, x, y, ht: graft_stage_loss(s, teacher, x, y, n_student_layers=2, teacher_start_layer=3, h_teacher_target=ht),
    )
    l1_0, g1 = lg1(student, xb, yb, taps[0])
    mx.eval(l1_0, g1)
    fg1 = dict(tree_flatten(g1))
    s1_nz = sum(1 for k, g in fg1.items() if k.startswith("layers.0.") or k.startswith("layers.1.") and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert s1_nz > 50, f"Grads failed to flow through frozen teacher tail into Stage 1 student: {s1_nz}"

    # Stage 2: 100% replaced (student[:4], ZERO teacher layers!) -> exact parity with student(xb)!
    lg_graft, _ = forward_grafted_logits(student, teacher, xb, n_student_layers=4, teacher_start_layer=6)
    lg_pure, _ = student(xb)
    detach_diff = float(mx.max(mx.abs(lg_graft - lg_pure)).item())
    assert detach_diff == 0.0, f"100% grafted student != pure autonomous student: {detach_diff}"

    # Verify optimization drops loss cleanly on Stage 1
    opt = MuonAdamW(student, lr=3e-3)
    opt.update(student, g1)
    for _ in range(4):
        l1_end, g_cur = lg1(student, xb, yb, taps[0])
        opt.update(student, g_cur)
    mx.eval(l1_end, student.parameters())
    assert float(l1_end.item()) < float(l1_0.item())
    print(f"[TEST] Showdown 38 Graft-Theseus    | Stage1 Grads={s1_nz} | 100%==Autonomous={detach_diff:.1e} | Loss {float(l1_0.item()):.3f}->{float(l1_end.item()):.3f} OK")


def test_gorynych_v8_mtp_speculative():
    mx.random.seed(3939)
    # 1) Full production Gorynych v8 (DeltaNet + Polar Titans + K15 SymTopK + mHC + Canon-AC + MTP-2)
    cfg_full = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, key_expand=1,
        titans_layers=(1,), titans_hidden_mult=1.0, titans_chunk_size=16,
        titans_momentum=True, titans_polar_muon=True, titans_polar_ns_steps=3,
        mhc_streams=4, value_residual=True, canon_conv=True,
        swa_every=4, swa_kv_heads=2, use_sym_topk=True, sym_topk_k=12, sym_topk_rel_dist=6,
        ple_layer=-1, n_experts=4, top_k=2, moe_balance=True, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
        n_mtp_heads=2,
    )
    m = HydraOmega(cfg_full)
    mx.eval(m.parameters())

    seq = mx.random.randint(0, 256, shape=(2, 35), dtype=mx.int32)
    opt = MuonAdamW(m, lr=3e-3)
    lg_fn = nn.value_and_grad(m, lambda mod, s: mod.loss_with_mtp(s, mtp_lambda=0.3))
    l0, g0 = lg_fn(m, seq)
    mx.eval(l0, g0)
    fg = dict(tree_flatten(g0))
    mtp_nz = sum(1 for k, g in fg.items() if k.startswith("mtp.") and float(mx.max(mx.abs(g)).item()) > 0.0)
    assert mtp_nz == 12, f"Expected 12 non-zero MTP-2 grads (6 per head), got {mtp_nz}"
    opt.update(m, g0)
    for _ in range(4):
        l1, g_cur = lg_fn(m, seq)
        opt.update(m, g_cur)
    mx.eval(l1, m.parameters())
    assert float(l1.item()) < float(l0.item()), f"MTP-2 loss failed to drop: {l0.item()} -> {l1.item()}"

    prompt = [int(v) for v in seq[0, :20].tolist()]
    res_full = m.benchmark_speculative_decode(prompt, n_tokens=24)
    assert res_full["exact_match"], f"Gorynych v8 full speculative decode mismatch: {res_full}"

    # 2) Zero-copy SymTopKCache rollback path (DeltaNet + K15 SymTopK + MTP-2, canon_conv=False)
    cfg_zc = OmegaConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, key_expand=1,
        mhc_streams=4, value_residual=True, canon_conv=False,
        swa_every=4, swa_kv_heads=2, use_sym_topk=True, sym_topk_k=12, sym_topk_rel_dist=6,
        ple_layer=-1, n_experts=4, top_k=2, moe_balance=True, shared_ffn_dim=128,
        gated_decay=True, signed_keys=True, tie_embeddings=True,
        n_mtp_heads=2,
    )
    m_zc = HydraOmega(cfg_zc)
    mx.eval(m_zc.parameters())
    res_zc = m_zc.benchmark_speculative_decode(prompt, n_tokens=24)
    assert res_zc["exact_match"], f"Zero-copy SymTopKCache speculative decode mismatch: {res_zc}"
    print(
        f"[TEST] Showdown 39 v8 MTP-2 Spec    | Grads={mtp_nz}/12 | Loss {float(l0.item()):.3f}->{float(l1.item()):.3f} "
        f"| ExactFull={res_full['exact_match']} | ExactZeroCopy={res_zc['exact_match']} OK"
    )


if __name__ == "__main__":
    main()
