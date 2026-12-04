"""Strict Mathematical Invariant Verification Suite for HYDRA-Omega v3 (MLX)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from hydra_omega import HydraOmega, MuonAdamW, OmegaConfig, fwht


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
    from hydra_omega.pade import init_gla_pade, pade_rational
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

    print("\nALL MATHEMATICAL INVARIANTS PASSED!")


if __name__ == "__main__":
    main()
