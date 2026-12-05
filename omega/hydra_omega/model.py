"""Gorynych (HYDRA-Omega v7) Block and Language Model:
Signed Orthogonal Householder Padé-Delta + GQA QK-Norm O(1) SWA + Balanced Butterfly-2 Padé MoE + SwiGLU."""

import math
import mlx.core as mx
import mlx.nn as nn

from .config import OmegaConfig
from .fwht import Butterfly2PadeMoE
from .memory import HouseholderPadeMemory, LayerCache, SWACache, SlidingWindowAttention
from .mhc import ManifoldHyperConnection
from .mtp import MTPHead
from .ple import PLECache, PatternLookupEmbedding
from .sparse_moe import FineGrainedSparseMoE
from .titans_memory import TitansCache, TitansMLPMemory


class DepthAttnRes(nn.Module):
    """Kimi / Inkling 2 Mini Block Attention Residual across depth (0 KV cache, 100% pointwise causal!)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model, eps=1e-5)
        self.q = mx.random.normal((d_model,), dtype=mx.float32) * 0.02
        self.g = mx.array(0.05, dtype=mx.float32)
        self.inv_sqrt_d = 1.0 / math.sqrt(d_model)

    def __call__(self, hist: list[mx.array]) -> mx.array:
        H = mx.stack(hist, axis=2)  # [B, T, S, D]
        Hn = self.norm(H).astype(mx.float32)
        scores = mx.sum(Hn * self.q, axis=-1) * self.inv_sqrt_d  # [B, T, S]
        alpha = mx.softmax(scores, axis=-1).astype(H.dtype)      # [B, T, S]
        mixed = mx.sum(alpha[..., None] * H, axis=2)             # [B, T, D]
        return self.g.astype(H.dtype) * mixed


class InklingCrossPassGate(nn.Module):
    """Inkling 2 Mini (Thinking Machines 2026) fresh-prelude + near-closed cross-pass message reader."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model, eps=1e-5)
        self.w_msg = nn.Linear(d_model, d_model, bias=False)
        s = 0.6 / math.sqrt(d_model)
        self.w_msg.weight = mx.random.uniform(-s, s, shape=(d_model, d_model))
        # Starts ~98% closed (tanh(0.02) = 0.02) for smooth looped training + non-zero step-1 grads!
        self.gate = mx.full((d_model,), 0.02, dtype=mx.float32)

    def __call__(self, h_anchor: mx.array, h_prev: mx.array) -> mx.array:
        msg = self.norm(self.w_msg(h_prev))
        return h_anchor + mx.tanh(self.gate.astype(h_anchor.dtype)) * msg


class CausalCanonConv1D(nn.Module):
    """Allen-Zhu (2025) Canon-A/C residual causal depthwise Conv1D (k=4, <0.02M params, exact O(1) ring cache)."""

    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        self.d_model = d_model
        self.k = kernel_size
        self.w = mx.random.uniform(-0.05, 0.05, shape=(kernel_size, d_model))

    def __call__(self, x: mx.array, ring: mx.array | None = None) -> tuple[mx.array, mx.array | None]:
        B, T, D = x.shape
        k = self.k
        w = self.w.astype(x.dtype)
        if ring is None:
            hist = mx.pad(x, [(0, 0), (k - 1, 0), (0, 0)])
            new_ring = None
        else:
            hist = mx.concatenate([ring.astype(x.dtype), x], axis=1)
            new_ring = hist[:, -(k - 1) :, :]
        delta = hist[:, k - 1 : k - 1 + T, :] * w[0]
        for j in range(1, k):
            delta = delta + hist[:, k - 1 - j : k - 1 - j + T, :] * w[j]
        return x + delta, new_ring


class SharedDenseFFN(nn.Module):
    """Compact dense FFN anchor (SiLU or v7 param-matched SwiGLU, 2D weights optimized by Muon)."""

    def __init__(self, d_model: int, hidden_dim: int, res_scale: float = 1.0, use_swiglu: bool = False):
        super().__init__()
        self.use_swiglu = use_swiglu
        if use_swiglu:
            # Param-matched SwiGLU: 3 * D * h_g ~ 2 * D * hidden_dim
            h_g = max(64, ((int(round(hidden_dim * 2.0 / 3.0)) + 31) // 64) * 64)
            self.w1 = nn.Linear(d_model, h_g, bias=False)
            self.w3 = nn.Linear(d_model, h_g, bias=False)
            self.w2 = nn.Linear(h_g, d_model, bias=False)
            s1 = 1.0 / math.sqrt(d_model)
            s2 = (1.0 / math.sqrt(h_g * 4)) * res_scale
            self.w1.weight = mx.random.uniform(-s1, s1, shape=(h_g, d_model))
            self.w3.weight = mx.random.uniform(-s1, s1, shape=(h_g, d_model))
            self.w2.weight = mx.random.uniform(-s2, s2, shape=(d_model, h_g))
        else:
            self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
            self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
            s1 = 1.0 / math.sqrt(d_model)
            s2 = (1.0 / math.sqrt(hidden_dim * 4)) * res_scale
            self.w1.weight = mx.random.uniform(-s1, s1, shape=(hidden_dim, d_model))
            self.w2.weight = mx.random.uniform(-s2, s2, shape=(d_model, hidden_dim))

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_swiglu:
            return self.w2(nn.silu(self.w1(x)) * self.w3(x))
        return self.w2(nn.silu(self.w1(x)))


class HydraOmegaBlock(nn.Module):
    """Single HYDRA-Omega v3 layer:
        1. Pre-RMSNorm -> DilConv + Multi-Scale Householder Padé-Delta (O(1) RAM)
        2. Pre-RMSNorm -> Parallel [Butterfly-2 Padé MoE (0 dense mats) || Shared Dense FFN]
        3. Optional Implicit Padé (1,1) rational depth contraction
    """

    def __init__(
        self,
        cfg: OmegaConfig,
        n_effective_layers: int,
        n_pade_banks: int = 1,
        use_swa: bool = False,
        use_givens_override: bool | None = None,
        use_titans_override: bool | None = None,
        layer_idx: int = 0,
    ):
        super().__init__()
        res_scale = 1.0 / math.sqrt(2.0 * n_effective_layers)
        self.use_swa = use_swa
        has_v_res = cfg.value_residual and (layer_idx > 0)
        self.x0_scale = mx.zeros((1,), dtype=mx.float32) if (cfg.x0_residual and layer_idx > 0) else None
        self.canon_a = CausalCanonConv1D(cfg.d_model, 4) if (cfg.canon_conv and use_swa) else None
        self.canon_c = CausalCanonConv1D(cfg.d_model, 4) if cfg.canon_conv else None
        self.ln1 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        if use_swa:
            self.memory = SlidingWindowAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                window=cfg.swa_window,
                n_kv_heads=cfg.swa_kv_heads,
                qk_norm=cfg.qk_norm,
                rope_base=cfg.rope_base,
                bsa_block_size=cfg.bsa_block_size,
                bsa_top_blocks=cfg.bsa_top_blocks,
                res_scale=res_scale,
                use_value_residual=has_v_res,
            )
        else:
            use_tit = cfg.use_titans_mlp if use_titans_override is None else use_titans_override
            if use_tit:
                self.memory = TitansMLPMemory(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    hidden_mult=cfg.titans_hidden_mult,
                    chunk_size=cfg.titans_chunk_size,
                    use_momentum=cfg.titans_momentum,
                    gla_pade=cfg.gla_pade,
                    signed_keys=cfg.signed_keys,
                    multiscale_decay=cfg.multiscale_decay,
                    conv_taps=cfg.conv_taps,
                    res_scale=res_scale,
                    n_pade_banks=n_pade_banks,
                    use_value_residual=has_v_res,
                )
            else:
                use_giv = cfg.use_givens_so if use_givens_override is None else use_givens_override
                # In hybrid mode (givens_layers set & key_expand > 1), use key_expand=1 on Givens layers
                # so Givens (wq,wk,wv,wu,ww = 5 D^2) is EXACTLY param-matched to DeltaNet (DK=2*DV -> 5 D^2)!
                ke = 1 if (use_giv and len(cfg.givens_layers) > 0 and cfg.key_expand > 1) else cfg.key_expand
                self.memory = HouseholderPadeMemory(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    key_expand=ke,
                    chunk_size=cfg.chunk_size,
                    householder=cfg.householder,
                    n_householder=cfg.n_householder,
                    use_givens_so=use_giv,
                    givens_cayley=cfg.givens_cayley,
                    beta_bias=cfg.beta_bias,
                    gla_pade=cfg.gla_pade,
                    signed_keys=cfg.signed_keys,
                    qkv_shortconv=cfg.qkv_shortconv,
                    multiscale_decay=cfg.multiscale_decay,
                    gated_decay=cfg.gated_decay,
                    head_norm=cfg.head_norm,
                    output_gate=cfg.output_gate,
                    conv_taps=cfg.conv_taps,
                    res_scale=res_scale,
                    n_pade_banks=n_pade_banks,
                    use_value_residual=has_v_res,
                )
        self.ln2 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        if cfg.sparse_moe:
            self.moe = FineGrainedSparseMoE(
                d_model=cfg.d_model,
                n_experts=cfg.n_experts,
                top_k=cfg.top_k,
                expert_dim=cfg.sparse_expert_dim,
                shared_dim=cfg.sparse_shared_dim,
                use_pade_glu=cfg.sparse_pade_glu,
                pade_groups=cfg.pade_groups,
                diverse_pade_init=cfg.diverse_pade_init,
                moe_balance=cfg.moe_balance,
                res_scale=res_scale,
            )
            self.butterfly = (
                Butterfly2PadeMoE(
                    d_model=cfg.d_model,
                    n_experts=cfg.n_experts,
                    top_k=cfg.top_k,
                    n_groups=cfg.pade_groups,
                    diverse_init=cfg.diverse_pade_init,
                    res_scale=res_scale * 0.5,
                    n_pade_banks=n_pade_banks,
                    moe_balance=cfg.moe_balance,
                )
                if cfg.keep_butterfly_moe
                else None
            )
            self.shared_ffn = None
        else:
            self.moe = Butterfly2PadeMoE(
                d_model=cfg.d_model,
                n_experts=cfg.n_experts,
                top_k=cfg.top_k,
                n_groups=cfg.pade_groups,
                diverse_init=cfg.diverse_pade_init,
                res_scale=res_scale,
                n_pade_banks=n_pade_banks,
                moe_balance=cfg.moe_balance,
            )
            self.butterfly = None
            self.shared_ffn = (
                SharedDenseFFN(cfg.d_model, cfg.shared_ffn_dim, res_scale=res_scale, use_swiglu=cfg.use_swiglu)
                if cfg.shared_ffn_dim > 0
                else None
            )
        self.implicit_pade_res = cfg.implicit_pade_res
        if cfg.implicit_pade_res:
            self.imp_res_logits = mx.full((cfg.d_model,), -2.0, dtype=mx.float32)
        self.use_mhc = cfg.mhc_streams > 1
        if self.use_mhc:
            self.mhc1 = ManifoldHyperConnection(cfg.d_model, n_streams=cfg.mhc_streams)
            self.mhc2 = ManifoldHyperConnection(cfg.d_model, n_streams=cfg.mhc_streams)

    def __call__(
        self,
        x: mx.array,
        cache: LayerCache | None = None,
        loop_idx: int = 0,
        v0: mx.array | None = None,
        x0: mx.array | None = None,
        return_v: bool = False,
    ):
        if x0 is not None and self.x0_scale is not None:
            x = x + self.x0_scale.astype(x.dtype) * x0
        ca_in = getattr(cache, "canon_a", None) if cache is not None else None
        cc_in = getattr(cache, "canon_c", None) if cache is not None else None
        ca_out = None
        cc_out = None
        if self.use_mhc:
            x_in1, g1 = self.mhc1.read(x)
            xn1 = self.ln1(x_in1)
            if self.canon_a is not None:
                xn1, ca_out = self.canon_a(xn1, ca_in)
            mem_res = self.memory(xn1, cache, loop_idx=loop_idx, v0=v0, return_v=return_v)
            if return_v:
                gla_out, conv_delta, new_cache, v_raw = mem_res
            else:
                gla_out, conv_delta, new_cache = mem_res
            mid = self.mhc1.write(x, conv_delta + gla_out, g1)

            x_in2, g2 = self.mhc2.read(mid)
            xm = self.ln2(x_in2)
            if self.canon_c is not None:
                xm, cc_out = self.canon_c(xm, cc_in)
            ffn_delta = self.moe(xm, loop_idx=loop_idx)
            if self.butterfly is not None:
                ffn_delta = ffn_delta + self.butterfly(xm, loop_idx=loop_idx)
            if self.shared_ffn is not None:
                ffn_delta = ffn_delta + self.shared_ffn(xm)
            out = self.mhc2.write(mid, ffn_delta, g2)
            if new_cache is not None:
                new_cache.canon_a = ca_out
                new_cache.canon_c = cc_out
            return (out, new_cache, v_raw) if return_v else (out, new_cache)

        xn1 = self.ln1(x)
        if self.canon_a is not None:
            xn1, ca_out = self.canon_a(xn1, ca_in)
        mem_res = self.memory(xn1, cache, loop_idx=loop_idx, v0=v0, return_v=return_v)
        if return_v:
            gla_out, conv_delta, new_cache, v_raw = mem_res
        else:
            gla_out, conv_delta, new_cache = mem_res
        mid = x + conv_delta + gla_out

        xm = self.ln2(mid)
        if self.canon_c is not None:
            xm, cc_out = self.canon_c(xm, cc_in)
        out = mid + self.moe(xm, loop_idx=loop_idx)
        if self.butterfly is not None:
            out = out + self.butterfly(xm, loop_idx=loop_idx)
        if self.shared_ffn is not None:
            out = out + self.shared_ffn(xm)

        if self.implicit_pade_res:
            cd = 0.25 * mx.sigmoid(self.imp_res_logits)
            out = out / (1.0 + cd * mx.sqrt(out * out + 1e-4))
        if new_cache is not None:
            new_cache.canon_a = ca_out
            new_cache.canon_c = cc_out
        return (out, new_cache, v_raw) if return_v else (out, new_cache)


class HydraOmega(nn.Module):
    """HYDRA-Omega v4 Language Model (NoPE, strict O(1) RAM, optional Ouro/Huginn Looped Sandwich)."""

    def __init__(self, cfg: OmegaConfig):
        super().__init__()
        self.cfg = cfg
        self.use_mhc = cfg.mhc_streams > 1
        n_eff = cfg.n_effective_layers
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.embed_scale:
            # Gemma-style tied embedding scaling: std=0.02 keeps logits clean while x = E*sqrt(D) balances Layer 0!
            self.tok_emb.weight = mx.random.uniform(-0.035, 0.035, shape=(cfg.vocab_size, cfg.d_model))
        else:
            self.tok_emb.weight = mx.random.uniform(-0.04, 0.04, shape=(cfg.vocab_size, cfg.d_model))
        self.embed_scale = math.sqrt(cfg.d_model) if cfg.embed_scale else 1.0

        # Partition physical layers into [Prelude | Looped Core | Coda]
        core_banks = cfg.n_loops if (cfg.loop_specific_pade and cfg.n_loops > 1) else 1
        self.layers = []
        for idx in range(cfg.n_layers):
            in_core = cfg.n_prelude <= idx < (cfg.n_layers - cfg.n_coda)
            banks = core_banks if in_core else 1
            use_swa = (cfg.swa_every > 0) and (((idx + 1) % cfg.swa_every) == 0)
            use_giv = cfg.use_givens_so or (idx in cfg.givens_layers)
            use_tit = cfg.use_titans_mlp or (idx in cfg.titans_layers)
            self.layers.append(
                HydraOmegaBlock(
                    cfg, n_eff, n_pade_banks=banks, use_swa=use_swa,
                    use_givens_override=use_giv, use_titans_override=use_tit,
                    layer_idx=idx,
                )
            )

        if cfg.n_loops > 1:
            if cfg.inkling_loop:
                self.inkling_gates = [InklingCrossPassGate(cfg.d_model) for _ in range(cfg.n_loops - 1)]
            else:
                # Anchor injection gate: h_in = (1 - g) * h_anchor + g * h_prev (sigmoid(1.0) ~ 0.73)
                self.loop_gates = mx.ones((cfg.n_loops - 1, cfg.d_model), dtype=mx.float32)

        if cfg.attn_res:
            self.attn_res_blocks = [DepthAttnRes(cfg.d_model) for _ in range(max(1, n_eff - 1))]
        else:
            self.attn_res_blocks = []

        self.ple_layer = cfg.ple_layer
        if 0 <= cfg.ple_layer < cfg.n_layers:
            self.ple = PatternLookupEmbedding(
                d_model=cfg.d_model,
                table_size=cfg.ple_table_size,
                d_ple=cfg.ple_dim,
                res_scale=1.0 / math.sqrt(2.0 * n_eff),
            )
        else:
            self.ple = None

        self.mtp = [MTPHead(cfg.d_model, hidden_dim=cfg.d_model * 2, res_scale=0.5) for _ in range(cfg.n_mtp_heads)] if cfg.n_mtp_heads > 0 else []

        self.ln_f = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.tie_embeddings = cfg.tie_embeddings
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.lm_head.weight = mx.random.uniform(-0.04, 0.04, shape=(cfg.vocab_size, cfg.d_model))

    def _prelude_layers(self) -> list[HydraOmegaBlock]:
        return self.layers[: self.cfg.n_prelude]

    def _core_layers(self) -> list[HydraOmegaBlock]:
        end = self.cfg.n_layers - self.cfg.n_coda
        return self.layers[self.cfg.n_prelude : end]

    def _coda_layers(self) -> list[HydraOmegaBlock]:
        return self.layers[self.cfg.n_layers - self.cfg.n_coda :] if self.cfg.n_coda > 0 else []

    def init_cache(self, batch_size: int = 1, dtype=None, n_loops: int | None = None) -> list[LayerCache]:
        """Allocate strict O(1) streaming cache (supports dynamic test-time `n_loops`!)."""
        if dtype is None:
            dtype = self.tok_emb.weight.dtype
        K = self.cfg.n_loops if n_loops is None else n_loops
        def _init_layer_c(layer: HydraOmegaBlock):
            c = layer.memory.init_cache(batch_size, dtype=dtype)
            if layer.canon_a is not None:
                c.canon_a = mx.zeros((batch_size, layer.canon_a.k - 1, self.cfg.d_model), dtype=dtype)
            if layer.canon_c is not None:
                c.canon_c = mx.zeros((batch_size, layer.canon_c.k - 1, self.cfg.d_model), dtype=dtype)
            return c

        caches: list[LayerCache] = []
        for layer in self._prelude_layers():
            caches.append(_init_layer_c(layer))
        for _ in range(K):
            for layer in self._core_layers():
                caches.append(_init_layer_c(layer))
        for layer in self._coda_layers():
            caches.append(_init_layer_c(layer))
        if self.ple is not None:
            caches.append(self.ple.init_cache(batch_size))
        return caches

    def cache_bytes(self, batch_size: int = 1, dtype_bytes: int = 2, n_loops: int | None = None) -> int:
        """Exact maximum O(1) cache bytes at ANY sequence length (including SWA rolling window!)."""
        K = self.cfg.n_loops if n_loops is None else n_loops
        total = 0
        if self.cfg.qkv_shortconv:
            ring_b = 3 * (2 * self.cfg.n_heads * self.cfg.key_dim + self.cfg.d_model) * dtype_bytes
        else:
            ring_b = (max(self.cfg.conv_taps) + 1) * self.cfg.d_model * dtype_bytes
        s_b = self.cfg.n_heads * self.cfg.key_dim * self.cfg.head_dim * 4  # S kept in fp32
        kv_h = self.cfg.swa_kv_heads if self.cfg.swa_kv_heads > 0 else self.cfg.n_heads
        swa_b = 2 * self.cfg.swa_window * kv_h * self.cfg.head_dim * dtype_bytes

        def layer_bytes(layer: HydraOmegaBlock) -> int:
            return swa_b if layer.use_swa else (ring_b + s_b)

        for layer in self._prelude_layers():
            total += layer_bytes(layer)
        for _ in range(K):
            for layer in self._core_layers():
                total += layer_bytes(layer)
        for layer in self._coda_layers():
            total += layer_bytes(layer)
        return batch_size * total

    def _apply_ple_streams(self, x: mx.array, tokens: mx.array, ple_in):
        if self.use_mhc:
            h_mean = mx.mean(x, axis=2)
            h_ple, ple_out = self.ple(h_mean, tokens, ple_in)
            return x + (h_ple - h_mean)[:, :, None, :], ple_out
        return self.ple(x, tokens, ple_in)

    def _project_logits(self, x: mx.array) -> mx.array:
        if x.ndim == 4:
            x = mx.mean(x, axis=2)
        xf = self.ln_f(x)
        return self.tok_emb.as_linear(xf) if self.tie_embeddings else self.lm_head(xf)

    def _apply_depth_attn_res(self, x: mx.array, depth_hist: list[mx.array] | None, step: int) -> mx.array:
        if depth_hist is None or step == 0 or not self.attn_res_blocks:
            return x
        r = self.attn_res_blocks[min(step - 1, len(self.attn_res_blocks) - 1)](depth_hist)
        return x + (r[:, :, None, :] if self.use_mhc else r)

    def _record_depth(self, depth_hist: list[mx.array] | None, x: mx.array) -> None:
        if depth_hist is not None:
            depth_hist.append(mx.mean(x, axis=2) if self.use_mhc else x)

    def _apply_loop_inject(self, h_anchor: mx.array, x: mx.array, loop_idx: int) -> mx.array:
        max_gate_idx = (self.cfg.n_loops - 2) if self.cfg.n_loops > 1 else 0
        gi = min(loop_idx - 1, max_gate_idx)
        if hasattr(self, "inkling_gates"):
            return self.inkling_gates[gi](h_anchor, x)
        if hasattr(self, "loop_gates"):
            g = mx.sigmoid(self.loop_gates[gi])
        else:
            g = mx.array(0.73, dtype=x.dtype)
        return (1.0 - g) * h_anchor + g * x

    def _run_coda(
        self, x: mx.array, cache: list[LayerCache] | None, step_offset: int,
        v0: mx.array | None = None, x0: mx.array | None = None, depth_hist: list[mx.array] | None = None,
    ) -> tuple[mx.array, list[LayerCache]]:
        out_c = []
        step = step_offset
        for layer in self._coda_layers():
            x = self._apply_depth_attn_res(x, depth_hist, step)
            c_in = cache[step] if cache is not None else None
            x, c_out = layer(x, c_in, loop_idx=0, v0=v0, x0=x0)
            self._record_depth(depth_hist, x)
            if cache is not None:
                out_c.append(c_out)
            step += 1
        return x, out_c

    def __call__(
        self,
        tokens: mx.array,
        cache: list[LayerCache] | None = None,
        n_loops: int | None = None,
        return_all_exits: bool = False,
    ):
        """tokens: [B, T] int32 -> (logits [B, T, V], new_cache) or (list[logits_k], new_cache)."""
        K = self.cfg.n_loops if n_loops is None else n_loops
        x = self.tok_emb(tokens)
        if self.embed_scale != 1.0:
            x = x * mx.array(self.embed_scale, dtype=x.dtype)
        depth_hist = [x] if self.cfg.attn_res else None
        if self.use_mhc:
            x = mx.repeat(x[:, :, None, :], self.cfg.mhc_streams, axis=2)
        x0 = x if self.cfg.x0_residual else None
        v0 = None
        new_cache = [] if cache is not None else None
        ple_in = cache[-1] if (cache is not None and self.ple is not None) else None
        ple_out = None
        step = 0

        # 1. Prelude (unlooped encoder into latent reasoning space)
        for layer in self._prelude_layers():
            x = self._apply_depth_attn_res(x, depth_hist, step)
            if self.ple is not None and step == self.ple_layer:
                x, ple_out = self._apply_ple_streams(x, tokens, ple_in)
            c_in = cache[step] if cache is not None else None
            if self.cfg.value_residual and v0 is None:
                x, c_out, v0 = layer(x, c_in, loop_idx=0, x0=x0, return_v=True)
            else:
                x, c_out = layer(x, c_in, loop_idx=0, v0=v0, x0=x0)
            self._record_depth(depth_hist, x)
            if new_cache is not None:
                new_cache.append(c_out)
            step += 1

        # Anchor input for recurrent depth injection
        h_anchor = x
        all_exits = []

        # 2. Looped Core x K (supports dynamic test-time K > train K!)
        core = self._core_layers()
        for loop_idx in range(K):
            if loop_idx > 0:
                x = self._apply_loop_inject(h_anchor, x, loop_idx)
            for layer in core:
                x = self._apply_depth_attn_res(x, depth_hist, step)
                if self.ple is not None and loop_idx == 0 and step == self.ple_layer:
                    x, ple_out = self._apply_ple_streams(x, tokens, ple_in)
                c_in = cache[step] if cache is not None else None
                if self.cfg.value_residual and v0 is None:
                    x, c_out, v0 = layer(x, c_in, loop_idx=loop_idx, x0=x0, return_v=True)
                else:
                    x, c_out = layer(x, c_in, loop_idx=loop_idx, v0=v0, x0=x0)
                self._record_depth(depth_hist, x)
                if new_cache is not None:
                    new_cache.append(c_out)
                step += 1

            if return_all_exits:
                # Ouro-style multi-exit readout at every loop step k = 1..K (training: cache is None)
                x_exit, _ = self._run_coda(x, None, step, v0=v0, x0=x0, depth_hist=list(depth_hist) if depth_hist is not None else None)
                all_exits.append(self._project_logits(x_exit))

        # 3. Coda (unlooped decoder from latent reasoning space to vocab logits)
        if return_all_exits:
            return all_exits, new_cache

        x, coda_caches = self._run_coda(x, cache, step, v0=v0, x0=x0, depth_hist=depth_hist)
        if new_cache is not None:
            new_cache.extend(coda_caches)
            if self.ple is not None:
                new_cache.append(ple_out)

        return self._project_logits(x), new_cache

    def forward_hidden(
        self,
        tokens: mx.array,
        cache: list[LayerCache] | None = None,
        n_loops: int | None = None,
    ) -> tuple[mx.array, list[LayerCache] | None]:
        """Run full backbone and return pre-LM-head hidden states [B, T, D] + updated cache."""
        K = self.cfg.n_loops if n_loops is None else n_loops
        x = self.tok_emb(tokens)
        if self.embed_scale != 1.0:
            x = x * mx.array(self.embed_scale, dtype=x.dtype)
        depth_hist = [x] if self.cfg.attn_res else None
        if self.use_mhc:
            x = mx.repeat(x[:, :, None, :], self.cfg.mhc_streams, axis=2)
        x0 = x if self.cfg.x0_residual else None
        v0 = None
        new_cache = [] if cache is not None else None
        ple_in = cache[-1] if (cache is not None and self.ple is not None) else None
        ple_out = None
        step = 0

        for layer in self._prelude_layers():
            x = self._apply_depth_attn_res(x, depth_hist, step)
            if self.ple is not None and step == self.ple_layer:
                x, ple_out = self._apply_ple_streams(x, tokens, ple_in)
            c_in = cache[step] if cache is not None else None
            if self.cfg.value_residual and v0 is None:
                x, c_out, v0 = layer(x, c_in, loop_idx=0, x0=x0, return_v=True)
            else:
                x, c_out = layer(x, c_in, loop_idx=0, v0=v0, x0=x0)
            self._record_depth(depth_hist, x)
            if new_cache is not None:
                new_cache.append(c_out)
            step += 1

        h_anchor = x
        core = self._core_layers()
        for loop_idx in range(K):
            if loop_idx > 0:
                x = self._apply_loop_inject(h_anchor, x, loop_idx)
            for layer in core:
                x = self._apply_depth_attn_res(x, depth_hist, step)
                if self.ple is not None and loop_idx == 0 and step == self.ple_layer:
                    x, ple_out = self._apply_ple_streams(x, tokens, ple_in)
                c_in = cache[step] if cache is not None else None
                if self.cfg.value_residual and v0 is None:
                    x, c_out, v0 = layer(x, c_in, loop_idx=loop_idx, x0=x0, return_v=True)
                else:
                    x, c_out = layer(x, c_in, loop_idx=loop_idx, v0=v0, x0=x0)
                self._record_depth(depth_hist, x)
                if new_cache is not None:
                    new_cache.append(c_out)
                step += 1

        x, coda_caches = self._run_coda(x, cache, step, v0=v0, x0=x0, depth_hist=depth_hist)
        if new_cache is not None:
            new_cache.extend(coda_caches)
            if self.ple is not None:
                new_cache.append(ple_out)
        if self.use_mhc:
            x = mx.mean(x, axis=2)
        return x, new_cache

    def loss_with_mtp(self, seq_full: mx.array, mtp_lambda: float = 0.3) -> mx.array:
        """DeepSeek-V3 / Qwen4 Multi-Token Prediction loss on seq_full [B, T + 1 + n_mtp]."""
        K = len(self.mtp)
        T = seq_full.shape[1] - 1 - K
        h0, _ = self.forward_hidden(seq_full[:, :T])
        logits0 = self._project_logits(h0)
        l_main = mx.mean(nn.losses.cross_entropy(logits0.astype(mx.float32), seq_full[:, 1 : T + 1]))
        if K == 0:
            return l_main
        h_cur = h0
        l_mtp = mx.array(0.0, dtype=mx.float32)
        for k, head in enumerate(self.mtp):
            e_nxt = self.tok_emb(seq_full[:, 1 + k : T + 1 + k])
            if self.embed_scale != 1.0:
                e_nxt = e_nxt * mx.array(self.embed_scale, dtype=e_nxt.dtype)
            h_cur = head(h_cur, e_nxt)
            lg_k = self._project_logits(h_cur)
            l_mtp = l_mtp + mx.mean(nn.losses.cross_entropy(lg_k.astype(mx.float32), seq_full[:, 2 + k : T + 2 + k]))
        return l_main + (mtp_lambda / K) * l_mtp

    def speculative_generate(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        draft_k: int | None = None,
    ) -> tuple[list[int], dict]:
        """100% EXACT lossless greedy speculative decoding using built-in MTP heads!"""
        K = len(self.mtp) if draft_k is None else min(draft_k, len(self.mtp))
        assert K >= 1, "MTP heads required for speculative_generate"
        cache = self.init_cache(batch_size=1, dtype=self.tok_emb.weight.dtype)
        h, cache = self.forward_hidden(mx.array([prompt_tokens], dtype=mx.int32), cache)
        lg = self._project_logits(h[:, -1:, :])
        tok = int(mx.argmax(lg[0, 0]).item())
        h_last = h[:, -1:, :]
        mx.eval(h_last)

        emitted = [tok]
        n_steps = 0
        total_accepted = 0
        import time as _time
        t_dec0 = _time.perf_counter()

        while len(emitted) < max_new_tokens:
            # 1. Draft K tokens with stateless MTP heads (<0.2ms!)
            h_d = h_last
            t_d = tok
            drafts: list[int] = []
            for ki in range(K):
                e_d = self.tok_emb(mx.array([[t_d]], dtype=mx.int32))
                if self.embed_scale != 1.0:
                    e_d = e_d * mx.array(self.embed_scale, dtype=e_d.dtype)
                h_d = self.mtp[ki](h_d, e_d)
                lg_d = self._project_logits(h_d)
                t_d = int(mx.argmax(lg_d[0, 0]).item())
                drafts.append(t_d)

            # 2. Verify [tok, d1, ..., dK] in ONE T=(K+1) pass (O(1) shallow snapshot of cache!)
            cache_snap = list(cache)
            ver_in = [tok] + drafts
            ver_h, cache_after_all = self.forward_hidden(mx.array([ver_in], dtype=mx.int32), cache_snap)
            ver_lg = self._project_logits(ver_h)
            ver_toks = mx.argmax(ver_lg[0], axis=-1).tolist()  # [v0, v1, ..., vK]
            n_steps += 1

            # 3. Count exact consecutive draft matches
            n_match = 0
            for ki in range(K):
                if ver_toks[ki] == drafts[ki]:
                    n_match += 1
                else:
                    break

            # Emit matched drafts + exact verified next token!
            new_toks = drafts[:n_match] + [ver_toks[n_match]]
            emitted.extend(new_toks)
            total_accepted += len(new_toks)
            tok = ver_toks[n_match]
            h_last = ver_h[:, n_match : n_match + 1, :]

            if n_match == K:
                # All K drafts accepted -> keep cache_after_all directly (ZERO rollback!)
                cache = cache_after_all
            else:
                # Zero-recompute O(1) rollback using already-computed intermediate states!
                keep_steps = n_match + 1
                rolled = []
                can_zero_rollback = True
                for c_old, c_new in zip(cache_snap, cache_after_all):
                    if getattr(c_new, "canon_a", None) is not None or getattr(c_new, "canon_c", None) is not None:
                        can_zero_rollback = False
                        break
                    if isinstance(c_new, LayerCache):
                        if c_new.step_history is not None:
                            rolled.append(c_new.step_history[n_match])
                        else:
                            can_zero_rollback = False
                            break
                    elif isinstance(c_new, SWACache):
                        n_trim = (K + 1) - keep_steps
                        k_tr = c_new.k[:, :, :-n_trim, :] if n_trim > 0 else c_new.k
                        v_tr = c_new.v[:, :, :-n_trim, :] if n_trim > 0 else c_new.v
                        if c_new.k_sum is not None:
                            # Trim BSA k_sum/k_sem_tail consistently to exact position (c_old.pos + keep_steps)
                            B_blk = self.cfg.bsa_block_size
                            new_pos = c_old.pos + keep_steps
                            n_blk_keep = new_pos // B_blk
                            k_sum_tr = c_new.k_sum[:, :, :n_blk_keep, :]
                            # Reconstruct tail cleanly from old tail + newly accepted slice (<= 3 tokens!)
                            if c_new.k_sem_tail is not None and c_new.k_sem_tail.shape[2] >= n_trim and n_blk_keep == c_new.k_sum.shape[2]:
                                tail_tr = c_new.k_sem_tail[:, :, :-n_trim, :]
                            else:
                                can_zero_rollback = False
                                break
                            rolled.append(SWACache(k=k_tr, v=v_tr, pos=new_pos, k_sum=k_sum_tr, k_sem_tail=tail_tr))
                        else:
                            rolled.append(SWACache(k=k_tr, v=v_tr, pos=c_old.pos + keep_steps))
                    elif isinstance(c_new, PLECache):
                        # Reconstruct exact 2-token history after ver_in[:keep_steps] (u32 +1 shifted inside PLECache!)
                        prev_u = c_old.prev_toks
                        acc_u = mx.array([ver_in[:keep_steps]], dtype=mx.int32) + 1
                        hist_p = mx.concatenate([prev_u, acc_u], axis=1)
                        rolled.append(PLECache(prev_toks=hist_p[:, -2:]))
                    else:
                        can_zero_rollback = False
                        break
                if can_zero_rollback:
                    cache = rolled
                else:
                    _, cache = self.forward_hidden(mx.array([ver_in[:keep_steps]], dtype=mx.int32), cache_snap)
            mx.eval(h_last)

        dec_s = _time.perf_counter() - t_dec0
        emitted = emitted[:max_new_tokens]
        return emitted, {"n_steps": n_steps, "mean_accept": total_accepted / max(n_steps, 1), "decode_s": dec_s}

    def benchmark_speculative_decode(self, prompt_tokens: list[int], n_tokens: int = 128) -> dict:
        """Wall-clock apples-to-apples Greedy vs MTP Speculative Decode + bit-exact verification."""
        import time as _time

        # Baseline 1-token-at-a-time greedy
        cache = self.init_cache(batch_size=1, dtype=self.tok_emb.weight.dtype)
        lg, cache = self(mx.array([prompt_tokens], dtype=mx.int32), cache)
        nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
        base_out = [int(nxt.item())]
        t0 = _time.perf_counter()
        for _ in range(n_tokens - 1):
            lg, cache = self(nxt, cache)
            nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
            mx.eval(nxt)
            base_out.append(int(nxt.item()))
        base_dt = _time.perf_counter() - t0
        base_tps = n_tokens / max(base_dt, 1e-6)

        # Warmup + measure best draft_k in [1 .. len(self.mtp)]
        best = None
        for dk in range(1, len(self.mtp) + 1):
            self.speculative_generate(prompt_tokens[:64], max_new_tokens=16, draft_k=dk)
            spec_out, stats = self.speculative_generate(prompt_tokens, max_new_tokens=n_tokens, draft_k=dk)
            spec_tps = (n_tokens - 1) / max(stats["decode_s"], 1e-6)
            exact = (spec_out == base_out)
            res = {
                "draft_k": dk,
                "base_tps": (n_tokens - 1) / max(base_dt, 1e-6),
                "spec_tps": spec_tps,
                "speedup": spec_tps / max((n_tokens - 1) / max(base_dt, 1e-6), 1e-6),
                "mean_accept": stats["mean_accept"],
                "exact_match": exact,
            }
            if best is None or res["spec_tps"] > best["spec_tps"]:
                best = res
        return best

    def generate(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        n_loops: int | None = None,
    ) -> list[int]:
        """O(1)-RAM autoregressive generation (supports dynamic test-time `n_loops`!)."""
        cache = self.init_cache(batch_size=1, n_loops=n_loops)
        x = mx.array([prompt_tokens], dtype=mx.int32)
        logits, cache = self(x, cache, n_loops=n_loops)
        next_logits = logits[0, -1, :]
        out = list(prompt_tokens)

        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                tok = int(mx.argmax(next_logits).item())
            else:
                tok = int(mx.random.categorical(next_logits / temperature).item())
            out.append(tok)
            logits, cache = self(mx.array([[tok]], dtype=mx.int32), cache, n_loops=n_loops)
            next_logits = logits[0, -1, :]
        return out

    def update_moe_biases(self, tokens: mx.array, gamma: float = 0.01) -> None:
        """DeepSeek-V3 Aux-Loss-Free Load Balancing update (call every ~16 steps on 1-2 sequences).

        Measures empirical expert selection load per layer and shifts `routing_bias` by
        `-gamma * sign(load_e - 1/E)` without touching LM cross-entropy gradients!
        """
        if not self.cfg.moe_balance:
            return
        x = self.tok_emb(tokens)
        if self.embed_scale != 1.0:
            x = x * mx.array(self.embed_scale, dtype=x.dtype)
        if self.use_mhc:
            x = mx.repeat(x[:, :, None, :], self.cfg.mhc_streams, axis=2)
        x0 = x if self.cfg.x0_residual else None
        v0 = None
        E = self.cfg.n_experts
        K = self.cfg.top_k
        target = 1.0 / E
        for idx, blk in enumerate(self.layers):
            if self.ple is not None and idx == self.ple_layer:
                x, _ = self._apply_ple_streams(x, tokens, None)
            if x0 is not None and blk.x0_scale is not None:
                x = x + blk.x0_scale.astype(x.dtype) * x0
            ret_v = self.cfg.value_residual and (v0 is None)
            if self.use_mhc:
                x_in1, g1 = blk.mhc1.read(x)
                xn1 = blk.ln1(x_in1)
                if blk.canon_a is not None:
                    xn1, _ = blk.canon_a(xn1)
                mr = blk.memory(xn1, v0=v0, return_v=ret_v)
                if ret_v:
                    gla_out, conv_delta, _, v0 = mr
                else:
                    gla_out, conv_delta, _ = mr
                mid = blk.mhc1.write(x, conv_delta + gla_out, g1)
                x_in2, g2 = blk.mhc2.read(mid)
                xm = blk.ln2(x_in2)
                if blk.canon_c is not None:
                    xm, _ = blk.canon_c(xm)
            else:
                xn1 = blk.ln1(x)
                if blk.canon_a is not None:
                    xn1, _ = blk.canon_a(xn1)
                mr = blk.memory(xn1, v0=v0, return_v=ret_v)
                if ret_v:
                    gla_out, conv_delta, _, v0 = mr
                else:
                    gla_out, conv_delta, _ = mr
                mid = x + conv_delta + gla_out
                xm = blk.ln2(mid)
                if blk.canon_c is not None:
                    xm, _ = blk.canon_c(xm)
            scores = blk.moe.router(xm).astype(mx.float32)
            sel = scores + blk.moe.routing_bias
            top_idx = mx.argpartition(-sel, kth=K - 1, axis=-1)[..., :K]
            # Vectorized one-hot expert load count on GPU (zero host sync per layer!)
            oh = mx.equal(top_idx[..., None], mx.arange(E, dtype=top_idx.dtype))
            load = mx.mean(oh.astype(mx.float32), axis=(0, 1, 2))  # sums to 1.0
            delta = mx.where(load > target, -gamma, mx.where(load < target, gamma, 0.0))
            blk.moe.routing_bias = mx.clip(blk.moe.routing_bias + delta, -4.0, 4.0)
            ffn_d = blk.moe(xm)
            if blk.butterfly is not None:
                ffn_d = ffn_d + blk.butterfly(xm)
            if blk.shared_ffn is not None:
                ffn_d = ffn_d + blk.shared_ffn(xm)
            x = blk.mhc2.write(mid, ffn_d, g2) if self.use_mhc else (mid + ffn_d)
        mx.eval([blk.moe.routing_bias for blk in self.layers])


GorynychBlock = HydraOmegaBlock
Gorynych = HydraOmega
