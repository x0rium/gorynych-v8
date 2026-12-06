"""«Горыныч v7» (HYDRA-Omega) Block and Unified Language Model Backbone.

Canonical v7 Stack:
  - 4-Stream Birkhoff Sinkhorn-Knopp mHC (K14) + ResFormer Value-Residual + Allen-Zhu Canon-AC
  - 3:1 Heterogeneous Sequence Mixers:
      DeltaNet DK=128 (K4/K6/K10) + Cayley Givens SO(d) (K12b) + Titans-MLP (K13) + Pre-RoPE BSA (K8/K9)
  - Layer-2 Context-Gated PLE + Butterfly-2 Padé MoE (K5) || SharedDenseFFN (or FineGrainedSparseMoE)
  - Optional Inkling-Looped Core (DepthAttnRes + InklingCrossPassGate) & Lossless MTP-2 SpecDecode
"""

from __future__ import annotations

import math
import time

import mlx.core as mx
import mlx.nn as nn

from .blocks.adaptive_depth import TokenHaltingRouter, ponder_adaptive_loss
from .blocks.attn_res import DepthAttnRes, InklingCrossPassGate
from .blocks.block_diffusion import BlockDiffusionDecoder
from .blocks.canon import CausalCanonConv1D
from .blocks.ffn import SharedDenseFFN
from .blocks.fwht import Butterfly2PadeMoE
from .blocks.jepa import CausalLeJEPAHead
from .blocks.mhc import ManifoldHyperConnection
from .blocks.mtp import MTPHead
from .blocks.ple import PLECache, PatternLookupEmbedding
from .blocks.sparse_moe import FineGrainedSparseMoE
from .config import OmegaConfig
from .mixers.bsa import SWACache, SlidingWindowAttention
from .mixers.deltanet import HouseholderPadeMemory, LayerCache
from .mixers.sym_topk import SymTopKAttention, SymTopKCache
from .mixers.titans import TitansCache, TitansMLPMemory


class HydraOmegaBlock(nn.Module):
    """Single «Горыныч v7» layer with unified mHC / standard residual sublayer pipeline."""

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
            if cfg.use_sym_topk:
                self.memory = SymTopKAttention(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    n_kv_heads=cfg.swa_kv_heads,
                    top_k=cfg.sym_topk_k,
                    max_rel_dist=cfg.sym_topk_rel_dist,
                    sym_head_frac=cfg.sym_topk_sym_frac,
                    res_scale=res_scale,
                    use_value_residual=has_v_res,
                )
            else:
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
                    polar_muon=cfg.titans_polar_muon,
                    polar_ns_steps=cfg.titans_polar_ns_steps,
                )
            else:
                use_giv = cfg.use_givens_so if use_givens_override is None else use_givens_override
                # In hybrid mode, key_expand=1 on Givens layers param-matches DeltaNet DK=2*DV (5 D^2 each)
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

    def _ffn_delta(self, xm: mx.array, loop_idx: int = 0) -> mx.array:
        delta = self.moe(xm, loop_idx=loop_idx)
        if self.butterfly is not None:
            delta = delta + self.butterfly(xm, loop_idx=loop_idx)
        if self.shared_ffn is not None:
            delta = delta + self.shared_ffn(xm)
        return delta

    def __call__(
        self,
        x: mx.array,
        cache: LayerCache | SWACache | TitansCache | None = None,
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

        # 1. Sequence Mixer Sublayer
        if self.use_mhc:
            x_in1, g1 = self.mhc1.read(x)
        else:
            x_in1 = x
        xn1 = self.ln1(x_in1)
        if self.canon_a is not None:
            xn1, ca_out = self.canon_a(xn1, ca_in)
        mem_res = self.memory(xn1, cache, loop_idx=loop_idx, v0=v0, return_v=return_v)
        if return_v:
            gla_out, conv_delta, new_cache, v_raw = mem_res
        else:
            gla_out, conv_delta, new_cache = mem_res
        mem_delta = conv_delta + gla_out
        mid = self.mhc1.write(x, mem_delta, g1) if self.use_mhc else (x + mem_delta)

        # 2. Channel Mixer Sublayer
        if self.use_mhc:
            x_in2, g2 = self.mhc2.read(mid)
        else:
            x_in2 = mid
        xm = self.ln2(x_in2)
        if self.canon_c is not None:
            xm, cc_out = self.canon_c(xm, cc_in)
        ffn_delta = self._ffn_delta(xm, loop_idx=loop_idx)
        out = self.mhc2.write(mid, ffn_delta, g2) if self.use_mhc else (mid + ffn_delta)

        if not self.use_mhc and self.implicit_pade_res:
            cd = 0.25 * mx.sigmoid(self.imp_res_logits)
            out = out / (1.0 + cd * mx.sqrt(out * out + 1e-4))
        if new_cache is not None:
            new_cache.canon_a = ca_out
            new_cache.canon_c = cc_out
        return (out, new_cache, v_raw) if return_v else (out, new_cache)


class HydraOmega(nn.Module):
    """«Горыныч v7» Language Model (Unified Backbone, Strict O(1) Recurrent RAM, Optional Looped Core & MTP)."""

    def __init__(self, cfg: OmegaConfig):
        super().__init__()
        self.cfg = cfg
        self.use_mhc = cfg.mhc_streams > 1
        n_eff = cfg.n_effective_layers

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        emb_range = 0.035 if cfg.embed_scale else 0.04
        self.tok_emb.weight = mx.random.uniform(-emb_range, emb_range, shape=(cfg.vocab_size, cfg.d_model))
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
            if cfg.fprm_contractive:
                # Krasnoselskii-Mann Contractive Fixed-Point Iteration on RMS-sphere (exp-pade FPRM-Damped!)
                self.fprm_norm = nn.RMSNorm(cfg.d_model, eps=1e-5)
                self.fprm_eta_logit = mx.zeros((cfg.d_model,), dtype=mx.float32)  # sigmoid(0) = 0.5 damping
            if cfg.inkling_loop:
                self.inkling_gates = [InklingCrossPassGate(cfg.d_model) for _ in range(cfg.n_loops - 1)]
            else:
                self.loop_gates = mx.ones((cfg.n_loops - 1, cfg.d_model), dtype=mx.float32)

        self.attn_res_blocks = (
            [DepthAttnRes(cfg.d_model) for _ in range(max(1, n_eff - 1))] if cfg.attn_res else []
        )

        self.halting_routers = (
            [TokenHaltingRouter(cfg.d_model) for _ in range(cfg.n_loops - 1)]
            if (cfg.adaptive_depth and cfg.n_loops > 1)
            else []
        )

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

        self.mtp = (
            [MTPHead(cfg.d_model, hidden_dim=cfg.d_model * 2, res_scale=0.5) for _ in range(cfg.n_mtp_heads)]
            if cfg.n_mtp_heads > 0
            else []
        )

        self.jepa = (
            CausalLeJEPAHead(
                d_model=cfg.d_model,
                latent_dim=cfg.jepa_dim,
                horizons=cfg.jepa_horizons,
                sigreg_weight=cfg.jepa_sigreg_weight,
            )
            if cfg.use_jepa
            else None
        )

        self.block_diff = (
            BlockDiffusionDecoder(
                d_model=cfg.d_model,
                block_size=cfg.diff_block_size,
                n_layers=cfg.diff_layers,
                n_heads=cfg.n_heads,
            )
            if cfg.use_block_diff
            else None
        )

        self.ln_f = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.tie_embeddings = cfg.tie_embeddings
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.lm_head.weight = mx.random.uniform(-0.04, 0.04, shape=(cfg.vocab_size, cfg.d_model))

    def _prelude_layers(self) -> list[HydraOmegaBlock]:
        return self.layers[: self.cfg.n_prelude]

    def _core_layers(self) -> list[HydraOmegaBlock]:
        return self.layers[self.cfg.n_prelude : self.cfg.n_layers - self.cfg.n_coda]

    def _coda_layers(self) -> list[HydraOmegaBlock]:
        return self.layers[self.cfg.n_layers - self.cfg.n_coda :] if self.cfg.n_coda > 0 else []

    def init_cache(self, batch_size: int = 1, dtype=None, n_loops: int | None = None) -> list:
        """Allocate strict O(1) streaming cache (supports dynamic test-time `n_loops`)."""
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

        caches = [_init_layer_c(layer) for layer in self._prelude_layers()]
        for _ in range(K):
            for layer in self._core_layers():
                caches.append(_init_layer_c(layer))
        for layer in self._coda_layers():
            caches.append(_init_layer_c(layer))
        if self.ple is not None:
            caches.append(self.ple.init_cache(batch_size))
        return caches

    def cache_bytes(self, batch_size: int = 1, dtype_bytes: int = 2, n_loops: int | None = None) -> int:
        """Exact maximum O(1) recurrent + SWA window cache bytes at ANY sequence length."""
        K = self.cfg.n_loops if n_loops is None else n_loops
        total = 0
        if self.cfg.qkv_shortconv:
            ring_b = 3 * (2 * self.cfg.n_heads * self.cfg.key_dim + self.cfg.d_model) * dtype_bytes
        else:
            ring_b = (max(self.cfg.conv_taps) + 1) * self.cfg.d_model * dtype_bytes
        kv_h = self.cfg.swa_kv_heads if self.cfg.swa_kv_heads > 0 else self.cfg.n_heads
        swa_b = 2 * self.cfg.swa_window * kv_h * self.cfg.head_dim * dtype_bytes

        def layer_bytes(layer: HydraOmegaBlock) -> int:
            canon_b = (
                ((layer.canon_a.k - 1) if layer.canon_a is not None else 0)
                + ((layer.canon_c.k - 1) if layer.canon_c is not None else 0)
            ) * self.cfg.d_model * dtype_bytes
            if layer.use_swa:
                return swa_b + canon_b
            if isinstance(layer.memory, TitansMLPMemory):
                m_dim = layer.memory.mem_hidden
                d_h = layer.memory.head_dim
                n_mat = 4 if layer.memory.use_momentum else 2  # W1, W2 (+ M1, M2) in fp32
                return ring_b + n_mat * self.cfg.n_heads * m_dim * d_h * 4 + canon_b
            s_b = self.cfg.n_heads * layer.memory.key_dim * self.cfg.head_dim * 4  # S in fp32
            return ring_b + s_b + canon_b

        for layer in self._prelude_layers():
            total += layer_bytes(layer)
        for _ in range(K):
            for layer in self._core_layers():
                total += layer_bytes(layer)
        for layer in self._coda_layers():
            total += layer_bytes(layer)
        return batch_size * total

    def _embed_tokens(self, tokens: mx.array) -> mx.array:
        x = self.tok_emb(tokens)
        if self.embed_scale != 1.0:
            x = x * mx.array(self.embed_scale, dtype=x.dtype)
        return x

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
        self,
        x: mx.array,
        cache: list | None,
        step_offset: int,
        v0: mx.array | None = None,
        x0: mx.array | None = None,
        depth_hist: list[mx.array] | None = None,
    ) -> tuple[mx.array, list]:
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

    def _forward_backbone(
        self,
        tokens: mx.array,
        cache: list | None = None,
        n_loops: int | None = None,
        return_all_exits: bool = False,
        halt_tol: float | None = None,
    ):
        """Single unified backbone execution used by BOTH `__call__` and `forward_hidden`."""
        K = self.cfg.n_loops if n_loops is None else n_loops
        x = self._embed_tokens(tokens)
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

        # 2. Looped Core x K (supports dynamic test-time K > train K & FPRM-Damped fixed point!)
        h_anchor = x
        if self.cfg.fprm_contractive and hasattr(self, "fprm_norm"):
            x = self.fprm_norm(x)
        all_exits = []
        core = self._core_layers()
        fprm_eta = (
            mx.sigmoid(self.fprm_eta_logit.astype(mx.float32)).astype(x.dtype)
            if (self.cfg.fprm_contractive and hasattr(self, "fprm_eta_logit"))
            else None
        )
        for loop_idx in range(K):
            x_prev_loop = x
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

            if fprm_eta is not None:
                # Krasnoselskii-Mann contraction on RMS-sphere -> provable fixed point at K -> inf!
                x = (1.0 - fprm_eta) * x_prev_loop + fprm_eta * self.fprm_norm(x)
                if halt_tol is not None and cache is None and loop_idx >= 1:
                    delta_max = float(mx.max(mx.abs(x - x_prev_loop)).item())
                    if delta_max < halt_tol:
                        if return_all_exits:
                            exit_hist = list(depth_hist) if depth_hist is not None else None
                            x_exit, _ = self._run_coda(x, None, step, v0=v0, x0=x0, depth_hist=exit_hist)
                            all_exits.append(self._project_logits(x_exit))
                        break

            if return_all_exits:
                exit_hist = list(depth_hist) if depth_hist is not None else None
                x_exit, _ = self._run_coda(x, None, step, v0=v0, x0=x0, depth_hist=exit_hist)
                all_exits.append(self._project_logits(x_exit))

        if return_all_exits:
            return all_exits, new_cache

        # 3. Coda (unlooped decoder)
        x, coda_caches = self._run_coda(x, cache, step, v0=v0, x0=x0, depth_hist=depth_hist)
        if new_cache is not None:
            new_cache.extend(coda_caches)
            if self.ple is not None:
                new_cache.append(ple_out)
        return x, new_cache

    def __call__(
        self,
        tokens: mx.array,
        cache: list | None = None,
        n_loops: int | None = None,
        return_all_exits: bool = False,
        halt_tol: float | None = None,
    ):
        """tokens: [B, T] int32 -> (logits [B, T, V], new_cache) or (list[logits_k], new_cache)."""
        out, new_cache = self._forward_backbone(
            tokens, cache=cache, n_loops=n_loops, return_all_exits=return_all_exits, halt_tol=halt_tol
        )
        if return_all_exits:
            return out, new_cache
        return self._project_logits(out), new_cache

    def forward_hidden(
        self,
        tokens: mx.array,
        cache: list | None = None,
        n_loops: int | None = None,
    ) -> tuple[mx.array, list | None]:
        """Run full backbone and return pre-LM-head hidden states [B, T, D] + updated cache."""
        x, new_cache = self._forward_backbone(tokens, cache=cache, n_loops=n_loops, return_all_exits=False)
        if self.use_mhc:
            x = mx.mean(x, axis=2)
        return x, new_cache

    def loss_with_mtp(self, seq_full: mx.array, mtp_lambda: float = 0.3) -> mx.array:
        """Multi-Token Prediction loss on seq_full [B, T + 1 + n_mtp]."""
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
            e_nxt = self._embed_tokens(seq_full[:, 1 + k : T + 1 + k])
            h_cur = head(h_cur, e_nxt)
            lg_k = self._project_logits(h_cur)
            l_mtp = l_mtp + mx.mean(nn.losses.cross_entropy(lg_k.astype(mx.float32), seq_full[:, 2 + k : T + 2 + k]))
        return l_main + (mtp_lambda / K) * l_mtp

    def loss_with_jepa(self, tokens: mx.array, targets: mx.array, jepa_lambda: float | None = None) -> mx.array:
        """Joint Next-Token Cross-Entropy + Training-Only Causal LeJEPA (SIGReg) world-model loss."""
        h, _ = self.forward_hidden(tokens)
        logits = self._project_logits(h)
        l_ce = mx.mean(nn.losses.cross_entropy(logits.astype(mx.float32), targets))
        if self.jepa is None:
            return l_ce
        lam = self.cfg.jepa_lambda if jepa_lambda is None else jepa_lambda
        l_jepa, _, _ = self.jepa(h)
        return l_ce + lam * l_jepa

    def loss_with_block_diffusion(
        self,
        tokens: mx.array,
        ar_weight: float | None = None,
        t_min: float = 0.15,
    ) -> mx.array:
        """Single-pass parallel O(1) Recurrent Block-Causal Diffusion loss."""
        assert self.block_diff is not None, "Enable cfg.use_block_diff=True to use Block-Causal Diffusion"
        w_ar = self.cfg.diff_ar_weight if ar_weight is None else ar_weight
        total, _, _ = self.block_diff.loss(self, tokens, ar_weight=w_ar, t_min=t_min)
        return total

    def generate_block_diffusion(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        steps_per_block: int = 4,
        conf_threshold: float | None = None,
        temperature: float = 0.0,
    ) -> tuple[list[int], dict]:
        """O(1)-RAM parallel block-causal diffusion generation (L_b tokens per backbone pass!)."""
        assert self.block_diff is not None, "Enable cfg.use_block_diff=True to use generate_block_diffusion"
        return self.block_diff.generate_blocks(
            self,
            prompt_tokens,
            max_new_tokens=max_new_tokens,
            steps_per_block=steps_per_block,
            conf_threshold=conf_threshold,
            temperature=temperature,
        )

    def forward_adaptive(self, tokens: mx.array) -> tuple[list[mx.array], list[mx.array]]:
        """Run all K core passes, returning (exit_logits[0..K-1], halt_probs[0..K-2]) for PonderNet training."""
        assert self.halting_routers, "Enable cfg.adaptive_depth=True and cfg.n_loops > 1"
        K = self.cfg.n_loops
        x = self._embed_tokens(tokens)
        depth_hist = [x] if self.cfg.attn_res else None
        if self.use_mhc:
            x = mx.repeat(x[:, :, None, :], self.cfg.mhc_streams, axis=2)
        x0 = x if self.cfg.x0_residual else None
        v0 = None
        step = 0

        for layer in self._prelude_layers():
            x = self._apply_depth_attn_res(x, depth_hist, step)
            if self.ple is not None and step == self.ple_layer:
                x, _ = self._apply_ple_streams(x, tokens, None)
            if self.cfg.value_residual and v0 is None:
                x, _, v0 = layer(x, None, loop_idx=0, x0=x0, return_v=True)
            else:
                x, _ = layer(x, None, loop_idx=0, v0=v0, x0=x0)
            self._record_depth(depth_hist, x)
            step += 1

        h_anchor = x
        core = self._core_layers()
        exit_logits: list[mx.array] = []
        halt_probs: list[mx.array] = []

        for loop_idx in range(K):
            if loop_idx > 0:
                x = self._apply_loop_inject(h_anchor, x, loop_idx)
            for layer in core:
                x = self._apply_depth_attn_res(x, depth_hist, step)
                if self.ple is not None and loop_idx == 0 and step == self.ple_layer:
                    x, _ = self._apply_ple_streams(x, tokens, None)
                if self.cfg.value_residual and v0 is None:
                    x, _, v0 = layer(x, None, loop_idx=loop_idx, x0=x0, return_v=True)
                else:
                    x, _ = layer(x, None, loop_idx=loop_idx, v0=v0, x0=x0)
                self._record_depth(depth_hist, x)
                step += 1
            if loop_idx < K - 1:
                halt_probs.append(self.halting_routers[loop_idx](x))
            exit_hist = list(depth_hist) if depth_hist is not None else None
            x_exit, _ = self._run_coda(x, None, step, v0=v0, x0=x0, depth_hist=exit_hist)
            exit_logits.append(self._project_logits(x_exit))

        return exit_logits, halt_probs

    def loss_with_adaptive_depth(
        self,
        tokens: mx.array,
        targets: mx.array,
        target_k: float | None = None,
        budget_weight: float | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """PonderNet Expected-CE + Quadratic Budget loss -> (total_loss, expected_ce, mean_k)."""
        exits, h_probs = self.forward_adaptive(tokens)
        tk = self.cfg.adaptive_target_k if target_k is None else target_k
        bw = self.cfg.adaptive_budget_weight if budget_weight is None else budget_weight
        total, exp_ce, mean_k, _ = ponder_adaptive_loss(exits, h_probs, targets, target_k=tk, budget_weight=bw)
        return total, exp_ce, mean_k

    def generate_adaptive(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        halt_threshold: float = 0.5,
        temperature: float = 0.0,
    ) -> tuple[list[int], dict]:
        """O(1)-RAM T=1 generation with REAL 0-FLOP early-exit on easy tokens!"""
        assert self.halting_routers, "Enable cfg.adaptive_depth=True and cfg.n_loops > 1"
        K = self.cfg.n_loops
        dt = self.tok_emb.weight.dtype
        cache = self.init_cache(batch_size=1, dtype=dt, n_loops=K)
        n_pre = self.cfg.n_prelude
        n_core = self.cfg.n_core
        n_coda = self.cfg.n_coda
        coda_offset = n_pre + K * n_core

        # Full prefill of prompt
        lg, cache = self(mx.array([prompt_tokens], dtype=mx.int32), cache, n_loops=K)
        nxt = int(mx.argmax(lg[0, -1]).item()) if temperature <= 0.0 else int(mx.random.categorical(lg[0, -1] / temperature).item())
        emitted = [nxt]
        depths: list[int] = []
        t0 = time.perf_counter()

        for _ in range(max_new_tokens - 1):
            tok_arr = mx.array([[nxt]], dtype=mx.int32)
            x = self._embed_tokens(tok_arr)
            depth_hist = [x] if self.cfg.attn_res else None
            if self.use_mhc:
                x = mx.repeat(x[:, :, None, :], self.cfg.mhc_streams, axis=2)
            x0 = x if self.cfg.x0_residual else None
            v0 = None
            ple_in = cache[-1] if self.ple is not None else None
            ple_out = ple_in
            step = 0

            # 1. Prelude
            for idx_p, layer in enumerate(self._prelude_layers()):
                x = self._apply_depth_attn_res(x, depth_hist, step)
                if self.ple is not None and step == self.ple_layer:
                    x, ple_out = self._apply_ple_streams(x, tok_arr, ple_in)
                if self.cfg.value_residual and v0 is None:
                    x, c_out, v0 = layer(x, cache[step], loop_idx=0, x0=x0, return_v=True)
                else:
                    x, c_out = layer(x, cache[step], loop_idx=0, v0=v0, x0=x0)
                cache[step] = c_out
                self._record_depth(depth_hist, x)
                step += 1

            # 2. Adaptive Core Loops (REAL 0-FLOP early exit when halt_prob >= halt_threshold!)
            h_anchor = x
            used_k = 1
            for loop_idx in range(K):
                if loop_idx > 0:
                    x = self._apply_loop_inject(h_anchor, x, loop_idx)
                for layer in self._core_layers():
                    x = self._apply_depth_attn_res(x, depth_hist, step)
                    if self.ple is not None and loop_idx == 0 and step == self.ple_layer:
                        x, ple_out = self._apply_ple_streams(x, tok_arr, ple_in)
                    if self.cfg.value_residual and v0 is None:
                        x, c_out, v0 = layer(x, cache[step], loop_idx=loop_idx, x0=x0, return_v=True)
                    else:
                        x, c_out = layer(x, cache[step], loop_idx=loop_idx, v0=v0, x0=x0)
                    cache[step] = c_out
                    self._record_depth(depth_hist, x)
                    step += 1
                used_k = loop_idx + 1
                if loop_idx < K - 1:
                    hp = self.halting_routers[loop_idx](x)
                    mx.eval(hp)
                    if float(hp[0, 0].item()) >= halt_threshold:
                        break  # 0-FLOP EARLY EXIT! Skip remaining K - used_k core passes completely!

            # 3. Coda (always reads/updates dedicated coda cache slice at coda_offset)
            for ci, layer in enumerate(self._coda_layers()):
                c_step = coda_offset + ci
                x = self._apply_depth_attn_res(x, depth_hist, step)
                x, c_out = layer(x, cache[c_step], loop_idx=0, v0=v0, x0=x0)
                cache[c_step] = c_out
                self._record_depth(depth_hist, x)
                step += 1
            if self.ple is not None:
                cache[-1] = ple_out

            logits = self._project_logits(x)[0, 0]
            nxt = int(mx.argmax(logits).item()) if temperature <= 0.0 else int(mx.random.categorical(logits / temperature).item())
            mx.eval(logits)
            emitted.append(nxt)
            depths.append(used_k)

        dt_gen = time.perf_counter() - t0
        hist = {k: depths.count(k) for k in range(1, K + 1)}
        return emitted, {
            "depths": depths,
            "mean_depth": sum(depths) / max(1, len(depths)),
            "exit_hist": hist,
            "decode_s": dt_gen,
            "tok_per_s": max(1, len(emitted) - 1) / max(dt_gen, 1e-6),
        }

    def speculative_generate(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        draft_k: int | None = None,
    ) -> tuple[list[int], dict]:
        """100% EXACT lossless greedy speculative decoding using built-in MTP heads."""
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
        t_dec0 = time.perf_counter()

        while len(emitted) < max_new_tokens:
            h_d = h_last
            t_d = tok
            drafts: list[int] = []
            for ki in range(K):
                e_d = self._embed_tokens(mx.array([[t_d]], dtype=mx.int32))
                h_d = self.mtp[ki](h_d, e_d)
                lg_d = self._project_logits(h_d)
                t_d = int(mx.argmax(lg_d[0, 0]).item())
                drafts.append(t_d)

            cache_snap = list(cache)
            ver_in = [tok] + drafts
            ver_h, cache_after_all = self.forward_hidden(mx.array([ver_in], dtype=mx.int32), cache_snap)
            ver_lg = self._project_logits(ver_h)
            ver_toks = mx.argmax(ver_lg[0], axis=-1).tolist()
            n_steps += 1

            n_match = 0
            for ki in range(K):
                if ver_toks[ki] == drafts[ki]:
                    n_match += 1
                else:
                    break

            new_toks = drafts[:n_match] + [ver_toks[n_match]]
            emitted.extend(new_toks)
            total_accepted += len(new_toks)
            tok = ver_toks[n_match]
            h_last = ver_h[:, n_match : n_match + 1, :]

            if n_match == K:
                cache = cache_after_all
            else:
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
                            B_blk = self.cfg.bsa_block_size
                            new_pos = c_old.pos + keep_steps
                            n_blk_keep = new_pos // B_blk
                            k_sum_tr = c_new.k_sum[:, :, :n_blk_keep, :]
                            if (
                                c_new.k_sem_tail is not None
                                and c_new.k_sem_tail.shape[2] >= n_trim
                                and n_blk_keep == c_new.k_sum.shape[2]
                            ):
                                tail_tr = c_new.k_sem_tail[:, :, :-n_trim, :]
                            else:
                                can_zero_rollback = False
                                break
                            rolled.append(SWACache(k=k_tr, v=v_tr, pos=new_pos, k_sum=k_sum_tr, k_sem_tail=tail_tr))
                        else:
                            rolled.append(SWACache(k=k_tr, v=v_tr, pos=c_old.pos + keep_steps))
                    elif isinstance(c_new, SymTopKCache):
                        rolled.append(SymTopKCache(k=c_new.k, v=c_new.v, pos=c_old.pos + keep_steps))
                    elif isinstance(c_new, PLECache):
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

        dec_s = time.perf_counter() - t_dec0
        return emitted[:max_new_tokens], {
            "n_steps": n_steps,
            "mean_accept": total_accepted / max(n_steps, 1),
            "decode_s": dec_s,
        }

    def benchmark_speculative_decode(self, prompt_tokens: list[int], n_tokens: int = 128) -> dict:
        """Wall-clock apples-to-apples Greedy vs MTP Speculative Decode + bit-exact verification."""
        cache = self.init_cache(batch_size=1, dtype=self.tok_emb.weight.dtype)
        lg, cache = self(mx.array([prompt_tokens], dtype=mx.int32), cache)
        nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
        mx.eval(nxt)
        base_out = [int(nxt.item())]
        t0 = time.perf_counter()
        for _ in range(n_tokens - 1):
            lg, cache = self(nxt, cache)
            nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
            mx.eval(nxt)
            base_out.append(int(nxt.item()))
        base_dt = time.perf_counter() - t0
        base_tps = (n_tokens - 1) / max(base_dt, 1e-6)

        best = None
        for dk in range(1, len(self.mtp) + 1):
            self.speculative_generate(prompt_tokens[:64], max_new_tokens=16, draft_k=dk)
            spec_out, stats = self.speculative_generate(prompt_tokens, max_new_tokens=n_tokens, draft_k=dk)
            spec_tps = (n_tokens - 1) / max(stats["decode_s"], 1e-6)
            res = {
                "draft_k": dk,
                "base_tps": base_tps,
                "spec_tps": spec_tps,
                "speedup": spec_tps / max(base_tps, 1e-6),
                "mean_accept": stats["mean_accept"],
                "exact_match": (spec_out == base_out),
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
        """O(1)-RAM autoregressive generation (supports dynamic test-time `n_loops`)."""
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
        """DeepSeek-V3 Aux-Loss-Free Load Balancing update (shifts `routing_bias` without touching LM grads)."""
        if not self.cfg.moe_balance:
            return
        x = self._embed_tokens(tokens)
        depth_hist = [x] if self.cfg.attn_res else None
        if self.use_mhc:
            x = mx.repeat(x[:, :, None, :], self.cfg.mhc_streams, axis=2)
        x0 = x if self.cfg.x0_residual else None
        v0 = None
        E = self.cfg.n_experts
        K = self.cfg.top_k
        target = 1.0 / E

        for idx, blk in enumerate(self.layers):
            x = self._apply_depth_attn_res(x, depth_hist, idx)
            if self.ple is not None and idx == self.ple_layer:
                x, _ = self._apply_ple_streams(x, tokens, None)
            if x0 is not None and blk.x0_scale is not None:
                x = x + blk.x0_scale.astype(x.dtype) * x0
            ret_v = self.cfg.value_residual and (v0 is None)

            if self.use_mhc:
                x_in1, g1 = blk.mhc1.read(x)
            else:
                x_in1 = x
            xn1 = blk.ln1(x_in1)
            if blk.canon_a is not None:
                xn1, _ = blk.canon_a(xn1)
            mr = blk.memory(xn1, v0=v0, return_v=ret_v)
            if ret_v:
                gla_out, conv_delta, _, v0 = mr
            else:
                gla_out, conv_delta, _ = mr
            mid = blk.mhc1.write(x, conv_delta + gla_out, g1) if self.use_mhc else (x + conv_delta + gla_out)

            if self.use_mhc:
                x_in2, g2 = blk.mhc2.read(mid)
            else:
                x_in2 = mid
            xm = blk.ln2(x_in2)
            if blk.canon_c is not None:
                xm, _ = blk.canon_c(xm)

            scores = blk.moe.router(xm).astype(mx.float32)
            sel = scores + blk.moe.routing_bias
            top_idx = mx.argpartition(-sel, kth=K - 1, axis=-1)[..., :K]
            oh = mx.equal(top_idx[..., None], mx.arange(E, dtype=top_idx.dtype))
            load = mx.mean(oh.astype(mx.float32), axis=(0, 1, 2))
            delta = mx.where(load > target, -gamma, mx.where(load < target, gamma, 0.0))
            blk.moe.routing_bias = mx.clip(blk.moe.routing_bias + delta, -4.0, 4.0)

            ffn_d = blk._ffn_delta(xm)
            x = blk.mhc2.write(mid, ffn_d, g2) if self.use_mhc else (mid + ffn_d)
            self._record_depth(depth_hist, x)
        mx.eval([blk.moe.routing_bias for blk in self.layers])


GorynychBlock = HydraOmegaBlock
Gorynych = HydraOmega
