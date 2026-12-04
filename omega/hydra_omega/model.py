"""Gorynych (HYDRA-Omega v7) Block and Language Model:
Signed Orthogonal Householder Padé-Delta + GQA QK-Norm O(1) SWA + Balanced Butterfly-2 Padé MoE + SwiGLU."""

import math
import mlx.core as mx
import mlx.nn as nn

from .config import OmegaConfig
from .fwht import Butterfly2PadeMoE
from .memory import HouseholderPadeMemory, LayerCache, SWACache, SlidingWindowAttention
from .ple import PLECache, PatternLookupEmbedding
from .sparse_moe import FineGrainedSparseMoE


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

    def __init__(self, cfg: OmegaConfig, n_effective_layers: int, n_pade_banks: int = 1, use_swa: bool = False):
        super().__init__()
        res_scale = 1.0 / math.sqrt(2.0 * n_effective_layers)
        self.use_swa = use_swa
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
            )
        else:
            self.memory = HouseholderPadeMemory(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                key_expand=cfg.key_expand,
                chunk_size=cfg.chunk_size,
                householder=cfg.householder,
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

    def __call__(
        self, x: mx.array, cache: LayerCache | None = None, loop_idx: int = 0
    ) -> tuple[mx.array, LayerCache | None]:
        xn1 = self.ln1(x)
        gla_out, conv_delta, new_cache = self.memory(xn1, cache, loop_idx=loop_idx)
        mid = x + conv_delta + gla_out

        xm = self.ln2(mid)
        out = mid + self.moe(xm, loop_idx=loop_idx)
        if self.butterfly is not None:
            out = out + self.butterfly(xm, loop_idx=loop_idx)
        if self.shared_ffn is not None:
            out = out + self.shared_ffn(xm)

        if self.implicit_pade_res:
            cd = 0.25 * mx.sigmoid(self.imp_res_logits)
            out = out / (1.0 + cd * mx.sqrt(out * out + 1e-4))
        return out, new_cache


class HydraOmega(nn.Module):
    """HYDRA-Omega v4 Language Model (NoPE, strict O(1) RAM, optional Ouro/Huginn Looped Sandwich)."""

    def __init__(self, cfg: OmegaConfig):
        super().__init__()
        self.cfg = cfg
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
            self.layers.append(HydraOmegaBlock(cfg, n_eff, n_pade_banks=banks, use_swa=use_swa))

        if cfg.n_loops > 1:
            # Anchor injection gate: h_in = (1 - g) * h_anchor + g * h_prev (sigmoid(1.0) ~ 0.73)
            self.loop_gates = mx.ones((cfg.n_loops - 1, cfg.d_model), dtype=mx.float32)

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
        caches: list[LayerCache] = []
        for layer in self._prelude_layers():
            caches.append(layer.memory.init_cache(batch_size, dtype=dtype))
        for _ in range(K):
            for layer in self._core_layers():
                caches.append(layer.memory.init_cache(batch_size, dtype=dtype))
        for layer in self._coda_layers():
            caches.append(layer.memory.init_cache(batch_size, dtype=dtype))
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

    def _project_logits(self, x: mx.array) -> mx.array:
        xf = self.ln_f(x)
        return self.tok_emb.as_linear(xf) if self.tie_embeddings else self.lm_head(xf)

    def _run_coda(self, x: mx.array, cache: list[LayerCache] | None, step_offset: int) -> tuple[mx.array, list[LayerCache]]:
        out_c = []
        step = step_offset
        for layer in self._coda_layers():
            c_in = cache[step] if cache is not None else None
            x, c_out = layer(x, c_in, loop_idx=0)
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
        new_cache = [] if cache is not None else None
        ple_in = cache[-1] if (cache is not None and self.ple is not None) else None
        ple_out = None
        step = 0

        # 1. Prelude (unlooped encoder into latent reasoning space)
        for layer in self._prelude_layers():
            if self.ple is not None and step == self.ple_layer:
                x, ple_out = self.ple(x, tokens, ple_in)
            c_in = cache[step] if cache is not None else None
            x, c_out = layer(x, c_in, loop_idx=0)
            if new_cache is not None:
                new_cache.append(c_out)
            step += 1

        # Anchor input for recurrent depth injection
        h_anchor = x
        all_exits = []

        # 2. Looped Core x K (supports dynamic test-time K > train K!)
        core = self._core_layers()
        max_gate_idx = (self.cfg.n_loops - 2) if self.cfg.n_loops > 1 else 0
        for loop_idx in range(K):
            if loop_idx > 0:
                if hasattr(self, "loop_gates"):
                    g = mx.sigmoid(self.loop_gates[min(loop_idx - 1, max_gate_idx)])
                else:
                    g = mx.array(0.73, dtype=x.dtype)
                x = (1.0 - g) * h_anchor + g * x
            for layer in core:
                if self.ple is not None and loop_idx == 0 and step == self.ple_layer:
                    x, ple_out = self.ple(x, tokens, ple_in)
                c_in = cache[step] if cache is not None else None
                x, c_out = layer(x, c_in, loop_idx=loop_idx)
                if new_cache is not None:
                    new_cache.append(c_out)
                step += 1

            if return_all_exits:
                # Ouro-style multi-exit readout at every loop step k = 1..K (training: cache is None)
                x_exit, _ = self._run_coda(x, None, 0)
                all_exits.append(self._project_logits(x_exit))

        # 3. Coda (unlooped decoder from latent reasoning space to vocab logits)
        if return_all_exits:
            return all_exits, new_cache

        x, coda_caches = self._run_coda(x, cache, step)
        if new_cache is not None:
            new_cache.extend(coda_caches)
            if self.ple is not None:
                new_cache.append(ple_out)

        return self._project_logits(x), new_cache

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
        E = self.cfg.n_experts
        K = self.cfg.top_k
        target = 1.0 / E
        for idx, blk in enumerate(self.layers):
            if self.ple is not None and idx == self.ple_layer:
                x, _ = self.ple(x, tokens)
            xn1 = blk.ln1(x)
            gla_out, conv_delta, _ = blk.memory(xn1)
            mid = x + conv_delta + gla_out
            xm = blk.ln2(mid)
            scores = blk.moe.router(xm).astype(mx.float32)
            sel = scores + blk.moe.routing_bias
            top_idx = mx.argpartition(-sel, kth=K - 1, axis=-1)[..., :K]
            # Vectorized one-hot expert load count on GPU (zero host sync per layer!)
            oh = mx.equal(top_idx[..., None], mx.arange(E, dtype=top_idx.dtype))
            load = mx.mean(oh.astype(mx.float32), axis=(0, 1, 2))  # sums to 1.0
            delta = mx.where(load > target, -gamma, mx.where(load < target, gamma, 0.0))
            blk.moe.routing_bias = mx.clip(blk.moe.routing_bias + delta, -4.0, 4.0)
            x = mid + blk.moe(xm)
            if blk.butterfly is not None:
                x = x + blk.butterfly(xm)
            if blk.shared_ffn is not None:
                x = x + blk.shared_ffn(xm)
        mx.eval([blk.moe.routing_bias for blk in self.layers])


GorynychBlock = HydraOmegaBlock
Gorynych = HydraOmega
