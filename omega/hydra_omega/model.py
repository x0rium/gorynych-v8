"""HYDRA-Omega v3 Block and Language Model (NoPE + O(1) Streaming Cache)."""

import math
import mlx.core as mx
import mlx.nn as nn

from .config import OmegaConfig
from .fwht import Butterfly2PadeMoE
from .memory import HouseholderPadeMemory, LayerCache


class SharedDenseFFN(nn.Module):
    """Compact dense SiLU FFN anchor (2D weights optimized by Muon)."""

    def __init__(self, d_model: int, hidden_dim: int, res_scale: float = 1.0):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
        s1 = 1.0 / math.sqrt(d_model)
        s2 = (1.0 / math.sqrt(hidden_dim * 4)) * res_scale
        self.w1.weight = mx.random.uniform(-s1, s1, shape=(hidden_dim, d_model))
        self.w2.weight = mx.random.uniform(-s2, s2, shape=(d_model, hidden_dim))

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)))


class HydraOmegaBlock(nn.Module):
    """Single HYDRA-Omega v3 layer:
        1. Pre-RMSNorm -> DilConv + Multi-Scale Householder Padé-Delta (O(1) RAM)
        2. Pre-RMSNorm -> Parallel [Butterfly-2 Padé MoE (0 dense mats) || Shared Dense FFN]
        3. Optional Implicit Padé (1,1) rational depth contraction
    """

    def __init__(self, cfg: OmegaConfig, n_effective_layers: int):
        super().__init__()
        res_scale = 1.0 / math.sqrt(2.0 * n_effective_layers)
        self.ln1 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.memory = HouseholderPadeMemory(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            chunk_size=cfg.chunk_size,
            householder=cfg.householder,
            gla_pade=cfg.gla_pade,
            multiscale_decay=cfg.multiscale_decay,
            gated_decay=cfg.gated_decay,
            head_norm=cfg.head_norm,
            output_gate=cfg.output_gate,
            conv_taps=cfg.conv_taps,
            res_scale=res_scale,
        )
        self.ln2 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.moe = Butterfly2PadeMoE(
            d_model=cfg.d_model,
            n_experts=cfg.n_experts,
            top_k=cfg.top_k,
            n_groups=cfg.pade_groups,
            diverse_init=cfg.diverse_pade_init,
            res_scale=res_scale,
        )
        self.shared_ffn = (
            SharedDenseFFN(cfg.d_model, cfg.shared_ffn_dim, res_scale=res_scale)
            if cfg.shared_ffn_dim > 0
            else None
        )
        self.implicit_pade_res = cfg.implicit_pade_res
        if cfg.implicit_pade_res:
            self.imp_res_logits = mx.full((cfg.d_model,), -2.0, dtype=mx.float32)

    def __call__(
        self, x: mx.array, cache: LayerCache | None = None
    ) -> tuple[mx.array, LayerCache | None]:
        xn1 = self.ln1(x)
        gla_out, conv_delta, new_cache = self.memory(xn1, cache)
        mid = x + conv_delta + gla_out

        xm = self.ln2(mid)
        out = mid + self.moe(xm)
        if self.shared_ffn is not None:
            out = out + self.shared_ffn(xm)

        if self.implicit_pade_res:
            cd = 0.25 * mx.sigmoid(self.imp_res_logits)
            out = out / (1.0 + cd * mx.sqrt(out * out + 1e-4))
        return out, new_cache


class HydraOmega(nn.Module):
    """HYDRA-Omega v3 Language Model (NoPE, strict O(1) inference memory)."""

    def __init__(self, cfg: OmegaConfig):
        super().__init__()
        self.cfg = cfg
        n_eff = cfg.n_layers * cfg.n_loops
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.tok_emb.weight = mx.random.uniform(-0.04, 0.04, shape=(cfg.vocab_size, cfg.d_model))

        self.layers = [HydraOmegaBlock(cfg, n_eff) for _ in range(cfg.n_layers)]
        if cfg.n_loops > 1:
            self.loop_gates = mx.ones((cfg.n_loops - 1, cfg.d_model), dtype=mx.float32)

        self.ln_f = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.tie_embeddings = cfg.tie_embeddings
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.lm_head.weight = mx.random.uniform(-0.04, 0.04, shape=(cfg.vocab_size, cfg.d_model))

    def init_cache(self, batch_size: int = 1, dtype=None) -> list[LayerCache]:
        """Allocate strict O(1) streaming cache (independent of sequence length!)."""
        if dtype is None:
            dtype = self.tok_emb.weight.dtype
        n_eff = self.cfg.n_layers * self.cfg.n_loops
        return [
            self.layers[s % self.cfg.n_layers].memory.init_cache(batch_size, dtype=dtype)
            for s in range(n_eff)
        ]

    def cache_bytes(self, batch_size: int = 1, dtype_bytes: int = 4) -> int:
        n_eff = self.cfg.n_layers * self.cfg.n_loops
        ring_f = (max(self.cfg.conv_taps) + 1) * self.cfg.d_model
        s_f = self.cfg.n_heads * self.cfg.head_dim * self.cfg.head_dim
        return batch_size * n_eff * (ring_f + s_f) * dtype_bytes

    def __call__(
        self,
        tokens: mx.array,
        cache: list[LayerCache] | None = None,
    ) -> tuple[mx.array, list[LayerCache] | None]:
        """tokens: [B, T] int32 -> (logits [B, T, V], new_cache)."""
        x = self.tok_emb(tokens)
        h_base = x
        new_cache = [] if cache is not None else None

        step = 0
        for loop_idx in range(self.cfg.n_loops):
            if loop_idx > 0:
                g = mx.sigmoid(self.loop_gates[loop_idx - 1])
                x = (1.0 - g) * h_base + g * x
            for layer in self.layers:
                c_in = cache[step] if cache is not None else None
                x, c_out = layer(x, c_in)
                if new_cache is not None:
                    new_cache.append(c_out)
                step += 1

        xf = self.ln_f(x)
        logits = self.tok_emb.as_linear(xf) if self.tie_embeddings else self.lm_head(xf)
        return logits, new_cache

    def generate(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.7,
    ) -> list[int]:
        """O(1)-RAM autoregressive generation (prefill + single-token streaming)."""
        cache = self.init_cache(batch_size=1)
        x = mx.array([prompt_tokens], dtype=mx.int32)
        logits, cache = self(x, cache)
        next_logits = logits[0, -1, :]
        out = list(prompt_tokens)

        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                tok = int(mx.argmax(next_logits).item())
            else:
                tok = int(mx.random.categorical(next_logits / temperature).item())
            out.append(tok)
            logits, cache = self(mx.array([[tok]], dtype=mx.int32), cache)
            next_logits = logits[0, -1, :]
        return out
