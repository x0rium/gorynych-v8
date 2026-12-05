"""2026 Frontier Baseline: DeepSeek-V4-Mini (MLA + mHC + Engram/PLE + SwiGLU) for Honest Head-to-Head Showdowns!

Replaces ancient Llama-3 as our from-scratch yardstick with the exact 2026 DeepSeek-V4 architectural stack:
  1. Multi-Head Latent Attention (MLA): low-rank joint KV compression c_kv [B, T, d_c] + decoupled Partial-RoPE
     (k_rope [B, 1, T, d_r] shared across heads, q_nope + q_rope, per-latent RMSNorm) -> 4x-8x smaller KV cache!
  2. Manifold-Constrained Hyper-Connections (mHC): 4 parallel residual streams mixed on the Birkhoff polytope
     via Sinkhorn-Knopp doubly-stochastic matrices (zero gradient explosion, rich cross-layer routing!).
  3. Layer-2 Engram / PLE (Context-Gated Multi-Hash N-Gram Memory): exact same 262K x 128 table as Gorynych!
  4. SwiGLU FFN (param-matched to 45.5M active params at D=512, 8L).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from ..blocks.mhc import ManifoldHyperConnection
from ..blocks.ple import PLECache, PatternLookupEmbedding


@dataclass
class DeepSeekV4Config:
    vocab_size: int = 50257
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    kv_lora_rank: int = 128        # MLA latent KV dimension d_c (4x compression vs 512!)
    q_lora_rank: int = 256         # MLA query compression rank
    qk_nope_head_dim: int = 48     # Content (NoPE) head dim
    qk_rope_head_dim: int = 16     # Decoupled RoPE head dim (total Q/K head_dim = 64)
    v_head_dim: int = 64           # Value head dim
    rope_base: float = 1_000_000.0
    ffn_hidden_dim: int = 1408     # SwiGLU hidden dim (param-matched to 45.5M active!)
    mhc_streams: int = 4           # DeepSeek-V4 4-stream Sinkhorn-Knopp mHC (1 = standard residual)
    ple_layer: int = 2             # Engram / PLE at Layer 2 (-1 = off)
    ple_table_size: int = 262144
    ple_dim: int = 128
    tie_embeddings: bool = True

    @classmethod
    def mini_45m(cls, vocab_size: int = 50257) -> "DeepSeekV4Config":
        """~45.5M active (+33.5M Engram/PLE) DeepSeek-V4-Mini matching Gorynych 45M exact budget!"""
        return cls(vocab_size=vocab_size, d_model=512, n_layers=8, n_heads=8, ffn_hidden_dim=1408, mhc_streams=4, ple_layer=2)


@dataclass
class MLACache:
    """Compressed latent KV cache for MLA (stores ONLY c_kv [d_c] + k_rope [d_r] per token!)."""
    c_kv: mx.array    # [B, L, d_c]
    k_rope: mx.array  # [B, 1, L, d_r]
    pos: int = 0


class MultiHeadLatentAttention(nn.Module):
    """Exact DeepSeek-V3/V4 Multi-Head Latent Attention (MLA) with compressed latent KV cache."""

    def __init__(self, cfg: DeepSeekV4Config, res_scale: float = 1.0):
        super().__init__()
        D = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_c = cfg.kv_lora_rank
        self.d_q = cfg.q_lora_rank
        self.d_nope = cfg.qk_nope_head_dim
        self.d_rope = cfg.qk_rope_head_dim
        self.d_qk = self.d_nope + self.d_rope
        self.d_v = cfg.v_head_dim
        self.scale = 1.0 / math.sqrt(self.d_qk)

        s_d = 0.6 / math.sqrt(D)
        # Query compression -> norm -> [q_nope, q_rope]
        self.wq_a = nn.Linear(D, self.d_q, bias=False)
        self.q_norm = nn.RMSNorm(self.d_q, eps=1e-5)
        self.wq_b = nn.Linear(self.d_q, self.n_heads * self.d_qk, bias=False)

        # Joint KV compression -> [c_kv (d_c), k_rope (d_rope shared)]
        self.wkv_a = nn.Linear(D, self.d_c + self.d_rope, bias=False)
        self.kv_norm = nn.RMSNorm(self.d_c, eps=1e-5)
        self.wkv_b = nn.Linear(self.d_c, self.n_heads * (self.d_nope + self.d_v), bias=False)

        self.wo = nn.Linear(self.n_heads * self.d_v, D, bias=False)
        for lin in (self.wq_a, self.wq_b, self.wkv_a, self.wkv_b):
            lin.weight = mx.random.uniform(-s_d, s_d, shape=lin.weight.shape)
        self.wo.weight = mx.random.uniform(-s_d * res_scale, s_d * res_scale, shape=self.wo.weight.shape)
        self.rope = nn.RoPE(self.d_rope, traditional=False, base=cfg.rope_base)

    def init_cache(self, batch_size: int, dtype=mx.float32) -> MLACache:
        return MLACache(
            c_kv=mx.zeros((batch_size, 0, self.d_c), dtype=dtype),
            k_rope=mx.zeros((batch_size, 1, 0, self.d_rope), dtype=dtype),
            pos=0,
        )

    def __call__(self, x: mx.array, cache: MLACache | None = None) -> tuple[mx.array, MLACache | None]:
        B, T, D = x.shape
        H = self.n_heads
        offset = cache.pos if cache is not None else 0

        # Query path
        q_full = self.wq_b(self.q_norm(self.wq_a(x))).reshape(B, T, H, self.d_qk).transpose(0, 2, 1, 3)
        q_nope = q_full[..., : self.d_nope]
        q_rope = self.rope(q_full[..., self.d_nope :], offset=offset)
        q = mx.concatenate([q_nope, q_rope], axis=-1)  # [B, H, T, d_qk]

        # Compressed KV path
        kv_a = self.wkv_a(x)
        c_kv_cur = self.kv_norm(kv_a[..., : self.d_c])                          # [B, T, d_c]
        k_rope_cur = self.rope(kv_a[..., self.d_c :][:, None, :, :], offset=offset)  # [B, 1, T, d_rope]

        if cache is not None:
            c_kv = mx.concatenate([cache.c_kv.astype(c_kv_cur.dtype), c_kv_cur], axis=1) if cache.c_kv.shape[1] > 0 else c_kv_cur
            k_rope = mx.concatenate([cache.k_rope.astype(k_rope_cur.dtype), k_rope_cur], axis=2) if cache.k_rope.shape[2] > 0 else k_rope_cur
            new_cache = MLACache(c_kv=c_kv, k_rope=k_rope, pos=cache.pos + T)
        else:
            c_kv, k_rope = c_kv_cur, k_rope_cur
            new_cache = None

        L = c_kv.shape[1]
        kv_b = self.wkv_b(c_kv).reshape(B, L, H, self.d_nope + self.d_v).transpose(0, 2, 1, 3)
        k_nope = kv_b[..., : self.d_nope]
        v = kv_b[..., self.d_nope :]
        k_r_exp = mx.broadcast_to(k_rope, (B, H, L, self.d_rope))
        k = mx.concatenate([k_nope, k_r_exp], axis=-1)  # [B, H, L, d_qk]

        if cache is None:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        elif T == 1:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
        else:
            diff = (mx.arange(T)[:, None] + offset) - mx.arange(L)[None, :]
            mask = mx.where(diff >= 0, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)

        ctx = out.transpose(0, 2, 1, 3).reshape(B, T, H * self.d_v)
        return self.wo(ctx), new_cache


class DeepSeekV4Block(nn.Module):
    """Single DeepSeek-V4 block: mHC-wrapped MLA + mHC-wrapped SwiGLU FFN."""

    def __init__(self, cfg: DeepSeekV4Config, res_scale: float):
        super().__init__()
        self.use_mhc = cfg.mhc_streams > 1
        self.ln1 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.attn = MultiHeadLatentAttention(cfg, res_scale=res_scale)
        self.ln2 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        h = cfg.ffn_hidden_dim
        self.w1 = nn.Linear(cfg.d_model, h, bias=False)
        self.w3 = nn.Linear(cfg.d_model, h, bias=False)
        self.w2 = nn.Linear(h, cfg.d_model, bias=False)
        s1 = 1.0 / math.sqrt(cfg.d_model)
        s2 = (1.0 / math.sqrt(h * 4)) * res_scale
        self.w1.weight = mx.random.uniform(-s1, s1, shape=(h, cfg.d_model))
        self.w3.weight = mx.random.uniform(-s1, s1, shape=(h, cfg.d_model))
        self.w2.weight = mx.random.uniform(-s2, s2, shape=(cfg.d_model, h))

        if self.use_mhc:
            self.mhc1 = ManifoldHyperConnection(cfg.d_model, n_streams=cfg.mhc_streams)
            self.mhc2 = ManifoldHyperConnection(cfg.d_model, n_streams=cfg.mhc_streams)

    def __call__(self, x: mx.array, cache: MLACache | None = None) -> tuple[mx.array, MLACache | None]:
        if self.use_mhc:
            x_in, g1 = self.mhc1.read(x)
            y_attn, new_cache = self.attn(self.ln1(x_in), cache)
            x = self.mhc1.write(x, y_attn, g1)
            x_in2, g2 = self.mhc2.read(x)
            xm = self.ln2(x_in2)
            y_ffn = self.w2(nn.silu(self.w1(xm)) * self.w3(xm))
            x = self.mhc2.write(x, y_ffn, g2)
            return x, new_cache
        y_attn, new_cache = self.attn(self.ln1(x), cache)
        x = x + y_attn
        xm = self.ln2(x)
        x = x + self.w2(nn.silu(self.w1(xm)) * self.w3(xm))
        return x, new_cache


class DeepSeekV4Mini(nn.Module):
    """Exact 2026 DeepSeek-V4-Mini baseline (MLA + 4-stream Sinkhorn mHC + Layer-2 Engram/PLE + SwiGLU)."""

    def __init__(self, cfg: DeepSeekV4Config):
        super().__init__()
        self.cfg = cfg
        self.use_mhc = cfg.mhc_streams > 1
        res_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.tok_emb.weight = mx.random.uniform(-0.04, 0.04, shape=(cfg.vocab_size, cfg.d_model))
        self.layers = [DeepSeekV4Block(cfg, res_scale) for _ in range(cfg.n_layers)]
        self.ple_layer = cfg.ple_layer
        if 0 <= cfg.ple_layer < cfg.n_layers:
            self.ple = PatternLookupEmbedding(
                d_model=cfg.d_model, table_size=cfg.ple_table_size, d_ple=cfg.ple_dim, res_scale=res_scale
            )
        else:
            self.ple = None
        self.ln_f = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.tie_embeddings = cfg.tie_embeddings
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.lm_head.weight = mx.random.uniform(-0.04, 0.04, shape=(cfg.vocab_size, cfg.d_model))

    def init_cache(self, batch_size: int = 1, dtype=None):
        if dtype is None:
            dtype = self.tok_emb.weight.dtype
        caches = [l.attn.init_cache(batch_size, dtype=dtype) for l in self.layers]
        if self.ple is not None:
            caches.append(self.ple.init_cache(batch_size))
        return caches

    def __call__(self, tokens: mx.array, cache: list | None = None):
        x = self.tok_emb(tokens)  # [B, T, D]
        if self.use_mhc:
            H = mx.repeat(x[:, :, None, :], self.cfg.mhc_streams, axis=2)  # [B, T, n, D]
        else:
            H = x

        new_caches = [] if cache is not None else None
        ple_c_in = cache[-1] if (cache is not None and self.ple is not None) else None
        ple_c_out = None

        for i, layer in enumerate(self.layers):
            if self.ple is not None and i == self.ple_layer:
                if self.use_mhc:
                    h_mean = mx.mean(H, axis=2)
                    h_ple, ple_c_out = self.ple(h_mean, tokens, ple_c_in)
                    ple_d = h_ple - h_mean
                    H = H + ple_d[:, :, None, :]
                else:
                    H, ple_c_out = self.ple(H, tokens, ple_c_in)
            lc = cache[i] if cache is not None else None
            H, nc = layer(H, lc)
            if new_caches is not None:
                new_caches.append(nc)

        if new_caches is not None and self.ple is not None:
            new_caches.append(ple_c_out)

        h_out = mx.mean(H, axis=2) if self.use_mhc else H
        h_f = self.ln_f(h_out)
        logits = h_f @ self.tok_emb.weight.T if self.tie_embeddings else self.lm_head(h_f)
        return logits, new_caches
