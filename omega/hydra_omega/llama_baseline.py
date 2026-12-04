"""Clean Modern Llama-3 Transformer Baseline (Pre-RMSNorm + RoPE + SwiGLU) for MLX Showdowns."""

import math
from dataclasses import dataclass
import mlx.core as mx
import mlx.nn as nn


@dataclass
class LlamaConfig:
    vocab_size: int = 256
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    ffn_dim: int = 1056
    tie_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


class LlamaBlock(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.ln1 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False)

        self.ln2 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def __call__(self, x: mx.array, cache=None):
        B, T, D = x.shape
        h = self.ln1(x)
        q = self.wq(h).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(h).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(h).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = cache[0].shape[2] if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)
            new_cache = (k, v)
        else:
            new_cache = None

        mask = "causal" if T > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        mid = x + self.wo(out)

        h2 = self.ln2(mid)
        ffn = self.w_down(nn.silu(self.w_gate(h2)) * self.w_up(h2))
        return mid + ffn, new_cache


class LlamaBaseline(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = [LlamaBlock(cfg) for _ in range(cfg.n_layers)]
        self.ln_f = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.tie_embeddings = cfg.tie_embeddings
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def kv_cache_bytes(self, seq_len: int, batch_size: int = 1, dtype_bytes: int = 4) -> int:
        return batch_size * self.cfg.n_layers * 2 * seq_len * self.cfg.d_model * dtype_bytes

    def __call__(self, tokens: mx.array, cache=None):
        x = self.tok_emb(tokens)
        new_cache = [] if cache is not None else None
        for i, layer in enumerate(self.layers):
            c_in = cache[i] if cache is not None else None
            x, c_out = layer(x, c_in)
            if new_cache is not None:
                new_cache.append(c_out)
        xf = self.ln_f(x)
        logits = self.tok_emb.as_linear(xf) if self.tie_embeddings else self.lm_head(xf)
        return logits, new_cache
