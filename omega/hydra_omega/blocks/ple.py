"""Context-Gated Multi-Hash N-Gram Pattern Lookup Embedding (PLE / Engram) for Gorynych v2.

Placed at a single early layer (default Layer 2), PLE performs O(1)-compute hashed bigram &
trigram lookups from a sparse embedding table resident in Apple Silicon Unified RAM, then
filters collisions & polysemy via a context-dependent dot-product gate:

    e_ng(t) = (1/4) * (E[h1(x_{t-1}, x_t)] + E[h2(x_{t-1}, x_t)]
                     + E[h3(x_{t-2}, x_{t-1}, x_t)] + E[h4(x_{t-2}, x_{t-1}, x_t)])
    k_ple   = RMSNorm(W_k e_ng(t)),   v_ple = W_v e_ng(t)
    g_t     = sigmoid(<RMSNorm(h(t)), k_ple> / sqrt(D))
    h'(t)   = h(t) + g_t * v_ple

Strict invariants:
  - 100% causal (depends ONLY on x_{t-2}, x_{t-1}, x_t)
  - Strict O(1) streaming cache: literally 2 past token IDs (8 bytes per sequence!)
  - Bit-exact Prefill == O(1) Decode
"""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass
class PLECache:
    """Strict O(1) streaming state for PLE: last 2 token IDs [B, 2] int32 (8 bytes!)."""
    prev_toks: mx.array  # [B, 2] int32 = [x_{t-2}, x_{t-1}] (0-padded at sequence start)


class PatternLookupEmbedding(nn.Module):
    """Context-Gated Multi-Hash Bigram + Trigram N-Gram Memory (0 FLOPs lookup + gated residual)."""

    def __init__(
        self,
        d_model: int,
        table_size: int = 262_144,   # 2^18 entries (~64 MB in BF16 at d_ple=128)
        d_ple: int = 128,
        res_scale: float = 1.0,
    ):
        super().__init__()
        assert (table_size & (table_size - 1)) == 0, f"table_size ({table_size}) must be a power of 2"
        self.d_model = d_model
        self.table_size = table_size
        self.mask = table_size - 1
        self.d_ple = d_ple
        self.inv_sqrt_d = 1.0 / math.sqrt(d_model)

        # Sparse n-gram table (routed to AdamW with weight_decay=0.0!)
        self.table = mx.random.uniform(-0.02, 0.02, shape=(table_size, d_ple))

        # Low-rank projections into model space + context-gate norms
        s_in = 0.6 / math.sqrt(d_ple)
        self.wk = nn.Linear(d_ple, d_model, bias=False)
        self.wv = nn.Linear(d_ple, d_model, bias=False)
        self.wk.weight = mx.random.uniform(-s_in, s_in, shape=(d_model, d_ple))
        self.wv.weight = mx.random.uniform(-s_in * res_scale, s_in * res_scale, shape=(d_model, d_ple))

        self.h_norm = nn.RMSNorm(d_model, eps=1e-5)
        self.k_norm = nn.RMSNorm(d_model, eps=1e-5)
        # Learnable gate bias initialized slightly negative (-1.0 -> sigmoid ~ 0.27) for smooth startup
        self.gate_bias = mx.array(-1.0, dtype=mx.float32)

    def init_cache(self, batch_size: int) -> PLECache:
        return PLECache(prev_toks=mx.zeros((batch_size, 2), dtype=mx.int32))

    def _hash_ngrams(self, tokens: mx.array, cache: PLECache | None = None) -> tuple[mx.array, mx.array, mx.array, mx.array, PLECache | None]:
        """Compute 4 independent multiplicative hashes (2 bigram + 2 trigram) strictly causally."""
        B, T = tokens.shape
        t_u = tokens.astype(mx.uint32) + mx.array(1, dtype=mx.uint32)  # +1 shift so real token 0 != start pad 0
        if cache is None:
            hist = mx.pad(t_u, [(0, 0), (2, 0)])
            new_cache = None
        else:
            prev = cache.prev_toks.astype(mx.uint32)
            hist = mx.concatenate([prev, t_u], axis=1)
            new_cache = PLECache(prev_toks=hist[:, -2:].astype(mx.int32))

        x0 = hist[:, 2 : 2 + T]  # x_t + 1
        x1 = hist[:, 1 : 1 + T]  # x_{t-1} + 1 (0 at t=0)
        x2 = hist[:, 0:T]        # x_{t-2} + 1 (0 at t<2)

        m = mx.array(self.mask, dtype=mx.uint32)
        c1 = mx.array(2654435761, dtype=mx.uint32)
        c2 = mx.array(2246822519, dtype=mx.uint32)
        c3 = mx.array(3266489917, dtype=mx.uint32)
        c4 = mx.array(668265263, dtype=mx.uint32)
        c5 = mx.array(374761393, dtype=mx.uint32)
        s1 = mx.array(0x9E3779B9, dtype=mx.uint32)
        s2 = mx.array(0x85EBCA6B, dtype=mx.uint32)
        # 4 independent large odd Knuth/Murmur-style multipliers (uint32 wraparound = exact deterministic hash)
        h1 = ((x0 * c1) ^ (x1 * c2)) & m
        h2 = ((x0 * c3) ^ (x1 * c4) ^ s1) & m
        h3 = ((x0 * c5) ^ (x1 * c1) ^ (x2 * c3)) & m
        h4 = ((x0 * c2) ^ (x1 * c4) ^ (x2 * c1) ^ s2) & m
        return h1.astype(mx.int32), h2.astype(mx.int32), h3.astype(mx.int32), h4.astype(mx.int32), new_cache

    def __call__(self, h: mx.array, tokens: mx.array, cache: PLECache | None = None) -> tuple[mx.array, PLECache | None]:
        """h: [B, T, D], tokens: [B, T] int32 -> (h_out [B, T, D], new_cache)."""
        h1, h2, h3, h4, new_cache = self._hash_ngrams(tokens, cache)
        e_ng = 0.25 * (self.table[h1] + self.table[h2] + self.table[h3] + self.table[h4])  # [B, T, d_ple]
        e_ng = e_ng.astype(h.dtype)

        k_ple = self.k_norm(self.wk(e_ng))
        v_ple = self.wv(e_ng)
        q_ctx = self.h_norm(h)

        # Context-dependent collision-rejecting scalar gate in (0, 1)
        dot = mx.sum(q_ctx.astype(mx.float32) * k_ple.astype(mx.float32), axis=-1, keepdims=True) * self.inv_sqrt_d
        gate = mx.sigmoid(dot + self.gate_bias.astype(mx.float32)).astype(h.dtype)
        return h + gate * v_ple, new_cache
