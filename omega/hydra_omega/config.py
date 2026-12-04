"""Configuration and scale presets for HYDRA-Omega v6."""

from dataclasses import dataclass


@dataclass
class OmegaConfig:
    vocab_size: int = 256         # 256 for byte-level, 50257/100277 for BPE (tiktoken)
    d_model: int = 256            # Must be a power of 2 for FWHT (128, 256, 512, 1024, 2048)
    n_layers: int = 4             # Physical layers
    n_heads: int = 8              # head_dim = d_model // n_heads (64 at D=512; 64 or 128 at D>=1024)
    key_expand: int = 1           # #1: Asymmetric Q/K head expansion (2 -> DK=128, DV=64 = 2x memory slots!)
    swa_every: int = 0            # #3: Replace every Nth layer with O(1) Sliding Window Attention (e.g. 4 -> 6:2 hybrid)
    swa_window: int = 512         # Fixed SWA rolling cache window W (strictly O(1) RAM at any sequence length!)
    n_experts: int = 16           # Butterfly-2 Padé operators (E=16 saturates Top-2 diversity)
    top_k: int = 2                # Active operators per token
    shared_ffn_dim: int = 512     # Compact dense shared FFN anchor
    pade_groups: int = 4          # Distinct Padé rational curves per expert
    chunk_size: int = 32          # WY-chunkwise parallel block size (power of 2: 32 or 64)
    householder: bool = True      # True -> beta in (0, 2) full O(d); False -> beta in (0, 1)
    gla_pade: bool = True         # Learnable Padé(3,2) key/query kernel
    signed_keys: bool = False     # v6: Full signed S^{DK-1} orthogonal Padé keys (eliminates 0.90 positive-orthant collapse!)
    multiscale_decay: bool = True # Log-spaced half-lives 2 .. 32768 tokens
    gated_decay: bool = True      # v4: Data-dependent decay alpha_{t,h} in (0,1) (selective flush!)
    head_norm: bool = False       # Optional per-head RMSNorm on memory ctx (useful at HD=128)
    output_gate: bool = False     # Optional SiLU output gate on memory before Wo
    tie_embeddings: bool = True   # Share tok_emb & lm_head weights (saves 25.7M params at V=50K!)
    diverse_pade_init: bool = True
    implicit_pade_res: bool = False  # Optional Padé (1,1) depth contraction for deep loops
    n_prelude: int = 0            # Looped sandwich: unlooped prelude layers before core
    n_coda: int = 0               # Looped sandwich: unlooped coda layers after core
    n_loops: int = 1              # Core recurrence iterations K (1 = standard unlooped)
    loop_specific_pade: bool = False  # Tiny per-loop Padé banks (+~10 KB/loop!) inside shared core
    conv_taps: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32)

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def key_dim(self) -> int:
        return self.head_dim * self.key_expand

    @property
    def n_core(self) -> int:
        c = self.n_layers - self.n_prelude - self.n_coda
        assert c >= 1, f"n_layers ({self.n_layers}) must exceed n_prelude ({self.n_prelude}) + n_coda ({self.n_coda})"
        return c

    @property
    def n_effective_layers(self) -> int:
        return self.n_prelude + self.n_core * self.n_loops + self.n_coda

    @classmethod
    def tiny_2m(cls, vocab_size: int = 256) -> "OmegaConfig":
        """~2.4M byte-level (matches C reference HYDRA-Omega v3 D=256)."""
        return cls(vocab_size=vocab_size, d_model=256, n_layers=4, n_heads=8, shared_ffn_dim=512)

    @classmethod
    def small_9m(cls, vocab_size: int = 256) -> "OmegaConfig":
        """~9.0M byte-level (beat 17.2M Dense GR-KAN at D=512)."""
        return cls(vocab_size=vocab_size, d_model=512, n_layers=4, n_heads=16, shared_ffn_dim=1024)

    @classmethod
    def medium_45m(cls, vocab_size: int = 50257) -> "OmegaConfig":
        """~46M BPE GPU preset (D=512, 8L 6H+2SWA W=512, KeyExpand 2x, Signed Keys v6, 3.69 MB O(1) RAM)."""
        return cls(
            vocab_size=vocab_size, d_model=512, n_layers=8, n_heads=8, key_expand=2,
            swa_every=4, swa_window=512, shared_ffn_dim=1024, gated_decay=True, signed_keys=True, tie_embeddings=True,
        )

    @classmethod
    def base_125m(cls, vocab_size: int = 50257) -> "OmegaConfig":
        """~128.5M BPE GPU flagship (D=1024, 12L 9H+3SWA W=512, Signed Keys v6, 8.83 MB O(1) RAM)."""
        return cls(
            vocab_size=vocab_size, d_model=1024, n_layers=12, n_heads=16, key_expand=1,
            swa_every=4, swa_window=512, shared_ffn_dim=1024, gated_decay=True, signed_keys=True, tie_embeddings=True,
        )

    @classmethod
    def large_300m(cls, vocab_size: int = 50257) -> "OmegaConfig":
        """~300M BPE GPU preset (D=1024, 24L 18H+6SWA W=512, Signed Keys v6, 17.7 MB O(1) RAM)."""
        return cls(
            vocab_size=vocab_size, d_model=1024, n_layers=24, n_heads=16, key_expand=1,
            swa_every=4, swa_window=512, shared_ffn_dim=2048, gated_decay=True, signed_keys=True, tie_embeddings=True,
        )
