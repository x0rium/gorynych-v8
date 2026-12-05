"""Configuration and scale presets for Gorynych (HYDRA-Omega v7) architecture."""

from dataclasses import dataclass


@dataclass
class OmegaConfig:
    vocab_size: int = 256         # 256 byte-level, 32768 RU+EN BPE (Gorynych), 50257 GPT-2 BPE
    d_model: int = 256            # Must be a power of 2 for FWHT (128, 256, 512, 1024, 2048)
    n_layers: int = 4             # Physical layers
    n_heads: int = 8              # head_dim = d_model // n_heads (64 at D=512; 64 or 128 at D>=1024)
    key_expand: int = 1           # #1: Asymmetric Q/K head expansion (2 -> DK=128, DV=64 = 2x memory slots!)
    swa_every: int = 0            # #3: Replace every Nth layer with O(1) Sliding Window Attention (e.g. 4 -> 3:1 hybrid)
    swa_window: int = 512         # Fixed SWA local window W (strictly O(1) RAM at any sequence length!)
    swa_kv_heads: int = 0         # v7 GQA: KV heads in SWA (0 -> MHA = n_heads; e.g. n_heads//4 = 4x smaller SWA cache!)
    qk_norm: bool = False         # v7: Per-head QK RMSNorm before RoPE in SWA (Qwen3 / Gemma-3 stability)
    rope_base: float = 10000.0    # RoPE base theta (10000.0 legacy; 1_000_000.0 Gorynych v2 for 32K-256K BSA!)
    bsa_block_size: int = 32      # Gorynych v2 BSA: block size B for summary-key index (1/32th of KV!)
    bsa_top_blocks: int = 0       # Gorynych v2 BSA: 0 -> pure O(1) SWA; >0 -> retrieve Top-K global blocks beyond W!
    ple_layer: int = -1           # Gorynych v2 PLE: layer index for Context-Gated N-Gram Memory (-1 = off; 2 = Layer 2)
    ple_table_size: int = 262144  # PLE hash table entries (power of 2; 262144 x 128 BF16 = 64 MB in UMA!)
    ple_dim: int = 128            # PLE embedding dimension before low-rank projection to D
    n_mtp_heads: int = 0          # DeepSeek-V3 / Qwen4 Multi-Token Prediction heads (0 = off; 2 = t+1,t+2,t+3 + SpecDecode!)
    n_experts: int = 16           # Butterfly-2 Padé operators (E=16 saturates Top-2 diversity)
    top_k: int = 2                # Active operators per token
    moe_balance: bool = False     # v7: DeepSeek-V3 Aux-Loss-Free routing bias balancing (16/16 alive experts!)
    shared_ffn_dim: int = 512     # Compact dense shared FFN anchor
    use_swiglu: bool = False      # v7: Param-matched SwiGLU in SharedDenseFFN
    sparse_moe: bool = False      # v8: Fine-Grained Sparse (Padé-)SwiGLU MoE (DeepSeek-V3 style via gather_mm!)
    sparse_expert_dim: int = 256  # Per-expert hidden dim in FineGrainedSparseMoE
    sparse_shared_dim: int = 256  # Always-active shared expert dim in FineGrainedSparseMoE
    sparse_pade_glu: bool = True  # Per-expert learnable Padé(3,2) activation in FineGrainedSparseMoE (vs fixed SiLU)
    keep_butterfly_moe: bool = False  # Keep parallel Butterfly-2 Padé MoE alongside FineGrainedSparseMoE
    pade_groups: int = 4          # Distinct Padé rational curves per expert
    chunk_size: int = 32          # WY-chunkwise parallel block size (power of 2: 32 or 64)
    householder: bool = True      # True -> beta in (0, 2) full O(d); False -> beta in (0, 1)
    n_householder: int = 1        # DeltaProduct rank per token: 1 = DeltaNet; 2 = rank-2 SO(d) reflections (0 extra S RAM!)
    use_givens_so: bool = False   # Cartan-Dieudonne decoupled 2D Givens SO(d) rotation R(u,w,theta) on ALL memory layers
    givens_layers: tuple[int, ...] = ()  # Hybrid v5: apply Givens SO(d) ONLY on specific layer indices (best of both worlds!)
    givens_cayley: bool = True    # Trig-free Cayley/Weierstrass rational SO(2): c=(1-t^2)/(1+t^2), s=2t/(1+t^2) (default!)
    use_titans_mlp: bool = False  # Showdown 24: 2-Layer Nonlinear Titans-MLP Fast-Weight Memory (breaks O(DK) linear rank!)
    titans_layers: tuple[int, ...] = ()  # Optional hybrid layer indices for Titans-MLP
    titans_hidden_mult: float = 1.0      # m / d (1.0 -> exact same 8192 floats/head as DK=128 DeltaNet!)
    titans_chunk_size: int = 16          # Chunkwise closed-form TTT-MLP update size C
    titans_momentum: bool = True         # Titans surprise momentum (M1, M2)
    mhc_streams: int = 1                 # DeepSeek-V4 Manifold-Constrained Hyper-Connections (1=standard, 4=Sinkhorn Birkhoff!)
    value_residual: bool = False         # Showdown 30: ResFormer / Modded-NanoGPT cross-layer Value-Residual (v_l = (1-lam)*v_l + lam*v_0)
    x0_residual: bool = False            # Showdown 30: Modded-NanoGPT learnable per-layer x_0 embedding anchor residual
    canon_conv: bool = False             # Showdown 31: Allen-Zhu (2025) Canon-A/C residual causal depthwise Conv1D (k=4) before BSA & FFN/MoE!
    attn_res: bool = False               # Showdown 32: Kimi / Inkling 2 Mini Block Attention Residuals across depth (0 KV cache!)
    inkling_loop: bool = False           # Showdown 32: Inkling 2 Mini fresh-prelude + closed-init cross-pass message gating for n_loops > 1!
    beta_bias: float = -0.5       # Initial write/reflection gate bias (-0.5 v3-v6; -1.2 v7 sparser writes)
    gla_pade: bool = True         # Learnable Padé(3,2) key/query kernel
    signed_keys: bool = False     # v6+: Full signed S^{DK-1} orthogonal Padé keys
    qkv_shortconv: bool = False   # v7: Separate causal ShortConv(k=4) on Q,K,V after projections (kills deep key anisotropy!)
    multiscale_decay: bool = True # Log-spaced half-lives 2 .. 32768 tokens
    gated_decay: bool = True      # v4+: Data-dependent decay alpha_{t,h} in (0,1) (selective flush!)
    head_norm: bool = False       # v7: Per-head RMSNorm on memory output (equalizes fast/slow heads & layers!)
    output_gate: bool = False     # v7: Data-dependent SiLU output gate on memory before Wo (Gated-DeltaNet / Qwen4!)
    embed_scale: bool = False     # v7: Gemma/Qwen sqrt(D) input embedding scaling (eliminates Layer-0 shock!)
    tie_embeddings: bool = True   # Share tok_emb & lm_head weights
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
    def gorynych_45m(cls, vocab_size: int = 50257) -> "OmegaConfig":
        """~45.4M active (+33.5M sparse PLE) Gorynych v2: D=512, 8L (6H+2GQA4:1 QK-Norm BSA), RoPE 1M, PLE L2, MoE-Bal."""
        return cls(
            vocab_size=vocab_size, d_model=512, n_layers=8, n_heads=8, key_expand=2,
            swa_every=4, swa_window=512, swa_kv_heads=2, qk_norm=True,
            rope_base=1_000_000.0, bsa_block_size=16, bsa_top_blocks=32,
            ple_layer=2, ple_table_size=262144, ple_dim=128,
            shared_ffn_dim=1024, use_swiglu=False, moe_balance=True,
            gated_decay=True, signed_keys=True, tie_embeddings=True,
        )

    @classmethod
    def gorynych_v65_45m(cls, vocab_size: int = 50257, n_mtp_heads: int = 2) -> "OmegaConfig":
        """~45.1M active (+33.7M PLE) Showdown 30 Flagship «Горыныч v6.5»:
        4x DeltaNet DK=128 + 1x Cayley SO(d) K12b + 1x Titans-MLP K13 + 2x Pre-RoPE BSA
        + 4-stream Sinkhorn mHC K14 + ResFormer Value-Residual + x0_residual + MTP-2!
        Hits Val@1K=69.64, Val@8K=61.76 (4.86x vs DeepSeek-V4-Mini), NIAH 8K=+1.543, 1.48x SpecDecode.
        """
        cfg = cls.gorynych_45m(vocab_size=vocab_size)
        cfg.givens_layers = (1,)
        cfg.titans_layers = (5,)
        cfg.titans_hidden_mult = 1.0
        cfg.titans_chunk_size = 16
        cfg.titans_momentum = True
        cfg.mhc_streams = 4
        cfg.value_residual = True
        cfg.x0_residual = True
        cfg.n_mtp_heads = n_mtp_heads
        return cfg

    @classmethod
    def gorynych_v7_45m(cls, vocab_size: int = 50257, n_mtp_heads: int = 0) -> "OmegaConfig":
        """~45.12M active (+33.7M PLE) Showdown 31 Flagship «Горыныч v7»:
        4x DeltaNet DK=128 + 1x Cayley SO(d) K12b + 1x Titans-MLP K13 + 2x Pre-RoPE BSA
        + 4-stream Sinkhorn mHC K14 + ResFormer Value-Residual + x0_residual + Allen-Zhu Canon-AC (+ optional MTP-2)!
        Hits Val@1K=69.04 (-10.08 vs DeepSeek-V4-Mini), Val@8K=61.32 (4.89x!), HS=34.5%, LAMBADA=1114.2, 390.5 tok/s SpecDecode!
        """
        cfg = cls.gorynych_v65_45m(vocab_size=vocab_size, n_mtp_heads=n_mtp_heads)
        cfg.canon_conv = True
        return cfg

    @classmethod
    def gorynych_v7_125m(cls, vocab_size: int = 50257, n_mtp_heads: int = 0) -> "OmegaConfig":
        """~135M active (+33.7M PLE) 12-layer D=1024 «Горыныч v7» scale preset:
        6x DeltaNet + 2x Cayley SO(d) [L1,L9] + 1x Titans-MLP [L5] + 3x Pre-RoPE BSA [L3,L7,L11]
        + 4-stream Sinkhorn mHC K14 + ResFormer VRes + x0_residual + Allen-Zhu Canon-AC!
        """
        cfg = cls.gorynych_125m(vocab_size=vocab_size)
        cfg.givens_layers = (1, 9)
        cfg.titans_layers = (5,)
        cfg.titans_hidden_mult = 1.0
        cfg.titans_chunk_size = 16
        cfg.titans_momentum = True
        cfg.mhc_streams = 4
        cfg.value_residual = True
        cfg.x0_residual = True
        cfg.canon_conv = True
        cfg.n_mtp_heads = n_mtp_heads
        return cfg

    @classmethod
    def gorynych_125m(cls, vocab_size: int = 32768) -> "OmegaConfig":
        """~125M active (+33.5M sparse PLE) Gorynych v2 RU+EN flagship: D=1024, 12L (9H+3GQA4:1 QK-Norm BSA), 32K-128K ctx!"""
        return cls(
            vocab_size=vocab_size, d_model=1024, n_layers=12, n_heads=16, key_expand=1,
            swa_every=4, swa_window=1024, swa_kv_heads=4, qk_norm=True,
            rope_base=1_000_000.0, bsa_block_size=16, bsa_top_blocks=64,
            ple_layer=2, ple_table_size=262144, ple_dim=128,
            shared_ffn_dim=1280, use_swiglu=False, moe_balance=True,
            gated_decay=True, signed_keys=True, tie_embeddings=True,
        )

    @classmethod
    def medium_45m(cls, vocab_size: int = 50257) -> "OmegaConfig":
        return cls.gorynych_45m(vocab_size=vocab_size)

    @classmethod
    def base_125m(cls, vocab_size: int = 50257) -> "OmegaConfig":
        return cls.gorynych_125m(vocab_size=vocab_size)

    @classmethod
    def large_300m(cls, vocab_size: int = 32768) -> "OmegaConfig":
        """~300M Gorynych v1 preset: D=1024, 24L (18H+6GQA4:1 QK-Norm SWA W=1024), 11.7 MB O(1) RAM!"""
        return cls(
            vocab_size=vocab_size, d_model=1024, n_layers=24, n_heads=16, key_expand=1,
            swa_every=4, swa_window=1024, swa_kv_heads=4, qk_norm=True,
            shared_ffn_dim=2048, use_swiglu=False, moe_balance=True,
            gated_decay=True, signed_keys=True, tie_embeddings=True,
        )


GorynychConfig = OmegaConfig
