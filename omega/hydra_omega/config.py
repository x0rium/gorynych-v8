"""Configuration and scale presets for «Горыныч v7» (HYDRA-Omega) architecture."""

from dataclasses import dataclass


@dataclass
class OmegaConfig:
    # ------------------------------------------------------------------
    # 1. Core Dimensions & Hybrid Ratio (3:1 Recurrent-to-BSA)
    # ------------------------------------------------------------------
    vocab_size: int = 256         # 256 byte-level, 32768 RU+EN BPE, 50257 GPT-2 BPE
    d_model: int = 256            # Power of 2 for FWHT (128, 256, 512, 1024, 2048)
    n_layers: int = 4             # Physical transformer-equivalent layers
    n_heads: int = 8              # head_dim = d_model // n_heads (64 at D=512/1024)
    tie_embeddings: bool = True   # Share tok_emb & lm_head weights
    embed_scale: bool = False     # Optional Gemma/Qwen sqrt(D) embedding scaling

    # ------------------------------------------------------------------
    # 2. Sequence Mixers: DeltaNet DK=128 + Cayley SO(d) + Titans-MLP + Pre-RoPE BSA
    # ------------------------------------------------------------------
    key_expand: int = 1           # Asymmetric Q/K head expansion (2 -> DK=128, DV=64 = 2x memory slots)
    chunk_size: int = 32          # WY-chunkwise parallel block size (32 or 64)
    householder: bool = True      # True -> beta in (0, 2) full O(d); False -> beta in (0, 1)
    n_householder: int = 1        # DeltaProduct rank per token: 1 = DeltaNet; 2 = rank-2 SO(d)
    use_givens_so: bool = False   # Apply decoupled 2D Givens SO(d) rotation on ALL recurrent layers
    givens_layers: tuple[int, ...] = ()  # Hybrid v5+: Cayley Givens SO(d) on specific layers (e.g. (1,))
    givens_cayley: bool = True    # Trig-free Cayley/Weierstrass rational SO(2) (K12b)
    use_titans_mlp: bool = False  # Apply 2-layer Nonlinear Titans-MLP (K13) on ALL recurrent layers
    titans_layers: tuple[int, ...] = ()  # Hybrid v6+: Titans-MLP on specific layers (e.g. (5,))
    titans_hidden_mult: float = 1.0      # m / d (1.0 -> 8192 floats/head, exact match to DK=128 DeltaNet)
    titans_chunk_size: int = 16          # Chunkwise closed-form TTT-MLP update size C
    titans_momentum: bool = True         # Titans surprise momentum buffers (M1, M2)
    titans_polar_muon: bool = False      # Showdown 34: Polar Titans (Muon Newton-Schulz INSIDE fast-weight update!)
    titans_polar_ns_steps: int = 3       # Quintic Newton-Schulz steps per chunk inside Polar Titans
    gla_pade: bool = True         # Learnable Padé(3,2) key/query kernel (K3/K4)
    signed_keys: bool = False     # Full signed S^{DK-1} orthogonal Padé keys (K4)
    multiscale_decay: bool = True # Log-spaced half-lives 2 .. 32768 tokens
    gated_decay: bool = True      # Data-dependent decay alpha_{t,h} in (0, 1)
    beta_bias: float = -0.5       # Initial write/reflection gate bias
    conv_taps: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32)  # Causal DilConv taps (K7)

    # Pre-RoPE NoPE Block-Sparse Attention (BSA) / Sliding Window Attention (SWA)
    swa_every: int = 0            # Replace every Nth layer with SWA/BSA (4 -> 3:1 hybrid)
    swa_window: int = 512         # Local causal window W
    swa_kv_heads: int = 0         # GQA KV heads in SWA/BSA (0 -> MHA = n_heads)
    qk_norm: bool = False         # Per-head QK RMSNorm before RoPE
    rope_base: float = 10000.0    # RoPE base theta (1_000_000.0 for 32K-1M BSA)
    bsa_block_size: int = 32      # Block size B for L2-resident Pre-RoPE summary index
    bsa_top_blocks: int = 0       # 0 -> pure O(1) SWA; >0 -> retrieve Top-K global blocks beyond W
    use_sym_topk: bool = False    # Showdown 37 («Горыныч v8»): Replace BSA with K15 Exact Flash-TopK (NO RoPE!)
    sym_topk_k: int = 16          # Exact Top-K winning keys (all L - K distractors === 0.000000!)
    sym_topk_rel_dist: int = 8    # Local relative bias radius R (2R + 1 entries/head)
    sym_topk_sym_frac: float = 0.5  # Role-Split SymInit fraction (50% Entity W_k=W_q + 50% Relational)

    # ------------------------------------------------------------------
    # 3. Residual Highway, Canon-AC & Depth Architecture (Showdowns 26-32)
    # ------------------------------------------------------------------
    mhc_streams: int = 1          # DeepSeek-V4 Birkhoff mHC streams (1=standard, 4=Sinkhorn K14)
    value_residual: bool = False  # ResFormer cross-layer Value-Residual (v_l = (1-lam)*v_l + lam*v_0)
    x0_residual: bool = False     # Modded-NanoGPT per-layer x_0 embedding anchor residual
    canon_conv: bool = False      # Allen-Zhu (2025) Canon-A/C residual causal depthwise Conv1D (k=4)
    attn_res: bool = False        # Kimi / Inkling 2 Mini Block Attention Residuals across depth (0 KV RAM)
    inkling_loop: bool = False    # Inkling 2 Mini fresh-prelude + closed-init cross-pass gate (n_loops > 1)

    # ------------------------------------------------------------------
    # 4. Channel Mixers, Pattern Memory (PLE) & Speculative MTP
    # ------------------------------------------------------------------
    ple_layer: int = -1           # Layer index for Context-Gated N-Gram PLE (-1 = off; 2 = Layer 2)
    ple_table_size: int = 262144  # PLE hash table entries (power of 2)
    ple_dim: int = 128            # PLE low-rank embedding dim before projection to D
    n_experts: int = 16           # Butterfly-2 Padé operators (or FineGrainedSparseMoE experts)
    top_k: int = 2                # Active experts per token
    moe_balance: bool = False     # DeepSeek-V3 Aux-Loss-Free routing bias balancing
    pade_groups: int = 4          # Distinct Padé(3,2) rational curves per expert
    diverse_pade_init: bool = True
    shared_ffn_dim: int = 512     # Compact dense shared FFN anchor parallel to Butterfly-2 MoE
    use_swiglu: bool = False      # Param-matched SwiGLU in SharedDenseFFN
    sparse_moe: bool = False      # Fine-Grained Sparse (Padé-)SwiGLU MoE via gather_mm (>=2B tok scale)
    sparse_expert_dim: int = 256  # Per-expert hidden dim in FineGrainedSparseMoE
    sparse_shared_dim: int = 256  # Always-active shared expert dim in FineGrainedSparseMoE
    sparse_pade_glu: bool = True  # Per-expert learnable Padé(3,2) activation vs fixed SiLU
    keep_butterfly_moe: bool = False  # Optional parallel Butterfly-2 MoE alongside FineGrainedSparseMoE
    n_mtp_heads: int = 0          # Multi-Token Prediction heads (0 = off; 2 = t+1,t+2,t+3 + SpecDecode)
    use_jepa: bool = False        # Showdown 33: Training-only Causal LeJEPA + SIGReg latent world-model head
    jepa_dim: int = 256           # LeJEPA latent embedding dimension d_z (0 inference cost)
    jepa_horizons: tuple[int, ...] = (2, 4, 8)  # Multi-horizon future latent targets Z_{t+h}
    jepa_sigreg_weight: float = 0.05  # SIGReg isotropic Gaussian weight inside LeJEPA loss
    jepa_lambda: float = 0.20     # Weight of auxiliary Causal LeJEPA loss relative to CE
    use_block_diff: bool = False  # Showdown 35 (Breakthrough #3): O(1) Recurrent Block-Causal Diffusion
    diff_block_size: int = 16     # Parallel tokens denoised per block L_b (16 or 32)
    diff_layers: int = 2          # Compact L2-resident bidirectional denoiser layers
    diff_ar_weight: float = 0.25  # Auxiliary AR CE loss weight on clean backbone states

    # ------------------------------------------------------------------
    # 5. Looped Reasoning Sandwich (Prelude | K x Core | Coda)
    # ------------------------------------------------------------------
    n_prelude: int = 0            # Unlooped prelude layers before core
    n_coda: int = 0               # Unlooped coda layers after core
    n_loops: int = 1              # Core recurrence iterations K (1 = flat unlooped)
    loop_specific_pade: bool = False  # Tiny per-loop Padé banks inside shared core
    adaptive_depth: bool = False  # Showdown 36 (Breakthrough #4): Per-token adaptive halting K=1..n_loops
    adaptive_target_k: float = 1.6  # Target mean depth budget across tokens
    adaptive_budget_weight: float = 0.5  # Quadratic budget Lagrange multiplier
    fprm_contractive: bool = False  # Showdown 37 (exp-pade FPRM-Damped): Krasnoselskii-Mann fixed-point loop!

    # ------------------------------------------------------------------
    # 6. Legacy / Ablation Flags (preserved for Showdowns 1-32 invariants)
    # ------------------------------------------------------------------
    qkv_shortconv: bool = False   # Separate causal ShortConv(k=4) on Q,K,V
    head_norm: bool = False       # Per-head RMSNorm on memory output
    output_gate: bool = False     # Data-dependent SiLU output gate before Wo
    implicit_pade_res: bool = False  # Optional Padé(1,1) depth contraction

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

    # ------------------------------------------------------------------
    # Canonical «Горыныч v7» Presets
    # ------------------------------------------------------------------
    @classmethod
    def gorynych_v7_45m(cls, vocab_size: int = 50257, n_mtp_heads: int = 0) -> "OmegaConfig":
        """~45.12M active (+33.7M PLE) Flagship «Горыныч v7» (Showdown 31):
        4x DeltaNet DK=128 + 1x Cayley SO(d) K12b [L1] + 1x Titans-MLP K13 [L5] + 2x Pre-RoPE BSA [L3,L7]
        + 4-stream Sinkhorn mHC K14 + ResFormer Value-Residual + x0_residual + Allen-Zhu Canon-AC (+ optional MTP-2).
        Val@1K=69.04 (-10.08 vs DeepSeek-V4-Mini), Val@8K=61.32 (4.89x), HS=34.5%, LAMBADA=1114.2, 390.5 tok/s SpecDecode.
        """
        cfg = cls.gorynych_v65_45m(vocab_size=vocab_size, n_mtp_heads=n_mtp_heads)
        cfg.canon_conv = True
        return cfg

    @classmethod
    def gorynych_v7_looped_45m(cls, vocab_size: int = 50257, n_mtp_heads: int = 0) -> "OmegaConfig":
        """~45.39M active (+33.7M PLE) Inkling-Looped «Горыныч v7» (Showdown 32B all-time record):
        2 Prelude + 2x4 Looped Core + 2 Coda = 12 effective layers from 8 physical layers,
        with Block AttnRes across depth + InklingCrossPassGate (no redundant x0_residual).
        Val@1K=68.60 (-10.52 vs DeepSeek-V4-Mini), Val@8K=61.04 (4.92x), HS=35.5%, NIAH 512=+11.21.
        """
        cfg = cls.gorynych_v7_45m(vocab_size=vocab_size, n_mtp_heads=n_mtp_heads)
        cfg.x0_residual = False
        cfg.attn_res = True
        cfg.inkling_loop = True
        cfg.n_prelude = 2
        cfg.n_coda = 2
        cfg.n_loops = 2
        return cfg

    @classmethod
    def gorynych_v8_45m(cls, vocab_size: int = 50257, n_mtp_heads: int = 0) -> "OmegaConfig":
        """~45.1M active (+33.7M PLE) «Горыныч v8 (FPRM-Hydra)» (Showdown 37):
        4x DeltaNet DK=128 + 1x Cayley SO(d) K12b [L1] + 1x Polar Titans-MLP [L5] + 2x K15 Exact Flash-TopK [L3,L7]
        + 4-stream Sinkhorn mHC K14 + ResFormer Value-Residual + Allen-Zhu Canon-AC (NO RoPE, 0.000000 distractor tail!).
        """
        cfg = cls.gorynych_v7_45m(vocab_size=vocab_size, n_mtp_heads=n_mtp_heads)
        cfg.x0_residual = False
        cfg.use_sym_topk = True
        cfg.sym_topk_k = 16
        cfg.sym_topk_rel_dist = 8
        cfg.sym_topk_sym_frac = 0.5
        return cfg

    @classmethod
    def gorynych_v7_125m(cls, vocab_size: int = 50257, n_mtp_heads: int = 0) -> "OmegaConfig":
        """~135M active (+33.7M PLE) 12-layer D=1024 «Горыныч v7» scale preset:
        6x DeltaNet + 2x Cayley SO(d) [L1,L9] + 1x Titans-MLP [L5] + 3x Pre-RoPE BSA [L3,L7,L11]
        + 4-stream Sinkhorn mHC K14 + ResFormer VRes + x0_residual + Allen-Zhu Canon-AC.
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

    # ------------------------------------------------------------------
    # Historical / Scale Presets (preserved for Showdown reproduction)
    # ------------------------------------------------------------------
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
        """~45.4M active (+33.5M PLE) Gorynych v2 base: D=512, 8L (6H + 2 GQA 4:1 Pre-RoPE BSA), PLE L2."""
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
        """~45.1M active (+33.7M PLE) Showdown 30 «Горыныч v6.5» (v7 without Canon-AC)."""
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
    def gorynych_125m(cls, vocab_size: int = 32768) -> "OmegaConfig":
        """~125M active (+33.5M PLE) Gorynych v2 base: D=1024, 12L (9H + 3 GQA 4:1 Pre-RoPE BSA)."""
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
        """~300M Gorynych v1 preset: D=1024, 24L (18H + 6 GQA 4:1 SWA W=1024)."""
        return cls(
            vocab_size=vocab_size, d_model=1024, n_layers=24, n_heads=16, key_expand=1,
            swa_every=4, swa_window=1024, swa_kv_heads=4, qk_norm=True,
            shared_ffn_dim=2048, use_swiglu=False, moe_balance=True,
            gated_decay=True, signed_keys=True, tie_embeddings=True,
        )


GorynychConfig = OmegaConfig
