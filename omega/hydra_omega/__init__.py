"""«Горыныч v7» / HYDRA-Ω — Clean Modular Post-Transformer LLM on Apple Silicon MLX."""

from .bsa_kernels import PagedINT8BSACache, bsa_int8_flash_decode_fast, bsa_mean_score_fast
from .config import GorynychConfig, OmegaConfig
from .fwht import Butterfly2PadeMoE, fwht
from .llama_baseline import LlamaBaseline, LlamaConfig
from .memory import HouseholderPadeMemory, LayerCache, SWACache, SlidingWindowAttention
from .mhc import ManifoldHyperConnection, sinkhorn_knopp
from .model import (
    CausalCanonConv1D,
    DepthAttnRes,
    Gorynych,
    GorynychBlock,
    HydraOmega,
    HydraOmegaBlock,
    InklingCrossPassGate,
)
from .mtp import Eagle3DraftModel, MTPHead
from .muon import MuonAdamW, newton_schulz_5
from .pade import PADE_ARCHETYPES, pade_positive_kernel, pade_rational
from .ple import PLECache, PatternLookupEmbedding
from .sparse_moe import FineGrainedSparseMoE
from .titans_memory import TitansCache, TitansMLPMemory
from .ttt import count_ttt_params, restore_ttt_params, snapshot_ttt_params, ttt_adapt

__all__ = [
    "GorynychConfig",
    "Gorynych",
    "GorynychBlock",
    "CausalCanonConv1D",
    "DepthAttnRes",
    "InklingCrossPassGate",
    "ManifoldHyperConnection",
    "sinkhorn_knopp",
    "TitansCache",
    "TitansMLPMemory",
    "MTPHead",
    "Eagle3DraftModel",
    "PagedINT8BSACache",
    "bsa_mean_score_fast",
    "bsa_int8_flash_decode_fast",
    "PLECache",
    "PatternLookupEmbedding",
    "FineGrainedSparseMoE",
    "OmegaConfig",
    "HydraOmega",
    "HydraOmegaBlock",
    "HouseholderPadeMemory",
    "SlidingWindowAttention",
    "LayerCache",
    "SWACache",
    "Butterfly2PadeMoE",
    "fwht",
    "pade_rational",
    "pade_positive_kernel",
    "PADE_ARCHETYPES",
    "MuonAdamW",
    "newton_schulz_5",
    "LlamaConfig",
    "LlamaBaseline",
    "ttt_adapt",
    "snapshot_ttt_params",
    "restore_ttt_params",
    "count_ttt_params",
]
