"""Gorynych (HYDRA-Omega v7) — Clean Modular Post-Transformer LLM on Apple Silicon MLX."""

from .bsa_kernels import PagedINT8BSACache, bsa_int8_flash_decode_fast, bsa_mean_score_fast
from .config import GorynychConfig, OmegaConfig
from .fwht import Butterfly2PadeMoE, fwht
from .gorynych_qwen import (
    GorynychQwen,
    GorynychQwenConfig,
    load_gorynych_adapters,
    load_gorynych_checkpoint,
    load_qwen35_into_gorynych,
    save_gorynych_adapters,
    save_gorynych_checkpoint,
)
from .gorynych_qwen4 import (
    Gorynych35B,
    Gorynych35BConfig,
    extract_gorynych35b_upgrades,
    load_gorynych_35b,
    save_gorynych35b_upgrades,
)
from .llama_baseline import LlamaBaseline, LlamaConfig
from .memory import HouseholderPadeMemory, LayerCache, SWACache, SlidingWindowAttention
from .model import Gorynych, GorynychBlock, HydraOmega, HydraOmegaBlock
from .mtp import Eagle3DraftModel, MTPHead
from .muon import MuonAdamW, newton_schulz_5
from .pade import PADE_ARCHETYPES, pade_positive_kernel, pade_rational
from .ple import PLECache, PatternLookupEmbedding
from .sparse_moe import FineGrainedSparseMoE
from .ttt import count_ttt_params, restore_ttt_params, snapshot_ttt_params, ttt_adapt

__all__ = [
    "GorynychConfig",
    "Gorynych",
    "GorynychBlock",
    "MTPHead",
    "PagedINT8BSACache",
    "bsa_mean_score_fast",
    "bsa_int8_flash_decode_fast",
    "GorynychQwenConfig",
    "GorynychQwen",
    "load_qwen35_into_gorynych",
    "save_gorynych_checkpoint",
    "load_gorynych_checkpoint",
    "save_gorynych_adapters",
    "load_gorynych_adapters",
    "Gorynych35BConfig",
    "Gorynych35B",
    "load_gorynych_35b",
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
