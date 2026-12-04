"""Gorynych (HYDRA-Omega v7) — Clean Modular Post-Transformer LLM on Apple Silicon MLX."""

from .config import GorynychConfig, OmegaConfig
from .fwht import Butterfly2PadeMoE, fwht
from .gorynych_qwen import GorynychQwen, GorynychQwenConfig, load_qwen35_into_gorynych
from .llama_baseline import LlamaBaseline, LlamaConfig
from .memory import HouseholderPadeMemory, LayerCache, SWACache, SlidingWindowAttention
from .model import Gorynych, GorynychBlock, HydraOmega, HydraOmegaBlock
from .muon import MuonAdamW, newton_schulz_5
from .pade import PADE_ARCHETYPES, pade_positive_kernel, pade_rational
from .ple import PLECache, PatternLookupEmbedding
from .ttt import count_ttt_params, restore_ttt_params, snapshot_ttt_params, ttt_adapt

__all__ = [
    "GorynychConfig",
    "Gorynych",
    "GorynychBlock",
    "GorynychQwenConfig",
    "GorynychQwen",
    "load_qwen35_into_gorynych",
    "PLECache",
    "PatternLookupEmbedding",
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
