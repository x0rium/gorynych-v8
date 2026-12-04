"""HYDRA-Omega v3 — Clean Modular Post-Transformer LLM on Apple Silicon MLX."""

from .config import OmegaConfig
from .fwht import Butterfly2PadeMoE, fwht
from .llama_baseline import LlamaBaseline, LlamaConfig
from .memory import HouseholderPadeMemory, LayerCache
from .model import HydraOmega, HydraOmegaBlock
from .muon import MuonAdamW, newton_schulz_5
from .pade import PADE_ARCHETYPES, pade_positive_kernel, pade_rational

__all__ = [
    "OmegaConfig",
    "HydraOmega",
    "HydraOmegaBlock",
    "HouseholderPadeMemory",
    "LayerCache",
    "Butterfly2PadeMoE",
    "fwht",
    "pade_rational",
    "pade_positive_kernel",
    "PADE_ARCHETYPES",
    "MuonAdamW",
    "newton_schulz_5",
    "LlamaConfig",
    "LlamaBaseline",
]
