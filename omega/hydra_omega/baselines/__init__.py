"""Reference Frontier Baselines for Controlled Head-to-Head Showdowns."""

from .deepseek_v4 import DeepSeekV4Config, DeepSeekV4Mini
from .hnet import HNetConfig, HNetGorynych, _parallel_ema_scan
from .llama import LlamaBaseline, LlamaConfig

__all__ = [
    "DeepSeekV4Config",
    "DeepSeekV4Mini",
    "LlamaConfig",
    "LlamaBaseline",
    "HNetConfig",
    "HNetGorynych",
    "_parallel_ema_scan",
]
