"""Surgical Metal Transplants («Горыныч-0.65B» & «Горыныч 35B-A3B v4.5»).

Isolated from the pure from-scratch `hydra_omega` architecture so `hydra_omega/` stays clean
while keeping all 1M-context Qwen3.5 / Qwen4-35B-A3B loaders, trainers, and FastAPI server working 100%.
"""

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

__all__ = [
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
    "save_gorynych35b_upgrades",
    "extract_gorynych35b_upgrades",
]
