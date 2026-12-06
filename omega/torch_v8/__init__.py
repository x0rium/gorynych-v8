"""PyTorch + Triton + FLA port of «Горыныч v8» (1:1 weight-compatible with Apple MLX `hydra_omega`)."""

from .model import GorynychTorch, GorynychTorchConfig, chunked_ce_and_topk_kl_loss
from .muon import MuonAdamW

__all__ = [
    "GorynychTorch",
    "GorynychTorchConfig",
    "MuonAdamW",
    "chunked_ce_and_topk_kl_loss",
]
