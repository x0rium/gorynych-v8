"""Modular Building Blocks for «Горыныч v7»: mHC, Canon-AC, AttnRes, Padé-MoE, FFN, PLE, MTP."""

from .adaptive_depth import TokenHaltingRouter, compute_halting_distribution, ponder_adaptive_loss
from .attn_res import DepthAttnRes, InklingCrossPassGate
from .block_diffusion import BlockDiffusionDecoder, BlockDiffusionLayer
from .canon import CausalCanonConv1D
from .ffn import SharedDenseFFN
from .fwht import Butterfly2PadeMoE, fwht
from .jepa import CausalLeJEPAHead, sigreg_epps_pulley
from .mhc import ManifoldHyperConnection, sinkhorn_knopp
from .mtp import Eagle3DraftModel, MTPHead
from .pade import PADE_ARCHETYPES, PADE_UNIFORM_INIT, init_expert_pade, init_gla_pade, pade_positive_kernel, pade_rational
from .ple import PLECache, PatternLookupEmbedding
from .sparse_moe import FineGrainedSparseMoE

__all__ = [
    "ManifoldHyperConnection",
    "sinkhorn_knopp",
    "CausalCanonConv1D",
    "DepthAttnRes",
    "InklingCrossPassGate",
    "TokenHaltingRouter",
    "compute_halting_distribution",
    "ponder_adaptive_loss",
    "BlockDiffusionDecoder",
    "BlockDiffusionLayer",
    "SharedDenseFFN",
    "Butterfly2PadeMoE",
    "fwht",
    "CausalLeJEPAHead",
    "sigreg_epps_pulley",
    "FineGrainedSparseMoE",
    "PatternLookupEmbedding",
    "PLECache",
    "MTPHead",
    "Eagle3DraftModel",
    "PADE_ARCHETYPES",
    "PADE_UNIFORM_INIT",
    "init_gla_pade",
    "init_expert_pade",
    "pade_rational",
    "pade_positive_kernel",
]
