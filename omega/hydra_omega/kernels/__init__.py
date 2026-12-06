"""14 Custom Fused Apple Metal GPU Kernels for «Горыныч v7» (HYDRA-Omega).

Kernel Index:
  K1  fwht_fast                       — Fused Fast Walsh-Hadamard Transform + VJP
  K2  invert_unit_lower_tri_fast      — Single-launch on-chip (I + A)^(-1) + VJP
  K3  pade_pos_l2_norm_fast           — Positive Padé(3,2) + L2 key normalization + VJP
  K4  pade_signed_l2_norm_fast        — Signed Padé(3,2) + L2 S^(DK-1) key normalization + VJP
  K5  butterfly2_pade_fast            — Fused Butterfly-2 Padé MoE + exact VJP
  K6  wy_chunk_scan_fast              — Chunkwise WY inter-chunk state scan + exact VJP
  K7  dilconv_softsign_fast           — Causal DilConv + softsign + VJP
  K8  bsa_mean_score_fast             — INT8 Pre-RoPE block-summary scoring (L2 SRAM)
  K9  bsa_int8_flash_decode_fast      — Online-softmax 1M-context INT8 Flash-BSA decode
  K10 single_step_delta_fast / delta2 — O(1) T=1 Householder Delta / DeltaProduct-2 decode
  K11 fused_pade_swiglu_indexed_fast  — Per-expert Padé(3,2)-SwiGLU fused Metal kernel
  K12a single_step_givens_delta_fast  — O(1) T=1 trigonometric Givens SO(d) decode
  K12b single_step_givens_cayley_fast — O(1) T=1 trig-free Cayley/Weierstrass SO(d) decode
  K13 titans_chunk_scan_fast          — Fused 2-layer Titans-MLP chunk scan + exact VJP
  K14 sinkhorn_knopp                  — Register-only 4x4 Birkhoff Sinkhorn-Knopp + exact VJP
  K15 flash_topk_causal_fast          — O(L)-memory Flash-TopK Attention + O(L*K*D) Metal VJP
"""

from .bsa_kernels import (
    PagedINT8BSACache,
    bsa_int8_flash_decode_fast,
    bsa_mean_score_fast,
    build_mean_blocks_int8,
    dequantize_int8_per_token,
    quantize_int8_per_token,
)
from .metal_delta import (
    butterfly2_pade_fast,
    can_use_dilconv,
    can_use_fused_b2,
    can_use_pade_l2,
    can_use_step_delta,
    can_use_wy_scan,
    dilconv_softsign_fast,
    fused_pade_swiglu_indexed_fast,
    fwht_fast,
    invert_unit_lower_tri_fast,
    pade_pos_l2_norm_fast,
    pade_signed_l2_norm_fast,
    single_step_delta2_fast,
    single_step_delta_fast,
    single_step_givens_cayley_fast,
    single_step_givens_delta_fast,
    wy_chunk_scan_fast,
)
from .flash_topk_kernel import can_use_flash_topk, flash_topk_causal_fast, flash_topk_causal_reference
from .sinkhorn_kernel import sinkhorn_knopp
from .titans_kernels import can_use_titans_scan, titans_chunk_scan_fast

__all__ = [
    "fwht_fast",
    "invert_unit_lower_tri_fast",
    "pade_pos_l2_norm_fast",
    "pade_signed_l2_norm_fast",
    "can_use_pade_l2",
    "butterfly2_pade_fast",
    "can_use_fused_b2",
    "wy_chunk_scan_fast",
    "can_use_wy_scan",
    "dilconv_softsign_fast",
    "can_use_dilconv",
    "single_step_delta_fast",
    "single_step_delta2_fast",
    "can_use_step_delta",
    "fused_pade_swiglu_indexed_fast",
    "single_step_givens_delta_fast",
    "single_step_givens_cayley_fast",
    "PagedINT8BSACache",
    "bsa_mean_score_fast",
    "bsa_int8_flash_decode_fast",
    "quantize_int8_per_token",
    "dequantize_int8_per_token",
    "build_mean_blocks_int8",
    "can_use_titans_scan",
    "titans_chunk_scan_fast",
    "sinkhorn_knopp",
    "can_use_flash_topk",
    "flash_topk_causal_fast",
    "flash_topk_causal_reference",
]
