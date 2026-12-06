"""Self-contained DistillKit unpackers for DeepSeek-DCLM / Reasoning (V=129,280) & Qwen3-235B (V=151,936)."""

from __future__ import annotations

import math
import torch

from .bitpack import unpack_from_bytes
from .config import DistributionQuantizationConfig
from .monotonic_logprobs import decompress_monotonic_logprobs

QWEN3_235B_COMPRESS_CFG = DistributionQuantizationConfig(
    d=151936,
    delta_encoding=True,
    error_diffusion=False,
    exact_dtype="float32",
    exact_k=32,
    k=128,
    polynomial_terms=[0, 1, 2],
    residual_bins=[],
    term_dtype="float32",
)
QWEN3_VOCAB_BITS = int(math.ceil(math.log2(QWEN3_235B_COMPRESS_CFG.d)))  # 18 bits
DEEPSEEK_VOCAB_BITS = int(math.ceil(math.log2(129280)))  # 17 bits


def unpack_int64_bitpacked(packed: torch.Tensor, k_out: int, bits: int = DEEPSEEK_VOCAB_BITS) -> torch.Tensor:
    """Unpack DistillKit legacy bit-packed int64 tensor [..., M] -> [..., k_out] int32."""
    elems_per_64 = 64 // bits
    mask = (1 << bits) - 1
    p = packed.to(torch.int64)
    unpacked = torch.empty(*p.shape[:-1], p.shape[-1] * elems_per_64, dtype=torch.int64, device=p.device)
    for i in range(elems_per_64):
        unpacked[..., i::elems_per_64] = (p >> (bits * i)) & mask
    return unpacked[..., :k_out].to(torch.int32)


def unpack_deepseek_legacy_batch(
    packed_indices: torch.Tensor,  # [L, M] int64/uint64
    exact_values: torch.Tensor,    # [L, 32] float32
    keep_k: int = 32,
    bits: int = DEEPSEEK_VOCAB_BITS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack DeepSeek-DCLM / MixedModeReasoning exact Top-32 FP32 logprobs & indices."""
    k = min(keep_k, exact_values.shape[-1])
    idx = unpack_int64_bitpacked(packed_indices, k_out=k, bits=bits)
    val = exact_values[..., :k].to(torch.float16)
    return idx, val


def unpack_qwen3_235b_batch(
    compressed_logprobs: torch.Tensor,
    bytepacked_indices: torch.Tensor,
    keep_k: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    lp = decompress_monotonic_logprobs(compressed_logprobs.to(torch.uint8), QWEN3_235B_COMPRESS_CFG)
    idx = unpack_from_bytes(
        bytepacked_indices.to(torch.uint8),
        QWEN3_VOCAB_BITS,
        original_num_elements=lp.shape[-1],
    )
    if keep_k < lp.shape[-1]:
        idx = idx[..., :keep_k]
        lp = lp[..., :keep_k]
    return idx.to(torch.int32), lp.to(torch.float16)
