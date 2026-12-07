---
language:
  - en
license: mit
tags:
  - gorynych
  - nope
  - zero-rope
  - deltanet
  - titans
  - sparse-moe
  - mtp
  - base-model
  - mlx
  - apple-silicon
datasets:
  - mlfoundations/dclm-baseline-1.0
metrics:
  - accuracy
  - perplexity
---

# Gorynych-v8-0.5B-Base-1B (Raw Base Checkpoint)

This is the **raw, unaligned `1.0B`-token English DCLM base checkpoint** of **Gorynych v8 (`512.9M` total params, `380.5M` body, `132.4M` tied embeddings, `V=129,280`, 0% RoPE)**—released for open reproducibility alongside its post-trained sibling [`x0rium/Gorynych-v8-0.5B-Agent-1M`](https://huggingface.co/x0rium/Gorynych-v8-0.5B-Agent-1M).

## Training Summary
- **Hardware & Compute:** `8× RTX 5090`, `2h 10m` (`114,916 tok/s`, `$28` total compute).
- **Data:** `1.0B` tokens of English DCLM at `T = 1,024`, trained from scratch with `MuonAdamW` + auxiliary `MTP-2` head loss (`Best Val PPL = 38.78`).
- **Architecture:** `12` layers, `d_model = 1024`, **0% RoPE**: `8× Householder DeltaNet` + `1× Polar Titans-MLP` (Layer 5) + `3× SymTopKAttention` (Layers 3, 7, 11, `K=16`, GQA `H_kv=4`) + `4`-stream Sinkhorn `mHC` + `16`-expert `Padé-GLU` Sparse MoE (`top-2` + shared) + `MTP-2`.
- **1-to-1 Cross-Platform Parity:** Loads with `strict=True` (`518/518` exact keys) in both PyTorch CUDA (`omega/torch_v8`) and Apple Silicon MLX (`omega/hydra_omega`).

## Verified Base Benchmarks

| Benchmark | Gorynych-v8-0.5B-Base-1B (`1.0B` tok) | Reference: `Pythia-410M` (`300B` tok) |
|---|---:|---:|
| **`HellaSwag`** (`lm-eval`, 0-shot, `limit=500`) | **`42.0%`** | `40.6%` |
| **`ARC-Easy`** (`lm-eval`, 0-shot, `limit=500`) | **`46.2%`** (`51.0%` acc) | `45.6%` |
| **`WinoGrande`** (`lm-eval`, 0-shot, `limit=500`) | `53.4%` | `53.8%` |
| **`PIQA`** (`lm-eval`, 0-shot, `limit=500`) | `61.8%` (`63.0%` acc) | `67.2%` |
| **`BoolQ`** (`lm-eval`, 0-shot, `limit=500`) | `56.0%` | `60.4%` |
| **`Zero-Shot NIAH 1K / 4K / 16K / 32K`** (`train=1K`, 0% RoPE) | **`100.0%`** (`+6.31 / +6.24 / +5.91 / +5.66 nats`) | — |
| **Apple M5 Max `MTP-2` Lossless Decode (BF16 MLX)** | **`307.5 tok/s`** (`2.60×` vs `118.2`, `accept=2.94/3`, `exact=True`) | — |

## Links
- **Post-Trained Flagship (`SFT → Dr.GRPO+DAPO → 4K Ext`, `1M` Exact NIAH):** [x0rium/Gorynych-v8-0.5B-Agent-1M](https://huggingface.co/x0rium/Gorynych-v8-0.5B-Agent-1M)
- **Full Source Code, Triton/FLA & 15 Apple Metal Kernels:** [github.com/x0rium/gorynych-v8](https://github.com/x0rium/gorynych-v8)
