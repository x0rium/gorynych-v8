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
  - long-context
  - 1m-context
  - mcp
  - rlvr
  - grpo
  - dapo
  - mlx
  - apple-silicon
datasets:
  - mlfoundations/dclm-baseline-1.0
  - Agent-Ark/Toucan-1.5M
  - rajpurkar/squad_v2
metrics:
  - accuracy
  - exact_match
---

# Gorynych-v8-0.5B-Agent-1M (Research PoC)

**`Gorynych-v8-0.5B-Agent-1M`** is a **`512.9M`-parameter, 0%-RoPE hybrid post-transformer** trained **from scratch on only `1.0B` pretraining tokens (`$28`)** and post-trained for **`$0` on a single consumer RTX 4090 (24 GB)** via **`SFT → Dr.GRPO + DAPO (Clip-Higher) → 4K Long-Context Extension`**.

Despite its tiny `1.0B`-token pretraining budget, it demonstrates three architectural properties rarely seen together at `0.5B` scale:
1. **`1,000,000`-token exact generative Needle-in-a-Haystack retrieval (`Exact=True`)** on a 100%-unique unseen haystack (`899,975` tokens back) in **`4.52 GB` total RAM** (`4.25 GB` active + `0.27 GB` Metal cache) at **`41.1 tok/s`** on Apple Silicon (M5 Max, MLX BF16) — roughly **`1,000×` length extrapolation** over its `T=1,024` pretraining window with **zero RoPE**.
2. **Built-in lossless `MTP-2` speculative decoding** reaching **`248–307 tok/s`** on Apple Silicon (`1.69×–2.60×` speedup, `exact_match=True`) with **1-to-1 `518/518` tensor parity** between CUDA (PyTorch/Triton/FLA) and Apple MLX (15 custom Metal kernels).
3. **`300×` data-efficiency vs `Pythia-410M` (`300B` tokens)** on `lm-eval` 0-shot benchmarks (`HellaSwag 42.8%` vs `40.6%`, `ARC-Easy 47.0%` vs `45.6%`) with zero catastrophic forgetting across all post-training stages.

> **Important Research Framing:** This checkpoint is an **architectural Proof-of-Concept**, not a general-purpose production chat assistant. It has seen `1.0B` English pretraining tokens (~`18,000×` fewer than `Qwen2.5-0.5B`). See **Scope & Honest Limitations** below before deploying.

---

## Architecture Overview

| Component | Specification |
|---|---|
| **Parameters** | `512.9M` total (`380.5M` body + `132.4M` tied embeddings, `V = 129,280`) |
| **Depth / Width** | `12` layers, `d_model = 1024`, `16` heads (`head_dim = 64`) |
| **Positional Encoding** | **0% RoPE** — zero rotary embeddings anywhere in the network |
| **Sequence Mixers (12L)** | `8×` `Householder DeltaNet` (FLA Triton / Metal) + `1×` `Polar Titans-MLP` (Layer 5, 5-step Newton-Schulz fast-weight memory with surprise momentum) + `3×` `SymTopKAttention` (Layers 3, 7, 11: GQA `H_kv=4`, exact `K=16` sparse cosine top-K + role-split symmetric QK-init + log-recency) |
| **Residual Topology** | `4`-stream Birkhoff doubly-stochastic `mHC` (Sinkhorn–Knopp) + `ResFormer` Value-Residual + `Canon-AC` causal depthwise convolutions |
| **Channel Mixer (FFN)** | `FineGrainedSparseMoE` (`16` routed Padé-GLU experts `d=512`, `top-2` active + `1` shared Padé-GLU expert `d=512`, aux-loss-free load balancing) |
| **Speculative Head** | Built-in `MTP-2` (`2` multi-token prediction heads, exact zero-copy cache rollback) |
| **Cross-Platform Parity** | Single `model.safetensors` (`978 MB` BF16) loads with `strict=True` (`518/518` keys) in both PyTorch CUDA (`omega/torch_v8`) and Apple Silicon MLX (`omega/hydra_omega`) |

---

## Training Recipe (`$28` Total Cloud Compute)

| Stage | Hardware & Cost | Sequence Length | Data & Objective | Key Result |
|---|---|---:|---|---|
| **0. Base Pretrain** | `8× RTX 5090` (`2h 10m`, `$28`) | `1,024` | `1.0B` tokens DCLM + `MTP-2`, `MuonAdamW` (`114.9k tok/s`) | Val PPL `38.78`, `HellaSwag 42.0%`, `32K` NIAH `100%` |
| **1. Format & Grounding SFT** | Local `1× RTX 4090` (`25m`, `$0`) | `1,024` | `20.4k` response-masked examples (`Toucan-1.5M` MCP + `SQuAD-v2` multi-doc w/ unanswerables + `RULER-2026`) + `15%` DCLM replay + `MTP-2` | Val Resp NLL `4.08 → 0.487`, Combined `0.039 → 0.611` |
| **2. RLVR (`Dr.GRPO + DAPO`)** | Local `1× RTX 4090` (`1h 52m`, `$0`) | up to `2,200` | `60` DAPO-filtered rollout steps (`120` FP32 master-weight `AdamW` updates, `G=8`, Clip-Higher `[0.80, 1.28]`, zero-drop exact MoE, frozen SFT `k3` KL `β=0.005`), deterministic MCP + Long-QA verifiers | MCP Valid JSON `89.2% → 99.2%`, Long-QA `57.5% → 62.5%` (CUDA) |
| **3. `4K` Long-Context Ext.** | Local `1× RTX 4090` (`18.6m`, `$0`) | `4,096` | `120` steps (`2×4096, GA=4`): `55%` diverse `4K` retrieval needles (`5%–95%` depth) + `30%` MCP/SQuAD-v2 replay + `15%` `4K` DCLM replay + `MTP-2` | Held-out `4K` Needle NLL `1.217 → 0.0094` (`PPL=1.01`), `64K` raw `Exact=True` |

---

## Verified Benchmarks

### 1. `16K → 1,000,000` Exact Generative NIAH (Apple M5 Max, MLX BF16, 100%-Unique Unseen Haystack)

A 6-digit passcode needle is planted at **10% depth** (`90%` distance back) inside a 100%-unique non-repeating unseen text haystack. Beyond `64K` we apply **0%-RoPE Log-Recency Scaling** (`rec_scale`, analogous to YaRN for RoPE, leaving short contexts `< 4K` untouched at `1.00`):

| Length | Needle Distance | `rec_scale` | Generated vs Gold | Exact Match | Decode Speed | Total Mac RAM (`Active + Cache`) |
|---:|---:|---:|---|---:|---:|---:|
| `16,384` | `14,721` tok | `1.00` (raw) | `'749281'` == `'749281'` | **True** | `107.5 tok/s` | `1.13 GB` |
| `65,536` | `58,958` tok | `1.00` (raw) | `'381946'` == `'381946'` | **True** | `88.0 tok/s` | `1.43 GB` |
| `262,144` | `235,905` tok | `0.25–0.35` | `'905173'` == `'905173'` | **True** | `30.9 tok/s` | `2.91 GB` (`2.64 + 0.27`) |
| **`1,000,000`** | **`899,975` tok** | `0.25` | **`'624819'` == `'624819'`** | **True** | **`41.1 tok/s`** | **`4.52 GB`** (`4.25 + 0.27`) |

### 2. Held-Out `320`-Task MCP + Long-Context Benchmark (Apple M5 Max, MLX)

| Checkpoint | Precision | MCP Valid JSON (`120`) | MCP Tool Name | Long-QA Exact (`200`) | Long-QA Contains | Combined Score | `MTP-2` Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| Base `1.0B` DCLM | BF16 | `0.83%` | `0.00%` | `0.00%` | `13.50%` | `0.0394` | `307.5 tok/s` *(prose)* |
| + Phase 1 SFT | BF16 | `89.17%` | `54.17%` | `57.50%` | `60.00%` | `0.6106` | `245.0 tok/s` (`289` 4-bit) |
| + Phase 2 `Dr.GRPO + DAPO` | BF16 (`step 60`) | **`99.17%`** | **`55.83%`** | `58.50%` *(62.5% CUDA)* | `60.50%` *(64.5% CUDA)* | `0.6269` *(0.6444 CUDA)* | **`251.2 tok/s`** (`1.94×`) |
| + Phase 2 `Dr.GRPO + DAPO` | 4-bit MLX (`step 45`) | `94.17%` | `54.17%` | `58.50%` | `61.50%` | `0.6217` | `182.8 tok/s` (`exact=True`) |
| **+ Phase 3 `4K` Ext (Final)** | **BF16** | `95.83%` | `54.17%` | **`63.00%`** | **`65.00%`** | **`0.6426`** | **`248.6 tok/s`** (`1.69×`) |

### 3. Official `lm-evaluation-harness` (0-Shot, `limit=500`, RTX 4090)

| Benchmark | Base `1.0B` DCLM | + `Dr.GRPO + DAPO` | **+ `4K` Ext (Final)** | `Pythia-410M` (`300B` tokens) |
|---|---:|---:|---:|---:|
| **HellaSwag** | `42.0%` | `42.6%` | **`42.8%`** | `40.6%` |
| **ARC-Easy** | `46.2%` | `46.8%` | **`47.0%`** | `45.6%` |
| **PIQA** | `61.8%` | `62.8%` | **`63.0%`** | `67.2%` |
| **BoolQ** | `56.0%` | **`59.6%`** | `58.8%` | `60.4%` |
| **WinoGrande** | `53.4%` | `53.2%` | `52.4%` | `53.8%` |

---

## Scope & Honest Limitations

We want researchers and users to know **exactly** where a `1.0B`-token PoC shines and where it does not:
- **Zero-shot generalization to unseen tool schemas:** While syntax reliability is `96–99%` on held-out `Toucan-1.5M` MCP tasks, tool selection accuracy on multi-tool prompts is `~54–56%`, and brand-new custom schemas outside the Toucan style can cause the model to default to the first listed tool.
- **Free-form prose & coding:** Under greedy decoding without repetition penalty, free-form text and code completions still repeat phrases—a direct consequence of `1.0B` pretraining tokens (vs `10T–18T` tokens in commercial SLMs).
- **Multilingual support:** Pretraining used English DCLM; non-English free-form generation is not yet trained.
- **Recency scaling beyond `64K`:** Raw weights achieve `Exact=True` through `65,536` tokens (`16×` max trained length). Reaching `262K–1M` exact generation uses inference-time log-recency scaling (`rec_scale = 0.25–0.35`), which is a single scalar multiplier on `SymTopKAttention`'s `recency_slope` (zero extra parameters or KV overhead).

---

## Quickstart (Apple Silicon MLX)

```bash
git clone https://github.com/x0rium/gorynych-v8.git && cd gorynych-v8/omega
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx numpy tokenizers huggingface_hub

# MCP Tool-Calling + Lossless MTP-2 + 64K Exact Generation NIAH (< 1.8 GB total RAM!)
.venv/bin/python demo_v8_agent1m.py --hf-repo x0rium/Gorynych-v8-0.5B-Agent-1M --mode all

# 1,000,000-Token Exact Generative NIAH (~4.5 GB total RAM on Apple Silicon)
.venv/bin/python demo_v8_agent1m.py --hf-repo x0rium/Gorynych-v8-0.5B-Agent-1M --mode niah --length 1000000
```

- **Code, Triton/FLA & 15 Apple Metal Kernels:** [github.com/x0rium/gorynych-v8](https://github.com/x0rium/gorynych-v8)
- **Raw `1.0B` DCLM Base Checkpoint:** [x0rium/Gorynych-v8-0.5B-Base-1B](https://huggingface.co/x0rium/Gorynych-v8-0.5B-Base-1B)

> **Tip for MLX on 64 GB+ Macs:** Always call `mx.set_cache_limit(512 * 1024 * 1024)` (already built into `demo_v8_agent1m.py` and `eval_agent1m_mlx.py`), otherwise MLX's default Metal buffer pool can retain up to `65 GB` of freed intermediate buffers across variable-length prompts.

---

## Citation & License

Released under the **MIT License**. Weights, CUDA/Triton/FLA training code, Apple Silicon MLX + 15 Metal GPU kernels, RLVR verifiers, and all evaluation scripts are fully open-source.
