# HYDRA-UMA v2

**Split-Cache Unified-Memory (CPU L1/L2 || GPU Metal) Neural Architecture** — a post-Transformer, KV-cache-free sequence modeling block co-designed for **Apple Silicon (M-series)** and Unified Memory Architectures (UMA).

Built from pure C + Apple Metal (`clang -O3 -mcpu=native`), zero external ML framework dependencies, and backed by **5 strict mathematical verification gates** (`Causality = 0.0`, `Prefill == Decode = 0.0` bit-exact, and numerical finite-difference gradient verification).

---

## Architecture Overview

Traditional Transformers were designed for discrete PCIe GPUs with massive HBM bandwidth and dense GEMMs. On **Unified Memory Architectures** (Apple Silicon, AMD Strix Halo, NVIDIA Grace-Hopper), the CPU and GPU share the **exact same physical memory (`MTLResourceStorageModeShared`)** with **zero copy overhead**, while the **CPU's L1/L2 cache (16 MB on M5 Max)** operates completely independently from the GPU's Unified RAM memory bus.

**HYDRA-UMA v2** exploits this asymmetry directly inside every layer:

```text
x_t  (shared Unified Memory pointer — 0 bytes copied)
 │
 ▼
Pre-RMSNorm
 │
 ▼
┌────────────────────────────────────────────────────────┐
│  [CPU L1-Resident O(1) Sequence Mixer — 12.5 KB state] │
│   1. Ring-Buffer Dilated Causal Conv {0,1,2,4,8,16,32} │
│      + softsign residual (sharp local/mid syntax)      │
│   2. 4-Head Normalized Multi-Scale GLA (S_t, Z_t)      │
│      (associative infinite-horizon key-value memory)   │
└──────────────────────────┬─────────────────────────────┘
                           │ mid = x + conv_delta + gla_out
                           ▼
                       RMSNorm2
                           │ xm  (shared pointer)
             ┌─────────────┴─────────────────────────────┐
             │ (PARALLEL ZERO-COPY ON APPLE SILICON!)    │
             ▼                                           ▼
┌──────────────────────────────────┐      ┌──────────────────────────────────┐
│ [CPU L2 Branch — fits in 16MB L2]│      │ [GPU Metal Branch — Unified RAM] │
│  Top-2-of-16 ReLU² Micro-MoE     │      │  Dense Shared SiLU FFN           │
│  (zero-skipping, 12.5% active)   │      │  (streams heavy shared weights)  │
└────────────────┬─────────────────┘      └────────────────┬─────────────────┘
                 │                                         │
                 └──────────────────► (+) ◄────────────────┘
                                       │
                  y_t = x_t + mix_delta + cpu_moe_out + gpu_shared_out
```

### Why v2 Beats v1 & Standard Transformers
- **Post-Mixer Split (Zero Lazy Shortcut):** Both the CPU Top-2 MoE and GPU Shared FFN consume `xm = RMSNorm2(x + conv_delta + gla_out)`, forcing 100% of channel-mixing gradients through the sequence mixer.
- **Direct `conv_delta` Skip + Normalized GLA (`S_t`, `Z_t`):** Combines sharp multi-scale local syntax (`DilConv`) with normalized associative key-value memory (`GLA`) in a tiny **12.5 KB $O(1)$ L1 state** (`5.1×` smaller than a 128-token KV-cache, and constant as context grows to 8K–128K!).
- **98.5%–100.0% Free Hardware Overlap on Apple M5 Max:** The L2-resident CPU MoE executes concurrently while Metal streams the dense Shared FFN from LPDDR5 — hiding ~100 µs of sparse CPU compute behind the GPU for `< 2 µs` net overhead.

---

## Verified Benchmarks (Apple M5 Max, 16 MB L2, 64 GB UMA)

### 1. Code Modeling Showdown (600 steps, 242 KB unseen held-out Rust validation, `SEQ_LEN=128`, `D=64`, 2 layers)

| Model | Val Loss | Perplexity | Δ Perplexity | Decode (`batch=1`, CPU) | Train Time | State / Layer | Params / Layer |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_transformer` (MHA + KV-cache + Dense MLP) | 2.1368 | 8.47 | — | 10.34 µs (48.4k tok/s) | 8.84 s | 64.0 KB ($O(T)$) | 41,088 (100% active) |
| **`hydra_uma_v2`** | **1.5339** | **4.64** | **-45.3%** | **7.55 µs (66.2k tok/s)** | **7.05 s** | **12.5 KB ($O(1)$)** | 99,908 (Top-2 sparse) |

All 5 verification gates passed with **`causality_err = 0.0`**, **`Prefill == Decode = 0.0`**, `grad_x_err = 0.019`, `grad_p_err = 0.0018`.

### 2. Multi-Hop Latent Reasoning (No Chain-of-Thought, 8,000 shuffled 3–4 hop pointer-chasing + mod-10 tasks, Huginn/Ouro Sandwich)

| Model | Loops `K` | Val Loss | Answer Accuracy (`?x=<digit>`) | Correct / Total |
|---|---:|---:|---:|---:|
| `baseline_transformer` | 1 | 1.6171 | 10.4% *(random = 10%)* | 46 / 443 |
| `baseline_transformer` | 2 | 1.6289 | 10.6% | 47 / 443 |
| **`hydra_uma_v2`** | **1** | **1.5109** | **66.6%** | **295 / 443** |
| **`hydra_uma_v2`** | **2** | **1.5103** | **64.6%** | **286 / 443** |

### 3. Real Apple M5 Max Zero-Copy `CPU L2 || GPU Metal` Overlap (`MTLResourceStorageModeShared`)

| Layer Scale | Isolated CPU L2 Branch | Isolated Metal GPU Branch | Sequential CPU→GPU | **Parallel Zero-Copy `CPU L2 \|\| GPU`** | Overlap Efficiency |
|---|---:|---:|---:|---:|---:|
| **1B–3B class** (`D=1024`, 4.2 MB L2 MoE + 16.8 MB GPU FFN) | 40.3 µs | 198.6 µs | 237.9 µs | **192.8 µs** | **100.0%** |
| **7B–8B class** (`D=2048`, 12.6 MB L2 MoE + 67.1 MB GPU FFN) | 98.2 µs | 311.6 µs | 398.0 µs | **313.1 µs** (**2.33×** vs CPU, **1.27×** vs Seq) | **98.5%** |

Numerical parity between Pure CPU and Parallel Zero-Copy `CPU L2 || GPU Metal`: **`max_diff = 1.49e-07`**.

---

## Quickstart

```bash
# Generate reproducible code + reasoning datasets, verify all 5 gates, and run benchmarks
make all

# Run only the 5 mathematical verification gates (Causality, Prefill==Decode, Gradient Check)
make verify

# Run the 600-step code modeling showdown
make bench

# Run the Huginn/Ouro multi-hop latent reasoning benchmark
make reasoning

# Run the Apple Silicon Zero-Copy Metal CPU||GPU overlap benchmark (macOS Apple Silicon)
make metal
```

## Repository Structure

- [include/hydra_block.h](include/hydra_block.h) — Public C ABI for UMA-native blocks (`forward`, `backward`, `decode_init`, `decode_step`).
- [blocks/hydra_uma_v2.c](blocks/hydra_uma_v2.c) — **HYDRA-UMA v2** full forward, analytical BPTT backward, and bit-exact $O(1)$ decode step.
- [blocks/baseline_transformer.c](blocks/baseline_transformer.c) — Standard Pre-RMSNorm Transformer baseline with KV-cache.
- [harness/verify_and_train.c](harness/verify_and_train.c) — 5-gate verifier + AdamW trainer + `batch=1` decode benchmark.
- [harness/looped_reasoning.c](harness/looped_reasoning.c) — Huginn/Ouro looped sandwich (`Prelude -> Core x K -> Coda`) reasoning arena.
- [harness/metal_uma_bench.mm](harness/metal_uma_bench.mm) — Native Apple Metal + ARM64 NEON zero-copy parallel benchmark.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Deep technical specification & design rationale.
