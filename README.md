# Горыныч v3 / HYDRA-Ω & HYDRA-UMA

**L2-Cache-First Post-Transformer & `1,000,000`-Token Apple Silicon Engine** co-designed for **Apple Silicon (M-series)** and Unified Memory Architectures (UMA): **Signed Orthogonal Householder Padé-Delta (`DeltaProduct-2`, Trig-Free Cayley `Givens SO(d)`, & Nonlinear `Titans-MLP`)** + **4-Stream Sinkhorn–Knopp `mHC`** + **`1M` `PagedINT8BSACache` & Fused Metal `NoPE Mean-Key Flash-BSA`** + **Layer-2 `PLE` N-Gram Memory** + **Zero-Matrix Butterfly-2 Padé MoE & Fine-Grained Sparse `Padé-SwiGLU MoE`** + **14 Custom Fused Apple Metal GPU Kernels** + **1-Layer Attention `EAGLE-3 / MTP-2`** + **`MuonAdamW`** + **`TTT-Padé`**.

> **Main active implementation:** [`omega/`](omega/README.md) (clean Apple Silicon MLX + 14 custom Metal GPU kernels, from **`45M–128M` trained from scratch** — **«Горыныч v7»** beating **`DeepSeek-V4-Mini`** by **`-10.52 ppl @ 1K` (`68.60` vs `79.12`)**, **`4.92× @ 8K` (`61.04` vs `300.04`)**, **`HellaSwag 35.5%`**, **`LAMBADA 1038.7`**, **`390.5 tok/s` exact SpecDecode**, and **`100% vs 5.1%` on `S_4 8×`** — to **`Горыныч-0.65B`** and **`Горыныч 35B-A3B v4.5`**).  
> **Mathematical specification & falsification ledger:** [`docs/GORYNYCH_MATH_SPEC.md`](docs/GORYNYCH_MATH_SPEC.md) (and Phase-1 archive [`docs/HYDRA_OMEGA_SPEC.md`](docs/HYDRA_OMEGA_SPEC.md)).
> **Phase-1 C/AMX research prototypes:** `blocks/`, `engine/`, `harness/`, `docs/` (archived below).

---

## Flagship Highlights (`omega/` — Single Apple M5 Max, 16 MB L2, 64 GB UMA)

### 1. **«Горыныч 35B-A3B»** & **«Горыныч-0.65B»** — Honest `1,000,000`-Token (`1M`) Real Russian Wikipedia NIAH

Surgical 1-to-1 Metal transplants (`Qwen4-35B-A3B-4bit` `2,221/2,221` keys & `Qwen3.5-0.8B` RU+EN+Code pruned) powered by our custom Metal `wy_chunk_scan_fast` / `single_step_delta_fast` + **`PagedINT8BSACache`** + **`NoPE Mean-Key Flash-BSA`** (`Top-32×32 + W=1024` = **`0.2%` of `1M`!**) + Clean `Partial-RoPE YaRN` (`mscale=1.0`), tested on **100% unique real Russian Wikipedia articles** (needle planted at `10%` depth — **`900,000` tokens back!**):

| Model (Apple M5 Max `64 GB`) | Context `L` | Distance | `O(L)` Prefill | **Decode Speed** | Cache RAM (Peak UMA) | Needle **`749281`** |
|---|---:|---:|---|---:|---:|---|
| **«Горыныч-0.65B»** (`BF16`, `PLE + Padé MoE`) | **`400,000`** | `360,000` | `15,555 tok/s` (`25.7s`) | **`169.9 tok/s`** | `2.36 GB` (`5.10 GB`) | 🏆 **`HIT`** |
| **«Горыныч-0.65B»** (`BF16`, YaRN `4×`) | **`1,000,000`** | **`900,000`** | **`15,702 tok/s`** (`63.7s`) | **`160.8 tok/s`** | **`5.87 GB`** (`8.62 GB`) | 🏆 **`HIT`** |
| **«Горыныч 35B-A3B»** (`4-bit`, `3B` active) | **`400,000`** | `360,000` | `2,978 tok/s` (`2.2m`) | **`58.1 tok/s`** | `3.96 GB` (`35.66 GB`) | 🏆 **`HIT`** |
| **«Горыныч 35B-A3B»** (`4-bit`, YaRN `4×`) | **`1,000,000`** | **`900,000`** | **`3,148 tok/s`** (`5.3m`) | **`55.5 tok/s`** (`90%`!) | **`9.82 GB`** (`41.51 GB`) | 🏆 **`HIT`** |

- **«Горыныч 35B-A3B v4.5» (Deep Joint + `Anchor KL` + 12 Metal Kernels, `29.23 GB` UMA, `59.2–61.4 tok/s` base decode):**
  - **Architecture:** `10,240×` Per-Expert `Padé(3,2)-SwiGLU` (Kernel #11) + `4× Butterfly-2 Padé MoE` + `30× Residual DeltaProduct-2` (Kernel #10, `0` extra `S` RAM) + 1-Layer Attention `EAGLE-3` (`65.2 tok/s` on `RU-Code`) + Kernel #12 `single_step_givens_delta_fast` (for from-scratch `SO(d)` models);
  - **Zero-Shot IQ (`400 Qs`) & State Tracking (`40×`) vs Stock `Qwen4-35B-4bit`:** **`ARC-Challenge 55.0% → 60.0%` (`+5.0%`!)**, **`PIQA 84.0% → 87.0%` (`+3.0%`)**, **`HellaSwag 60.0% → 66.0%` (`+6.0%`)**, **`AVG-4 IQ 71.00% → 74.25%` (`+3.25%`!)**, **`StateTrack 65.0% → 80.0%` (`+15.0%`!, `nll 0.560 → 0.212`, `-62.1%` NLL)**;
  - **Held-Out Val PPL:** RU **`10.79 → 6.83` (`-36.7%`)**, EN **`13.20 → 9.72` (`-26.3%`)**, Code **`3.71 → 2.53` (`-31.8%`)**;
  - **Live `TTT-Padé` (`0.71–1.38s`):** `-52.5%` unseen RU spec PPL with `0.0000` snapshot rollback; **`128K` RU Wiki NIAH `HIT` (`34.13 GB` peak)**; verified live FastAPI OpenAI-compatible server (`serve_gorynych_35b.py`).
- **`EAGLE/MTP-2` Speculative Decoding on Stock «Горыныч 35B-A3B» (`+0 B` KV):** **`70.0–71.2 tok/s`** (`1.17–1.20×` speedup) via `O(1)` Zero-Recompute rollback across all 40 layers.

### 2. From-Scratch Post-Transformer Scaling (`45M–128M`, FineWeb-Edu & `enwik8`)

- **`Горыныч v2 + MTP-2` (`45.3M` active + `33.5M` `PLE`, `16.4M` FineWeb-Edu tok):** new all-time records at `1K` (`ppl 71.83`), `4K` (`73.17`), `8K` (`65.08`), `ARC-Easy 38.5%`, plus **`902.9 tok/s` (`1.48×` 100% bit-exact Speculative Decoding)**; **`DeltaProduct-2`** (`n_householder=2`) gives **`3×` stronger `8K` NIAH (`+0.900 / 66.7%`)**; **Fine-Grained Sparse `Padé-SwiGLU MoE`** (`1,300×` faster Bucketed NAX GEMM + Batched 3D Muon) sweeps standard `SwiGLU MoE` **`5/5`** on zero-shot IQ (`ARC-C 25.5%`).
- **Showdowns 22–24 — «Горыныч v5» (Trig-Free Cayley $SO(2)$ + Nonlinear `Titans-MLP` Fast-Weight Memory):**
  - **Cayley / Weierstrass Rational $SO(2)$ (`single_step_givens_cayley_fast`, `1.288×` faster Metal kernel `#12`, `0` trig, exact `Isometry = 1.91e-06`):** sweeps Trig `5/5` on `S_4` (`3L, 524K`, 0 Attn, trained on `L=32`) — **`Hybrid-1L Cayley` hits `100.0%` (`100.0%` tail) at `8×` (`L=256`) and `97.3%` (`90.3%` tail) at `16×` (`L=512`)** vs `DeltaProduct-2` (`48.8% / 8.8%` @ `8×`, `26.2% / 4.0%` @ `16×`)!
  - **`Горыныч v5 Hybrid` (`45.35M`, `4× DeltaNet DK=128 + 2× Givens [L1,L5] + 2× BSA`, `-17%` `S` RAM):** sets all-time 45M records on **`HellaSwag 34.0%`**, **`ARC-Challenge 26.0%`**, **`NIAH 2K +7.29 (86.7%)`** and **`NIAH 8K +0.813 (66.7%, 2.7× vs v2)`** at `44.7k/494 tok/s`.
  - **Nonlinear 2-Layer `Titans-MLP + Surprise Momentum` (13th Metal Kernel `titans_chunk_scan_fast` — `3.29×` faster Fwd+VJP, `30/30` invariants):** shatters the linear-rank ceiling on **Overloaded MQAR** (`96–128` KV pairs > `DK=32/64`, 0 Attn) — **`88.4%` @ `96` pairs / `76.6%` @ `128` pairs** (`2.24×` higher than `DeltaNet-2x` with `8%` fewer params, running faster than `DeltaNet-2x` at `32.5s` vs `33.0s`!); **`Горыныч v5 Trinity`** (`44.89M`: `DeltaNet + Cayley-K12b + Titans-K13 + BSA`) runs at **`45.6k` train / `549.6 tok/s` decode**, ties **`HellaSwag 34.0%`**, hits **`NIAH 512 +9.76 (93.3%)`** and beats `v2` & `Hybrid` on `8K` (`65.69`) / `NIAH 4K @ 10%` (`+1.12`).
- **`HYDRA-Ω v6 128M` (`128M` FineWeb-Edu tok in `95m`, `8.83 MB` O(1) RAM, `386–390 tok/s` decode):** **`34.4%` HellaSwag**, **`39.6%` ARC-Easy**, **`25.0%` ARC-Challenge**, **`59.0%` PIQA** (`8K` zero-shot `ppl 32.39` vs `35.24` at `1K`).
- **Showdown 26 — 2026 Frontier Arena: `Горыныч v6 + mHC` (14th Metal Kernel `sinkhorn_knopp_4x4`, `VJP_err=5.07e-7`, `4.1×` decode speedup `83 → 344 tok/s`) vs `DeepSeek-V4-Mini` (`MLA + mHC + Engram`, `49.0M`):** with **`7–8%` FEWER active params (`45.1–45.6M`)**, **`Горыныч v6 Hybrid + mHC`** crushes `DeepSeek-V4-Mini` by **`-6.49 ppl` @ `1K` (`72.63` vs `79.12`)**, **`4.65×` @ `8K` (all-time record `64.57` vs `300.04`)**, **`100%` vs `86.7%` NIAH 512**, **`+2.5%` ARC-C**, and **`100.0% / 93.4%` vs `5.1% / 4.8%` on `S_4` `8× / 16×`**; **`Горыныч v6 Trinity + mHC`** drops `-2.22 ppl` (`74.90 → 72.68`), sets all-time 45M records on **`LAMBADA` (`6.5%, ppl 1414.9`)** and **`NIAH 512 / 1024` (`100% / 93.3%`)**!
- **Showdowns 27–28 — Honest Falsifications (`35/35` GPU invariants):** **Thinking Machines `Stiefel Manifold Muon`** (`W ∈ s_0·Stiefel`) hurts LM (`99.33` vs `72.68 ppl`, `-9%` slower) because flat singular values block spectrum learning (standard `MuonAdamW` stays champion); **BPE `H-Net` Dynamic `~2×` Chunking** (`10L = 2E + 6C@0.5T + 2D`, `44.98M`) accelerates train `+20%` (`45.2k tok/s`) & 0-FLOP-skip decode `+37%` (`471.0 tok/s`, `3.98×` vs `DeepSeek-V4-Mini`), but loses `+16.12 ppl` (`88.75` vs `72.63`) & collapses `NIAH` (`73%/7%`) on already-compressed BPE tokens.
- **Showdown 29 — Raw UTF-8 Byte-Level Arena (`enwik8`, `V=256`, ZERO Tokenizer, `32.8 MB`, `23.2M` active, `36/36` GPU invariants):** **`Горыныч v6 Hybrid + mHC Byte`** crushes `DeepSeek-V4-Mini Byte` (`8L MLA`) by **`-0.0937 bpb` @ `2K` (`1.3941` vs `1.4878`)** (beating `DeepSeek-V4`'s final BPB with `25%` fewer bytes & `14%` less wall-clock time!), improves monotonically to **`1.3753 bpb` @ `16K` (`8×`, vs `DeepSeek-V4` collapse `2.9901` = `3.06×` lower byte-ppl!)**, and doubles **`Byte-NIAH 2K` (`88.9%` vs `44.4%`)**; **Byte `H-Net` (`14L`, `R=4.0`, exact `O(log M)` parallel EMA)** learns organic EN (`4.00×`) & zero-shot RU (`4.31×`) morpheme chunks and hits **`57.9 kB/s` train / `511.6 B/s` decode (`3.40×` faster via `76.6%` 0-FLOP Core skip)** with `1.5855 bpb @ 16K`, while flat $O(T)$ `Горыныч v6 Byte` still wins BPB (`1.3941` vs `1.5966`) & Byte-NIAH (`88.9%` vs `11.1%`).
- **Showdown 30 — «Горыныч v6.5» (`ResFormer Value-Residual` + `x0_residual` + Joint `MTP-2`, `37/37` GPU invariants):** adding just **51 extra floats** (`VRes + x0_residual`, where `L5 Titans` learns `λ=0.586` & `L3/L7 BSA` learn `0.523/0.451`) smashes all-time records to **`Val@1K = 71.52`, `Val@8K = 62.87`, `LAMBADA = 6.5% (1147.1)`, `NIAH 512 = +10.73`**; stacking **Joint `MTP-2`** shatters the **sub-70 `Val@1K` barrier (`69.64`, `-9.48 ppl` vs `DeepSeek-V4-Mini 79.12`)**, **`Val@8K = 61.76` (`4.86×` better!)**, and **`NIAH 8K = +1.543 (66.7%)`**!
- **Showdown 31 — «Горыныч v7» (`Allen-Zhu Canon-AC` + `Sparse Padé-MoE` scaling law, `38/38` GPU invariants):** adding just **`+0.02M` (`Canon-AC`, `k=4` causal residual depthwise conv before `BSA` & `FFN/MoE`)** slashes another `-2.48 ppl` WITHOUT MTP to **`Val@1K = 69.04` (`-10.08 ppl` vs `DeepSeek-V4-Mini 79.12`, beating it at step 1500 in `396s` vs `430s`!)**, **`Val@4K = 68.89`**, **`Val@8K = 61.32` (`4.89×` better!)**, **`HellaSwag = 34.5%`**, and **`LAMBADA = 1114.2`**; adding `MTP-2` (`31C`) hits **`Val@2K = 72.77`** and **`390.5 tok/s` (`1.42×`, `acc=2.69/3`, `exact=True` — `3.30×` faster than `DeepSeek-V4-Mini`!)**, while `90M-A45M Sparse Padé-MoE` (`31B`, `ARC-E 38.5% / PIQA 53.0%`) confirms `Butterfly-2 Padé MoE + SharedDenseFFN` wins at `<200M` token budgets.
- **Showdown 32 — `Inkling 2 Mini` Meets «Горыныч v7» (`Block AttnRes` + Zero-Init Cross-Pass Looped Core, `39/39` GPU invariants):** on flat 8L (`32A`), `4-stream mHC` already subsumes `AttnRes`/`x0`, setting **`Val@1K = 69.00`** & all-time **`LAMBADA = 1038.7`** (`2.11×` lower ppl than `DeepSeek-V4-Mini`) at `32.6k tok/s`; in **Inkling-Looped `2P + 2×4C + 2D = 12L` (`32B`, `45.39M`)**, `AttnRes` wakes up (`g = -0.34..-0.19`) and `InklingGate` opens (`0.083`), setting all-time project records on **`Val@1K = 68.60` (`-10.52 ppl` vs `DeepSeek-V4-Mini`)**, **`Val@8K = 61.04` (`4.92×`!)**, **`HellaSwag = 35.5%`** (`+4.4%` above `GPT-2 124M`), and **`NIAH 512 = +11.21`** with `O(1)` looped state (trade-off: `1.56×` slower train `20.9k` vs flat `32.6k`).

### Quickstart (`omega/`)

```bash
cd omega
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx numpy tiktoken tokenizers pyarrow requests

# 1. Verify all 39 mathematical, Metal VJP, INT8 Flash-BSA, Sparse Padé-MoE, DP-2, Cayley SO(d), Titans K13, Sinkhorn mHC K14, Stiefel Muon, Byte H-Net EMA, VRes+x0, Canon-AC, Inkling AttnRes/Loop & DeepSeek-V4-Mini invariants
.venv/bin/python tests/test_invariants.py

# 2. Run «Горыныч 35B-A3B v4» interactive chat, OpenAI-compatible API server, or 1M RU Wiki NIAH
.venv/bin/python run_gorynych_35b.py --v4 --chat
.venv/bin/python serve_gorynych_35b.py --v4 --port 8000
.venv/bin/python run_gorynych_35b.py --v4 --niah-lens 131072
.venv/bin/python run_gorynych_35b.py --niah-lens 1000000 --yarn-factor 4.0 --skip-demos

# 3. Train & evaluate from-scratch 128M HYDRA-Ω / Горыныч on FineWeb-Edu
.venv/bin/python fetch_iq_data.py --shards 2
.venv/bin/python train_125m.py --tokens-m 50.0 --batch 8 --seq-len 1024
.venv/bin/python eval_iq.py checkpoints/fineweb_edu/hydra_v6_128m.safetensors --limit 800 --niah
.venv/bin/python generate.py checkpoints/fineweb_edu/hydra_v6_128m.safetensors --prompt "Black holes are" --tokens 128
```

Full GPU benchmark tables (`Showdowns 1–32`) live in [`omega/README.md`](omega/README.md).

---

## Phase-1 Archive: Pure-C / AMX `HYDRA-UMA v2` (`blocks/`, `engine/`, `harness/`)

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

| Model | Val Loss | Train Loss | Perplexity | Δ Perplexity | Decode (`batch=1`, CPU) | Train Time | State / Layer | Params / Layer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_transformer` (MHA + KV-cache + Dense MLP) | 2.1368 | 1.8176 | 8.47 | — | 10.49 µs (47.7k tok/s) | 8.82 s | 64.0 KB ($O(T)$) | 41,088 |
| **`hydra_uma_v2` 🏆 (Normalized GLA + DilConv + Split MoE)** | **1.5339** | 0.9482 | **4.64** | **-45.3%** | **7.40 µs (67.6k tok/s)** | **7.11 s** | 12.5 KB ($O(1)$) | 99,908 |
| `hydra_uma_v3` (Gated Delta-Rule + Data-Dependent $\alpha_t,\beta_t$) | 1.5649 | **0.8688** | 4.78 | -43.6% | 7.63 µs (65.5k tok/s) | 7.33 s | **12.25 KB ($O(1)$)** | 100,440 |

All 5 verification gates passed for both v2 and v3 (`causality_err = 0.0`, `Prefill == Decode = 0.0`, `grad_p_err <= 0.0018`).
*(Note: `v3`'s Gated Delta-Rule achieves the lowest `train_loss` `0.8688` due to higher expressive capacity, while `v2`'s smooth Normalized GLA wins generalization on the 242 KB corpus.)*

### 2. Multi-Hop Latent Reasoning & State Overwrite (No Chain-of-Thought, Ouro Deep Supervision)

| Model | Loops `K` | Multi-Hop Pointer Chasing (`ans_acc` / `acc_by_loop`) | Variable Overwrite 1500 steps (`ans_acc` / `val_loss`) |
|---|---:|---|---|
| `baseline_transformer` | 2 | 14.4% (`[15.1 → 14.4]`, 64/443) | 8.1% (`1.0995`) |
| **`hydra_uma_v2` 🏆** | **2** | **67.5%** (`[66.4 → 67.5]`, **299/443**) | **19.5%** (**`1.0768`** — first to break random 10%!) |
| `hydra_uma_v3` | 2 | 53.0% (`[55.1 → 53.0]`, 235/443) | 10.1% (`1.0951`) |
| `hydra_uma_v3` | 4 | 38.6% (`[35.2 → 39.1 → 39.7 → 38.6]`) | — |

### 3. Real Apple M5 Max Zero-Copy `CPU L2 || GPU Metal` Overlap (`MTLResourceStorageModeShared`)

| Layer Scale | Isolated CPU L2 Branch | Isolated Metal GPU Branch | Sequential CPU→GPU | **Parallel Zero-Copy `CPU L2 \|\| GPU`** | Overlap Efficiency |
|---|---:|---:|---:|---:|---:|
| **1B–3B class** (`D=1024`, 4.2 MB L2 MoE + 16.8 MB GPU FFN) | 40.3 µs | 198.6 µs | 237.9 µs | **192.8 µs** | **100.0%** |
| **7B–8B class** (`D=2048`, 12.6 MB L2 MoE + 67.1 MB GPU FFN) | 98.2 µs | 311.6 µs | 398.0 µs | **313.1 µs** (**2.33×** vs CPU, **1.27×** vs Seq) | **98.5%** |

Numerical parity between Pure CPU and Parallel Zero-Copy `CPU L2 || GPU Metal`: **`max_diff = 1.49e-07`**.

### 4. Tier-1 Scaled Engine (`engine/` — 4.42M Params, Apple AMX `cblas_sgemm` + INT8 L2 Micro-Experts)

Full multi-layer HYDRA-UMA v2 language model (`L=4, D=256, H=8, HD=32, E=16/Top-2, EH=64, GPU_H=512, T=256`) trained in pure C using Apple `Accelerate` (AMX) + GCD multi-threading and decoded with ARM64 NEON INT8 per-row quantized CPU L2 micro-experts:

| Metric | Measured Result (Apple M5 Max) |
|---|---|
| **Parameters / Checkpoint** | `4,416,800` (`4.42M`) / `16.85 MB` FP32 `.hydra` |
| **Verification Gates (all 4 layers)** | `Causality = 0.00e+00`, `Prefill == Decode = 2.42e-08`, `GradCheck (18 probes) = 0.0139` |
| **O(1) Decode State (0 bytes KV-cache)** | **`264.0 KB`** total across all 4 layers (constant at any context length) |
| **Chunkwise-AMX + Grouped-MoE Training (`batch=6`)** | **`53,569 tok/s`** (`2.18×` faster than scalar GLA/MoE; **`1.29×` faster than AMX Llama-3!**) |
| **Validation Loss (511 KB Rust + C corpus)** | `5.5572` → **`1.0889`** (**`ppl = 2.97`**, `1.57 bits/byte`) |
| **CPU L2 Micro-Expert Footprint** | `8.00 MB` (FP32) → **`2.08 MB` (INT8, `3.85×` compression)** |
| **O(1) Decode Latency (single P-core)** | FP32: `183.8 µs/tok` (`5,441 tok/s`) → **INT8: `154.7 µs/tok` (`6,463 tok/s`, `1.19×`)** |
| **FP32 vs INT8 Autoregressive Parity** | `mean_logit_diff = 0.0040`, **`top-1 agreement = 256/256 (100.0%)`** |

### 5. 4.4M Head-to-Head Scaling Showdown: `HYDRA-UMA v2` vs Modern `Llama-3 Style Transformer`

Strict apples-to-apples comparison on Apple M5 Max AMX (`engine/showdown_4m.c`): **identical parameter count (`4.42M` vs `4.43M`)**, identical training batches in identical order, identical AdamW/LR/grad-clip, and both passing all mathematical verification gates (`Causality = 0.0`, `Prefill == Decode <= 3e-8`, `GradCheck <= 0.018`).

- **Baseline (`llama_model.c`):** Modern Llama-3 architecture — Pre-RMSNorm + **RoPE** ($\theta=10000$) + 8-Head Causal MHA + **SwiGLU(1056)** (`4.43M` dense, **100% active** params/token).
- **Challenger (`hydra_model.c`):** **HYDRA-UMA v2** — DilConv + **Chunkwise-AMX (`C=32`) 8-Head Normalized GLA** + Post-Mixer **Grouped-AMX CPU L2 Top-2/16 MoE || Shared SiLU FFN** (`4.42M` total, **~2.67M active** params/token — 40% fewer active FLOPs/token!).

| Benchmark (Byte-Level, `T=256`, `batch=6`) | Llama-3 Transformer (`4.43M` dense) | **HYDRA-UMA v2 (`4.42M` / `2.67M` active)** | Δ Quality (Matched Tokens) | Training Speed & Time-to-Quality |
|---|---|---|---|---|
| **`enwik8` (100 MB Wikipedia, 14.3 MB unseen val, 1.54M tok)** | `1.9797` (`2.856 bpb`, `ppl 7.24`) · `41.4k tok/s` (`37.1s`) | **`1.7286` (`2.494 bpb`, `ppl 5.63`) · `53.6k tok/s` (`28.7s`)** | **`-0.362 bpb` (`-22.2%` ppl)** | **`1.29×` faster steps · `3.3×` faster wall-clock** to Llama's final loss (`11.4s` vs `37.1s`) |
| **Rust + C Systems Code (`0.92M` tok, unseen held-out files)** | `1.5455` (`2.230 bpb`, `ppl 4.69`) · `41.4k tok/s` (`22.3s`) | **`1.1959` (`1.725 bpb`, `ppl 3.31`)** | **`-0.504 bpb` (`-29.5%` ppl)** | Beats Llama's `22.3s` loss by step 250 |

**$O(1)$ vs $O(T)$ Single-Core CPU Autoregressive Decode Scaling (`4.4M` Params):**

| Context Length | Llama-3 Transformer (KV-cache) | HYDRA-UMA v2 (FP32) | **HYDRA-UMA v2 (INT8 L2 Experts)** | Speedup & State Savings |
|---|---:|---:|---:|---|
| **`T = 256`** | 296.8 µs (`3,369 tok/s`) · `2.0 MB` KV | 191.7 µs (`5,215 tok/s`) · `264 KB` | **156.6 µs (`6,385 tok/s`) · `264 KB`** | **`1.90×` faster · `7.8×` less state** |
| **`T = 1024`** | 465.3 µs (`2,149 tok/s`) · `8.0 MB` KV | 188.8 µs (`5,296 tok/s`) · `264 KB` | **155.0 µs (`6,450 tok/s`) · `264 KB`** | **`3.00×` faster · `31×` less state** |
| **`T = 2048`** | 707.1 µs (`1,414 tok/s`) · `16.0 MB` KV | 188.7 µs (`5,299 tok/s`) · `264 KB` | **154.3 µs (`6,480 tok/s`) · `264 KB`** | **`4.58×` faster · `62×` less state** |

*Clean sweep:* With Chunkwise-AMX GLA (`C=32`, reducing `S_hist` by `32×`) + Grouped-AMX Top-2 MoE, HYDRA-UMA v2 wins **every single axis** on byte-level modeling: validation perplexity (`-22.2%` to `-29.5%`), training throughput (`1.29×` faster), wall-clock time-to-quality (`3.3×` faster), autoregressive decode speed (`1.90×`–`4.58×` faster), and state memory (`7.8×`–`62×` smaller). Testing BPE-level scaling at 30M–150M+ remains an open future milestone.

### 6. Inkling 2 Mini–Style Looped HYDRA-UMA v2 (`Prelude → Core × K → Coda` + Cross-Pass Gating)

Inspired by Thinking Machines Lab's **Inkling 2 Mini** (weight-shared looped middle block with learned Cross-Pass Prelude Injection), we added native looping support (`hydra_looped_config`) directly into `engine/` — eliminating Inkling 2 Mini's per-pass KV-cache explosion because every loop pass keeps only a constant **`66 KB` $O(1)$ state**.

4-way controlled showdown on **100 MB `enwik8`** (`1,000` steps = `1.54M` tokens, identical batches, all 4 models verified `Causality=0.0`, `Prefill==Decode <= 3e-8`, `GradCheck <= 0.021`):

| Architecture | Physical Params | Effective Layers | Unseen Val (`enwik8`) | BPB / PPL | Train Speed | Decode `T=2048` (INT8) | State @ `T=2048` |
|---|---:|---:|---:|---|---:|---:|---:|
| `Llama-3 Transformer` (RoPE+SwiGLU) | 4.43M | 4 | 1.9797 | `2.856` / `7.24` | 41.7k tok/s | 1,184 tok/s | 16.0 MB KV |
| **`HYDRA-UMA v2` (4L std)** 🏆 | 4.42M | 4 | **1.7286** | **`2.494` / `5.63`** | 53.0k tok/s | **6,271 tok/s** | **264 KB ($O(1)$)** |
| **`HYDRA-Looped-2.3M` (`2L×2`)** | **2.31M (-48%)** | 4 | **1.7740** | **`2.559` / `5.89`** | **56.8k tok/s** | **6,171 tok/s** | **264 KB ($O(1)$)** |
| `HYDRA-Inkling-4.4M` (`1+2×3+1`) | 4.42M | 8 | 1.7903 | `2.583` / `5.99` | 29.4k tok/s | 3,171 tok/s | 528 KB ($O(1)$) |

*Key empirical findings:*
1. **Weight-compression thesis confirmed:** `HYDRA-Looped-2.3M` uses **48% fewer physical parameters** (`2.31M` vs `4.43M`, only `1.04 MB` INT8 L2 expert bank), yet still beats `4.43M` dense Llama-3 by **`-18.6%` perplexity**, trains **`1.36×` faster (`56.8k tok/s`)**, and decodes **`5.2×` faster** at `T=2048` with `62×` less state RAM.
2. **Honest trade-off on deep `3×` looping (`1+2×3+1 → 8 eff`):** Without Ouro Deep Supervision or multi-hop reasoning tasks, 3× shared looping converges slower on pure next-byte LM (`1.7903` vs `1.7286` for 4 unique layers at 1k steps) — matching the known literature trade-off where deep looping shines on multi-step reasoning and weight-constrained deployment rather than short-budget pure LM.

### 7. HYDRA-UMA Hybrid 3:1 (`3× HYDRA v2 + 1× Global RoPE Attention`) + Group-32 INT4 L2 Experts

Combining **Inkling 2's sparse Global Attention ratio** and **mixed 4-bit/8-bit quantization (`NVFP4 + MXFP8`)** with HYDRA-UMA's Split-Cache `CPU L2 || GPU` backbone (`--hybrid` in `showdown-4m`, `--attn-every 4` in `hydra-train`, `--int4` / `--mixed` in `hydra-gen`):

- **Verification (`L=4, attn_every=4`, `4.42M`):** `Causality = 0.00e+00`, `Prefill == Decode = 1.68e-08`, `GradCheck (19 probes) = 0.0126`.
- **`enwik8` (`1.54M` tokens):** `val = 1.7534` (`2.530 bpb`, `ppl 5.77` — **`-20.2%` ppl** vs Llama-3 `1.9797`), training at **`51.0k tok/s`** (`1.23×` faster than Llama-3).
- **Decode @ `T=2048`:** **`3,727 tok/s`** (**`2.7×–3.0×` faster** than Llama-3's `1,246–1,385 tok/s`) with **`4×` smaller KV-cache** (`4.2 MB` total state vs `16.0 MB`).

**CPU L2 Micro-Expert Quantization Modes (`dot_i8_f32_neon` & Group-32 `dot_i4_f32_neon`, trained 4.42M weights):**

| Quantization Mode | CPU L2 Expert Bank (Compression) | Decode Speed (`T=256`, 1 P-core) | Mean Logit Diff (`enwik8` / `MQAR`) | Top-1 Parity (`enwik8` / `MQAR`) |
|---|---:|---:|---:|---:|
| `FP32` (reference) | `8.00 MB` (`1.00×`) | `4,834–5,136 tok/s` | `0.0000` / `0.0000` | `100.0%` / `100.0%` |
| **`INT8` per-row** | `2.08 MB` (`3.85×`) | **`5,779–6,205 tok/s`** | `0.0029` / `0.0005` | **`100.0%` / `100.0%`** |
| **`INT4+INT8 Mixed`** *(INT4 body + INT8 final layer)* | **`1.36 MB` (`5.87×`)** | `5,709–6,054 tok/s` | `0.0407` / **`0.0054`** | `96.1%` / **`98.4%`** |
| **`INT4` Group-32 Pure** *(`_Float16` scales)* | **`1.12 MB` (`7.11×`)** | `5,711–6,101 tok/s` | `0.0410` / `0.0095` | `96.1%` / `97.3%` |

*(At `7.11×` Group-32 INT4 compression, a 16 MB Apple M5 Max L2 cache holds ~28M parameters of CPU micro-experts 100% resident with zero Unified RAM traffic.)*

### 8. Kolmogorov-Arnold CPU L2 Micro-Experts (`GR-KAN` Padé vs `ChebyKAN` deg-3 vs `ReLU²`)

We also tested hardware-friendly **Kolmogorov-Arnold Networks (KAN)** directly inside our CPU L2-resident micro-experts (`--kan` in `showdown-4m`), keeping **100% AMX `cblas_sgemm` utilization** and full `INT8/INT4` L2 compatibility at a strictly matched **4.42M parameter budget**:

- **`HYDRA-GR-KAN` (Group-Rational KAN / KAT):** 4 learnable smooth Padé rational curves per expert (`+1,536` params total = 6 KB, fits in L1).
- **`HYDRA-ChebyKAN` (deg-3 Edge-Wise KAN):** `[T₁(u), T₂(u), T₃(u)]` orthogonal Chebyshev basis (`u = softsign(xm)`) into AMX `ew1` (`EH=32`, bit-exact `4,416,800` params).

All KAN variants passed `Causality = 0.0`, `Prefill == Decode <= 2.0e-8`, and `GradCheck (20 probes incl. Padé coefficients) <= 0.031`:

| CPU L2 Expert Design (`4.42M` matched) | `enwik8` (1.54M tok) | **Rust + C Code** (0.92M tok) | AMX Train Speed | INT8 Decode (`T=256`) |
|---|---:|---:|---:|---:|
| **`HYDRA-UMA v2` (`ReLU²`)** | **`1.7286`** (`2.494 bpb`, `ppl 5.63`) 🏆 | `1.1902` (`1.717 bpb`, `ppl 3.29`) | **`53.4k tok/s`** | **`6,345 tok/s`** (`2.08 MB`) |
| **`HYDRA-GR-KAN` (Padé MoE)** | `1.7444` (`2.517 bpb`, `ppl 5.72`) | **`1.1812`** (`1.704 bpb`, **`ppl 3.26`**, `-0.9%`) 🏆 | `52.5k tok/s` | **`6,336 tok/s`** (`2.08 MB`) |
| `HYDRA-ChebyKAN` (deg-3 Edge-Wise) | `1.7727` (`2.558 bpb`, `ppl 5.89`) | `1.2075` (`1.742 bpb`, `ppl 3.35`) | `52.2k tok/s` | `6,137 tok/s` (`2.07 MB`) |

*Takeaway:* `GR-KAN` (Padé) sets a **new best validation score on structured Rust+C systems code (`1.1812`)** at virtually zero runtime cost (`157.8 µs` vs `157.6 µs/tok` INT8 decode), while `ReLU²` remains slightly faster to converge on noisy `enwik8` text; true edge-wise `ChebyKAN` achieves full AMX/NEON speed (`52.2k tok/s`, still beating Llama-3 by `-18.6%` to `-28.6%`), though halving hidden width (`EH=64→32`) at equal params slightly trails `ReLU²` and `GR-KAN`.

### 9. Muon + AdamW Hybrid Optimizer (5-Step AMX Newton–Schulz) & GR-KAN Synergy

Following Thinking Machines' **Inkling** and Moonshot's **Kimi K2**, we implemented **Muon** (Nesterov momentum $\beta=0.95$ + 5-step quintic Newton–Schulz polar orthogonalization via Apple AMX `cblas_sgemm`, parallelized across layers, with Kimi K2 RMS-matching scale $0.2\sqrt{\max(R,C)}$) on all internal 2D weight matrices (`Wq/Wk/Wv/Wo`, `gw1/gw2`, and every micro-expert `ew1/ew2`), keeping embeddings, head, router, and 1D/Padé parameters on `AdamW` (`--muon` in `showdown-4m`):

| Model + Optimizer (`4.42M` matched) | `enwik8` (100 MB, 1.54M tok) | **Rust + C Code** (0.92M tok) | Train Speed | Wall-Clock to AdamW Final Loss |
|---|---:|---:|---:|---|
| `Llama-3 Transformer` (`AdamW`, 4.43M dense) | `1.9797` (`2.856 bpb`, `ppl 7.24`) | `1.5455` (`2.230 bpb`, `ppl 4.69`) | `41.4k tok/s` | — |
| `HYDRA-UMA v2` (`ReLU²`, `AdamW`) | `1.7286` (`2.494 bpb`, `ppl 5.63`) | `1.1902` (`1.717 bpb`, `ppl 3.29`) | `52.8k tok/s` | `29.1s` (`enwik8`) / `17.3s` (code) |
| `HYDRA-UMA v2` (`ReLU²`, **`Muon+AdamW`**) | `1.5765` (`2.274 bpb`, `ppl 4.84`, **`-14.1%`**) | `1.0306` (`1.487 bpb`, `ppl 2.80`, **`-14.8%`**) | `35.2k tok/s` | `23.5s` (`enwik8`) / `15.1s` (code) |
| **`HYDRA-GR-KAN` (`Padé MoE`, `Muon+AdamW`)** 🏆 | **`1.5689` (`2.263 bpb`, `ppl 4.80`, `-14.8%`)** | **`1.0284` (`1.484 bpb`, `ppl 2.80`, `-14.9%`)** | `35.2k tok/s` | **`22.9s` (`enwik8`) / `15.5s` (code)** |

*Standout result:* **Muon + GR-KAN** unlocks a clear synergy — orthogonalizing the 2D expert matrices lets `GR-KAN`'s 64 per-layer Padé curves converge cleanly and beat `ReLU²` on **both** `enwik8` (`1.5689` vs `1.5765`, **`-33.7%` perplexity** vs Llama-3) and Rust+C code (`1.0284` vs `1.0306`, **`-40.3%` perplexity** vs Llama-3), winning both per-token and wall-clock time despite the 5-step Newton–Schulz cost.

### 10. Positive GLA Padé Kernels, Router Interpretability & `6.8 KB` Online Test-Time Training

Building on the spectral analysis in [docs/ISOMETRIC_KAN_NOTE.md](docs/ISOMETRIC_KAN_NOTE.md) (`./build/research-345`):

- **Learnable Positive GLA Padé Kernel ($\phi_h(x) = F_h(x)^2 + 10^{-3}$, `+768 B` total):** Breaks `1.00` nats on Rust+C code for the first time (**`0.9852` / `1.421 bpb` / `ppl 2.68`**, **`-42.9%` ppl** vs Llama-3) and improves `enwik8` (`1.6059 → 1.5829` with Diverse 4-Archetype Padé init) at **higher** speed (`35.8k` vs `35.4k tok/s`). Heads spontaneously sharpen up to **`689×`** ($\phi(+2)/\phi(-2)$ vs `22×` for `ELU+1`).
- **Mechanistic Router Interpretability:** Top-2 router cleanly dispatches syntax to Padé archetypes — **`83.6%`** of whitespace/indentation and **`45.9%`** of operators route to Arch 0 (cubic amplifier), **`49.3%`** of digits route to Arch 3 (soft saturating tanh), and **`36.1%`** of uppercase types route to Arch 1 (`SiLU/ReLU`).
- **Cross-Domain Online TTT (`enwik8 → unseen llama_model.c`, `272–280 ms` on M5 Max):** Adapting **only `6.8 KB` (`0.04%`)** of Padé curves cuts unseen perplexity by **`-26.8%`** (`25.07 → 18.34`); adapting **`107.9 KB` (`0.63%`: Padé + Router + Conv + Norms, `99.37%` frozen)** cuts perplexity by **`-36.4%`** (`25.07 → 15.95`).

### 11. Post-Transformer Experiments A, B, and C (`./build/research-abc`)

Full empirical report & honest failure-mode analysis in [docs/POST_TRANSFORMER_ABC.md](docs/POST_TRANSFORMER_ABC.md):

- **Exp A — Isometric Neural CPU (`1L × K=1..8`):** `Muon` prevents deep weight-tied loop collapse at `K=8` where `AdamW` explodes (`enwik8`: `1.5628` vs AdamW `2.4599` / `RMS 13.63`; pointer chasing: `Loss 1.17` vs AdamW `2.31` / rank `1.0`). Doubling `K=1 → 2` on the same `1.25M` layer cuts `enwik8` ppl by `-6.1%` (`5.06 → 4.75`), saturating past `K=2` on a 1-layer core.
- **Exp B — Free Geometry (`FWHT` Zero-Matrix Orthogonal Experts + `Padé`):** Replacing **`8.00 MB`** of dense MoE matrices with 0-byte Fast Walsh–Hadamard (`FWHT`) + 3 diagonals + Padé (**`198 KB` — `41.4×` smaller experts, `-46%` total weights**) stays within **`+1.5%` ppl** on `enwik8` (`1.5149` vs `1.4991`, faster train & decode) and **beats** `4.42M` dense MoE on `code_corpus.txt` (`1.5685` vs `1.6276`, **`-5.7%` ppl**). Pure zero-dense-FFN (`gpu_h=0`, `1.32M`) runs at **`12.5k tok/s`** FP32 decode (`2.0×` faster).
- **Exp C — Pure $O(1)$ Multi-Scale Sharp Memory (`256 → 8192` Zero-Shot Recall):** Log-spaced half-lives (`2..32K`) + `NoPE` + `Padé` GLA kernels (`264 KB` RAM, zero Softmax/KV-cache) autonomously sharpen slow heads to **`327×–2151×`**, beating `MultiScale + ELU` at `L=8192` (`39.1%` vs `21.9%`, `+17.2 pts`) and matching `16.4 MB` Hybrid `3:1` RoPE Attention (`40.6%`, `50.0%` vs `46.9%` at `L=4096`) at **`63×` less RAM**.

### 12. `HYDRA-Ω` Unified Architecture & Scaling Law (`D = 128 → 256 → 512`)

Unifying all four pillars (`NoPE + Multi-Scale Padé-GLA + Top-2 FWHT-Padé + Muon Isometric Core`, full spec in [docs/HYDRA_OMEGA_SPEC.md](docs/HYDRA_OMEGA_SPEC.md), `./build/hydra-omega`):

- **Unified Showdown (all models trained with `Muon`):** **`HYDRA-Ω-Lite` (`1.38M`, `2L×2`, `3.21×` smaller than `Llama-3 4.43M`)** beats `Llama-3 4.43M (Muon)` on **both** `enwik8 10 MB` (`1.7225` vs `1.7346`) and `big_code_corpus.txt` (`0.8378` vs `0.8531`) with **`248×` less RAM@8K** (`264 KB` vs `64.0 MB`), **`1.49×` faster training**, and **`2.1×` faster decode** (`6.7k` vs `3.2k tok/s`). **`HYDRA-Ω-4L` (`2.57M`, `-42%` weights)** reaches `1.6806` (`enwik8`) and `0.8215` (code — within `+0.0099` nats of `4.42M` dense `HYDRA-GR-KAN`).
- **Scaling Law Falsification (`D = 128 → 256 → 512` on `10 MB enwik8`):** The gap $\mathcal{L}(\text{FWHT+Padé}) - \mathcal{L}(\text{Dense GR-KAN})$ **halved** from `D=128` (`+0.0620`) to `D=256` (`+0.0311`) and **stayed flat at `D=512` (`+0.0346`)** even as expert compression reached **`84.1×`** (`390 KB` vs `32.01 MB`, **`-48%` total weights**: `8.93M` vs `17.22M`) and training speedup widened to **`+17%`** (`13.3k` vs `11.4k tok/s`). `E = 16` saturates Top-2 diversity (`E = 64` adds `±0.002` nats).
- **Test 3 — Pure $O(1)$ Multi-Scale Gated Delta-Rule up to `16K` (`./build/test3-delta`):** Adding L2-normalized keys + data-dependent write gate $\beta_{t,h}$ (`94.7×` binding-vs-distractor selectivity!) to `HYDRA-Ω` (`264 KB` RAM — **`126×` less RAM** than `32.4 MB` Hybrid RoPE @ 16K!) achieves **`85.4%` zero-shot MQAR at `16,384`** (`64×` beyond `T=256` training, vs `14.6%` for RoPE and `10.4%` for Additive ELU), **`91%` key-overwrite / `84%` preservation at `8,192`** (`Delta-Rule + Padé` beating `Delta-Rule + ELU` `78%/75%` by `+13/+9 pts`), AND improves `enwik8 10 MB` (`1.7508 → 1.7348`, within `+0.0185` nats of `4.42M` dense `GR-KAN` at `2.38M` params).
- **`HYDRA-Ω v2` (`2-Stage Butterfly FWHT2 + Multi-Scale Gated Delta-Rule + Padé`, `./build/bench-solr`):** Replacing 1-stage `FWHT` with a **2-stage zero-matrix Butterfly (`FWHT2`)** closes `21%` of the dense gap (outperforming parallel low-rank `SOLR-4/8`), and combining **`Butterfly-2 + Delta-Rule`** **beats `17.22M` `Dense GR-KAN` outright at `D=512`** (**`1.6606` vs `1.6647`**, `ppl 5.26` vs `5.28`) with **`47.6%` fewer total parameters (`9.03M` vs `17.22M`)** and **`50.7×` smaller L2-resident experts (`646 KB` vs `32.01 MB`, zero dense MoE matrices!)**.
- **`HYDRA-Ω v3` (`Householder Orthogonal Group β ∈ (0, 2) + Pos-Padé`, `./build/bench-breakthrough`):** Extending $\beta_t \in (0, 2)$ unlocks negative eigenvalues (Householder reflections generating $O(d)$ via Cartan–Dieudonné) — flipping **Zero-Shot Parity (`L=32..512`, `8.5×` beyond training)** from dead chance (`53.8%` for Additive & $\beta\in(0,1)$) to **`100.0%` (0 errors / 400 trials)** and lifting **`Dyck-2` nested brackets** to **`82.5% / 78.8%` (`L=64 / 256`)**, while simultaneously setting a new `D=256 enwik8` best (`1.7313`), beating `4.42M` dense `GR-KAN` on `Rust+C` at `2.41M` (`0.8111` vs `0.8116`), and beating `17.22M` dense `GR-KAN` at `D=512` (`1.6626` vs `1.6647`, `9.03M` params, `646 KB` experts).
- **Clean Modular Apple MLX GPU Package ([`omega/`](omega/README.md)):** Standalone zero-cruft **`HYDRA-Ω v4 / v5`** implementation with **7 custom fused Apple Metal GPU kernels** (`FWHT`, `TrilInv`, `Butterfly2-Padé`, `WY-Scan`, `Padé+L2`, `DilConv`, `StepDelta`), **data-dependent selective decay $\alpha_{t,h}$**, **weight tying**, **`TTT-Padé`**, **Ouro/Huginn Looped Sandwich + `Loop-Specific Padé`**, and **strict-$O(1)$ `6:2` SWA + `KeyExpand 2×` hybrid** (`2.94–3.69 MB` total RAM at ANY context length). On 8.2M GPT-2 BPE tokens (`D=512, 8L`, ALL `Muon`), **`42.98M HYDRA-Ω (6:2 SWA, W=512)`** crushes `53.0M Llama-3` on EVERY metric simultaneously: **`ppl 34.68` vs `43.19` at `T=512` (`-19.7%`!)**, **`ppl 30.19` vs `122.08` at `8K` (`4.04×` better!)**, **`61.4k tok/s` training (`1.00×` parity)**, and **`876 tok/s` decode at `64K` (`12.5×` faster & `348×` less RAM than `Llama-3`'s `70 tok/s` / `1,024 MB`)**; adding `KeyExpand 2×` (`#1+#3`) further delivers a superlinear **`2.1×` jump** on high-load 32-pair zero-shot `1024`-token associative recall (`31.9%` vs `Llama-3`'s `8.4%`).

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

# Build & self-test both 4.4M AMX engines (HYDRA-UMA v2 + Llama-3 Transformer)
make engine self-test

# Run the 4.4M head-to-head showdown (HYDRA-UMA v2 vs Llama-3 RoPE+SwiGLU) + T=256..2048 decode scaling
./build/showdown-4m data/enwik8 --steps 1000 --batch 6 --lr 3e-3

# Train a 4.42M HYDRA-UMA v2 checkpoint & benchmark FP32 vs INT8 generation
./build/hydra-train data/code_corpus.txt --steps 400 --batch 6 --out models/hydra_v2_4m.hydra
./build/hydra-gen models/hydra_v2_4m.hydra --bench
./build/hydra-gen models/hydra_v2_4m.hydra --int8 --prompt "pub fn verify_" --tokens 256 --temp 0.6
```

## Repository Structure

- [include/hydra_block.h](include/hydra_block.h) — Public C ABI for UMA-native blocks (`forward`, `backward`, `decode_init`, `decode_step`).
- [blocks/hydra_uma_v2.c](blocks/hydra_uma_v2.c) — **HYDRA-UMA v2** (reigning champion: DilConv + Normalized GLA + Post-Mixer Split MoE || Shared FFN).
- [blocks/hydra_uma_v3.c](blocks/hydra_uma_v3.c) — **HYDRA-UMA v3** (Gated Delta-Rule + data-dependent $\alpha_t,\beta_t$ + router bias + exact analytical BPTT).
- [blocks/baseline_transformer.c](blocks/baseline_transformer.c) — Standard Pre-RMSNorm Transformer baseline with KV-cache.
- [engine/hydra_model.h](engine/hydra_model.h), [engine/hydra_model.c](engine/hydra_model.c) — Scaled multi-layer HYDRA-UMA v2 engine with Apple AMX (`cblas_sgemm`), exact BPTT, ARM64 NEON INT8 L2 micro-expert quantizer, `.hydra` checkpoint I/O, and built-in self-tests.
- [engine/llama_model.h](engine/llama_model.h), [engine/llama_model.c](engine/llama_model.c) — Modern Llama-3 style Transformer baseline (Pre-RMSNorm + RoPE + Causal MHA + SwiGLU) on identical Apple AMX/NEON primitives.
- [engine/showdown_4m.c](engine/showdown_4m.c) — Controlled 4.4M apples-to-apples trainer & `T=256..2048` decode scaling benchmark (`build/showdown-4m`).
- [engine/hydra_train.c](engine/hydra_train.c) — Multi-threaded GCD + AMX AdamW trainer (`build/hydra-train`).
- [engine/hydra_gen.c](engine/hydra_gen.c) — $O(1)$ autoregressive text/code generator & FP32 vs INT8 benchmark (`build/hydra-gen`).
- [harness/verify_and_train.c](harness/verify_and_train.c) — 5-gate verifier + AdamW trainer + `batch=1` decode benchmark.
- [harness/looped_reasoning.c](harness/looped_reasoning.c) — Huginn/Ouro looped sandwich (`Prelude -> Core x K -> Coda`) reasoning arena.
- [harness/metal_uma_bench.mm](harness/metal_uma_bench.mm) — Native Apple Metal + ARM64 NEON zero-copy parallel benchmark.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Deep technical specification & design rationale.
