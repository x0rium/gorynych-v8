# Горыныч v6 / HYDRA-Ω (`omega/`) — Apple Silicon MLX + 14 Custom Metal GPU Kernels

Clean, modular Apple Silicon MLX implementation of **«Горыныч v3» (HYDRA-Ω)** and **«Горыныч 35B-A3B v4»**: **11 custom fused Apple Metal GPU kernels**, **Signed Orthogonal Householder Padé-Delta (`DeltaProduct-2`)**, **`1,000,000`-token `PagedINT8BSACache` + `NoPE Mean-Key Flash-BSA`**, **Layer-2 `PLE` N-Gram Memory**, **Zero-Matrix Butterfly-2 Padé MoE** + **Fine-Grained Sparse `Padé-SwiGLU MoE`**, **1-Layer Attention `EAGLE-3 / MTP-2`**, **`MuonAdamW`** (with Batched 3D Muon), and live **`TTT-Padé`**.

Verified end-to-end across **21 controlled GPU Showdowns** on a single Apple M5 Max (`16 MB L2`, `64 GB UMA`): from **`45M–128M`** from-scratch models (`902.9 tok/s` exact MTP-2 decode) to **`Горыныч-0.65B`** (`1,000,000` RU Wiki NIAH `HIT @ 160.8 tok/s`) and **`Горыныч 35B-A3B v4`** (`1,000,000` RU Wiki NIAH **`HIT @ 55.5 tok/s`**, sweeping stock `Qwen4-35B-4bit` **`5/5`** on 400 Zero-Shot IQ + 40 StateTrack tasks: **`AVG-4 IQ +3.25%` [`71.00% → 74.25%`]**, **`StateTrack +12.5%` [`65.0% → 77.5%`]**, `56–59 tok/s` base / `65.2 tok/s` EAGLE-3, and `-52.5%` live `1.38s` `TTT-Padé`).

## Architecture

1. **Windowless $O(1)$ Memory ([`memory.py`](hydra_omega/memory.py), [`kernels.py`](hydra_omega/kernels.py)):** Multi-tap causal `DilConv` (`0,1,2,4,8,16,32`) + **Signed Orthogonal Householder Padé-Delta** (`n_householder=1` or **`DeltaProduct-2`** `n_householder=2` $SO(d)$ rotations, data-dependent $\alpha_{t,h}, \beta_{t,h}$) running on custom Metal **1-launch TrilInv**, **IEEE-FP32 WY-Chunk Scan**, and bit-exact $O(1)$ **StepDelta** kernels.
2. **`1M`-Token `PagedINT8BSACache` & `NoPE Mean-Key Flash-BSA` ([`bsa_kernels.py`](hydra_omega/bsa_kernels.py)):** Two dedicated Apple Metal kernels (`bsa_mean_score_fast` on rotation-invariant `NoPE` dims + zero-copy Split-K `bsa_int8_flash_decode_fast`) + `O(L)` Chunked BSA Prefill + Causal `+1` Neighbor Propagation + clean `Partial-RoPE YaRN` (`mscale=1.0`), attending to `0.2%` of `1,000,000` tokens with `~5.87 GB` (`0.65B`) / `9.82 GB` (`35B-A3B`) KV cache.
3. **Zero-Matrix & Fine-Grained Padé Operator Banks ([`fwht.py`](hydra_omega/fwht.py), [`pade.py`](hydra_omega/pade.py), [`sparse_moe.py`](hydra_omega/sparse_moe.py)):** Single-launch Metal **2-Stage Butterfly FWHT + Padé(3,2) MoE** (0 dense MoE matrices, up to `D=2048`) and dual-path **Fine-Grained Sparse `Padé-SwiGLU MoE`** (Bucketed Batched NAX GEMM for training = `1,300×` faster than `gather_mm` VJP + native `mx.gather_mm` for decode) with DeepSeek-V3 Aux-Loss-Free bias balancing.
4. **Layer-2 `PLE`, `MTP-2` Speculative Decoding & `TTT-Padé` ([`ple.py`](hydra_omega/ple.py), [`mtp.py`](hydra_omega/mtp.py), [`ttt.py`](hydra_omega/ttt.py), [`muon.py`](hydra_omega/muon.py)):** Context-gated multi-hash N-gram lookup (`~0 FLOPs`), stateless `MTP-2` / `EAGLE` heads with `O(1)` Zero-Recompute cache rollback, **Batched 3D `MuonAdamW`** (`BF16 + FP32 master`), and sub-2-second online `TTT-Padé` weight adaptation.
5. **Surgical Metal Transplants ([`gorynych_qwen.py`](hydra_omega/gorynych_qwen.py), [`gorynych_qwen4.py`](hydra_omega/gorynych_qwen4.py)):** Zero-drift 1-to-1 weight loaders bringing `Qwen3.5` (`Горыныч-0.65B`) and `Qwen4-35B-A3B-4bit` (`Горыныч 35B-A3B`, `2,221/2,221` keys, sorted `mx.gather_qmm`, 4-stream `Hyper-Connections`, Layer-2 `PLE`) directly onto our Metal `WY-Scan` + `1M INT8 Flash-BSA` + `EAGLE/MTP-2` + `TTT-Padé` engine.

## Layout

```
omega/
├── hydra_omega/
│   ├── config.py          # OmegaConfig & GorynychConfig (DeltaProduct-2, BSA, PLE, Sparse Padé-MoE, MTP-2)
│   ├── kernels.py         # 10 core Metal kernels (+ #10 single_step_delta2, #11 fused_pade_swiglu, #12 single_step_givens_delta)
│   ├── bsa_kernels.py     # 2 Metal 1M-context kernels (bsa_mean_score_fast, bsa_int8_flash_decode_fast) + PagedINT8BSACache
│   ├── pade.py            # Smooth Padé(3,2) rational curves & Signed Orthogonal key init
│   ├── fwht.py            # Butterfly2PadeMoE (zero-matrix fused Metal kernel, D=64..2048)
│   ├── sparse_moe.py      # FineGrainedSparseMoE (Padé-SwiGLU / SwiGLU; Bucketed NAX GEMM train + gather_mm decode)
│   ├── ple.py             # Layer-2 Context-Gated Multi-Hash Pattern Lookup Embedding (PLE) + O(1) PLECache
│   ├── memory.py          # Causal DilConv + Signed Householder / DeltaProduct-2 / Cayley Givens SO(d) + Pre-RoPE BSA
│   ├── titans_memory.py   # Showdowns 24-25: Nonlinear 2-Layer Titans-MLP Fast-Weight Memory + Surprise Momentum + Meta-Anchor Decay
│   ├── titans_kernels.py  # 13th Custom Metal Kernel: single-launch fused Titans-MLP chunk scan + exact 12-input Metal VJP (3.29x!)
│   ├── mhc.py             # DeepSeek-V4 4-stream Sinkhorn-Knopp mHC + 14th Custom Metal Kernel (sinkhorn4 Fwd+VJP, 4.1x decode!)
│   ├── hnet.py            # Showdown 28: H-Net Dynamic Concept Chunking (100% causal + 0-FLOP Core Skip on T=1 decode)
│   ├── deepseek_v4_baseline.py # 2026 Frontier Baseline: DeepSeek-V4-Mini (MLA + 4-stream mHC + Engram/PLE + SwiGLU)
│   ├── mtp.py             # DeepSeek-V3 / Qwen4 stateless MTPHead (training + Zero-Recompute Speculative Decoding)
│   ├── model.py           # HydraOmega / Gorynych LM + O(1) generate() + 100% exact speculative_generate()
│   ├── gorynych_qwen.py   # Горыныч-0.65B (Qwen3.5 Metal transplant + BPE RU+EN+Code pruning + 1M Flash-BSA + PLE + Padé MoE)
│   ├── gorynych_qwen4.py  # Горыныч 35B-A3B (Qwen4-35B-A3B-4bit Metal transplant + sorted gather_qmm + 1M Flash-BSA + MTP-2 + TTT-Padé)
│   ├── muon.py            # Pure MLX 5-step Newton-Schulz Muon + Batched 3D Muon + AdamW (BF16 + FP32 master)
│   ├── ttt.py             # TTT-Padé online adaptation (6.8 KB - 0.39M params) + snapshot/rollback
│   └── llama_baseline.py  # Clean Llama-3 (RoPE + SwiGLU) MLX reference baseline
├── tests/
│   └── test_invariants.py # 39 GPU invariants (FWHT, v3-v7, BSA, Padé-MoE, DP-2, Cayley SO(d), Titans K13, mHC K14, Stiefel, Byte H-Net EMA, VRes+x0, Canon-AC, Inkling AttnRes/Loop, DeepSeek-V4-Mini)
├── benchmarks/            # Reproducible Showdowns 1-20 (bench_1m_niah, bench_sparse_pade_moe, bench_deltaproduct_mtp, scale, decode, etc.)
├── run_gorynych_35b.py        # CLI for «Горыныч 35B-A3B v4»: --v4 --chat (/ttt & /rollback), 32K..1M RU Wiki NIAH, EAGLE-3/MTP-2
├── serve_gorynych_35b.py      # Thin OpenAI-compatible FastAPI server (/v1/chat/completions SSE + /v1/ttt + /v1/ttt/rollback)
├── train_gorynych_35b_v4.py   # Architectural Upgrade Trainer (Padé-SwiGLU, DeltaProduct-2, Deep Joint, TTT, 1-Layer Attention EAGLE-3)
├── eval_gorynych_35b_v4.py    # Zero-Shot IQ (ARC-E, ARC-C, PIQA, HellaSwag) + State Tracking + ChatML comparison vs stock 35B
├── train_gorynych_35b_mtp.py  # Fast EAGLE/MTP-2 head trainer + SpecDecode benchmark for «Горыныч 35B-A3B»
├── transplant_qwen35.py       # Surgical Qwen3.5 -> Горыныч v2 transplant + BPE-closed RU+EN+Code vocab pruner
├── train_gorynych_ru.py       # FP32 PLE + Butterfly-2 Padé MoE Russian awakening & live TTT-Padé for Горыныч-0.65B
├── train.py               # General byte or GPT-2/cl100k BPE GPU trainer (BF16 + @mx.compile)
├── train_125m.py          # Flagship resumable 128M multi-shard FineWeb-Edu trainer + live IQ milestones
├── fetch_iq_data.py       # Downloads standard IQ eval parquets + multi-shard FineWeb-Edu (~55M tok/shard)
├── eval_iq.py             # Standard lm-eval acc_norm zero-shot IQ suite (HellaSwag/ARC/PIQA/LAMBADA) + NIAH
└── generate.py            # Compiled O(1)-RAM streaming generator (LayerCache + SWACache, top-p, rep_penalty, tok/s)
```

## Quickstart

```bash
cd omega
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx numpy tiktoken tokenizers pyarrow requests

# 1. Verify all 25 mathematical & Metal kernel invariants on GPU
.venv/bin/python tests/test_invariants.py

# 2. Run «Горыныч 35B-A3B v4» interactive chat (with /ttt & /rollback), 128K/1M RU Wiki NIAH, or IQ eval
.venv/bin/python run_gorynych_35b.py --v4 --chat
.venv/bin/python run_gorynych_35b.py --v4 --niah-lens 131072
.venv/bin/python run_gorynych_35b.py --niah-lens 1000000 --yarn-factor 4.0 --skip-demos
.venv/bin/python eval_gorynych_35b_v4.py --limit 60

# 3. Run «Горыныч-0.65B» 32K -> 1M Russian Wikipedia NIAH ladder
.venv/bin/python benchmarks/bench_1m_niah.py --lengths 32768 131072 400000 1000000

# 4. Run from-scratch GPU benchmarks (e.g., Llama-3 scale, Sparse Padé-MoE, DeltaProduct-2 & MTP-2)
.venv/bin/python benchmarks/bench_scale.py
.venv/bin/python benchmarks/bench_deltaproduct_mtp.py
```

## Verified Apple M5 Max GPU Results (GPT-2 BPE, `V = 50,257`, `enwik8` 20 MB, ALL `Muon`, `BF16 + @mx.compile + Fused Metal Kernels`)

### Mathematical Invariants (`tests/test_invariants.py`)
- `FWHT` Isometry (`D=256`): `involution_err = 4.77e-07`, `norm_err = 1.91e-06`
- `HYDRA-Ω v3` (fused Metal WY-Scan + Butterfly2-Padé): `Causality = 0.00e+00`, `WY == O(1) Decode = 7.77e-06` (mean `6.94e-07`), `Chunk == Full = 8.47e-06`, `NaN = 0`, `NonZeroG = 43/43`
- `BF16 + @mx.compile + WY-Scan`: `Loss 5.632 → 0.792`, `NaN = 0`

### Showdown 1: `~68M–78M` (`D = 512`, `T = 512`, 200 steps × `B = 4`, `Muon`, `BF16 + compile`)

| Architecture | Params | State RAM @ 16K | Val Loss | `ppl` | Train `tok/s` | Speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|
| `Llama-3 8L Dense` (BF16+compile) | `78.73M` | `512 MB` | `4.7697` | `117.88` | `47.9k` (`8.6s`) | `1.7×` |
| **`HYDRA-Ω v3 8L` (BF16+Metal)** 🏆 | **`68.71M`** (`-13%`) | **`1.5 MB` (`338×` less!)** | **`4.3312`** | **`76.04` (`-35.5%`)** | **`40.7k`** (`10.1s`) | **`4.0×`!** |
| `HYDRA-Ω v3 12L` (Matched) | `77.33M` | `2.3 MB` (`225×` less!) | `4.3304` | `75.98` (`-35.5%`) | `30.7k` (`13.3s`) | **`4.3×`!** |

### Showdown 2: `~205M–231M` (`D = 1024`, `T = 512`, 100 steps × `B = 2`, `Muon`, `BF16 + compile`)

| Architecture | Params | State RAM @ 16K | Val Loss | `ppl` | Train `tok/s` | Speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|
| `Llama-3 10L Dense` (BF16+compile) | `231.40M` | `1,280 MB` | `5.6805` | `293.08` | `7.7k` (`13.3s`) | `1.7×` |
| **`HYDRA-Ω v3 12L` (BF16+Metal)** 🏆 | **`205.08M`** (`-11%`) | **`4.5 MB` (`284×` less!)** | **`4.9671`** | **`143.61` (`-51.0%`)** | **`7.7k` (`13.3s` — 1.00× parity!)** | **`3.1×`!** |

### Showdown 3: Context-Length Training Scaling (`8L`, `BF16 + compile`, `4096 tok/step`, 7 Metal kernels!)

| Context `T` (`B × T = 4096`) | `Llama-3 8L` `tok/s` | **`HYDRA-Ω v4 8L`** `tok/s` | `HYDRA / Llama` |
|---|---:|---:|---:|
| `T = 512` (`B=8`) | `63.1k` | **`61.6k`** | **`0.98×` (parity!)** |
| **`T = 1024`** (`B=4`) | `57.7k` | **`60.4k`** | **`1.05×` (faster!)** |
| **`T = 2048`** (`B=2`) | `52.9k` | **`57.0k`** | **`1.08×` (faster!)** |
| **`T = 4096`** (`B=1`) | `46.4k` | **`51.6k`** | **`1.11×` (faster!)** |

### Showdown 4: Streaming Batch=1 Decode (`1K → 64K`, `43M HYDRA-Ω v4` vs `53M Llama-3`, `BF16`)

| Context Length | `Llama-3 8L` `tok/s` | `Llama-3` KV RAM | **`HYDRA-Ω v4 8L`** `tok/s` | **`HYDRA-Ω v4` RAM** | Speedup |
|---|---:|---:|---:|---:|---:|
| `1,024` tokens | `1,099.3 t/s` | `16.8 MB` | `873.9 t/s` | **`0.76 MB`** | `0.79×` |
| **`4,096` tokens** | `849.4 t/s` | `64.8 MB` | **`887.7 t/s`** | **`0.76 MB` (`85×` less)** | **`1.05×`!** |
| **`16,384` tokens** | `412.0 t/s` | `256.8 MB` | **`885.3 t/s`** | **`0.76 MB` (`338×` less)** | **`2.15×`!** |
| **`32,768` tokens** | `223.3 t/s` | `512.8 MB` | **`885.7 t/s`** | **`0.76 MB` (`675×` less)** | **`3.97×`!** |
| **`65,536` tokens** | `121.0 t/s` | `1,024.8 MB` | **`883.7 t/s`** | **`0.76 MB` (`1,348×` less!)** | **`7.30×`!** |

- **Showdown 5 (`v4` Ablations & `TTT-Padé`):** Weight tying (`-25.7M` params, `+5%` faster, `-2.5` ppl) + data-dependent $\alpha_{t,h}$ (`0.0%` slowdown, `+44%` on Multi-Doc `<RESET>` MQAR `17.2% → 24.7%`); `TTT-Padé` on unseen OOD C code (`-9.3%` ppl on `6.8 KB` / `-20.0%` on `647 KB` at 1.2M tok; `-1.97%` post-convergence at 25M tok).

### Showdown 6: Full 25M-Token Single-Pass BPE Convergence & Zero-Shot `8K` Extrapolation (`bench_long_run.py`)

Trained **strictly at `T = 512`** (`6,100` steps × `B = 8` × `T = 512` = `24.99M` unique GPT-2 BPE tokens, `< 1` epoch of full 100 MB `enwik8`, identical batch stream, `Muon + BF16 + @mx.compile`), then evaluated **zero-shot up to `T = 8,192` (`16×` beyond training!)**:

| Architecture (`D=512`, Tied Emb) | Params | RAM @ 16K | `Val@512` (32w) | `ppl@512` | `ppl@2K` | **`ppl@4K` (`8×`)** | **`ppl@8K` (`16×`)** | Train `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Llama-3 8L` (RoPE + SwiGLU) | `53.00M` | `256 MB` | `3.1008` | `22.22` | `24.8` | `25.7` | `54.5` (collapse) | `62.2k` |
| **`HYDRA-Ω v4 8L`** (`-19%` params) | **`43.01M`** | **`0.76 MB`** | `3.1279` | `22.83` | `20.9` | **`13.5`** | **`17.2` (`3.17×` better!)** | `52.9k` |
| **`HYDRA-Ω v4 12L`** (Matched) 🏆 | **`51.65M`** | **`1.14 MB`** | `3.1115` | `22.45` | **`20.4`** | **`13.2` (`1.95×` better!)** | **`16.8` (`3.25×` better!)** | `39.9k` |

- At `T = 512` (Llama-3's exact quadratic training length), `HYDRA-Ω v4 12L` (`51.65M`, `0` dense MoE matrices) matches `Llama-3 8L` (`53.00M`) within **`+0.0107` nats** (`ppl 22.45` vs `22.22`) while using **`225×` less RAM @ 16K**.
- Beyond `T = 512`, `RoPE Llama-3` stalls and collapses (`ppl 24.4 → 54.5`), whereas `NoPE + Data-Dependent Householder HYDRA-Ω v4` **actively improves with longer context** (`ppl 24.2 → 20.4 → 13.2` at `4K`, holding `16.8` at `8K` — **`3.25×` lower perplexity than Llama-3**)!
- Post-convergence `TTT-Padé` on unseen C source code (`1024 → 1024`): frozen `ppl 73.04` → `72.40` (`-0.88%` on `10.1 KB` Padé curves) → **`71.60` (`-1.97%` on `970 KB` Butterfly bank in `294 ms`)**.

### Showdown 7: **`HYDRA-Ω v4-Loop+`** (Ouro/Huginn Looped Sandwich + `Loop-Specific Padé` + Multi-Exit, `bench_looped.py`)

**Arena 1 — BPE LM (`6.14M` unique tokens, `D=512`, `T=512`, `Muon + BF16`, EXACT SAME `43.01M` weights as 8L!):**

| Architecture | Params | Eff Layers | `Val@512` | `ppl@512` | `ppl@4K` | `ppl@8K` | Anytime Exits (`K=1..4`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `Llama-3 8L` (Unlooped, `256 MB` KV) | `53.00M` | `8` | `4.0239` | `55.92` | `49.16` | `134.60` | — |
| `HYDRA-v4 8L` (Unlooped, `0.76 MB`) | `43.01M` | `8` | `3.9552` | `52.21` | `24.30` | `41.44` | — |
| `HYDRA-v4-Loop` (Shared Padé, SingleExit) | `43.01M` | `16` | `3.9554` | `52.22` | `24.37` | `41.72` | `63.2 → 54.0 → 52.2 → 52.8` |
| **`HYDRA-v4-Loop+` (`Loop-Padé + MultiExit`)** 🏆 | **`43.01M`** | **`16`** | **`3.9321`** | **`51.02`** | **`24.05`** | **`41.35`** | **`52.9 → 51.2 → 51.0 → 51.4`** |

- Naive single-exit looping gave zero gain (`3.9554` vs `3.9552`), whereas adding **`Loop-Specific Padé` (`+10 KB` = `0.02%` params) + Ouro Multi-Exit Deep Supervision** beat unlooped `HYDRA-v4 8L` by **`-0.0231` nats (`-1.19 ppl`)** and `53M Llama-3` by **`-4.90 ppl`** at `512` (`3.26×` better at `8K`) with **zero extra heavy weights** and smooth anytime exits `K=1→2→3`!

**Arena 2 — Pure Latent Multi-Hop Pointer Chasing (`1..4` hops in 10-node permutation graph, ZERO CoT, `4` physical layers):**
- `Llama-3 4L` (`3.23M`): `19.0% / 19.7% / 21.3% / 29.4%` (`1..4`-hop)
- **`HYDRA-v4 4L` (`2.18M`, `-33%` smaller)**: **`100.0% / 100.0% / 100.0% / 100.0%`**
- **`HYDRA-v4-Loop+` (`2.18M`, `1+2×K+1`)**: **`K=1` (`92.7%` on 4-hop) → `K=2..4` (`100.0%` across all `1..4` hops!)**

### Showdown 8: L2-Budget Cache Upgrades — `#1 KeyExpand`, `#3 O(1) SWA 6:2`, and `#1 + #3` (`bench_cache_upgrades.py`)

**Axis 1 & 3 — BPE LM (`8.19M` unique `enwik8` tokens, `D=512`, `8L`, `T=512`, `Muon + BF16`) + `8K` Extrapolation + `64K` Streaming Decode:**

| Architecture (`D=512, 8L`, Tied) | Params | RAM @ 64K | `Val@512` | `ppl@512` | `ppl@4K` | `ppl@8K` | Train `tok/s` | Decode @ 64K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Llama-3 8L` (Full RoPE Attn) | `53.00M` | `1,024.0 MB` | `3.7655` | `43.19` | `45.46` | `122.08` | `61.4k` | `70 tok/s` |
| `HYDRA-v4 8L` (Base `DK=64`) | `43.01M` | `1.26 MB` | `3.7426` | `42.21` | `21.20` | `34.96` | `58.3k` | `847 tok/s` |
| `#1: KeyExpand 2×` (`DK=128`) | `47.20M` | `2.26 MB` | `3.7404` | `42.12` | `21.06` | `34.82` | `48.7k` | `769 tok/s` |
| **`#3: SWA Hybrid (6:2, W=512)`** 🏆 | **`42.98M`** | **`2.94 MB`** | **`3.5461`** | **`34.68` (`-19.7%`!)** | **`18.59`** | **`30.19` (`4.04×`!)** | **`61.4k` (`1.00×`!)** | **`876 tok/s` (`12.5×`!)** |
| **`#1 + #3: KeyExp2× + SWA 6:2`** 🏆 | `46.13M` | `3.69 MB` | **`3.5455`** | **`34.66`** | `18.64` | **`30.03` (`4.07×`!)** | `52.9k` | **`819 tok/s` (`11.7×`!)** |

**Axis 2 — High-Load 32-Pair Exact Associative Recall (`T=256` → Zero-Shot `T=1024`, `SWA W=128`):**
- `Llama-3 4L` (`3.28M`): `15.6% @ 256` → `12.5% @ 512` → `8.4% @ 1024`
- `HYDRA-v4 4L` / `#1` alone / `#3` alone: `14.6%–15.7% @ 256` → `15.5%–16.2% @ 1024`
- **`#1 + #3` (`KeyExpand 2× + SWA 3:1`, `2.62M`):** **`33.9% @ 256` → `32.5% @ 512` → `31.9% @ 1024`** (**superlinear `2.1×` jump over either alone, `3.8×` over `Llama-3` at `4×` length!**)

### Showdown 9: **`HYDRA-Ω v5` vs `v5-Loop+`** on FineWeb-Edu & Standard Zero-Shot IQ Suite (`train_iq_v5.py`, `eval_iq.py`)

Trained on **`16.4M` tokens** (`4,000` steps × `B=8` × `T=512`, `FineWeb-Edu`, `Muon + BF16 + @mx.compile`) — **`2,400×–18,300×` fewer tokens** than published `Pythia`/`GPT-2` baselines — evaluated with standard `lm-eval-harness` `acc_norm` (`400 Qs/task`):

| Model | Params | Tokens Seen | O(1) RAM @ 64K | HellaSwag | ARC-Easy | ARC-Chal | PIQA | LAMBADA | Train `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Chance | — | `0` | — | `25.0%` | `25.0%` | `25.0%` | `50.0%` | `0.0%` | — |
| `Pythia-70M` (published) | `70M` | `300B` | `~512 MB` | `27.3%` | `37.4%` | `21.1%` | `59.8%` | `18.6%` | — |
| `GPT-2 124M` (published) | `124M` | `40B` | `~1,536 MB` | `31.1%` | `43.8%` | `22.7%` | `62.9%` | `32.6%` | — |
| `Pythia-160M` (published) | `160M` | `300B` | `~1,536 MB` | `30.2%` | `43.2%` | `24.1%` | `61.6%` | `32.8%` | — |
| **`HYDRA-Ω v5 8L (T=512, W=512)`** 🏆 | **`46.13M`** | **`16.4M`** (`5.1m`) | **`3.69 MB`** | `32.5%` | `34.8%` | `20.7%` | **`56.8%`** | `5.5%` (`ppl 1117`) | **`53.0k`** |
| **`HYDRA-Ω v5 8L (T=1024, W=256)`** 🏆 | **`46.13M`** | **`16.4M`** (`5.4m`) | **`2.69 MB`** | **`33.8%`** | `33.8%` | **`22.3%`** | `53.0%` | **`6.8%`** (`ppl 1009`) | `50.9k` |
| `HYDRA-Ω v5 8L (T=1024, W=512, ret=20%)` | `46.13M` | `16.4M` (`5.4m`) | `3.69 MB` | `31.5%` | **`36.2%`** | `20.0%` | `53.8%` | **`6.8%`** (`ppl 1005`) | `50.5k` |
| `HYDRA-Ω v6 8L (Signed Keys, T=1024, W=512)` | `46.13M` | `16.4M` (`5.4m`) | `3.69 MB` | `30.5%` | `34.8%` | `20.0%` | `55.2%` | **`6.8%`** (`ppl 1102`) | `50.3k` |
| `HYDRA-Ω v5-Loop+ (K=2, 12L)` | `46.13M` | `16.4M` (`8.7m`) | `5.54 MB` | `31.0%` | `35.0%` | `21.0%` | `53.0%` | **`6.8%`** (`ppl 962`) | `31.6k` |

- **`HYDRA-Ω v5/v6 8L` beats `v5-Loop+`** overall once SWA is present (`1.68×` faster training, `33%–51%` less RAM, better HellaSwag/PIQA/ARC-Chal, identical `Val` and `8K` extrapolation `ppl 66.2–67.2`); `v5-Loop+` only edges ahead on `LAMBADA` (`-5%` to `-14%` ppl).
- **`HYDRA-Ω v6` Signed Orthogonal Padé Keys (`signed_keys=True`, fused `pade_signed_l2_norm_fast` Metal kernel):**
  - Diagnosed a severe **positive-orthant key collapse** in `v3–v5` (`F(x)^2 + 1e-3 >= 0` yielded pairwise `mean_cos = 0.81–0.97`, `mean_cos^2 ≈ 0.81` between unrelated tokens!).
  - Switching to zero-centered signed Padé(3,2) + L2-norm (`signed_keys=True`) cut key interference **`9×`** (`mean_cos^2 = 0.08–0.11`, `0` extra params/RAM), tightened `WY == O(1) Decode` precision **`3×`** (`3.36e-06`), sped up early convergence (`-3.75 ppl` at `5.5M` tok), and lifted `PIQA` (`53.8% → 55.2%`).
- **Honest NIAH (`512 → 8K`, 5 trials × 3 depths) physics finding:**
  - Inside `W_swa = 512`, both `v5` and `v6` achieve **`+3.5` to `+9.5 nats`** verbatim passkey lift (`L=4096 @ 90%`: `+4.65` to `+5.11 nats`).
  - Strictly beyond `W_swa` (`dist > 512`), `16.4M`-token runs still show `~0.00 nats` verbatim 4-digit recall even with `ret=20%` (`0.08%` of loss tokens) and `signed_keys=True`, governed by $\big(\alpha(1 - \beta \cdot \mathbb{E}[\cos^2])\big)^L$: surviving `1K–8K` dense tokens requires learning sparse selective writes ($\beta_t \to 0$ on filler prose), which needs either larger-scale/long-context mid-training (`100M+` tok) or widening `W_swa` (`W=1024–2048`, still `< 10 MB` inside M5 Max 16 MB L2).

### Showdown 10: Flagship **`128.53M HYDRA-Ω v6`** on Multi-Shard FineWeb-Edu (`train_125m.py`, `128M` Tokens, `95 min` Total on M5 Max!)

`D=1024`, `12L` (`9×` Signed-Orthogonal Householder Padé-Delta + `3×` O(1) SWA `W=512`), `16` heads (`HD=64`), `192` zero-matrix Butterfly-2 Padé experts + `SharedDenseFFN (1024)` + Tied Embeddings — **`128.53M` params**, **`8.83 MB` strict O(1) RAM at ANY context length**, trained at `B=8 × T=1024` (`22.4k–22.7k tok/s`, `13.6 GB` peak UMA, `50M → 128M` via `--resume` in `95 min` total):

| Model | Params | Tokens Seen | O(1) RAM @ 64K | HellaSwag | ARC-Easy | ARC-Chal | PIQA | LAMBADA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Chance | — | `0` | — | `25.0%` | `25.0%` | `25.0%` | `50.0%` | `0.0%` |
| `Pythia-70M` (published) | `70M` | `300B` (`2,340×` more) | `~512 MB` | `27.3%` | `37.4%` | `21.1%` | `59.8%` | `18.6%` |
| `GPT-2 124M` (published) | `124M` | `40B` (`312×` more) | `~1,536 MB` | `31.1%` | `43.8%` | `22.7%` | `62.9%` | `32.6%` |
| `Pythia-160M` (published) | `160M` | `300B` (`2,340×` more) | `~1,536 MB` | `30.2%` | `43.2%` | `24.1%` | `61.6%` | `32.8%` |
| `HYDRA-v6 128M (16.7M tok)` | `128.53M` | `16.7M` (`12m`) | `8.83 MB` | `31.5%` | `35.0%` | `20.3%` | `55.8%` | `6.0%` (`ppl 1058`) |
| `HYDRA-v6 128M (50.0M, 800 Qs)` | `128.53M` | `50.0M` (`37m`) | `8.83 MB` | `34.2%` | `35.2%` | `24.0%` | `57.9%` | `10.9%` (`ppl 475`) |
| `HYDRA-v6 128M (89.0M tok)` | `128.53M` | `89.0M` (`66m`) | `8.83 MB` | `34.5%` | `37.2%` | `24.0%` | `56.8%` | `13.0%` (`ppl 261`) |
| **`HYDRA-v6 128M (128.0M, 800 Qs)`** 🏆 | **`128.53M`** | **`128.0M` (`95m`)** | **`8.83 MB` (`174×` less!)** | **`34.4%`** | **`39.6%`** | **`25.0%`** | **`59.0%`** | **`13.4%` (`ppl 220.5`)** |

- **Zero-Shot `8K` Extrapolation (`FineWeb-Edu`):** `T=512: ppl 36.45` → `T=1K: 35.24` → `T=4K: 36.46` → **`T=8K: ppl 32.39`** (drops another `-2.85 ppl` at `8×` training length!).
- **Streaming Decode & NIAH:** **`386–390 tok/s`** out of **`8.83 MB`** O(1) cache; **`100.0%` NIAH @ `512` (`+9.19 nats`)**, **`+12.09 nats` @ `2K (90%)` (`178,000×` lift)** and **`+10.11 nats` @ `4K (90%)`** inside `W_swa=512`.
- **Headline:** After ONLY **`128M` tokens (`95 min` on a single Apple M5 Max — `312×` less data than GPT-2 124M, `2,340×` less than Pythia-160M!)**, `HYDRA-Ω v6 128M` **beats `GPT-2 124M` AND `Pythia-160M` on both `HellaSwag` (`34.4%` vs `31.1% / 30.2%`) and `ARC-Challenge` (`25.0%` vs `22.7% / 24.1%`)**, beats **`Pythia-70M` on `ARC-Easy` (`39.6%` vs `37.4%`)**, matches `Pythia-70M` on `PIQA` (`59.0%` vs `59.8%`), and slashed `LAMBADA` perplexity **`4.8×`** (`1058 → 220.5`) while using **`174×` less KV RAM @ 64K**.

### Showdown 11: **«Горыныч v1» (`Gorynych` / v7)** — Controlled 1-by-1 Mathematical Ablation (`46M`, FineWeb-Edu `T=1024`)

Internal X-ray of `128M v6` revealed MoE router collapse (`5–7/16` alive, `topE=50%`), `w_alpha.bias` weight decay, and `68%` cache spent on MHA SWA. Isolated 1-by-1 ablations on identical FineWeb-Edu batches separated pure winners from falsified ideas:

| Variant (`D=512, 8L`, `T=1024`) | Params | O(1) RAM | `Val@1K` (`ppl`) | Train `tok/s` | Verdict |
|---|---:|---:|---:|---:|---|
| `0: Base v6` (`MHA W=512`, `SiLU`) | `46.13M` | `3.69 MB` | `5.4794` (`239.70`) | `52.1k` | Baseline |
| **`3: + QK-Norm` (in SWA)** | `46.13M` | `3.69 MB` | **`5.4747` (`238.58`)** | `51.6k` | ✅ **Keep** (`-1.12 ppl` free!) |
| **`4: + GQA 4:1` (`kv=2, W=1024`)** | **`45.34M`** | **`2.69 MB` (`-27%`!)** | **`5.4793` (`239.67`)** | **`52.6k`** | ✅ **Keep** (`2×` longer SWA, `-27%` RAM, faster!) |
| **`1: + DeepSeek-V3 MoE-Bal`** | `46.13M` | `3.69 MB` | `5.4810` (`240.09`) | `51.0k` | ✅ **Keep** (`16/16` alive experts, `ent=0.97`!) |
| `2: + SwiGLU` (param-matched) | `46.39M` | `3.69 MB` | `5.5100` (`247.14`) | `49.9k` | ❌ **Rejected** (`+0.031` nats worse; shrinks FFN parallel to Butterfly MoE) |
| `C: + head_norm + output_gate` | `47.18M` | `2.69 MB` | `+0.100` nats worse | `48.9k` | ❌ **Rejected** at `HD=64` |
| `Full v7 w/ embed_scale + ShortConv` | `47.22M` | `2.59 MB` | `+0.038` nats worse | `42.2k` | ❌ **Rejected** (`DilConv` Metal kernel beats unfused `ShortConv`; tied `embed_scale` adds `z_self` shock) |

- **Canonical «Горыныч v1» (`GorynychConfig`):** `Fused Metal DilConv {0..32} + Signed Orthogonal Householder Padé-Delta + GQA 4:1 QK-Norm O(1) SWA (W=1024 @ 45M / W=2048 @ 125M) + DeepSeek-V3 Balanced Butterfly-2 Padé MoE || SiLU FFN + MuonAdamW (Zero WD on 1D/biases/norms/Padé)`. All 16 invariants pass (`Causal=0.00e+00`, `WY==Decode=2.0e-07`).

### Showdown 12: **«Горыныч v2» (`PLE` Layer-2 N-Gram Memory + Pre-RoPE Block-Sparse Attention `BSA`, `RoPE θ=1M`)**

Adding **Context-Gated Multi-Hash `PLE`** ([`ple.py`](hydra_omega/ple.py): `262K × 128`, `64 MB` in UMA, `~0 FLOPs`, `8 B` decode state) + **Pre-RoPE Semantic Block-Sparse Attention (`BSA`)** (`B=16`, `Top-32` global blocks + `W=512` local = `1,024` active tokens, `RoPE base = 1,000,000`) on the **exact same `16.4M` FineWeb-Edu tokens (`T=1024`)**:

| Architecture (`D=512, 8L`, `16.4M tok`) | Active Params | Speed | `Val@1K` (`ppl`) | `ppl@2K` | `ppl@4K` | `ppl@8K` | HellaSwag | NIAH `2K` (`10% / 50% / 90%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `HYDRA-v5` (`SWA W=512`) | `46.13M` | `50.5k` | `4.3101` (`74.45`) | `80.73` | `75.54` | `66.20` | `31.5%` | `+0.01 / +0.00 / +7.80` |
| `HYDRA-v6` (`Signed`, `SWA W=512`) | `46.13M` | `50.3k` | `4.3106` (`74.48`) | `82.01` | `76.42` | `66.62` | `30.5%` | `-0.01 / -0.00 / +8.69` |
| **`Горыныч v2` (`PLE + Pre-RoPE BSA`)** 🏆 | **`45.5M`** (+33.5M `PLE`) | **`49.4k`** (`0.98×`) | **`4.2821` (`72.39`)** | **`77.48`** | **`74.05`** | **`66.04`** | **`33.0%`** | **`+1.53 / +2.57 / +10.28`** |

- **`PLE` at Layer 2** delivered a clean **`-0.0285` nats (`-2.09 ppl` @ 1K, `-4.53 ppl` @ 2K)**, lifted **`HellaSwag +2.5%` (`30.5% → 33.0%`)**, and set new all-time records at `1K`, `2K`, `4K`, and `8K` (`ppl 66.04`) for only **`-1.8%` training overhead**!
- **Pre-RoPE Semantic `BSA`** shattered the `W=512` NIAH ceiling **zero-shot** (never trained past `T=1,024`!): `1K @ 10%` (`~920` tok): `+0.01 → +2.06 nats`; `2K @ 50%` (`~1,024` tok): `0.00 → +2.57 nats`; `2K @ 10%` (`~1,840` tok): `-0.01 → +1.53 nats`; `4K`: `+2.49 nats` avg (`+7.31` @ `90%`); **`8K` (`14×` beyond `W=512`!): `+0.305 nats` (`+0.25` @ `10%` [~7.4K dist] / `+0.63` @ `90%`, `15×` jump over Post-RoPE indexing!)**. All 17 mathematical invariants pass (`Causal=0.00e+00`, `WY==Decode=5.19e-07`, `NonZeroG=84/84`).

### Showdown 13: Surgical **`Qwen3.5-0.8B → Горыныч v2`** Weight Transplant ([`gorynych_qwen.py`](hydra_omega/gorynych_qwen.py), [`transplant_qwen35.py`](transplant_qwen35.py))

Maps `Qwen3.5-0.8B` (`D=1024`, `24L = 18× Gated DeltaNet [16H, DK=128, DV=128] + 6× GQA 4:1 [8Q, 2KV, HD=256, partial_rotary=0.25, RoPE θ=10M]`, exact same script ready for `Qwen3.5-2B [D=2048]` and `Qwen3.5-9B [D=4096]`) **1-to-1 into our custom Apple Metal engine** (`wy_chunk_scan_fast` + `single_step_delta_fast` + **Pre-RoPE Semantic BSA** + zero-init **Butterfly-2 Padé MoE** + zero-init **Layer-2 PLE**):

- **Step-0 Parity (`Prefill WY-Scan` == `Metal StepDelta Decode`):** `max_diff = 0.2578`, `mean_diff = 0.03330` (BF16 across 24 layers) — immediate fluent Russian & English at **`191–197 tok/s`** BF16!
- **BPE-Closed RU+EN+Code Vocabulary Pruning:** `248,320 → 147,099` tokens (**exact round-trip verified** on Cyrillic/ASCII/Code) — cuts **`103.7M` params (`207.3 MB` BF16)** (`752M → 648.3M`) with zero fine-tuning and boosts decode speed (`+9.2%` with MoE+PLE enabled: `166.4 → 181.7 tok/s`; `193.5 tok/s` base).
- **Russian Needle-in-a-Haystack (`10%` depth — up to `29,492` tokens back!):**

| Context `L` | Distance to Needle | `Pre-RoPE BSA (W=1K+32b = 1,536 active)` | `Exact Full (GQA 4:1, 6 layers)` |
|---:|---:|---|---|
| `4,096` | `3,687` (`> 3.5× W`) | **`HIT`** (`749281`) · `15.7k` pre / `166.7` dec | **`HIT`** (`749281`) · `15.7k` pre / `177.8` dec |
| `8,192` | `7,373` (`> 7× W`) | **`HIT`** (`749281`) · `16.0k` pre / `160.7` dec | **`HIT`** (`749281`) · `15.7k` pre / `167.5` dec |
| `16,384` | `14,746` (`> 14× W`) | **`HIT`** (`749281`) · `14.1k` pre / `143.2` dec | **`HIT`** (`749281`) · `14.1k` pre / `149.9` dec |
| **`32,768`** | **`29,492` (`> 28× W`!)** | **`HIT`** (`749281`, **4.7% of KV!**) · `11.6k` pre / `107.5` dec | **`HIT`** (`749281`) · `11.7k` pre / `129.0` dec |

### Showdown 14: Awakening **`Горыныч-0.65B` Native Heads (`PLE` + `Butterfly-2 Padé MoE` + Live `TTT-Padé`)** on Russian ([`train_gorynych_ru.py`](train_gorynych_ru.py))

Freezing 100% of the pruned `648.74M` BF16 Qwen3.5 backbone and training ONLY our native **Горыныч v2** heads in FP32 (**Layer-2 `PLE` `33.82M`** + **`24× Butterfly-2 Padé MoE` `2.37M`** = `36.19M` trainable params, exact `0.0000` drift at step 0) on `1.64M` bilingual tokens (`75%` Russian Wikipedia + `25%` English FineWeb-Edu, `400` steps, **`5.2 min` at `5,480 tok/s`** on M5 Max):

| Metric | Step 0 (`Exact Qwen3.5-0.8B`) | Awakened **`Горыныч-0.65B`** (`5.2 min`) | Delta |
|---|---:|---:|---:|
| **Held-out Russian Wikipedia Val PPL** | `12.98` (`loss 2.5636`) | **`10.91`** (`loss 2.3896`) | **`-15.98%` (`-2.07 ppl`!)** |
| **Held-out English FineWeb-Edu Val PPL** | `16.28` (`loss 2.7899`) | **`15.16`** (`loss 2.7188`) | **`-6.86%` (zero forgetting!)** |
| **ChatML Generation Speed (`BF16/FP32`)** | `173–175 tok/s` | **`169–178 tok/s`** | `~1.0×` (zero slowdown!) |
| **Russian NIAH @ `16K` / `32K` (`Pre-RoPE BSA`)** | `HIT` / `HIT` | **`HIT` / `HIT`** (`749281`) | **100% preserved!** |
| **Live `TTT-Padé` (`1.98M` Padé/diags, `1.47s`)** | Unseen RU spec PPL `27.32` | **`25.84`** (`-5.4%`) + recalls *«Беркут»*, *«14»* zero-context! | **1.47s weight-space learning!** |

### Showdown 15: **The `1,000,000`-Token (`1M`) Apple Silicon Context Engine** ([`bsa_kernels.py`](hydra_omega/bsa_kernels.py), [`bench_1m_niah.py`](benchmarks/bench_1m_niah.py))

Two new custom Apple Metal GPU kernels + `PagedINT8BSACache` + strictly `O(L)` Chunked BSA Prefill + Causal `+1` Neighbor Propagation + Clean `Partial-RoPE YaRN` (`mscale=1.0`, preserving all `192` `NoPE` dims untouched!):
- **Kernel 1 (`bsa_mean_score_fast`):** Single-launch Metal scorer over `INT8` per-block (`B=32`) **NoPE Mean-Keys** (`192` rotation-invariant dims). X-ray at `400K` (`12,466` real Russian Wikipedia blocks) proved `NoPE Mean-Key` ranks the needle at **Rank `#0` on EVERY deep layer (`7, 11, 15, 19, 23`)** while beating `[min, max]` Bounding-Box by `2×` less RAM (`91 MB` index @ `1M`), `2×` less bandwidth, and avoiding outlier block inflation!
- **Kernel 2 (`bsa_int8_flash_decode_fast`):** Zero-copy Split-K FlashDecoding directly on the `INT8` KV cache (`Top-32×32 + W=1024 = 2,048` active tokens = **`0.2%` of `1M`!**) — `max_err = 2.43e-4`, `~0.52 ms/layer` @ `1M`!
- **Honest Non-Repetitive Haystack:** **Up to `1,000,000` tokens of UNIQUE real Russian Wikipedia articles** (needle planted at `10%` depth — up to **`900,000` tokens back!**) on a single Apple M5 Max:

| Context `L` (Unique RU Wikipedia) | Distance to Needle | `O(L)` Prefill Speed (Wall Time) | **Fused Metal Decode** | Total Cache RAM (Peak UMA) | Needle **`749281`** |
|---:|---:|---|---:|---:|---|
| **`32,768`** | `29,492` (`10%`) | `15,284 tok/s` (`2.1s`) | `132.2 tok/s` | `215 MB` (`3.06 GB`) | **`HIT`** (`749281.`) |
| **`65,536`** | `58,983` (`10%`) | `15,906 tok/s` (`4.1s`) | **`168.0 tok/s`** | `412 MB` (`3.25 GB`) | **`HIT`** (`749281.`) |
| **`131,072`** | `117,965` (`10%`) | `16,097 tok/s` (`8.1s`) | **`164.7 tok/s`** | `805 MB` (`3.53 GB`) | **`HIT`** (`749281.`) |
| **`400,000`** | `360,000` (`10%`) | **`15,555 tok/s` (`25.7s`)** | **`169.9 tok/s`** | **`2.36 GB`** (`5.10 GB`) | **`HIT`** (`749281.`) |
| **`1,000,000` (`1M`, YaRN `4×`)** 🏆 | **`900,000` (`10%`!)** | **`15,702 tok/s` (`63.7s`!)** | **`160.8 tok/s`!** | **`5.87 GB`** (`8.62 GB`) | **`HIT`** (`749281.`) |

### Showdown 16: **Fine-Grained Sparse `Padé-SwiGLU MoE` vs Standard `SwiGLU MoE`** ([`sparse_moe.py`](hydra_omega/sparse_moe.py), [`bench_sparse_pade_moe.py`](benchmarks/bench_sparse_pade_moe.py))

Dual-path Apple Silicon MoE (**Bucketed Batched NAX GEMM** for training = **`1,300×` faster** than MLX `gather_mm` VJP [`3.14 ms` vs `4,530 ms/layer`, `44.1k tok/s`] + native **`mx.gather_mm`** for streaming decode [`594 tok/s`] + **Batched 3D Muon** per-expert orthogonalization in [`muon.py`](hydra_omega/muon.py)). Active-FLOP-matched on the **exact same `16.4M` FineWeb-Edu tokens (`T=1024`, seed `2026`, `200 Qs/task`)**:

| Architecture (`D=512, 8L`, `16.4M tok`) | Active / Total (+PLE) | Train / Decode | `Val@500` (`4.1M`) | `Val@2K` (`16.4M`) | `HellaSwag` | `ARC-E` | `ARC-C` | `PIQA` | `LAMBADA ppl` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Горыныч v2` (`Dense SiLU + Butterfly MoE`) | `45.5M / 45.5M` (+33.5M) | `49.4k` / — | — | **`72.39`** | `33.0%` | — | — | — | — |
| `B: Fine-Grained Sparse SwiGLU MoE` (`SiLU`) | `46.1M / 90.1M` (+33.7M) | `44.1k` / **`594 tok/s`** | `216.11` | `74.12` | `30.5%` | `36.5%` | `22.5%` | `51.0%` | `1,791.9` |
| **`C: Fine-Grained Sparse Padé-SwiGLU MoE`** 🏆 | `46.1M / 90.1M` (+33.7M) | `40.9k` / `394 tok/s` | **`191.84`** (`-24.3!`) | `74.19` (`2K: 79.86`) | **`31.5%`** | **`37.5%`** | **`25.5%`** | **`52.5%`** | **`1,633.2`** |

- **`Padé-SwiGLU MoE` swept `5/5` zero-shot IQ benchmarks over standard `SwiGLU MoE`** (`+1.0% HellaSwag`, `+1.0% ARC-Easy`, **`+3.0% ARC-Challenge` [`25.5%`, beating `GPT-2 124M 22.7%` and `Pythia-160M 24.1%` after only `16.4M` tokens!]**, `+1.5% PIQA`, `-159 LAMBADA ppl`) and converged **`-24.3 ppl` faster** at `4.1M` tokens — for only **`+0.003%` extra parameters** (`+3,200` Padé floats)!
- **Honest Chinchilla Lesson:** On only `16.4M` tokens from scratch, `16` routed experts receive only `2.0M` tokens each (`101–120/128` alive), so `Горыныч v2` Dense+Butterfly keeps `-1.7 ppl` edge at tiny token budgets; **Sparse `Padé-SwiGLU MoE`** is built for `≥ 100M+` tokens or **Sparse Upcycling** from a pretrained backbone!

### Showdowns 17 & 18: **`DeltaProduct-2` (Rank-2 Householder `SO(d)`) & `MTP-2` (`903 tok/s` Lossless Speculative Decoding)** ([`memory.py`](hydra_omega/memory.py), [`mtp.py`](hydra_omega/mtp.py), [`bench_deltaproduct_mtp.py`](benchmarks/bench_deltaproduct_mtp.py))

Controlled A/B on the **exact same `16.4M` FineWeb-Edu tokens (`T=1024`, seed `2026`)** against our Showdown 12 `Горыныч v2` champion (`45.5M` active + `33.5M` `PLE`):

| Variant (`D=512, 8L`, `16.4M tok`) | Active / `S` RAM | Train / Decode | `Val@1K` (`ppl`) | `ppl@4K` | `ppl@8K` | `NIAH 8K` | `HellaSwag` / `ARC-E` | Verdict |
|---|---:|---|---:|---:|---:|---:|---|---|
| `Горыныч v2` (`DK=128, nh=1`) | `45.5M` / `1.5 MB` | `49.4k` / `610` | `4.2821` (`72.39`) | `74.05` | `66.04` | `+0.305` | `33.0%` / — | Baseline |
| **`DeltaProduct-2` Matched** (`DK=64, nh=2`) | `45.4M` / **`768 KB`** (`2×` less!) | **`51.7k`** / `540` | `4.2993` (`73.65`) | `73.77` | `65.40` | `+0.439` | `31.0%` / `34.5%` | ✅ `2×` less `S` RAM + better `4K/8K` |
| **`DeltaProduct-2+` Boosted** (`DK=128, nh=2`) | `50.1M` / `1.5 MB` | `43.0k` / `542` | `4.2926` (`73.16`) | `74.51` | `65.71` | **`+0.900` (`3×`!)** | `32.5%` / `37.0%` | ✅ **`3×` stronger `8K` NIAH (`66.7%` acc!)** |
| **`Горыныч v2 + MTP-2`** 🏆 | `45.3M` (+3.2M MTP) / `1.5 MB` | `33.4k` / **`902.9 tok/s`** (`1.48×`!) | **`4.2743` (`71.83`)** 🏆 | **`73.17`** 🏆 | **`65.08`** 🏆 | — | `32.5%` / **`38.5%`** | 🏆 **ALL-TIME RECORD + `1.48×` EXACT SpecDecode!** |

- **`DeltaProduct-2` (`n_householder=2`):** Interleaves rank-2 Householder reflections (`SO(d)` rotations!) directly onto our existing fused Metal `WY-Scan` & `StepDelta` with **zero extra `S` RAM** — delivers **`3×` higher zero-shot `8K` NIAH (`+0.900`, `66.7%` 4-way acc)** and better `4K/8K` extrapolation (`65.40` with `2×` smaller `S`).
- **`MTP-2` (DeepSeek-V3 / Qwen4 Multi-Token Prediction + Zero-Recompute Cache Rollback):** Set **new all-time records at `1K` (`71.83`), `4K` (`73.17`), `8K` (`65.08`), `ARC-Easy` (`38.5%`), and `LAMBADA` (`ppl 1571.8`)** with **zero extra backbone parameters**, AND boosted **100% bit-exact greedy decoding (`exact_match=True`) from `609.7 → 902.9 tok/s` (`1.48×` wall-clock speedup, `2.74` accepted tokens/step!)** with zero extra KV/DeltaNet cache RAM!

### Showdown 19: **«Горыныч 35B-A3B»** (`Qwen4-35B-A3B-4bit` on Custom Apple Metal `WY-Scan` + `1M INT8 Flash-BSA` + `TTT-Padé`) ([`gorynych_qwen4.py`](hydra_omega/gorynych_qwen4.py), [`run_gorynych_35b.py`](run_gorynych_35b.py))

Full 40-layer surgical transplant of **`mlx-community/Qwen4-35B-A3B-4bit-text`** (`2,221 / 2,221` exact tensor key match: `30× Gated DeltaNet [16K/32V, sigmoid gate]` on our Metal `wy_chunk_scan_fast` & `single_step_delta_fast` + `10× GQA 8:1` upgraded to our **`1M` `PagedINT8BSACache` + `NoPE Mean-Key Flash-BSA`** + Layer-2 `PLE` + `4`-stream `Hyper-Connections` + `256`-expert `Top-8` 4-bit `SwitchGLU` + zero-init FP32 `Butterfly-2 Padé MoE` [`D=2048`] for live **`TTT-Padé`**):

- **Load & Memory (Apple M5 Max 64 GB):** loads in **`4.4s`**, **`29.11 GB`** active UMA (out of 64 GB!).
- **Live Frontier Russian, English & Code Generation:** **`62.7 – 63.1 tok/s`** (accurate Russian history/Pushkin, physics, structured Python code, and crisp English!).
- **Real Unique Russian Wikipedia NIAH (`10%` depth, `PagedINT8BSACache` + `NoPE Mean-Key Flash-BSA`):**
  - **`32,768` (`dist = 29,492`):** **`HIT`** (`749281.`), **`49.0 tok/s`** decode, **`389 MB`** cache (`peak 32.48 GB`).
  - **`131,072` (`dist = 117,965`):** **`HIT`** (`749281.`), **`1.34 GB`** cache (`peak 33.41 GB`; micro-benchmarked `4.0 ms` total across all 10 attention layers!).
- **Live `TTT-Padé` on Frozen 4-Bit `35B-A3B` Brain:** updating ONLY **`0.39M`** FP32 `Butterfly-2 Padé MoE` params (`0.001%` of 35B, `D=2048` Metal kernel!) for `8` steps in **`1.90s`** slashed held-out Russian technical spec perplexity **`36.68 → 18.09` (`-50.7%`!)**.

### Showdown 20: **«Горыныч 35B-A3B» at `1,000,000` (`1M`) Tokens (`55.5 tok/s`, `HIT`) + `EAGLE/MTP-2` (`71.2 tok/s`)** ([`train_gorynych_35b_mtp.py`](train_gorynych_35b_mtp.py))

Upgraded `Qwen4SwitchGLU` with sorted `mx.gather_qmm` (`5.95×` faster MoE prefill: `13.03 → 2.19 ms` @ `T=2048`, lifting 35B prefill `3.3×` from `929 → 3,148 tok/s`!) + periodic buffer flush + `O(1)` Zero-Recompute cache rollback (`PagedINT8BSACache.rollback` + DeltaNet/PLE `step_history`) + scale-preserving `EAGLE/MTP-2` (`67 MB` BF16, 0 KV bytes):

| Benchmark on **«Горыныч 35B-A3B»** (Apple M5 Max `64 GB`) | Prefill (`O(L)`) | **Decode Speed** | Cache RAM (Peak UMA) | Result |
|---|---:|---:|---:|---|
| **`EAGLE/MTP-2` Speculative Decode** (`RU-Sci` / `RU-Code`, `K=1`) | `3,057 tok/s` | **`70.0` / `71.2 tok/s`** (`1.20×` / `1.17×`!) | `+0 B` KV (`67 MB` head) | `mean_accept = 1.35–1.56` |
| **Unique RU Wikipedia NIAH @ `400,000`** (`dist = 360,000`) | **`2,978 tok/s`** (`2.2m`) | **`58.1 tok/s`** | **`3.96 GB`** (`35.66 GB` peak) | 🏆 **`HIT`** (`749281.`) |
| **Unique RU Wikipedia NIAH @ `1,000,000` (`1M`!)** (`dist = 900,000`) | **`3,148 tok/s`** (`5.3m`!) | **`55.5 tok/s`** (`90%` full speed!) | **`9.82 GB`** (`41.51 GB` peak) | 🏆 **`HIT`** (`749281.`) |

### Showdown 21: **«Горыныч 35B-A3B v4» — Deep Joint Architectural Upgrades + 11 Metal Kernels (`5/5` Sweep over Stock `Qwen4-35B-4bit`!)** ([`train_gorynych_35b_v4.py`](train_gorynych_35b_v4.py), [`eval_gorynych_35b_v4.py`](eval_gorynych_35b_v4.py), [`serve_gorynych_35b.py`](serve_gorynych_35b.py))

Post-training architectural surgery directly on the 40-layer 35B-A3B brain (`grad_checkpoint=True`, peak `34.9–35.5 GB` out of `64 GB`, **zero-drift Step 0**, unified `gorynych_35b_v4_upgrades.safetensors`, loads in `3.5s` @ `29.23 GB` UMA):
1. **Upgrade #1 — `10,240×` Per-Expert Residual `Padé(3,2)-SwiGLU` + `4× Butterfly-2 Padé MoE`** (`640,704` FP32 params = `2.56 MB` across ALL 40 layers) + **11th Metal Kernel `fused_pade_swiglu_indexed_fast`** (single-launch indexed Padé-SwiGLU with zero gather copies).
2. **Upgrade #2 — `30× Residual DeltaProduct-2` (`Rank-2 SO(d)` Householder)** (`15.79M` params across ALL 30 DeltaNet layers, `0` extra `S` cache bytes, strictly positive `beta2 ∈ (0, 1.8)` guaranteeing `|1 - beta2| < 1`) + **10th Metal Kernel `single_step_delta2_fast`** (both Householder reflections in ONE read/write of `S`, `1.73×` faster -> lifts full `v4` base decode to **`56–59.3 tok/s`**!).
3. **Deep Joint 5-Domain Co-Training (`720` steps, `19m18s`, `16.43M` params, RU Wiki + EN FineWeb-Edu + Code + StateTrack + ChatML QA Anchors):** monotonic improvement across all domains (**RU PPL `10.79 → 6.81` [`-36.8%`]**, **EN PPL `13.20 → 9.71` [`-26.4%`]**, **Code PPL `3.71 → 2.49` [`-32.8%`]**, **StateTrack NLL `0.560 → 0.260` [`-53.6%`]**).
4. **Upgrade #3 — Live Weight-Space `TTT-Padé` (`1.38s`):** `Butterfly-2 Top-4L` (`394K` params) cuts unseen RU technical spec Val PPL **`19.72 → 9.38` (`-52.5%`)** with exact `0.0000` snapshot rollback.
5. **Upgrade #4 — True 1-Layer Causal GQA Attention `EAGLE-3` Draft Model (`Eagle3DraftModel`, `K=1..5`, `~1 KB/tok` KV):** **`65.2 tok/s` (`1.13×`, `exact=True`)** on `RU-Code` (`59.3 tok/s` base decode on `RU-Sci`).

| Configuration (`400` Zero-Shot IQ Qs + `40` StateTrack Tasks, M5 Max `64 GB`) | `ARC-E` (`100`) | `ARC-C` (`100`) | `PIQA` (`100`) | `HellaSwag` (`100`) | **`AVG-4 IQ`** | **`StateTrack` (`40×`)** |
|---|---:|---:|---:|---:|---:|---:|
| `Stock Qwen4-35B-A3B-4bit` | `85.0%` | `55.0%` | `84.0%` | `60.0%` | `71.00%` | `65.0%` (`nll 0.560`) |
| `Горыныч 35B-A3B v4 (Deep Joint + K10/11)` | **`86.0%`** (`+1.0%`) | `58.0%` (`+3.0%`) | **`87.0%`** (`+3.0%`) | **`66.0%`** (`+6.0%`) | **`74.25%`** (`+3.25%`) | `77.5%` (`+12.5%`, `nll 0.260`) |
| **«Горыныч 35B-A3B v4.5» (`+ Anchor KL`)** 🏆 | `84.0%` | 🏆 **`60.0%` (`+5.0%`!)** | **`87.0%`** (`+3.0%`) | **`66.0%`** (`+6.0%`) | 🏆 **`74.25%` (`+3.25%`!)** | 🏆 **`80.0%` (`+15.0%`!, `nll 0.212`)** |

- **Mathematical Falsification Ledger (`docs/GORYNYCH_MATH_SPEC.md`):** includes full proofs & falsification results for `V5-A` (Cartan–Dieudonné Givens `SO(d)` + 12th Metal kernel: exact `Isometry=9.54e-07`, `Block-WY==K12=2.21e-06`, falsified for frozen-donor post-training due to rotating `S` vs fixed `Q/K` basis), `V5-B` (`Anchor KL`: confirmed — `ARC-C 60%`, `StateTrack 80%`, `59.2–61.4 tok/s`, clean Russian), and `V5-C` (`Layer-39 EAGLE-3`: falsified on small `370K` data for `V=248K`).
- **End-to-End Long-Context & Live-Verified API:** `run_gorynych_35b.py --v4 --niah-lens 131072` scores **`HIT`** (`749281.`, `1.37 GB` cache, `34.13 GB` peak UMA), and all 5 endpoints of `serve_gorynych_35b.py` (`/v1/models`, `/v1/chat/completions` JSON & SSE, `/v1/ttt` [`0.71s`], `/v1/ttt/rollback` [`0.0` drift]) are verified live on M5 Max.

### Showdown 22: **From-Scratch Cartan–Dieudonné `Givens SO(d)` vs `DeltaNet` vs `DeltaProduct-2`** ([`bench_givens_so.py`](benchmarks/bench_givens_so.py), [`memory.py`](hydra_omega/memory.py), [`kernels.py`](hydra_omega/kernels.py))

Replaced `A^k` power-doubling with single-launch Metal forward-substitution `invert_unit_lower_tri_fast(M=24)` + fused Metal `wy_chunk_scan_fast(M=24)` + 12th Metal kernel `single_step_givens_delta_fast` (`7.58e-8` vs FP64; exact param match to `DeltaProduct-2` when `DK == DV`; **27/27 GPU invariants passed**, `NaN=0` even at `|theta| ~ pi`):

1. **Showdown 22A — Pure Non-Abelian `S_4` State-Tracking (`3L, D=128`, `0` Attention, trained ONLY on `L=32`, zero-shot `16×` extrapolation to `L=512`, `MuonAdamW lr=2e-3`):**

| Architecture (`0` Attention) | Params | `L=32` (tail) | `L=64` (tail) | `L=128` (`4×`) | **`L=256` (`8×`)** | **`L=512` (`16×`)** |
|---|---:|---:|---:|---:|---:|---:|
| `DeltaNet-Pos` ($\beta \in (0,1)$, Mamba/GLA) | `424K` | `23.0%` (`4.2%`) | `13.9%` (`4.4%`) | `8.9%` (`3.9%`) | `6.4%` (`4.1%`) | `5.4%` (`4.1%`) |
| `DeltaNet-HH1` (`nh=1`, Qwen3.5/4) | `424K` | `50.3%` (`23.7%`) | `37.4%` (`23.6%`) | `23.4%` (`4.6%`) | `13.7%` (`4.3%`) | `9.1%` (`4.1%`) |
| `DeltaProd-2` (`nh=2`, rank-2 reflections) | `524K` | `100.0%` (`100.0%`) | `99.1%` (`97.1%`) | `81.8%` (`46.5%`) | `48.8%` (`8.8%`) | `26.2%` (`4.0%`) |
| **`Givens-SO(d)` (12th Metal Kernel)** 🏆 | **`524K`** | **`100.0%` (`100.0%`)** | **`100.0%` (`100.0%`)** | **`100.0%` (`100.0%`)** | 🏆 **`99.1%` (`96.4%`!)** | 🏆 **`75.6%` (`29.7%`!)** |

2. **Showdown 22B — Real `45.4M` FineWeb-Edu LM (`16.4M` tok, `T=1024`, `2000` steps, `seed=2026`, `768 KB` `S` RAM):** `Givens-SO(d) Matched` reached `Val@1K = 4.3093 (ppl 74.39)`, `8K = 67.10`, `HS = 31.5%`, `AE = 34.0%`, `AC = 22.5%`, `PIQA = 52.5%`, `NIAH 2K = +6.001 (66.7%)`, trailing `DP-2 Matched` (`73.65 ppl`, `51.7k/540 tok/s`) and `Горыныч v2 DK=128` (`72.39 ppl`, `49.4k/610 tok/s`) at `35.9k/303 tok/s`. **Takeaway:** exact $SO(d)$ isometry dominates long-horizon symbolic state tracking (`99.1%` vs `48.8%` @ `8×`), while associative prose prefers wide keys (`DK=128`) or rank-2 writes (`DP-2`) — pointing directly to **hybrid** layer allocation for from-scratch `v5`.

### Showdowns 23 & 24: **Trig-Free Cayley $SO(2)$ (`100% @ 8×`, `97.3% @ 16×`), `Горыныч v5 Hybrid` & Nonlinear `Titans-MLP`** ([`titans_memory.py`](hydra_omega/titans_memory.py), [`bench_titans_mlp.py`](benchmarks/bench_titans_mlp.py))

1. **Showdown 23 — Cayley / Weierstrass Rational $SO(2)$ (`single_step_givens_cayley_fast`, default `givens_cayley=True`):** replaces `cos/sin` with `inv = 1/(1+t^2), 1-c = 2t^2*inv, s = 2t*inv` — **`1.288×` faster Metal kernel** (`25.8 → 20.1 µs` @ `H=32, D=128`), `Isometry = 1.91e-06` across `t ∈ [1e-6, 1e4]`, and **sweeps Trig `5/5`** on `S_4` & `Aff-Z8^2`: **`Hybrid-1L Cayley` hits `100.0%` (`100.0%` tail) at `8×` (`L=256`, `+22.4%` vs Trig) and `97.3%` (`90.3%` tail) at `16×` (`L=512`, `+64.8%` vs Trig!)**. On `45.35M` FineWeb-Edu (`16.4M` tok), **`Горыныч v5 Hybrid`** (`4× DeltaNet DK=128 + 2× Givens [L1,L5] + 2× BSA`, `-17%` `S` RAM) sets new 45M records on **`HellaSwag 34.0%`**, **`ARC-Challenge 26.0%`**, **`NIAH 2K +7.29 (86.7%)`**, and **`NIAH 8K +0.813 (66.7%, 2.7× vs v2)`** (`Val@1K = 73.55`, `44.7k/494 tok/s`).
2. **Showdown 24 — Nonlinear 2-Layer `Titans-MLP + Surprise Momentum` (`W_2 SiLU(W_1 k)` + Meta-Anchor Decay):**
   - **Overloaded MQAR (`96–128` KV pairs > `DK=32/64`, `2L, D=128`, 0 Attn):** `Titans-Mom (m=32)` (`361.8K`, `-12%` params vs `DeltaNet-2x`) hits **`80.9%` @ `96` pairs (`1.81×`) / `69.1%` @ `128` pairs (`2.02×`)**; **`Titans-2x (m=64 + Mom)`** (`378.1K`) hits **`94.7%` @ `64`, `88.4%` @ `96` (`1.98×`), `76.6%` @ `128` (`2.24×` vs `DeltaNet-2x 34.2%`, `3.19×` vs `DeltaNet-1x 24.0%`)** — with Surprise Momentum alone contributing **`+61.5%`** (`19.4% → 80.9%`)!
   - **`Горыныч v5 Trinity` (`44.89M`: `4× DeltaNet DK=128 + 1× Cayley Givens [L1] + 1× Titans-Mom [L5] + 2× BSA`):** beats both `v2` (`66.04`) and `Hybrid` (`66.33`) on **`8K` extrapolation (`ppl 65.69`)** and **`NIAH 4K @ 10%` (`+1.12`, `3.4×`)**, `ARC-C = 25.0%`, `NIAH 8K = 66.7% (+0.677)`.
3. **Showdown 25 — 13th Custom Apple Metal Kernel (`titans_chunk_scan_fast`, [`titans_kernels.py`](hydra_omega/titans_kernels.py)):** keeps all 4 fast-weight matrices `(W1, W2, M1, M2)` in GPU registers across all 64 chunks in ONE forward + ONE exact reverse-mode VJP launch (`12/12` grads exact, `max_grad_rel = 1.91e-03`, **`3.29×` faster** layer `32.28 → 9.81 ms` @ `B=8, H=8, T=1024, D=64`). Lifts `Overloaded MQAR` to `32.5s` (`1.43×` faster — faster than `DeltaNet-2x 33.0s`!) and accelerates **`Горыныч v5 Trinity`** to **`45.6k` train / `549.6 tok/s` decode** (`HellaSwag 34.0%`, `NIAH 512 +9.76 [93.3%]`, `NIAH 2K +6.58`, `Val@1K 74.90`). All-layer `Titans-MLP Full` (`6× Titans, 42.6M`, `31.1k/534.9 tok/s`, `Val@1K 80.58`) confirms `Titans` belongs as a dedicated nonlinear memory layer alongside fast linear `DeltaNet` and `Cayley SO(d)`.

### Showdown 26: **2026 Frontier Arena — «Горыныч v6 + mHC (14 Metal Kernels)» vs «DeepSeek-V4-Mini (`MLA + mHC + Engram`)»** ([`mhc.py`](hydra_omega/mhc.py), [`deepseek_v4_baseline.py`](hydra_omega/deepseek_v4_baseline.py), [`bench_deepseek_v4_arena.py`](benchmarks/bench_deepseek_v4_arena.py))

4-stream Sinkhorn–Knopp `mHC` on the Birkhoff polytope + **14th Custom Apple Metal Kernel** (`sinkhorn4` register-only Fwd + exact VJP `5.07e-7`, boosting `mHC` decode **`4.12×`** from `83.4 → 343.8 tok/s` and train to `37.6k tok/s`), head-to-head on exact same `16.4M` FineWeb-Edu (`T=1024`, `seed=2026`, `MuonAdamW`) and `S_4` (`16×`):

| 2026 Frontier Architecture | Active | `Val@1K` | `Val@4K` | **`Val@8K` (`8×`)** | **`LAMBADA` (`ppl`)** | **`NIAH 512 / 1K`** | **`S_4` `8×` / `16×`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V4-Mini` (`MLA+mHC+Engram`) | `48.95M` | `79.12` | `154.31` | `300.04` | `3.5%` (`2194.9`) | `86.7%` / `40.0%` | `5.1%` / `4.8%` |
| **`Горыныч v6 Hybrid + mHC`** 🏆 | **`45.56M`** (`-7%`) | 🏆 **`72.63`** | 🏆 **`72.89`** | 🏆 **`64.57`** (**`4.65×`!**) | `3.0%` (`1624.6`) | 🏆 **`100%`** / `53.3%` | 🏆 **`100.0%` / `93.4%`** |
| **`Горыныч v6 Trinity + mHC`** 🏆 | **`45.10M`** (`-8%`) | 🏆 **`72.68`** | **`73.55`** | **`65.19`** (**`4.60×`!**) | 🏆 **`6.5%` (`1414.9`!)** | 🏆 **`100%`** / 🏆 **`93.3%`** | — |

### Showdowns 27 & 28: **Honest Falsifications — `Thinking Machines Stiefel Manifold Muon` & BPE `H-Net` Dynamic Chunking** ([`muon.py`](hydra_omega/muon.py), [`hnet.py`](hydra_omega/hnet.py))

Head-to-head on exact same `16.4M` FineWeb-Edu (`T=1024`, `2000` steps, `seed=2026`):

| Variant | Active | Train / Decode | `Val@1K` | `Val@8K` | `LAMBADA` (`ppl`) | `NIAH 512 / 1K` | Outcome |
|---|---:|---|---:|---:|---:|---:|---|
| **`Горыныч v6 Trinity + mHC` (Standard `MuonAdamW`)** 🏆 | `45.10M` | `37.6k` / `343.8` | 🏆 **`72.68`** | 🏆 **`65.19`** | 🏆 **`6.5%` (`1414.9`)** | 🏆 **`100%` / `93.3%`** | **Champion** |
| **Showdown 27: `Stiefel Manifold Muon`** (`W ∈ s_0·Stiefel`) | `45.10M` | `34.2k` / `328.5` | `99.33` (`+26.65`) | `89.37` | `1.0%` (`4559.0`) | `100%` / `66.7%` | ❌ **Falsified** |
| **Showdown 28: `H-Net Gorynych v6 + mHC`** (`2E+6C@0.5T+2D`) | `44.98M` | 🏆 **`45.2k` / `471.0`** | `88.75` (`+16.12`) | `81.65` | `0.0%` (`5025.1`) | `73.3%` / `6.7%` | ❌ **Falsified (BPE)** |

- **Showdown 27 (`Stiefel Manifold Muon`):** Freezing all singular values of `W` to a constant init sphere `s_0` starves anisotropic spectrum & norm growth (`+26.65 ppl` worse, `-9%` slower); standard `MuonAdamW` (orthogonalized *steps*, unconstrained *weights*) stays default.
- **Showdown 28 (`H-Net` on BPE):** Exact `Causality = 0.00e+00`, exact `Prefill == T=1 0-FLOP-skip Decode` (`471.0 tok/s`, `+37%` faster than `v6+mHC`, `3.98×` faster than `DeepSeek-V4-Mini`), `+20%` faster train (`45.2k tok/s`) with 10 layers — **but** dropping `46%` of already-compressed BPE tokens blinds the Deep Core to needles (`NIAH 512/1K` drops to `73%/7%`, `+16.12 ppl` worse vs `v6 Hybrid + mHC`). Keep flat token-level `Горыныч v6 + mHC` for BPE models (`H-Net` reserved for raw byte-level research).

### Showdown 29: **Raw UTF-8 Byte-Level Arena on Canonical `enwik8` (`V=256`, ZERO Tokenizer!)** ([`hnet.py`](hydra_omega/hnet.py), [`bench_byte_hnet.py`](benchmarks/bench_byte_hnet.py))

Upgraded `H-Net` with exact `O(log M)` parallel Hillis–Steele **EMA Smoothing Dechunker** (`Fwd=4.77e-07, VJP=2.86e-06`) and multi-width `2E@256 + 10C@512[R=4.0] + 2D@256` hierarchy, head-to-head on `32.8 MB` canonical `enwik8` (`T=2048B`, `B=8`, `2000` steps, `seed=2026`, exact `~23.2M` active + `8.5M` Byte-PLE):

| Byte Model (`V=256`, `enwik8`, `32.8 MB`) | Active | Train `kB/s` (`t`) | Decode `B/s` (`skip`) | `BPB @ 2K` | `BPB @ 8K` | **`BPB @ 16K` (`8×`)** | **`Byte-NIAH 2K / 8K`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V4-Mini Byte` (`8L MLA+mHC+PLE`) | `23.35M` | `53.8 kB/s` (`609s`) | `195.0 B/s` (`0%`) | `1.4878` | `2.6819` | `2.9901` (collapse) | `44.4% (+4.31)` / `11.1% (-0.04)` |
| `H-Net Горыныч v6 Trinity + mHC Byte` (`14L, R=4`) | `23.26M` | 🏆 **`57.9 kB/s` (`566s`)** | 🏆 **`511.6 B/s` (`76.6%`!)** | `1.5966` | `1.5873` | **`1.5855`** | `11.1% (+0.67)` / `0.0% (+0.19)` |
| **`Горыныч v6 Hybrid + mHC Byte` (`8L` flat)** 🏆 | **`23.10M`** | `47.1 kB/s` (`696s`) | `150.7 B/s` (`0%`) | 🏆 **`1.3941`** | 🏆 **`1.3763`** | 🏆 **`1.3753`** (**`3.06×` ppl!**) | 🏆 **`88.9% (+6.68)`** / 🏆 **`33.3% (+2.62)`** |

- **Flat `Горыныч v6 Hybrid + mHC Byte`** crushes `DeepSeek-V4-Mini Byte` by **`-0.0937 bpb` @ `2K`** (passing `DeepSeek-V4`'s final BPB with `25%` fewer bytes & `14%` less wall-clock time!), **`-1.6148 bpb` @ `16K` (`8×`)**, and **`2×` `Byte-NIAH 2K` (`88.9%` vs `44.4%`)**.
- **`H-Net Byte`** learns organic EN (`4.00×`) & zero-shot RU (`4.31×`) morpheme chunks, trains fastest (`57.9 kB/s`), and decodes **`3.40×` faster (`511.6 B/s`, `76.6%` 0-FLOP Core skip)** with zero `16K` collapse (`1.5855 bpb`), but flat $O(T)$ `Горыныч v6` still wins BPB (`1.3941` vs `1.5966`) and NIAH (`88.9%` vs `11.1%`) because our linear-time backbone doesn't suffer the $O(T^2)$ bottleneck `H-Net` was built to fix.

### Showdown 30: **«Горыныч v6.5» — `ResFormer Value-Residual` + `x0_residual` + Joint `MTP-2` (Sub-70 `Val@1K` & `4.86×` @ `8K` vs `DeepSeek-V4-Mini`!)** ([`config.py`](hydra_omega/config.py), [`memory.py`](hydra_omega/memory.py), [`titans_memory.py`](hydra_omega/titans_memory.py), [`model.py`](hydra_omega/model.py))

Ablated on exact same `16.4M` FineWeb-Edu (`T=1024`, `2000` steps, `seed=2026`, `MuonAdamW`):

| 2026 Frontier Model | Active | `Val@1K` | `Val@2K` | `Val@4K` | **`Val@8K` (`8×`)** | **`LAMBADA` (`ppl`)** | **`NIAH 512 / 1K / 8K`** |
|---|---:|---:|---:|---:|---:|---:|---|
| `DeepSeek-V4-Mini` (`MLA+mHC+Engram`) | `48.95M` | `79.12` | `88.81` | `154.31` | `300.04` | `3.5%` (`2194.9`) | `86.7%` / `40.0%` / — |
| `Горыныч v6 Trinity + mHC` (Showdown 26) | `45.10M` | `72.68` | `77.75` | `73.55` | `65.19` | `6.5%` (`1414.9`) | `100%` / `93.3%` / `53.3% (+0.37)` |
| **30A: `v6.5 Trinity + mHC + VRes + x0`** (+51 floats!) 🏆 | **`45.10M`** | **`71.52`** | **`75.37`** | **`70.88`** | **`62.87`** | 🏆 **`6.5%` (`1147.1`!)** | 🏆 **`100% (+10.73)`** / `86.7% (+8.24)` / `60%` |
| **30B: `v6.5 Trinity + mHC + VRes + x0 + MTP-2`** 🏆🏆 | **`45.10M`** (`+3.15M`) | 🏆 **`69.64`** (**`-9.48`!**) | 🏆 **`74.17`** | 🏆 **`70.06`** | 🏆 **`61.76`** (**`4.86×`!**) | `4.5%` (`1366.0`) | 🏆 **`100%`** / 🏆 **`93.3%`** / 🏆 **`66.7% (+1.543!)`** |

- `VRes + x0` (+51 floats, `0` extra GEMMs) lifts `L5 Titans` (`λ=0.586`) and `L3/L7 BSA` (`λ=0.523/0.451`), cutting `-1.16 ppl @ 1K`, `-2.32 ppl @ 8K`, and `-268 ppl` on `LAMBADA` (`1147.1`).
- Stacking **Joint `MTP-2`** shatters the **sub-70 `Val@1K` barrier (`69.64`)**, surpasses `DeepSeek-V4-Mini` (`79.12`) with **`25%` less data** (`78.12` @ step 1500), hits all-time **`8K = 61.76` (`4.86×` vs `DeepSeek-V4-Mini`)** and **`NIAH 8K = +1.543`**, plus **`1.48×` 100% bit-exact Speculative Decoding (`acc=1.95, exact=True`)**.

### Showdown 31: **«Горыныч v7» — `Allen-Zhu Canon-AC` (`69.04 @ 1K`, `HS 34.5%`, `LAMBADA 1114.2`, `390.5 tok/s` SpecDecode) & `Sparse Padé-MoE` Scaling** ([`model.py`](hydra_omega/model.py), [`config.py`](hydra_omega/config.py))

Ablated on exact same `16.4M` FineWeb-Edu (`T=1024`, `2000` steps, `seed=2026`, `MuonAdamW`):

| 2026 Frontier Model | Active | Train / Decode | `Val@1K` | `Val@2K` | `Val@4K` | **`Val@8K` (`8×`)** | **`HellaSwag`** | **`LAMBADA` (`ppl`)** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V4-Mini` (`MLA+mHC+Engram`) | `48.95M` | `38.1k` / `118.4` | `79.12` | `88.81` | `154.31` | `300.04` | `31.0%` | `3.5%` (`2194.9`) |
| `Горыныч v6.5` (`+VRes+x0`, 30A) | `45.10M` | `35.7k` / `264.3` | `71.52` | `75.37` | `70.88` | `62.87` | `31.5%` | `6.5%` (`1147.1`) |
| **31A: `Горыныч v7-Canon` (`+Canon-AC`, no MTP)** 🏆🏆 | **`45.12M`** | **`31.9k`** / `272` | 🏆 **`69.04`** (**`-10.08`!**) | `73.98` | 🏆 **`68.89`** | 🏆 **`61.32`** (**`4.89×`!**) | 🏆 **`34.5%`!** | 🏆 **`6.5%` (`1114.2`!)** |
| **31B: `Горыныч v7 Sparse Padé-MoE` (`90M-A45M`)** | `45.84M` (`89.9M`) | `27.9k` / `202.7` | `75.37` | `80.54` | `75.54` | `66.44` | `29.5%` | `5.0%` (`1506.6`) |
| **31C: `Горыныч v7 + MTP-2` (`SpecDecode 390.5!`)** 🏆 | **`45.12M`** (`+3.15M`) | `25.4k` / 🏆 **`390.5*`** | 🏆 **`69.06`** | 🏆 **`72.77`** | `69.26` | 🏆 **`61.32`** (**`4.89×`!**) | `32.5%` | `5.0%` (`1196.5`) |

- **`Canon-AC` (`31A`, `+0.02M` params)** drops `-2.48 ppl` WITHOUT MTP (`69.04 @ 1K`, `68.89 @ 4K`, `61.32 @ 8K`), sets all-time **`HellaSwag 34.5%`** (above `GPT-2 124M 31.1%` & `128M 34.4%`) and **`LAMBADA 1114.2`**, and passes `DeepSeek-V4-Mini` (`79.12`) already at step 1500 (`77.38` in `396s` vs `430s`).
- **`31C (+MTP-2)`** adds **`390.5 tok/s` (`1.42×`, `K=2, acc=2.69/3`, `exact=True` — `3.30×` faster decode than `DeepSeek-V4-Mini`!)** and `Val@2K = 72.77`. `31B` (`90M-A45M` Sparse Padé-MoE, `ARC-E 38.5% / PIQA 53.0%`) confirms dense `SharedDenseFFN + Butterfly-2 Padé MoE` wins below `~200M` tokens.

### Showdown 32: **`Inkling 2 Mini` Meets «Горыныч v7» — `Block AttnRes` + Zero-Init Cross-Pass Looped Core (`68.60 @ 1K`, `61.04 @ 8K`, `HS 35.5%`, `LAMBADA 1038.7`)** ([`model.py`](hydra_omega/model.py))

Ablated on exact same `16.4M` FineWeb-Edu (`T=1024`, `2000` steps, `seed=2026`, `MuonAdamW`):

| 2026 Frontier Model | Active | Train / Decode | `Val@1K` | `Val@2K` | **`Val@8K` (`8×`)** | **`HellaSwag`** | **`LAMBADA` (`ppl`)** | **`NIAH 512 / 2K`** |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `DeepSeek-V4-Mini` (`MLA+mHC+Engram`) | `48.95M` | `38.1k` / `118.4` | `79.12` | `88.81` | `300.04` | `31.0%` | `3.5%` (`2194.9`) | `86.7%` / — |
| `Горыныч v7` (`31A`, 8L flat) | `45.12M` | `31.9k` / `272` | `69.04` | `73.98` | `61.32` | `34.5%` | `6.5%` (`1114.2`) | `100% (+9.98)` / `73.3%` |
| **32A: `v7 + Block AttnRes`** (8L flat) 🏆 | **`45.13M`** | **`32.6k`** / `259.5` | **`69.00`** | `73.92` | `61.40` | `34.0%` | 🏆 **`6.5%` (`1038.7`!)** | `100% (+10.33)` / **`80% (+6.56)`** |
| **32B: `v7 Inkling-Looped`** (`12L` из `8L`) 🏆🏆 | **`45.39M`** | `20.9k` / `86.2` | 🏆 **`68.60`** (**`-10.52`!**) | 🏆 **`73.44`** | 🏆 **`61.04`** (**`4.92×`!**) | 🏆 **`35.5%`!** | `6.0%` (`1168.0`) | 🏆 **`100% (+11.21)`** / **`80%`** |

- On flat 8L (`32A`), `4-stream mHC` subsumes `AttnRes` (`g → 0`), hitting `Val@1K = 69.00` and all-time **`LAMBADA = 1038.7`** (`2.11×` lower ppl than `DeepSeek-V4-Mini`) at `32.6k tok/s`.
- In **Inkling-Looped `12L` (`32B`)**, `AttnRes` activates inside the looped core (`g = -0.34..-0.19`) alongside `InklingGate = 0.083`, smashing **`Val@1K = 68.60`**, **`Val@8K = 61.04` (`4.92×` vs `DeepSeek-V4-Mini`)**, **`HellaSwag = 35.5%`**, and **`NIAH 512 = +11.21`** with `O(1)` looped state (trade-off: `1.56×` slower train `20.9k` vs flat `32.6k`).

All **39/39 GPU invariants** pass.
