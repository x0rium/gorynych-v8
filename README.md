# Горыныч v7 / HYDRA-Ω

**L2-Cache-First Post-Transformer LLM & `1,000,000`-Token Apple Silicon Engine** built on MLX + **14 custom fused Apple Metal GPU kernels**:  
**`DeltaNet (DK=128)`** + **Trig-Free Cayley `Givens SO(d)`** + **Nonlinear `Titans-MLP` + Surprise Momentum** + **Pre-RoPE `NoPE INT8 Flash-BSA`** + **4-Stream Sinkhorn–Knopp `mHC`** + **`ResFormer Value-Residual`** + **`Allen-Zhu Canon-AC`** + **Layer-2 `PLE`** + **Zero-Matrix `Butterfly-2 Padé MoE`** + **Optional `Inkling` Cross-Pass Looped Core & `MTP-2` Speculative Decoding** + **`MuonAdamW`**.

- **Canonical Math & Kernel Spec:** [`docs/GORYNYCH_V7_SPEC.md`](docs/GORYNYCH_V7_SPEC.md)
- **Full 32-Showdown Experimental & Falsification Ledger:** [`docs/SHOWDOWNS.md`](docs/SHOWDOWNS.md)
- **Implementation Guide & Benchmarks:** [`omega/README.md`](omega/README.md)

---

## Verified 2026 Frontier Results (Single Apple M5 Max, 16 MB L2, 64 GB UMA)

### 1. From-Scratch 2026 Frontier Arena (`45M` Active, `16.4M` FineWeb-Edu, `T=1024`, `seed=2026`, `MuonAdamW`)

| Architecture | Active | Train / Decode | `Val@1K` | `Val@4K` | **`Val@8K` (`8×`)** | **`HellaSwag`** | **`LAMBADA` (`ppl`)** | **`S_4` `8× / 16×`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V4-Mini` (`MLA + mHC + Engram`) | `48.95M` | `38.1k` / `118.4` | `79.12` | `154.31` | `300.04` (collapse) | `31.0%` | `3.5%` (`2194.9`) | `5.1%` / `4.8%` |
| **`Горыныч v7`** (flat 8L, `+VRes + Canon-AC`) 🏆 | **`45.12M`** (`-8%`) | **`32.6k`** / `260–390*` | **`69.00`** (`-10.12`) | 🏆 **`68.89`** | **`61.32`** (`4.89×`) | `34.5%` | 🏆 **`6.5%` (`1038.7`)** | 🏆 **`100%` / `97.3%`** |
| **`Горыныч v7 Inkling-Looped`** (`12L` from `8L`) 🏆 | **`45.39M`** (`-7%`) | `20.9k` / `86.2` | 🏆 **`68.60`** (`-10.52`) | `69.40` | 🏆 **`61.04`** (**`4.92×`!**) | 🏆 **`35.5%`** | `6.0%` (`1168.0`) | — |

*\*`390.5 tok/s` with 100% bit-exact `MTP-2` Speculative Decoding (`1.42×`, `acc = 2.69/3`, `3.30×` faster than `DeepSeek-V4-Mini`).*

### 2. Zero-Tokenizer Raw UTF-8 Byte Arena (`enwik8`, `V=256`, `32.8 MB`, `23.2M` Active)
- **`Горыныч v6 Hybrid + mHC Byte`** crushes `DeepSeek-V4-Mini Byte` by **`-0.0937 bpb` @ `2K` (`1.3941` vs `1.4878`)**, improves monotonically to **`1.3753 bpb` @ `16K` (`8×`, vs `DeepSeek-V4` collapse `2.9901` = `3.06×` lower byte-ppl!)**, and doubles **`Byte-NIAH 2K` (`88.9%` vs `44.4%`)**.
- **`H-Net Byte`** (`14L, R=4.0`, exact `O(log M)` parallel EMA) achieves `57.9 kB/s` train and **`511.6 B/s` streaming decode (`3.40×` faster via `76.6%` 0-FLOP Core skip)** with organic EN (`4.00×`) & zero-shot RU (`4.31×`) morpheme chunking.

### 3. `1,000,000`-Token (`1M`) Surgical Metal Transplants (`omega/transplants/`)
- **«Горыныч 35B-A3B v4.5»** (`4-bit`, `3B` active, `29.2 GB` UMA): **`1,000,000`** real Russian Wikipedia NIAH **`HIT @ 55.5 tok/s`** (`9.82 GB` KV cache); sweeps stock `Qwen4-35B-4bit` on 400 Zero-Shot IQ + 40 StateTrack (`AVG-4 IQ 71.0% → 74.25%`, `ARC-C 55% → 60%`, `StateTrack 65% → 80%`); live `TTT-Padé` (`0.71–1.38s`, `-52.5%` unseen spec PPL, `0.0000` rollback); live OpenAI-compatible FastAPI server (`omega/transplants/serve_gorynych_35b.py`).
- **«Горыныч-0.65B»** (`BF16`): **`1,000,000`** Russian Wikipedia NIAH **`HIT @ 160.8 tok/s`** (`5.87 GB` KV cache).

---

## Repository Layout

```text
hydra-uma/
├── README.md                  # Project overview & headline benchmarks
├── docs/
│   ├── GORYNYCH_V7_SPEC.md    # Canonical mathematical & 14-Metal-kernel specification
│   ├── SHOWDOWNS.md           # Complete Showdowns 1–32 experimental & falsification ledger
│   └── archive/               # Phase-1 C/AMX design notes
├── omega/                     # Active Apple Silicon MLX + 14 Custom Metal GPU Kernels
│   ├── hydra_omega/           # Pure from-scratch «Горыныч v7» package
│   ├── transplants/           # Surgical Qwen3.5 (0.65B) & Qwen4 (35B-A3B v4.5) Metal transplants
│   ├── benchmarks/            # Active 2026 frontier benchmarks (+ archive/ for early runs)
│   ├── tests/                 # 40 strict GPU mathematical, causality & Metal VJP invariants
│   └── train*.py / eval_iq.py / generate.py
└── archive/
    └── phase1_c/              # Archived Phase-1 pure-C / AMX research prototypes
```

## Quickstart

```bash
cd omega
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx numpy tiktoken tokenizers pyarrow requests

# 1. Verify all 40 GPU mathematical & Metal kernel invariants
.venv/bin/python tests/test_invariants.py

# 2. Run 2026 Frontier Arena (Gorynych v7 vs DeepSeek-V4-Mini)
.venv/bin/python benchmarks/bench_deepseek_v4_arena.py --part a --variants gorynych_v7_canon --steps 2000

# 3. Train & evaluate from-scratch 125M model on FineWeb-Edu
.venv/bin/python fetch_iq_data.py --shards 2
.venv/bin/python train_125m.py --tokens-m 50.0 --batch 8 --seq-len 1024
.venv/bin/python eval_iq.py checkpoints/fineweb_edu/hydra_v6_128m.safetensors --limit 800 --niah

# 4. Run «Горыныч 35B-A3B v4.5» chat, OpenAI API server, or 1M RU Wiki NIAH
.venv/bin/python transplants/run_gorynych_35b.py --v4 --chat
.venv/bin/python transplants/serve_gorynych_35b.py --v4 --port 8000
```
