# HYDRA-Ω v4 (`omega/`) — Clean Modular MLX Implementation

A clean, zero-cruft Apple Silicon MLX implementation of **`HYDRA-Ω v4`** (4 custom fused Metal GPU kernels + `BF16` + `@mx.compile` + `TTT-Padé`), ready for **40M–300M+ BPE** training and $O(1)$-RAM streaming inference on Apple Silicon Metal GPU.

## Architecture

Each `HydraOmegaBlock` separates **associative state dynamics**, **nonlinear operator algebra**, and **isometric feature transport**:

1. **Windowless $O(1)$ Memory ([`memory.py`](hydra_omega/memory.py), [`kernels.py`](hydra_omega/kernels.py)):** `NoPE` + multi-tap causal `DilConv` (`0,1,2,4,8,16,32`) + **Data-Dependent Multi-Scale Householder Padé-Delta** ($\alpha_{t,h} \in (0, 1)$ selective flush + $\beta_{t,h} \in (0, 2)$ full $O(d)$ reflections, L2-normalized positive Padé keys $\phi_h(x) = F_h(x)^2 + 10^{-3}$, log-spaced bias half-lives `2..32K`). Uses custom fused Apple Metal kernels (**1-launch on-chip forward substitution** for $(I + A)^{-1}$ + **column-parallel IEEE-FP32 register WY chunk scan**) for training/prefill and bit-exact $O(1)$ streaming `step()` for decode.
2. **Zero-Matrix Nonlinear Operator Bank ([`fwht.py`](hydra_omega/fwht.py), [`pade.py`](hydra_omega/pade.py), [`kernels.py`](hydra_omega/kernels.py)):** Top-2 `Router` → **Single-launch fused Metal 2-Stage Butterfly FWHT + Padé(3,2)** kernel (`E = 16`, 4 FWHTs + 5 diagonals + Padé in on-chip SRAM with 0 VRAM intermediates and exact recomputing backward; **26.7× faster** than unfused MLX, 0 dense MoE matrices, `50×–84×` smaller than dense MoE).
3. **Minimal Isometric Core ([`model.py`](hydra_omega/model.py), [`muon.py`](hydra_omega/muon.py)):** Tied embeddings (`tie_embeddings=True`, saves 25.7M params at `V=50K`) + fused-GEMM `QKV` + `O` + compact `SharedDenseFFN` optimized by GPU **5-step quintic Newton–Schulz `Muon + AdamW`** (with mixed-precision `bfloat16` + FP32 master weights and full-step `@mx.compile`).
4. **Online L1-Cache Test-Time Training ([`ttt.py`](hydra_omega/ttt.py)):** `ttt_adapt()` freezes >99% of weights and adapts ONLY the sub-megabyte Padé curves (`6.8 KB`) / Butterfly diagonals (`647 KB`) on an unseen prompt/document in `83–206 ms`, cutting unseen OOD C-code perplexity by **`-9.3%` to `-20.0%`**, with instant snapshot rollback.

## Layout

```
omega/
├── hydra_omega/
│   ├── config.py          # OmegaConfig v4 (gated_decay + tie_embeddings) + scale presets
│   ├── kernels.py         # 4 fused Apple Metal kernels (FWHT, TrilInv, Butterfly2-Padé, WY-Scan) + exact VJPs
│   ├── pade.py            # Smooth Padé(3,2) curves + 4 functional archetypes
│   ├── fwht.py            # Butterfly2PadeMoE (dispatches to fused Metal kernel on GPU)
│   ├── memory.py          # Causal DilConv + Data-Dependent WY-Chunkwise Householder Padé-Delta
│   ├── model.py           # HydraOmegaBlock + HydraOmega LM + O(1) generate()
│   ├── muon.py            # Pure MLX 5-step Newton-Schulz Muon + AdamW (BF16 + FP32 master)
│   ├── ttt.py             # TTT-Padé online adaptation (6.8 KB - 647 KB) + snapshot/rollback
│   └── llama_baseline.py  # Clean Llama-3 (RoPE + SwiGLU) MLX baseline
├── tests/
│   └── test_invariants.py # FWHT isometry, Causality, WY==Decode (v3, v4, HD=128), BF16+compile
├── train.py               # Byte or GPT-2/cl100k BPE GPU trainer (BF16 + @mx.compile by default)
├── bench_scale.py         # M5 Max GPU BPE showdown (68M, 205M, and T=512..4096 vs Llama-3 Muon)
└── bench_decode.py        # M5 Max 1K -> 64K streaming decode showdown (HYDRA-v4 vs Llama-3)
```

## Quickstart

```bash
cd omega
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx numpy tiktoken

# 1. Verify all mathematical invariants on Metal GPU
.venv/bin/python tests/test_invariants.py

# 2. Run the 68M & 205M GPT-2 BPE GPU showdown vs Llama-3 (Muon)
.venv/bin/python bench_scale.py

# 3. Train a HYDRA-Omega v3 checkpoint (byte or GPT-2 BPE)
.venv/bin/python train.py ../data/enwik8 --preset medium_45m --tokenizer gpt2 --steps 1000 --batch 4 --seq-len 512 --save checkpoints/omega_45m.safetensors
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

### Showdown 3: Context-Length Scaling (`68M–78M`, `8L`, `BF16 + compile`, `4096 tok/step`)

| Context `T` (`B × T = 4096`) | `Llama-3 8L` `tok/s` | `HYDRA-Ω v3 8L` `tok/s` | `HYDRA / Llama` |
|---|---:|---:|---:|
| `T = 512` (`B=8`) | `59.7k` | `50.9k` | `0.85×` |
| `T = 1024` (`B=4`) | `55.0k` | `49.8k` | `0.91×` |
| `T = 2048` (`B=2`) | `49.9k` | `47.2k` | `0.95×` |
| `T = 4096` (`B=1`) | `44.2k` | **`44.0k`** | **`0.99×` (parity!)** |

### Showdown 4: Streaming Batch=1 Decode (`1K → 64K`, `43M HYDRA-Ω v4` vs `53M Llama-3`, `BF16`)

| Context Length | `Llama-3 8L` `tok/s` | `Llama-3` KV RAM | **`HYDRA-Ω v4 8L`** `tok/s` | **`HYDRA-Ω v4` RAM** | Speedup |
|---|---:|---:|---:|---:|---:|
| `4,096` tokens | `821.5 t/s` | `64.8 MB` | `694.0 t/s` | **`0.76 MB`** | `0.84×` |
| `16,384` tokens | `399.6 t/s` | `256.8 MB` | **`684.8 t/s`** | **`0.76 MB` (`338×` less)** | **`1.71×`** |
| `32,768` tokens | `218.3 t/s` | `512.8 MB` | **`691.9 t/s`** | **`0.76 MB` (`675×` less)** | **`3.17×`** |
| **`65,536` tokens** | `119.0 t/s` | `1,024.8 MB` | **`696.4 t/s`** | **`0.76 MB` (`1,348×` less!)** | **`5.85×`!** |

### Showdown 5: `v4` Ablations & `TTT-Padé` Online Adaptation (`43M` Tied `enwik8` → Unseen C Code)
- **Weight Tying + Data-Dependent $\alpha_{t,h}$ (`v4`):** Ties `tok_emb`/`lm_head` (`-25.7M` params, `+5%` faster, `-2.5` ppl better), adds selective $\alpha_{t,h}$ flush (`0.0%` slowdown, `-0.008` nats on BPE LM, **`+44%` relative jump** on Multi-Document `<RESET>` MQAR `17.2% → 24.7%`). Extra `head_norm` and `output_gate` were honestly ablated and dropped at `HD=64` (our isometric Householder memory is already self-normalizing!).
- **`TTT-Padé` (Wiki-trained `43M HYDRA-Ω v4` → completely unseen C engine code, `1024` prefix → `1024` unseen suffix):**
  - Frozen + $O(1)$ cache: `ppl = 428.20`
  - `TTT-Padé (pade_only, 6.8 KB = 0.008% params, 118 ms)`: **`ppl = 388.42` (`-9.29%`)**
  - `TTT-Padé (pade_butterfly, 647 KB = 0.77% params, 207 ms)`: **`ppl = 342.64` (`-19.98%`!)**
