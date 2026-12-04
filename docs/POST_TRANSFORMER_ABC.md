# Post-Transformer Experiments A, B, and C: Empirical Findings & Honest Limits

**Hardware:** Apple M5 Max (16 MB L2, 64 GB UMA) — Pure C + Apple `Accelerate` AMX + ARM64 NEON  
**Reproducible Harness:** [`engine/research_abc.c`](../engine/research_abc.c) (`make build/research-abc && ./build/research-abc`)  
**Engine Primitives:** [`engine/hydra_model.h`](../engine/hydra_model.h), [`engine/hydra_model.c`](../engine/hydra_model.c)

All 4 new engine modes passed full mathematical verification (`Causality = 0.00e+00`, `Prefill == Decode <= 6.52e-09`, exact 21-probe analytical vs finite-difference `GradCheck = 0.0059–0.0128`):
- Deep-Loop `1L × K=6` (`GR-KAN + GLA-Padé`)
- Zero-Matrix `FWHT + ReLU²` (`HYDRA_KAN_FWHT_RELU2`)
- Pure Zero-Dense-FFN `FWHT + Padé` (`HYDRA_KAN_FWHT_PADE`, `gpu_h = 0`)
- Multi-Scale Streaming NoPE (`gla_multiscale = 1`, `no_pos_emb = 1`, `gla_kan = 1`)

---

## Experiment A — Isometric Neural CPU (Deep Weight-Tied Loops `K = 1..8`)

**Hypothesis:** Under isometric optimization (`Muon`), a single physical layer (`1.25M` weights: `GR-KAN + GLA-Padé`) can iterate for `K = 1, 2, 4, 8` ticks without spectral collapse, whereas `AdamW` destabilizes deep weight-tied recurrence.

### A1. Real-Data Tick Scaling on `enwik8` (2 MB slice, 600 steps, batch 8)

| Model (`1L` core = `1.25M` params) | Val Loss | `bpb` | `ppl` | Train `tok/s` | Final Bus `RMS / StableRank` |
|---|---:|---:|---:|---:|---:|
| `HYDRA-CPU 1L × K=1` (`Muon`) | `1.6220` | `2.340` | `5.06` | `119.5k` | `0.94 / 2.3` |
| **`HYDRA-CPU 1L × K=2` (`Muon`)** | **`1.5587`** | **`2.249`** | **`4.75`** | `86.1k` | `1.11 / 3.2` |
| `HYDRA-CPU 1L × K=4` (`Muon`) | `1.5671` | `2.261` | `4.79` | `58.1k` | `1.67 / 3.3` |
| `HYDRA-CPU 1L × K=8` (`Muon`) | `1.5628` | `2.255` | `4.77` | `33.7k` | `2.13 / 3.3` |
| `HYDRA-CPU 1L × K=8` (`AdamW` ablation) | `2.4599` | `3.549` | `11.70` | `41.2k` | **`13.63 / 1.9` (collapse)** |

### A2. Multi-Hop Pointer Chasing (`H=1..6`, masked answer loss, 600 steps @ `T=256`)

| Model (masked 1-query loss, no elimination) | Params | Masked Loss | Bus `RMS` @ tick 8 | Bus `StableRank` @ tick 8 |
|---|---:|---:|---:|---:|
| `Llama-3 4L Dense` (`Muon`) | `4.43M` | `1.29` | — | — |
| `HYDRA-CPU 1L × K=1` (`Muon`) | `1.25M` | `1.30` | — | — |
| `HYDRA-CPU 1L × K=2` (`Muon`) | `1.25M` | `1.26` | — | — |
| `HYDRA-CPU 1L × K=4` (`Muon`) | `1.25M` | `1.22` | — | — |
| **`HYDRA-CPU 1L × K=8` (`Muon`)** | **`1.25M`** | **`1.17`** | `12.22` | `1.2` |
| `HYDRA-CPU 1L × K=8` (`AdamW` ablation) | `1.25M` | **`2.31` (chance)** | **`54.56`** | **`1.0` (rank-1 collapse)** |

### Takeaways & Honest Limits (Exp A)
- **Confirmed:** `Muon` induces a sharp phase transition in deep weight-tied looping. At `K=8`, `AdamW` collapses catastrophically on **both** `enwik8` (`ppl 11.70` vs `4.77`, `RMS 13.63`) and pointer chasing (`Loss 2.31` / chance `10%`, `RMS 54.56`, rank `1.0`), whereas `Muon` keeps the 8-tick bus well-conditioned and trainable.
- **Confirmed:** Doubling ticks `K=1 → K=2` on the exact same `1.25M` physical layer gives a `-6.1%` ppl jump on `enwik8` (`5.06 → 4.75`) at `86.1k tok/s`.
- **Honest limit:** On a single `1L` physical core, `enwik8` quality saturates beyond `K=2` (`4.75 → 4.79 → 4.77`), and on uncurriculated single-token terminal-supervision pointer chasing (`A-Pure`, 1500 steps @ `T=64`), **all** architectures (including 4L `Llama-3` and 8-tick `RoPE` loops) plateau at the `log(3) ≈ 1.17` in-problem digit-filtering minimum without curriculum or intermediate-hop supervision.

---

## Experiment B — Free Geometry (Zero-Matrix Walsh–Hadamard `FWHT` + `Padé`)

**Hypothesis:** If dense MoE matrices (`ew1: 64×256`, `ew2: 256×64` = `8.00 MB`) primarily provide orthogonal mixing while Padé curves carry the nonlinear algebra, replacing them with a **0-byte Fast Walsh–Hadamard Transform (`FWHT`, $O(D \log D)$)** in an Orthogonal–Diagonal–Orthogonal (ODO) block:
$$z = H(s_{1,e} \odot x), \qquad a = \text{Padé}_e(z), \qquad y = s_{3,e} \odot H(s_{2,e} \odot a)$$
cuts expert weights by **`41.4×`** (`8.00 MB → 198 KB`) while keeping full hidden width $D=256$ and unit condition number ($\kappa=1$) from step 0.

### B1. `enwik8` (2 MB, 600 steps, batch 8, Muon)

| Architecture | Total Params | Expert Bytes | Val Loss | `bpb` | `ppl` | Train `tok/s` | FP32 Decode `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. `Dense ReLU² MoE` (baseline) | `4.42M` | `8.00 MB` | `1.5067` | `2.174` | `4.51` | `46.1k` | `6.3k` |
| 2. `Dense GR-KAN Padé + GLA-P` | `4.42M` | `8.01 MB` | **`1.4991`** | **`2.163`** | **`4.48`** | `45.5k` | `6.5k` |
| 3. `FWHT (0-mat) + ReLU² MoE` | `2.37M` | `192.0 KB` | `1.5174` | `2.189` | `4.56` | `50.6k` | `6.8k` |
| **4. `FWHT (0-mat) + Padé MoE`** | **`2.37M`** (`-46%`) | **`198.0 KB` (`41.4×` smaller)** | **`1.5149`** | **`2.186`** | **`4.55`** (`+1.5%`) | **`48.4k`** | **`6.8k`** |
| 5. `Pure FWHT + Padé (gpu_h=0!)` | **`1.32M`** (`-70%`) | `198.0 KB` (0 dense FFN!) | `1.5964` | `2.303` | `4.94` | **`68.5k`** | **`12.5k` (`2.0×`)** |

### B2. `code_corpus.txt` (237 KB, 500 steps, batch 8, Muon)

| Architecture | Total Params | Expert Bytes | Val Loss | `bpb` | `ppl` | Train `tok/s` | FP32 Decode `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. `Dense ReLU² MoE` (baseline) | `4.42M` | `8.00 MB` | `1.6227` | `2.341` | `5.07` | `44.6k` | `6.3k` |
| 2. `Dense GR-KAN Padé + GLA-P` | `4.42M` | `8.01 MB` | `1.6276` | `2.348` | `5.09` | `44.2k` | `6.4k` |
| 3. `FWHT (0-mat) + ReLU² MoE` | `2.37M` | `192.0 KB` | `1.6039` | `2.314` | `4.97` | `50.5k` | `7.0k` |
| **4. `FWHT (0-mat) + Padé MoE`** 🏆 | **`2.37M`** (`-46%`) | **`198.0 KB` (`41.4×` smaller)** | **`1.5685`** | **`2.263`** | **`4.80` (`-5.7%`)** | **`48.2k`** | **`6.7k`** |
| 5. `Pure FWHT + Padé (gpu_h=0!)` | **`1.32M`** (`-70%`) | `198.0 KB` (0 dense FFN!) | **`1.5965`** | **`2.303`** | **`4.94`** | **`68.3k`** | **`12.3k` (`1.95×`)** |

### Takeaways (Exp B)
- **Deleting `7.80 MB` of dense MoE matrices (`41.4×` smaller experts, `-46%` total model weights)** costs only **`+0.0158 nats` (`+1.5%` ppl)** on `enwik8` while running **faster** in both training and FP32 decode — and **beats** the `4.42M` dense baseline by **`-5.7%` ppl** on the smaller code corpus due to stronger isometric regularization.
- **`Padé` beats `ReLU²` on top of `FWHT` in both domains** (`1.5685` vs `1.6039` on code; `1.5149` vs `1.5174` on `enwik8`).
- Deleting the shared dense FFN too (`gpu_h = 0`, `1.32M` total — **zero dense FFN matrices anywhere**) doubles decode speed to **`12.5k tok/s`** and still beats dense `4.42M` on code, while showing a clean `+0.097` nat capacity gap on high-entropy `enwik8` prose.

---

## Experiment C — Pure $O(1)$ Multi-Scale Sharp Memory (`256 → 8192` Zero-Shot Recall)

**Hypothesis:** Pure $O(1)$ linear attention fails long-range recall for two separate, fixable reasons:
1. Default decay ceilings ($\alpha \le 0.97$, half-life $\le 23$) mathematically erase memories beyond ~150 tokens, and learned absolute `pos_emb` breaks length extrapolation.
2. Even with slow decay, a flat `ELU+1` kernel (`22×` contrast) is drowned out by thousands of distractor tokens accumulating in the normalizer $Z_t$.

**Protocol:** Train strictly on **`T = 256`** (600 steps, Muon, masked recall loss on 4 random `(2-char key = digit)` pairs separated by variable real C/Rust code distractors, chance = `10.0%`). Then evaluate **zero-shot streaming extrapolation** via `hydra_decode_step` up to **`L = 8192` bytes (`32×` beyond training length!)**.

| Model (trained strictly @ `T=256`) | RAM @ 8K | `L=128` | `L=256` | `L=512` | `L=1024` | `L=2048` | **`L=4096`** | **`L=8192`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `Default GLA` (`ELU`, $d \le 0.97$) | `264 KB` | `8.3%` | `12.5%` | `7.3%` | `6.2%` | `7.3%` | `7.8%` | `7.8%` |
| 2. `MultiScale + ELU + NoPE` | `264 KB` | `56.2%` | `50.0%` | `62.5%` | `62.5%` | `49.0%` | `39.1%` | **`21.9%`** |
| **3. `MultiScale + Padé + NoPE` (Pure $O(1)$!)** 🏆 | **`264 KB`** | `55.2%` | `55.2%` | `55.2%` | `57.3%` | `53.1%` | **`50.0%`** | **`39.1%`** |
| 4. `Hybrid 3:1` (1-in-4 RoPE KV-cache) | `16.4 MB` | `62.5%` | `58.3%` | `56.2%` | `57.3%` | `55.2%` | `46.9%` | `40.6%` |

### Direct Mechanistic Cause (Learned GLA Head Telemetry)
- `MultiScale + ELU` is stuck at fixed **`22×`** contrast across all heads — by `L = 4096..8192`, real code distractors swamp $Z_t$ and recall collapses (`62.5% → 21.9%`).
- `MultiScale + Padé` **spontaneously evolved extreme contrast on its slow heads** while trained only on `T = 256`:
  - `Layer 0, Head 5` (`hl = 2119`): **`2151×`** contrast ($\phi(+2)/\phi(-2)$)
  - `Layer 2, Head 5` (`hl = 2536`): **`503×`**
  - `Layer 2, Head 6` (`hl = 8087`): **`616×`**
  - `Layer 2, Head 7` (`hl = 38003`): **`327×`**
- Result: **Pure $O(1)$ `MultiScale + Padé` (`264 KB` RAM, zero Softmax, zero KV-cache)** beats `ELU+1` by **`+17.2` percentage points** at `L = 8192` (`39.1%` vs `21.9%`) and **matches `16.4 MB` RoPE Attention (`40.6%`) at `63×` less memory** (even edging it out at `L = 4096`: `50.0%` vs `46.9%`).
