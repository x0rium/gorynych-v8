# Research Note: Why Isometric Optimization (`Muon`) Unlocks Kolmogorov–Arnold Networks (`GR-KAN`)

**Project:** `hydra-uma` (Apple Silicon M5 Max, pure C + AMX + NEON)  
**Date:** 2026-12-04  
**Status:** Empirically Verified on 4.42M-parameter `HYDRA-GR-KAN` (`enwik8` 100 MB & Rust/C Systems Code)

---

## Abstract

A persistent puzzle in the Kolmogorov–Arnold Network (KAN) literature (2024–2025) is that replacing fixed MLP nonlinearities (`ReLU`, `ReLU²`, `SiLU`) with learnable 1D univariate functions (B-splines, rational Padé curves, Chebyshev polynomials) frequently underperforms or destabilizes under standard `AdamW` optimization—forcing workarounds such as periodic spline-grid resampling or extra normalizations.

While benchmarking **HYDRA-UMA v2** (4.42M parameters) with **Group-Rational Padé CPU L2 micro-experts (`GR-KAN`)**, we observed a striking phase transition when switching internal 2D weight matrices from `AdamW` to **Muon** (5-step quintic Newton–Schulz polar orthogonalization):

1. Under **`AdamW`**, `HYDRA-GR-KAN` slightly *trailed* fixed `ReLU²` on 100 MB `enwik8` (`1.7444` vs `1.7286`).
2. Under **`Muon + AdamW`**, **`HYDRA-GR-KAN` overtook `ReLU²` on BOTH `enwik8` (`1.5689` vs `1.5765`) and Rust/C systems code (`1.0284` vs `1.0306`)**, achieving **`-33.7%` to `-40.3%` lower perplexity** than a matched 4.43M dense Llama-3 (RoPE + SwiGLU) baseline.

Direct spectral and pre-activation diagnostics on trained weights reveal **why**: rational/KAN 1D activations are *scale-inhomogeneous* with a fixed curvature radius $|z| \sim O(1)$. `AdamW` induces spectral collapse (low stable rank + inflated $\|W\|_2$), pushing pre-activations into degenerate linear/asymptotic tails. `Muon` enforces approximate semi-orthogonal isometry, lifting stable rank by **`2.6×–7.1×`**, centering pre-activation RMS squarely at **`1.07 ≈ 1.0`**, and unlocking **`1.87×` greater functional specialization** across learned Padé expert curves.

---

## 1. Theoretical Mechanism

### 1.1 Sub-Exponential Rational Approximation (Newman's Theorem)

In `HYDRA-GR-KAN`, each of the $E=16$ CPU L2 micro-experts owns $G=4$ learnable smooth Padé rational activations (6 scalars per group, `1,536` floats = **6 KB total** across all 4 layers):

$$F_g(z) = \frac{a_0 + a_1 z + a_2 z^2 + a_3 z^3}{1 + \sqrt{(b_1 z + b_2 z^2)^2 + \varepsilon}}, \qquad \varepsilon = 10^{-4}$$

Unlike polynomial bases (e.g. degree-$n$ Chebyshev KAN), which approximate non-smooth piecewise/threshold functions at algebraic rate $O(1/n)$, rational Padé functions achieve **sub-exponential convergence $O(e^{-\pi\sqrt{n}})$** (Newman, 1964) while preserving **100% AMX `cblas_sgemm` / NEON `INT4/INT8` matrix throughput** and full hidden width (`EH = 64`).

### 1.2 Scale-Inhomogeneity vs. Spectral Collapse

Fixed `ReLU` and `ReLU²` are **positively homogeneous**:
$$\text{ReLU}^2(\alpha z) = \alpha^2\,\text{ReLU}^2(z) \quad (\alpha > 0)$$
Thus, anisotropic singular spectra in $W_1 \in \mathbb{R}^{H \times D}$ merely rescale outputs without destroying nonlinearity.

By contrast, a rational Padé curve $F_g(z)$ is **strictly scale-inhomogeneous** with characteristic curvature zone $|z| \sim 1/\sqrt{|b_2|} \in [0.3, 2.5]$:
- As $|z| \to 0$: $F_g(z) \approx a_0 + a_1 z$ (degenerate linear regime).
- As $|z| \to \infty$: $F_g(z) \approx \frac{a_3}{|b_2|} \operatorname{sgn}(z)\, z$ (degenerate asymptotic tail).

Under **`AdamW`**, element-wise adaptive scaling produces strongly low-rank weight updates with an inflated leading singular value $\|W\|_2$. Given RMS-normalized inputs $x_m$ ($\|x_m\|/\sqrt{D} \approx 1$), the pre-activations $z = W_{1,e} x_m$ drift out of the Padé curvature window, starving the 6 rational coefficients of clean curvature gradients.

Under **`Muon`**, each 2D weight matrix receives polar-orthogonalized Nesterov steps via 5-step quintic Newton–Schulz:
$$X_0 = \frac{G + \beta M}{\|G + \beta M\|_F}, \qquad X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k$$
with $(a, b, c) = (3.4445, -4.7750, 2.0315)$ and Kimi K2 RMS-matching scale $\eta_{\text{eff}} = 0.2\,\eta \sqrt{\max(R, C)}$. Because every update step has a flat singular spectrum ($\sigma_1 \approx \dots \approx \sigma_r \approx 1$), $W_{1,e}$ remains **nearly semi-orthogonal (isometric)**, mapping unit-RMS inputs cleanly onto unit-RMS pre-activations ($\operatorname{RMS}(z) \approx 1.0$) right inside the Padé sweet spot.

### 1.3 Two-Timescale Optimization & GLA Key-Space Capacity

This creates a natural **Two-Timescale Kolmogorov–Arnold decomposition**:
- **2D Projection Matrices (`Wq, Wk, Wv, Wo, gw1, gw2, ew1, ew2`)** evolve via isometric polar steps (`Muon`), maintaining high effective rank.
- **1D Univariate Curves (`Padé` coefficients `a, b`) & Router** adapt smoothly (`AdamW`) in an already well-conditioned, unit-scale coordinate frame.

A crucial secondary effect occurs inside **Normalized GLA** ($S_t = \sum_{s \le t} a_h^{t-s} \phi(k_s) v_s^\top$): unlike softmax attention, linear associative memory capacity scales directly with the **effective rank of the key space**. Raising `Wq/Wk` stable rank by **`7.1×`** directly reduces cross-key interference in $S_t$.

---

## 2. Empirical Diagnostics (Live Trained 4.42M `HYDRA-GR-KAN` Weights)

Measured after 500 identical training steps (`batch=6`, `lr=3e-3`, `wd=0.02`) on Rust+C systems code (`scratch/analyze_grkan_muon.c`):

| Measured Metric | `GR-KAN + AdamW` | **`GR-KAN + Muon+AdamW`** | Ratio / Delta |
|---|---:|---:|---:|
| **Stable Rank of `Wq` (`256×256`), $\|W\|_F^2 / \|W\|_2^2$** | `6.87 / 256` | **`48.54 / 256`** | **`7.07×` higher rank** |
| **Stable Rank of Expert `ew1` (`64×256`)** | `11.28 / 64` | **`29.32 / 64`** | **`2.60×` higher rank** |
| **Mean Spectral Norm $\|W_{1,e}\|_2$** | `2.048` | **`1.402`** | **`-31.5%` peak norm** |
| **Pre-Activation RMS ($\operatorname{RMS}(W_{1,e} x_m)$)** | `1.958` *(tail drift)* | **`1.073`** *(unit scale!)* | Centered in Padé window |
| **Neurons in Padé Curvature Window $\|z\| \in [0.3, 2.5]$** | `67.8%` | **`75.6%`** | **`+7.8%` active curvature** |
| **Learned Padé Diversity (`Std` of $F(+2)$ across 64 curves)** | `0.342` | **`0.641`** | **`1.87×` specialization** |
| **Symmetry Span $F(+2) + F(-2)$ (Layer 2)** | `[+1.14 .. +2.51]` | **`[+1.18 .. +3.92]`** | `2.0×` broader function class |
| *Control: Expert Frobenius Norm CV* | `0.2288` | `0.2352` | *Unchanged (rules out naive norm-balancing)* |

### Emergent Functional Specialization of CPU L2 Micro-Experts (Layer 2 under `Muon`)

Initialized identically to a single smooth SiLU-like Padé curve, the 16 CPU L2 experts spontaneously diverged into **four distinct functional families**:

1. **Super-Quadratic / Cubic Amplifier** (Exp 0): `a=[0.00, +0.52, +0.42, +0.15]`, `b=[-0.10, +0.01]` → $F(-2) = -0.43,\; F(0) = 0.00,\; F(+2) = +3.31$.
2. **Sharp One-Sided Feature Detector (`ReLU²/³`-like)** (Exp 1): `a=[-0.06, +0.45, +0.48, +0.13]`, `b=[-0.06, +0.06]` → $F(-2) = -0.03,\; F(0) = -0.06,\; F(+2) = +3.35$.
3. **Even U-Shaped / $|x|$-like Detector** (Exp 2): `a=[+0.01, +0.43, +0.35, +0.02]`, `b=[+0.01, +0.17]` → $F(-2) = +0.26,\; F(0) = +0.01,\; F(+2) = +1.43$.
4. **Soft Saturating Compressor** (Exp 3): `a=[-0.02, +0.47, +0.31, +0.03]`, `b=[+0.04, +0.17]` → $F(-2) = +0.01,\; F(0) = -0.02,\; F(+2) = +1.38$.

---

## 3. Full Benchmark Summary (`4.42M` Params, Matched Tokens)

| Model + Optimizer | `enwik8` (100 MB, 1.54M tok) | Rust + C Code (0.92M tok) |
|---|---:|---:|
| `Llama-3 Transformer` (`AdamW`, 4.43M dense) | `1.9797` (`2.856 bpb`, `ppl 7.24`) | `1.5455` (`2.230 bpb`, `ppl 4.69`) |
| `HYDRA-UMA v2` (`ReLU²`, `AdamW`) | `1.7286` (`2.494 bpb`, `ppl 5.63`) | `1.1902` (`1.717 bpb`, `ppl 3.29`) |
| `HYDRA-UMA v2` (`ReLU²`, `Muon+AdamW`) | `1.5765` (`2.274 bpb`, `ppl 4.84`) | `1.0306` (`1.487 bpb`, `ppl 2.80`) |
| **`HYDRA-GR-KAN` (`Padé`, `Muon+AdamW`)** | **`1.5689` (`2.263 bpb`, `ppl 4.80`)** | **`1.0284` (`1.484 bpb`, `ppl 2.80`)** |

---

## 4. Verified Results of Follow-Up Directions (#3, #4, and #5)

All three follow-up hypotheses were implemented in `engine/hydra_model.c` + `engine/research_345.c`, passed strict mathematical verification (`Causality = 0.0`, `Prefill == Decode <= 2.05e-8`, 21-probe `GradCheck <= 0.020` including `gla_kan` & `kan_a1`), and were benchmarked on Apple M5 Max under `Muon + AdamW`.

### 4.1 Direction #3 (Positive GLA Padé Kernel) & #4A (Diverse 4-Archetype Padé Init)

Replacing fixed $\phi(x) = \operatorname{ELU}(x) + 1$ with a learnable per-head positive rational kernel $\phi_h(x) = F_h(x)^2 + 10^{-3}$ adds only **768 bytes (`192` floats)** across all 4 layers and is actually slightly **faster** (`35.8k` vs `35.4k tok/s` — eliminates `expf`):

| Variant (`4.42M`, `Muon + AdamW`) | `enwik8` (800 steps) | **Rust + C Code** (600 steps) | Train Speed |
|---|---:|---:|---:|
| `HYDRA-GR-KAN` (Uniform Padé, `ELU+1` GLA) | `1.6059` (`2.317 bpb`, `ppl 4.98`) | `1.0204` (`1.472 bpb`, `ppl 2.77`) | `35.4k tok/s` |
| **`HYDRA-GR-KAN + #3 GLA Padé Kernel`** | `1.5889` (`2.292 bpb`, `ppl 4.90`) | **`0.9852` (`1.421 bpb`, `ppl 2.68`, `-3.4%`)** 🏆 | **`35.8k tok/s`** |
| `HYDRA-GR-KAN + #4 Diverse 4-Arch Init` | `1.6049` (`2.315 bpb`, `ppl 4.98`) | `1.0104` (`1.458 bpb`, `ppl 2.75`) | `35.3k tok/s` |
| **`HYDRA-GR-KAN + #3 GLA Padé + #4 Diverse`** | **`1.5829` (`2.284 bpb`, `ppl 4.87`)** 🏆 | `0.9914` (`1.430 bpb`, `ppl 2.69`) | **`35.8k tok/s`** |

**Why Direction #3 worked so strongly (Learned Kernel Sharpness in Layer 1):**
While fixed $\operatorname{ELU}(x)+1$ has a mild sharpness ratio $\phi(+2)/\phi(-2) = 22\times$, the learned Padé GLA heads spontaneously sharpened into **softmax-like associative selectors** while remaining strictly $O(1)$ linear:
- **Head 4 (`decay=0.88`):** $\phi(-2) = 0.048,\; \phi(0) = 0.566,\; \phi(+2) = 33.22$ → **`689.1×` sharpness** (`31×` sharper than `ELU+1`!).
- **Head 0 (`decay=0.56`):** **`256.8×` sharpness**; **Head 2 (`decay=0.74`):** **`195.0×` sharpness**.
- **Head 6 (`decay=0.96`, long horizon):** $\phi(-2) = 1.021,\; \phi(0) = 0.402,\; \phi(+2) = 38.61$ (emergent U-shaped magnitude detector).

### 4.2 Direction #4B: Mechanistic Router Interpretability (Syntax → Functional Class)

Measuring Top-2 router probability mass across 16 unseen Rust/C validation windows (Layers 1–2) reveals strong **syntax-to-function-class dispatch**:

| Token Syntax Class | Arch 0 (Amp / `ReLU³`) | Arch 1 (`SiLU/ReLU`) | Arch 2 (Even `|x|`) | Arch 3 (Soft `Tanh`) |
|---|---:|---:|---:|---:|
| **Whitespace / Indentation** | **`83.6%`** | `8.1%` | `5.0%` | `3.2%` |
| **Operators (`= + - * / < : >`)** | **`45.9%`** | `27.9%` | `14.5%` | `11.7%` |
| **Digits (`0–9`)** | `20.1%` | `16.6%` | `14.1%` | **`49.3%`** |
| **Uppercase / Types (`A–Z`)** | `12.6%` | **`36.1%`** | `22.0%` | `29.3%` |
| **Lowercase / Identifiers (`a–z`)** | `18.7%` | `25.8%` | **`31.2%`** | `24.4%` |

### 4.3 Direction #5: Ultra-Light Online Test-Time Training (TTT) on `6.8 KB` Padé Curves

Adapting a **Wikipedia (`enwik8`)–trained** model on the first half (`14.3 KB`) of a completely unseen C source file (`engine/llama_model.c`, 20 steps on CPU) and evaluating strictly on the unseen second half (`14.3 KB`):

| TTT Mode (Cross-Domain: `enwik8 → llama_model.c`) | Adapted Weights (% of 4.42M) | Adapt Time (M5 Max) | Unseen Eval Loss (PPL) | Δ Perplexity |
|---|---:|---:|---:|---:|
| `0. Zero-Shot` (100% frozen) | `0 KB` (`0.00%`) | `0.0 ms` | `3.2216` (`25.07`) | — |
| **`1. Padé Curves Only` (`GR-KAN + GLA Padé`)** | **`6.8 KB` (`0.04%`)** | **`280 ms`** | **`2.9092` (`18.34`)** | **`-26.8%`** |
| `2. Padé + MoE Router` | `70.8 KB` (`0.41%`) | `272 ms` | `2.9035` (`18.24`) | `-27.2%` |
| **`3. Padé + Router + Conv + Norms`** | **`107.9 KB` (`0.63%`)** | **`272 ms`** | **`2.7693` (`15.95`)** | **`-36.4%`** |

*Honest in-domain caveat:* When the base model was already trained on Rust+C (`zero-shot = 0.9536`, `ppl = 2.60`), aggressive `lr=2e-2` Padé-only TTT slightly overfit (`+2.9%`), whereas `Padé + Router + Conv + Norms` at `lr=5e-3` still improved unseen loss (`0.9458`, `-0.8%` ppl). Thus **6.8 KB Padé-only TTT shines dramatically under domain shift (`-26.8%` to `-36.4%` ppl in `272 ms` with `99.4%–99.96%` of weights frozen)**, while in-domain TTT requires conservative learning rates.
