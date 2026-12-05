# «Горыныч v7» — Canonical Mathematical & Systems Specification

> **Status:** Production Architecture (validated across **32 controlled GPU Showdowns** and **39/39 exact GPU invariants** on Apple M5 Max).  
> **Full experimental & falsification history (`Showdowns 1–32`):** [`docs/SHOWDOWNS.md`](SHOWDOWNS.md).

---

## 1. Design Principle

**«Горыныч v7»** is an L2-cache-first, Unified-Memory-native post-Transformer architecture co-designed for Apple Silicon. Every single component survived strict 1-to-1 falsification against **2026 frontier baselines (`DeepSeek-V4-Mini`: MLA + 4-stream Sinkhorn `mHC` + Layer-2 Engram/PLE + SwiGLU)** on identical data, seeds, and optimizer budgets — on both **BPE tokens** and **raw UTF-8 bytes**.

```text
tokens x_0 = E[tokens]  ──►  4-Stream Birkhoff Manifold (mHC, Metal K14)
                               │
     ┌─────────────────────────┴────────────────────────────────────────────┐
     │  Layer l in 0..L-1 (3:1 Heterogeneous Trinity + Pre-RoPE BSA)        │
     │   1. x_in1 = mHC1.read(x)  ──►  RMSNorm  ──►  [Canon-A on BSA]       │
     │   2. Sequence Mixer (with ResFormer Value-Residual v_l += lam*v_0):  │
     │        • DeltaNet (DK=128)      [Signed Padé-L2 + Metal WY-Scan]     │
     │        • Cayley Givens SO(d)    [Trig-free Rational SO(2), K12b]     │
     │        • Titans-MLP + Momentum  [2-Layer Nonlinear TTT, K13]         │
     │        • Pre-RoPE NoPE BSA      [INT8 Paged Flash-BSA, K8–K9]        │
     │   3. mid = mHC1.write(x, mix_out)                                    │
     │   4. x_in2 = mHC2.read(mid)  ──►  RMSNorm  ──►  Canon-C (k=4 conv)   │
     │   5. Channel Mixer:                                                  │
     │        • Butterfly-2 Padé(3,2) MoE (K5) || SharedDenseFFN            │
     │        • [At >=2B tok scale: Fine-Grained Sparse Padé-SwiGLU MoE]    │
     │   6. x = mHC2.write(mid, ffn_out)                                    │
     │  (+ Layer-2 Context-Gated Multi-Hash Engram/PLE;                     │
     │   + Optional Inkling Cross-Pass Looped Core + Depth AttnRes)         │
     └─────────────────────────┬────────────────────────────────────────────┘
                               ▼
              RMSNorm ──► Tied LM Head (+ Optional MTP-2 SpecDecode)
```

---

## 2. Mathematical Formulation of Every Canonical Component

### 2.1. 4-Stream Sinkhorn–Knopp Manifold-Constrained Hyper-Connections (`mHC`, Kernel #14)
Each layer maintains $S = 4$ residual streams $X_t \in \mathbb{R}^{4 \times D}$. Mixing matrices are projected onto the **Birkhoff polytope** $\mathcal{B}_4$ of doubly-stochastic matrices via 20-step Sinkhorn–Knopp in a single register-only Apple Metal kernel (exact reverse-mode VJP, $\text{err} = 3.28\times 10^{-7}$):
$$x_{\text{in}} = \sum_{s=1}^{4} \tilde{h}^{\text{pre}}_s X_{t,s}, \qquad X'_{t} = H^{\text{res}} X_t + \tilde{h}^{\text{post}} \, F(x_{\text{in}})^\top, \qquad H^{\text{res}} \in \mathcal{B}_4.$$
Because $\|H^{\text{res}}\|_2 \le 1$ strictly, multi-stream depth mixing has **bounded spectral gain** across arbitrary depth and bridges heterogeneous layer types (`DeltaNet` / `Cayley` / `Titans` / `BSA`).

### 2.2. Allen-Zhu `Canon-AC` Residual Causal Depthwise Conv1D (`k = 4`)
Placed before every `BSA` layer (`Canon-A`) and before every `FFN/MoE` block (`Canon-C`):
$$\text{Canon}(x)_t = x_t + \sum_{j=0}^{3} w_j \odot x_{t-j}, \qquad w \in \mathbb{R}^{4 \times D}.$$
Adds `< 0.04%` parameters, zero matmuls, `O(1)` ring cache (`3 × D` per layer), and delivers `-2.48 ppl` on `Val@1K` and `+3.0%` on `HellaSwag`.

### 2.3. ResFormer Cross-Layer `Value-Residual`
Layer 0 produces raw lexical value vectors $v_0 \in \mathbb{R}^{H \times T \times D_V}$. Every subsequent layer $\ell \ge 1$ (`DeltaNet`, `Cayley`, `Titans`, and `GQA BSA` via head-group mean) blends $v_0$ with a per-head learnable gate $\lambda_{\ell,h} = \sigma(g_{\ell,h})$:
$$v_{\ell, h} \leftarrow (1 - \lambda_{\ell, h})\, v_{\ell, h} + \lambda_{\ell, h}\, v_{0, h}.$$
Costs ~50 floats total, 0 extra cache, and gives deep nonlinear layers (`Titans`, `BSA`) direct access to un-smoothed lexical token identity.

### 2.4. Four Heterogeneous Sequence Mixers (3:1 Linear-to-BSA Ratio)

1. **Signed Orthogonal Householder Padé-Delta (`DeltaNet`, $D_K = 2 D_V = 128$, Kernels #1–#4, #6–#7):**
   - Keys/queries mapped onto the full unit sphere $\mathbb{S}^{D_K - 1}$ via fused Metal Signed Padé(3,2) + L2-norm (`K6`).
   - Exact rank-1 Householder reflection + data-dependent decay $\alpha_{t,h} \in (0, 1)$, $\beta_{t,h} \in (0, 2)$:
     $$S_t = \alpha_{t,h}\bigl(I - \beta_{t,h}\hat{k}_t\hat{k}_t^\top\bigr) S_{t-1} + \beta_{t,h}\hat{k}_t v_t^\top, \qquad o_t = S_t^\top \hat{q}_t.$$
   - Parallelized exactly via Block-WY (`TrilInv` K1 + `WY-Scan` K2–K3) and decoded in $O(1)$ RAM via `StepDelta` (K4).

2. **Trig-Free Cayley / Weierstrass Rational `Givens SO(d)` (Kernel #12b):**
   - Decoupled exact 2D planar rotation $R(u_t, w_t, t_\theta) \in SO(D_K)$ applied after the Delta write using unconstrained rational slope $t_\theta = \tan(\theta/2) \in \mathbb{R}$ (zero `cos/sin`, zero `tanh` saturation, exact isometry $\|R S\|_F = \|S\|_F$ to $9.5\times 10^{-7}$):
     $$1 - \cos\theta = \frac{2 t_\theta^2}{1 + t_\theta^2}, \qquad \sin\theta = \frac{2 t_\theta}{1 + t_\theta^2}, \qquad R = I - [u, w]\begin{pmatrix}1-c & s \\ -s & 1-c\end{pmatrix}[u, w]^\top.$$
   - Solves non-abelian $S_4$ group state-tracking at **`100.0%` (`8×`) / `97.3%` (`16×`)** vs `5.1%` for `DeepSeek-V4-Mini`.

3. **Nonlinear 2-Layer `Titans-MLP` + Surprise Momentum (Kernel #13):**
   - Replaces the linear matrix state $S_t$ on 1 dedicated layer with a 2-layer nonlinear neural memory $f_W(q) = W_2\,\text{SiLU}(W_1 q)$ updated chunkwise ($C=16$) via exact analytical TTT-GD with Frobenius trust-region clipping $\tau=1$, surprise momentum $(M_1, M_2)$, and Meta-Anchor Decay toward meta-learned $(W_{1,0}, W_{2,0})$:
     $$M_i^{(c)} = \mu_c M_i^{(c-1)} - \text{clip}_\tau(G_i^{(c)}), \qquad W_i^{(c)} = \alpha_c W_i^{(c-1)} + (1-\alpha_c) W_{i,0} + M_i^{(c)}.$$
   - Single-launch register-resident Metal forward + exact 12-input reverse-mode VJP (`3.29×` speedup). Breaks the linear $O(D_K)$ capacity ceiling (`2.24×` higher than `DeltaNet-2x` on overloaded MQAR).

4. **Pre-RoPE Semantic `NoPE Flash-BSA` & `PagedINT8BSACache` (Kernels #8–#9):**
   - GQA 4:1/8:1 attention with QK-Norm, `RoPE 1M`, and **Pre-RoPE / NoPE** block-mean summary keys (`1/B` index in L2 SRAM).
   - Attends to `W` local tokens + `Top-K` global blocks (`0.2%` of `1,000,000` tokens) with Split-K zero-copy INT8 FlashDecode — verified `HIT` at **`1,000,000`** Russian Wikipedia tokens on M5 Max (`55.5–160.8 tok/s`).

### 2.5. Layer-2 `PLE` N-Gram Memory & Padé Channel Mixers
- **Layer-2 `PLE` (`PatternLookupEmbedding`):** 4 independent multiplicative bigram/trigram hashes into a `262K × 128` UMA table with context-dependent scalar collision-rejection gate (~0 FLOPs).
- **Zero-Matrix `Butterfly-2 Padé(3,2) MoE` (Kernel #5) || `SharedDenseFFN`:** Top-2 of 16 FWHT + rational Padé(3,2) operators with DeepSeek-V3 Aux-Loss-Free routing bias updates. At multi-billion-token scale (`>= 2B+` tok), swap `SharedDenseFFN` for **`FineGrainedSparseMoE`** (`Padé-SwiGLU`, Bucketed Batched NAX GEMM train + `mx.gather_mm` decode).

### 2.6. Optional Modes & Optimizer
- **RAM-Bound Looped Depth (`Inkling 2 Mini` style):** `Prelude + K × Looped Core + Coda` with near-closed `InklingCrossPassGate` + `DepthAttnRes` (`K=2` lifts `Val@1K` to `68.60`, `Val@8K` to `61.04`, `HellaSwag` to `35.5%` at identical physical weights with `O(1)` looped state).
- **`MTP-2` Speculative Decoding:** 100% bit-exact lossless speculative decoding (`390.5 tok/s`, `1.42×`, `acc = 2.69/3`).
- **Optimizer (`MuonAdamW`):** 5-step Newton–Schulz Muon (including Batched 3D Muon for sparse MoE experts, Kimi K2 RMS scaling) on internal 2D/3D linear matrices + FP32 AdamW (zero WD on norms, biases, Padé curves, conv taps, gates, PLE) with BF16 compute + FP32 master weights.

---

## 3. Summary of 14 Custom Apple Metal GPU Kernels

| # | Kernel | File | Role |
|---:|---|---|---|
| 1 | `invert_unit_lower_tri_fast` | `kernels/metal_delta.py` | 1-launch unit lower-triangular inversion `(I+A)^{-1}` (`C=16..64`, `M=24`) |
| 2–3 | `wy_chunk_scan_fast` (Fwd + VJP) | `kernels/metal_delta.py` | IEEE-FP32 register-resident Block-WY recurrent state scan |
| 4 | `single_step_delta_fast` | `kernels/metal_delta.py` | Bit-exact $O(1)$ rank-1 Householder Delta decode |
| 5 | `butterfly2_pade_moe_fast` | `kernels/metal_delta.py` | Zero-matrix 2-stage FWHT + Padé(3,2) MoE (`D=64..2048`) |
| 6 | `pade_signed_l2_norm_fast` | `kernels/metal_delta.py` | Fused Signed Padé(3,2) + L2 sphere projection (Fwd + VJP) |
| 7 | `dilconv_softsign_fast` | `kernels/metal_delta.py` | Multi-tap causal dilated conv + softsign residual |
| 8 | `bsa_mean_score_fast` | `kernels/bsa_kernels.py` | Rotation-invariant NoPE block-summary key scorer for `1M` BSA |
| 9 | `bsa_int8_flash_decode_fast` | `kernels/bsa_kernels.py` | Split-K zero-copy INT8 FlashDecode (`Top-K` global + `W` local) |
| 10 | `single_step_delta2_fast` | `kernels/metal_delta.py` | Rank-2 `DeltaProduct-2` $SO(d)$ decode (`0` extra state RAM) |
| 11 | `fused_pade_swiglu_indexed_fast` | `kernels/metal_delta.py` | Per-expert Padé(3,2)-SwiGLU activation (Fwd + VJP) |
| 12 | `single_step_givens_cayley_fast` | `kernels/metal_delta.py` | Trig-free Cayley/Weierstrass rational $SO(2)$ decode (`1.29×` vs trig) |
| 13 | `titans_chunk_scan_fast` | `kernels/titans_kernels.py` | Register-resident 2-layer `Titans-MLP + Momentum` Fwd + exact 12-input VJP (`3.29×`) |
| 14 | `sinkhorn_knopp_4x4_fast` | `kernels/sinkhorn_kernel.py` | Register-only 20-iter $4\times 4$ Birkhoff Sinkhorn–Knopp Fwd + exact VJP (`4.12×` decode) |

---

## 4. Falsified Ideas (Explicitly Excluded from Canonical `v7`)

| Idea Tested | Showdown | Why Excluded |
|---|---:|---|
| Hard `Stiefel Manifold Muon` (`W ∈ s_0·Stiefel`) | 27 | Flat singular values starve spectrum learning (`+26.65 ppl`, `-9%` slower) |
| `H-Net` Dynamic Chunking on BPE tokens | 28 | Dropping 46% of BPE tokens hides exact needles from core (`+16.12 ppl`, NIAH collapse) |
| `H-Net` Dynamic Chunking on raw UTF-8 bytes | 29 | `3.40×` faster byte decode (`511 B/s`), but flat $O(T)$ `Горыныч` wins BPB (`1.394` vs `1.597`) |
| All-layer `Titans-MLP` (`6× Titans`) | 25 | Lags on short prose (`80.58 ppl`); dedicated 1-layer `Titans` inside Trinity wins |
| Trig `tanh` Givens $SO(d)$ (`cos/sin`) | 23 | Saturation + cancellation; Cayley rational $SO(2)$ sweeps Trig `5/5` (`1.29×` faster) |
| `x0_residual` / additive `AttnRes` on flat 8L | 32A | Subsumed by 4-stream `mHC`; `AttnRes` reserved for Looped Core (`K >= 2`) |
| `Sparse Padé-MoE` at `< 200M` token budgets | 31B | Expert starvation (`+6.33 ppl`); use `Butterfly-2 + SharedFFN` below `200M` tokens |
