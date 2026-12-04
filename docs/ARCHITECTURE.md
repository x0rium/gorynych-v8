# HYDRA-UMA v2 — Technical Architecture Specification

## 1. Motivation: Hardware-Co-Designed LLM Blocks for Unified Memory

Modern desktop/edge AI accelerators — **Apple Silicon (M1–M5 Max/Ultra)**, **AMD Ryzen AI Max (Strix Halo)**, and **NVIDIA Grace-Hopper / GB10** — feature a **Unified Memory Architecture (UMA)** where CPU and GPU share one coherent physical DRAM pool.

Standard Transformers underutilize UMA hardware because:
1. **KV-cache memory blowup:** Attention requires streaming an $O(T)$ KV-cache on every generated token, thrashing L2/L3 caches.
2. **Dense FFN bandwidth wall:** Reading 100% of dense FFN weights per token saturates LPDDR5 bandwidth while leaving CPU cores and CPU L1/L2 caches idle.
3. **GPU dispatch & branch penalty:** Conditional branching (`if`), zero-skipping sparse activations, and small sequential recurrences suffer high kernel-dispatch latency and warp divergence on GPUs, whereas modern ARM64/x86 CPUs execute them in nanoseconds inside L1/L2 cache.

**HYDRA-UMA v2** splits each layer along the exact physical boundary of the chip:
- **CPU L1/L2 Cache (128 KB L1D, 16–32 MB L2):** Independent of GPU DRAM bandwidth! Hosts the $O(1)$ sequence state (`12.5 KB` ring buffer + GLA matrix) and a sparse **Top-2-of-16 ReLU² Micro-MoE** (reading only 12.5% of expert weights + skipping ~75% zero activations).
- **Metal GPU (Unified RAM):** Streams dense shared weights (`Shared SiLU FFN`, periodic global attention, and large-vocab `LM Head`) directly from `MTLResourceStorageModeShared` with **0 bytes copied** while the CPU branch runs concurrently.

---

## 2. Mathematical Formulation (Single Block)

Given input sequence $X \in \mathbb{R}^{T \times D}$ ($D = 64$ in micro-bench; $D = 1024..2048$ in Metal scale):

### Stage 1: $O(1)$ CPU L1 Sequence Mixer
1. **Pre-RMSNorm:**
   $$\tilde{X} = \text{RMSNorm}_1(X)$$
2. **Ring-Buffer Multi-Scale Dilated Causal Convolution** (taps $\mathcal{T} = \{0, 1, 2, 4, 8, 16, 32\}$):
   $$c_t = \text{softsign}\!\left(\sum_{k \in \mathcal{T}} w_k \odot \tilde{x}_{t-k}\right), \quad \text{softsign}(u) = \frac{u}{1 + |u|}$$
   $$X_c = \tilde{X} + C$$
3. **4-Head Normalized Multi-Scale Gated Linear Attention (GLA):**
   $$Q = X_c W_Q,\quad K = X_c W_K,\quad V = X_c W_V$$
   With positive smooth feature map $\phi(u) = \text{ELU}(u) + 1$ and learnable per-head decay $a_h = \sigma(\alpha_h) \in (0, 1)$:
   $$Z_t^{(h)} = a_h Z_{t-1}^{(h)} + \frac{\phi(k_t^{(h)})}{\sqrt{d_h}}, \qquad S_t^{(h)} = a_h S_{t-1}^{(h)} + \frac{\phi(k_t^{(h)})}{\sqrt{d_h}} (v_t^{(h)})^\top$$
   $$o_t^{(h)} = \frac{\left(\frac{\phi(q_t^{(h)})}{\sqrt{d_h}}\right)^\top S_t^{(h)}}{\left(\frac{\phi(q_t^{(h)})}{\sqrt{d_h}}\right)^\top Z_t^{(h)} + 10^{-4}}$$
   $$g_t = o_t W_O, \qquad \text{mix\_delta}_t = c_t + g_t, \qquad m_t = x_t + \text{mix\_delta}_t$$

### Stage 2: Post-Mixer Parallel Split-Cache Channel Mixing (`CPU L2 || GPU Metal`)
Normalize the post-mixer residual state once:
$$u_t = \text{RMSNorm}_2(m_t)$$

Execute **two branches in parallel** on the exact same shared memory vector $u_t$:
- **Branch A (CPU L2-Resident Sparse Micro-MoE):**
  - Linear router selects Top-2 experts $e_0, e_1 \in \{0..15\}$ with normalized weights $p_0, p_1 = \text{softmax}(s_{e_0}, s_{e_1})$.
  - Each micro-expert applies $\text{ReLU}^2(z) = \max(0, z)^2$ with explicit zero-skipping (`if (act[h] > 0.0f)`) in `block_decode_step`.
- **Branch B (GPU Metal Unified-RAM Shared Dense FFN):**
  - Dense shared FFN $W_{G2}\,\text{SiLU}(W_{G1} u_t)$, streaming large contiguous FP16 matrices on Metal GPU concurrently with Branch A.

Final residual update:
$$y_t = x_t + \text{mix\_delta}_t + \text{MoE}_{\text{CPU}}(u_t) + \text{FFN}_{\text{GPU}}(u_t)$$

---

## 3. Five Mathematical Verification Gates

Every block in `hydra-uma` is verified automatically before training (`harness/verify_and_train.c`):

1. **Parameter & State Budget Gate:** `block_num_params() <= 131,072`, `block_state_floats() <= 32,768`.
2. **Strict Causality Gate:** Perturbing `x[t_cut..T]` must change `out[0..t_cut]` by $\le 10^{-5}$ (`0.0` measured).
3. **`Prefill == Decode` Equivalence Gate:** Running `block_decode_step` sequentially for $t = 0..T-1$ must match parallel `block_forward` within $\le 10^{-4}$ (`0.0` bit-exact measured).
4. **Finite-Difference Gradient Gate:** Analytical `block_backward` is checked against central finite differences on 16 random coordinates of both `d_x` and `d_params` (p94 relative error $\le 0.08$).
5. **Numerical Stability Gate:** Zero `NaN`/`Inf` across forward, backward, decode, and training.

---

## 4. Scaling Roadmap

1. **Scale to 10M–50M Parameters:** Train a standalone C/Metal `hydra_uma_v2` model (`D=512..1024`, 8–12 layers, INT8/FP16 quantized CPU micro-experts) on FineWeb-Edu / TinyStories / code.
2. **Deep-Supervision Looped Core:** Combine `hydra_uma_v2` with per-loop entropy halting (Ouro-style) so simple tokens exit in 1 loop while hard reasoning tokens loop 2–4 times inside hot L2 cache.
3. **True Fused Metal+CPU Inference Engine:** Extend `harness/metal_uma_bench.mm` into a full end-to-end token generator with persistent Metal command encoders and ARM64 NEON/AMX CPU micro-experts.
