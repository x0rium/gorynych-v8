# Gorynych v8 (Горыныч v8) / HYDRA-Ω

**0%-RoPE Hybrid Post-Transformer Architecture with `1,000,000`-Token Exact Retrieval in `4.5 GB` RAM & 1-to-1 CUDA Triton/FLA ↔ Apple Silicon MLX Parity**

Gorynych v8 is a 100% from-scratch research architecture combining:
- **Zero RoPE** (`SymTopKAttention`, `K=16` exact sparse cosine attention with role-split symmetric QK-init & log-recency) — eliminating periodic positional decay at `100×–1,000×` out-of-distribution context lengths
- **O(1)-state Recurrent Backbone:** `Householder DeltaNet` (FLA Triton Tensor-Core / custom Apple Metal) + **`Polar Titans-MLP`** (5-step Newton-Schulz fast-weight memory with surprise momentum) + **4-stream Sinkhorn–Knopp `mHC`** + **`ResFormer Value-Residual`** + **`Canon-AC`** causal depthwise convs
- **Sparse Padé-GLU MoE:** `16` fine-grained routed experts (`top-2`) + shared Padé-GLU expert (`512.9M` total / `~210M` active non-embedding)
- **Built-in Lossless `MTP-2` Speculative Decoding** (`518/518` bit-matched `safetensors` keys between PyTorch CUDA and Apple Silicon MLX, **48/48 Metal GPU invariants passing**)

- **Weights (HuggingFace):** [`x0rium/Gorynych-v8-0.5B-Agent-1M`](https://huggingface.co/x0rium/Gorynych-v8-0.5B-Agent-1M) (post-trained flagship) · [`x0rium/Gorynych-v8-0.5B-Base-1B`](https://huggingface.co/x0rium/Gorynych-v8-0.5B-Base-1B) (raw `1.0B` DCLM base)
- **Model Cards:** [`docs/HF_MODEL_CARD_V8_05B.md`](docs/HF_MODEL_CARD_V8_05B.md) · [`docs/HF_MODEL_CARD_V8_05B_BASE.md`](docs/HF_MODEL_CARD_V8_05B_BASE.md)
- **Canonical Math & Kernel Spec:** [`docs/GORYNYCH_V7_SPEC.md`](docs/GORYNYCH_V7_SPEC.md)
- **Experimental & Falsification Ledger:** [`docs/SHOWDOWNS.md`](docs/SHOWDOWNS.md)

---

## Flagship PoC: `Gorynych-v8-0.5B-Agent-1M` (`$28` Pretrain + `$0` Local Post-Train)

Trained **entirely from scratch** on **`1.0B` tokens** of English DCLM at `T = 1,024` (`2h 10m` on `8× RTX 5090`, `$28` total compute), followed by a **`$0` local post-training pipeline on a single RTX 4090 (24 GB)**:
1. **Phase 1 — Response-Masked SFT + `MTP-2` + 15% DCLM Replay** (`25 min`, `20.4k` examples: `Toucan-1.5M` MCP tool-calling + `SQuAD-v2` packed multi-doc QA w/ unanswerables + procedural `RULER-2026`).
2. **Phase 2 — `Dr.GRPO + DAPO` (Clip-Higher `[0.80, 1.28]`, FP32 master weights, zero-drop exact MoE, frozen SFT `k3` KL anchor)** with 100%-deterministic MCP & Long-QA verifiers.
3. **Phase 3 — 18-Minute `4K` Long-RULER + MCP + DCLM Extension** (`Val 4K Needle NLL: 1.217 → 0.0094`).

### 1. Zero-Shot `16K → 1,000,000` Exact Generative NIAH (Apple M5 Max, MLX BF16, 100%-Unique Unseen Haystack)

Needle planted at **10% depth** (`90%` distance back) inside a 100%-unique non-repeating unseen text haystack. Zero RoPE; beyond `64K` we apply closed-form **0%-RoPE Log-Recency Scaling** (`rec_scale`, leaving short context `< 4K` untouched at `1.00`):

| Context Length | Extrapolation vs Pretrain (`1K`) | Needle Distance | `rec_scale` | Generated vs Gold | Exact | Decode Speed | Total Mac RAM (`Active + Cache`) |
|---:|---:|---:|---:|---|---:|---:|---:|
| **`16,384`** | `16×` | `14,721` tok | `1.00` (raw) | `'749281'` == `'749281'` | **True** | `107.5 tok/s` | **`1.13 GB`** |
| **`65,536`** | `64×` | `58,958` tok | `1.00` (raw) | `'381946'` == `'381946'` | **True** | `88.0 tok/s` | **`1.43 GB`** |
| **`262,144`** | `256×` | `235,905` tok | `0.25–0.35` | `'905173'` == `'905173'` | **True** | `30.9 tok/s` | **`2.91 GB`** (`2.64 + 0.27`) |
| **`1,000,000`** | **`~1,000×`** | **`899,975` tok** | `0.25` | **`'624819'` == `'624819'`** | **True** | **`41.1 tok/s`** | **`4.52 GB`** (`4.25 + 0.27`) |

*(CUDA `eval_public_benchmarks.py` also confirms `100.0%` exact NIAH across `1K / 4K / 16K / 32K` with `+6.92 nats` @ 16K and `+6.50 nats` @ 32K.)*

### 2. Post-Training Progression (`320` Held-Out Tasks on M5 Max MLX) & Official `lm-eval` (`limit=500`, 0-Shot)

| Metric | **Base `1.0B` DCLM** | **+ Phase 1 SFT** | **+ Phase 2 Dr.GRPO+DAPO** | **+ 4K Ext (`Final`)** | Reference (`Pythia-410M`, **`300B` tok**) |
|---|---:|---:|---:|---:|---:|
| **MCP Valid JSON (`120` tasks)** | `0.83%` | `89.17%` | **`99.17%`** | `95.83%` | — |
| **Long-Context Exact (`200` tasks)** | `0.00%` | `57.50%` | `58.50%` *(62.5% CUDA)* | **`63.00%`** (`65.0%` cont.) | — |
| **Combined Verifier Score (`n=320`)** | `0.0394` | `0.6106` | `0.6269` *(0.6444 CUDA)* | **`0.6426`** | — |
| **`MTP-2` Lossless MCP Decode (M5 Max)** | `307.5 tok/s` *(prose)* | `245.0` (`289` 4-bit) | **`251.2 tok/s`** (`1.94×`) | **`248.6 tok/s`** (`1.69×`, `exact=True`) | — |
| **`HellaSwag`** (`lm-eval` 0-shot) | `42.0%` | — | `42.6%` | **`42.8%`** | `40.6%` *(300× more data)* |
| **`ARC-Easy`** (`lm-eval` 0-shot) | `46.2%` | — | `46.8%` | **`47.0%`** | `45.6%` *(300× more data)* |
| **`PIQA`** (`lm-eval` 0-shot) | `61.8%` | — | `62.8%` | **`63.0%`** | `67.2%` |
| **`BoolQ`** (`lm-eval` 0-shot) | `56.0%` | — | **`59.6%`** | `58.8%` | `60.4%` |
| **`WinoGrande`** (`lm-eval` 0-shot) | `53.4%` | — | `53.2%` | `52.4%` | `53.8%` |

### 3. Honest Scope & Current Limitations
This checkpoint is an **architectural Proof-of-Concept trained on only `1.0B` pretraining tokens** (for context, `Qwen2.5-0.5B` was trained on `18,000B` tokens — `18,000×` more data):
- **Strong today:** `16K–1M` exact factual/passcode retrieval in `< 4.6 GB` RAM, `96–99%` syntactically valid MCP JSON on in-distribution schemas, lossless `250–307 tok/s` `MTP-2` on Apple Silicon, and `300×` data-efficiency against `Pythia-410M` on `HellaSwag`/`ARC-E`.
- **Not yet ready for production chat/coding:** zero-shot generalization to brand-new custom tool schemas is still limited (`~54–56%` tool selection accuracy on multi-tool Toucan prompts), free-form greedy generation loops without repetition penalty, and Russian/multilingual coverage is minimal because DCLM pretraining is English-only.
- **Next milestone:** scaling this verified architecture to **`50B–200B` tokens (`0.5B` and `2B-A0.5B`)** via open-research compute grants.

---

## Earlier Verified Frontier Benchmarks (Gorynych v7 & 35B Transplants)

- **From-Scratch `45M` Arena (`16.4M` FineWeb-Edu, `T=1024`, `MuonAdamW`):** `Gorynych v7` (`45.1M`) beats `DeepSeek-V4-Mini` (`49.0M`, `MLA + mHC + Engram`) by **`-10.12` PPL @ `1K`** (`69.00` vs `79.12`), improves to **`61.32` @ `8K`** (vs `DeepSeek-V4` collapse `300.04` = **`4.89×`** better), reaches **`100% / 97.3%` on `S_4` `8×/16×`**, and decodes at **`390.5 tok/s` (`MTP-2`, bit-exact)**.
- **Zero-Tokenizer Raw UTF-8 Byte Arena (`enwik8`, `V=256`):** `Gorynych v6 Byte` beats `DeepSeek-V4-Mini Byte` by **`-0.0937 bpb` @ `2K`** and `3.06×` lower byte-PPL @ `16K`.
- **`1M` Surgical Metal Transplants (`omega/transplants/`):** `Gorynych 35B-A3B v4.5` (`4-bit`, `29.2 GB` UMA) hits **`1,000,000`-token Russian Wikipedia NIAH @ `55.5 tok/s`** (`9.82 GB` KV) and improves stock `Qwen4-35B-4bit` (`AVG-4 IQ 71.0% → 74.25%`, `StateTrack 65% → 80%`).

---

## Repository Layout

```text
hydra-uma/
├── README.md                          # Project overview & headline benchmarks
├── docs/
│   ├── HF_MODEL_CARD_V8_05B.md        # Ready-to-publish HuggingFace Model Card for Gorynych-v8-0.5B-Agent-1M
│   ├── GORYNYCH_V7_SPEC.md            # Canonical mathematical & 15-Metal-kernel specification
│   └── SHOWDOWNS.md                   # Experimental & falsification ledger
└── omega/
    ├── hydra_omega/                   # Apple Silicon MLX + 15 Custom Metal GPU Kernels (K15 Flash-TopK)
    ├── torch_v8/                      # 1-to-1 PyTorch CUDA/Triton/FLA mirror + SFT + Dr.GRPO/DAPO + 4K Ext
    ├── demo_v8_agent1m.py             # One-command live Apple Silicon demo (MCP + MTP-2 + 64K/1M NIAH)
    ├── eval_agent1m_mlx.py            # 320-task held-out MCP + Long-QA evaluator (BF16 & 4-bit MLX)
    ├── transplants/                   # Surgical 35B-A3B v4.5 & 0.65B Metal transplants
    ├── benchmarks/                    # Controlled frontier arenas
    └── tests/                         # 48 strict GPU mathematical, causality & Metal VJP invariants
```

## Quickstart (Apple Silicon MLX)

```bash
git clone https://github.com/x0rium/gorynych-v8.git && cd gorynych-v8/omega
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx numpy tiktoken tokenizers huggingface_hub

# 1. Verify all 48 Metal GPU mathematical, causality & parity invariants
.venv/bin/python tests/test_invariants.py

# 2. One-command live demo (auto-downloads from HuggingFace: MCP + lossless MTP-2 + 64K Exact NIAH in < 1.8 GB RAM!)
.venv/bin/python demo_v8_agent1m.py --hf-repo x0rium/Gorynych-v8-0.5B-Agent-1M --mode all

# 3. Run the 1,000,000-token exact generative NIAH benchmark (~4.5 GB total RAM on Apple Silicon)
.venv/bin/python demo_v8_agent1m.py --hf-repo x0rium/Gorynych-v8-0.5B-Agent-1M --mode niah --length 1000000

# 4. Reproduce the full 320-task held-out MCP + Long-QA evaluation (~47s in ~1.2 GB RAM)
.venv/bin/python eval_agent1m_mlx.py --ckpt checkpoints/gorynych_v8_500m_agent1m_4k --max-tasks 320
```
