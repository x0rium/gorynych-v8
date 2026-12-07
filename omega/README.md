# `omega/` — Gorynych v8 Runtime (Apple Silicon MLX + PyTorch CUDA/Triton/FLA)

This directory contains both bit-matched backends of **Gorynych v8** (`518/518` exact `safetensors` keys):
- **[`hydra_omega/`](hydra_omega/)** — Native Apple Silicon MLX backbone + **15 custom Apple Metal GPU kernels** (`K15` Flash-TopK, DeltaNet/WY/Cayley, Titans `K13`, Sinkhorn `K14`, BSA)
- **[`torch_v8/`](torch_v8/)** — 1-to-1 PyTorch CUDA + Triton (`triton_flash_topk.py`) + FLA (`chunk_gated_delta_rule`) training, DDP pretraining, SFT, `Dr.GRPO + DAPO (Clip-Higher)` RLVR, and `4K` context extension

## Directory Map

```text
omega/
├── demo_v8_agent1m.py         # 1-command Apple Silicon demo (MCP + lossless MTP-2 + 64K/1M Exact NIAH)
├── eval_agent1m_mlx.py        # 320-task held-out MCP + Long-QA evaluator (BF16 & 4-bit MLX)
├── data_agent1m/
│   └── rlvr_eval.jsonl        # 320 held-out verification tasks (120 MCP + 200 Long-QA/RULER/SQuAD-v2)
├── hydra_omega/               # Apple Silicon MLX package + 15 custom Metal GPU kernels
│   ├── config.py              # OmegaConfig / GorynychConfig
│   ├── kernels/               # 15 custom Metal kernels (flash_topk K15, delta, titans K13, sinkhorn K14, bsa)
│   ├── mixers/                # SymTopK (0% RoPE), Householder DeltaNet, Polar Titans-MLP, BSA
│   ├── blocks/                # mHC, Canon-AC, Sparse/Butterfly Padé MoE, MTP-2, PLE, Block Diffusion
│   ├── optim/                 # MuonAdamW & TTT-Padé online adaptation
│   ├── baselines/             # Reference baselines (DeepSeek-V4-Mini, Llama-3, H-Net)
│   └── model.py               # Unified Gorynych backbone + O(1) generate & lossless MTP-2
├── torch_v8/                  # 1-to-1 PyTorch CUDA + Triton + FLA mirror
│   ├── model.py               # GorynychTorch (exact 518/518 key parity with hydra_omega)
│   ├── triton_flash_topk.py   # O(L)-memory Triton Flash-TopK causal GQA attention (no RoPE)
│   ├── muon.py                # 5-step quintic Newton-Schulz MuonAdamW
│   ├── train_v8_cuda.py       # Coalesced torchrun DDP pretraining + MTP-2
│   ├── build_agent1m_data.py  # Builds Toucan-1.5M MCP + SQuAD-v2 + RULER-2026 post-train mix
│   ├── sft_agent1m.py         # Phase 1: Response-masked SFT + MTP-2 + 15% DCLM replay
│   ├── grpo_agent1m.py        # Phase 2: Dr.GRPO + DAPO Clip-Higher (FP32 master weights, zero-drop MoE)
│   ├── extend_4k_agent1m.py   # Phase 3: 4K long-context RULER + MCP + DCLM extension
│   ├── fast_gen.py            # Exact O(1)-state batched CUDA prefill + T=1 cached rollout engine
│   ├── verifiers.py           # 100%-deterministic MCP JSON/schema/args & Long-QA verifiers
│   ├── eval_public_benchmarks.py  # Official lm-evaluation-harness + 1K->32K Zero-Shot NIAH
│   └── test_parity_and_bench.py   # Cross-platform PyTorch <-> MLX parity verification
├── tests/
│   └── test_invariants.py     # 48 GPU mathematical, causality, Prefill==Decode & Metal VJP invariants
├── benchmarks/                # Controlled 2026 frontier arenas (Gorynych vs DeepSeek-V4-Mini, Byte, S4)
└── transplants/               # Surgical 35B-A3B v4.5 & 0.65B 1M Metal transplants
```

## Quickstart

### Apple Silicon (MLX Inference, Demo & Invariants)
```bash
cd omega
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .

# 1. Verify all 48 Metal GPU invariants
.venv/bin/python tests/test_invariants.py

# 2. One-command live demo (auto-downloads x0rium/Gorynych-v8-0.5B-Agent-1M from HuggingFace)
.venv/bin/python demo_v8_agent1m.py --hf-repo x0rium/Gorynych-v8-0.5B-Agent-1M --mode all

# 3. 1,000,000-token exact generative NIAH (~4.5 GB total RAM)
.venv/bin/python demo_v8_agent1m.py --hf-repo x0rium/Gorynych-v8-0.5B-Agent-1M --mode niah --length 1000000
```

### NVIDIA CUDA (Pretrain / Post-Train / Official `lm-eval`)
```bash
# Phase 1 SFT (single 24 GB RTX 4090, ~25 min)
python -u torch_v8/sft_agent1m.py --seq-len 1024 --batch-size 4 --grad-accum 4 --max-steps 600

# Phase 2 Dr.GRPO + DAPO Clip-Higher RLVR (single 24 GB RTX 4090, ~11 GB VRAM)
python -u torch_v8/grpo_agent1m.py --steps 60 --groups-per-step 4 --G 8 --ppo-epochs 2

# Phase 3 4K Long-Context Extension (~19 min, ~12 GB VRAM)
python -u torch_v8/extend_4k_agent1m.py --seq-len 4096 --batch-size 2 --grad-accum 4 --steps 120

# Official lm-eval + 1K..32K Zero-Shot NIAH
python -u torch_v8/eval_public_benchmarks.py --ckpt checkpoints/gorynych_v8_500m_agent1m_4k --limit 500
```
