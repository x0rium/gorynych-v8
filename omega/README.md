# `omega/` — «Горыныч v7» Apple Silicon MLX + 14 Custom Metal GPU Kernels

Clean, modular Apple Silicon MLX implementation of **«Горыныч v7»** (pure from-scratch post-Transformer architecture) alongside isolated surgical Metal transplants in [`transplants/`](transplants/).

- **Canonical math & 14 Metal kernels:** [`../docs/GORYNYCH_V7_SPEC.md`](../docs/GORYNYCH_V7_SPEC.md)
- **Full Showdowns 1–32 ledger:** [`../docs/SHOWDOWNS.md`](../docs/SHOWDOWNS.md)

## Structure

```text
omega/
├── hydra_omega/               # Pure from-scratch «Горыныч v7» core
│   ├── config.py              # OmegaConfig / GorynychConfig (presets: gorynych_v7_45m, gorynych_v7_125m)
│   ├── kernels/               # 14 custom Apple Metal GPU kernels (delta/WY/Cayley, BSA, Titans K13, Sinkhorn K14)
│   ├── mixers/                # 4 sequence mixers (DeltaNet+Cayley SO(d), Pre-RoPE BSA, Titans-MLP)
│   ├── blocks/                # mHC, Canon-AC, DepthAttnRes, InklingCrossPassGate, PLE, Butterfly/Sparse Padé MoE, MTP
│   ├── optim/                 # MuonAdamW (2D/3D Batched Muon + AdamW) & TTT-Padé online adaptation
│   ├── baselines/             # Reference baselines (DeepSeek-V4-Mini, Llama-3, H-Net)
│   └── model.py               # Unified HydraOmega / Gorynych backbone + O(1) generate & exact SpecDecode
├── transplants/               # Isolated Qwen3.5 («0.65B») & Qwen4 («35B-A3B v4.5») 1M Metal transplants
│   ├── gorynych_qwen.py       # 0.65B 1M Flash-BSA + PLE + Butterfly-2 Padé MoE
│   ├── gorynych_qwen4.py      # 35B-A3B v4.5 (10,240x Padé-SwiGLU + DP-2 + EAGLE-3 + 1M INT8 Flash-BSA)
│   ├── run_gorynych_35b.py    # Interactive chat (/ttt, /rollback), 1M RU Wiki NIAH, SpecDecode CLI
│   ├── serve_gorynych_35b.py  # OpenAI-compatible FastAPI server (/v1/chat/completions SSE + /v1/ttt)
│   └── eval_gorynych_35b_v4.py / train_gorynych_35b_*.py / transplant_qwen35.py / train_gorynych_ru.py
├── benchmarks/                # Active 2026 frontier benchmarks (Showdowns 16–32) + archive/ (Showdowns 1–14)
├── tests/
│   └── test_invariants.py     # 39 GPU mathematical, causality, Prefill==Decode & Metal VJP invariants
└── train.py / train_125m.py / eval_iq.py / fetch_iq_data.py / generate.py
```

## Quickstart

```bash
cd omega
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx numpy tiktoken tokenizers pyarrow requests

# 1. Verify all 39 GPU invariants (causality, Prefill==Decode, 14 Metal kernels & VJPs)
.venv/bin/python tests/test_invariants.py

# 2. Run 2026 Frontier Arena (Showdowns 26–32)
.venv/bin/python benchmarks/bench_deepseek_v4_arena.py --part a --variants gorynych_v7_canon --steps 2000

# 3. Run Raw UTF-8 Byte Arena on enwik8 (Showdown 29)
.venv/bin/python benchmarks/bench_byte_hnet.py --steps 2000

# 4. Run S_4 State-Tracking (16x extrapolation) & Overloaded MQAR
.venv/bin/python benchmarks/bench_givens_so.py
.venv/bin/python benchmarks/bench_titans_mlp.py

# 5. Run «Горыныч 35B-A3B v4.5» chat or FastAPI server
.venv/bin/python transplants/run_gorynych_35b.py --v4 --chat
.venv/bin/python transplants/serve_gorynych_35b.py --v4 --port 8000
```
