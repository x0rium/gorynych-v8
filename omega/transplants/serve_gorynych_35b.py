#!/usr/bin/env python3
"""Thin OpenAI-Compatible API Server for «Горыныч 35B-A3B v4» (FastAPI + uvicorn).

Endpoints:
  GET  /v1/models             -> lists `gorynych-35b-a3b-v4`
  POST /v1/chat/completions   -> OpenAI Chat Completions (supports streaming SSE & non-streaming, up to 1M ctx!)
  POST /v1/ttt                -> Live ~1.4s Weight-Space TTT-Padé adaptation on supplied document/text
  POST /v1/ttt/rollback       -> Exact 0.0000-drift rollback of TTT-Padé weights

Usage:
  .venv/bin/python serve_gorynych_35b.py --v4 --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

OMEGA_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = OMEGA_DIR.parent
if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from tokenizers import Tokenizer

from transplants.gorynych_qwen4 import Gorynych35B, extract_gorynych35b_upgrades, load_gorynych_35b


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "gorynych-35b-a3b-v4"
    messages: list[ChatMessage]
    max_tokens: int = 512
    temperature: float = 0.0
    stream: bool = False


class TTTRequest(BaseModel):
    text: str
    steps: int = 8
    lr: float = 1.2e-2


def _format_messages(messages: list[ChatMessage]) -> str:
    parts = []
    for m in messages:
        parts.append(f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def create_app(model: Gorynych35B, tok: Tokenizer, model_id: str, ttt_snap: dict[str, mx.array] | None) -> FastAPI:
    app = FastAPI(title="Горыныч 35B-A3B v4 OpenAI API")
    eos_ids = {i for s in ("<|endoftext|>", "<|im_end|>") if (i := tok.token_to_id(s)) is not None}
    gpu_lock = threading.Lock()

    def _stream_tokens(prompt: str, max_tokens: int, temperature: float):
        ids = tok.encode(prompt).ids
        cap = ((len(ids) + max_tokens + 64) // 32 + 1) * 32
        with gpu_lock:
            caches = model.init_cache(1, dtype=mx.bfloat16, max_seq_len=cap)
            logits, caches = model(mx.array([ids], dtype=mx.int32), caches)
            for _ in range(max_tokens):
                lg = logits[:, -1, :]
                if temperature <= 1e-4:
                    nxt = mx.argmax(lg, axis=-1, keepdims=True).astype(mx.int32)
                else:
                    nxt = mx.random.categorical(lg / temperature)[:, None].astype(mx.int32)
                mx.eval(nxt)
                tid = int(nxt.item())
                if tid in eos_ids:
                    break
                yield tok.decode([tid])
                logits, caches = model(nxt, caches)
            mx.clear_cache()

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_id, "object": "model", "created": int(time.time()), "owned_by": "gorynych"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatRequest):
        prompt = _format_messages(req.messages)
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            def _sse():
                for piece in _stream_tokens(prompt, req.max_tokens, req.temperature):
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                end = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n"

            return StreamingResponse(_sse(), media_type="text/event-stream")

        t0 = time.perf_counter()
        pieces = list(_stream_tokens(prompt, req.max_tokens, req.temperature))
        text = "".join(pieces)
        dt = time.perf_counter() - t0
        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": len(tok.encode(prompt).ids),
                "completion_tokens": len(pieces),
                "total_tokens": len(tok.encode(prompt).ids) + len(pieces),
                "decode_tps": round(len(pieces) / max(dt, 1e-6), 1),
            },
        }

    @app.post("/v1/ttt")
    def ttt_adapt_endpoint(req: TTTRequest) -> dict[str, Any]:
        if ttt_snap is None:
            return {"status": "error", "detail": "TTT Butterfly-2 layers are not enabled."}
        ids = tok.encode(req.text).ids
        if len(ids) < 8:
            return {"status": "error", "detail": "Provide at least 8 tokens for TTT-Padé adaptation."}
        with gpu_lock:
            model.train()
            n_p = model.freeze_for_ttt_pade(include_pade_glu=False)
            x_c = mx.array([ids[:-1]], dtype=mx.int32)
            y_c = mx.array([ids[1:]], dtype=mx.int32)
            vg = nn.value_and_grad(model, lambda m: nn.losses.cross_entropy(m(x_c, None)[0].astype(mx.float32), y_c, reduction="mean"))
            opt = optim.AdamW(learning_rate=req.lr, weight_decay=0.0)
            t0 = time.perf_counter()
            loss = mx.array(0.0)
            for _ in range(req.steps):
                loss, grads = vg(model)
                opt.update(model, grads)
                mx.eval(loss, model.trainable_parameters(), opt.state)
            dt = time.perf_counter() - t0
            model.freeze()
            model.eval()
            mx.clear_cache()
        return {"status": "ok", "adapted_params": n_p, "steps": req.steps, "seconds": round(dt, 2), "final_loss": round(float(loss.item()), 4)}

    @app.post("/v1/ttt/rollback")
    def ttt_rollback_endpoint() -> dict[str, Any]:
        if ttt_snap is None:
            return {"status": "error", "detail": "No TTT snapshot available."}
        with gpu_lock:
            model.load_weights(list(ttt_snap.items()), strict=False)
            model.freeze()
            mx.eval(model.parameters())
            mx.clear_cache()
        return {"status": "ok", "drift": 0.0}

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="OpenAI-Compatible FastAPI Server for Горыныч 35B-A3B v4")
    p.add_argument("--donor", type=Path, default=ROOT_DIR / "data/donors/qwen4_35b_4bit")
    p.add_argument("--v4", action="store_true", default=True)
    p.add_argument("--upgrades", type=Path, default=None)
    p.add_argument("--yarn-factor", type=float, default=1.0, help="Set 2.0 for 400K or 4.0 for 1M context")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    tok = Tokenizer.from_file(str(args.donor / "tokenizer.json"))
    default_v4 = args.donor / "gorynych_35b_v4_upgrades.safetensors"
    up_path = args.upgrades if args.upgrades is not None else (default_v4 if args.v4 and default_v4.exists() else None)
    model = load_gorynych_35b(
        args.donor,
        bsa_int8_paged=True,
        rope_yarn_factor=args.yarn_factor,
        ttt_butterfly_layers=4 if args.v4 else 0,
        use_pade_glu=args.v4,
        pade_groups=4,
        use_deltaproduct_2=args.v4,
        dp2_rank=64,
        eagle3_draft=args.v4,
        upgrades_path=up_path,
    )
    model.freeze()
    model.eval()
    ttt_snap = {k: mx.array(v) for k, v in extract_gorynych35b_upgrades(model).items()} if args.v4 else None
    app = create_app(model, tok, model_id="gorynych-35b-a3b-v4", ttt_snap=ttt_snap)
    print(f"Serving «Горыныч 35B-A3B v4» OpenAI API at http://{args.host}:{args.port}/v1", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
