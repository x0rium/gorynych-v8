"""Zero-Bloat Rolling-Buffer Streamer for Precomputed Frontier Teacher Logits on HuggingFace.

Supports:
  - `dclm`:      arcee-ai/DeepSeek-DCLM-Logits-Packed-8192 (1.30B tok, V=129,280, pure DCLM pretraining!)
  - `reasoning`: arcee-ai/DeepSeek-MixedModeReasoning-Logits-Packed-16384 (5.8B tok, V=129,280, Math+Code+CoT!)
  - `qwen235b`:  arcee-ai/Qwen3-235B-Logits-Packed-8192 (1.62B tok, V=151,936)

Keeps at most 2 shards (~800 MB) on disk via background prefetch + auto-cleanup!
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

from .dk import unpack_deepseek_legacy_batch, unpack_qwen3_235b_batch

DATASET_SPECS = {
    "dclm": {
        "repo_id": "arcee-ai/DeepSeek-DCLM-Logits-Packed-8192",
        "total_shards": 1377,
        "vocab_size": 129280,
        "tokenizer_repo": "deepseek-ai/DeepSeek-V3",
        "format": "deepseek_legacy",
    },
    "reasoning": {
        "repo_id": "arcee-ai/DeepSeek-MixedModeReasoning-Logits-Packed-16384",
        "total_shards": 2834,
        "vocab_size": 129280,
        "tokenizer_repo": "deepseek-ai/DeepSeek-V3",
        "format": "deepseek_legacy",
    },
    "qwen235b": {
        "repo_id": "arcee-ai/Qwen3-235B-Logits-Packed-8192",
        "total_shards": 1445,
        "vocab_size": 151936,
        "tokenizer_repo": "Qwen/Qwen3-0.6B",
        "format": "qwen3_compressed",
    },
}


def shard_filename(dataset: str, shard_idx: int) -> str:
    n = DATASET_SPECS[dataset]["total_shards"]
    return f"data/train-{shard_idx:05d}-of-{n:05d}.parquet"


def load_shard_tensors(
    parquet_path: Path,
    dataset: str = "dclm",
    seq_len: int = 1024,
    keep_k: int = 32,
    max_rows: int | None = None,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read a parquet shard and slice rows into [N_win, T+1] tokens + [N_win, T, K] top-K."""
    fmt = DATASET_SPECS[dataset]["format"]
    if fmt == "deepseek_legacy":
        cols = ["input_ids", "packed_indices", "exact_values"]
    else:
        cols = ["input_ids", "compressed_logprobs", "bytepacked_indices"]

    tbl = pq.read_table(parquet_path, columns=cols)
    n_rows = tbl.num_rows if max_rows is None else min(tbl.num_rows, max_rows)
    ids_col = tbl.column("input_ids")

    tok_wins, tidx_wins, tlp_wins = [], [], []
    if fmt == "deepseek_legacy":
        pi_col = tbl.column("packed_indices")
        ev_col = tbl.column("exact_values")
        for r in range(n_rows):
            row_ids = np.asarray(ids_col[r].as_py(), dtype=np.int64)
            L = len(row_ids)
            if L < seq_len + 1:
                continue
            # uint64 -> view as int64 for PyTorch bitwise ops (bit-preserving!)
            pi_raw = np.asarray(pi_col[r].as_py(), dtype=np.uint64).view(np.int64)
            ev_raw = np.asarray(ev_col[r].as_py(), dtype=np.float32)
            with torch.no_grad():
                top_i, top_v = unpack_deepseek_legacy_batch(
                    torch.from_numpy(pi_raw).to(device=device),
                    torch.from_numpy(ev_raw).to(device=device),
                    keep_k=keep_k,
                )
            top_i, top_v = top_i.cpu(), top_v.cpu()
            n_w = (L - 1) // seq_len
            for w in range(n_w):
                s = w * seq_len
                tok_wins.append(torch.from_numpy(row_ids[s : s + seq_len + 1].astype(np.int32)))
                tidx_wins.append(top_i[s : s + seq_len])
                tlp_wins.append(top_v[s : s + seq_len])
    else:
        lp_col = tbl.column("compressed_logprobs")
        idx_col = tbl.column("bytepacked_indices")
        for r in range(n_rows):
            row_ids = np.asarray(ids_col[r].as_py(), dtype=np.int64)
            L = len(row_ids)
            if L < seq_len + 1:
                continue
            lp_raw = np.asarray(lp_col[r].as_py(), dtype=np.uint8)
            idx_raw = np.asarray(idx_col[r].as_py(), dtype=np.uint8)
            with torch.no_grad():
                top_i, top_v = unpack_qwen3_235b_batch(
                    torch.from_numpy(lp_raw).to(device=device),
                    torch.from_numpy(idx_raw).to(device=device),
                    keep_k=keep_k,
                )
            top_i, top_v = top_i.cpu(), top_v.cpu()
            n_w = (L - 1) // seq_len
            for w in range(n_w):
                s = w * seq_len
                tok_wins.append(torch.from_numpy(row_ids[s : s + seq_len + 1].astype(np.int32)))
                tidx_wins.append(top_i[s : s + seq_len])
                tlp_wins.append(top_v[s : s + seq_len])

    return torch.stack(tok_wins, dim=0), torch.stack(tidx_wins, dim=0), torch.stack(tlp_wins, dim=0)


class RollingShardStreamer:
    """Streams shards `[start_shard, end_shard)` with a 1-shard background prefetch and auto-cleanup."""

    def __init__(
        self,
        dataset: str,
        cache_dir: Path,
        start_shard: int = 1,
        end_shard: int | None = None,
        shard_step: int = 1,
        wrap: bool = True,
        seq_len: int = 1024,
        keep_k: int = 32,
        unpack_device: str = "cuda",
        delete_consumed: bool = True,
    ):
        spec = DATASET_SPECS[dataset]
        self.dataset = dataset
        self.repo_id = spec["repo_id"]
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.start_shard = start_shard
        self.end_shard = min(end_shard or spec["total_shards"], spec["total_shards"])
        self.shard_step = max(1, int(shard_step))
        self.wrap = wrap
        self.seq_len = seq_len
        self.keep_k = keep_k
        self.unpack_device = unpack_device
        self.delete_consumed = delete_consumed
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _download_worker(self):
        import time as _time
        s = self.start_shard
        rank_mod = (self.start_shard - 1) % self.shard_step
        while not self._stop.is_set():
            if s >= self.end_shard:
                if not self.wrap:
                    break
                s = 1 + rank_mod
            fn = shard_filename(self.dataset, s)
            p = None
            for attempt in range(5):
                try:
                    p = Path(
                        hf_hub_download(
                            repo_id=self.repo_id,
                            filename=fn,
                            repo_type="dataset",
                            local_dir=str(self.cache_dir),
                        )
                    )
                    break
                except Exception as exc:
                    if attempt == 4 or self._stop.is_set():
                        raise
                    _time.sleep(2.0 * (attempt + 1))
            if self._stop.is_set() or p is None:
                break
            self._q.put((s, p))
            s += self.shard_step
        self._q.put(None)

    def __iter__(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._download_worker, daemon=True)
        self._thread.start()
        prev_path: Path | None = None
        while True:
            item = self._q.get()
            if item is None:
                break
            shard_idx, path = item
            if prev_path is not None and self.delete_consumed and prev_path.exists():
                try:
                    prev_path.unlink()
                except OSError:
                    pass
            toks, tidx, tlp = load_shard_tensors(
                path, dataset=self.dataset, seq_len=self.seq_len, keep_k=self.keep_k, device=self.unpack_device
            )
            yield shard_idx, toks, tidx, tlp
            prev_path = path
        if prev_path is not None and self.delete_consumed and prev_path.exists():
            try:
                prev_path.unlink()
            except OSError:
                pass

    def close(self):
        self._stop.set()
