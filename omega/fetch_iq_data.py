"""Fetch a clean FineWeb-Edu shard + standard zero-shot IQ eval benchmarks (HellaSwag, ARC-Easy, PIQA, LAMBADA)."""

import argparse
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "evals"
FW_DIR = ROOT / "data" / "fineweb_edu"
EVAL_DIR.mkdir(parents=True, exist_ok=True)
FW_DIR.mkdir(parents=True, exist_ok=True)


def hf_parquet_urls(dataset: str, config: str | None = None, split: str | None = None) -> list[str]:
    r = requests.get(f"https://datasets-server.huggingface.co/parquet?dataset={dataset}", timeout=30)
    r.raise_for_status()
    files = r.json().get("parquet_files", [])
    out = []
    for f in files:
        if config and f.get("config") != config:
            continue
        if split and f.get("split") != split:
            continue
        out.append(f["url"])
    return out


def download_file(url: str, dst: Path, max_bytes: int | None = None):
    if dst.exists() and dst.stat().st_size > 1000:
        print(f"  [cached] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    print(f"  [fetch]  {dst.name} <- {url[:75]}...", flush=True)
    headers = {"Range": f"bytes=0-{max_bytes}"} if max_bytes else {}
    with requests.get(url, headers=headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst, "wb") as fp:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fp.write(chunk)
    print(f"  [done]   {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=3, help="Number of 95MB Karpathy FineWeb-Edu shards (~55M tok each)")
    args = ap.parse_args()

    print("=== 1. Standard Zero-Shot IQ Benchmarks (Parquet) ===", flush=True)
    eval_specs = [
        ("hellaswag_val.parquet", "Rowan/hellaswag", None, "validation"),
        ("arc_easy_test.parquet", "allenai/ai2_arc", "ARC-Easy", "test"),
        ("arc_challenge_test.parquet", "allenai/ai2_arc", "ARC-Challenge", "test"),
        ("lambada_test.parquet", "EleutherAI/lambada_openai", "default", "test"),
        ("piqa_val.parquet", "baber/piqa", None, "validation"),
    ]
    for fname, ds, cfg, sp in eval_specs:
        try:
            urls = hf_parquet_urls(ds, cfg, sp)
            if not urls:
                urls = hf_parquet_urls(ds, None, sp)
            if urls:
                download_file(urls[0], EVAL_DIR / fname)
            else:
                print(f"  [warn] No parquet found for {ds} ({cfg}/{sp})", flush=True)
        except Exception as e:
            print(f"  [warn] Failed {ds}: {e}", flush=True)

    print(f"\n=== 2. FineWeb-Edu High-IQ Training Shards ({args.shards} x ~95 MB ~ {args.shards*55}M tok!) ===", flush=True)
    urls = hf_parquet_urls("karpathy/fineweb-edu-100b-shuffle", "default", "train")
    for idx in range(min(args.shards, len(urls))):
        fw_dst = FW_DIR / f"fineweb_edu_{idx:03d}.parquet"
        if fw_dst.exists() and fw_dst.stat().st_size < 90_000_000:
            fw_dst.unlink()
        download_file(urls[idx], fw_dst)


if __name__ == "__main__":
    main()
