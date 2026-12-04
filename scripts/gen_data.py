#!/usr/bin/env python3
"""Generate deterministic code & multi-hop latent reasoning corpora for HYDRA-UMA v2."""
import os
import random
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


def build_code_corpus() -> None:
    """Build a ~240 KB clean C/Rust systems code corpus (reproducible from sibling or local sources)."""
    dst = DATA_DIR / "code_corpus.txt"
    sibling_corpus = Path("../llvm-os/arena/corpus.txt")
    if sibling_corpus.exists() and sibling_corpus.stat().st_size > 100_000:
        dst.write_bytes(sibling_corpus.read_bytes())
        print(f"[data] copied {dst.stat().st_size} bytes -> {dst}")
        return

    # Fallback: self-contained corpus from this repository's C/ObjC++ sources
    chunks = []
    for root in ("include", "blocks", "harness"):
        p = Path(root)
        if p.exists():
            for f in sorted(p.glob("*")):
                if f.is_file():
                    chunks.append(f.read_text(encoding="utf-8", errors="ignore"))
    text = "\n".join(chunks)
    # Repeat with deterministic variation if small
    while len(text) < 160_000 and chunks:
        text += "\n" + "\n".join(chunks)
    dst.write_text(text, encoding="utf-8")
    print(f"[data] generated {dst.stat().st_size} bytes -> {dst}")


def build_reasoning_corpus() -> None:
    """Generate 8,000 shuffled 3-4 hop variable pointer-chasing & mod-10 addition tasks."""
    rng = random.Random(42)
    vars_pool = list("abcdefghjkmnpqrstuvwxyz")
    lines = []
    for _ in range(8000):
        vs = rng.sample(vars_pool, 6)
        mode = rng.randint(0, 2)
        if mode == 0:
            val = rng.randint(0, 9)
            stmts = [f"{vs[0]}={val}", f"{vs[1]}={vs[0]}", f"{vs[2]}={vs[1]}", f"{vs[3]}={vs[2]}"]
            rng.shuffle(stmts)
            lines.append(";".join(stmts) + f";?{vs[3]}={val}")
        elif mode == 1:
            val = rng.randint(0, 9)
            stmts = [
                f"{vs[0]}={val}",
                f"{vs[1]}={vs[0]}",
                f"{vs[2]}={vs[1]}",
                f"{vs[3]}={vs[2]}",
                f"{vs[4]}={vs[3]}",
            ]
            rng.shuffle(stmts)
            lines.append(";".join(stmts) + f";?{vs[4]}={val}")
        else:
            a, b = rng.randint(0, 9), rng.randint(0, 9)
            s = (a + b) % 10
            stmts = [f"{vs[0]}={a}", f"{vs[1]}={b}", f"{vs[2]}={vs[0]}+{vs[1]}", f"{vs[3]}={vs[2]}"]
            rng.shuffle(stmts)
            lines.append(";".join(stmts) + f";?{vs[3]}={s}")

    dst = DATA_DIR / "reasoning_corpus.txt"
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[data] generated {len(lines)} reasoning tasks ({dst.stat().st_size} bytes) -> {dst}")


def build_overwrite_corpus() -> None:
    """Generate 8,000 sequential state-tracking tasks with IN-PLACE VARIABLE OVERWRITES
    (e.g. `a=3;b=7;a=9;c=a;b=2;d=b;?a=9` — tests Gated Delta-Rule memory erasure!)."""
    rng = random.Random(1337)
    vars_pool = list("abcdef")
    lines = []
    for _ in range(8000):
        env = {}
        stmts = []
        # Initialize 3 vars
        chosen = rng.sample(vars_pool, 3)
        for v in chosen:
            val = rng.randint(0, 9)
            env[v] = val
            stmts.append(f"{v}={val}")
        # Perform 3-5 overwrites / copies / swaps
        for _ in range(rng.randint(3, 5)):
            tgt = rng.choice(chosen)
            if rng.random() < 0.55:
                # Overwrite with a new digit (must ERASE old value!)
                new_val = rng.randint(0, 9)
                env[tgt] = new_val
                stmts.append(f"{tgt}={new_val}")
            else:
                src = rng.choice(chosen)
                env[tgt] = env[src]
                stmts.append(f"{tgt}={src}")
        q = rng.choice(chosen)
        lines.append(";".join(stmts) + f";?{q}={env[q]}")

    dst = DATA_DIR / "overwrite_corpus.txt"
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[data] generated {len(lines)} overwrite-tracking tasks ({dst.stat().st_size} bytes) -> {dst}")


if __name__ == "__main__":
    build_code_corpus()
    build_reasoning_corpus()
    build_overwrite_corpus()
