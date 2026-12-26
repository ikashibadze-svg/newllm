"""Build compact CON transition memory from the GPT-0.1 training corpus.

This is an operational byte-level CON prototype: each one- or two-byte
context is linked to observed next-byte constraints and their frequencies.
It is a decoding aid, not a claim that the full ConDelta theory is implemented.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_memory(data: bytes):
    if len(data) < 3:
        raise ValueError("Training text must contain at least 3 bytes.")
    values = np.frombuffer(data, dtype=np.uint8)
    # Bigram transitions: previous byte -> next byte.
    counts1 = np.zeros((256, 256), dtype=np.uint32)
    np.add.at(counts1, (values[:-1], values[1:]), 1)

    # Trigram transitions: previous two bytes -> next byte.
    # 65,536 x 256 uint32 counters = 64 MiB, bounded independently of corpus size.
    counts2 = np.zeros((65_536, 256), dtype=np.uint32)
    chunk_size = 1_000_000
    for start in range(0, len(values) - 2, chunk_size):
        end = min(start + chunk_size, len(values) - 2)
        context = values[start:end].astype(np.uint32) * 256 + values[start + 1:end + 1]
        next_byte = values[start + 2:end + 2]
        np.add.at(counts2, (context, next_byte), 1)

    return counts1, counts2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/scientific/train.txt"))
    parser.add_argument("--out", type=Path, default=Path("data/scientific/con_memory.npz"))
    args = parser.parse_args()

    raw = args.data.read_bytes()
    counts1, counts2 = build_memory(raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, counts1=counts1, counts2=counts2)
    metadata = {
        "source_file": str(args.data),
        "source_bytes": len(raw),
        "source_sha256": sha256_file(args.data),
        "context_orders": [1, 2],
        "counts1_shape": list(counts1.shape),
        "counts2_shape": list(counts2.shape),
        "description": "Observed next-byte transition counts; generated from training split only.",
    }
    meta_path = args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"CON memory saved: {args.out}")
    print(f"Metadata saved: {meta_path}")
    print(f"Source bytes: {len(raw):,}; unique 2-byte contexts: {int(np.count_nonzero(counts2.sum(axis=1))):,}")


if __name__ == "__main__":
    main()
