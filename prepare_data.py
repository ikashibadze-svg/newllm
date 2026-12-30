"""Download and clean the English arXiv paper corpus into leakage-safe text splits.

Source: ccdv/arxiv-classification, config=no_ref.
The source provides official train/validation/test splits. We preserve them rather
than randomly splitting concatenated text, preventing document leakage.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path


DATASET_ID = "ccdv/arxiv-classification"
DEFAULT_REVISION = "d4bf86db1cecd1f42e5ef24f1718d7c02c3250a7"


def clean_paper(text: str, strip_references: bool = True) -> str:
    """Conservative text cleanup; preserve equations, punctuation and scientific terms."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?im)^\s*(?:\d+(?:\.\d+)*\s+)?(?:references|bibliography)\s*$[\s\S]*$", "", text, count=1) if strip_references else text
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n[ \t]*\n+", "\n\n", text)
    text = re.sub(r"(?m)^[ \t]+", "", text)
    return text.strip()


def write_split(dataset_id, config, revision, split, output_path, max_docs, max_bytes, strip_references):
    from datasets import load_dataset
    stream = load_dataset(
        dataset_id,
        name=config,
        split=split,
        revision=revision,
        streaming=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    docs = 0
    total_bytes = 0
    rejected = 0
    digest = hashlib.sha256()

    with output_path.open("w", encoding="utf-8", newline="\n") as out:
        for row in stream:
            raw_text = row.get("text", "")
            if not isinstance(raw_text, str):
                rejected += 1
                continue
            text = clean_paper(raw_text, strip_references=strip_references)
            # Reject empty, very short, or obviously malformed records.
            if len(text) < 100 or "\ufffd" in text:
                rejected += 1
                continue

            record = text + "\n\n"
            encoded = record.encode("utf-8")
            remaining = max_bytes - total_bytes
            if remaining <= 0:
                break
            if len(encoded) > remaining:
                # Do not cut in the middle of a UTF-8 code point.
                record = encoded[:remaining].decode("utf-8", errors="ignore")
                encoded = record.encode("utf-8")
            if len(encoded) < 100:
                break

            out.write(record)
            digest.update(encoded)
            total_bytes += len(encoded)
            docs += 1

            if docs % 100 == 0:
                print(f"{split}: {docs} papers, {total_bytes:,} bytes")

            if docs >= max_docs or total_bytes >= max_bytes:
                break

    if docs == 0:
        raise RuntimeError(f"No usable papers were written for split={split}")
    print(f"{split}: finished — {docs} papers, {total_bytes:,} bytes, rejected={rejected}")
    return {
        "documents": docs,
        "bytes": total_bytes,
        "sha256": digest.hexdigest(),
        "rejected": rejected,
        "file": str(output_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/scientific"))
    parser.add_argument("--dataset", default=DATASET_ID)
    parser.add_argument("--config", default="no_ref", choices=["no_ref", "default"])
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--max-train-docs", type=int, default=5000)
    parser.add_argument("--max-val-docs", type=int, default=1000)
    parser.add_argument("--max-test-docs", type=int, default=1000)
    parser.add_argument("--max-train-bytes", type=int, default=50_000_000)
    parser.add_argument("--max-val-bytes", type=int, default=5_000_000)
    parser.add_argument("--max-test-bytes", type=int, default=5_000_000)
    parser.add_argument("--keep-references", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    strip_references = not args.keep_references
    limits = {
        "train": (args.max_train_docs, args.max_train_bytes),
        "validation": (args.max_val_docs, args.max_val_bytes),
        "test": (args.max_test_docs, args.max_test_bytes),
    }
    manifest = {
        "dataset": args.dataset,
        "config": args.config,
        "revision": args.revision,
        "language": "English",
        "text_field": "text",
        "source_splits_preserved": True,
        "reference_section_removed": strip_references,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "splits": {},
    }

    for split, (max_docs, max_bytes) in limits.items():
        manifest["splits"][split] = write_split(
            args.dataset,
            args.config,
            args.revision,
            split,
            args.output_dir / f"{split}.txt",
            max_docs,
            max_bytes,
            strip_references,
        )

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
