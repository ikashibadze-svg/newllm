"""Stream English TinyStories. Split at document boundaries and reject exact repeats."""

import hashlib
import json
from pathlib import Path


def prepare(rows, root, sizes):
    root.mkdir(exist_ok=True, parents=True)
    seen = set()
    stream = iter(rows)
    manifest = {}
    for split, limit in sizes.items():
        path = root / (split + ".txt")
        if path.exists():
            raise FileExistsError(path)
        temp = path.with_suffix(".tmp")
        count = 0
        with temp.open("wb") as f:
            while f.tell() < limit:
                story = next(stream)["text"].replace("\x00", "").strip()
                digest = hashlib.sha256(" ".join(story.split()).encode()).digest()
                if not story or digest in seen:
                    continue
                seen.add(digest)
                f.write((story + "\n\n").encode())
                count += 1
        manifest[split] = dict(
            documents=count, sha256=hashlib.sha256(temp.read_bytes()).hexdigest()
        )
    for split in sizes:
        (root / (split + ".tmp")).replace(root / (split + ".txt"))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    from datasets import load_dataset

    rows = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    prepare(
        rows,
        Path("data/english"),
        {"validation": 2000000, "test": 2000000, "train": 100000000},
    )
