"""Build a Modern-Hopfield-style associative memory from GPT hidden states.

Each memory key is the normalized final hidden state of a training-corpus
context window; its value is the observed following byte. Only the train split
is read. The model checkpoint is frozen and is not modified.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import GPTConfig, GPTLanguageModel


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gpt01-scientific-500.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/scientific/train.txt"))
    parser.add_argument("--out", type=Path, default=Path("data/scientific/hopfield_memory.npz"))
    parser.add_argument("--patterns", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.data.exists():
        raise FileNotFoundError(f"Training corpus not found: {args.data}")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["config"])
    model = GPTLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    raw = args.data.read_bytes()
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    block = config.block_size
    if len(data) <= block + 1:
        raise ValueError("Training corpus is shorter than the model context window.")

    generator = torch.Generator().manual_seed(args.seed)
    starts = torch.randint(0, len(data) - block - 1, (args.patterns,), generator=generator)
    all_keys = []
    all_values = []
    with torch.no_grad():
        for offset in range(0, args.patterns, args.batch_size):
            batch_starts = starts[offset:offset + args.batch_size]
            x = torch.stack([data[int(i):int(i) + block] for i in batch_starts]).to(device=device, dtype=torch.long)
            y = data[batch_starts + block].cpu().numpy().astype(np.uint8)
            _, _, layer_states, _ = model.forward_with_all_layers(x)
            # Joint six-layer state: concatenate all layer representations.
            keys = layer_states.reshape(layer_states.shape[0], -1)
            keys = torch.nn.functional.normalize(keys.float(), dim=-1)
            all_keys.append(keys.cpu().numpy().astype(np.float16))
            all_values.append(y)

    keys = np.concatenate(all_keys, axis=0)
    values = np.concatenate(all_values, axis=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, keys=keys, values=values)
    metadata = {
        "method": "frozen GPT joint six-layer hidden-state associative keys with observed next-byte values",
        "patterns": int(len(values)),
        "joint_state_dim": int(keys.shape[1]),
        "num_layers": int(config.n_layer),
        "per_layer_hidden_size": int(config.n_embd),
        "context_bytes": int(block),
        "train_file_sha256": sha256_file(args.data),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "seed": args.seed,
        "source_split": "train only",
    }
    meta_path = args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Hopfield memory: {args.out}")
    print(f"Patterns: {len(values):,} | hidden size: {keys.shape[1]} | context: {block} bytes")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
