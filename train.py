"""Train GPT-0.1 from UTF-8 scientific text using next-byte prediction."""
import argparse
import hashlib
import math
import random
from pathlib import Path

import torch

from model import GPTConfig, GPTLanguageModel, count_parameters


def read_bytes(path: Path) -> torch.Tensor:
    raw = path.read_bytes()
    if len(raw) < 2:
        raise ValueError(f"Corpus is empty or too small: {path}")
    # uint8 keeps the corpus compact in host RAM; batches are converted to int64.
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device):
    if len(data) <= seq_len + 1:
        raise ValueError(f"Corpus needs more than {seq_len + 1} bytes; got {len(data)}")
    starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i:i + seq_len] for i in starts]).to(device=device, dtype=torch.long)
    y = torch.stack([data[i + 1:i + seq_len + 1] for i in starts]).to(device=device, dtype=torch.long)
    return x, y


@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, seq_len, device, eval_iters=20):
    model.eval()
    results = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, seq_len, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Training text file")
    parser.add_argument("--val-data", type=Path, default=None, help="Independent validation text file")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/gpt01-scientific.pt"))
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Training corpus not found: {args.data}. Run prepare_data.py first.")
    if args.val_data is not None and not args.val_data.exists():
        raise FileNotFoundError(f"Validation corpus not found: {args.val_data}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_data = read_bytes(args.data)
    if args.val_data is not None:
        val_data = read_bytes(args.val_data)
        split_mode = "official independent validation split"
    else:
        # Fallback only for manually supplied corpora; prefer --val-data for research.
        split = max(1, int(0.9 * len(train_data)))
        val_data = train_data[split:]
        train_data = train_data[:split]
        split_mode = "sequential 90/10 fallback split"

    if len(train_data) <= args.seq_len + 1 or len(val_data) <= args.seq_len + 1:
        raise ValueError("Train and validation files must each contain more than seq_len + 1 bytes.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = GPTConfig(block_size=args.seq_len)
    model = GPTLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Train bytes: {len(train_data):,} | validation bytes: {len(val_data):,}")
    print(f"Validation mode: {split_mode}")
    print(f"Train SHA256: {sha256_file(args.data)}")
    if args.val_data is not None:
        print(f"Validation SHA256: {sha256_file(args.val_data)}")

    model.train()
    for step in range(1, args.steps + 1):
        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            metrics = estimate_loss(
                model, train_data, val_data, args.batch_size,
                args.seq_len, device, args.eval_iters
            )
            val_ppl = math.exp(min(metrics["val"], 20))
            print(
                f"step {step:6d}/{args.steps} | "
                f"train loss {metrics['train']:.4f} | "
                f"val loss {metrics['val']:.4f} | val byte-PPL {val_ppl:.2f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config.__dict__,
        "step": args.steps,
        "seed": args.seed,
        "train_bytes": len(train_data),
        "validation_bytes": len(val_data),
        "train_sha256": sha256_file(args.data),
        "validation_sha256": sha256_file(args.val_data) if args.val_data else None,
        "validation_mode": split_mode,
    }, args.out)
    print(f"Saved checkpoint: {args.out}")


if __name__ == "__main__":
    main()
