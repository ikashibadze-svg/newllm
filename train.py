"""Train GPT-0.1 from a UTF-8 text corpus using next-byte prediction."""
import argparse
import math
import random
from pathlib import Path

import torch

from model import GPTConfig, GPTLanguageModel, count_parameters


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device):
    if len(data) <= seq_len + 1:
        raise ValueError(f"Training corpus needs more than {seq_len + 1} bytes; got {len(data)}")
    starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i:i + seq_len] for i in starts])
    y = torch.stack([data[i + 1:i + seq_len + 1] for i in starts])
    return x.to(device), y.to(device)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/gpt01.pt"))
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Corpus not found: {args.data}. Create a UTF-8 text file first.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    raw = args.data.read_bytes()
    encoded = torch.tensor(list(raw), dtype=torch.long)
    split = max(1, int(0.9 * len(encoded)))
    train_data, val_data = encoded[:split], encoded[split:]
    if len(val_data) <= args.seq_len + 1:
        # Tiny corpora are useful for smoke tests; reuse a tail of the corpus for validation.
        val_data = encoded[max(0, len(encoded) - max(args.seq_len + 2, len(encoded) // 10)):]
    if len(train_data) <= args.seq_len + 1 or len(val_data) <= args.seq_len + 1:
        raise ValueError("Corpus is too small for this sequence length. Add more text or reduce --seq-len.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = GPTConfig(block_size=args.seq_len)
    model = GPTLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(f"Device: {device}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Corpus bytes: {len(encoded):,} | train: {len(train_data):,} | validation: {len(val_data):,}")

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
        "corpus_bytes": len(encoded),
    }, args.out)
    print(f"Saved checkpoint: {args.out}")


if __name__ == "__main__":
    main()
