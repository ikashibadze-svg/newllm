"""Held-out next-byte evaluation for GPT vs Hopfield mixtures.

Uses the official test split and frozen GPT checkpoint. Reports average NLL,
byte perplexity, and exact next-byte accuracy for GPT-only and several
GPT/Hopfield mixture weights. No parameters are trained or modified.
"""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from model import GPTConfig, GPTLanguageModel
from hopfield_decode import HopfieldMemory, retrieve_next_byte


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gpt01-scientific-500.pt"))
    parser.add_argument("--memory", type=Path, default=Path("data/scientific/hopfield_memory.npz"))
    parser.add_argument("--test-data", type=Path, default=Path("data/scientific/test.txt"))
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--memory-top-k", type=int, default=32)
    parser.add_argument("--beta", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 1.0])
    args = parser.parse_args()

    for path in (args.checkpoint, args.memory, args.test_data):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = GPTConfig(**checkpoint["config"])
    model = GPTLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    memory = HopfieldMemory(args.memory, device)

    raw = args.test_data.read_bytes()
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    block = config.block_size
    if len(data) <= block + 1:
        raise ValueError("Test corpus is too small for the checkpoint context length.")

    generator = torch.Generator().manual_seed(args.seed)
    starts = torch.randint(0, len(data) - block - 1, (args.samples,), generator=generator)
    targets = data[starts + block].to(device=device, dtype=torch.long)

    totals = {alpha: {"nll": 0.0, "correct": 0} for alpha in args.alphas}
    gpt_total_nll = 0.0
    gpt_correct = 0
    hopfield_only_nll = 0.0
    hopfield_only_correct = 0

    with torch.inference_mode():
        for offset in range(0, args.samples, 16):
            chunk = starts[offset:offset + 16]
            x = torch.stack([data[int(i):int(i) + block] for i in chunk]).to(device=device, dtype=torch.long)
            logits, _, layer_states, _ = model.forward_with_all_layers(x)
            gpt_probs = torch.softmax(logits[:, -1].float(), dim=-1)
            for i in range(len(chunk)):
                target = int(targets[offset + i].item())
                gp = gpt_probs[i]
                hp, _ = retrieve_next_byte(
                    layer_states[i].reshape(-1), memory, args.beta, args.memory_top_k
                )
                gpt_total_nll += -math.log(max(float(gp[target].item()), 1e-30))
                gpt_correct += int(int(torch.argmax(gp).item()) == target)
                hopfield_only_nll += -math.log(max(float(hp[target].item()), 1e-30))
                hopfield_only_correct += int(int(torch.argmax(hp).item()) == target)

                for alpha in args.alphas:
                    probs = (1.0 - alpha) * gp + alpha * hp
                    probs = probs / probs.sum()
                    totals[alpha]["nll"] += -math.log(max(float(probs[target].item()), 1e-30))
                    totals[alpha]["correct"] += int(int(torch.argmax(probs).item()) == target)

    print(f"Device: {device}")
    print(f"Test samples: {args.samples} | context: {block} bytes | memory top-k: {args.memory_top_k}")
    print(f"GPT-only       NLL={gpt_total_nll/args.samples:.5f}  byte-PPL={math.exp(min(20,gpt_total_nll/args.samples)):.3f}  accuracy={gpt_correct/args.samples:.4f}")
    print(f"Hopfield-only  NLL={hopfield_only_nll/args.samples:.5f}  byte-PPL={math.exp(min(20,hopfield_only_nll/args.samples)):.3f}  accuracy={hopfield_only_correct/args.samples:.4f}")
    for alpha in args.alphas:
        nll = totals[alpha]["nll"] / args.samples
        acc = totals[alpha]["correct"] / args.samples
        print(f"Mixture alpha={alpha:<4} NLL={nll:.5f}  byte-PPL={math.exp(min(20,nll)):.3f}  accuracy={acc:.4f}")


if __name__ == "__main__":
    main()
