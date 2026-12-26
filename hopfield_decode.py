"""Generate with GPT-0.1 plus a Modern-Hopfield-style associative memory."""
import argparse
from pathlib import Path

import numpy as np
import torch

from model import GPTConfig, GPTLanguageModel


class HopfieldMemory:
    def __init__(self, path: Path, device: torch.device):
        archive = np.load(path)
        self.keys = torch.from_numpy(archive["keys"].astype(np.float32)).to(device)
        self.keys = torch.nn.functional.normalize(self.keys, dim=-1)
        self.values = torch.from_numpy(archive["values"].astype(np.int64)).to(device)


def retrieve_next_byte(query: torch.Tensor, memory: HopfieldMemory, beta: float, top_k: int):
    """Modern Hopfield attention over stored context keys and next-byte values."""
    query = torch.nn.functional.normalize(query.float(), dim=-1)
    scores = torch.mv(memory.keys, query) * beta
    k = min(top_k, scores.numel())
    selected_scores, selected_idx = torch.topk(scores, k=k)
    weights = torch.softmax(selected_scores, dim=0)
    distribution = torch.zeros(256, device=query.device, dtype=torch.float32)
    distribution.scatter_add_(0, memory.values[selected_idx], weights)
    return distribution, selected_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gpt01-scientific-500.pt"))
    parser.add_argument("--memory", type=Path, default=Path("data/scientific/hopfield_memory.npz"))
    parser.add_argument("--prompt", default="The results demonstrate that")
    parser.add_argument("--tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--beta", type=float, default=12.0)
    parser.add_argument("--memory-top-k", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=0.25, help="Hopfield distribution weight")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["config"])
    model = GPTLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    memory = HopfieldMemory(args.memory, device)

    output = bytearray(args.prompt.encode("utf-8"))
    diagnostics = {"hopfield_retrievals": 0, "mean_retrieval_entropy": 0.0}
    entropies = []

    for _ in range(args.tokens):
        context_bytes = list(output[-config.block_size:])
        context_bytes = ([0] * (config.block_size - len(context_bytes))) + context_bytes
        context = torch.tensor([context_bytes], dtype=torch.long, device=device)
        with torch.no_grad():
            logits, _, layer_states, _ = model.forward_with_all_layers(context)
            # Retrieval query is the joint state of all six Transformer layers.
            hidden = layer_states[0].reshape(-1)
            gpt_probs = torch.softmax(logits[0].float() / args.temperature, dim=-1)
            hopfield_probs, selected_scores = retrieve_next_byte(
                hidden, memory, args.beta, args.memory_top_k
            )
            # Convex mixture keeps the GPT distribution as the primary signal.
            probs = (1.0 - args.alpha) * gpt_probs + args.alpha * hopfield_probs
            probs = probs / probs.sum()
            entropy = -(hopfield_probs[hopfield_probs > 0] *
                        torch.log2(hopfield_probs[hopfield_probs > 0])).sum()
            entropies.append(float(entropy.item()))
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        output.append(next_id)
        diagnostics["hopfield_retrievals"] += 1

    diagnostics["mean_retrieval_entropy"] = sum(entropies) / max(1, len(entropies))
    print(output.decode("utf-8", errors="replace"))
    print("\n--- Hopfield diagnostics ---")
    for key, value in diagnostics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
