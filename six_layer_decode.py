"""GPT generation with six independent layer witnesses and SOC set collapse.

Each layer's final-position representation is passed through the shared final
LayerNorm + LM head. Each layer emits a candidate byte set. SOC intersects all
six sets. A unique intersection is a unique collapse; multiple candidates remain
explicitly ambiguous; an empty intersection is reported as conflict and is not
silently repaired with a fabricated witness.
"""
import argparse
from pathlib import Path

import torch

from model import GPTConfig, GPTLanguageModel
from six_layer_soc import reveal_six_layer_witnesses, constrain_final_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gpt01-scientific-500.pt"))
    parser.add_argument("--prompt", default="The results demonstrate that")
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--witness-top-k", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["config"])
    if config.n_layer != 6:
        raise ValueError(f"This experiment expects six Transformer layers, got {config.n_layer}")
    model = GPTLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    output = bytearray(args.prompt.encode("utf-8"))
    totals = {"unique_collapse": 0, "multi_closure": 0, "conflict": 0}
    witness_history = []

    for _ in range(args.tokens):
        context_bytes = list(output[-config.block_size:])
        context_bytes = [0] * (config.block_size - len(context_bytes)) + context_bytes
        context = torch.tensor([context_bytes], dtype=torch.long, device=device)
        with torch.inference_mode():
            sequence_logits, _, layer_states, layer_logits = model.forward_with_all_layers(context)
            final_logits = sequence_logits[0, -1]
            witnesses = reveal_six_layer_witnesses(
                layer_logits[0], top_k=args.witness_top_k
            )
            status = witnesses["status"]
            totals[status] += 1
            witness_history.append(witnesses["remaining_candidates"])

            if status == "conflict":
                # No admissible common candidate: report conflict and use the
                # unmodified GPT distribution for this token, without claiming collapse.
                selected_logits = final_logits / args.temperature
            else:
                projected = constrain_final_logits(final_logits, witnesses["candidate_ids"])
                selected_logits = projected / args.temperature

            probs = torch.softmax(selected_logits, dim=-1)
            if probs.ndim != 1 or probs.numel() != config.vocab_size or not torch.isfinite(probs).all():
                raise RuntimeError(f"Invalid SOC next-byte distribution: shape={tuple(probs.shape)}")
            token = int(torch.multinomial(probs, 1).item())
        output.append(token)

    print(output.decode("utf-8", errors="replace"))
    print("\n--- Six-layer SOC diagnostics ---")
    for key, value in totals.items():
        print(f"{key}: {value}")
    if witness_history:
        print(f"mean_remaining_candidates: {sum(witness_history)/len(witness_history):.3f}")
        print(f"min_remaining_candidates: {min(witness_history)}")
        print(f"max_remaining_candidates: {max(witness_history)}")


if __name__ == "__main__":
    main()
