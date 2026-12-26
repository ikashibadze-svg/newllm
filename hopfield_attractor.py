"""Iterative Modern Hopfield associative-state retrieval.

Unlike a one-shot next-byte n-gram lookup, this module iteratively updates a
query state toward a stored attractor using softmax attention over normalized
patterns. Stored next-byte labels are read from the final attention weights.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from model import GPTConfig, GPTLanguageModel


def hopfield_energy(query: torch.Tensor, patterns: torch.Tensor, beta: float) -> torch.Tensor:
    """Continuous Modern-Hopfield energy (up to an additive constant)."""
    scores = beta * (patterns @ query)
    return -(torch.logsumexp(scores, dim=0) / beta)


def attractor_retrieve(query: torch.Tensor, patterns: torch.Tensor, values: torch.Tensor,
                       beta: float = 12.0, steps: int = 10, tolerance: float = 1e-5):
    if patterns.ndim != 2 or query.ndim != 1 or patterns.shape[1] != query.numel():
        raise ValueError("Pattern/query dimensions do not match.")
    if patterns.shape[0] != values.numel():
        raise ValueError("Each pattern must have one associated value.")
    if beta <= 0 or steps <= 0:
        raise ValueError("beta and steps must be positive")

    patterns = torch.nn.functional.normalize(patterns.float(), dim=-1)
    state = torch.nn.functional.normalize(query.float(), dim=-1)
    energies = []
    deltas = []
    weights = None

    for _ in range(steps):
        scores = beta * torch.mv(patterns, state)
        weights = torch.softmax(scores, dim=0)
        next_state = torch.nn.functional.normalize(weights @ patterns, dim=0)
        delta = torch.linalg.vector_norm(next_state - state)
        energies.append(float(hopfield_energy(state, patterns, beta).item()))
        deltas.append(float(delta.item()))
        state = next_state
        if delta.item() <= tolerance:
            break

    # Recompute final attention at the converged state.
    scores = beta * torch.mv(patterns, state)
    weights = torch.softmax(scores, dim=0)
    distribution = torch.zeros(256, device=query.device, dtype=torch.float32)
    distribution.scatter_add_(0, values.long(), weights)
    diagnostics = {
        "iterations": len(deltas),
        "final_delta": deltas[-1] if deltas else 0.0,
        "energy_start": energies[0] if energies else float(hopfield_energy(state, patterns, beta).item()),
        "energy_end": float(hopfield_energy(state, patterns, beta).item()),
        "converged": bool(deltas and deltas[-1] <= tolerance),
        "retrieval_entropy_bits": float(-(weights[weights > 0] * torch.log2(weights[weights > 0])).sum().item()),
    }
    return state, distribution, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gpt01-scientific-500.pt"))
    parser.add_argument("--memory", type=Path, default=Path("data/scientific/hopfield_memory.npz"))
    parser.add_argument("--prompt", default="The results demonstrate that")
    parser.add_argument("--tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--beta", type=float, default=12.0)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["config"])
    model = GPTLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    archive = np.load(args.memory)
    patterns = torch.from_numpy(archive["keys"].astype(np.float32)).to(device)
    values = torch.from_numpy(archive["values"].astype(np.int64)).to(device)
    output = bytearray(args.prompt.encode("utf-8"))
    last_diagnostics = {}

    for _ in range(args.tokens):
        context_bytes = list(output[-config.block_size:])
        context_bytes = ([0] * (config.block_size - len(context_bytes))) + context_bytes
        context = torch.tensor([context_bytes], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits, _, layer_states, _ = model.forward_with_all_layers(context)
            # Select only the final sequence position: logits shape is (B, T, V).
            gpt_probs = torch.softmax(logits[0, -1].float() / args.temperature, dim=-1)
            joint_state = layer_states[0].reshape(-1)
            _, hp_probs, last_diagnostics = attractor_retrieve(
                joint_state, patterns, values, beta=args.beta, steps=args.steps
            )
            probs = (1.0 - args.alpha) * gpt_probs + args.alpha * hp_probs
            probs = probs / probs.sum().clamp_min(1e-12)
            if probs.ndim != 1 or probs.numel() != config.vocab_size or not torch.isfinite(probs).all():
                raise RuntimeError(f"Invalid next-byte distribution: shape={tuple(probs.shape)}")
            token = int(torch.multinomial(probs, 1).item())
        output.append(token)

    print(output.decode("utf-8", errors="replace"))
    print("\n--- Hopfield attractor diagnostics ---")
    for key, value in last_diagnostics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
