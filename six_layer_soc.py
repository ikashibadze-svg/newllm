"""Six-layer SOC witness revelation over per-layer byte candidate sets.

Each Transformer layer is projected through the shared final LayerNorm and LM
head. Its top-k byte set acts as one witness. SOC intersects the six witness
sets monotonically. A singleton is a unique byte closure; >1 is ambiguous;
empty intersection is conflict. No fallback candidate is fabricated.
"""
from __future__ import annotations

import torch


def reveal_six_layer_witnesses(layer_logits: torch.Tensor, top_k: int = 32):
    """Input shape (6, vocab); return exact candidate-set intersection diagnostics."""
    if layer_logits.ndim != 2 or layer_logits.shape[0] != 6:
        raise ValueError("Expected exactly six layer witness distributions (6, vocab).")
    if top_k <= 0 or top_k > layer_logits.shape[1]:
        raise ValueError("top_k must be between 1 and vocabulary size.")

    witness_sets = []
    for layer in range(6):
        witness_sets.append(set(torch.topk(layer_logits[layer], k=top_k).indices.tolist()))

    current = set(range(layer_logits.shape[1]))
    history = [len(current)]
    for witness in witness_sets:
        current.intersection_update(witness)
        history.append(len(current))

    if len(current) == 0:
        status = "conflict"
    elif len(current) == 1:
        status = "unique_collapse"
    else:
        status = "multi_closure"

    return {
        "candidate_ids": sorted(current),
        "status": status,
        "initial_candidates": int(layer_logits.shape[1]),
        "witness_sizes": [len(x) for x in witness_sets],
        "remaining_after_each_witness": history[1:],
        "remaining_candidates": len(current),
        "entropy_bits": float(torch.log2(torch.tensor(float(len(current))).item())) if current else float("-inf"),
    }


def constrain_final_logits(final_logits: torch.Tensor, candidate_ids: list[int]):
    """Project final-layer logits onto the SOC-revealed set; empty means conflict."""
    if not candidate_ids:
        raise ValueError("SOC conflict: no admissible candidate; refusing to fabricate fallback.")
    mask = torch.zeros_like(final_logits, dtype=torch.bool)
    mask[candidate_ids] = True
    return final_logits.masked_fill(~mask, float("-inf"))
