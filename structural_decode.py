"""Experimental V6 + SOC + CON decoding for GPT-0.1.

CON: empirical byte-context -> next-byte constraint memory built from train only.
V6: choose the shortest context order whose support and entropy make it sufficient.
SOC: intersect GPT top-k candidates with CON-supported next bytes.
A UTF-8 state constraint prevents malformed continuation bytes.

The baseline model/checkpoint is never modified. If structural constraints have
no valid intersection, decoding safely falls back to the GPT distribution.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from model import GPTConfig, GPTLanguageModel


def utf8_allowed_next(prefix: bytes) -> np.ndarray:
    """Return byte IDs that keep a UTF-8 prefix valid (possibly incomplete)."""
    allowed = np.zeros(256, dtype=bool)
    # Find the lead byte of a possible incomplete trailing code point.
    i = len(prefix) - 1
    while i >= 0 and (prefix[i] & 0xC0) == 0x80:
        i -= 1
    if i >= 0:
        lead = prefix[i]
        trailing = len(prefix) - i - 1
        expected = 1 if 0xC2 <= lead <= 0xDF else (
            2 if 0xE0 <= lead <= 0xEF else (
                3 if 0xF0 <= lead <= 0xF4 else 0
            )
        )
        if expected and trailing < expected:
            lo, hi = 0x80, 0xBF
            if trailing == 0:
                if lead == 0xE0:
                    lo = 0xA0
                elif lead == 0xED:
                    hi = 0x9F
                elif lead == 0xF0:
                    lo = 0x90
                elif lead == 0xF4:
                    hi = 0x8F
            allowed[lo:hi + 1] = True
            return allowed

    # Printable ASCII, tab/newline, and legal UTF-8 leading bytes.
    allowed[0x09] = True
    allowed[0x0A] = True
    allowed[0x20:0x7F] = True
    allowed[0xC2:0xF5] = True
    return allowed


class StructuralMemory:
    def __init__(self, path: Path):
        archive = np.load(path)
        self.counts1 = archive["counts1"]
        self.counts2 = archive["counts2"]

    @staticmethod
    def entropy(counts: np.ndarray) -> float:
        total = int(counts.sum())
        if total <= 0:
            return math.inf
        probs = counts[counts > 0].astype(np.float64) / total
        return float(-(probs * np.log2(probs)).sum())

    def select_v6_context(self, prefix: bytes, min_support: int, max_entropy: float):
        """Select minimal sufficient context order; return (order, counts)."""
        candidates = []
        if len(prefix) >= 1:
            c1 = self.counts1[prefix[-1]]
            if int(c1.sum()) >= min_support:
                candidates.append((1, c1))
        if len(prefix) >= 2:
            key = prefix[-2] * 256 + prefix[-1]
            c2 = self.counts2[key]
            if int(c2.sum()) >= min_support:
                candidates.append((2, c2))

        # V6 selects the least context needed to meet the structural-ambiguity bound.
        for order, counts in candidates:
            if self.entropy(counts) <= max_entropy:
                return order, counts
        # If no context meets the bound, use the most specific adequately supported one.
        if candidates:
            return candidates[-1]
        return 0, None


def generate(model, prompt: str, memory: StructuralMemory, tokens: int, temperature: float,
             top_k: int, min_support: int, max_entropy: float, structural_weight: float,
             seed: int, device: torch.device):
    torch.manual_seed(seed)
    output = bytearray(prompt.encode("utf-8"))
    stats = {"v6_order_1": 0, "v6_order_2": 0, "soc_applied": 0,
             "soc_fallback": 0, "utf8_only": 0}
    model.eval()

    for _ in range(tokens):
        context = torch.tensor([list(output[-model.config.block_size:])],
                               dtype=torch.long, device=device)
        with torch.no_grad():
            logits, _ = model(context)
            logits = logits[0, -1].float() / temperature

        valid = utf8_allowed_next(bytes(output))
        v6_order, con_counts = memory.select_v6_context(bytes(output), min_support, max_entropy)
        allowed = valid.copy()
        structural_scores = np.zeros(256, dtype=np.float32)

        if con_counts is not None:
            observed = con_counts > 0
            allowed &= observed
            total = float(con_counts.sum())
            if total > 0:
                structural_scores = np.log((con_counts.astype(np.float64) + 0.05) / (total + 0.05 * 256)).astype(np.float32)
            stats[f"v6_order_{v6_order}"] += 1
        else:
            stats["utf8_only"] += 1

        # SOC intersection: GPT's shortlist ∩ CON constraints ∩ UTF-8 validity.
        shortlist = torch.topk(logits, k=min(top_k, logits.numel())).indices.cpu().numpy()
        shortlist_mask = np.zeros(256, dtype=bool)
        shortlist_mask[shortlist] = True
        soc_mask = allowed & shortlist_mask

        if con_counts is not None and soc_mask.any():
            stats["soc_applied"] += 1
            final_mask = soc_mask
        else:
            stats["soc_fallback"] += 1
            final_mask = valid & shortlist_mask
            if not final_mask.any():
                final_mask = valid

        mask_tensor = torch.from_numpy(final_mask).to(device=device)
        logits = logits.masked_fill(~mask_tensor, float("-inf"))
        if con_counts is not None and final_mask.any() and np.any(final_mask & (structural_scores != 0)):
            score_tensor = torch.from_numpy(structural_scores).to(device=device)
            logits = logits + structural_weight * score_tensor

        probs = torch.softmax(logits, dim=-1)
        if not torch.isfinite(probs).all() or probs.sum() <= 0:
            # Last-resort safe fallback to a valid UTF-8 byte.
            candidates = np.flatnonzero(valid)
            next_id = int(candidates[0])
        else:
            next_id = int(torch.multinomial(probs, num_samples=1).item())
        output.append(next_id)

    return bytes(output), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gpt01-scientific-500.pt"))
    parser.add_argument("--memory", type=Path, default=Path("data/scientific/con_memory.npz"))
    parser.add_argument("--prompt", default="The results demonstrate that")
    parser.add_argument("--tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--max-entropy", type=float, default=3.5)
    parser.add_argument("--structural-weight", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["config"])
    model = GPTLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    memory = StructuralMemory(args.memory)

    generated, stats = generate(
        model, args.prompt, memory, args.tokens, args.temperature, args.top_k,
        args.min_support, args.max_entropy, args.structural_weight, args.seed, device
    )
    print(generated.decode("utf-8", errors="ignore"))
    print("\n--- Structural diagnostics ---")
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
