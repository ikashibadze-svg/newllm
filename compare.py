"""Paired held-out next-byte benchmark. No tuning on test or test-time writes to memory."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from model import GPTConfig, GPTLanguageModel
from train import RelationHeads, read_bytes, sha256_file


def windows(data, size, count, seed):
    if not 0 < count <= len(data) - size:
        raise ValueError("Insufficient distinct windows or nonpositive sample count")
    starts = torch.randperm(
        len(data) - size, generator=torch.Generator().manual_seed(seed)
    )[:count]
    return data[starts[:, None] + torch.arange(size + 1)]


def encode(model, x):
    _, _, states, witnesses = model.forward_with_all_layers(x)
    return F.normalize(states.flatten(1), dim=-1), states[:, -1], witnesses


def retrieve(query, keys, values):
    scores, idx = (query @ keys.T).topk(min(32, len(keys)))
    probs = query.new_zeros(len(query), 256)
    return probs.scatter_add_(1, values[idx], (12 * scores).softmax(-1))


def constrain(heads, prev, h, witnesses):
    # Exact projection of (prev, delta, next) and (next, class) relations
    # conditional on estimated domains. Witnesses are correlated and fallible.
    delta = (torch.arange(256, device=h.device) - prev[:, None]) % 256

    def admitted(logits, k):
        return torch.zeros_like(logits, dtype=torch.bool).scatter_(
            1, logits.topk(k).indices, True
        )

    con = admitted(heads.delta(h), 32).gather(1, delta)
    con &= admitted(heads.kind(h), 2)[:, heads.classes]
    votes = torch.zeros_like(witnesses, dtype=torch.bool)
    votes.scatter_(2, witnesses.topk(64).indices, True)
    return con, con & votes.all(dim=1)


def project(p, mask):
    mass = p * mask
    total = mass.sum(1, keepdim=True)
    # Keep support for a true byte outside the learned candidate set.
    return torch.where(total > 0, 0.8 * mass / total.clamp_min(1e-30) + 0.2 * p, p)


def distributions(model, heads, memory, x):
    query, hidden, layers = encode(model, x)
    raw = layers[:, -1].softmax(-1)
    hp = retrieve(query, *memory)
    if heads is None:
        return {"Transformer": raw, "Transformer+H": 0.9 * raw + 0.1 * hp}, None
    con, soc = constrain(heads, x[:, -1], hidden, layers)
    return {
        "auxiliary training": raw,
        "CON": project(raw, con),
        "CON+SOC": project(raw, soc),
        "CON+SOC+H": project(0.9 * raw + 0.1 * hp, soc),
    }, soc


def recall(model, heads, memory, rows, name):
    """Greedy exact-word recall, including the space, with no target in the input."""
    groups = {}
    totals = {"name": 0, "toy": 0, "ending_name": 0}
    for story in rows:
        for field, marker, word in (
            ("name", "One day, ", story.split()[4]),
            ("ending_name", "time to go home. ", story.split()[4]),
            ("toy", "They played with the ", story.split(".")[0].split()[-1]),
        ):
            prefix = story.split(marker)[0] + marker
            groups.setdefault((field, len(prefix)), []).append((prefix, word + " "))
    device = memory[0].device
    for (field, length), items in groups.items():
        for start in range(0, len(items), 32):
            pairs = items[start : start + 32]
            x = torch.tensor([list(p.encode()) for p, _ in pairs], device=device)
            for _ in range(6):
                probs = distributions(
                    model, heads, memory, x[:, -model.config.block_size :]
                )[0]
                x = torch.cat((x, probs[name].argmax(1, keepdim=True)), 1)
            for gen, (_, expected) in zip(x[:, length:].tolist(), pairs):
                totals[field] += int(bytes(gen).startswith(expected.encode()))
    return {k: v / len(rows) for k, v in totals.items()}


@torch.inference_mode()
def benchmark(root, runs, samples=4096, patterns=4096, prompt="Once upon a time,"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = [root / (s + ".txt") for s in ("train", "validation", "test")]
    hashes = list(map(sha256_file, paths))
    if len(set(hashes)) != 3:
        raise ValueError("Duplicate corpus splits")
    base, con = [
        torch.load(runs / (arm + ".pt"), map_location="cpu", weights_only=True)
        for arm in ("base", "con")
    ]
    for field in (
        "config",
        "seed",
        "step",
        "steps",
        "batch_size",
        "learning_rate",
        "train_sha256",
        "validation_sha256",
    ):
        if base[field] != con[field]:
            raise ValueError("Mismatched runs: " + field)
    if [base["train_sha256"], base["validation_sha256"]] != hashes[:2]:
        raise ValueError("Corpus differs from training")
    if (base["variant"], con["variant"]) != ("base", "con") or base["step"] != base[
        "steps"
    ]:
        raise ValueError("Need completed baseline and CON checkpoints")
    cfg = GPTConfig(**base["config"])
    train = windows(read_bytes(paths[0]), cfg.block_size, patterns, 777)
    test = windows(read_bytes(paths[2]), cfg.block_size, samples, 2026)
    report = dict(
        samples=samples,
        patterns=patterns,
        hashes=hashes,
        batch_size=base["batch_size"],
        learning_rate=base["learning_rate"],
        device=str(device),
        torch_version=str(torch.__version__),
        threads=torch.get_num_threads(),
        prompt=prompt,
        seed=base["seed"],
        steps=base["step"],
        config=base["config"],
        metrics={},
        examples={},
        training={},
    )
    for ck in (base, con):
        model = GPTLanguageModel(cfg).to(device).eval()
        model.load_state_dict(ck["model_state_dict"])
        heads = None
        if ck["variant"] == "con":
            heads = RelationHeads(cfg.n_embd).to(device).eval()
            heads.load_state_dict(ck["relations"])
        report["training"][ck["variant"]] = dict(
            seconds=ck["seconds"],
            validation_raw_byte_ppl=ck["val_ppl"],
            parameters=sum(p.numel() for p in model.parameters())
            + (sum(p.numel() for p in heads.parameters()) if heads else 0),
        )
        keys = torch.cat(
            [
                encode(model, batch[:, :-1].to(device).long())[0]
                for batch in train.split(16)
            ]
        )
        memory = keys, train[:, -1].to(device).long()
        scores, counts, hits = {}, [], []
        for batch in test.split(16):
            x = batch.to(device).long()
            probs, mask = distributions(model, heads, memory, x[:, :-1])
            y = x[:, -1:]
            for name, p in probs.items():
                scores.setdefault(name, []).append(
                    torch.cat(
                        (
                            -p.gather(1, y).clamp_min(1e-30).log(),
                            p.argmax(1, keepdim=True) == y,
                        ),
                        1,
                    )
                )
            if mask is not None:
                counts.append(mask.sum(1))
                hits.append(mask.gather(1, y).flatten())
        for name, rows in scores.items():
            nll, acc = torch.cat(rows).double().mean(0).tolist()
            report["metrics"][name] = dict(
                nll=nll, byte_ppl=math.exp(nll), accuracy=acc
            )
        if counts:
            n, hit = torch.cat(counts), torch.cat(hits)
            report["soc"] = dict(
                conflicts=int((n == 0).sum()),
                unique=int((n == 1).sum()),
                correct_unique=int(((n == 1) & hit).sum()),
                target_retained=int(hit.sum()),
                mean_candidates=n.float().mean().item(),
            )
        out = list(prompt.encode()) or [32]
        name = "Transformer" if heads is None else "CON+SOC+H"
        if root.name == "stories":
            rows = paths[2].read_text().strip().split("\n\n")
            report.setdefault("word_recall", {})[name] = recall(
                model, heads, memory, rows, name
            )
        for _ in range(180):
            context = torch.tensor([out[-cfg.block_size :]], device=device)
            p = distributions(model, heads, memory, context)[0][name]
            out.append(int(p.argmax()))
        report["examples"][name] = bytes(out).decode(errors="replace")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/stories"))
    parser.add_argument("--runs", type=Path, default=Path("checkpoints"))
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--patterns", type=int, default=4096)
    parser.add_argument("--prompt", default="Once upon a time,")
    args = parser.parse_args()
    result = benchmark(args.data, args.runs, args.samples, args.patterns, args.prompt)
    text = json.dumps(result, indent=2, allow_nan=False)
    print(text)
    (args.runs / "report.json").write_text(text + "\n")
