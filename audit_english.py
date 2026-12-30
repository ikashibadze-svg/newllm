"""Generate before opening any corpus. Check exact overlap only after sampling."""
import hashlib
import math
from pathlib import Path

import torch
from model import GPTConfig, GPTLanguageModel


@torch.inference_mode()
def main():
    path = Path("checkpoints/english-cpu-1337/base.pt")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    cfg = GPTConfig(**ck["config"])
    assert ck["variant"] == "base" and ck["step"] == ck["steps"]
    model = GPTLanguageModel(cfg).eval()
    model.load_state_dict(ck["model_state_dict"])
    prompts = ["A tiny fox found a purple key.", "The moon fell into a cup.", " "]
    samples = []
    for prompt in prompts:
        for seed in [731, 905]:
            torch.manual_seed(seed)
            x = torch.tensor([list(prompt.encode())])
            output = bytes(model.generate(x, 300, .8)[0, x.size(1):].tolist())
            samples.append((prompt, seed, output))
            print("PROMPT", repr(prompt), "seed", seed, "NEW", repr(output.decode(errors="replace")), flush=True)

    root = Path("data/english")
    train = (root / "train.txt").read_bytes()
    assert hashlib.sha256(train).hexdigest() == ck["train_sha256"]
    for prompt, seed, out in samples:
        hits = sum(out[i:i+64] in train for i in range(0, len(out)-63, 16))
        print(repr(prompt), seed, "prompt seen", prompt.encode() in train,
              "full continuation seen", out in train, "64-byte matches (stride 16)", hits)
    test = (root / "test.txt").read_bytes()
    assert hashlib.sha256(test).hexdigest() not in (ck["train_sha256"], ck["validation_sha256"])
    x = torch.tensor(list(test[:256*cfg.block_size+1]))
    batches = list(zip(x[:-1].view(256,-1).split(8), x[1:].view(256,-1).split(8)))
    torch.manual_seed(ck["seed"])
    fresh = GPTLanguageModel(cfg).eval()
    for label, net in [("random", fresh), ("trained", model)]:
        loss = sum(net(a,b)[1].item() for a,b in batches)/len(batches)
        print(label, "held-out byte-PPL", math.exp(loss))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
