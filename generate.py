"""Generate text from a trained GPT-0.1 checkpoint."""
import argparse

import torch

from model import GPTConfig, GPTLanguageModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/gpt01.pt")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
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

    # GPT-0.1 uses raw UTF-8 bytes as token IDs.
    prompt_ids = list(args.prompt.encode("utf-8")) or [32]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(idx, args.tokens, args.temperature)[0].tolist()
    print(bytes(output).decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
