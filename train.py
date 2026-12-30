"""Train NEWLLM v0.2 from UTF-8 text using next-byte prediction."""

import argparse
import hashlib
import math
import random
import time
from pathlib import Path

import torch

from model import GPTConfig, GPTLanguageModel


def read_bytes(path: Path) -> torch.Tensor:
    raw = path.read_bytes()
    if len(raw) < 2:
        raise ValueError(f"Corpus is empty or too small: {path}")
    # uint8 keeps the corpus compact in host RAM; batches are converted to int64.
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


def get_batch(data, batch_size, seq_len, device, generator=None):
    starts = torch.randint(len(data) - seq_len, (batch_size, 1), generator=generator)
    batch = data[starts + torch.arange(seq_len + 1)].to(device=device, dtype=torch.long)
    return batch[:, :-1], batch[:, 1:]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Training text file")
    parser.add_argument(
        "--val-data", type=Path, default=None, help="Independent validation text file"
    )
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--variant", choices=["base", "con"], default="base")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--prompt", default="Once upon a time,")
    parser.add_argument(
        "--out", type=Path, default=Path("checkpoints/gpt01-scientific.pt")
    )
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Training corpus not found: {args.data}. Run prepare_data.py first."
        )
    if args.val_data is not None and not args.val_data.exists():
        raise FileNotFoundError(f"Validation corpus not found: {args.val_data}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_data = read_bytes(args.data)
    if args.val_data is not None:
        val_data = read_bytes(args.val_data)
        split_mode = "official independent validation split"
    else:
        # Fallback only for manually supplied corpora; prefer --val-data for research.
        split = max(1, int(0.9 * len(train_data)))
        val_data = train_data[split:]
        train_data = train_data[:split]
        split_mode = "sequential 90/10 fallback split"

    if len(train_data) <= args.seq_len + 1 or len(val_data) <= args.seq_len + 1:
        raise ValueError(
            "Train and validation files must each contain more than seq_len + 1 bytes."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = GPTConfig(block_size=args.seq_len, n_embd=args.width)
    if min(args.steps, args.eval_interval, args.eval_iters, args.batch_size) < 1:
        parser.error("Positive steps and batch/evaluation sizes required")
    if args.stop_at is not None and not 1 <= args.stop_at <= args.steps:
        parser.error("--stop-at must lie within the schedule")
    model = GPTLanguageModel(config).to(device)
    heads = RelationHeads(args.width).to(device) if args.variant == "con" else None
    params = list(model.parameters()) + (
        [] if heads is None else list(heads.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate)
    spec = dict(
        config=config.__dict__,
        variant=args.variant,
        seed=args.seed,
        train_sha256=sha256_file(args.data),
        validation_mode=split_mode,
        validation_sha256=sha256_file(args.val_data) if args.val_data else None,
        batch_size=args.batch_size,
        steps=args.steps,
        learning_rate=args.learning_rate,
    )
    if spec["train_sha256"] == spec["validation_sha256"]:
        parser.error("Training and validation must differ")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    batches = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed + 1)  # identical dropout stream across arms
    start, elapsed = 0, 0.0
    if args.resume:
        saved = torch.load(args.out, map_location="cpu", weights_only=True)
        if any(saved.get(k) != v for k, v in spec.items()) or "optimizer" not in saved:
            parser.error(
                "Run settings or corpus changed, or legacy weights lack optimizer"
            )
        model.load_state_dict(saved["model_state_dict"])
        if heads is not None:
            heads.load_state_dict(saved["relations"])
        optimizer.load_state_dict(saved["optimizer"])
        batches.set_state(saved["batches"])
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda" and saved["cuda"] is not None:
            torch.cuda.set_rng_state(saved["cuda"])
        start, elapsed = saved["step"], saved["seconds"]
    elif args.out.exists():
        parser.error("Output exists. Use --resume or a fresh --out")
    print(
        device, args.variant, sum(p.numel() for p in params), "parameters", flush=True
    )
    warm = max(1, min(200, args.steps // 20))
    end = args.stop_at or args.steps
    print("RESUME" if args.resume else "FRESH random initialization", start, args.data, spec["train_sha256"], flush=True)
    wall = tick = time.monotonic()
    for step in range(start + 1, end + 1):
        progress = (step - warm) / max(1, args.steps - warm)
        factor = (
            step / warm if step <= warm else 0.55 + 0.45 * math.cos(math.pi * progress)
        )
        optimizer.param_groups[0]["lr"] = args.learning_rate * factor
        x, y = get_batch(train_data, args.batch_size, args.seq_len, device, batches)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y) if heads is None else heads.objective(model, x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == start + 50 or step % args.eval_interval == 0:
            rate = (time.monotonic() - wall) / (step - start)
            print(f"step={step} seconds/step={rate:.3f} ETA={(end-step)*rate/60:.1f} min", flush=True)
        if step % args.eval_interval and step != end:
            continue
        elapsed += time.monotonic() - tick
        model.eval()
        valid = torch.Generator().manual_seed(args.seed + 2)
        with (
            torch.inference_mode(),
            torch.random.fork_rng(devices=[0] if device.type == "cuda" else []),
        ):
            losses = []
            for _ in range(args.eval_iters):
                vx, vy = get_batch(
                    val_data, args.batch_size, args.seq_len, device, valid
                )
                losses.append(model(vx, vy)[1].item())
            ppl = math.exp(sum(losses) / len(losses))
            torch.manual_seed(1234)
            prompt = torch.tensor([list(args.prompt.encode()) or [32]], device=device)
            sample = bytes(model.generate(prompt, 160, 0.7)[0].tolist()).decode(
                errors="replace"
            )
        model.train()
        print(
            f"{step}/{args.steps} bytes={step * args.batch_size * args.seq_len} "
            f"val byte-PPL (raw)={ppl:.3f} train={elapsed:.1f}s\n{sample}",
            flush=True,
        )
        tmp = args.out.with_name(args.out.name + ".tmp")
        torch.save(
            dict(
                **spec,
                step=step,
                seconds=elapsed,
                val_ppl=ppl,
                sample=sample,
                model_state_dict=model.state_dict(),
                optimizer=optimizer.state_dict(),
                relations=heads.state_dict() if heads is not None else None,
                batches=batches.get_state(),
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None,
            ),
            tmp,
        )
        tmp.replace(args.out)
        tick = time.monotonic()


class RelationHeads(torch.nn.Module):
    """Learn the relation next = (previous + delta) mod 256 and next's byte class."""

    def __init__(self, width):
        super().__init__()
        self.delta = torch.nn.Linear(width, 256)
        self.kind = torch.nn.Linear(width, 6)
        classes = [
            0
            if i in b" \t\r\n"
            else 1
            if 97 <= i <= 122
            else 2
            if 65 <= i <= 90
            else 3
            if 48 <= i <= 57
            else 4
            if i < 128
            else 5
            for i in range(256)
        ]
        self.register_buffer("classes", torch.tensor(classes))

    def objective(self, model, x, y):
        import torch.nn.functional as F

        states = model._all_hidden_states(x)
        hidden = model.ln_f(states[:, -1])
        logits = model.lm_head(hidden)
        ce = lambda z, t: F.cross_entropy(z.flatten(0, 1), t.flatten())
        loss = ce(logits, y) + 0.15 * ce(self.delta(hidden), (y - x) % 256)
        loss = loss + 0.1 * ce(self.kind(hidden), self.classes[y])
        # Calibrate intermediate SOC witnesses on every eighth position.
        early = model.lm_head(model.ln_f(states[:, :-1, 7::8]))
        if early.numel():
            targets = y[:, None, 7::8].expand(early.shape[:-1])
            loss = loss + 0.15 * F.cross_entropy(
                early.reshape(-1, 256), targets.reshape(-1)
            )
        return logits, loss


if __name__ == "__main__":
    main()
