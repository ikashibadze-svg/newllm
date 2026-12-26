# newllm — GPT-0.1

GPT-0.1 is a small decoder-only language model built and trained from scratch with PyTorch. It is the first executable baseline for the newllm research project.

## Initial architecture

- Approximately 10–11M parameters (exact count is printed by the training script)
- 6 Transformer decoder blocks
- 384-dimensional embeddings
- 6 attention heads
- 256-token context window
- UTF-8 byte-level tokenizer (256 token IDs; no pretrained tokenizer)
- Causal self-attention and next-token prediction
- Tied token embedding and language-model head weights

This is a research prototype, not a reproduction of the original 117M-parameter GPT-1 and not an instruction-tuned assistant.

## Setup

Python 3.10+ is recommended.

```bash
git clone https://github.com/ikashibadze-svg/newllm.git
cd newllm
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Prepare training text

Create a UTF-8 text file. For example:

```bash
mkdir -p data
# Put your own permitted training text in data/train.txt
```

The byte tokenizer maps every UTF-8 byte to an ID from 0 to 255. This makes the first version simple and reproducible, though it is less token-efficient than BPE.

## Train

```bash
python train.py --data data/train.txt --steps 5000 --batch-size 32
```

For a quick smoke test:

```bash
python train.py --data data/train.txt --steps 20 --batch-size 4 --seq-len 64 --eval-interval 10
```

Training automatically uses CUDA when available. Checkpoints are written to `checkpoints/gpt01.pt`.

## Generate

```bash
python generate.py --checkpoint checkpoints/gpt01.pt --prompt "Once upon a time"
```

## Test

```bash
python -m pytest -q
```

## Research discipline

The baseline must remain unchanged while experimental variants are developed separately. Record the dataset, random seed, parameter count, training tokens, validation loss/perplexity, hardware, throughput, and checkpoint hash for every run.

V6, SOC, and CON are not implemented in this baseline yet. They will be added as isolated experiments and compared against this reference implementation using identical data and evaluation protocols.
