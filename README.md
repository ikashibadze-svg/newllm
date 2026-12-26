# newllm — GPT-0.1

GPT-0.1 is a small decoder-only language model built and trained from scratch with PyTorch. It is the first executable baseline for the newllm research project.

## Initial architecture

- Approximately 10–11M parameters (exact count is printed by the training script)
- 6 Transformer decoder blocks
- 384-dimensional embeddings
- 6 attention heads
- 256-byte context window
- UTF-8 byte-level tokenizer (256 token IDs; no pretrained tokenizer)
- Causal self-attention and next-byte prediction
- Tied token embedding and language-model head weights

This is a research prototype, not a reproduction of the original 117M-parameter GPT-1 and not an instruction-tuned assistant. Because it uses byte-level tokens, a 256-token context is only 256 bytes, not 256 words.

## Setup

Python 3.10+ is recommended.

```bash
git clone https://github.com/ikashibadze-svg/newllm.git
cd newllm
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Prepare English scientific data

We use the public Hugging Face dataset `ccdv/arxiv-classification`, configuration `no_ref`. It contains long-form English arXiv papers across 11 mathematics and computer-science categories. The dataset provides official train, validation, and test splits; our preparation script preserves those splits to prevent document leakage.

```bash
python prepare_data.py
```

The script streams the dataset and applies conservative cleanup (Unicode normalization, whitespace normalization, null-byte removal, and optional removal of a trailing References/Bibliography section). It writes text files and a SHA-256 manifest under `data/scientific/`. Defaults cap the first run at 50 MB train, 5 MB validation, and 5 MB test. Raw data is not committed to Git.

Source and provenance: https://huggingface.co/datasets/ccdv/arxiv-classification

Check the source dataset's licensing and underlying paper rights before redistribution or commercial use.

## Train

```bash
python train.py \
  --data data/scientific/train.txt \
  --val-data data/scientific/validation.txt \
  --steps 5000 --batch-size 32 --seq-len 256
```

Quick smoke test:

```bash
python train.py \
  --data data/scientific/train.txt \
  --val-data data/scientific/validation.txt \
  --steps 20 --batch-size 4 --seq-len 64 --eval-interval 10 --eval-iters 2
```

Training automatically uses CUDA when available. Checkpoints are written to `checkpoints/gpt01-scientific.pt`.

## Generate

```bash
python generate.py --checkpoint checkpoints/gpt01-scientific.pt --prompt "Abstract"
```

## Test

```bash
python -m pytest -q
```

## Research discipline

Record dataset revision, split sizes, hashes, random seed, parameter count, training bytes, validation loss/perplexity, hardware, throughput, and checkpoint hash for every run. Keep the baseline unchanged while V6, SOC, and CON are developed as isolated experiments and compared on identical data and evaluation protocols.
