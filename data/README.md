# Scientific training data

Run the preparation script from the repository root:

```bash
python prepare_data.py
```

It downloads the English arXiv paper corpus from Hugging Face:

- Dataset: `ccdv/arxiv-classification`
- Configuration: `no_ref` (removes class-label references from paper text)
- Revision: pinned in `prepare_data.py`
- Official source splits: train, validation, test
- Output: `data/scientific/train.txt`, `validation.txt`, `test.txt`, and `manifest.json`

The default download is intentionally capped to a manageable first experiment: up to 50 MB train, 5 MB validation, and 5 MB test. It streams the source rather than downloading the entire corpus. The raw data is not committed to Git; `data/` contents are gitignored.

The dataset card describes 33,388 arXiv papers (28,388 train, 2,500 validation, 2,500 test). Its documents are long-form scientific papers across 11 math and computer-science categories. See the source card for provenance and terms: https://huggingface.co/datasets/ccdv/arxiv-classification

Check the source dataset's licensing and underlying paper rights before redistributing or using the corpus commercially. This repository only stores the preparation code and metadata, not the source papers.

## Train

```bash
python train.py \
  --data data/scientific/train.txt \
  --val-data data/scientific/validation.txt \
  --steps 5000 \
  --batch-size 32 \
  --seq-len 256
```

For a small smoke test:

```bash
python train.py \
  --data data/scientific/train.txt \
  --val-data data/scientific/validation.txt \
  --steps 20 --batch-size 4 --seq-len 64 --eval-interval 10 --eval-iters 2
```
