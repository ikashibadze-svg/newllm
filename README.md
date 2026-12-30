# NEWLLM v0.2

Train a six-layer Transformer from random weights, inspect its continuations, then
compare it with a second model trained with byte relations and intermediate supervision.

[Open in GitHub Codespaces](https://codespaces.new/ikashibadze-svg/newllm?ref=main)
[First CPU benchmark and limitations](results/README.md)


## First run on CPU

Wait for the dev container to finish installing PyTorch and running the tests.
In an existing Linux x86-64 Codespace with Python 3.12, run `bash setup_cpu.sh` once.
The first exercise is offline after installation.

```bash
bash run.sh base
bash run.sh sample stories "Once upon a time, Lily had a red kite."
bash run.sh compare
```

Inspect the sample before comparing. The prompt is printed as part of the output.
Look for changes to Lily's name and the kite. The small corpus uses one English
story grammar with combinations of names, objects, colours, places and friends.
The 500 validation and 500 test stories are distinct from training stories but
share the template. Fluent sentences here only establish that training works.

Each arm sees 1,200 × 8 × 128 = 1,228,800 byte targets. Inspect sampled text
and raw validation byte perplexity every 300 updates. Repeating a command
resumes the last saved step or skips completed training. Interrupted updates
since the last save will be repeated. Files live under
`checkpoints/stories-1337/` including base.pt, con.pt, logs and report.json.
Keep a copy before deleting the Codespace. Training saves optimizer, RNG and
data sampler state alongside weights. Old GPT-0.1 weights support inference only.
For a separate replication use `SEED=42 bash run.sh compare`.

## Beyond the template

```bash
bash run.sh base english-cpu
bash run.sh sample english-cpu "Once upon a time, a little girl"
bash run.sh compare english-cpu
```

These commands stream [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
on first use, require network access, and take substantially longer. We assign
whole stories from its train stream to local validation, test and training sets,
skip exact whitespace-normalized repeats and record SHA-256 hashes. Preserve
the local splits for replication since the upstream dataset can change.

| Profile | Width | Context in bytes | Steps | Training byte targets per arm |
| --- | ---: | ---: | ---: | ---: |
| stories | 96 | 128 | 1,200 | 1,228,800 |
| english-cpu | 144 | 192 | 10,000 | 15,360,000 |
| english | 384 | 256 | 25,000 | 102,400,000 |
| scientific | 384 | 256 | 25,000 | 102,400,000 |

For the original 10.84M model use `bash run.sh base english` or
`bash run.sh base scientific`, then `bash run.sh compare` with the same profile.
Prefer GPU for these runs. On a CUDA host use a CUDA-enabled Python environment
with requirements.txt instead of setup_cpu.sh. The launcher prefers .venv if present.
All profiles start from scratch. There is no chat or instruction training.

## Reading the benchmark

Both arms start from the same backbone weights and use matched batches,
dropout seeds, AdamW, warmup, cosine decay and clipping. Additional heads add
262 × (width + 1) parameters. Equal data and steps do not imply equal compute.
Reported training seconds exclude validation, saving and memory construction.

* **Transformer** uses next-byte cross entropy. **Transformer+H** mixes in
  10% one-step Hopfield retrieval from its own training windows.
* **Auxiliary training** uses the second model's raw output. Its training loss
  adds 0.15 × next-byte delta loss, 0.10 × byte-class loss and 0.15 × intermediate
  prediction loss every eighth position across the first five layers.
* **CON** projects two finite relations onto the next byte. A candidate must
  have a predicted top-32 delta from the previous byte modulo 256 and a top-2
  byte class. This is a vectorized byte-level experiment with learned domains.
  It does not establish semantic or logical reasoning.
* **CON+SOC** additionally intersects the six layers' top-64 sets. The layers
  are correlated. An empty intersection falls back to the unprojected input
  distribution. Otherwise 20% of the original distribution is retained to
  avoid ruling out the correct answer with absolute certainty.
* **CON+SOC+H** mixes 10% Hopfield probability before the projection. Each
  model stores 4,096 normalized six-layer keys from train only, retrieves 32
  neighbours by cosine similarity and uses softmax with beta 12. No test updates.

The benchmark scores the same 4,096 test windows for each method. Lower NLL
and byte-PPL are better. Higher exact next-byte accuracy is better. Test windows
can overlap. SOC reports unique and correct-unique counts separately. For
stories, word recall requires the full word and following space generated
greedily from the true prefix, separately at three positions. The JSON examples
are greedy while training previews sample at temperature 0.7. Tune only on
validation and rerun multiple seeds before drawing conclusions.

---

# GPT-0.1 reference and legacy commands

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

## Experimental V6 + SOC + CON decoding

This is a first, explicitly provisional operationalization of the ideas for byte-level next-token decoding. It does not modify GPT weights or the baseline generator.

1. Build CON transition memory from the training split only:
   ```bash
   python build_con_memory.py
   ```
2. Run the unchanged baseline with a fixed seed:
   ```bash
   python generate.py --checkpoint checkpoints/gpt01-scientific-500.pt --prompt "The results demonstrate that" --tokens 150 --temperature 0.7 --seed 1234
   ```
3. Run the experimental structural decoder with the same checkpoint, prompt, token count, temperature and seed:
   ```bash
   python structural_decode.py --checkpoint checkpoints/gpt01-scientific-500.pt --memory data/scientific/con_memory.npz --prompt "The results demonstrate that" --tokens 150 --temperature 0.7 --seed 1234
   ```
4. Run tests:
   ```bash
   python -m pytest -q
   ```

Prototype interpretation:
- **CON:** stores observed one- and two-byte context to next-byte counts from training data.
- **V6:** selects the shortest context order meeting minimum support and an entropy bound; otherwise uses the most specific supported context.
- **SOC:** intersects the GPT top-k shortlist with CON-supported next bytes. Empty intersections fall back to UTF-8-valid GPT candidates.
- **UTF-8 structural constraint:** prevents invalid byte continuations in generated output.

This experiment tests local byte-level structural guidance. It is not yet a full implementation of ConDelta, SOC Constraint Revelation, or V6 Macroscopic Collapse, and it cannot establish semantic reasoning or general model acceleration. Compare outputs and held-out validation metrics before drawing conclusions.

## Hopfield associative-memory experiment

The Hopfield prototype stores normalized final hidden states from sampled training-split context windows. Each key is paired with the observed next byte. At generation time, a Modern-Hopfield-style softmax attention retrieves a distribution over next bytes, which is mixed with the unchanged GPT probability distribution.

Build 4,096 associative patterns (CPU is supported, but this may take time):

```bash
python build_hopfield_memory.py \
  --checkpoint checkpoints/gpt01-scientific-500.pt \
  --data data/scientific/train.txt \
  --patterns 4096 --batch-size 16
```

Run the Hopfield-assisted decoder:

```bash
python hopfield_decode.py \
  --checkpoint checkpoints/gpt01-scientific-500.pt \
  --memory data/scientific/hopfield_memory.npz \
  --prompt "The results demonstrate that" \
  --tokens 150 --temperature 0.7 --seed 1234
```

The default mixture weight is `alpha=0.25`; `alpha=0` is GPT-only and `alpha=1` is memory-only. This is an experimental associative retrieval baseline, not proof of a full Hopfield neural network or guaranteed semantic improvement. Keep the same checkpoint, prompt, seed, and decoding settings for comparisons.


# Theory-faithful reference engines

The earlier `structural_decode.py` and `build_con_memory.py` scripts are retained as legacy byte n-gram / Top-K heuristic baselines. They are **not** implementations of the full theories. The following modules provide explicit, testable mathematical reference implementations:

- `con.py`: finite-domain ConDelta relations over shared variables, boundary conditions, exact admissible-state intersection, unique/multiple/conflict closure, and query-specific projection.
- `soc.py`: monotone candidate-space revelation by witness intersection, exact remaining-state entropy, plus the tested affine-modular and GF(2) witness-recovery examples.
- `v6.py`: a concrete V6 realization for periodic incompressible vector fields: local drift, global divergence violation, spectral Poisson tension solve, and global gradient projection. This is a well-defined reference case, not a claim that every neural hidden-state space is a physical vector field.
- `hopfield_attractor.py`: iterative Modern-Hopfield-style associative-state retrieval with convergence and energy diagnostics. Build its frozen-GPT context memory with `build_hopfield_memory.py`.
- `l52.py`: L5.2 deterministic control layer. A semantic detector supplies atomic part IDs; code performs universal set-based intent selection, canonical state projection, deterministic rendering, and SHA-256 certification. The semantic detector itself is not replaced by string matching.

## Run mathematical reference tests

```bash
git pull origin main
pip install -r requirements.txt
python -m pytest -q
```

## Run standalone reference experiments

### CON finite-domain closure, SOC witness revelation, V6 projection and L5.2
These are covered by `tests/test_con_soc_v6_l52.py`. They use small exact systems with known answers.

### Hopfield attractor retrieval

```bash
python build_hopfield_memory.py \
  --checkpoint checkpoints/gpt01-scientific-500.pt \
  --data data/scientific/train.txt \
  --patterns 4096 --batch-size 16

python hopfield_attractor.py \
  --checkpoint checkpoints/gpt01-scientific-500.pt \
  --memory data/scientific/hopfield_memory.npz \
  --prompt "The results demonstrate that" \
  --tokens 150 --temperature 0.7 --alpha 0.25 --seed 1234
```

The modules are mathematically explicit reference engines, but their integration into GPT token generation remains an experiment. In particular, V6's divergence-free projection must not be applied to arbitrary language-model activations until a justified state representation and global constraint are defined. Likewise, CON/SOC closure must operate on explicit candidate states and admissibility relations, not on arbitrary byte-frequency tables.


## Six-layer Hopfield, SOC witnesses and collapse

The previous Hopfield memory file was built from only the final layer and is **not compatible** with the new joint six-layer key. Rebuild it after pulling the changes:

```bash
python build_hopfield_memory.py \
  --checkpoint checkpoints/gpt01-scientific-500.pt \
  --data data/scientific/train.txt \
  --patterns 4096 --batch-size 8
```

The new memory key concatenates the six final-position hidden states into one joint state of dimension `6 × n_embd`. Short prompts now use their actual length without artificial NUL bytes. Memory retrieval may be weaker for short contexts.

Run six-layer Hopfield attractor generation:

```bash
python hopfield_attractor.py \
  --checkpoint checkpoints/gpt01-scientific-500.pt \
  --memory data/scientific/hopfield_memory.npz \
  --prompt "The results demonstrate that" \
  --tokens 100 --temperature 0.7 --alpha 0.25 --seed 1234
```

Run six correlated layer witnesses and SOC intersection:

```bash
python six_layer_decode.py \
  --checkpoint checkpoints/gpt01-scientific-500.pt \
  --prompt "The results demonstrate that" \
  --tokens 100 --witness-top-k 64 --seed 1234
```

Each layer's state is projected through the shared final LayerNorm and language-model head. The six top-k candidate sets are intersected. Empty intersection is reported as conflict; multiple candidates remain ambiguous; a singleton is unique collapse. This is a concrete six-witness byte-level SOC experiment, not yet a semantic proof system.

**V6 note:** the current `v6.py` is a six-layer-independent reference solver for a periodic incompressible field, not a projection over the six neural hidden layers. We must define the actual global invariant/constraint on the stacked neural state before applying V6 collapse to those activations. We do not silently invent that invariant.
