#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run=checkpoints/english-cpu-1337
py=.venv/bin/python
"$py" - <<'PY'
from story_trial import *
base=torch.load(RUN/'base.pt',map_location='cpu',weights_only=True)
assert base['step']==base['steps']==10000 and base['variant']=='base'
assert base['train_sha256']==sha256_file(ROOT/'train.txt')
assert base['validation_sha256']==sha256_file(ROOT/'validation.txt')
assert base['batch_size']==8 and base['seed']==1337 and base['learning_rate']==.0007
assert base['config']==GPTConfig(block_size=192,n_embd=144).__dict__
assert len(list(pairs()))==272
assert replay(read_bytes(ROOT/'train.txt'),base).shape==(4096,193)
print("Verified data, baseline and 80000 training windows")
PY
resume=()
if [[ -f "$run/con.pt" ]]; then resume=(--resume); fi
"$py" -u train.py --data data/english/train.txt --val-data data/english/validation.txt \
  --variant con --out "$run/con.pt" --seed 1337 --width 144 --seq-len 192 \
  --batch-size 8 --steps 10000 --learning-rate .0007 --eval-interval 250 --eval-iters 8 \
  "${resume[@]}" 2>&1 | tee -a "$run/con.log"
"$py" -u story_trial.py 2>&1 | tee -a "$run/trial.log"
