#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
py=python
if [[ -x .venv/bin/python ]]; then py=.venv/bin/python; fi
mode=${1:-base}
corpus=${2:-stories}
seed=${SEED:-1337}
root="data/${corpus%-cpu}"
run="checkpoints/$corpus-$seed"
mkdir -p "$run"
prompt='Once upon a time,'
case "$corpus" in
  stories)
    "$py" stories.py
    args=(--width 96 --seq-len 128 --batch-size 8 --steps 1200 --learning-rate .001 --eval-interval 300 --eval-iters 4) ;;
  english|english-cpu|scientific)
    if [[ ! -s "$root/train.txt" ]]; then
      "$py" -m pip install 'datasets>=3,<5'
      if [[ "$corpus" == english* ]]; then "$py" english.py; else "$py" prepare_data.py; fi
    fi
    args=(--width 384 --seq-len 256 --batch-size 16 --steps 25000 --learning-rate .0003 --eval-interval 250 --eval-iters 12)
    if [[ "$corpus" == english-cpu ]]; then
      args=(--width 144 --seq-len 192 --batch-size 8 --steps 10000 --learning-rate .0007 --eval-interval 250 --eval-iters 8)
    fi
    if [[ "$corpus" == scientific ]]; then prompt='The results demonstrate that'; fi ;;
  *) echo 'Expected stories, english-cpu, english or scientific' >&2; exit 2 ;;
esac
fit() {
  local file="$run/$1.pt"
  local resume=()
  if [[ -f "$file" ]]; then resume=(--resume); fi
  "$py" -u train.py --data "$root/train.txt" --val-data "$root/validation.txt" \
    --variant "$1" --out "$file" --seed "$seed" --prompt "$prompt" \
    "${args[@]}" "${resume[@]}" 2>&1 | tee -a "$run/$1.log"
}
case "$mode" in
  base) fit base ;;
  sample) "$py" generate.py --checkpoint "$run/base.pt" --prompt "${3:-$prompt}" --tokens 200 --temperature .7 --seed 1234 ;;
  compare)
    fit base
    fit con
    "$py" compare.py --runs "$run" --data "$root" --prompt "$prompt" ;;
  *) echo 'Expected base, sample or compare' >&2; exit 2 ;;
esac
