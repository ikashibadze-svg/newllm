#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# A Codespaces rebuild can remove the interpreter targeted by .venv/bin/python.
supported='import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 13)'
if ! .venv/bin/python -I -c "$supported; assert sys.prefix != sys.base_prefix; import pip" 2>/dev/null; then
  base=""
  for candidate in python3.12 python3.11 python3.13 python3.10 python3 python; do
    if path=$("$candidate" -I -c "$supported; print(sys._base_executable)" 2>/dev/null) &&
       "$path" -I -c "$supported; import venv, ensurepip" 2>/dev/null; then
      base="$path"
      break
    fi
  done
  if [[ -z "$base" ]]; then
    echo "Need Python 3.10–3.13 with venv and ensurepip. Rebuild the Codespace using the repository dev container." >&2
    exit 1
  fi
  if [[ -e .venv || -L .venv ]]; then
    backup=$(mktemp -d .venv.backup.XXXXXXXX)
    mv .venv "$backup/original"
    echo "Previous environment preserved in $backup/original"
  fi
  echo "Creating .venv with $base"
  "$base" -m venv --copies .venv
fi
.venv/bin/python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install 'numpy>=1.26,<3' 'pytest>=8,<10'
OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
