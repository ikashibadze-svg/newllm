#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m venv .venv
.venv/bin/python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install 'numpy>=1.26,<3' 'pytest>=8,<10'
OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
