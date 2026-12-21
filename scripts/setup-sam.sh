#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
mkdir -p .runtime/sam-cache
if [[ ! -x .venv-sam/bin/python ]]; then
    "${PYTHON:-python3}" -m venv .venv-sam
fi
py=.venv-sam/bin/python
pip=("$py" -m pip --disable-pip-version-check --cache-dir .runtime/sam-cache)

if ! "$py" -c 'import torch, torchvision; assert torch.__version__.split("+")[0] == "2.9.1" and torchvision.__version__.split("+")[0] == "0.24.1"' 2>/dev/null; then
    if [[ "$(uname -s)" == "Linux" ]]; then
        "${pip[@]}" install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
    else
        "${pip[@]}" install torch==2.9.1 torchvision==0.24.1
    fi
fi
"${pip[@]}" install -r requirements-sam.txt
"${pip[@]}" check
OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" "$py" scripts/prepare-sam.py
