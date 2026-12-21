#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for program in ffmpeg ffprobe; do
    command -v "$program" >/dev/null || { echo "Instale FFmpeg e FFprobe para preparar o editor." >&2; exit 1; }
done
encoders=$(ffmpeg -hide_banner -encoders 2>/dev/null)
for encoder in libx264 libx264rgb; do
    grep -qw "$encoder" <<<"$encoders" || { echo "FFmpeg precisa do encoder $encoder." >&2; exit 1; }
done

python_bin=${PYTHON:-python3}
"$python_bin" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else "Selecione Python 3.10, 3.11 ou 3.12 com PYTHON.")'
if [[ ! -x .venv-editor/bin/python ]]; then
    "$python_bin" -m venv .venv-editor
fi
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-"$PWD/.cache/pip"}
.venv-editor/bin/python -m pip install -r requirements.txt
.venv-editor/bin/python -m pip check
bash scripts/setup-sam.sh
