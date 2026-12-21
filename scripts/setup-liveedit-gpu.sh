#!/usr/bin/env bash
# Prepare single-GPU v2v inference for the vendored cp-cp/LiveEdit checkout.
set -euo pipefail

usage() {
  cat <<'HELP'
Uso: bash scripts/setup-liveedit-gpu.sh [--check | --dependencies-only]

--check  Verifica os pré-requisitos da máquina sem instalar ou baixar arquivos.
--dependencies-only  Instala e testa o runtime CUDA. Deixa o download dos pesos para outra etapa.
Requer Linux x86_64, Python 3.10 com venv e headers, compilador C++ e GPU
NVIDIA com BF16 (Ampere ou mais recente), driver compatível e toolkit CUDA
11.8, 12.6 ou 12.8. O toolkit de desenvolvimento fornece nvcc.
Para selecionar executáveis, use PYTHON (padrão python3.10) e CUDA_HOME.
MAX_JOBS controla o paralelismo ao compilar flash-attn (padrão 2).
HELP
}
die() { printf 'LiveEdit: %s\n' "$*" >&2; exit 1; }
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  ''|--check|--dependencies-only) ;;
  *) usage >&2; exit 2 ;;
esac
(( $# <= 1 )) || { usage >&2; exit 2; }

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
upstream="$root/vendor/LiveEdit"
venv="$root/.venv-liveedit"
runtime="$root/.runtime/liveedit"
python_bin=${PYTHON:-python3.10}
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die 'As wheels de inferência selecionadas requerem Linux x86_64.'
command -v nvidia-smi >/dev/null || die 'GPU NVIDIA indisponível. Use uma máquina Linux com GPU e driver NVIDIA expostos ao processo (no Docker, --gpus all).'
gpus=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits) ||
  die 'O driver não conseguiu consultar as GPUs. Verifique nvidia-smi e o acesso ao dispositivo.'
[[ -n "$gpus" ]] || die 'Nenhuma GPU NVIDIA foi detectada.'
printf 'GPUs detectadas (nome, VRAM MiB, compute capability)\n%s\n' "$gpus"
awk -F, '$NF + 0 >= 8 { found = 1 } END { exit !found }' <<<"$gpus" ||
  die 'A inferência BF16 com FlashAttention 2 requer GPU NVIDIA Ampere ou mais recente.'
if [[ -n ${CUDA_HOME:-} ]]; then
  nvcc="$CUDA_HOME/bin/nvcc"
else
  nvcc=$(command -v nvcc) || die 'Instale o CUDA Toolkit de desenvolvimento ou defina CUDA_HOME para localizar nvcc.'
  CUDA_HOME=$(dirname -- "$(dirname -- "$(readlink -f "$nvcc")")")
fi
[[ -x "$nvcc" ]] || die "nvcc ausente em $nvcc."
export CUDA_HOME
cuda_version=$("$nvcc" --version | sed -nE 's/.*release ([0-9]+\.[0-9]+),.*/\1/p')
case "$cuda_version" in
  11.8) wheel_tag=cu118 ;;
  12.6) wheel_tag=cu126 ;;
  12.8) wheel_tag=cu128 ;;
  *) die "Toolkit CUDA '$cuda_version' sem wheel correspondente neste instalador. Use 11.8, 12.6 ou 12.8 para PyTorch 2.7.1." ;;
esac
command -v "${CXX:-c++}" >/dev/null || die 'Instale um compilador C++ compatível com o CUDA Toolkit.'
command -v flock >/dev/null || die 'Instale util-linux para o bloqueio da instalação.'
command -v "$python_bin" >/dev/null || die 'Instale Python 3.10 com venv e headers (ou defina PYTHON).'
"$python_bin" - <<'PY'
import ensurepip, pathlib, sys, sysconfig, venv
if sys.version_info[:2] != (3, 10):
    raise SystemExit("LiveEdit requer Python 3.10. Confira PYTHON.")
header = pathlib.Path(sysconfig.get_path("include")) / "Python.h"
if not header.is_file():
    raise SystemExit(f"Instale os headers de desenvolvimento do Python 3.10. Falta {header}.")
PY
[[ -f "$upstream/inference-mm.py" && -f "$upstream/configs/wan_mm-ar-forcing-local.yaml" ]] ||
  die "Código ou configuração do LiveEdit ausente em $upstream."
printf 'Toolkit CUDA %s, wheels %s. Espaço em disco disponível:\n' "$cuda_version" "$wheel_tag"
df -h "$root"
if [[ ${1:-} == --check ]]; then exit 0; fi

mkdir -p "$runtime"
exec 9>"$runtime/setup.lock"
flock -n 9 || die 'Outra instalação de LiveEdit está em andamento neste checkout.'
if [[ -e "$venv" ]]; then
  [[ -x "$venv/bin/python" ]] && "$venv/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3,10))' ||
    die "Ambiente incompatível em $venv. Mova-o antes de criar um ambiente Python 3.10."
else
  "$python_bin" -m venv "$venv"
fi
py="$venv/bin/python"
export PATH="$venv/bin:$CUDA_HOME/bin:$PATH"
export PIP_DISABLE_PIP_VERSION_CHECK=1
"$py" -m pip install 'pip==25.1.1' 'setuptools==75.8.2' 'wheel==0.45.1' 'packaging==24.2' 'ninja==1.11.1.4' 'psutil==6.1.1'
# The local version suffix also prevents reusing a CPU or different CUDA wheel.
"$py" -m pip install --index-url "https://download.pytorch.org/whl/$wheel_tag" \
  "torch==2.7.1+$wheel_tag" "torchvision==0.22.1+$wheel_tag"
"$py" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA não iniciou no PyTorch. Verifique o driver e CUDA_VISIBLE_DEVICES.")
if torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported():
    raise SystemExit("Selecione GPU Ampere ou mais recente com CUDA_VISIBLE_DEVICES para executar BF16.")
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "GPU:", torch.cuda.get_device_name())
PY
# Direct dependencies of inference-mm.py, including imports of pipeline/__init__.py.
# Training, TensorRT conversion and alternate VAE demos use separate optional stacks.
"$py" -m pip install \
  'numpy==1.24.4' 'diffusers==0.31.0' 'transformers==4.49.0' 'tokenizers==0.21.1' \
  'accelerate==1.6.0' 'safetensors==0.5.3' 'huggingface-hub==0.34.4' \
  'tqdm==4.67.1' 'einops==0.8.1' 'omegaconf==2.3.0' 'easydict==1.13' \
  'av==13.1.0' 'decord==0.6.0' 'lmdb==1.6.2' 'matplotlib==3.9.4' 'scipy==1.15.3' \
  'pillow==11.2.1' 'opencv-python-headless==4.10.0.84' 'ftfy==6.3.1' \
  'sentencepiece==0.2.0' 'protobuf==5.29.5' 'imageio==2.37.0' 'imageio-ffmpeg==0.6.0'
# Build against the chosen torch/toolkit rather than guessing the ABI of a wheel.
MAX_JOBS="${MAX_JOBS:-2}" FLASH_ATTENTION_FORCE_BUILD=TRUE "$py" -m pip install \
  --no-build-isolation --no-binary flash-attn 'flash-attn==2.8.3'
"$py" -m pip check
cd "$upstream"
"$py" inference-mm.py --help >/dev/null
"$py" - <<'PY'
import torch
from flash_attn import flash_attn_func
q = torch.zeros((1, 32, 2, 64), device="cuda", dtype=torch.bfloat16)
out = flash_attn_func(q, q, q, causal=True)
torch.cuda.synchronize()
assert out.shape == q.shape and torch.isfinite(out).all()
print("Kernel BF16 do FlashAttention executado.")
PY
"$py" -m pip freeze > "$runtime/installed-packages.txt"
if [[ ${1:-} == --dependencies-only ]]; then
  echo "Dependências de inferência instaladas e verificadas."
  exit 0
fi
"$py" "$root/scripts/liveedit-weights.py" "$upstream" "$runtime"
printf 'LiveEdit preparado. Para executar o exemplo upstream:\n  cd %q && PATH=%q:"$PATH" bash infer-local-ar-forcing.sh\n' "$upstream" "$venv/bin"
