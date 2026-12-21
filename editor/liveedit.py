"""Run the pinned cp-cp/LiveEdit V2V entry point and undo its spatial/temporal padding."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from .compose import video_info


_REPO = Path(__file__).resolve().parent.parent
_CHECKPOINT = Path("checkpoints/liveedit/ar-forcing_002000.pt")
_CONFIG = Path("configs/wan_mm-ar-forcing-local.yaml")
_WAN = Path("wan_models/Wan2.1-T2V-1.3B")
_WIDTH, _HEIGHT = 832, 480


def _runtime():
    root = Path(os.environ.get("LIVEEDIT_ROOT", _REPO / "vendor" / "LiveEdit")).expanduser().resolve()
    # Keep the venv interpreter's path: resolving its symlink would bypass the venv.
    executable = os.environ.get("LIVEEDIT_PYTHON", str(_REPO / ".venv-liveedit" / "bin" / "python"))
    interpreter = shutil.which(os.path.expanduser(executable))
    return root, os.path.abspath(interpreter) if interpreter else None


def _run(command, stage, cwd=None):
    try:
        completed = subprocess.run(command, cwd=cwd, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, errors="replace", check=False)
    except OSError as exc:
        raise RuntimeError(f"{stage}: {exc}") from exc
    if completed.returncode:
        detail = completed.stdout.strip()[-4000:] or f"código de saída {completed.returncode}"
        raise RuntimeError(f"{stage}: {detail}")


def _checkpoint_exists(path):
    # A Git LFS pointer file is not a downloaded model.
    return path.is_file() and path.stat().st_size > 1024


def preflight_liveedit() -> None:
    """Check tools, installed model files and the interpreter used for native GPU inference."""
    root, python = _runtime()
    missing = [tool for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
    if missing:
        raise RuntimeError("Ferramentas ausentes: " + ", ".join(missing))
    if not (root / "inference-mm.py").is_file() or not (root / _CONFIG).is_file():
        raise RuntimeError(f"LiveEdit upstream ou configuração ausente em {root}. Verifique LIVEEDIT_ROOT.")

    base = root / _WAN
    missing = []
    for path in (root / _CHECKPOINT, base / "models_t5_umt5-xxl-enc-bf16.pth", base / "Wan2.1_VAE.pth"):
        if not _checkpoint_exists(path):
            missing.append(str(path))
    if not (base / "config.json").is_file():
        missing.append(str(base / "config.json"))
    tokenizer = base / "google" / "umt5-xxl"
    if not any(_checkpoint_exists(tokenizer / name) for name in ("spiece.model", "tokenizer.json")):
        missing.append(str(tokenizer))
    weights = base / "diffusion_pytorch_model.safetensors"
    if not _checkpoint_exists(weights):
        index = weights.with_name(weights.name + ".index.json")
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            complete = bool(shards) and all(_checkpoint_exists(base / shard) for shard in shards)
        except (OSError, KeyError, TypeError, ValueError):
            complete = False
        if not complete:
            missing.append(str(weights))
    if missing:
        raise RuntimeError("Pesos/configurações ausentes ou incompletos. Em uma máquina com GPU NVIDIA, "
                           "execute scripts/setup-liveedit-gpu.sh. Arquivos: " + ", ".join(missing))
    if not python:
        raise RuntimeError("Interpretador do LiveEdit ausente. Execute scripts/setup-liveedit-gpu.sh "
                           "ou configure LIVEEDIT_PYTHON.")

    check = """
import sys
import torch
if not torch.cuda.is_available():
    sys.exit('O LiveEdit requer uma GPU NVIDIA com CUDA disponível no PyTorch.')
if not torch.cuda.is_bf16_supported(including_emulation=False):
    sys.exit('A GPU precisa oferecer suporte nativo a bfloat16 para este checkpoint.')
import av, decord, omegaconf
from torchvision.io import write_video
from pipeline import CausalInferencePipeline
from wan.modules.attention import FLASH_ATTN_2_AVAILABLE, FLASH_ATTN_3_AVAILABLE
if not (FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE):
    sys.exit('Instale FlashAttention compatível com a GPU, o CUDA e a versão do PyTorch.')
"""
    _run([python, "-c", check], "Verificação do ambiente LiveEdit", cwd=root)


def _layout(width, height):
    """Even dimensions and chroma-aligned black bars for H.264/yuv420p."""
    scale = min(_WIDTH / width, _HEIGHT / height)
    w = max(2, min(_WIDTH, round(width * scale / 2) * 2))
    h = max(2, min(_HEIGHT, round(height * scale / 2) * 2))
    return w, h, ((_WIDTH - w) // 4) * 2, ((_HEIGHT - h) // 4) * 2


def _latent_count(frames):
    # VAE: 4*L-3 pixel frames. AR blocks: 3 latents per block.
    return 3 * ((frames + 3 + 11) // 12)


def _encode(source, destination, filters, frames, rate, *, rgb=False):
    codec = ["-c:v", "libx264rgb", "-pix_fmt", "rgb24", "-crf", "0"] if rgb else [
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12"
    ]
    _run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
          "-i", str(source), "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1",
          "-vf", filters, "-fps_mode", "cfr", "-r", str(rate), "-frames:v", str(frames),
          *codec, "-preset", "fast", str(destination)], "Conversão de vídeo")


def _validate(path, width, height, frames, rate):
    info = video_info(path)
    obtained = (info.width, info.height, info.frames, info.fps)
    expected = (width, height, frames, rate)
    if obtained != expected:
        raise RuntimeError(f"Saída de vídeo incompatível: esperado {expected}, obtido {obtained}.")


def _check_decoder(python, root, prepared, frames):
    # Upstream silently substitutes black input if Decord cannot open the file.
    check = """
import sys
from decord import VideoReader, cpu
reader = VideoReader(sys.argv[1], ctx=cpu(0))
if len(reader) != int(sys.argv[2]):
    sys.exit(f'Decord leu {len(reader)} quadros, esperado {sys.argv[2]}.')
reader.get_batch([0, len(reader)-1])
"""
    _run([python, "-c", check, str(prepared), str(frames)],
         "Verificação do vídeo de entrada pelo Decord", cwd=root)


def run_liveedit(source: Path, instruction: str, workdir: Path) -> Path:
    """Edit every CFR frame; return a silent aligned RGB MP4 for masked composition."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Informe uma instrução de edição.")
    source = Path(source).expanduser().resolve(strict=True)
    info = video_info(source)
    preflight_liveedit()
    root, python = _runtime()
    workdir = Path(workdir).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    latent = _latent_count(info.frames)
    padded = 4 * latent - 3
    w, h, x, y = _layout(info.width * info.pixel_aspect, info.height)

    with tempfile.TemporaryDirectory(prefix="liveedit-", dir=workdir) as temp:
        job = Path(temp)
        prepared = job / "input.mp4"
        # Reclock by ordinal without resampling motion. Pad only at the tail to
        # keep upstream's linspace sampler from duplicating intermediate frames.
        # Apply tpad before reclocking so its duplicate frames also get fresh PTS.
        filters = (f"scale={w}:{h}:flags=lanczos,setsar=1,pad={_WIDTH}:{_HEIGHT}:{x}:{y},"
                   f"tpad=stop_mode=clone:stop={padded-info.frames},settb=1/16,setpts=N")
        _encode(source, prepared, filters, padded, 16)
        _validate(prepared, _WIDTH, _HEIGHT, padded, 16)
        _check_decoder(python, root, prepared, padded)
        request = job / "request.json"
        request.write_text(json.dumps([{"instruction": instruction.strip(), "source_path": str(prepared)}],
                                      ensure_ascii=False), encoding="utf-8")
        output_folder = job / "generated"
        command = [python, "inference-mm.py", "--config_path", str(_CONFIG),
                   "--output_folder", str(output_folder), "--checkpoint_path", str(_CHECKPOINT),
                   "--data_path", str(request), "--num_output_frames", str(latent),
                   "--task", "v2v", "--inference_num_steps", "50", "--save_with_index"]
        if latent > 21:
            command += ["--local_attn_size", "9", "--sink_size", "3", "--window_rope"]
        _run(command, "Inferência LiveEdit", cwd=root)
        generated = output_folder / "0-0_regular.mp4"
        if not generated.is_file():
            raise RuntimeError("O LiveEdit terminou sem produzir 0-0_regular.mp4.")
        _validate(generated, _WIDTH, _HEIGHT, padded, 16)
        restored = job / "aligned.mp4"
        filters = (f"crop={w}:{h}:{x}:{y},scale={info.width}:{info.height}:flags=lanczos,"
                   f"setsar={info.pixel_aspect.numerator}/{info.pixel_aspect.denominator},"
                   f"settb={info.fps.denominator}/{info.fps.numerator},setpts=N")
        _encode(generated, restored, filters, info.frames, info.fps, rgb=True)
        _validate(restored, info.width, info.height, info.frames, info.fps)
        destination = workdir / f"liveedit-{uuid.uuid4().hex}.mp4"
        restored.replace(destination)
        return destination
