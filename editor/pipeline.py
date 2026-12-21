"""Build a mask once, then reuse it for local effects or a LiveEdit generation."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "source.json"


def _identity(source):
    with Path(source).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mask_digest(files):
    # Fixed-size digests in frame order bind every mask to its position.
    digest = hashlib.sha256()
    for file in files:
        digest.update(bytes.fromhex(_identity(file)))
    return digest.hexdigest()


def _verify_source(source, mask_dir):
    from .compose import _mask_index, video_info

    manifest = Path(mask_dir) / MANIFEST
    if not manifest.is_file():
        raise ValueError("A máscara não possui registro de origem. Gere-a com o comando mask.")
    metadata = json.loads(manifest.read_text())
    if (not isinstance(metadata, dict) or not isinstance(metadata.get("sha256"), str)
            or type(metadata.get("frames")) is not int or metadata["frames"] < 1):
        raise ValueError("Registro de máscaras inválido. Gere uma nova seleção.")
    if metadata["sha256"] != _identity(source):
        raise ValueError("Esta máscara pertence a outro vídeo. Gere uma nova seleção.")
    count = video_info(source).frames
    if metadata["frames"] != count:
        raise ValueError("A contagem no registro de máscaras difere do vídeo.")
    files = _mask_index(Path(mask_dir), count)
    if "masks_sha256" in metadata and metadata["masks_sha256"] != _mask_digest(files):
        raise ValueError("A sequência de máscaras foi alterada depois da segmentação.")


def verify_source_if_recorded(source, mask_dir):
    """External masks can omit the manifest. SAM selections must match their original video."""
    if (Path(mask_dir) / MANIFEST).exists():
        _verify_source(source, mask_dir)


def generate_masks(source, mask_dir, points, box=None, device="cpu"):
    from .compose import _mask_index, _read_mask, video_info

    source, mask_dir = Path(source).resolve(), Path(mask_dir).resolve()
    if not source.is_file():
        raise ValueError("Arquivo de vídeo ausente.")
    if mask_dir.exists() and (not mask_dir.is_dir() or any(mask_dir.iterdir())):
        raise ValueError("Escolha uma pasta de máscaras nova ou vazia.")
    python = Path(os.environ.get("SAM_PYTHON", ROOT / ".venv-sam/bin/python"))
    if not python.is_file():
        raise RuntimeError("Instale o ambiente SAM com scripts/setup-editor.sh ou defina SAM_PYTHON.")
    mask_dir.parent.mkdir(parents=True, exist_ok=True)
    signature = _identity(source)
    info = video_info(source)
    environment = os.environ.copy()
    environment.setdefault("OMP_NUM_THREADS", "2")
    environment.setdefault("MKL_NUM_THREADS", environment["OMP_NUM_THREADS"])
    with tempfile.TemporaryDirectory(dir=mask_dir.parent, prefix=".sam-") as temporary:
        staged = Path(temporary) / "frames"
        payload = dict(source=str(source), mask_dir=str(staged), points=points, box=box, device=device)
        run = subprocess.run([str(python.absolute()),
                              "-m", "editor.sam_worker"], input=json.dumps(payload),
                             cwd=ROOT, text=True, capture_output=True, env=environment)
        if run.returncode:
            raise RuntimeError(run.stderr.strip()[-2600:] or "O processo SAM foi interrompido.")
        if not staged.is_dir():
            raise RuntimeError("SAM não produziu máscaras.")
        files = _mask_index(staged, info.frames)
        for file in files:
            _read_mask(file, (info.width, info.height))
        if signature != _identity(source):
            raise ValueError("O vídeo mudou durante a segmentação. Gere as máscaras novamente.")
        metadata = {"sha256": signature, "masks_sha256": _mask_digest(files),
                    "frames": info.frames, "points": points, "box": box}
        (staged / MANIFEST).write_text(json.dumps(metadata, indent=2) + "\n")
        staged.replace(mask_dir)
    return info.frames


def edit_with_masks(source, mask_dir, instruction, output):
    from .compose import compose_video
    from .liveedit import run_liveedit

    if not instruction.strip():
        raise ValueError("Escreva a mudança desejada.")
    source, mask_dir, output = Path(source).resolve(), Path(mask_dir).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError("Selecione um arquivo de saída diferente da entrada.")
    _verify_source(source, mask_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".liveedit-", dir=output.parent) as temp:
        candidate = run_liveedit(source, instruction, Path(temp))
        compose_video(source, candidate, mask_dir, output)
    return output


def blur_with_masks(source, mask_dir, output):
    from .compose import compose_video

    source, mask_dir, output = Path(source).resolve(), Path(mask_dir).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError("Selecione um arquivo de saída diferente da entrada.")
    _verify_source(source, mask_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".blur-", dir=output.parent) as temp:
        candidate = Path(temp) / "blur.mp4"
        args = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-map", "0:v:0",
                "-an", "-vf", "gblur=sigma=18", "-fps_mode", "passthrough", "-c:v", "libx264rgb",
                "-crf", "0", "-preset", "ultrafast", str(candidate)]
        run = subprocess.run(args, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"Falha ao desfocar o vídeo: {run.stderr.strip()}")
        compose_video(source, candidate, mask_dir, output)
    return output
