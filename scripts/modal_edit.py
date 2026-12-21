"""Run one masked LiveEdit job with Modal, using the repository and the caller's local video.

.venv-modal/bin/modal run --profile kacerato scripts/modal_edit.py::main \
    --video take.mp4 --masks masks --instruction 'Make the jacket blue' --output edited.mp4

Instead of --masks, pass --box 'x0,y0,x1,y1' to run SAM on the client first.
"""
import hashlib
import json
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/opt/livestream"
VENDOR = ROOT / "vendor/LiveEdit"
LIMIT_BYTES = 192 * 1024 * 1024
LIMIT_FRAMES = 480

app = modal.App("livestream-liveedit")


@lru_cache(maxsize=1)
def tracked_vendor_files():
    # Only ship tracked upstream source. Downloaded weights, ignored files, tests
    # with user videos and local state never belong in the build context.
    listed = subprocess.check_output(
        ["git", "-C", str(VENDOR), "ls-files", "-z", "--", "."],
    ).decode().split("\0")
    files = {p for p in listed if p == "LICENSE" or p.endswith((".py", ".yaml"))}
    if "inference-mm.py" not in files:
        raise RuntimeError("Use o checkout Git com vendor/LiveEdit rastreado.")
    return files


def ignore_vendor(path):
    return path.as_posix() not in tracked_vendor_files() or (VENDOR / path).resolve() != VENDOR / path


image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu24.04", add_python="3.10")
    .entrypoint([])
    .apt_install("build-essential", "ffmpeg", "git", "util-linux", "libglib2.0-0t64", "ca-certificates")
    .env({"CUDA_HOME": "/usr/local/cuda", "PYTHON": "/usr/local/bin/python3",
          "MAX_JOBS": "4", "NVCC_THREADS": "2", "FLASH_ATTN_CUDA_ARCHS": "90",
          "PIP_NO_CACHE_DIR": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .run_commands(
        "test -x /usr/local/cuda/bin/nvcc",
        "/usr/local/bin/python3 -c \"import ensurepip, pathlib, sys, sysconfig, venv; assert sys.version_info[:2] == (3, 10); "
        "assert (pathlib.Path(sysconfig.get_path('include')) / 'Python.h').is_file()\"",
        "ffmpeg -version | head -1", "ffmpeg -hide_banner -h full 2>/dev/null | grep -F -- '-fps_mode' >/dev/null",
        "ffmpeg -hide_banner -encoders 2>/dev/null | grep -w libx264 >/dev/null",
        "ffmpeg -hide_banner -encoders 2>/dev/null | grep -w libx264rgb >/dev/null",
    )
    .add_local_dir(VENDOR, REMOTE + "/vendor/LiveEdit", ignore=ignore_vendor, copy=True)
    .add_local_file(ROOT / "scripts/setup-liveedit-gpu.sh", REMOTE + "/scripts/setup-liveedit-gpu.sh", copy=True)
    .run_commands("bash " + REMOTE + "/scripts/setup-liveedit-gpu.sh --dependencies-only", gpu="H100")
    .add_local_file(ROOT / "scripts/liveedit-weights.py", REMOTE + "/scripts/liveedit-weights.py", copy=True)
    .run_commands(f"cd {REMOTE} && .venv-liveedit/bin/python scripts/liveedit-weights.py "
                  f"{REMOTE}/vendor/LiveEdit {REMOTE}/.runtime/liveedit")
)

# Editor changes need only a lightweight source mount over the cached GPU stack.
for name in ("__init__.py", "__main__.py", "pipeline.py", "compose.py", "liveedit.py"):
    image = image.add_local_file(ROOT / "editor" / name, REMOTE + "/editor/" + name)


@app.function(image=image, gpu="H100", cpu=8, memory=65536, max_containers=1,
              timeout=3600, retries=0, env={"HF_HUB_OFFLINE": "1"})
def edit_batch(video: bytes, masks: list[bytes], manifest: dict, instruction: str) -> bytes:
    """Return the complete composited MP4. User media stays in job-local storage."""
    if not instruction.strip() or len(instruction) > 4000:
        raise ValueError("A instrução deve ter entre 1 e 4000 caracteres.")
    if not 1 <= len(masks) <= LIMIT_FRAMES or len(video) + sum(map(len, masks)) > LIMIT_BYTES:
        raise ValueError("O lote excede o limite de tamanho ou de quadros.")
    with tempfile.TemporaryDirectory(prefix="liveedit-modal-") as temp:
        job = Path(temp)
        source, mattes, result = job / "source.mp4", job / "masks", job / "edited.mp4"
        source.write_bytes(video)
        mattes.mkdir()
        (mattes / "source.json").write_text(json.dumps(manifest), encoding="utf-8")
        for n, data in enumerate(masks):
            (mattes / f"{n:06d}.png").write_bytes(data)
        subprocess.run(
            [REMOTE + "/.venv-liveedit/bin/python", "-m", "editor", "edit", str(source),
             str(mattes), str(result), "--instruction", instruction],
            cwd=REMOTE, check=True,
        )
        return result.read_bytes()


def prepare_inputs(source, directory):
    if not source.is_file() or not 0 < source.stat().st_size <= LIMIT_BYTES:
        raise ValueError("O vídeo precisa ser um arquivo de até 192 MiB.")
    info = directory / "source.json"
    if info.is_symlink() or not info.is_file() or info.stat().st_size > 64 * 1024:
        raise ValueError("Use a pasta de máscaras produzida pelo comando editor mask.")
    recorded = json.loads(info.read_text(encoding="utf-8"))
    count = recorded.get("frames")
    if type(count) is not int or not 1 <= count <= LIMIT_FRAMES:
        raise ValueError(f"O lote aceita entre 1 e {LIMIT_FRAMES} quadros.")
    expected = {f"{i:06d}.png" for i in range(count)}
    actual = {p.name for p in directory.iterdir() if p.suffix.lower() == ".png"}
    if actual != expected:
        raise ValueError("As máscaras PNG precisam corresponder aos quadros indicados em source.json.")
    video = source.read_bytes()
    digest = hashlib.sha256(video).hexdigest()
    if recorded.get("sha256") != digest:
        raise ValueError("Estas máscaras pertencem a outro vídeo.")
    masks = []
    total = len(video)
    sequence = hashlib.sha256()
    for i in range(count):
        path = directory / f"{i:06d}.png"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Arquivo de máscara ausente ou inválido: {path.name}.")
        total += path.stat().st_size
        if total > LIMIT_BYTES:
            raise ValueError("O vídeo e as máscaras juntos excedem 192 MiB.")
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"A máscara {path.name} precisa ser PNG.")
        sequence.update(hashlib.sha256(data).digest())
        masks.append(data)
    if "masks_sha256" in recorded and recorded["masks_sha256"] != sequence.hexdigest():
        raise ValueError("As máscaras foram alteradas desde a segmentação.")
    return video, masks, {"sha256": digest, "frames": count, "masks_sha256": sequence.hexdigest()}


@app.local_entrypoint()
def main(video: str, instruction: str, output: str, masks: str = "", box: str = ""):
    """Upload one specific source clip and its numbered SAM masks, then write the full result."""
    source, dest = Path(video).expanduser().resolve(strict=True), Path(output).expanduser().absolute()
    if not instruction.strip() or len(instruction) > 4000:
        raise ValueError("A instrução deve ter entre 1 e 4000 caracteres.")
    if dest.exists() or dest.is_symlink() or dest.suffix.lower() != ".mp4":
        raise ValueError("Escolha um novo arquivo de saída .mp4.")
    if not source.is_file() or not 0 < source.stat().st_size <= LIMIT_BYTES:
        raise ValueError("O vídeo precisa ser um arquivo de até 192 MiB.")
    if bool(masks) == bool(box):
        raise ValueError("Especifique --masks ou --box 'x0,y0,x1,y1'.")
    with tempfile.TemporaryDirectory(prefix="liveedit-masks-") as temp:
        if masks:
            directory = Path(masks).expanduser().resolve(strict=True)
        else:
            directory = Path(temp) / "masks"
            coords = [int(n) for n in box.split(",")]
            if len(coords) != 4:
                raise ValueError("Use --box 'x0,y0,x1,y1' em pixels do primeiro quadro.")
            py = ROOT / ".venv-editor/bin/python"
            if not py.is_file():
                raise ValueError("Prepare o SAM local com bash scripts/setup-editor.sh para usar --box.")
            probe = subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=nb_read_frames", "-of", "json", str(source),
            ], text=True)
            count = next((s.get("nb_read_frames", "") for s in json.loads(probe)["streams"]), "")
            if not count.isdigit() or not 1 <= int(count) <= LIMIT_FRAMES:
                raise ValueError(f"O lote aceita entre 1 e {LIMIT_FRAMES} quadros.")
            subprocess.run([str(py), "-m", "editor", "mask", str(source), str(directory),
                            "--box", *map(str, coords)], cwd=ROOT, check=True)
        source_data, mattes, manifest = prepare_inputs(source, directory)
    dest.parent.mkdir(parents=True, exist_ok=True)
    edited = edit_batch.remote(source_data, mattes, manifest, instruction.strip())
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        ready = Path(staging) / "complete.mp4"
        ready.write_bytes(edited)
        os.link(ready, dest)  # Publish the complete file without overwriting an existing result.
    print(f"MP4 com {manifest['frames']} quadros salvo em {dest}")
