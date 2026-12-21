"""Prepare the local SAM2 video checkpoint with the official HF conversion."""
import hashlib
import os
from pathlib import Path
import runpy
import shutil
import tempfile
from urllib.request import urlopen

import torch
from transformers import Sam2ImageProcessorFast, Sam2VideoModel, Sam2VideoProcessor, Sam2VideoVideoProcessor


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
DEFAULT_MODEL = RUNTIME / "sam2.1-hiera-tiny"
WEIGHTS = (
    "sam2.1_t.pt",
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_t.pt",
    "3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3",
)
CONVERTER = (
    "convert_sam2_video_to_hf.py",
    "https://raw.githubusercontent.com/huggingface/transformers/11dde7076f92d19310b9cbc3c57ba8b5c1384cf9/"
    "src/transformers/models/sam2_video/convert_sam2_video_to_hf.py",
    "08e69ecadafb2306074468f38cd6d29bad01369233f5dfcfe68866bd09681fb3",
)
# Reference produced by this converter with torch 2.9.1 / transformers 4.57.6.
CONVERTED_SHA256 = "b7008fb18acd73f8f04a1918f5595feb19a0af652db75d7315c270cee687b4a5"


def verify_file(path, expected):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 divergente em {path}. Mova o arquivo para fora do cache antes de tentar novamente.")


def asset(name, url, digest):
    dest = RUNTIME / name
    if dest.exists():
        verify_file(dest, digest)
        return dest
    with tempfile.TemporaryDirectory(dir=RUNTIME) as stage:
        tmp = Path(stage) / name
        with urlopen(url, timeout=90) as source, tmp.open("wb") as out:
            shutil.copyfileobj(source, out)
        verify_file(tmp, digest)
        tmp.replace(dest)
    return dest


def validate(model_dir):
    model, info = Sam2VideoModel.from_pretrained(
        model_dir, output_loading_info=True, local_files_only=True, use_safetensors=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Pesos incompatíveis em {model_dir}: {info}")
    Sam2VideoProcessor.from_pretrained(model_dir, local_files_only=True)
    return model


def main():
    selected = os.environ.get("SAM2_MODEL")
    dest = Path(selected).expanduser().resolve() if selected else DEFAULT_MODEL
    if dest != DEFAULT_MODEL:
        if not dest.is_dir():
            raise ValueError("Para preparar pesos próprios, defina SAM2_MODEL com o diretório local do modelo.")
        validate(dest)
    elif dest.exists():
        verify_file(dest / "model.safetensors", CONVERTED_SHA256)
        validate(dest)
    else:
        weights = asset(*WEIGHTS)
        convert = runpy.run_path(str(asset(*CONVERTER)))
        config = convert["get_config"]("sam2.1_hiera_tiny")
        state = torch.load(weights, map_location="cpu", weights_only=True)["model"]
        model = Sam2VideoModel(config)
        model.load_state_dict(convert["replace_keys"](state, config), strict=True)
        processor = Sam2VideoProcessor(
            image_processor=Sam2ImageProcessorFast(), video_processor=Sam2VideoVideoProcessor(),
        )
        with tempfile.TemporaryDirectory(dir=RUNTIME) as stage:
            out = Path(stage) / dest.name
            model.save_pretrained(out)
            processor.save_pretrained(out)
            verify_file(out / "model.safetensors", CONVERTED_SHA256)
            validate(out)
            out.rename(dest)
    print(f"SAM 2 para vídeo pronto em {dest}")


if __name__ == "__main__":
    main()
