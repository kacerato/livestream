"""Derive a reusable edit selection by subtracting a separately selected protection mask."""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .compose import _mask_index, _read_mask, video_info
from .pipeline import MANIFEST, _identity, _mask_digest


def _selection(directory, source_hash, frame_count):
    file = directory / MANIFEST
    if not file.is_file():
        raise ValueError(f"Seleção sem manifesto: {directory}. Gere-a com o comando mask.")
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("masks_sha256"), str):
        raise ValueError(f"Manifesto sem hash da sequência: {directory}. Gere a seleção novamente.")
    if data.get("sha256") != source_hash:
        raise ValueError(f"Esta seleção pertence a outro vídeo: {directory}.")
    if type(data.get("frames")) is not int or data["frames"] != frame_count:
        raise ValueError(f"A contagem de quadros da seleção difere da fonte: {directory}.")
    return _mask_index(directory, frame_count), data["masks_sha256"]


def _read_alpha(path, size, digest):
    # Verify the very bytes we decode, including frame order. A modified input
    # never acquires a new, apparently valid manifest through this operation.
    contents = path.read_bytes()
    digest.update(hashlib.sha256(contents).digest())
    return np.asarray(_read_mask(path, size, contents=contents), dtype=np.uint16)


def subtract_protection(source: Path, edit_masks: Path, protected_masks: Path, output_masks: Path) -> Path:
    """Return a verified mask directory usable by edit, blur, compose and Modal.

    Both inputs need a complete source.json from the same source, plus one
    numbered PNG per displayed frame. The output must be new or empty.
    Effective coverage is round(edit * (255 - protected) / 255). Full white
    protects exactly, black leaves the edit unchanged and gray feathers edges.
    This operation uses only supplied masks. It never classifies skin colors.
    """
    source, edit, protected, output = (Path(p).resolve() for p in (source, edit_masks, protected_masks, output_masks))
    if output in (edit, protected) or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("Escolha uma pasta de saída nova ou vazia, diferente das seleções de entrada.")
    source_hash = _identity(source)
    info = video_info(source)
    size = info.width, info.height
    edits, expected_edit = _selection(edit, source_hash, info.frames)
    protections, expected_protection = _selection(protected, source_hash, info.frames)
    edit_digest = hashlib.sha256()
    protection_digest = hashlib.sha256()
    output.parent.mkdir(parents=True, exist_ok=True)
    png_info = PngInfo()
    png_info.add_text("alpha_encoding", "uint8")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".protect-") as temp:
        staged = Path(temp) / "masks"
        staged.mkdir()
        for edit_file, protected_file in zip(edits, protections, strict=True):
            editable = _read_alpha(edit_file, size, edit_digest)
            blocked = _read_alpha(protected_file, size, protection_digest)
            effective = ((editable * (255 - blocked) + 127) // 255).astype(np.uint8)
            Image.fromarray(effective).save(staged / edit_file.name, pnginfo=png_info)
        if edit_digest.hexdigest() != expected_edit or protection_digest.hexdigest() != expected_protection:
            raise ValueError("Uma sequência de máscaras foi alterada após a seleção. Gere as máscaras novamente.")
        if _identity(source) != source_hash:
            raise ValueError("O vídeo foi alterado durante a proteção. Repita a operação.")
        metadata = {
            "sha256": source_hash, "frames": info.frames,
            "masks_sha256": _mask_digest(_mask_index(staged, info.frames)),
            "operation": "subtract_protection",
            "edit_masks_sha256": expected_edit, "protected_masks_sha256": expected_protection,
        }
        (staged / MANIFEST).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staged.replace(output)
    return output
