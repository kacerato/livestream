"""Encode the selected source and its SAM masks for a Modal batch job."""
import hashlib
import json


LIMIT_BYTES = 192 * 1024 * 1024
LIMIT_FRAMES = 480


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
