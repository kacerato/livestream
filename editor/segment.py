"""Prompt the first frame, then propagate one object with SAM 2 video memory.

SAM2_MODEL selects a local Transformers model directory (weights and processors)
or a Hugging Face model ID. SAM2_REVISION can pin a remote model revision.
Point and box coordinates are pixels of the first display-oriented video frame.
"""

import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


def _video_frames(source):
    # PPM carries the dimensions of each displayed frame, including rotation.
    # Passthrough preserves VFR frame count and never interpolates duplicates.
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file,pipe",
        "-i", str(source.resolve()), "-map", "0:v:0", "-fps_mode", "passthrough",
        "-threads", "1", "-c:v", "ppm", "-pix_fmt", "rgb24", "-f", "image2pipe", "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        try:
            stream = decoder.stdout
            while magic := stream.readline():
                if magic != b"P6\n":
                    raise ValueError("O FFmpeg retornou um quadro inválido.")
                width, height = map(int, stream.readline().split())
                if stream.readline() != b"255\n" or width <= 0 or height <= 0:
                    raise ValueError("O FFmpeg retornou uma imagem RGB inválida.")
                size = width * height * 3
                pixels = stream.read(size)
                if len(pixels) != size:
                    raise ValueError("A decodificação do vídeo terminou no meio de um quadro.")
                yield Image.frombytes("RGB", (width, height), pixels)
            if decoder.wait():
                raise ValueError("O FFmpeg não conseguiu decodificar todo o vídeo.")
        finally:
            if decoder.poll() is None:
                decoder.terminate()


def _prompt(points, box, width, height):
    args = {}
    coords, labels = [], []
    for x, y, label in points:
        if not (0 <= x < width and 0 <= y < height and label in (0, 1)):
            raise ValueError("Use pontos dentro da imagem, com rótulo 1 (objeto) ou 0 (fundo).")
        coords.append([float(x), float(y)])
        labels.append(int(label))
    if coords:
        args.update(input_points=[[coords]], input_labels=[[labels]])
    if box is not None:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("A caixa deve ter área positiva e estar dentro da imagem.")
        args["input_boxes"] = [[[float(x1), float(y1), float(x2), float(y2)]]]
    if box is None and 1 not in labels:
        raise ValueError("Marque um ponto no ator ou selecione uma caixa no primeiro quadro.")
    return args


def segment_video(source: Path, mask_dir: Path, points: list, box=None, device: str = "cpu") -> int:
    """Write 000000.png onwards, white for the actor, at each input frame's size.

    mask_dir must be new or empty. A failed run leaves no partial sequence there.
    """
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    source, mask_dir = Path(source), Path(mask_dir)
    if not source.is_file():
        raise FileNotFoundError(source)
    if mask_dir.exists() and (not mask_dir.is_dir() or any(mask_dir.iterdir())):
        raise ValueError("O diretório de máscaras precisa estar vazio.")
    mask_dir.parent.mkdir(parents=True, exist_ok=True)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível. Selecione CPU ou instale uma versão CUDA do PyTorch.")
    dtype = torch.bfloat16 if target.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    local_model = Path(__file__).resolve().parents[1] / ".runtime" / "sam2.1-hiera-tiny"
    model_id = os.environ.get("SAM2_MODEL") or (
        str(local_model) if (local_model / "config.json").is_file() else "facebook/sam2.1-hiera-tiny"
    )
    revision = os.environ.get("SAM2_REVISION")
    model = Sam2VideoModel.from_pretrained(model_id, revision=revision, dtype=dtype, use_safetensors=True)
    model = model.to(target).eval()
    processor = Sam2VideoProcessor.from_pretrained(model_id, revision=revision)
    session = processor.init_video_session(
        inference_device=target, inference_state_device=target, video_storage_device=target, dtype=dtype,
    )
    history = max(model.config.num_maskmem, model.config.max_object_pointers_in_encoder)
    with tempfile.TemporaryDirectory(dir=mask_dir.parent, prefix=".sam2-") as temp:
        staging = Path(temp) / "masks"
        staging.mkdir()
        count = 0
        original_size = None
        frames = _video_frames(source)
        try:
            with torch.inference_mode():
                for i, image in enumerate(frames):
                    if i == 0:
                        original_size = image.size
                        processor.add_inputs_to_inference_session(
                            inference_session=session, frame_idx=0, obj_ids=1,
                            original_size=(image.height, image.width),
                            **_prompt(points, box, image.width, image.height),
                        )
                    elif image.size != original_size:
                        raise ValueError("A resolução mudou durante o vídeo. Normalize o clipe antes de processar.")
                    inputs = processor(images=image, device=target, return_tensors="pt")
                    prediction = model(inference_session=session, frame_idx=i, frame=inputs.pixel_values[0])
                    mask = processor.post_process_masks(
                        [prediction.pred_masks.float()], original_sizes=[(image.height, image.width)],
                        binarize=True,
                    )[0][0, 0]
                    matte = Image.fromarray(mask.to(torch.uint8).cpu().numpy() * 255)
                    if i == 0 and matte.getbbox() is None:
                        raise ValueError("O SAM 2 não encontrou o ator no primeiro quadro. Ajuste os pontos ou a caixa.")
                    matte.save(staging / f"{i:06d}.png")
                    # Version 4.57.6 retains frames for interactive rewinds.
                    # Forward-only streaming needs the annotated first memory and
                    # at most 'history' subsequent memories, never previous RGB.
                    session.processed_frames.pop(i)
                    expired = i - history
                    if expired >= 0:
                        session.output_dict_per_obj[0]["non_cond_frame_outputs"].pop(expired, None)
                        session.frames_tracked_per_obj[0].pop(expired, None)
                    count += 1
        finally:
            frames.close()
        if not count:
            raise ValueError("O vídeo não contém quadros decodificáveis.")
        if mask_dir.exists():
            mask_dir.rmdir()
        staging.rename(mask_dir)
    return count
