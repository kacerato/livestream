"""Compose a CFR edit over the source using one display-oriented SAM matte per frame."""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: Fraction
    frames: int
    start: Fraction
    pixel_aspect: Fraction


def _probe(path: Path, entries: str, selector: str) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", selector, "-show_entries", entries,
         "-of", "json", str(path.resolve())],
        capture_output=True, text=True,
    )
    if result.returncode or result.stderr.strip():
        raise ValueError(f"Não foi possível ler {path.name}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def video_info(path: Path) -> VideoInfo:
    """Inspect actual presentation timestamps, including fractional CFR and display rotation."""
    data = _probe(Path(path),
        "stream=width,height,avg_frame_rate,r_frame_rate,time_base,nb_frames,sample_aspect_ratio"
        ":stream_side_data=rotation:frame=width,height,best_effort_timestamp,duration", "v:0")
    frames = data.get("frames", [])
    if not frames or not data.get("streams"):
        raise ValueError(f"Vídeo vazio ou sem quadros decodificáveis: {path}")
    stream = data["streams"][0]
    declared = stream.get("nb_frames", "N/A")
    if declared != "N/A" and int(declared) != len(frames):
        raise ValueError(f"Contagem de quadros inconsistente em {path}")
    width, height = stream["width"], stream["height"]
    if any((f["width"], f["height"]) != (width, height) for f in frames):
        raise ValueError(f"Resolução variável no vídeo: {path}")
    if any("best_effort_timestamp" not in frame for frame in frames):
        raise ValueError(f"Quadro sem timestamp: {path}")
    tick = Fraction(stream["time_base"])
    timestamps = [int(frame["best_effort_timestamp"]) for frame in frames]
    first = timestamps[0]
    # A constant rational FPS can round alternately up/down in a coarse container time base.
    fps = None
    for key in ("avg_frame_rate", "r_frame_rate"):
        value = stream.get(key, "0/0")
        if value in ("0/0", "N/A"):
            continue
        rate = Fraction(value)
        if rate <= 0:
            continue
        step = 1 / (rate * tick)
        if all(abs(t - first - n * step) <= 1 for n, t in enumerate(timestamps)):
            if all(b > a for a, b in zip(timestamps, timestamps[1:])):
                last_duration = int(frames[-1].get("duration", 0))
                if not last_duration or abs(last_duration - step) <= 1:
                    fps = rate
                    break
    if fps is None:
        raise ValueError(f"Cadência variável ou inválida em {path}. Use uma fonte CFR.")
    aspect = stream.get("sample_aspect_ratio", "1:1")
    sar = Fraction(aspect.replace(":", "/")) if aspect not in ("N/A", "0:1") else Fraction(1)
    rotation = next((float(s["rotation"]) for s in stream.get("side_data_list", [])
                     if "rotation" in s), 0)
    if rotation % 90:
        raise ValueError("A rotação do vídeo precisa ser um múltiplo de 90 graus.")
    if rotation % 180:
        width, height = height, width
        sar = 1 / sar
    return VideoInfo(width, height, fps, len(frames), first * tick, sar)


def _mask_index(directory: Path, count: int) -> list[Path]:
    expected = [directory / f"{i:06d}.png" for i in range(count)]
    actual = {p.name for p in directory.iterdir() if p.suffix.lower() == ".png"}
    if actual != {p.name for p in expected}:
        raise ValueError(f"Esperadas {count} máscaras PNG sequenciais a partir de 000000.png.")
    return expected


def _read_mask(path: Path, size: tuple[int, int], *, contents: bytes | None = None) -> Image.Image:
    with Image.open(path if contents is None else BytesIO(contents)) as mask:
        if mask.format != "PNG" or mask.size != size:
            raise ValueError(f"Formato ou dimensões incorretas da máscara {path.name}.")
        if mask.mode == "1":
            return mask.convert("L")
        if mask.mode not in ("L", "P"):
            raise ValueError(f"A máscara {path.name} deve ser PNG de um canal.")
        if mask.mode == "P":
            return Image.fromarray((np.asarray(mask) != 0).astype(np.uint8) * 255)
        if mask.info.get("alpha_encoding") != "uint8" and mask.getextrema()[1] == 1:
            return mask.point([0] + [255] * 255)
        return mask.copy()


def _start(stack: ExitStack, args: list[str], **pipes):
    log = stack.enter_context(tempfile.TemporaryFile())
    proc = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-xerror", *args],
                            stderr=log, **pipes)

    def stop():
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        for handle in (proc.stdin, proc.stdout):
            if handle:
                handle.close()

    stack.callback(stop)
    return proc, log


def _check(proc, log):
    if proc.wait():
        log.seek(0)
        raise RuntimeError("FFmpeg: " + log.read().decode(errors="replace").strip())


def _decoder(stack: ExitStack, path: Path):
    return _start(stack, ["-threads", "2", "-i", str(path), "-map", "0:v:0", "-an",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-threads", "1", "pipe:1"], stdout=subprocess.PIPE)


def _frame(pipe, size):
    data = pipe.read(size[0] * size[1] * 3)
    if len(data) != size[0] * size[1] * 3:
        raise ValueError("O decodificador terminou antes do último quadro esperado.")
    return Image.frombytes("RGB", size, data)


def compose_video(source: Path, edited: Path, mask_dir: Path, output: Path, *, base: Path | None = None) -> None:
    """White selects edited pixels; black keeps base (the source by default).

    All streams must have corresponding display rasters, cadence and frame count.
    The source always supplies audio, presentation timing and pixel aspect.
    """
    source, edited, mask_dir, output = map(Path, (source, edited, mask_dir, output))
    source, edited = source.resolve(), edited.resolve()
    base = source if base is None else Path(base).resolve()
    if output.resolve() in (source, edited, base):
        raise ValueError("A saída precisa ser diferente dos arquivos de entrada.")
    original = video_info(source)
    size = original.width, original.height
    for path in {edited, base} - {source}:
        info = video_info(path)
        if size != (info.width, info.height) or original.fps != info.fps or original.frames != info.frames:
            raise ValueError("A edição e a base devem corresponder às dimensões, FPS e contagem de quadros da fonte.")
    masks = _mask_index(mask_dir, original.frames)
    audio = _probe(source, "stream=codec_name,sample_rate,channels", "a").get("streams", [])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".compose-") as tmp:
        staged = Path(tmp) / "output.mp4"
        with ExitStack() as stack:
            src, src_log = _decoder(stack, base)
            changed, edit_log = _decoder(stack, edited)
            # Preserve the original relative audio/video offset even when video starts late.
            timescale = math.lcm(original.fps.numerator, original.start.denominator)
            offset = int(original.start * timescale)
            frame_ticks = int(timescale / original.fps)
            movie_timescale = math.lcm(timescale, 1000)
            if movie_timescale > 2**31 - 1:
                movie_timescale = timescale
            aspect = original.pixel_aspect
            timing = f"settb=1/{timescale},setpts=PTS+({offset}),setsar={aspect.numerator}/{aspect.denominator}"
            writer, writer_log = _start(stack, [
                "-y", "-copyts",
                "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{size[0]}x{size[1]}",
                "-framerate", str(original.fps), "-i", "pipe:0", "-i", str(source),
                "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy", "-c:v", "libx264rgb",
                "-crf", "0", "-preset", "veryfast", "-threads", "2",
                "-vf", timing, "-enc_time_base:v", f"1:{timescale}",
                # setpts provides timestamps but can leave the last packet with zero duration.
                "-bsf:v", f"setts=duration={frame_ticks}",
                "-video_track_timescale", str(timescale), "-movie_timescale", str(movie_timescale),
                "-fps_mode", "passthrough", "-avoid_negative_ts", "disabled",
                "-movflags", "+faststart", str(staged),
            ], stdin=subprocess.PIPE)
            try:
                for mask_path in masks:
                    matte = _read_mask(mask_path, size)
                    before, after = _frame(src.stdout, size), _frame(changed.stdout, size)
                    writer.stdin.write(Image.composite(after, before, matte).tobytes())
                writer.stdin.close()
            except BrokenPipeError:
                _check(writer, writer_log)
                raise
            if src.stdout.read(1) or changed.stdout.read(1):
                raise ValueError("O decodificador retornou quadros adicionais.")
            for process, log in ((src, src_log), (changed, edit_log), (writer, writer_log)):
                _check(process, log)
        result = video_info(staged)
        if ((result.width, result.height, result.frames, result.fps) !=
                (original.width, original.height, original.frames, original.fps)):
            raise RuntimeError("A saída composta tem dimensões, FPS ou contagem de quadros incorretos.")
        if result.start != original.start:
            raise RuntimeError("A saída alterou o instante inicial do vídeo.")
        if _probe(staged, "stream=codec_name,sample_rate,channels", "a").get("streams", []) != audio:
            raise RuntimeError("A saída não preservou as faixas de áudio da fonte.")
        os.replace(staged, output)
