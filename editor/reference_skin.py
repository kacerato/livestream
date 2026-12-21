"""Transfer a local photographic texture to a tracked, masked region of a CFR video."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

from .compose import _check, _decoder, _frame, _mask_index, _read_mask, _start, compose_video, video_info
from .pipeline import verify_source_if_recorded


def _corners(points, size, label):
    try:
        quad = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: informe quatro pares de coordenadas (x,y).") from exc
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        raise ValueError(f"{label}: informe quatro pares de coordenadas (x,y) finitas.")
    if np.any(quad < 0) or np.any(quad > np.asarray(size) - 1):
        raise ValueError(f"{label}: selecione os quatro pontos dentro da imagem exibida.")
    if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 16:
        raise ValueError(f"{label}: os cantos devem delimitar uma região convexa em ordem circular.")
    return quad


def _polygon(shape, corners):
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(corners * 16).astype(np.int32), 255,
                       lineType=cv2.LINE_AA, shift=4)
    return mask


def _bounds(corners, shape, margin=2):
    lo = np.maximum(0, np.floor(corners.min(axis=0)).astype(int) - margin)
    hi = np.minimum(shape[::-1], np.ceil(corners.max(axis=0)).astype(int) + margin + 1)
    return lo, hi


def _project(points, matrix):
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)


def _track(previous, current, quad, old_skin, new_skin, number):
    def lost():
        return ValueError(f"Rastreamento perdido no quadro {number}. Use um trecho contínuo com "
                          "textura visível e pontos na mesma superfície.")

    if np.array_equal(previous, current):
        return quad.copy()
    # Corners immediately around the selected mark also carry its motion. SAM
    # prevents nearby scenery or another body part from driving the transform.
    center = quad.mean(axis=0)
    support = center + 1.65 * (quad - center)
    lo, hi = _bounds(support, previous.shape)
    x, y = lo
    region = np.s_[y:hi[1], x:hi[0]]
    window = previous[region]
    if min(window.shape) < 4:
        raise lost()
    mask = _polygon(window.shape, support - lo)
    mask[old_skin[region] < 32] = 0
    features = cv2.goodFeaturesToTrack(window, maxCorners=100, qualityLevel=0.008,
                                       minDistance=2.5, mask=mask, blockSize=3)
    if features is None or len(features) < 4:
        raise lost()
    start = features + lo.astype(np.float32)
    settings = dict(winSize=(17, 17), maxLevel=3, criteria=(
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.03))
    end, status, error = cv2.calcOpticalFlowPyrLK(previous, current, start, None, **settings)
    if end is None:
        raise lost()
    back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, end, None, **settings)
    if back is None:
        raise lost()
    start, end, back = [points.reshape(-1, 2) for points in (start, end, back)]
    extent = max(4.0, float(np.sqrt(cv2.contourArea(quad))))
    good = (status.ravel().astype(bool) & reverse_status.ravel().astype(bool)
            & (error.ravel() < 35) & (np.linalg.norm(start - back, axis=1) < max(0.9, extent * 0.018))
            & np.isfinite(end).all(axis=1))
    good &= (end >= 0).all(axis=1) & (end < np.array(current.shape[::-1]) - 0.5).all(axis=1)
    indices = np.flatnonzero(good)
    if len(indices):
        pixels = np.rint(end[indices]).astype(int)
        indices = indices[new_skin[pixels[:, 1], pixels[:, 0]] >= 32]
    if len(indices) < 4:
        raise lost()
    a, b = start[indices], end[indices]
    threshold = max(1.1, min(3.5, extent * 0.03))
    affine, votes = cv2.estimateAffine2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=threshold,
                                         maxIters=800, confidence=0.995, refineIters=10)
    if affine is None:
        raise lost()
    inlier = votes.ravel().astype(bool)
    if inlier.sum() < max(4, 0.5 * len(a)):
        raise lost()
    if cv2.contourArea(cv2.convexHull(a[inlier])) < max(4.0, 0.035 * cv2.contourArea(quad)):
        raise lost()
    # An affine update is stable with few points. Use perspective only when
    # widely distributed observations improve the actual reprojection residual.
    matrix = np.vstack([affine, [0, 0, 1]])

    def plausible(transform):
        projected = _project(quad, transform)
        if not np.isfinite(projected).all() or not cv2.isContourConvex(projected):
            return False
        old_area = cv2.contourArea(quad, oriented=True)
        new_area = cv2.contourArea(projected, oriented=True)
        lengths = np.linalg.norm(np.roll(projected, 1, axis=0) - projected, axis=1)
        scales = lengths / np.linalg.norm(np.roll(quad, 1, axis=0) - quad, axis=1)
        return (0.52 < new_area / old_area < 1.85
                and np.all((scales > 0.62) & (scales < 1.55))
                and np.max(np.linalg.norm(projected - quad, axis=1)) < max(30, 1.7 * extent))

    if not plausible(matrix):
        raise lost()
    if inlier.sum() >= 12 and cv2.contourArea(cv2.convexHull(a[inlier])) >= 0.3 * cv2.contourArea(quad):
        projective, _ = cv2.findHomography(a[inlier], b[inlier], method=0)
        if projective is not None and plausible(projective):
            affine_error = np.median(np.linalg.norm(_project(a[inlier], matrix) - b[inlier], axis=1))
            perspective_error = np.median(np.linalg.norm(_project(a[inlier], projective) - b[inlier], axis=1))
            if perspective_error + 0.12 < 0.8 * affine_error:
                matrix = projective
    return _project(quad, matrix)


def _paint(photo, reference_quad, base, quad, skin, feather, match_light):
    lo, hi = _bounds(quad, skin.shape)
    if np.any(hi <= lo):
        raise ValueError("A região rastreada saiu do vídeo.")
    region = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    points = (quad - lo).astype(np.float32)
    coverage = _polygon(skin[region].shape, points)
    # Antialias only inward: even a partially covered sample outside the
    # selected polygon must preserve its decoded base pixel exactly.
    yy, xx = np.ogrid[:coverage.shape[0], :coverage.shape[1]]
    orientation = np.sign(cv2.contourArea(points, oriented=True))
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        cross = (b[0] - a[0]) * (yy - a[1]) - (b[1] - a[1]) * (xx - a[0])
        coverage[cross * orientation < 0] = 0
    transform = cv2.getPerspectiveTransform(reference_quad, points)
    # RGBa is premultiplied; linear sampling of a transparent PNG cannot
    # contribute hidden colors to the visible rim of the transferred patch.
    warped = cv2.warpPerspective(photo, transform, tuple(map(int, hi - lo)),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    opacity = warped[..., 3].astype(np.float32) / 255
    ref_rgb = np.minimum(255, warped[..., :3] / np.maximum(opacity[..., None], 1 / 255)).astype(np.uint8)
    local_skin = skin[region].astype(np.float32) / 255
    alpha = (coverage.astype(np.float32) / 255) * opacity * local_skin
    if np.count_nonzero(alpha > 0.08) < 4:
        raise ValueError("A região selecionada não tem interseção visível suficiente com a máscara de pele.")
    distance = cv2.distanceTransform((alpha > 0).astype(np.uint8), cv2.DIST_L2, 5)
    if match_light:
        # Match the local surround, avoiding the mark itself where possible.
        # A constant offset in Lab keeps spatial texture contrast intact.
        valid = alpha > 0.55
        if np.count_nonzero(valid) >= 8:
            rim = valid & (distance <= np.quantile(distance[valid], 0.50))
            lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            base_lab = cv2.cvtColor(base[region], cv2.COLOR_RGB2LAB)
            delta = np.median(base_lab[rim], axis=0) - np.median(lab[rim], axis=0)
            ref_rgb = cv2.cvtColor(np.clip(lab + delta, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    if feather > 0:
        t = np.minimum(1, distance / feather)
        alpha *= t * t * (3 - 2 * t)
    matte = np.zeros_like(skin)
    matte[region] = np.rint(255 * alpha).astype(np.uint8)
    if not matte.any():
        raise ValueError("A suavização eliminou toda a cobertura da textura. Reduza feather.")
    candidate = base.copy()
    candidate[region] = ref_rgb
    return candidate, matte


def transfer_reference_skin(source: Path, reference: Path, reference_points, target_points,
                            masks: Path, output: Path, *, base: Path | None = None,
                            feather: float = 4.0, match_light: bool = True) -> Path:
    """Transfer an ordered convex photo quad to a registered skin quad in frame zero.

    Coordinates refer to the displayed image (EXIF applied) and displayed video.
    Track only on source. Composite over base if supplied, with original source audio.
    Masks are an externally supplied or SAM-generated sequence 000000.png, ...
    """
    source, reference, masks, output = map(lambda p: Path(p).resolve(), (source, reference, masks, output))
    base = Path(base).resolve() if base is not None else source
    if output in (source, base, reference):
        raise ValueError("Escolha uma saída diferente da foto e dos vídeos de entrada.")
    if not np.isfinite(feather) or feather < 0:
        raise ValueError("A suavização deve ser um número finito maior ou igual a zero.")
    original = video_info(source)
    size = original.width, original.height
    if base != source:
        info = video_info(base)
        if (info.width, info.height, info.frames, info.fps) != (*size, original.frames, original.fps):
            raise ValueError("A base editada precisa ter as mesmas dimensões, quadros e FPS da fonte.")
    verify_source_if_recorded(source, masks)
    files = _mask_index(masks, original.frames)
    with Image.open(reference) as opened:
        display = ImageOps.exif_transpose(opened)
        ref_quad = _corners(reference_points, display.size, "Foto")
        photo = np.asarray(display.convert("RGBA").convert("RGBa"))
    quad = _corners(target_points, size, "Vídeo")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".reference-", dir=output.parent) as tmp:
        directory = Path(tmp)
        candidate = directory / "texture.mp4"
        effective_masks = directory / "masks"
        effective_masks.mkdir()
        alpha_format = PngInfo()
        alpha_format.add_text("alpha_encoding", "uint8")
        with ExitStack() as stack:
            source_reader, source_log = _decoder(stack, source)
            readers = [(source_reader, source_log)]
            if base != source:
                base_reader, base_log = _decoder(stack, base)
                readers.append((base_reader, base_log))
            writer, writer_log = _start(stack, [
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(original.fps),
                "-i", "pipe:0", "-an", "-c:v", "libx264rgb", "-crf", "0", "-preset", "ultrafast",
                "-threads", "2", str(candidate),
            ], stdin=subprocess.PIPE)
            previous = previous_skin = None
            try:
                for i, file in enumerate(files):
                    rgb = np.asarray(_frame(source_reader.stdout, size))
                    base_rgb = np.asarray(_frame(base_reader.stdout, size)) if base != source else rgb
                    current = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    skin = np.asarray(_read_mask(file, size))
                    if previous is not None:
                        quad = _track(previous, current, quad, previous_skin, skin, i)
                    try:
                        painted, matte = _paint(photo, ref_quad, base_rgb, quad, skin, feather, match_light)
                    except ValueError as exc:
                        raise ValueError(f"Quadro {i}: {exc}") from exc
                    writer.stdin.write(painted.tobytes())
                    Image.fromarray(matte).save(effective_masks / file.name, pnginfo=alpha_format)
                    previous, previous_skin = current, skin
                writer.stdin.close()
            except BrokenPipeError:
                _check(writer, writer_log)
                raise
            for proc, log in readers:
                if proc.stdout.read(1):
                    raise ValueError("O decodificador retornou quadros adicionais.")
                _check(proc, log)
            _check(writer, writer_log)
        compose_video(source, candidate, effective_masks, output, base=base)
    return output


def main():
    parser = argparse.ArgumentParser(description="Transfira uma textura da foto para uma região de pele selecionada.")
    parser.add_argument("--source", required=True, type=Path, help="vídeo original para rastreamento e áudio")
    parser.add_argument("--reference", required=True, type=Path, help="foto de referência")
    parser.add_argument("--reference-points", required=True, type=json.loads, help="quatro [x,y] na foto, em ordem circular")
    parser.add_argument("--target-points", required=True, type=json.loads, help="quatro [x,y] correspondentes no quadro zero")
    parser.add_argument("--masks", required=True, type=Path, help="pasta com PNGs da pele, de 000000.png em diante")
    parser.add_argument("--base", type=Path, help="vídeo já editado, alinhado com a fonte")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--feather", type=float, default=4, help="largura da borda suave em pixels")
    parser.add_argument("--no-match-light", action="store_true")
    args = parser.parse_args()
    try:
        result = transfer_reference_skin(args.source, args.reference, args.reference_points, args.target_points,
                                         args.masks, args.output, base=args.base, feather=args.feather,
                                         match_light=not args.no_match_light)
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        parser.exit(1, f"Erro: {exc}\n")
    print(result)


if __name__ == "__main__":
    main()
