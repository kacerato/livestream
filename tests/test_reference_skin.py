import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from editor.reference_skin import _corners, _paint, transfer_reference_skin


SIZE = (104, 84)
QUAD = np.array([[26, 22], [62, 22], [62, 54], [26, 54]], np.float32)


def write_video(path, frames, *, audio=False):
    width, height = SIZE
    args = ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", "10", "-i", "pipe:0"]
    if audio:
        args += ["-f", "lavfi", "-i", "sine=frequency=260:duration=0.8",
                 "-map", "0:v:0", "-map", "1:a", "-c:a", "aac"]
    args += ["-c:v", "libx264rgb", "-crf", "0", "-threads", "1", "-frames:v", str(len(frames)), str(path)]
    subprocess.run(args, input=np.asarray(frames).tobytes(), check=True)


def decode(path):
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-an",
                                    "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1", "pipe:1"])
    return np.frombuffer(data, np.uint8).reshape(-1, SIZE[1], SIZE[0], 3)


class ReferenceSkinTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.source = self.directory / "tracked.mp4"
        self.base = self.directory / "edited.mp4"
        self.photo = self.directory / "reference.png"
        self.output = self.directory / "out.mp4"
        self.masks = self.directory / "skin"
        self.masks.mkdir()
        patch = np.full((SIZE[1], SIZE[0], 3), (197, 152, 131), np.uint8)
        cv2.line(patch, (37, 36), (50, 42), (52, 37, 33), 3, cv2.LINE_AA)
        Image.fromarray(patch).save(self.photo)

    def make_source(self, *, cut=False):
        # Local speckle on a moving synthetic skin region gives the tracker
        # real, repeatable image features while the separate edit is textureless.
        rng = np.random.default_rng(14)
        before = np.full((SIZE[1], SIZE[0], 3), 40, np.uint8)
        noise = rng.integers(-28, 29, (52, 61, 1), dtype=np.int16)
        before[12:64, 16:77] = (np.array([165, 126, 104]) + noise).astype(np.uint8)
        originals, bases = [], []
        for n in range(8):
            dx, dy = 2*n, n
            shifted = np.roll(before, (dy, dx), axis=(0, 1))
            originals.append(np.zeros_like(shifted) if cut and n >= 3 else shifted)
            base = np.full_like(before, (175, 138, 116))
            base[:8] = (100, 201, 232)
            bases.append(base)
            mask = np.zeros(SIZE[::-1], np.uint8)
            mask[12+dy:64+dy, 16+dx:77+dx] = 255
            # An occluder cuts through the patch. Those base pixels must survive.
            mask[23+dy:31+dy, 46+dx:54+dx] = 0
            Image.fromarray(mask).save(self.masks / f"{n:06d}.png")
        write_video(self.source, originals, audio=True)
        write_video(self.base, bases)
        return np.asarray(bases)

    def test_optical_motion_masked_detail_audio_and_preserved_prior_edits(self):
        base = self.make_source()
        result = transfer_reference_skin(self.source, self.photo, QUAD, QUAD, self.masks,
                                         self.output, base=self.base, feather=3)
        edited = decode(result)
        self.assertEqual(len(edited), 8)
        for i, frame in enumerate(edited):
            dx, dy = 2*i, i
            matte = np.asarray(Image.open(self.masks / f"{i:06d}.png"))
            protected = matte == 0
            # Inside the SAM mask but far outside the selected quad.
            protected[13+dy, 18+dx] = True
            np.testing.assert_array_equal(frame[protected], base[i][protected])
            mark = frame[38+dy:41+dy, 42+dx:45+dx, 0]
            self.assertLess(mark.mean(), 100, "dark localized mark must track the selected patch")
        info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a",
                                        "-show_entries", "stream=codec_name", "-of", "json", str(result)])
        self.assertEqual(json.loads(info)["streams"][0]["codec_name"], "aac")

    def test_complete_tracking_loss_never_publishes_partial_video(self):
        self.make_source(cut=True)
        self.output.write_bytes(b"prior output")
        with self.assertRaisesRegex(ValueError, "Rastreamento perdido no quadro 3"):
            transfer_reference_skin(self.source, self.photo, QUAD, QUAD, self.masks, self.output)
        self.assertEqual(self.output.read_bytes(), b"prior output")

    def test_very_soft_matte_stays_one_level_instead_of_becoming_opaque(self):
        black = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        white = np.full_like(black, 255)
        write_video(self.source, [black])
        Image.fromarray(white).save(self.photo)
        Image.fromarray(white[..., 0]).save(self.masks / "000000.png")
        result = transfer_reference_skin(self.source, self.photo, QUAD, QUAD, self.masks,
                                         self.output, feather=420, match_light=False)
        pixels = decode(result)
        self.assertEqual(pixels.max(), 1)
        self.assertEqual(pixels[0, 21, 40].max(), 0)

    def test_rejects_bow_tie_and_outside_selection(self):
        with self.assertRaisesRegex(ValueError, "convexa"):
            _corners(QUAD[[0, 2, 1, 3]], SIZE, "Foto")
        with self.assertRaisesRegex(ValueError, "dentro"):
            _corners(QUAD - 100, SIZE, "Vídeo")

    def test_inner_feather_and_lighting_preserve_mark_contrast(self):
        reference = np.array(Image.open(self.photo).convert("RGBA"))
        base = np.full((SIZE[1], SIZE[0], 3), (131, 96, 85), np.uint8)
        skin = np.full(SIZE[::-1], 255, np.uint8)
        painted, matte = _paint(reference, QUAD, base, QUAD, skin, feather=5, match_light=True)
        self.assertLess(abs(int(painted[33, 43, 0]) - 131), 6)
        self.assertGreater(int(painted[33, 43, 0]) - int(painted[38, 43, 0]), 65)
        self.assertEqual(matte[10, 10], 0)
        self.assertLess(matte[22, 44], matte[27, 44])
        self.assertEqual(matte[30, 44], 255)


if __name__ == "__main__":
    unittest.main()
