import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from editor.compose import compose_video, video_info


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)])


def raw_frames(video, size):
    raw = ffmpeg("-i", video, "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
                 "-f", "rawvideo", "pipe:1")
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, size[1], size[0], 3)


class ComposeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source.mp4"
        self.edit = self.root / "edit.mp4"
        self.out = self.root / "output.mp4"
        self.masks = self.root / "masks"
        self.masks.mkdir()
        self.size = (48, 32)
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=48x32:rate=30000/1001", "-f", "lavfi", "-i",
               "sine=frequency=555:duration=0.6", "-map", "0:v", "-map", "1:a", "-frames:v", "5",
               "-c:v", "libx264", "-c:a", "aac", self.source)
        ffmpeg("-f", "lavfi", "-i", "color=cyan:s=48x32:r=30000/1001", "-frames:v", "5",
               "-c:v", "libx264", self.edit)
        for i in range(5):
            mask = np.zeros((32, 48), dtype=np.uint8)
            mask[3 + i:14 + i, 7:16] = 255
            mask[3 + i:14 + i, 16] = 128
            Image.fromarray(mask).save(self.masks / f"{i:06d}.png")

    def test_pixel_exact_outside_each_mask_and_preserves_audio(self):
        compose_video(self.source, self.edit, self.masks, self.out)
        source, edit, result = [raw_frames(p, self.size) for p in (self.source, self.edit, self.out)]
        self.assertEqual(video_info(self.out).fps, Fraction(30000, 1001))
        self.assertEqual(len(result), 5)
        for i in range(len(source)):
            with Image.open(self.masks / f"{i:06d}.png") as mask:
                expected = np.array(Image.composite(Image.fromarray(edit[i]), Image.fromarray(source[i]), mask))
            np.testing.assert_array_equal(result[i], expected)
        def audio(path):
            return ffmpeg("-i", path, "-map", "0:a", "-c:a", "copy", "-f", "adts", "pipe:1")
        self.assertTrue(audio(self.source))
        self.assertEqual(audio(self.out), audio(self.source))

    def test_missing_or_wrong_sized_masks_preserve_previous_output(self):
        self.out.write_bytes(b"previous output")
        bad = self.masks / "000004.png"
        bad.unlink()
        with self.assertRaisesRegex(ValueError, "sequenciais"):
            compose_video(self.source, self.edit, self.masks, self.out)
        Image.new("L", (48, 31)).save(bad)
        with self.assertRaisesRegex(ValueError, "dimensões"):
            compose_video(self.source, self.edit, self.masks, self.out)
        self.assertEqual(self.out.read_bytes(), b"previous output")
        self.assertFalse(list(self.root.glob(".compose-*")))

    def test_wrong_frame_count_and_vfr_are_rejected(self):
        short = self.root / "short.mp4"
        ffmpeg("-i", self.edit, "-frames:v", "3", "-c:v", "libx264", short)
        with self.assertRaisesRegex(ValueError, "contagem"):
            compose_video(self.source, short, self.masks, self.out)
        vfr = self.root / "vfr.mp4"
        ffmpeg("-i", self.edit, "-vf", "select=not(eq(n\\,2))", "-fps_mode", "vfr", "-c:v", "libx264", vfr)
        with self.assertRaisesRegex(ValueError, "CFR"):
            video_info(vfr)
        self.assertFalse(self.out.exists())

    def test_truncated_edit_and_extra_mask_never_publish(self):
        self.out.write_bytes(b"previous output")
        broken = self.root / "broken.mp4"
        data = self.edit.read_bytes()
        broken.write_bytes(data[:len(data) // 2])
        with self.assertRaises(ValueError):
            compose_video(self.source, broken, self.masks, self.out)
        Image.new("L", self.size).save(self.masks / "000005.png")
        with self.assertRaisesRegex(ValueError, "sequenciais"):
            compose_video(self.source, self.edit, self.masks, self.out)
        self.assertEqual(self.out.read_bytes(), b"previous output")

    def test_delayed_video_preserves_original_audio_sync(self):
        delayed = self.root / "delayed.mp4"
        ffmpeg("-itsoffset", "0.074", "-i", self.source, "-i", self.source,
               "-map", "0:v", "-map", "1:a", "-copyts", "-c", "copy", delayed)
        source = video_info(delayed)
        self.assertGreater(source.start, 0)
        compose_video(delayed, self.edit, self.masks, self.out)
        self.assertEqual(video_info(self.out).start, source.start)

    def test_rotation_is_baked_into_output(self):
        rotated = self.root / "rotated.mp4"
        ffmpeg("-display_rotation:v:0", "90", "-i", self.source, "-c", "copy", rotated)
        info = video_info(rotated)
        self.assertEqual((info.width, info.height), self.size[::-1])
        upright = self.root / "upright.mp4"
        ffmpeg("-i", rotated, "-an", "-c:v", "libx264", upright)
        for file in self.masks.glob("*.png"):
            Image.new("L", self.size[::-1]).save(file)
        compose_video(rotated, upright, self.masks, self.out)
        np.testing.assert_array_equal(raw_frames(self.out, self.size[::-1]), raw_frames(rotated, self.size[::-1]))


if __name__ == "__main__":
    unittest.main()
