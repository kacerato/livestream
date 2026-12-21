import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from editor.compose import compose_video, video_info
from editor.pipeline import MANIFEST, ROOT, _identity, _mask_digest, _verify_source
from editor.protect import subtract_protection


class ProtectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.video = self.root / "clip.mp4"
        self.edit_video = self.root / "edit.mp4"
        self.output = self.root / "result.mp4"
        self.effective = self.root / "effective"
        self.before = np.empty((2, 16, 20, 3), dtype=np.uint8)
        self.before[:] = [16, 70, 130]
        self.before[0, 2:14, 5:10] = [95, 58, 44]
        self.before[1, 2:14, 7:12] = [221, 170, 131]
        self.after = np.full_like(self.before, [216, 15, 84])
        self.video_write(self.video, self.before, audio=True)
        self.video_write(self.edit_video, self.after)

    @staticmethod
    def video_write(path, data, audio=False):
        args = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-video_size", "20x16", "-framerate", "5", "-i", "pipe:0"]
        if audio:
            args += ["-f", "lavfi", "-i", "sine=frequency=440:duration=0.4", "-c:a", "aac"]
        subprocess.run([*args, "-c:v", "libx264rgb", "-crf", "0", "-threads", "1", str(path)],
                       input=data.tobytes(), check=True)

    def decoded(self):
        rgb = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(self.output),
                                      "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        return np.frombuffer(rgb, dtype=np.uint8).reshape(self.before.shape)

    def selection(self, name, masks):
        folder = self.root / name
        folder.mkdir()
        files = []
        for i, mask in enumerate(masks):
            files.append(folder / f"{i:06d}.png")
            Image.fromarray(mask.astype(np.uint8)).save(files[-1])
        (folder / MANIFEST).write_text(json.dumps({
            "sha256": _identity(self.video), "masks_sha256": _mask_digest(files), "frames": len(files),
        }))
        return folder

    def test_moving_skin_remains_exact_and_unprotected_edit_remains_full(self):
        edit = np.zeros((2, 16, 20), dtype=np.uint8)
        edit[:, 2:14, 3:17] = 255
        skin = np.zeros_like(edit)
        skin[0, 2:14, 5:10] = 255
        skin[1, 2:14, 7:12] = 255
        editable = self.selection("edit_region", edit)
        protected = self.selection("skin", skin)
        subprocess.run([sys.executable, "-m", "editor", "protect", self.video, editable, protected,
                        self.effective], cwd=ROOT, stdout=subprocess.PIPE, check=True)
        _verify_source(self.video, self.effective)
        compose_video(self.video, self.edit_video, self.effective, self.output)
        pixels = self.decoded()
        keep = (edit == 0) | (skin == 255)
        np.testing.assert_array_equal(pixels[keep], self.before[keep])
        np.testing.assert_array_equal(pixels[~keep], self.after[~keep])
        self.assertEqual(video_info(self.video), video_info(self.output))

    def test_soft_coverage_and_one_level_of_alpha(self):
        edit = np.zeros((2, 16, 20), dtype=np.uint8)
        edit[0, 2:14, 4:16] = 159
        edit[1, 2:14, 4:16] = 2
        skin = np.full_like(edit, 128)
        left = self.selection("editable", edit)
        right = self.selection("protect", skin)
        subtract_protection(self.video, left, right, self.effective)
        expected = ((edit.astype(np.uint16) * (255 - skin.astype(np.uint16)) + 127) // 255).astype(np.uint8)
        for i in range(2):
            with Image.open(self.effective / f"{i:06d}.png") as alpha:
                np.testing.assert_array_equal(np.asarray(alpha), expected[i])
        self.assertEqual(expected[1].max(), 1)
        compose_video(self.video, self.edit_video, self.effective, self.output)
        blend = [Image.composite(Image.fromarray(a), Image.fromarray(b), Image.fromarray(m))
                 for b, a, m in zip(self.before, self.after, expected)]
        np.testing.assert_array_equal(self.decoded(), np.asarray(blend))

    def test_base_keeps_previous_edit_and_original_audio(self):
        base = self.root / "previous.mp4"
        previous = np.full_like(self.before, [34, 176, 80])
        self.video_write(base, previous)
        mask = np.zeros((2, 16, 20), dtype=np.uint8)
        mask[:, 6:9, 6:9] = 255
        folder = self.selection("new_mark", mask)
        compose_video(self.video, self.edit_video, folder, self.output, base=base)
        result = self.decoded()
        np.testing.assert_array_equal(result[mask == 0], previous[mask == 0])
        np.testing.assert_array_equal(result[mask != 0], self.after[mask != 0])
        def audio(path):
            return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
                                            "-c:a", "copy", "-f", "adts", "pipe:1"])
        self.assertTrue(audio(self.video))
        self.assertEqual(audio(self.video), audio(self.output))
        short = self.root / "short.mp4"
        self.video_write(short, previous[:1])
        signature = _identity(self.output)
        with self.assertRaisesRegex(ValueError, "contagem"):
            compose_video(self.video, self.edit_video, folder, self.output, base=short)
        self.assertEqual(_identity(self.output), signature)

    def test_unverified_changed_or_mismatched_inputs_never_publish(self):
        masks = np.zeros((2, 16, 20), dtype=np.uint8)
        left = self.selection("edit", masks)
        right = self.selection("skin", masks)
        self.effective.mkdir()
        with self.assertRaisesRegex(ValueError, "outro vídeo"):
            subtract_protection(self.edit_video, left, right, self.effective)
        Image.new("L", (20, 16), 255).save(right / "000001.png")
        with self.assertRaisesRegex(ValueError, "alterada"):
            subtract_protection(self.video, left, right, self.effective)
        (right / MANIFEST).unlink()
        with self.assertRaisesRegex(ValueError, "sem manifesto"):
            subtract_protection(self.video, left, right, self.effective)
        self.assertEqual(list(self.effective.iterdir()), [])
        self.assertEqual(list(self.root.glob(".protect-*")), [])


if __name__ == "__main__":
    unittest.main()
