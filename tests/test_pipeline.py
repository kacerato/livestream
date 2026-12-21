"""Exercise the CLI with tiny real media. Only SAM's inference process is replaced."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from editor.compose import video_info
from editor.pipeline import ROOT, generate_masks


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.shared.cleanup)
        cls.source = Path(cls.shared.name) / "original.mp4"
        cls.other = Path(cls.shared.name) / "different.mp4"
        for file, pattern in ((cls.source, "testsrc2"), (cls.other, "testsrc")):
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                f"{pattern}=size=48x32:rate=10:duration=0.3", "-c:v", "libx264",
                "-threads", "1", "-pix_fmt", "yuv420p", str(file),
            ], check=True)

    def setUp(self):
        self.jobs = tempfile.TemporaryDirectory()
        self.addCleanup(self.jobs.cleanup)
        self.folder = Path(self.jobs.name)
        self.masks = self.folder / "selection"
        self.output = self.folder / "result.mp4"

    def make_masks(self, *, n=3, status=0, threads=None):
        real_run = subprocess.run
        env = {"SAM_PYTHON": sys.executable, **(threads or {})}

        def run(args, **kwargs):
            if args[-1] != "editor.sam_worker":
                return real_run(args, **kwargs)
            payload = json.loads(kwargs["input"])
            self.assertEqual(payload["source"], str(self.source))
            requested = kwargs["env"]
            self.assertEqual(requested["OMP_NUM_THREADS"], env.get("OMP_NUM_THREADS", "2"))
            self.assertEqual(requested["MKL_NUM_THREADS"], env.get("MKL_NUM_THREADS", "2"))
            staged = Path(payload["mask_dir"])
            staged.mkdir()
            for i in range(n):
                matte = Image.new("L", (48, 32))
                matte.paste(255, (i, 0, i + 24, 32))
                matte.save(staged / f"{i:06d}.png")
            return subprocess.CompletedProcess(args, status, "", "falha simulada" if status else "")

        with patch.dict(os.environ, env):
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                if name not in env:
                    os.environ.pop(name, None)
            with patch("editor.pipeline.subprocess.run", side_effect=run):
                return generate_masks(self.source, self.masks, [[12, 14, 1]])

    def cli(self, *args):
        return subprocess.run([sys.executable, "-m", "editor", *map(str, args)], cwd=ROOT,
                              text=True, capture_output=True)

    def test_mask_manifest_and_blur_cli(self):
        self.assertEqual(self.make_masks(), 3)
        manifest = json.loads((self.masks / "source.json").read_text())
        self.assertEqual(manifest["sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(manifest["frames"], 3)
        result = self.cli("blur", self.source, self.masks, self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(video_info(self.source), video_info(self.output))

    def test_other_video_with_identical_geometry_is_rejected_before_editing(self):
        self.make_masks(threads={"OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "4"})
        self.output.write_bytes(b"keep")
        for args in [
            ("blur", self.other, self.masks, self.output),
            ("edit", self.other, self.masks, self.output, "--instruction", "Change shirt color"),
            ("compose", self.other, self.source, self.masks, self.output),
        ]:
            with self.subTest(command=args[0]):
                result = self.cli(*args)
                self.assertEqual(result.returncode, 1)
                self.assertIn("outro vídeo", result.stderr)
                self.assertEqual(self.output.read_bytes(), b"keep")

    def test_modified_mask_and_invalid_manifest_fail_without_publishing(self):
        self.make_masks()
        Image.new("L", (48, 32), 255).save(self.masks / "000001.png")
        args = ["compose", self.source, self.other, self.masks, self.output]
        self.assertIn("alterada", self.cli(*args).stderr)
        (self.masks / "source.json").write_text("{}")
        invalid = self.cli(*args)
        self.assertEqual(invalid.returncode, 1)
        self.assertIn("Registro de máscaras inválido", invalid.stderr)
        self.assertNotIn("Traceback", invalid.stderr)
        self.assertFalse(self.output.exists())

    def test_incomplete_or_failed_worker_leaves_empty_destination(self):
        self.masks.mkdir()
        for count, status, expected in ((1, 0, ValueError), (2, 1, RuntimeError)):
            with self.subTest(status=status):
                with self.assertRaises(expected):
                    self.make_masks(n=count, status=status)
                self.assertEqual(list(self.masks.iterdir()), [])
                self.assertEqual(list(self.folder.glob(".sam-*")), [])

    def test_legacy_manifest_and_external_masks(self):
        self.make_masks()
        file = self.masks / "source.json"
        metadata = json.loads(file.read_text())
        del metadata["masks_sha256"]
        file.write_text(json.dumps(metadata))
        blur = self.cli("blur", self.source, self.masks, self.output)
        self.assertEqual(blur.returncode, 0, blur.stderr)
        file.unlink()
        compose = self.cli("compose", self.source, self.other, self.masks, self.output)
        self.assertEqual(compose.returncode, 0, compose.stderr)
        self.assertEqual(video_info(self.output).frames, 3)


if __name__ == "__main__":
    unittest.main()
