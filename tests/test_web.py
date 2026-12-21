import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from editor.web import Session, add_point, check_source, dispose, render_video


class WebSelectionTests(unittest.TestCase):
    def test_new_point_invalidates_mask_and_deletes_previous_result(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = root / "quadro.png"
            Image.new("RGB", (80, 48), "blue").save(first)
            masks = root / "mascaras"
            masks.mkdir()
            Image.new("L", (80, 48), 255).save(masks / "000000.png")
            result = root / "desfoque.mp4"
            result.touch()
            state = Session(directory=root, frame=first, masks=masks, result=result)
            add_point(state, [30, 15], False)
            self.assertEqual(state.points, [(30, 15, 0)])
            self.assertFalse(masks.exists())
            self.assertFalse(result.exists())
            with self.assertRaisesRegex(ValueError, "Gere e confira"):
                render_video(state, "", blur=True)

    def test_cleanup_removes_only_working_files_and_stale_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.mp4"
            source.touch()
            work = Path(folder) / "session"
            work.mkdir()
            state = Session(directory=work, source=source)
            with self.assertRaisesRegex(ValueError, "primeiro quadro"):
                check_source(state, str(source.with_name("outro.mp4")))
            check_source(state, str(source))
            dispose(state)
            self.assertFalse(work.exists())
            self.assertTrue(source.exists())


class ModalDispatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cli = self.root / ".venv-modal/bin/modal"
        self.cli.parent.mkdir(parents=True)
        self.source = self.root / "vídeo de teste.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=32x24:r=5",
                        "-frames:v", "3", "-threads", "1", str(self.source)], check=True)
        self.masks = self.root / "seleção"
        self.masks.mkdir()
        Image.new("L", (32, 24), 255).save(self.masks / "000000.png")
        self.session = Session(directory=self.root, source=self.source, masks=self.masks)

    def install_stub(self, body):
        self.cli.write_text(f"#!{sys.executable}\n" +
                            "import json, os, shutil, sys\nfrom pathlib import Path\n" +
                            "args = sys.argv[1:]\nout = Path(args[args.index('--output') + 1])\n" + body)
        self.cli.chmod(0o700)

    def test_modal_dispatch_preserves_cli_arguments_profile_and_reads_real_mp4(self):
        self.install_stub("Path('args.json').write_text(json.dumps([args, os.environ['MODAL_PROFILE']]))\n"
                          "shutil.copyfile(args[args.index('--video')+1], out)\n")
        prompt = 'Mude a camisa para "azul"; mantenha o fundo.'
        with patch("editor.web.ROOT", self.root), patch.dict(os.environ, {"MODAL_PROFILE": "perfil-de-teste"}):
            result = Path(render_video(self.session, prompt, False, backend="modal"))
        args, profile = json.loads((self.root / "args.json").read_text())
        self.assertEqual(args, ["run", "scripts/modal_edit.py::main", "--video", str(self.source),
                                "--masks", str(self.masks), "--instruction", prompt, "--output", str(result)])
        self.assertEqual(profile, "perfil-de-teste")
        self.assertGreater(result.stat().st_size, 0)
        self.assertEqual(self.session.result, result)

    def test_failed_empty_or_corrupt_modal_output_is_discarded(self):
        for code, message in [
            ("out.write_bytes(b'partial'); sys.exit(2)", "código 2"),
            ("sys.exit(0)", "sem retornar"),
            ("out.write_bytes(b'not a video')", "ler|Vídeo"),
        ]:
            with self.subTest(code=code), patch("editor.web.ROOT", self.root):
                self.install_stub(code)
                with self.assertRaisesRegex((RuntimeError, ValueError), message):
                    render_video(self.session, "Trocar a cor da camisa", False, backend="modal")
                self.assertIsNone(self.session.result)
                self.assertEqual(list(self.root.glob("liveedit-*.mp4")), [])


class SkinWorkflowTests(unittest.TestCase):
    def test_two_selections_cache_independently_and_reference_is_limited_to_skin(self):
        from PIL import ImageDraw
        from editor.pipeline import _identity, _mask_digest
        from editor.web import add_anchor, change_photo, generate_preview, load_source, transfer_mark

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "ficticio.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x48:r=5:c=tan",
                            "-frames:v", "3", "-threads", "1", str(video)], check=True)
            state = load_source(video, Session())
            self.addCleanup(dispose, state)
            add_point(state, [10, 10], True)
            add_point(state, [30, 20], True, skin=True)

            # Deterministic masks isolate the editor's caching, subtraction and
            # references. Subtraction, tracking, encoding and video decoding run normally.
            def selection(source, directory, points, **kwargs):
                mask = Image.new("L", (64, 48), 0)
                bounds = (15, 9, 47, 38) if points[0][0] == 30 else (4, 4, 59, 43)
                ImageDraw.Draw(mask).rectangle(bounds, fill=255)
                directory.mkdir()
                for i in range(3):
                    mask.save(directory / f"{i:06}.png")
                digest = _mask_digest(sorted(directory.glob("*.png")))
                (directory / "source.json").write_text(json.dumps({
                    "sha256": _identity(source), "frames": 3, "masks_sha256": digest,
                }))
                return 3

            with patch("editor.pipeline.generate_masks", side_effect=selection) as sam:
                _, count = generate_preview(state, "cpu")
                self.assertEqual(count, 3)
                self.assertEqual(sam.call_count, 2)
                with Image.open(state.masks / "000000.png") as mask:
                    self.assertEqual(mask.getpixel((30, 20)), 0)
                    self.assertEqual(mask.getpixel((10, 10)), 255)
                original_edit = state.edit_masks
                add_point(state, [3, 3], False, skin=True)
                self.assertIsNone(state.transfer_masks)
                self.assertTrue(original_edit.is_dir())
                generate_preview(state, "cpu")
                self.assertEqual(sam.call_count, 3)
                self.assertEqual(state.transfer_masks, state.skin_masks)

            photo = root / "marca.png"
            pattern = Image.new("RGB", (32, 32), "#cfb08a")
            ImageDraw.Draw(pattern).ellipse((10, 8, 22, 24), fill="#252549")
            pattern.save(photo)
            change_photo(state, photo)
            for pt in [(1, 1), (30, 1), (30, 30), (1, 30)]:
                add_anchor(state, pt, True)
            for pt in [(10, 6), (54, 6), (54, 42), (10, 42)]:
                add_anchor(state, pt, False)
            with self.assertRaisesRegex(ValueError, "vídeo editado"):
                transfer_mark(state, photo, use_edited=True)
            result = Path(transfer_mark(state, photo))
            def first(path):
                raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1",
                                               "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
                return Image.frombytes("RGB", (64, 48), raw)
            before, after = first(video), first(result)
            self.assertNotEqual(before.getpixel((32, 24)), after.getpixel((32, 24)))
            self.assertEqual(before.getpixel((12, 20)), after.getpixel((12, 20)))
            change_photo(state, None)
            self.assertFalse(result.exists())
            self.assertEqual(state.photo_points, [])
            self.assertEqual(state.target_points, [])
            self.assertTrue(state.transfer_masks.is_dir())
