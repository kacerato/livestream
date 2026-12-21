"""CPU checks for LiveEdit's real file, cadence and latent-block contracts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from editor.compose import video_info
from editor.liveedit import _latent_count, preflight_liveedit, run_liveedit


class LiveEditTests(unittest.TestCase):
    def test_shortest_valid_block_keeps_every_source_frame(self):
        for frames in range(1, 500):
            latent = _latent_count(frames)
            self.assertEqual(latent % 3, 0)
            self.assertIn(4 * latent - 3 - frames, range(12))

    def test_missing_upstream_reports_location(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"LIVEEDIT_ROOT": tmp}):
            with self.assertRaisesRegex(RuntimeError, "LIVEEDIT_ROOT"):
                preflight_liveedit()

    def test_adapts_and_restores_fractional_portrait_video(self):
        # Exercise actual FFmpeg and request/response handling. Only the CUDA
        # inference process and its Decord preflight are replaced.
        with tempfile.TemporaryDirectory(prefix="video edit ") as tmp:
            directory = Path(tmp)
            upstream = directory / "upstream"
            upstream.mkdir()
            prompt = 'Turn the jacket blue. /../../folder & "name"'
            (upstream / "inference-mm.py").write_text("""
import json, shutil, sys
from pathlib import Path
args = sys.argv[1:]
def option(name): return args[args.index(name) + 1]
assert '--save_with_index' in args and option('--task') == 'v2v'
assert option('--num_output_frames') == '6'
request, = json.loads(Path(option('--data_path')).read_text())
Path('record.json').write_text(json.dumps(request))
out = Path(option('--output_folder'))
out.mkdir()
shutil.copyfile(request['source_path'], out / '0-0_regular.mp4')
""", encoding="utf-8")
            encoded = directory / "landscape.mp4"
            source = directory / "short source.mp4"
            # Different color fields per ordinal make a duplicated interior
            # frame detectable. Odd raster size plus rotation exercise cropping.
            pixels = bytearray()
            for i in range(11):
                for x in range(89):
                    color = ((19*i + 37*x) % 251, (87*i + 5*x) % 251, (29*i + x) % 251)
                    pixels.extend(bytes(color) * 137)
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-video_size", "137x89", "-framerate", "30000/1001", "-i", "pipe:0",
                            "-frames:v", "11", "-c:v", "libx264rgb", "-crf", "0", str(encoded)],
                           check=True, input=pixels)
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(encoded), "-c", "copy",
                            "-metadata:s:v:0", "rotate=90", str(source)], check=True)
            env = {"LIVEEDIT_ROOT": str(upstream), "LIVEEDIT_PYTHON": sys.executable}
            with patch.dict(os.environ, env), patch("editor.liveedit.preflight_liveedit"), \
                    patch("editor.liveedit._check_decoder"):
                result = run_liveedit(source, prompt, directory / "job")
            self.assertEqual(video_info(result), video_info(source))
            self.assertEqual(json.loads((upstream / "record.json").read_text())["instruction"], prompt)
            self.assertEqual(list(result.parent.iterdir()), [result])

            # Matching decoded RGB frames distinguish true ordinal alignment
            # from a file with the right FPS and count but duplicated frames.
            def reduced_rgb(path):
                return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                                                "-vf", "scale=24:36", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            original, aligned = reduced_rgb(source), reduced_rgb(result)
            self.assertEqual(len(original), len(aligned))
            block = 24 * 36 * 3
            for start in range(0, len(aligned), block):
                frame = aligned[start:start+block]
                errors = [sum(abs(a - b) for a, b in zip(frame, original[j:j+block])) / block
                          for j in range(0, len(original), block)]
                self.assertEqual(errors.index(min(errors)), start // block)
                self.assertLess(min(errors), 9)


if __name__ == "__main__":
    unittest.main()
