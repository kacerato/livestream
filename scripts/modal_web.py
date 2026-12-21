"""Serve the authenticated CPU editor on Modal. Deploy modal_edit.py separately for H100 edits."""
import os
from pathlib import Path
import sys
import tempfile

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/opt/livestream"
app = modal.App("livestream-studio")
login = modal.Secret.from_name("livestream-editor-login", required_keys=["EDITOR_USER", "EDITOR_PASSWORD"])

image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("ffmpeg", "ca-certificates", "libgomp1")
    .env({"GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_TEMP_DIR": "/tmp/gradio",
          "PYTHONPATH": REMOTE, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .add_local_file(ROOT / "requirements-sam.txt", REMOTE + "/requirements-sam.txt", copy=True)
    .add_local_file(ROOT / "scripts/setup-sam.sh", REMOTE + "/scripts/setup-sam.sh", copy=True)
    .add_local_file(ROOT / "scripts/prepare-sam.py", REMOTE + "/scripts/prepare-sam.py", copy=True)
    .run_commands(f"cd {REMOTE} && bash scripts/setup-sam.sh")
)
# Mount only the application modules used by Gradio and its isolated SAM worker.
for name in ("__init__", "web", "pipeline", "compose", "segment", "sam_worker", "modal_payload",
             "protect", "reference_skin", "liveedit"):
    image = image.add_local_file(ROOT / "editor" / (name + ".py"), f"{REMOTE}/editor/{name}.py")


def render_on_gpu(source, masks, instruction, output):
    from editor.compose import video_info
    from editor.modal_payload import prepare_inputs

    video, mattes, manifest = prepare_inputs(source, masks)
    if not 1 <= len(instruction.strip()) <= 4000:
        raise ValueError("A instrução deve ter entre 1 e 4000 caracteres.")
    # Lookup is lazy: no remote invocation during page loads, logins or CPU operations.
    renderer = modal.Function.from_name("livestream-liveedit", "edit_batch")
    edited = renderer.remote(video, mattes, manifest, instruction.strip())
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        ready = Path(staging) / "resultado.mp4"
        ready.write_bytes(edited)
        original, result = video_info(source), video_info(ready)
        if (result.width, result.height, result.fps, result.frames) != (
                original.width, original.height, original.fps, original.frames):
            raise RuntimeError("A GPU devolveu um clipe com dimensões, cadência ou número de quadros inesperados.")
        os.link(ready, output)


def create_web_app(user, password):
    import gradio as gr
    from fastapi import FastAPI
    from editor.modal_payload import LIMIT_BYTES
    from editor.web import build_app

    if not (user and password):
        raise RuntimeError("Preencha EDITOR_USER e EDITOR_PASSWORD no secret livestream-editor-login.")
    base = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    studio_ui = build_app(device="cpu", backend="modal", modal_renderer=render_on_gpu)
    return gr.mount_gradio_app(base, studio_ui, path="/", auth=(user, password),
                               max_file_size=LIMIT_BYTES, enable_monitoring=False, show_error=False,
                               app_kwargs={"docs_url": None, "redoc_url": None, "openapi_url": None})


@app.function(image=image, secrets=[login], cpu=4, memory=8192, min_containers=0,
              max_containers=1, scaledown_window=900, timeout=3600, env={"HF_HUB_OFFLINE": "1"})
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def studio():
    # Modal supplies the editor login only to this running CPU container.
    # Cross-function calls use the container's native Modal identity.
    if REMOTE not in sys.path:
        sys.path.insert(0, REMOTE)
    return create_web_app(os.environ.get("EDITOR_USER"), os.environ.get("EDITOR_PASSWORD"))
