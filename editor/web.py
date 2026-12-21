"""Interactive, local interface for the same SAM / LiveEdit pipeline as the CLI."""

import argparse
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Session:
    revision: int = 0
    directory: Path | None = None
    source: Path | None = None
    frame: Path | None = None
    points: list = field(default_factory=list)
    masks: Path | None = None
    result: Path | None = None

    def discard_result(self):
        if self.result is not None:
            self.result.unlink(missing_ok=True)
        self.result = None

    def invalidate_masks(self):
        self.discard_result()
        if self.masks is not None:
            shutil.rmtree(self.masks, ignore_errors=True)
        self.masks = None


def dispose(session):
    if session and session.directory:
        shutil.rmtree(session.directory, ignore_errors=True)


def load_source(filepath, previous):
    dispose(previous)
    session = Session()
    if not filepath:
        return session
    session.directory = Path(tempfile.mkdtemp(prefix="liveedit-editor-"))
    try:
        source = Path(filepath).resolve(strict=True)
        frame = session.directory / "quadro.png"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror",
            "-protocol_whitelist", "file,pipe", "-i", str(source),
            "-map", "0:v:0", "-frames:v", "1", "-threads", "1", str(frame),
        ], check=True, capture_output=True)
        if not frame.is_file():
            raise ValueError("O vídeo não contém um quadro que possa ser exibido.")
        session.source = source
        session.frame = frame
        return session
    except Exception:
        dispose(session)
        raise


def check_source(session, filepath):
    if session.source is None or not filepath or Path(filepath).resolve() != session.source:
        raise ValueError("Carregue um vídeo e aguarde a exibição do primeiro quadro.")


def add_point(session, position, include):
    if not isinstance(position, (tuple, list)) or len(position) != 2:
        raise ValueError("Clique dentro do primeiro quadro.")
    x, y = map(int, position)
    with Image.open(session.frame) as image:
        if not 0 <= x < image.width or not 0 <= y < image.height:
            raise ValueError("O ponto está fora do quadro.")
    session.invalidate_masks()
    session.points.append((x, y, int(include)))


def marked_frame(session):
    if session.frame is None:
        return None
    with Image.open(session.frame) as original:
        image = original.convert("RGB")
    draw = ImageDraw.Draw(image)
    radius = max(4, round(min(image.size) * 0.013))
    stroke = max(1, radius // 4)
    for x, y, include in session.points:
        color = "#087349" if include else "#ae323a"
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline="white", width=stroke)
        half = max(2, radius // 2)
        draw.line((x-half, y, x+half, y), fill="white", width=stroke)
        if include:
            draw.line((x, y-half, x, y+half), fill="white", width=stroke)
    return image


def generate_preview(session, device):
    from editor.pipeline import generate_masks

    if not any(label == 1 for _, _, label in session.points):
        raise ValueError("Marque pelo menos um ponto de inclusão sobre a pessoa ou o objeto.")
    session.invalidate_masks()
    mask_dir = session.directory / f"mascaras-{uuid4().hex}"
    try:
        count = generate_masks(session.source, mask_dir, list(session.points), device=device)
        with Image.open(session.frame) as original, Image.open(mask_dir / "000000.png") as mask:
            image = original.convert("RGB")
            if mask.size != image.size:
                raise ValueError("A máscara tem dimensões diferentes das do vídeo.")
            if mask.getbbox() is None:
                raise ValueError("O SAM não encontrou uma seleção. Mude os pontos e tente novamente.")
            tint = Image.blend(image, Image.new("RGB", image.size, "#55ed81"), 0.48)
            preview = Image.composite(tint, image, mask.convert("L"))
    except Exception:
        shutil.rmtree(mask_dir, ignore_errors=True)
        raise
    session.masks = mask_dir
    return preview, count


def edit_on_modal(source, masks, instruction, output):
    from editor.compose import video_info

    executable = ROOT / ".venv-modal" / "bin" / "modal"
    if not executable.is_file():
        raise RuntimeError("Instale a CLI Modal no ambiente .venv-modal para usar a GPU remota.")
    if output.exists():
        raise ValueError("O arquivo de saída da Modal deve ser novo.")
    command = [
        str(executable), "run", "scripts/modal_edit.py::main", "--video", str(source.resolve()),
        "--masks", str(masks.resolve()), "--instruction", instruction, "--output", str(output.resolve()),
    ]
    try:
        # Inherit the operator's Modal profile and credential bindings. Keep
        # CLI logs on the host instead of exposing them through a browser error.
        job = subprocess.run(command, cwd=ROOT, check=False)
        if job.returncode:
            raise RuntimeError(f"A execução na Modal falhou (código {job.returncode}). "
                               "Confira o acesso à Modal e o log no terminal do editor.")
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("A Modal terminou sem retornar o vídeo editado.")
        generated, original = video_info(output), video_info(source)
        if (generated.width, generated.height, generated.frames, generated.fps) != (
                original.width, original.height, original.frames, original.fps):
            raise ValueError("O vídeo devolvido pela Modal não corresponde à resolução ou à cadência do original.")
    except Exception:
        output.unlink(missing_ok=True)
        raise


def render_video(session, instruction, blur, backend="local"):
    if session.masks is None or not (session.masks / "000000.png").is_file():
        raise ValueError("Gere e confira a máscara destas marcações antes de editar.")
    from editor.pipeline import blur_with_masks, edit_with_masks

    session.discard_result()
    output = session.directory / f"{'desfoque' if blur else 'liveedit'}-{uuid4().hex}.mp4"
    if blur:
        blur_with_masks(session.source, session.masks, output)
    else:
        if not instruction or not instruction.strip():
            raise ValueError("Descreva o que deseja alterar na região selecionada.")
        if backend == "modal":
            edit_on_modal(session.source, session.masks, instruction.strip(), output)
        elif backend == "local":
            edit_with_masks(session.source, session.masks, instruction.strip(), output)
        else:
            raise ValueError("Selecione o backend local ou modal.")
    session.result = output
    return str(output)


def build_app(device="cpu", backend="local"):
    import gradio as gr

    if backend not in ("local", "modal"):
        raise ValueError("Selecione o backend local ou modal.")
    theme = gr.themes.Base(primary_hue="emerald", neutral_hue="slate",
                           font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"])
    with gr.Blocks(title="Editor de vídeo com SAM", theme=theme, analytics_enabled=False,
                   delete_cache=(3600, 86400)) as app:
        gr.Markdown("# Editor de vídeo com SAM\nMarque a pessoa ou o objeto no primeiro quadro. O SAM acompanha a seleção ao longo do vídeo.")
        session = gr.State(Session(), delete_callback=dispose)
        # This small object outlives individual uploads within one browser session.
        # The unqueued upload event can invalidate a running model call immediately.
        upload_state = gr.State({"revision": 0, "path": None})
        upload = gr.File(label="Vídeo de origem", type="filepath", file_types=[".mp4", ".mov", ".webm", ".mkv", ".avi"])
        status = gr.Textbox(label="Estado do editor", interactive=False, value="Carregue um vídeo para começar.")
        with gr.Row():
            with gr.Column():
                frame = gr.Image(label="Primeiro quadro · clique para marcar", type="pil", format="png",
                                 interactive=False, height=360, show_download_button=False)
                mode = gr.Radio(["Incluir", "Excluir"], value="Incluir", label="Tipo de ponto")
                with gr.Row():
                    clear = gr.Button("Limpar marcações")
                    generate = gr.Button("Gerar máscara SAM", variant="primary", interactive=False)
            with gr.Column():
                mask = gr.Image(label="Máscara do primeiro quadro · seleção em verde", format="png", interactive=False, height=360)
                instruction = gr.Textbox(label="Instrução para o LiveEdit", placeholder="Ex.: mude a jaqueta para azul.")
                edit_label = "Editar com LiveEdit · GPU"
                if backend == "modal":
                    gr.Markdown("Ao clicar em **Editar na Modal**, o editor envia o vídeo, as máscaras "
                                "e a instrução à sua conta Modal para processamento na GPU.")
                    edit_label = "Editar na Modal · GPU"
                edit = gr.Button(edit_label, variant="primary", interactive=False)
                blur = gr.Button("Desfocar seleção · CPU", interactive=False)
        result = gr.Video(label="Vídeo editado", interactive=False)

        def refresh(s, message, preview=None):
            ready = s.masks is not None
            return (s, marked_frame(s), preview, None, message,
                    gr.update(interactive=any(p[2] == 1 for p in s.points)),
                    gr.update(interactive=ready), gr.update(interactive=ready))

        def changing_source(path, intent):
            intent["revision"] += 1
            intent["path"] = path
            disabled = gr.update(interactive=False)
            message = "Preparando vídeo…" if path else "Carregue um vídeo para começar."
            return intent, None, None, None, message, disabled, disabled, disabled

        def source_changed(path, s, intent):
            revision = intent["revision"]
            if path != intent["path"]:
                return gr.skip()
            try:
                new = load_source(path, s)
                new.revision = revision
                if revision != intent["revision"]:
                    dispose(new)
                    return gr.skip()
                message = ("Clique na pessoa ou no objeto para incluí-lo na seleção."
                           if path else "Carregue um vídeo para começar.")
                return refresh(new, message)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                message = "Não foi possível ler o primeiro quadro. Confira o vídeo e a instalação do FFmpeg."
                if isinstance(exc, ValueError):
                    message = str(exc)
                if revision != intent["revision"]:
                    return gr.skip()
                return refresh(Session(revision=revision), message)

        def current(path, s, intent):
            return s.revision == intent["revision"] and path == intent["path"]

        def mark(path, s, choice, intent, evt: gr.SelectData):
            if not current(path, s, intent):
                return gr.skip()
            try:
                check_source(s, path)
                add_point(s, evt.index, choice == "Incluir")
                return refresh(s, f"Pontos marcados: {len(s.points)}. Gere a máscara para conferir a seleção.")
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc

        def clear_points(path, s, intent):
            if not current(path, s, intent):
                return gr.skip()
            if not path and not s.source:
                return refresh(s, "Carregue um vídeo para começar.")
            try:
                check_source(s, path)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            s.points.clear()
            s.invalidate_masks()
            return refresh(s, "Marcações removidas. Clique no quadro para começar uma nova seleção.")

        def segment(path, s, intent):
            if not current(path, s, intent):
                return gr.skip()
            try:
                check_source(s, path)
                preview, count = generate_preview(s, device)
                if not current(path, s, intent):
                    return gr.skip()
                return refresh(s, f"Máscara gerada em {count} quadro(s). Confira a seleção em verde antes de editar.", preview)
            except Exception as exc:
                if not current(path, s, intent):
                    return gr.skip()
                s.invalidate_masks()
                return refresh(s, f"Falha ao gerar a máscara. {exc}")

        def apply(path, s, intent, text, use_blur=False):
            if not current(path, s, intent):
                return gr.skip()
            try:
                check_source(s, path)
                output = render_video(s, text, use_blur, backend=backend)
                message = "Edição concluída. Reproduza ou baixe o vídeo."
            except Exception as exc:
                output, message = None, f"Edição indisponível. {exc}"
            return (output, message) if current(path, s, intent) else gr.skip()

        def defocus(path, s, intent):
            return apply(path, s, intent, "", True)

        # Run selection changes and model calls in order. An edit queued after a
        # changed point sees the cleared mask. All edit requests also verify the
        # uploaded file against the source that produced the current selection.
        group = dict(concurrency_id="editor", concurrency_limit=1, trigger_mode="multiple")
        outputs = [session, frame, mask, result, status, generate, edit, blur]
        new_source = upload.change(changing_source, [upload, upload_state], [upload_state, *outputs[1:]],
                                   queue=False, trigger_mode="multiple")
        new_source.then(source_changed, [upload, session, upload_state], outputs, **group)
        frame.select(mark, [upload, session, mode, upload_state], outputs, **group)
        clear.click(clear_points, [upload, session, upload_state], outputs, **group)
        generate.click(segment, [upload, session, upload_state], outputs, **group)
        edit.click(apply, [upload, session, upload_state, instruction], [result, status], **group)
        blur.click(defocus, [upload, session, upload_state], [result, status], **group)
        instruction.input(lambda: None, outputs=result, **group)
    return app.queue()


def main():
    parser = argparse.ArgumentParser(description="Editor de vídeo local com SAM e LiveEdit.")
    parser.add_argument("--host", default="127.0.0.1", help="Endereço de escuta (padrão 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default="cpu", help="Dispositivo para o SAM, por exemplo cpu ou cuda.")
    parser.add_argument("--backend", choices=["local", "modal"], default="local",
                        help="Onde executar a edição por texto; o desfoque permanece local.")
    args = parser.parse_args()
    build_app(args.device, backend=args.backend).launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == "__main__":
    main()
