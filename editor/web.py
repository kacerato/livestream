"""Interactive, local interface for the same SAM / LiveEdit pipeline as the CLI."""

import argparse
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageOps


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
    skin_points: list = field(default_factory=list)
    edit_masks: Path | None = None
    skin_masks: Path | None = None
    preview: Path | None = None
    photo: Path | None = None
    photo_source: Path | None = None
    photo_points: list = field(default_factory=list)
    target_points: list = field(default_factory=list)
    transfer_result: Path | None = None

    def discard_transfer(self):
        if self.transfer_result:
            self.transfer_result.unlink(missing_ok=True)
            self.transfer_result = None

    def discard_result(self):
        self.discard_transfer()
        if self.result is not None:
            self.result.unlink(missing_ok=True)
        self.result = None

    def invalidate_masks(self, skin=None):
        self.discard_result()
        if self.preview is not None:
            self.preview.unlink(missing_ok=True)
        self.preview = None
        if self.masks is not None and self.masks != self.edit_masks:
            shutil.rmtree(self.masks, ignore_errors=True)
        self.masks = None
        if skin is not True and self.edit_masks:
            shutil.rmtree(self.edit_masks, ignore_errors=True)
            self.edit_masks = None
        if skin is not False and self.skin_masks:
            shutil.rmtree(self.skin_masks, ignore_errors=True)
            self.skin_masks = None

    @property
    def transfer_masks(self):
        if self.preview is None:
            return None
        return self.skin_masks or self.masks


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


def checked_point(image_path, position):
    if not isinstance(position, (tuple, list)) or len(position) != 2:
        raise ValueError("Clique dentro do primeiro quadro.")
    x, y = map(int, position)
    with Image.open(image_path) as image:
        if not 0 <= x < image.width or not 0 <= y < image.height:
            raise ValueError("O ponto está fora do quadro.")
    return x, y


def add_point(session, position, include, skin=False):
    x, y = checked_point(session.frame, position)
    session.invalidate_masks(skin)
    points = session.skin_points if skin else session.points
    points.append((x, y, int(include)))


def marked_frame(session):
    if session.frame is None:
        return None
    with Image.open(session.frame) as original:
        image = original.convert("RGB")
    draw = ImageDraw.Draw(image)
    radius = max(4, round(min(image.size) * 0.013))
    stroke = max(1, radius // 4)
    marks = [(p, "#087349") for p in session.points] + [(p, "#1269c6") for p in session.skin_points]
    for (x, y, include), color in marks:
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline="white", width=stroke)
        half = max(2, radius // 2)
        draw.line((x-half, y, x+half, y), fill="white", width=stroke)
        if include:
            draw.line((x, y-half, x, y+half), fill="white", width=stroke)
    return image


def generate_preview(session, device):
    from editor.pipeline import generate_masks

    groups = [(session.points, "edit_masks", "região a editar"),
              (session.skin_points, "skin_masks", "pele a proteger")]
    if not any(points for points, _, _ in groups):
        raise ValueError("Marque pelo menos um ponto de inclusão.")
    session.discard_result()
    count = None
    for points, attribute, label in groups:
        if not points:
            continue
        if not any(p[2] for p in points):
            raise ValueError(f"Marque pelo menos um ponto de inclusão na {label}.")
        directory = getattr(session, attribute)
        if directory is None:
            directory = session.directory / f"{attribute}-{uuid4().hex}"
            try:
                count = generate_masks(session.source, directory, list(points), device=device)
            except Exception:
                shutil.rmtree(directory, ignore_errors=True)
                raise
            setattr(session, attribute, directory)
        if count is None:
            count = len(list(directory.glob("*.png")))
        with Image.open(directory / "000000.png") as first:
            if first.getbbox() is None:
                raise ValueError(f"O SAM não encontrou a {label}. Ajuste as marcações e tente novamente.")

    if session.masks and session.masks != session.edit_masks:
        shutil.rmtree(session.masks, ignore_errors=True)
    session.masks = session.edit_masks
    if session.edit_masks and session.skin_masks:
        from editor.protect import subtract_protection
        session.masks = subtract_protection(session.source, session.edit_masks, session.skin_masks,
                                            session.directory / f"edicao-protegida-{uuid4().hex}")

    with Image.open(session.frame) as original:
        preview = original.convert("RGB")
    for directory, color in [(session.masks, "#55ed81"), (session.skin_masks, "#4a91ff")]:
        if directory:
            with Image.open(directory / "000000.png") as matte:
                if matte.size != preview.size:
                    raise ValueError("A máscara tem dimensões diferentes das do vídeo.")
                tint = Image.blend(preview, Image.new("RGB", preview.size, color), 0.5)
                preview = Image.composite(tint, preview, matte.convert("L"))
    session.preview = session.directory / "previa.png"
    preview.save(session.preview)
    return preview, count


def change_photo(session, path):
    session.discard_transfer()
    session.photo_points.clear()
    session.target_points.clear()
    if session.photo:
        session.photo.unlink(missing_ok=True)
    session.photo = session.photo_source = None
    if path and session.directory:
        with Image.open(path) as raw:
            oriented = ImageOps.exif_transpose(raw)
            photo = session.directory / "referencia.png"
            oriented.convert("RGBA").save(photo, "PNG")
        session.photo, session.photo_source = photo, Path(path).resolve()


def add_anchor(session, position, on_photo):
    if not session.photo:
        raise ValueError("Carregue a foto de referência.")
    points = session.photo_points if on_photo else session.target_points
    if len(points) == 4:
        raise ValueError("Os quatro cantos desta imagem já foram marcados. Use Limpar correspondências para refazer.")
    point = checked_point(session.photo if on_photo else session.frame, position)
    if point in points:
        raise ValueError("Escolha outro canto; este ponto já está marcado.")
    session.discard_transfer()
    points.append(point)


def anchor_image(path, points):
    if not path:
        return None
    with Image.open(path) as original:
        image = original.convert("RGB")
    if not points:
        return image
    draw = ImageDraw.Draw(image)
    radius = max(8, round(min(image.size) * 0.018))
    if len(points) > 1:
        line = points + [points[0]] if len(points) == 4 else points
        draw.line(line, fill="#ffee7a", width=max(2, radius // 3))
    for index, (x, y) in enumerate(points, start=1):
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill="#3c3009", outline="#ffee7a", width=2)
        draw.text((x, y), str(index), fill="white", anchor="mm", font_size=max(11, radius))
    return image


def transfer_mark(session, photo_path, use_edited=False):
    from editor.reference_skin import transfer_reference_skin

    if not photo_path or not session.photo or Path(photo_path).resolve() != session.photo_source:
        raise ValueError("Carregue a foto de referência e marque os quatro cantos correspondentes.")
    if session.transfer_masks is None:
        raise ValueError("Gere e confira a seleção SAM da pele visível no vídeo.")
    if len(session.photo_points) != 4 or len(session.target_points) != 4:
        raise ValueError("Marque quatro cantos na foto e os quatro correspondentes no primeiro quadro.")
    if use_edited and (not session.result or not session.result.is_file()):
        raise ValueError("Para usar o vídeo editado como base, gere o desfoque ou a edição LiveEdit antes.")
    session.discard_transfer()
    output = session.directory / f"marca-{uuid4().hex}.mp4"
    transfer_reference_skin(session.source, session.photo, session.photo_points, session.target_points,
                            session.transfer_masks, output, base=session.result if use_edited else None)
    session.transfer_result = output
    return str(output)


def validate_modal_output(source, output):
    from editor.compose import video_info

    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("A Modal terminou sem retornar o vídeo editado.")
    generated, original = video_info(output), video_info(source)
    if (generated.width, generated.height, generated.frames, generated.fps) != (
            original.width, original.height, original.frames, original.fps):
        raise ValueError("O vídeo devolvido pela Modal não corresponde à resolução ou à cadência do original.")


def edit_on_modal(source, masks, instruction, output):
    executable = ROOT / ".venv-modal" / "bin" / "modal"
    if not executable.is_file():
        raise RuntimeError("Instale a CLI Modal no ambiente .venv-modal para usar a GPU remota.")
    if output.exists():
        raise ValueError("O arquivo de saída da Modal deve ser novo.")
    command = [
        str(executable), "run", "scripts/modal_edit.py::main", "--video", str(source.resolve()),
        "--masks", str(masks.resolve()), "--instruction", instruction, "--output", str(output.resolve()),
    ]
    # Inherit the operator's Modal profile and credential bindings. Keep
    # CLI logs on the host instead of exposing them through a browser error.
    job = subprocess.run(command, cwd=ROOT, check=False)
    if job.returncode:
        raise RuntimeError(f"A execução na Modal falhou (código {job.returncode}). "
                           "Confira o acesso à Modal e o log no terminal do editor.")


def render_video(session, instruction, blur, backend="local", modal_renderer=None):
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
            renderer = modal_renderer or edit_on_modal
            try:
                renderer(session.source, session.masks, instruction.strip(), output)
                validate_modal_output(session.source, output)
            except Exception:
                output.unlink(missing_ok=True)
                raise
        elif backend == "local":
            edit_with_masks(session.source, session.masks, instruction.strip(), output)
        else:
            raise ValueError("Selecione o backend local ou modal.")
    session.result = output
    return str(output)


def build_app(device="cpu", backend="local", modal_renderer=None):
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
        upload = gr.File(elem_id="source-video", label="Vídeo de origem", type="filepath", file_types=[".mp4", ".mov", ".webm", ".mkv", ".avi"])
        status = gr.Textbox(label="Estado do editor", interactive=False, value="Carregue um vídeo para começar.")
        with gr.Row():
            with gr.Column():
                frame = gr.Image(elem_id="selection-frame", label="Primeiro quadro · clique para marcar", type="pil", format="png",
                                 interactive=False, height=360, show_download_button=False)
                region = gr.Radio(["Região a editar", "Pele a proteger"], value="Região a editar",
                                  label="Grupo de marcações",
                                  info="Marque a roupa no primeiro grupo e, se desejar, a pele a preservar no segundo.")
                mode = gr.Radio(["Incluir", "Excluir"], value="Incluir", label="Tipo de ponto")
                with gr.Row():
                    clear = gr.Button("Limpar marcações")
                    generate = gr.Button("Gerar máscara SAM", variant="primary", interactive=False)
            with gr.Column():
                mask = gr.Image(label="Máscara · edição em verde, pele protegida em azul", format="png", interactive=False, height=360)
                instruction = gr.Textbox(label="Instrução para o LiveEdit", placeholder="Ex.: mude a jaqueta para azul.")
                edit_label = "Editar com LiveEdit · GPU"
                if backend == "modal":
                    gr.Markdown("Ao clicar em **Editar na Modal**, o editor envia o vídeo, as máscaras "
                                "e a instrução à sua conta Modal para processamento na GPU. A foto de referência "
                                "fica fora dessa chamada.")
                    edit_label = "Editar na Modal · GPU"
                edit = gr.Button(edit_label, variant="primary", interactive=False)
                blur = gr.Button("Desfocar seleção · CPU", interactive=False)
        result = gr.Video(label="Vídeo editado", interactive=False)
        with gr.Accordion("Transferir marca ou textura de uma foto · CPU", open=False):
            gr.Markdown("Selecione a pele visível com o SAM. Se houver uma máscara azul, ela delimita "
                        "a transferência; com apenas a máscara verde, use-a para selecionar a pele. "
                        "A foto fica no servidor deste editor. Se você abriu a interface hospedada na Modal, "
                        "é o servidor da interface que recebe a foto. A transferência usa CPU.")
            photo_upload = gr.File(elem_id="reference-file", label="Foto de referência", file_types=[".jpg", ".jpeg", ".png", ".webp"], type="filepath")
            gr.Markdown("Clique nos quatro cantos da região da foto, percorrendo o contorno em ordem. "
                        "Marque os cantos correspondentes na mesma ordem no primeiro quadro.")
            with gr.Row():
                photo_frame = gr.Image(elem_id="photo-anchors", label="Cantos na foto", format="png", interactive=False, height=300)
                target_frame = gr.Image(elem_id="video-anchors", label="Cantos no vídeo", format="png", interactive=False, height=300)
            reset_anchors = gr.Button("Limpar correspondências")
            base = gr.Radio(["Vídeo original", "Último vídeo editado"], label="Aplicar a marca sobre", value="Vídeo original")
            transfer = gr.Button("Transferir marca · CPU", interactive=False)
            transferred = gr.Video(elem_id="transfer-output", label="Vídeo com a marca da foto", interactive=False)

        def refresh(s, message):
            ready = s.masks is not None and s.preview is not None
            any_positive = any(p[2] for p in [*s.points, *s.skin_points])
            transfer_ready = s.transfer_masks and len(s.photo_points) == len(s.target_points) == 4
            return {session: s, frame: marked_frame(s), mask: str(s.preview) if s.preview else None,
                    result: gr.skip() if s.result else None, status: message,
                    generate: gr.update(interactive=any_positive),
                    edit: gr.update(interactive=ready), blur: gr.update(interactive=ready),
                    photo_frame: anchor_image(s.photo, s.photo_points),
                    target_frame: anchor_image(s.frame, s.target_points) if s.photo else None,
                    transfer: gr.update(interactive=bool(transfer_ready)),
                    transferred: gr.skip() if s.transfer_result else None}

        def changing_source(path, intent):
            intent["revision"] += 1
            intent["path"] = path
            disabled = gr.update(interactive=False)
            message = "Preparando vídeo…" if path else "Carregue um vídeo para começar."
            return {upload_state: intent, frame: None, mask: None, result: None, status: message,
                    generate: disabled, edit: disabled, blur: disabled, photo_frame: None,
                    target_frame: None, transfer: disabled, transferred: None}

        def source_changed(path, s, intent, reference_path):
            revision = intent["revision"]
            if path != intent["path"]:
                return gr.skip()
            try:
                new = load_source(path, s)
                new.revision = revision
                if reference_path:
                    try:
                        change_photo(new, reference_path)
                    except (OSError, ValueError):
                        pass  # Replacing a video still works if the previous photo cannot be read.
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

        def mark(path, s, choice, target, intent, evt: gr.SelectData):
            if not current(path, s, intent):
                return gr.skip()
            try:
                check_source(s, path)
                skin = target == "Pele a proteger"
                add_point(s, evt.index, choice == "Incluir", skin)
                total = len(s.skin_points) if skin else len(s.points)
                return refresh(s, f"Pontos marcados: {total} · {target}. Gere a máscara para conferir a seleção.")
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc

        def clear_points(path, s, target, intent):
            if not current(path, s, intent):
                return gr.skip()
            if not path and not s.source:
                return refresh(s, "Carregue um vídeo para começar.")
            try:
                check_source(s, path)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            skin = target == "Pele a proteger"
            (s.skin_points if skin else s.points).clear()
            s.invalidate_masks(skin)
            return refresh(s, f"Marcações removidas do grupo {target}.")

        def segment(path, s, intent):
            if not current(path, s, intent):
                return gr.skip()
            try:
                check_source(s, path)
                _, count = generate_preview(s, device)
                if not current(path, s, intent):
                    return gr.skip()
                return refresh(s, f"Máscara gerada em {count} quadro(s). Confira as regiões antes de editar.")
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
                output = render_video(s, text, use_blur, backend=backend, modal_renderer=modal_renderer)
                message = "Edição concluída. Reproduza ou baixe o vídeo."
            except Exception as exc:
                output, message = None, f"Edição indisponível. {exc}"
            return (output, message, None) if current(path, s, intent) else gr.skip()

        def defocus(path, s, intent):
            return apply(path, s, intent, "", True)

        def photo_changed(path, reference_path, s, intent):
            if not current(path, s, intent):
                return gr.skip()
            try:
                change_photo(s, reference_path)
                message = "Marque os cantos correspondentes na foto e no vídeo."
                if not s.frame:
                    message = "Carregue o vídeo para começar."
                elif not reference_path:
                    message = "Foto de referência removida."
                return refresh(s, message)
            except (ValueError, OSError) as exc:
                return refresh(s, f"Falha ao ler a foto de referência. {exc}")

        def anchor(path, reference_path, s, intent, position, on_photo):
            if not current(path, s, intent):
                return gr.skip()
            if not reference_path or Path(reference_path).resolve() != s.photo_source:
                raise gr.Error("Aguarde a exibição da foto de referência.")
            try:
                add_anchor(s, position, on_photo)
                return refresh(s, f"Cantos marcados · foto {len(s.photo_points)}/4 · vídeo {len(s.target_points)}/4.")
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc

        def anchor_photo(path, reference_path, s, intent, evt: gr.SelectData):
            return anchor(path, reference_path, s, intent, evt.index, True)

        def anchor_target(path, reference_path, s, intent, evt: gr.SelectData):
            return anchor(path, reference_path, s, intent, evt.index, False)

        def reset_points(path, s, intent):
            if not current(path, s, intent):
                return gr.skip()
            s.discard_transfer()
            s.photo_points.clear()
            s.target_points.clear()
            return refresh(s, "Correspondências removidas. Marque os quatro cantos nas duas imagens.")

        def apply_mark(path, reference_path, s, intent, base_choice):
            if not current(path, s, intent):
                return gr.skip()
            try:
                output = transfer_mark(s, reference_path, base_choice == "Último vídeo editado")
                message = "Transferência concluída. Confira o vídeo com a marca."
            except Exception as exc:
                output, message = None, f"Transferência indisponível. {exc}"
            return (output, message) if current(path, s, intent) else gr.skip()

        def invalidate_base(path, s, intent):
            if not current(path, s, intent):
                return gr.skip()
            s.discard_transfer()
            return None

        # Serialize model calls and point edits. Upload changes clear the old
        # result immediately, and long-running jobs recheck their source revision.
        group = dict(concurrency_id="editor", concurrency_limit=1, trigger_mode="multiple")
        outputs = [session, frame, mask, result, status, generate, edit, blur,
                   photo_frame, target_frame, transfer, transferred]
        new_source = upload.change(changing_source, [upload, upload_state], [upload_state, *outputs[1:]],
                                   queue=False, trigger_mode="multiple")
        new_source.then(source_changed, [upload, session, upload_state, photo_upload], outputs, **group)
        frame.select(mark, [upload, session, mode, region, upload_state], outputs, **group)
        clear.click(clear_points, [upload, session, region, upload_state], outputs, **group)
        generate.click(segment, [upload, session, upload_state], outputs, **group)
        edit.click(apply, [upload, session, upload_state, instruction], [result, status, transferred], **group)
        blur.click(defocus, [upload, session, upload_state], [result, status, transferred], **group)
        def change_instruction(s):
            s.discard_result()
            return None, None
        instruction.input(change_instruction, session, [result, transferred], **group)
        photo_inputs = [upload, photo_upload, session, upload_state]
        photo_upload.change(photo_changed, photo_inputs, outputs, **group)
        photo_frame.select(anchor_photo, photo_inputs, outputs, **group)
        target_frame.select(anchor_target, photo_inputs, outputs, **group)
        reset_anchors.click(reset_points, [upload, session, upload_state], outputs, **group)
        base.input(invalidate_base, [upload, session, upload_state], transferred, **group)
        transfer.click(apply_mark, [*photo_inputs, base], [transferred, status], **group)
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
