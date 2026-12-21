import argparse
from pathlib import Path

from .pipeline import generate_masks, edit_with_masks, blur_with_masks, verify_source_if_recorded


def main():
    parser = argparse.ArgumentParser(description="Edição de vídeo com LiveEdit e seleção por SAM 2.")
    commands = parser.add_subparsers(dest="command", required=True)
    mask = commands.add_parser("mask", help="Propagar a seleção do primeiro quadro")
    mask.add_argument("video", type=Path)
    mask.add_argument("masks", type=Path)
    mask.add_argument("--point", nargs=3, type=int, action="append", default=[], metavar=("X", "Y", "LABEL"))
    mask.add_argument("--box", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    mask.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    protect = commands.add_parser("protect", help="Subtrair a seleção de pele ou de outra área protegida")
    protect.add_argument("video", type=Path)
    protect.add_argument("edit_masks", type=Path)
    protect.add_argument("protected_masks", type=Path)
    protect.add_argument("output_masks", type=Path)
    for name, help_text in [("edit", "Aplicar instrução com LiveEdit na GPU"),
                            ("blur", "Desfocar só a seleção na CPU"),
                            ("compose", "Compor um vídeo editado já existente usando máscaras PNG")]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("video", type=Path)
        if name == "compose":
            sub.add_argument("candidate", type=Path)
        sub.add_argument("masks", type=Path)
        sub.add_argument("output", type=Path)
        if name == "edit":
            sub.add_argument("--instruction", required=True)
    commands.add_parser("doctor", help="Verificar ambiente de inferência LiveEdit")
    args = parser.parse_args()
    try:
        if args.command == "mask":
            print(f"{generate_masks(args.video, args.masks, args.point, args.box, args.device)} máscaras em {args.masks}")
        elif args.command == "protect":
            from .protect import subtract_protection
            print(subtract_protection(args.video, args.edit_masks, args.protected_masks, args.output_masks))
        elif args.command == "edit":
            print(edit_with_masks(args.video, args.masks, args.instruction, args.output))
        elif args.command == "blur":
            print(blur_with_masks(args.video, args.masks, args.output))
        elif args.command == "compose":
            from .compose import compose_video
            verify_source_if_recorded(args.video, args.masks)
            compose_video(args.video, args.candidate, args.masks, args.output)
            print(args.output)
        else:
            from .liveedit import preflight_liveedit
            preflight_liveedit()
            print("Pré-requisitos do LiveEdit disponíveis.")
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"Erro: {exc}\n")


if __name__ == "__main__":
    main()
