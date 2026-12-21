"""Subprocess entry point in the isolated SAM environment."""
import json
from pathlib import Path
import sys

from .segment import segment_video


def main():
    request = json.load(sys.stdin)
    segment_video(Path(request["source"]), Path(request["mask_dir"]), request["points"],
                  box=request["box"], device=request["device"])


if __name__ == "__main__":
    main()
