"""Fetch the exact artifacts referenced by vendored LiveEdit's single-GPU v2v pipeline."""

import hashlib
import json
from pathlib import Path
import sys

from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer


WAN = "Wan-AI/Wan2.1-T2V-1.3B"
EDIT = "cp-cp/LiveEdit"
BASE_FILES = {
    "config.json",
    "diffusion_pytorch_model.safetensors",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "Wan2.1_VAE.pth",
}
CHECKPOINT = "ar-forcing_002000.pt"


def resolve_manifest():
    api = HfApi(endpoint="https://huggingface.co")
    manifest = {}
    for repo in (WAN, EDIT):
        info = api.model_info(repo, files_metadata=True)
        files = {}
        for item in info.siblings:
            name = item.rfilename
            if repo == WAN:
                if name not in BASE_FILES and not name.startswith("google/umt5-xxl/"):
                    continue
            elif name != CHECKPOINT:
                continue
            if item.size is None or (not item.lfs and not item.blob_id):
                raise ValueError(f"Metadados de verificação incompletos para {repo}/{name}.")
            files[name] = {"size": item.size, "lfs_sha256": item.lfs.sha256 if item.lfs else None,
                           "blob_id": item.blob_id}
        required = BASE_FILES if repo == WAN else {CHECKPOINT}
        if not required <= files.keys() or (repo == WAN and not any(k.startswith("google/umt5-xxl/") for k in files)):
            raise ValueError(f"A revisão {info.sha} de {repo} não fornece todos os pesos/tokenizer esperados.")
        manifest[repo] = {"revision": info.sha, "files": files}
    return manifest


def matches(path, meta):
    if not path.is_file() or path.stat().st_size != meta["size"]:
        return False
    # LFS OIDs cover raw bytes. Git blob IDs include the object header.
    if meta["lfs_sha256"]:
        checksum = hashlib.sha256()
        expected = meta["lfs_sha256"]
    else:
        checksum = hashlib.sha1(f"blob {meta['size']}\0".encode())
        expected = meta["blob_id"]
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest() == expected


def main():
    upstream, runtime = map(Path, sys.argv[1:])
    manifest_file = runtime / "revisions.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
    else:
        manifest = resolve_manifest()
        pending = manifest_file.with_suffix(".tmp")
        pending.write_text(json.dumps(manifest, indent=2) + "\n")
        pending.replace(manifest_file)
    base = upstream / "wan_models/Wan2.1-T2V-1.3B"
    for repo, dest in ((WAN, base), (EDIT, upstream / "checkpoints/liveedit")):
        revision = manifest[repo]["revision"]
        for name, meta in manifest[repo]["files"].items():
            path = dest / name
            if matches(path, meta):
                continue
            hf_hub_download(repo_id=repo, filename=name, revision=revision, local_dir=dest,
                            force_download=path.exists(), endpoint="https://huggingface.co")
            if not matches(path, meta):
                raise ValueError(f"Falha na verificação do artefato oficial {repo}/{name}@{revision}.")
        print(f"Pesos verificados: {repo}@{revision}")
    tokenizer = AutoTokenizer.from_pretrained(base / "google/umt5-xxl", local_files_only=True)
    if not tokenizer("vídeo", add_special_tokens=False)["input_ids"]:
        raise ValueError("O tokenizer Wan não conseguiu codificar a entrada de teste.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"LiveEdit: falha ao preparar os pesos: {error}") from error
