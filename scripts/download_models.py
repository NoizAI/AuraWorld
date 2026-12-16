"""Download the H3 files AuraWorld uses and optionally one pretrained LoRA."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from aura.core import read
from aura.core.paths import asset_path, repo_root
from aura.providers import load


def download_group(group, directory):
    """Fetch only missing files. Leave partial or custom weights for the user to inspect."""
    files = {item["filename"]: item["size_bytes"] for item in group["files"]}
    missing = [name for name in files if not (directory / name).is_file()]
    if missing:
        snapshot_download(group["repo_id"], revision=group["revision"],
                          allow_patterns=missing, local_dir=directory)
    for name, size in files.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != size:
            raise SystemExit(f"Missing or incomplete file: {path}. Move any partial file aside and rerun.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    worlds = sorted(p.stem for p in (repo_root() / "assets/proxies").glob("*.mp4"))
    parser.add_argument("--lora", choices=worlds, help="Also download the adapter for this world")
    args = parser.parse_args()

    video = load(require_models=False)["video"]
    manifest = read(asset_path("configs", "h3-lock.json"))
    for key in ("model_dir", "processor"):
        download_group(manifest[key], Path(video[key]))

    if args.lora:
        hf_hub_download("NoizAI/AuraWorld", f"{args.lora}.safetensors", local_dir=repo_root() / "models/lora")


if __name__ == "__main__":
    main()
