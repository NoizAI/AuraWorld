"""Render one of the bundled eight-second proxy clips with MiniMax-H3."""

import argparse
import tempfile
from pathlib import Path

import av

from aura.providers import h3, load
from aura.proxy.media import inspect_video

ROOT = Path(__file__).resolve().parents[1]
PROXIES = ROOT / "assets/proxies"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", choices=sorted(p.stem for p in PROXIES.glob("*.mp4")))
    parser.add_argument("--merged", action="store_true", help="Use models/merged/<world>.safetensors directly")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="New output video path")
    args = parser.parse_args()

    from musubi_tuner import minimax_h3_generate_video as backend

    proxy = PROXIES / f"{args.world}.mp4"
    with av.open(str(proxy)) as video:
        stream = video.streams.video[0]
        size = [stream.width, stream.height]
    inspect_video(proxy, frames=192, fps=24, size=size)
    request = {"proxy": str(proxy), "size": size, "frames": 192, "fps": 24, "prompt": "", "seed": args.seed}
    models = ROOT / "models"
    config = load(require_models=False)["video"]
    adapter = {"path": str(models / "lora" / f"{args.world}.safetensors"), "multiplier": 1.0}
    identity = {"lora": None if args.merged else adapter}
    suffix = "-merged" if args.merged else ""
    output = args.output or ROOT / "output/examples" / f"{args.world}{suffix}.mp4"
    if output.exists():
        parser.error(f"{output} already exists. Choose a new path with --output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        argv, _ = h3.build_arguments(request, config, identity, Path(folder), output)
        options = backend.setup_parser().parse_args(argv)
        if args.merged:
            options.dit = str(models / "merged" / f"{args.world}.safetensors")
        backend.run_generation(options)
    inspect_video(output, frames=192, fps=24, size=size)
    print(output)


if __name__ == "__main__":
    main()
