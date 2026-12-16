"""Merge one AuraWorld LoRA into the MiniMax-H3 Ref2VA BF16 transformer on CPU."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open


def targets(base, adapter):
    """Check every adapter tensor before creating a large output file."""
    remaining = set(adapter.keys())
    layers = {}
    for key in base.keys():
        if not key.startswith("blocks.") or not key.endswith(".weight"):
            continue
        prefix = "lora_unet_" + key.removesuffix(".weight").replace(".", "_")
        down, up, alpha = (prefix + suffix for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha"))
        if down not in remaining:
            continue
        if up not in remaining or alpha not in remaining:
            raise ValueError(f"Incomplete LoRA for {key}")
        rank, inputs = adapter.get_slice(down).get_shape()
        outputs, width = adapter.get_slice(up).get_shape()
        if not rank or rank != width or [outputs, inputs] != base.get_slice(key).get_shape():
            raise ValueError(f"Incompatible LoRA dimensions for {key}")
        value = adapter.get_tensor(alpha)
        if value.numel() != 1 or not math.isfinite(value.item()):
            raise ValueError(f"Invalid LoRA alpha for {key}")
        layers[key] = (down, up, value.item() / rank)
        remaining.difference_update((down, up, alpha))
    if remaining or not layers:
        raise ValueError(f"Expected an AuraWorld LoRA for H3 Ref2VA. Unmatched keys: {sorted(remaining)[:3]}")
    return layers


@torch.inference_mode()
def merge(base_path, lora_path, output):
    if output.exists():
        raise FileExistsError(output)
    with (
        safe_open(str(base_path), framework="pt", device="cpu") as base,
        safe_open(str(lora_path), framework="pt", device="cpu") as adapter,
    ):
        layers = targets(base, adapter)
        # Reuse the validated header, including H3 metadata, and stream in file order.
        with base_path.open("rb") as source:
            size = source.read(8)
            header = source.read(int.from_bytes(size, "little"))
        layout = json.loads(header)
        if any(layout[key]["dtype"] != "BF16" for key in layers):
            raise ValueError("Expected BF16 transformer weights")
        keys = sorted(base.keys(), key=lambda key: layout[key]["data_offsets"][0])
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as folder:
            temp = Path(folder) / "merged.safetensors"
            with temp.open("wb") as dest:
                dest.write(size + header)
                for key in keys:
                    weight = base.get_tensor(key)
                    if key in layers:
                        down, up, scale = layers[key]
                        delta = adapter.get_tensor(up).float() @ adapter.get_tensor(down).float()
                        weight = (weight.float() + delta * scale).to(weight.dtype)
                        del delta
                        if not torch.isfinite(weight).all():
                            raise ValueError(f"Non-finite merged weights for {key}")
                    weight.reshape(-1).view(torch.uint8).numpy().tofile(dest)
            if temp.stat().st_size != base_path.stat().st_size:
                raise ValueError("Merged file size differs from the base checkpoint")
            os.link(temp, output)
    print(f"Merged {len(layers)} layers into {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="minimax_h3_ref2va_bf16.safetensors")
    parser.add_argument("lora", type=Path, help="One world adapter (.safetensors)")
    parser.add_argument("output", type=Path, help="New merged .safetensors file")
    args = parser.parse_args()
    merge(args.base, args.lora, args.output)
