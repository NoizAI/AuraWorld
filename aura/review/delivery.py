"""Check image delivery against a conservative estimate of billed input tokens.

A shortfall signals a technical failure. Without transport usage, delivery is unknown.
"""
from __future__ import annotations


# Use a fraction of the estimated token cost after transport downscaling.
PIXELS_PER_TOKEN = 750
SHARE = 0.75
MAX_SIDE = 1568
BYTES_PER_TOKEN = 8          # text tokens are never denser than this in practice


def _image_pixels(images, max_side):
    from PIL import Image
    total = 0
    for path in images:
        with Image.open(path) as image:
            width, height = image.size
        scale = min(1.0, max_side / max(width, height))
        total += round(width * scale) * round(height * scale)
    return total


def image_tokens(images, *, max_side=MAX_SIDE, share=SHARE) -> int:
    """Estimate a lower bound on input tokens after transport downscaling."""
    return int(_image_pixels(images, max_side) / PIXELS_PER_TOKEN * share)


def rgba_bytes(images, *, max_side=MAX_SIDE) -> int:
    """Estimate the RGBA byte cost after downscaling to the transport's maximum side."""
    return _image_pixels(images, max_side) * 4


def floor(system: str, prompt: str, schema_bytes: int, images) -> int:
    """Input tokens any real delivery of this request must exceed."""
    text = len(system.encode()) + len(prompt.encode()) + schema_bytes
    return image_tokens(images) + text // BYTES_PER_TOKEN


def reported_input_tokens(receipt: dict):
    """The input tokens the transport reported, cached parts included. None when unreported."""
    usage = receipt.get("usage")
    if not isinstance(usage, dict):
        return None
    keys = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
            "prompt_tokens", "input_tokens_details")
    total, seen = 0, False
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int):
            total += value
            seen = True
        elif isinstance(value, dict) and isinstance(value.get("cached_tokens"), int):
            total += value["cached_tokens"]
            seen = True
    return total if seen else None


def check(receipt: dict, *, system: str, prompt: str, schema: dict, images) -> dict:
    """Compare what the transport billed with the floor this request demands.

    Returns `{"status", "floor_tokens", "input_tokens", "images"}` where the status is
    `delivered`, `no_images` (the call carried none of them) or `unknown` (no usage).
    """
    import json
    bound = floor(system, prompt, len(json.dumps(schema, separators=(",", ":")).encode()), images)
    reported = reported_input_tokens(receipt)
    record = {"floor_tokens": bound, "input_tokens": reported, "images": len(images),
              "note": "Lower bound from the images and text actually sent; a loose bound that only "
                      "catches a call carrying no images."}
    if reported is None:
        record["status"] = "unknown"
        record["reason"] = "the transport reported no token usage, so delivery cannot be checked"
    elif reported < bound:
        record["status"] = "no_images"
        record["reason"] = (f"the reviewer was billed for {reported} input tokens against a lower bound of "
                            f"{bound} for {len(images)} image(s): the images were not delivered")
    else:
        record["status"] = "delivered"
    return record
