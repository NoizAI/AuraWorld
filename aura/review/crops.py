"""Create aligned reference crops and enlarged details for visual review."""
from __future__ import annotations

from ..core import require

SCALE = 3


def scoped_target(candidate, target, scope, folder):
    """Match a cropped candidate with the same normalized region of its target render."""
    import math
    from PIL import Image
    from ..core import artifact

    box, size = scope.get("box"), scope.get("source_size")
    require(scope.get("kind") == "crop" and isinstance(size, (list, tuple)) and len(size) == 2
            and all(type(v) is int and v > 0 for v in size), "Crop scope needs the source image size")
    require(isinstance(box, (list, tuple)) and len(box) == 4 and all(type(v) is int for v in box)
            and 0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1],
            "Crop scope is outside its source image")
    with Image.open(candidate) as image:
        require(image.size == (box[2] - box[0], box[3] - box[1]), "Candidate size does not match crop scope")
    with Image.open(target) as image:
        target_size = image.size
        normalized = [v / size[i % 2] for i, v in enumerate(box)]
        mapped = [(math.floor if i < 2 else math.ceil)(v * target_size[i % 2])
                  for i, v in enumerate(normalized)]
        path = folder / "target-crop.png"
        image.convert("RGB").crop(tuple(mapped)).save(path)
    return path, {**scope, "source_target": artifact(target), "target_size": list(target_size),
                  "target_box": mapped, "normalized_box": normalized}


def crop_box(entry, size=None, *, margin=0.6):
    """Expand the proxy bounds to allow camera drift and clip to the supplied frame size."""
    bbox = entry.get("bbox")
    require(bbox is not None, f"Structure {entry['structure']!r} has no projection box; detail crops "
                              "need visibility v2")
    u0, v0, u1, v1 = bbox
    width, height = max(u1 - u0, 1), max(v1 - v0, 1)
    box = [int(round(u0 - margin * width)), int(round(v0 - margin * height)),
           int(round(u1 + margin * width)), int(round(v1 + margin * height))]
    if size:
        box = [max(0, box[0]), max(0, box[1]), min(size[0], box[2]), min(size[1], box[3])]
    require(box[2] > box[0] and box[3] > box[1], f"Structure {entry['structure']!r} has an empty crop box")
    return box


def render_one(picks, images, folder, *, prefix="detail", scale=SCALE, label="proxy"):
    """Write one labeled enlargement per selected structure and frame."""
    from PIL import Image, ImageDraw

    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for structure_id, frame, box in picks:
        require(frame in images, f"Crop frame {frame} has no image")
        crop = images[frame].crop(tuple(box))
        enlarged = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
        sheet = Image.new("RGB", (enlarged.width, enlarged.height + 26), "white")
        sheet.paste(enlarged, (0, 26))
        ImageDraw.Draw(sheet).text((4, 8), f"{label} frame {frame} - {structure_id}", fill="black")
        path = folder / f"{prefix}-{structure_id}-{frame:04d}.png"
        sheet.save(path)
        paths.append(path)
    return paths
