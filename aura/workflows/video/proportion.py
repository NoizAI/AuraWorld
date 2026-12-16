"""Compare the rebuilt subject's projected size with its measured concept image box.

Use the case's camera, pose and frame for the projection. Record both pixel
extents and their ratio so a reviewer can reproduce the comparison.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ...core import require

SCHEMA = "worldharness-subject-proportion-v1"

# Allow for measurement error at the edges of the photographed subject.
SIZE_TOLERANCE = 0.15
ASPECT_TOLERANCE = 0.02          # the concept image and the proxy frame must show the same camera

# Allow for displacement from the placeholder bounds. Reviewers also receive the whole image.
CROP_MARGIN = 0.5
CROP_SCALE_MAX = 3
CROP_MAX_SIDE = 1568             # the transport's downscale cap; enlarging past it buys nothing
AXES = (("height", 1), ("width", 0))    # (name, first index into a box [u0, v0, u1, v1])


def subject_ids(additions, root):
    """The subject root and every entity below it, in `additions` order."""
    require(isinstance(root, str) and root.strip(), "Select a named subject root")
    chosen = {root}
    while True:
        grown = chosen | {e["id"] for e in additions if e.get("parent") in chosen}
        if grown == chosen:
            break
        chosen = grown
    return [e["id"] for e in additions if e["id"] in chosen]


def image_size(path):
    """[width, height] of an image file."""
    from PIL import Image
    with Image.open(path) as image:
        return list(image.size)


def projected_box(world, case, entities, *, frame, frames, size):
    """Return the projected box [u0, v0, u1, v1] in pixels and the number of points behind the camera.

    Skip parts absent at the target frame. If any points are behind the camera,
    the projected extents are lower bounds.
    """
    from ...world.geometry import rotate, state_at
    require(isinstance(frame, int) and 0 <= frame < frames, f"Frame must be in [0, {frames})")
    require(entities, "The subject has no parts to project")
    require(isinstance(size, (list, tuple)) and len(size) == 2 and all(int(v) > 0 for v in size),
            "The projection needs a [width, height] frame size")
    state = state_at(world, case, frame / (frames - 1))
    camera = state["camera"]
    eye = np.asarray(camera["eye"], float)
    forward = np.asarray(camera["target"], float) - eye
    length = np.linalg.norm(forward)
    require(length > 1e-9, "The concept frame's camera has no view direction to project into")
    forward = forward / length
    up = np.asarray(camera.get("up", [0, 0, 1]), float)
    right = np.cross(forward, up)
    require(np.linalg.norm(right) > 1e-9, "The concept frame's camera has a degenerate up vector")
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    width, height = int(size[0]), int(size[1])
    tan_h = np.tan(np.radians(float(camera["horizontal_fov"]) / 2))
    tan_v = tan_h * height / width
    points, behind = [], 0
    for e in entities:
        pose = state["objects"].get(e["id"])
        if pose is None or not pose.get("exists", True):
            continue
        q = pose.get("quaternion", e.get("quaternion", [0, 0, 0, 1]))
        place = np.asarray(pose.get("position", e["position"]), float)
        world_points = rotate(q, e["vertices"]) + place
        delta = world_points - eye
        depth = delta @ forward
        visible = depth > 1e-9
        behind += int((~visible).sum())
        if not visible.any():
            continue
        delta, depth = delta[visible], depth[visible]
        u = (delta @ right) / (depth * tan_h) * 0.5 + 0.5
        v = 0.5 - (delta @ up) / (depth * tan_v) * 0.5
        points.append(np.stack([u * width, v * height], axis=1))
    require(points, "The subject is behind the camera at this frame; no extent can be projected")
    all_points = np.concatenate(points)
    box = [int(round(all_points[:, 0].min())), int(round(all_points[:, 1].min())),
           int(round(all_points[:, 0].max())), int(round(all_points[:, 1].max()))]
    return box, behind


def _concept_box(box, concept_size):
    """Validate the measured extent of the subject in the concept image (four whole pixels)."""
    require(isinstance(box, (list, tuple)) and len(box) == 4 and all(type(v) is int for v in box),
            f"concept_box must be four whole pixels [u0, v0, u1, v1], not {box!r}")
    u0, v0, u1, v1 = box
    width, height = concept_size
    require(0 <= u0 < u1 <= width and 0 <= v0 < v1 <= height,
            f"concept_box {list(box)} is outside the {width}x{height} concept image or empty")
    return list(box)


def check(world, case, subject_root, *, frame, frames, concept_box, concept_size, size,
          tolerance=SIZE_TOLERANCE):
    """Compare the rebuilt subject's projected extent with its extent in the concept image.

    Both extents are in the concept image's own pixels: the projection is made in the proxy's
    frame and scaled up by the ratio of the two frame sizes, so the two numbers in an issue are
    directly comparable and a reader can measure them again on the image.
    """
    require(isinstance(concept_size, (list, tuple)) and len(concept_size) == 2
            and all(int(v) > 0 for v in concept_size), "The concept image size must be [width, height]")
    concept_size = [int(v) for v in concept_size]
    size = [int(v) for v in size]
    measured = _concept_box(concept_box, concept_size)
    additions = case.get("additions") or []
    ids = set(subject_ids(additions, subject_root))
    require(ids, f"The revised case has no subject root {subject_root!r}")
    box, behind = projected_box(world, case, [e for e in additions if e["id"] in ids],
                                frame=frame, frames=frames, size=size)
    scale_u, scale_v = concept_size[0] / size[0], concept_size[1] / size[1]
    projected = [box[0] * scale_u, box[1] * scale_v, box[2] * scale_u, box[3] * scale_v]
    issues = []
    ratio_aspect = (concept_size[0] / concept_size[1]) / (size[0] / size[1])
    if abs(ratio_aspect - 1) > ASPECT_TOLERANCE:
        issues.append(f"aspect: the concept image is {concept_size[0]}x{concept_size[1]} but the projected frame "
                      f"is {size[0]}x{size[1]}; the same camera cannot fill both, so the extents are not "
                      "comparable (re-render the concept from the case's own proxy frame)")
    rows = {}
    for name, first in AXES:
        concept_extent = float(measured[first + 2] - measured[first])
        proxy_extent = float(projected[first + 2] - projected[first])
        ratio = proxy_extent / concept_extent
        rows[name] = {"concept_px": round(concept_extent, 1), "projected_px": round(proxy_extent, 1),
                      "ratio": round(ratio, 3)}
        if abs(ratio - 1.0) > tolerance:
            issues.append(f"{name}: concept {concept_extent:.1f} px, projected {proxy_extent:.1f} px, "
                          f"ratio {ratio:.3f} (accepted {1 - tolerance:.2f}-{1 + tolerance:.2f})")
    return {"schema": SCHEMA, "status": "MEASURED", "subject_root": subject_root, "frame": frame,
            "tolerance": tolerance, "concept_image": concept_size, "projected_frame": size,
            "concept_box": measured, "projected_box": [round(v, 1) for v in projected],
            "height": rows["height"], "width": rows["width"], "behind_camera": behind,
            "ok": not issues, "issues": issues,
            "note": "The concept fixes appearance and relative size at this one frame; motion and joint states "
                    "come from the case's own tracks, never from the image."}


def unmeasured(reason):
    """A record for a revision that cannot be measured against a concept, with the reason kept."""
    return {"schema": SCHEMA, "status": "UNMEASURED", "ok": None, "issues": [], "reason": reason,
            "tolerance": SIZE_TOLERANCE,
            "note": "The concept constrains the rebuilt subject's size only when the package records where the "
                    "subject sits in the concept image (subject.json `concept_box`, four whole pixels)."}


def concept_crop(world, case, subject_root, image, *, frame, frames, size, folder, prefix="concept"):
    """A crop of the concept image fitted to the subject's projection box, enlarged for review.

    The box is the *original* subject's projection at the concept's frame (the subject the concept
    replaced), expanded by `CROP_MARGIN` and clipped to the image: the concept drew its new subject
    in that place, so the crop holds the subject at full resolution instead of the whole scene at
    768 px. Returns {"path", "box", "scale", "caption"} or None when there is nothing to crop.
    """
    from ...review import crops
    additions = case.get("additions") or []
    ids = set(subject_ids(additions, subject_root))
    if not ids:
        return None
    box, _ = projected_box(world, case, [e for e in additions if e["id"] in ids],
                           frame=frame, frames=frames, size=size)
    concept_size = image_size(image)
    scale_u, scale_v = concept_size[0] / size[0], concept_size[1] / size[1]
    scaled = [int(round(box[0] * scale_u)), int(round(box[1] * scale_v)),
              int(round(box[2] * scale_u)), int(round(box[3] * scale_v))]
    box = crops.crop_box({"structure": "subject", "bbox": scaled}, concept_size, margin=CROP_MARGIN)
    pick = ("subject", frame, box)
    width, height = box[2] - box[0], box[3] - box[1]
    if width < 2 or height < 2:
        return None
    scale = max(1, min(CROP_SCALE_MAX, int(CROP_MAX_SIDE // max(width, height)) or 1))
    from PIL import Image
    with Image.open(image) as picture:
        paths = crops.render_one([pick], {frame: picture.convert("RGB")}, Path(folder),
                                 prefix=prefix, scale=scale, label="concept")
    caption = (f"The last image is the concept cropped to the subject's projected box {list(box)} "
               f"(four pixels of the {concept_size[0]}x{concept_size[1]} concept image) and enlarged {scale}x. "
               "The box comes from the case's own placement, not from the picture: the concept may draw the "
               "subject slightly larger or shifted, so judge the subject here and fall back to the full concept "
               "if the crop cuts it. The full image remains the evidence for the whole scene.")
    return {"path": paths[0], "picked": list(pick), "box": box, "scale": scale, "caption": caption}
