"""Remove a traced foreground subject from the video reference.

Register the edit against a ring around the subject to correct shifts and
rescaling. Only composite inside the traced region to preserve the original
background and camera alignment.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ...core import artifact, file_lock, now, read, require, sha256_file, write
from ...core.paths import data_root

#: The subject region around the traced column, as fractions of the traced height (a person is about
#: 0.3 of their height wide; a carried thing or a stride needs more).
SIDE = 0.45
ABOVE = 0.10
BELOW = 0.08
#: The ring the edit is registered and checked in: this many times the region's size, minus the region.
RING = 2.0
#: Inside the region a pixel is taken from the edit where they differ by more than this (levels, after
#: a light blur), then the mask is grown by GROW px and feathered by FEATHER px.
CHANGED = 18.0
GROW = 9
FEATHER = 5
#: The registered edit must agree with the photograph in the ring: median difference at most this
#: many times the edit's own noise far from the subject.
SEAM_TIMES = 1.6


def subject_box(subject: dict, image_size) -> list[int]:
    """The region the subject occupies in the photograph, from its trace (u, v_base, v_top)."""
    w, h = image_size
    height = float(subject["v_base"]) - float(subject["v_top"])
    require(height > 4, "the traced subject has no height")
    u, top, base = float(subject["u"]), float(subject["v_top"]), float(subject["v_base"])
    box = [u - SIDE * height, top - ABOVE * height, u + SIDE * height, base + BELOW * height]
    return [int(max(0, box[0])), int(max(0, box[1])), int(min(w, box[2])), int(min(h, box[3]))]


def _grow(box, factor, size):
    w, h = size
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) * factor / 2, (box[3] - box[1]) * factor / 2
    return [int(max(0, cx - hw)), int(max(0, cy - hh)), int(min(w, cx + hw)), int(min(h, cy + hh))]


def _shift(a: np.ndarray, b: np.ndarray):
    """Translation that moves b onto a (phase correlation) and the peak's strength."""
    a = a - a.mean()
    b = b - b.mean()
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    f = np.fft.fft2(a * window) * np.conj(np.fft.fft2(b * window))
    r = np.fft.ifft2(f / (np.abs(f) + 1e-9)).real
    y, x = np.unravel_index(int(r.argmax()), r.shape)
    h, w = a.shape
    return (-(x if x < w / 2 else x - w), -(y if y < h / 2 else y - h)), float(r.max())


def _affine(src, dst):
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    keep = np.ones(len(src), bool)
    A = np.column_stack([src, np.ones(len(src))])
    for _ in range(5):
        M, *_ = np.linalg.lstsq(A[keep], dst[keep], rcond=None)
        err = np.linalg.norm(A @ M - dst, axis=1)
        keep = err <= max(0.75, 2.5 * float(np.median(err[keep])))
    residual = float(np.median(np.linalg.norm(A[keep] @ M - dst[keep], axis=1)))
    return M.T, residual, int(keep.sum())


def _global(original: Image.Image, edited: Image.Image):
    """Coarse map over the whole frame (half-size patches): where the edit put the photograph."""
    W, H = original.size
    w, h = edited.size
    half = (W // 2, H // 2)
    o = np.asarray(original.convert("L").resize(half, Image.Resampling.BILINEAR), float)
    e = np.asarray(edited.convert("L").resize(half, Image.Resampling.BILINEAR), float)
    src, dst = [], []
    for y in range(0, half[1] - 64, 48):
        for x in range(0, half[0] - 64, 48):
            a = o[y:y + 64, x:x + 64]
            if a.std() < 4:
                continue
            (dx, dy), peak = _shift(a, e[y:y + 64, x:x + 64])
            if peak < 0.08:
                continue
            cx, cy = (x + 32) * 2, (y + 32) * 2
            src.append((cx, cy))
            dst.append(((cx + 2 * dx) * w / W, (cy + 2 * dy) * h / H))
    require(len(src) >= 12, f"too few matching patches between the photograph and the edit ({len(src)})")
    return _affine(src, dst)


def _edges(image: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(image)
    return np.hypot(gx, gy)


def register(original: Image.Image, edited: Image.Image, region, ring) -> tuple[np.ndarray, float, int]:
    """2x3 map (photograph pixel -> edit pixel): the whole-frame fit, then refined on the ring around
    the subject (outside its region) by an exhaustive search of a small shift and scale that best
    lays the edit's edges on the photograph's. Returns the map, the ring's mean edge mismatch and the
    number of whole-frame correspondences."""
    M, _, matches = _global(original, edited)
    o = np.asarray(original.convert("L"), float)
    keep = np.zeros(o.shape, bool)
    keep[ring[1]:ring[3], ring[0]:ring[2]] = True
    keep[region[1]:region[3], region[0]:region[2]] = False
    target = _edges(o)[keep]

    def mismatch(m):
        warped = np.asarray(edited.convert("L").transform(original.size, Image.Transform.AFFINE, tuple(m.flatten()),
                                                          resample=Image.Resampling.BILINEAR), float)
        return float(np.abs(_edges(warped)[keep] - target).mean())

    best, best_err = M, mismatch(M)
    for step in (4.0, 2.0, 1.0, 0.5):
        improved = True
        while improved:
            improved = False
            for dx, dy, ds in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0),
                               (0, 0, step / 400), (0, 0, -step / 400)):
                m = best.copy()
                m[0, 2] += dx
                m[1, 2] += dy
                if ds:
                    cx, cy = (ring[0] + ring[2]) / 2, (ring[1] + ring[3]) / 2
                    m[:, :2] *= 1 + ds
                    m[:, 2] -= ds * (m[:, :2] / (1 + ds)) @ np.array([cx, cy])
                err = mismatch(m)
                if err < best_err - 1e-6:
                    best, best_err, improved = m, err, True
    return best, best_err, matches


def composite(original_path: Path, edited_path: Path, subject: dict, out_path: Path) -> dict:
    """Write the photograph with the subject's region taken from the registered edit; its record."""
    original = Image.open(original_path).convert("RGB")
    edited = Image.open(edited_path).convert("RGB")
    size = original.size
    region = subject_box(subject, size)
    ring = _grow(region, RING, size)
    M, residual, matches = register(original, edited, region, ring)
    warped = edited.transform(size, Image.Transform.AFFINE, tuple(M.flatten()), resample=Image.Resampling.BICUBIC)
    blur = ImageFilter.GaussianBlur(1.5)
    diff = np.abs(np.asarray(original.filter(blur), float) - np.asarray(warped.filter(blur), float)).mean(axis=2)
    inside = np.zeros(diff.shape, bool)
    inside[region[1]:region[3], region[0]:region[2]] = True
    around = np.zeros(diff.shape, bool)
    around[ring[1]:ring[3], ring[0]:ring[2]] = True
    around &= ~inside
    # The edit's own redraw noise, measured in the ring where nothing should have changed.
    noise = float(np.median(diff[around]))
    far = np.ones(diff.shape, bool)
    far[ring[1]:ring[3], ring[0]:ring[2]] = False
    far_noise = float(np.median(diff[far])) if far.any() else noise
    # Around the subject the registered edit must be the photograph again: well under the level that
    # counts as changed, and no worse than the edit's own redraw noise elsewhere.
    require(noise <= CHANGED / 2 and noise <= SEAM_TIMES * max(far_noise, 1.0),
            f"the edit disagrees with the photograph around the subject (seam {noise:.1f}, redraw noise "
            f"{far_noise:.1f}, changed level {CHANGED})")
    changed = (diff > CHANGED) & inside
    require(changed.any(), "the edit changed nothing where the subject stands")
    mask = Image.fromarray((changed * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * GROW + 1))
    clip = Image.new("L", size, 0)
    clip.paste(255, tuple(region))
    mask = Image.fromarray(np.minimum(np.asarray(mask), np.asarray(clip)))
    alpha = np.asarray(mask.filter(ImageFilter.GaussianBlur(FEATHER)), float)[..., None] / 255
    alpha[~inside] = 0.0
    out = np.asarray(original, float) * (1 - alpha) + np.asarray(warped, float) * alpha
    result = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    untouched = alpha[..., 0] == 0
    result[untouched] = np.asarray(original)[untouched]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(out_path)
    return {"schema": "worldharness-subject-removed-v1", "original": artifact(original_path),
            "edited": artifact(edited_path), "image": artifact(out_path), "subject": dict(subject),
            "region": region, "ring": ring, "affine": M.round(6).tolist(), "ring_edge_mismatch": round(residual, 3),
            "matches": matches, "seam_difference": round(noise, 2), "edit_noise": round(far_noise, 2),
            "replaced_fraction": round(float((alpha[..., 0] > 0).mean()), 5),
            "outside_region": "the photograph's pixels, unchanged", "at": now()}


def subject_pixels(subject: dict, gt_camera: dict) -> dict:
    """A measured subject ({position, height}) as traced pixels (u, v_base, v_top) through the GT camera."""
    from .calibrate import Camera
    w, h = gt_camera["image"]
    camera = Camera(w, h, gt_camera["horizontal_fov"], gt_camera.get("pitch_deg", 0.0))
    x, y, z = subject["position"]
    foot = camera.project([x, y, z])
    head = camera.project([x, y, z + float(subject["height"])])
    require(foot is not None and head is not None, "the subject is behind the GT camera")
    return {"kind": subject.get("kind"), "label": subject.get("label"), "u": foot[0] * w,
            "v_base": foot[1] * h, "v_top": head[1] * h}


def request(original: Path, prompt: str) -> dict:
    """The image-edit request (the size the API offers nearest the photograph's shape)."""
    with Image.open(original) as im:
        w, h = im.size
    size = "1536x1024" if w > h * 1.2 else ("1024x1536" if h > w * 1.2 else "1024x1024")
    return {"schema": "worldharness-image-request-v1", "mode": "edit", "prompt": prompt,
            "images": [str(original)], "size": size}


def without_subject(original: Path, subject_px: dict, image_call, prompt: str) -> tuple[Path | None, str]:
    """Reuse the edit for a photograph before issuing a charged image request.

    The cache lock also protects alignment when a build and a batch share the
    same photograph. Return the aligned image or the reason it was rejected.
    """
    folder = data_root() / "gt-clean" / sha256_file(original)
    folder.mkdir(parents=True, exist_ok=True)
    with file_lock(folder / ".lock"):
        if (folder / "aligned.png").is_file() and (folder / "aligned.json").is_file():
            return folder / "aligned.png", ""
        answer = folder / "edit.png"
        if not answer.is_file():
            earlier = read(folder / "record.json").get("returned", {}).get("path") \
                if (folder / "record.json").is_file() else None
            if earlier and Path(earlier).is_file():
                answer.write_bytes(Path(earlier).read_bytes())
            else:
                made = image_call(request(original, prompt))
                if made is None:
                    return None, "the image edit gave no usable answer"
                answer.write_bytes(Path(made).read_bytes())
        try:
            record = composite(original, answer, subject_px, folder / "aligned.png")
        except Exception as error:  # noqa: BLE001 - an edit that does not fit is refused, never placed
            return None, str(error)[:800]
        write(folder / "aligned.json", record)
    return folder / "aligned.png", ""
