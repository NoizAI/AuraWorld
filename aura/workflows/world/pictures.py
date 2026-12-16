"""Builder image limits, camera views and pixel comparisons against the input photo."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ...core import read, require, write
from . import align as aligner

IMAGE_MAX_SIDE = 820
IMAGE_MAX_BYTES = 100 << 10


def gt_size(image_size, width=None):
    w, h = image_size
    width = int(width or w)
    return [width, int(round(width * h / w / 2)) * 2]


def still_pose(eye, target, fov, additions=()):
    hold = lambda value: [[0, list(value)], [1, list(value)]]  # noqa: E731
    return {"camera": {"eye": hold(eye), "target": hold(target), "up": hold([0, 0, 1]), "fov": fov},
            "joints": {}, "objects": {}, "additions": list(additions)}


def image_limits(root: Path | None = None) -> tuple[int, int]:
    """(max side, max bytes) of the pictures this workbench writes: settings.json `images`, else the bounded default."""
    if root is not None and (Path(root) / "settings.json").is_file():
        images = read(Path(root) / "settings.json").get("images") or {}
        return int(images.get("max_side", IMAGE_MAX_SIDE)), int(images.get("max_bytes", IMAGE_MAX_BYTES))
    return IMAGE_MAX_SIDE, IMAGE_MAX_BYTES


def save_picture(image: Image.Image, path: Path) -> Path:
    """Save a picture the agent will open: bounded in pixels and bytes (see `image_limits`)."""
    side, limit = image_limits(_root_of(path))
    image = image.convert("RGB")
    if max(image.size) > side:
        image.thumbnail((side, side), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    for quality in (85, 75, 62, 50, 40):
        image.save(path, format="JPEG", quality=quality, optimize=True)
        if path.stat().st_size <= limit:
            break
    return path


def _root_of(path: Path):
    """The workbench a picture is written into (the directory holding `wb`), if any."""
    for parent in Path(path).resolve().parents:
        if (parent / "wb").is_file():
            return parent
    return None


def gridded(image: Image.Image, box, *, step=None, out_side=IMAGE_MAX_SIDE) -> Image.Image:
    """`box` of `image` scaled to `out_side`, with a pixel grid labelled in the image's coordinates."""
    u0, v0, u1, v1 = (int(round(c)) for c in box)
    u0, v0 = max(0, u0), max(0, v0)
    u1, v1 = min(image.width, u1), min(image.height, v1)
    require(u1 - u0 >= 4 and v1 - v0 >= 4, f"empty crop {box}")
    scale = out_side / max(u1 - u0, v1 - v0)
    crop = image.crop((u0, v0, u1, v1)).resize((max(1, round((u1 - u0) * scale)), max(1, round((v1 - v0) * scale))),
                                               Image.Resampling.LANCZOS)
    if step is None:
        span = max(u1 - u0, v1 - v0)
        step = next(s for s in (5, 10, 20, 25, 50, 100, 200) if span / s <= 16)
    d = ImageDraw.Draw(crop)
    for u in range((u0 // step + 1) * step, u1, step):
        x = (u - u0) * scale
        major = (u // step) % 2 == 0
        d.line([(x, 0), (x, crop.height)], fill=(255, 255, 0) if major else (255, 150, 0), width=1)
        if major:
            d.text((x + 2, 2), str(u), fill=(255, 255, 0))
            d.text((x + 2, crop.height - 12), str(u), fill=(255, 255, 0))
    for v in range((v0 // step + 1) * step, v1, step):
        y = (v - v0) * scale
        major = (v // step) % 2 == 0
        d.line([(0, y), (crop.width, y)], fill=(0, 255, 255) if major else (0, 150, 255), width=1)
        if major:
            d.text((2, y + 2), str(v), fill=(0, 255, 255))
            d.text((crop.width - 34, y + 2), str(v), fill=(0, 255, 255))
    return crop


def detect(image: Image.Image, box, mode, *, sat=70, frac=0.55, coherence=0.33):
    """Vertical structure in a band: low-saturation stripes (runs of columns) or coherent vertical edges."""
    u0, v0, u1, v1 = (int(round(c)) for c in box)
    crop = image.crop((u0, v0, u1, v1)).convert("RGB")
    found = []
    if mode == "stripes":
        hsv = np.asarray(crop.convert("HSV")).astype(float)
        mask = (hsv[..., 1] < sat) & (hsv[..., 2] > 40) & (hsv[..., 2] < 215)
        profile = np.convolve(mask.mean(0), np.ones(3) / 3, "same")
        start = None
        for u, value in enumerate(list(profile) + [0.0]):
            if value > frac and start is None:
                start = u
            elif value <= frac and start is not None:
                if u - start >= 3:
                    found.append({"u0": u0 + start, "u1": u0 + u - 1, "centre": u0 + (start + u - 1) / 2,
                                  "width": u - start, "fill": round(float(profile[start:u].mean()), 2)})
                start = None
    else:
        lum = np.asarray(crop.convert("L"), dtype=np.float32)
        g = lum[:, 2:] - lum[:, :-2]
        coh = np.zeros(lum.shape[1], np.float32)
        coh[1:-1] = g.mean(0) / (np.abs(g).mean(0) + 4.0)
        for u in range(2, len(coh) - 2):
            c = coh[u]
            if abs(c) > coherence and abs(c) >= abs(coh[u - 1]) and abs(c) >= abs(coh[u + 1]):
                found.append({"u": u0 + u, "coherence": round(float(c), 2),
                              "side": "dark-to-light" if c > 0 else "light-to-dark"})
    marked = image.convert("RGB").copy()
    d = ImageDraw.Draw(marked)
    for f in found:
        if mode == "stripes":
            d.rectangle([f["u0"], v0, f["u1"], v1], outline=(255, 0, 255), width=2)
        else:
            d.line([(f["u"], v0), (f["u"], v1)], fill=(255, 0, 255) if f["coherence"] > 0 else (0, 255, 255))
    d.rectangle([u0, v0, u1, v1], outline=(255, 255, 0), width=2)
    pad = 20
    view = gridded(marked, (u0 - pad, v0 - pad, u1 + pad, v1 + pad))
    return found, view


def plan(layout: dict, *, side=900) -> Image.Image:
    """Top view of the measured layout: camera, field of view, instances, regions, sites."""
    pts = [[0.0, 0.0]]
    for item in layout["items"].values():
        for inst in item["instances"]:
            for key in ("base", "center", "position", "a", "b"):
                if isinstance(inst.get(key), list) and len(inst[key]) >= 2:
                    pts.append(inst[key][:2])
    for region in (layout.get("regions") or {}).values():
        pts += [p[:2] for p in region.get("points", [])]
    pts = np.asarray([p for p in pts if abs(p[0]) < 200 and abs(p[1]) < 200], float)
    lo, hi = pts.min(0) - 3, pts.max(0) + 3
    scale = (side - 40) / max(hi[0] - lo[0], hi[1] - lo[1], 1.0)
    image = Image.new("RGB", (side, side), (245, 245, 240))
    d = ImageDraw.Draw(image)

    def at(x, y):
        return (20 + (x - lo[0]) * scale, side - 20 - (y - lo[1]) * scale)

    for y in range(int(math.floor(lo[1] / 5) * 5), int(hi[1]) + 1, 5):
        d.line([at(lo[0], y), at(hi[0], y)], fill=(225, 225, 220))
        d.text(at(lo[0], y), f"{y} m", fill=(150, 150, 150))
    for x in range(int(math.floor(lo[0] / 5) * 5), int(hi[0]) + 1, 5):
        d.line([at(x, lo[1]), at(x, hi[1])], fill=(225, 225, 220))
    half = math.radians(layout["camera"]["horizontal_fov"]) / 2
    reach = hi[1] - lo[1]
    d.polygon([at(0, 0), at(-math.tan(half) * reach, reach), at(math.tan(half) * reach, reach)],
              outline=(200, 160, 160))
    for region in (layout.get("regions") or {}).values():
        line = [at(*p[:2]) for p in region.get("points", [])]
        if len(line) > 1:
            d.line(line, fill=(80, 140, 230) if region.get("surface") == "water" else (200, 160, 90), width=3)
    palette = [(180, 40, 40), (40, 120, 40), (40, 40, 180), (150, 90, 0), (120, 0, 120), (0, 120, 120)]
    for k, (item_id, item) in enumerate(sorted(layout["items"].items())):
        colour = palette[k % len(palette)]
        for inst in item["instances"]:
            label = f"{item_id}/{inst['id']}"
            if inst.get("kind") == "envelope" and inst.get("corners"):
                d.polygon([at(*c[:2]) for c in inst["corners"][:2]] +
                          [at(*inst["corners"][1][:2])], outline=colour)
                continue
            if inst.get("a") and inst.get("b"):
                d.line([at(*inst["a"][:2]), at(*inst["b"][:2])], fill=colour, width=3)
                d.text(at(*inst["a"][:2]), label, fill=colour)
                continue
            p = inst.get("base") or inst.get("center") or inst.get("position")
            if not p or abs(p[0]) > 200 or abs(p[1]) > 200:
                continue
            r = max(2.0, float(inst.get("width") or 0.3) * scale / 2)
            x, y = at(*p[:2])
            d.ellipse([x - r, y - r, x + r, y + r], outline=colour, width=2)
            d.text((x + r + 1, y - 6), label, fill=colour)
    for site in layout.get("sites", []):
        x, y = at(*site[:2])
        d.rectangle([x - 3, y - 3, x + 3, y + 3], fill=(0, 0, 0))
    d.text((24, 4), "top view (x right, y forward), black squares: camera sites", fill=(0, 0, 0))
    return image


def preview_sheet(root: Path, rendered: dict) -> Image.Image:
    """GT | GT render (with the subject overlay) on top; three away views and the top view below."""
    from types import SimpleNamespace
    from ...proxy import threejs
    from ...world.geometry import state_at
    from .checks import subject_figure
    from .threejs_program import module_layout
    root = Path(root)
    layout = read(root / ".wb" / "layout.json")
    cam = layout["camera"]
    size = gt_size(cam["image"], 640)
    figure = subject_figure(SimpleNamespace(world={"floor_z": cam["floor_z"]}, spec={}, semantics={}), layout)
    views = {"GT render + harness subject": ([0, 0, 0], cam["target"], cam["horizontal_fov"]),
             "behind": ([0, 0, 0], [0, -10, -0.6], cam["horizontal_fov"]),
             "left": ([0, 0, 0], [-10, 1, -0.6], cam["horizontal_fov"]),
             "right": ([0, 0, 0], [10, 1, -0.6], cam["horizontal_fov"]),
             "from above, behind": ([0, -14, 18], [0, 18, cam["floor_z"]], 70)}
    shots = []
    with threejs.Page(root / "program", width=size[0], height=size[1]) as page:
        page.init(module_layout(layout))
        for title, (eye, target, fov) in views.items():
            adds = figure if title.startswith("GT") else []
            shots.append((title, page.shot(state_at(rendered["world"], still_pose(eye, target, fov, adds), 0), adds,
                                           size=size)))
    photo = Image.open(root / "source" / "gt.bin").convert("RGB").resize(tuple(size))
    tiles = [("GT photograph", photo)] + shots
    cols, w, h = 2, size[0], size[1]
    sheet = Image.new("RGB", (cols * (w + 6), ((len(tiles) + 1) // cols) * (h + 20)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (title, tile) in enumerate(tiles):
        x, y = (i % cols) * (w + 6), (i // cols) * (h + 20)
        sheet.paste(tile.resize((w, h)), (x, y + 18))
        d.text((x + 2, y + 2), title, fill="black")
    return sheet


def compare(root: Path, rendered: dict, box) -> Image.Image:
    photo = Image.open(Path(root) / "source" / "gt.bin").convert("RGB")
    render_full = rendered["image"].resize(photo.size)
    tiles = [gridded(photo, box, out_side=440), gridded(render_full, box, out_side=440),
             gridded(Image.blend(photo, render_full, 0.5), box, out_side=440)]
    out = Image.new("RGB", (sum(t.width for t in tiles) + 12, max(t.height for t in tiles) + 16), "white")
    d = ImageDraw.Draw(out)
    x = 0
    for title, tile in zip(("GT", "render", "50 % blend"), tiles):
        out.paste(tile, (x, 16))
        d.text((x + 2, 2), title, fill="black")
        x += tile.width + 6
    return out


def reference_inventory(root: Path) -> list[dict]:
    """Report original reference dimensions independently of reduced display copies."""
    root = Path(root)
    result = []
    for path in sorted((root / "source" / "references").glob("*.bin")):
        with Image.open(path) as image:
            result.append({"id": path.stem, "path": str(path.relative_to(root)), "size": list(image.size)})
    return result

def reference_size(root: Path) -> tuple[int, int]:
    """Use the production proxy's rounded canvas, enlarged by one integer scale factor."""
    from ...proxy.media import reference_size as upscale
    from .probing import scene_proxy
    root = Path(root)
    layout = read(root / ".wb" / "layout.json")
    settings = read(root / "settings.json") if (root / "settings.json").is_file() else {}
    proxy = scene_proxy({"size": [768, 432], **(settings.get("proxy") or {})}, layout)
    return upscale(proxy["size"])


def views(root: Path) -> list[dict]:
    """`references/views.json`: the anchor views the builder defined ({id, eye, target, fov, note, generate})."""
    path = Path(root) / "references" / "views.json"
    if not path.is_file():
        return []
    value = read(path)
    return value.get("views", []) if isinstance(value, dict) else []


VIEW_KEYS = ("eye", "target", "fov", "note")


def reference_problems(root: Path, *, required=False) -> list[str]:
    """Every view is accepted with an image, still pending, or explicitly discarded."""
    problems = []
    generated = [v["id"] for v in views(root) if (root / "source" / "references" / f"{v['id']}.bin").is_file()]
    if required and not generated and not views(root):
        problems.append("no generated reference view yet: define anchor views in "
                                  "references/views.json with generate: true and end the call")
    try:
        judged = read(root / "notes.json").get("references") or {}
    except Exception:  # noqa: BLE001
        judged = {}
    missing = [v["id"] for v in views(root) if v["id"] not in judged]
    if missing:
        problems.append(f"generated reference views without a verdict in notes.references: {missing}")
    for view in views(root):
        verdict = (judged.get(view["id"]) or {}).get("verdict")
        if verdict == "discarded" and view.get("generate"):
            problems.append(f"discarded reference {view['id']} must set generate=false")
        if verdict in ("consistent", "accepted") and view["id"] not in generated:
            problems.append(f"accepted reference {view['id']} has no generated image")
    pending = [v["id"] for v in views(root) if needs_generation(root, v)]
    if pending:
        problems.append(f"reference views still requested and not generated: {pending}")
    return problems


def needs_generation(root: Path, view: dict) -> bool:
    """A view asks for a (new) reference: `generate` is set and no reference exists for exactly this request."""
    if not view.get("generate"):
        return False
    record = Path(root) / "source" / "references" / f"{view['id']}.json"
    if not record.is_file():
        return True
    done = read(record).get("view") or {}
    return any(done.get(k) != view.get(k) for k in VIEW_KEYS)


def view_problems(root: Path, layout: dict) -> list[str]:
    """Each anchor view must be a pose the camera volume allows (`world.volume.violations`)."""
    from ...world.volume import violations
    from .measure import Ground
    volume = layout.get("camera_volume")
    problems, seen = [], set()
    for v in views(root):
        key = str(v.get("id") or "")
        if not key or not key.replace("-", "").isalnum() or key in seen:
            problems.append(f"references/views.json: view id {key!r} must be unique, letters/digits/-")
            continue
        seen.add(key)
        for field in ("eye", "target", "fov"):
            if field not in v:
                problems.append(f"view {key}: needs {field}")
        if volume and all(f in v for f in ("eye", "target", "fov")):
            problems += [f"view {key}: {p}" for p in violations(volume, v["eye"], v["target"], v["fov"],
                                                                layout["camera"]["horizontal_fov"],
                                                                Ground.from_json(layout["ground"]))]
    return problems


def render_view(root: Path, rendered: dict, view: dict, size=None) -> dict:
    """The current world from one anchor view, at the production proxy's aspect by default."""
    from ...proxy import threejs
    from ...world.geometry import state_at
    from .threejs_program import module_layout
    layout = read(Path(root) / ".wb" / "layout.json")
    size = tuple(size or reference_size(root))
    with threejs.Page(Path(root) / "program", width=size[0], height=size[1]) as page:
        page.init(module_layout(layout))
        state = state_at(rendered["world"], still_pose(view["eye"], view["target"], view["fov"]), 0)
        return {"image": page.shot(state, [], size=size), "depth": page.depth(state, []),
                "masks": page.masks(state, []), "camera": state["camera"], "size": size,
                "near": page.near, "far": page.far}


def _world_points(shot) -> tuple[np.ndarray, np.ndarray]:
    """World point of every pixel of a render (and whether anything was hit there)."""
    depth, cam = shot["depth"], shot["camera"]
    h, w = depth.shape
    n, f = shot["near"], shot["far"]
    z_ndc = depth * 2 - 1
    dist = 2 * n * f / np.maximum((f + n) - z_ndc * (f - n), 1e-9)
    forward = np.asarray(cam["target"], float) - np.asarray(cam["eye"], float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    tan = math.tan(math.radians(cam.get("horizontal_fov", cam.get("fov", 60))) / 2)
    u = ((np.arange(w) + 0.5) / w * 2 - 1) * tan
    v = (1 - (np.arange(h) + 0.5) / h * 2) * tan * h / w
    rays = forward + u[None, :, None] * right + v[:, None, None] * up
    points = np.asarray(cam["eye"], float) + rays * dist[..., None]
    return points, depth < 0.99999


def gt_overlap(root: Path, rendered: dict, shot: dict, generated: Image.Image) -> dict:
    """Where a reference view sees surfaces the photograph also shows, how far its colours are from the photograph's.

    Each pixel of the view is put on the world (its depth), projected into the GT camera, and kept when
    the GT render sees that same surface there (depths agree). On those pixels the generated reference
    is compared with the photograph (CIE76). The photograph is the authority wherever both show it.
    """
    root = Path(root)
    trace = read(root / "trace.json")
    layout = read(root / ".wb" / "layout.json")
    w, h = layout["camera"]["image"]
    camera = aligner.camera_of(trace, (w, h))
    points, hit = _world_points(shot)
    flat = points.reshape(-1, 3)
    px, front = aligner.project(camera, flat)
    gt_size = rendered["mask_size"]
    sx, sy = gt_size[0] / w, gt_size[1] / h
    gt_depth = _gt_distance(root, rendered)
    u = np.clip((px[:, 0] * sx).astype(int), 0, gt_size[0] - 1)
    v = np.clip((px[:, 1] * sy).astype(int), 0, gt_size[1] - 1)
    inside = front & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h) & hit.reshape(-1)
    dist = np.linalg.norm(flat, axis=1)                       # the GT camera is at the origin
    same = inside & (np.abs(gt_depth[v, u] - dist) <= 0.03 * dist + 0.15)
    count = int(same.sum())
    if not count:
        return {"shared_fraction": 0.0, "median_delta": None}
    photo = np.asarray(Image.open(root / "source" / "gt.bin").convert("RGB"), float)
    gu = np.clip(px[same, 0].astype(int), 0, w - 1)
    gv = np.clip(px[same, 1].astype(int), 0, h - 1)
    ref = np.asarray(generated.convert("RGB").resize(shot["size"]), float).reshape(-1, 3)[same]
    delta = np.linalg.norm(aligner.lab(ref) - aligner.lab(photo[gv, gu]), axis=1)
    heat = np.zeros(shot["size"][1] * shot["size"][0])
    heat[same] = np.clip(delta / 40.0, 0, 1)
    return {"shared_fraction": round(count / same.size, 3), "median_delta": round(float(np.median(delta)), 1),
            "p90_delta": round(float(np.percentile(delta, 90)), 1),
            "heat": heat.reshape(shot["size"][1], shot["size"][0]), "shared": same.reshape(shot["size"][1], shot["size"][0])}


def _gt_distance(root, rendered):
    """Distance from the GT camera to the surface at every pixel of the GT render."""
    from ...proxy import threejs
    from ...world.geometry import state_at
    from .threejs_program import module_layout
    layout = read(Path(root) / ".wb" / "layout.json")
    cam = layout["camera"]
    size = rendered["mask_size"]
    with threejs.Page(Path(root) / "program", width=size[0], height=size[1]) as page:
        page.init(module_layout(layout))
        state = state_at(rendered["world"], still_pose([0, 0, 0], cam["target"], cam["horizontal_fov"]), 0)
        shot = {"depth": page.depth(state, []), "camera": state["camera"], "near": page.near, "far": page.far}
    points, hit = _world_points(shot)
    return np.where(hit, np.linalg.norm(points, axis=2), np.inf)


def reference_report(root: Path, rendered: dict, view: dict) -> dict:
    """One anchor view: the current render beside the generated reference, its colours, its GT overlap."""
    root = Path(root)
    folder = root / "references" / view["id"]
    folder.mkdir(parents=True, exist_ok=True)
    source = root / "source" / "references" / f"{view['id']}.bin"
    # Rendered at the generated reference's own size, so the two always match pixel for pixel.
    shot = render_view(root, rendered, view, size=Image.open(source).size if source.is_file() else None)
    save_picture(shot["image"], folder / "render.jpg")
    report = {"view": view["id"], "generated": source.is_file()}
    if source.is_file():
        with Image.open(source) as image:
            report.update(source_file=str(source.relative_to(root)), source_size=list(image.size))
    if not source.is_file():
        write(folder / "report.json", report)
        return report
    generated = Image.open(source).convert("RGB").resize(shot["size"])
    report["colour"] = aligner.colour(shot["masks"], shot["image"], generated)
    overlap = gt_overlap(root, rendered, shot, generated)
    report["gt_overlap"] = {k: v for k, v in overlap.items() if k not in ("heat", "shared")}
    blend = Image.blend(generated, shot["image"], 0.5)
    tiles = [generated, shot["image"], blend]
    if "heat" in overlap:
        heat = (np.stack([overlap["heat"], 1 - overlap["heat"], np.zeros_like(overlap["heat"])], -1) * 255)
        base = np.asarray(generated, float) * 0.35
        base[overlap["shared"]] = heat[overlap["shared"]]
        tiles.append(Image.fromarray(base.astype(np.uint8)))
    tw = 520
    th = round(tw * shot["size"][1] / shot["size"][0])
    sheet = Image.new("RGB", (2 * tw + 6, 2 * (th + 16)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (title, tile) in enumerate(zip(("generated reference", "current render", "50 % blend",
                                            "shared with GT: green = same as photograph, red = differs"), tiles)):
        x, y = (i % 2) * (tw + 6), (i // 2) * (th + 16)
        sheet.paste(tile.resize((tw, th)), (x, y + 16))
        d.text((x + 2, y + 2), title, fill="black")
    save_picture(sheet, root / "analysis" / f"ref-{view['id']}.jpg")
    write(folder / "report.json", report)
    return report
