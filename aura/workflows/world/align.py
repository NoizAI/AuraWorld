"""Measure how closely projected geometry matches the reference image.

Match entities by instance tag and compare each projection with its traced
anchors or outline. A mismatch requires correction or a documented exception.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from ...world.geometry import rotate
from .calibrate import Camera, pitch_from_horizon

SCHEMA = "worldharness-align-v1"

#: The conventional detection match: two boxes are the same object when they overlap at least half.
MATCH_IOU = 0.5

#: Kinds measured by projected geometry, and kinds measured by visible coverage.
GEOMETRIC = ("upright", "mound", "box", "segment", "point")
COVERAGE = ("envelope", "silhouette")


def camera_of(trace, image_size) -> Camera:
    """The GT camera exactly as the trace states it (the ruler is never read from the layout)."""
    w, h = image_size
    cam = trace["camera"]
    pitch = pitch_from_horizon(w, h, float(cam["horizontal_fov"]), float(cam["horizon_row"]) / h)
    return Camera(w, h, float(cam["horizontal_fov"]), pitch)


def world_points(entity) -> np.ndarray:
    """An exported entity's vertices in world coordinates."""
    return rotate(entity.get("quaternion", [0, 0, 0, 1]), entity["vertices"]) + np.asarray(entity["position"],
                                                                                            float)


def project(camera: Camera, points) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates of `points` (N x 3) in the GT image, and which of them are in front."""
    c = np.asarray(points, float) @ camera.R           # rows of R.T @ p
    front = c[:, 1] > 1e-3
    depth = np.where(front, c[:, 1], np.nan)
    u = (c[:, 0] * camera.f / depth) + camera.w / 2
    v = camera.h / 2 - (c[:, 2] * camera.f / depth)
    return np.stack([u, v], axis=1), front


def instance_points(world, layout) -> dict:
    """{(item, instance): world points of every entity tagged with that traced instance, at or above ground}.

    A part sunk into the terrain is hidden by it, so vertices below the measured ground are raised to
    it: a half-buried mound is judged by the half that shows, and a post set 0.4 m into the ground
    still has its base at the contact (dropping those vertices instead made its crown the "base").
    """
    ground = _ground(layout)
    out: dict = {}
    for entity in world.get("entities", []):
        tag = entity.get("instance")
        if tag is None:
            continue
        item = str(entity["id"]).split("/")[0]
        out.setdefault((item, str(tag)), []).append(world_points(entity))
    result = {}
    for key, parts in out.items():
        pts = np.concatenate(parts)
        if ground is not None:
            surface = ground(pts[:, 0], pts[:, 1]) - BURIED_M
            pts[:, 2] = np.maximum(pts[:, 2], surface)
        result[key] = pts
    return result


#: How far below the measured ground a vertex may sit and still count as visible (terrain is a grid).
BURIED_M = 0.05


def _ground(layout):
    g = layout.get("ground") or {}
    if not all(k in g for k in ("xs", "ys", "z", "floor_z")):
        return None
    from .measure import Ground
    grid = Ground.from_json(g)
    xs, ys, z = grid.xs, grid.ys, grid.z

    def at(x, y):
        """Bilinear ground heights for all vertices of one instance."""
        i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
        j = np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2)
        tx = np.clip((x - xs[i]) / (xs[i + 1] - xs[i]), 0.0, 1.0)
        ty = np.clip((y - ys[j]) / (ys[j + 1] - ys[j]), 0.0, 1.0)
        lower = z[j, i] * (1 - tx) + z[j, i + 1] * tx
        upper = z[j + 1, i] * (1 - tx) + z[j + 1, i + 1] * tx
        return lower * (1 - ty) + upper * ty
    return at


def item_entities(world) -> dict:
    """{item or region id: entity ids whose name starts with it}."""
    out: dict = {}
    for entity in world.get("entities", []):
        out.setdefault(str(entity["id"]).split("/")[0], []).append(entity["id"])
    return out


def _layout_instance(layout, item, instance):
    for inst in (layout.get("items", {}).get(item) or {}).get("instances", []):
        if str(inst.get("id")) == str(instance):
            return inst
    return None


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _clip(box, w, h):
    if box is None:
        return None
    u0, v0, u1, v1 = max(0.0, box[0]), max(0.0, box[1]), min(float(w), box[2]), min(float(h), box[3])
    return [u0, v0, u1, v1] if u1 > u0 and v1 > v0 else None


def _box(px) -> list | None:
    if px is None or not len(px):
        return None
    return [float(px[:, 0].min()), float(px[:, 1].min()), float(px[:, 0].max()), float(px[:, 1].max())]


def traced_box(inst, image_size) -> list | None:
    """The GT pixel extent the trace gives an instance (uprights run to the frame top when no top)."""
    w, h = image_size
    kind = inst["kind"]
    if kind == "upright":
        half = max(float(inst.get("width_px") or 4.0) / 2, 2.0)
        return [inst["u"] - half, float(inst.get("v_top", 0.0)), inst["u"] + half, float(inst["v_base"])]
    if kind == "mound":
        return [float(c) for c in inst["box"]]
    if kind == "box":
        pts = np.asarray(list(inst["corners"].values()), float)
        return [*pts.min(0).tolist(), *pts.max(0).tolist()]
    if kind == "segment":
        pts = np.asarray([inst["a"], inst["b"]], float)
        return [*pts.min(0).tolist(), *pts.max(0).tolist()]
    if kind == "point":
        return [inst["u"] - 2, inst["v"] - 2, inst["u"] + 2, inst["v"] + 2]
    return None


def _visible(px, front, w, h):
    """The projected points in front of the camera (the ones a box can be built from)."""
    keep = front & np.isfinite(px).all(axis=1)
    return px[keep]


def _upright(inst, pts, camera, image_size):
    """Base: the centre of the lowest tenth of the built instance, at its lowest height."""
    w, h = image_size
    z = pts[:, 2]
    low = pts[z <= z.min() + 0.1 * max(float(np.ptp(z)), 1e-6)]
    base = np.array([low[:, 0].mean(), low[:, 1].mean(), float(z.min())])
    top = np.array([base[0], base[1], float(z.max())])
    (bpx, tpx), front = project(camera, np.stack([base, top]))
    row = {"anchor": "base"}
    if not front[0]:
        return {**row, "off": True, "why": "the built base is behind the camera"}
    half = max(float(inst.get("width_px") or 4.0) / 2, 2.0)
    du, dv = float(bpx[0] - inst["u"]), float(bpx[1] - inst["v_base"])
    row.update(traced_px=[inst["u"], inst["v_base"]], built_px=[round(float(bpx[0]), 1), round(float(bpx[1]), 1)],
               offset_px=[round(du, 1), round(dv, 1)], error_px=round(math.hypot(du, dv), 1),
               tolerance_px=round(half * 2, 1))
    if "v_top" in inst and front[1]:
        row["top_offset_px"] = round(float(tpx[1] - inst["v_top"]), 1)
    # The base must stand inside the traced width, and its row must be within one traced diameter
    # of the traced contact row: the instance's own size is the scale of the evidence.
    # A hidden contact (`base_hidden`) was estimated, so only its column is evidence.
    row["off"] = abs(du) > half or (abs(dv) > 2 * half and not inst.get("base_hidden"))
    if inst.get("base_hidden"):
        row["base_hidden"] = True
    if row["off"]:
        row["why"] = (f"base {row['built_px']} vs traced {row['traced_px']}: "
                      f"{abs(du):.0f} px across (traced half-width {half:.0f}), {abs(dv):.0f} px in row")
    return row


def _boxed(inst, pts, camera, image_size, traced):
    w, h = image_size
    px, front = project(camera, pts)
    built = _box(_visible(px, front, w, h))
    a, b = _clip(traced, w, h), _clip(built, w, h)
    row = {"anchor": "box", "traced_box": [round(c, 1) for c in traced], "built_box":
           None if built is None else [round(c, 1) for c in built]}
    if b is None:
        return {**row, "iou": 0.0, "off": True, "why": "the built instance does not appear in the GT frame"}
    overlap = iou(a, b)
    row.update(iou=round(overlap, 3), off=overlap < MATCH_IOU,
               offset_px=[round((b[0] + b[2] - a[0] - a[2]) / 2, 1), round(b[3] - a[3], 1)] if a else None)
    if row["off"]:
        row["why"] = f"box IoU {overlap:.2f} (built {row['built_box']} vs traced {row['traced_box']})"
    return row


def _corners(inst, pts, camera, image_size):
    """Each traced corner against the nearest projected corner of the built footprint's box."""
    xy = pts[:, :2]
    centre = xy.mean(0)
    cov = np.cov((xy - centre).T) if len(xy) > 2 else np.eye(2)
    _, vectors = np.linalg.eigh(cov)
    local = (xy - centre) @ vectors
    lo, hi = local.min(0), local.max(0)
    z0, z1 = float(pts[:, 2].min()), float(pts[:, 2].max())
    corners = []
    for sx in (lo[0], hi[0]):
        for sy in (lo[1], hi[1]):
            p = centre + vectors @ np.array([sx, sy])
            corners += [[p[0], p[1], z0], [p[0], p[1], z1]]
    px, front = project(camera, np.asarray(corners))
    px = px[front]
    rows = {}
    for key, (u, v) in sorted(inst["corners"].items()):
        if not len(px):
            rows[key] = None
            continue
        d = np.hypot(px[:, 0] - u, px[:, 1] - v)
        rows[key] = round(float(d.min()), 1)
    return rows


def _segment(inst, pts, camera, image_size):
    """Built span: the two extreme points along its main horizontal axis."""
    xy = pts[:, :2]
    centre = xy.mean(0)
    _, vectors = np.linalg.eigh(np.cov((xy - centre).T) if len(xy) > 2 else np.eye(2))
    axis = vectors[:, -1]
    t = (xy - centre) @ axis
    span = max(float(np.ptp(t)), 1e-6)
    # Each end is the centre of the built span's last few percent, at its lowest height: the trace
    # gives a span's ends where they meet their support, at the middle of the end.
    ends = []
    for side in (t <= t.min() + 0.05 * span, t >= t.max() - 0.05 * span):
        part = pts[side]
        ends.append([part[:, 0].mean(), part[:, 1].mean(), part[:, 2].min()])
    ends = np.asarray(ends)
    px, front = project(camera, ends)
    if not front.all():
        return {"anchor": "ends", "off": True, "why": "a built end is behind the camera"}
    a, b = np.asarray(inst["a"], float), np.asarray(inst["b"], float)
    straight = np.hypot(*(px[0] - a)) + np.hypot(*(px[1] - b))
    crossed = np.hypot(*(px[1] - a)) + np.hypot(*(px[0] - b))
    if crossed < straight:
        px = px[::-1]
    errors = [float(np.hypot(*(px[0] - a))), float(np.hypot(*(px[1] - b)))]
    length = float(np.hypot(*(b - a)))
    row = {"anchor": "ends", "traced_px": [list(inst["a"]), list(inst["b"])],
           "built_px": np.round(px, 1).tolist(), "error_px": round(max(errors), 1),
           "end_errors_px": [round(e, 1) for e in errors], "tolerance_px": round(0.25 * length, 1)}
    # An end must lie within a quarter of the traced span of where it was traced.
    row["off"] = max(errors) > 0.25 * length
    if row["off"]:
        row["why"] = f"ends {row['end_errors_px']} px from the traced ends (span {length:.0f} px)"
    return row


def _point(inst, pts, camera, image_size):
    px, front = project(camera, pts)
    px = px[front]
    if not len(px):
        return {"anchor": "point", "off": True, "why": "the built instance is behind the camera"}
    d = np.hypot(px[:, 0] - inst["u"], px[:, 1] - inst["v"])
    return {"anchor": "point", "traced_px": [inst["u"], inst["v"]], "error_px": round(float(d.min()), 1),
            "off": False}


def _coverage(box, mask, scale):
    """(recall, precision) of `mask` against `box` (GT pixels; mask at its own size)."""
    mh, mw = mask.shape
    sx, sy = scale
    u0, v0, u1, v1 = (int(round(box[0] * sx)), int(round(box[1] * sy)), int(round(box[2] * sx)),
                      int(round(box[3] * sy)))
    u0, v0 = max(0, u0), max(0, v0)
    u1, v1 = min(mw, max(u1, u0 + 1)), min(mh, max(v1, v0 + 1))
    inside = int(mask[v0:v1, u0:u1].sum())
    area = max(1, (v1 - v0) * (u1 - u0))
    total = int(mask.sum())
    return inside / area, (inside / total if total else 0.0)


def _union(masks, ids, shape):
    out = np.zeros(shape, dtype=bool)
    for key in ids:
        if key in masks:
            out |= masks[key]
    return out


def align(world, layout, trace, *, masks=None, mask_size=None) -> dict:
    """Per-instance alignment of `world` against `trace` (see the module docstring)."""
    w, h = layout["camera"]["image"]
    camera = camera_of(trace, (w, h))
    points = instance_points(world, layout)
    by_item = item_entities(world)
    shape = None
    scale = (1.0, 1.0)
    if masks:
        mw, mh = mask_size
        shape = (mh, mw)
        scale = (mw / w, mh / h)
    rows, regions = [], []
    for item in trace["items"]:
        aggregate = item.get("representation") == "aggregate" and item["scope"] != "background"
        for inst in item["instances"]:
            key = f"{item['id']}/{inst['id']}"
            row = {"instance": key, "item": item["id"], "kind": inst["kind"], "salient": bool(item["salient"]),
                   "scope": item["scope"]}
            if inst["kind"] == "metric":
                rows.append({**row, "measured": "unseen completion: placed in metres, nothing to align",
                             "off": False})
                continue
            traced = traced_box(inst, (w, h))
            if aggregate or item["scope"] == "background":
                row["kind"] = "envelope" if aggregate else "silhouette"
                if shape is None:
                    rows.append({**row, "measured": "needs the GT render's masks", "off": False})
                    continue
                visible = _union(masks, by_item.get(item["id"], []), shape)
                recall, precision = _coverage(traced, visible, scale)
                row.update(traced_box=[round(c, 1) for c in traced], coverage=round(recall, 3),
                           inside_fraction=round(precision, 3), off=recall < MATCH_IOU)
                if row["off"]:
                    row["why"] = f"the item's visible pixels fill {recall:.0%} of its traced box"
                rows.append(row)
                continue
            pts = points.get((item["id"], inst["id"]))
            if pts is None or not len(pts):
                rows.append({**row, "built": False, "off": True,
                             "why": "no built geometry carries this instance (name meshes <item>/<instance>/...)"})
                continue
            row["built"] = True
            if inst["kind"] == "upright":
                row.update(_upright(inst, pts, camera, (w, h)))
            elif inst["kind"] == "mound":
                row.update(_boxed(inst, pts, camera, (w, h), traced))
            elif inst["kind"] == "box":
                # The traced corners bound the walls (ground to wall top); a roof or eaves above the
                # measured wall height is not part of that evidence.
                measured = _layout_instance(layout, item["id"], inst["id"])
                if measured and measured.get("height"):
                    z0 = float(pts[:, 2].min())
                    band = pts[pts[:, 2] <= z0 + float(measured["height"]) * 1.02]
                    pts = band if len(band) >= 4 else pts
                row.update(_boxed(inst, pts, camera, (w, h), traced))
                corners = _corners(inst, pts, camera, (w, h))
                row["corner_errors_px"] = corners
                tb = row["traced_box"]
                size = max(tb[2] - tb[0], tb[3] - tb[1], 1.0)
                worst = max((v for v in corners.values() if v is not None), default=None)
                # A corner must land within a quarter of the structure's own traced extent.
                if worst is None or worst > 0.25 * size:
                    row["off"] = True
                    row["why"] = (row.get("why", "") + "; " if row.get("why") else "") + \
                        f"worst corner {worst} px (traced extent {size:.0f} px)"
            elif inst["kind"] == "segment":
                row.update(_segment(inst, pts, camera, (w, h)))
            elif inst["kind"] == "point":
                row.update(_point(inst, pts, camera, (w, h)))
            if shape is not None and traced is not None:
                own = _union(masks, [e["id"] for e in world["entities"]
                                     if e.get("instance") == inst["id"]
                                     and str(e["id"]).split("/")[0] == item["id"]], shape)
                recall, _ = _coverage(traced, own, scale)
                row["visible_in_traced_box"] = round(recall, 3)
                if recall < MATCH_IOU:
                    row["in_front"] = _in_front(masks, traced, scale, shape)
            rows.append(row)
    if shape is not None:
        for region in trace.get("regions", []):
            ids = by_item.get(region["id"], [])
            pts = np.asarray(region["points"], float)
            if region["kind"] == "strip":
                outline = _strip_polygon(pts, np.asarray(region.get("widths_px") or [], float))
            else:
                outline = pts
            mask = _polygon_mask(outline, (w, h), shape)
            built = _union(masks, ids, shape)
            others = np.zeros(shape, dtype=bool)
            for key, value in masks.items():
                if key.split("/")[0] not in (region["id"], "terrain") and key not in ids:
                    others |= value
            free = mask & ~others
            recall = float((built & free).sum()) / max(1, int(free.sum()))
            precision = float((built & mask).sum()) / max(1, int(built.sum()))
            row = {"region": region["id"], "kind": region["kind"], "surface": region["surface"],
                   "built": bool(ids), "coverage": round(recall, 3), "inside_fraction": round(precision, 3),
                   "off": (not ids) or recall < MATCH_IOU or precision < MATCH_IOU}
            if not ids:
                row["why"] = f"no mesh is named {region['id']}/... (regions are matched by name)"
            elif row["off"]:
                row["why"] = (f"the region's meshes fill {recall:.0%} of its unoccluded outline and "
                              f"{precision:.0%} of them lie inside it")
            regions.append(row)
    skyline = _skyline(trace, masks, scale, shape) if shape is not None else None
    off = [r for r in rows if r.get("off")] + [r for r in regions if r.get("off")]
    return {"schema": SCHEMA, "image": [w, h], "mask_size": list(mask_size) if mask_size else None,
            "match_iou": MATCH_IOU, "instances": rows, "regions": regions, "skyline": skyline,
            "summary": {"instances": len(rows), "measured": sum(1 for r in rows if "off" in r),
                        "off": [r.get("instance") or r.get("region") for r in off],
                        "unbuilt": [r["instance"] for r in rows if r.get("built") is False]}}


def _in_front(masks, box, scale, shape):
    """Which entities own the traced box's pixels when the instance itself does not."""
    mh, mw = shape
    u0, v0 = max(0, int(box[0] * scale[0])), max(0, int(box[1] * scale[1]))
    u1, v1 = min(mw, max(u0 + 1, int(box[2] * scale[0]))), min(mh, max(v0 + 1, int(box[3] * scale[1])))
    area = max(1, (u1 - u0) * (v1 - v0))
    owners = []
    for key, mask in masks.items():
        count = np.count_nonzero(mask[v0:v1, u0:u1])
        if count:
            owners.append((count / area, key))
    owners.sort(reverse=True)
    return [{"entity": key, "fraction": round(f, 3)} for f, key in owners[:4]]


def _strip_polygon(points, widths):
    """A strip's outline in pixels: its centreline offset by half its traced width on both sides."""
    if len(widths) != len(points) or len(points) < 2:
        return points
    left, right = [], []
    for i, p in enumerate(points):
        a = points[max(0, i - 1)]
        b = points[min(len(points) - 1, i + 1)]
        d = b - a
        n = np.array([-d[1], d[0]]) / max(1e-9, float(np.hypot(*d)))
        left.append(p + n * widths[i] / 2)
        right.append(p - n * widths[i] / 2)
    return np.asarray(left + right[::-1])


def _polygon_mask(points, image_size, shape):
    w, h = image_size
    mh, mw = shape
    image = Image.new("L", (mw, mh))
    ImageDraw.Draw(image).polygon([(float(x) * mw / w, float(y) * mh / h) for x, y in points], fill=1)
    return np.asarray(image, dtype=bool)


def _skyline(trace, masks, scale, shape):
    """Rendered top edge against the traced crest, at each traced crest column."""
    crest = sorted(trace.get("skyline") or [])
    if not crest or not masks:
        return None
    filled = np.zeros(shape, dtype=bool)
    for value in masks.values():
        filled |= value
    mh, mw = shape
    rows = []
    for u, v in crest:
        col = int(min(mw - 1, max(0, round(u * scale[0]))))
        hit = np.flatnonzero(filled[:, col])
        top = float(hit[0]) / scale[1] if len(hit) else None
        rows.append({"u": u, "traced_v": v, "rendered_v": None if top is None else round(top, 1),
                     "delta_px": None if top is None else round(top - v, 1)})
    deltas = [abs(r["delta_px"]) for r in rows if r["delta_px"] is not None]
    return {"points": rows, "median_abs_delta_px": round(float(np.median(deltas)), 1) if deltas else None}


# ------------------------------------------------------------------ presentation

def table(report, *, limit=60, only_off=False) -> str:
    """The report as plain text, worst first: what the builder reads after every change."""
    rows = [r for r in report["instances"] if "off" in r and (r.get("off") or not only_off)]

    def badness(r):
        if r.get("built") is False:
            return 1e9
        if "error_px" in r and r.get("tolerance_px"):
            return r["error_px"] / max(r["tolerance_px"], 1e-6)
        if "iou" in r:
            return (1 - r["iou"]) * 2
        if "coverage" in r:
            return (1 - r["coverage"]) * 2
        return 0.0

    rows.sort(key=badness, reverse=True)
    s = report["summary"]
    lines = [f"alignment: {len(s['off'])} off of {s['measured']} measured "
             f"({len(s['unbuilt'])} traced instances have no built geometry)", ""]
    lines.append(f"{'instance':34} {'kind':10} {'off':4} measure")
    for r in rows[:limit]:
        if "error_px" in r:
            measure = f"{r['anchor']} err {r['error_px']} px (tol {r.get('tolerance_px', '-')})"
            if "offset_px" in r:
                measure += f" offset {r['offset_px']}"
            if "top_offset_px" in r:
                measure += f" top {r['top_offset_px']:+}"
        elif "iou" in r:
            measure = f"IoU {r['iou']}"
            if r.get("offset_px"):
                measure += f" shift {r['offset_px']}"
            if r.get("corner_errors_px"):
                measure += " corners " + ",".join(f"{k}:{v}" for k, v in r["corner_errors_px"].items())
        elif "coverage" in r:
            measure = f"fills {r['coverage']:.0%} of traced box ({r['inside_fraction']:.0%} inside)"
        else:
            measure = r.get("why") or r.get("measured", "")
        if r.get("in_front"):
            measure += " | in front: " + ", ".join(f"{o['entity']} {o['fraction']:.0%}" for o in r["in_front"][:2])
        lines.append(f"{r['instance'][:34]:34} {r['kind'][:10]:10} {'OFF' if r.get('off') else 'ok':4} {measure}")
    if len(rows) > limit:
        lines.append(f"... {len(rows) - limit} more (see align.json)")
    if report["regions"]:
        lines += ["", "regions:"]
        for r in report["regions"]:
            lines.append(f"  {r['region']:30} {'OFF' if r['off'] else 'ok':4} fills {r['coverage']:.0%} of its "
                         f"unoccluded outline, {r['inside_fraction']:.0%} inside" +
                         ("" if r["built"] else " (no meshes named after it)"))
    if report.get("skyline"):
        sky = report["skyline"]
        lines += ["", f"skyline: median |rendered - traced| {sky['median_abs_delta_px']} px over "
                      f"{len(sky['points'])} crest points"]
    return "\n".join(lines)


def overlay(report, gt: Image.Image, *, box=None, max_side=1100) -> Image.Image:
    """GT dimmed, traced evidence green, built geometry red, a line joining each pair; `off` in yellow."""
    w, h = report["image"]
    base = gt.convert("RGB").resize((w, h))
    image = Image.blend(base, Image.new("RGB", (w, h), "black"), 0.35)
    draw = ImageDraw.Draw(image)
    for r in report["instances"]:
        colour = (255, 220, 0) if r.get("off") else (0, 230, 90)
        if r.get("traced_box"):
            draw.rectangle(r["traced_box"], outline=(0, 230, 90), width=2)
        if r.get("built_box"):
            draw.rectangle(r["built_box"], outline=(255, 70, 60), width=2)
        if "traced_px" in r and "built_px" in r and r["anchor"] == "base":
            t, b = r["traced_px"], r["built_px"]
            draw.ellipse([t[0] - 4, t[1] - 4, t[0] + 4, t[1] + 4], outline=(0, 230, 90), width=2)
            draw.ellipse([b[0] - 4, b[1] - 4, b[0] + 4, b[1] + 4], outline=(255, 70, 60), width=2)
            draw.line([tuple(t), tuple(b)], fill=colour, width=2)
        if r.get("anchor") == "ends" and "built_px" in r:
            for t, b in zip(r["traced_px"], r["built_px"]):
                draw.line([tuple(t), tuple(b)], fill=colour, width=2)
        anchor = r.get("traced_px") or [0, 0]
        label_at = r.get("traced_box") or (anchor[0] if isinstance(anchor[0], list) else anchor)
        if r.get("off"):
            draw.text((label_at[0] + 3, label_at[1] + 2), r["instance"], fill=(255, 220, 0))
    sky = report.get("skyline")
    if sky:
        traced = [(p["u"], p["traced_v"]) for p in sky["points"]]
        rendered = [(p["u"], p["rendered_v"]) for p in sky["points"] if p["rendered_v"] is not None]
        if len(traced) > 1:
            draw.line(traced, fill=(0, 230, 90), width=2)
        if len(rendered) > 1:
            draw.line(rendered, fill=(255, 70, 60), width=2)
    if box is not None:
        image = image.crop(tuple(int(round(c)) for c in box))
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


# ------------------------------------------------------------------ colour

#: CIE76 difference at which two colours read as clearly different at a glance (the usual guide: ~2 is
#: just noticeable, ~10 is plainly different). Below it the photograph itself does not separate them.
CLEARLY_DIFFERENT = 10.0
#: Pixels two groups must share along their boundary to count as neighbours.
NEIGHBOUR_PX = 20


def lab(rgb) -> np.ndarray:
    """sRGB (0-255, ... x 3) to CIE Lab (D65)."""
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def colour(masks: dict, render: Image.Image, photo: Image.Image) -> dict:
    """Do the built world's groups (items, regions, terrain) keep the photograph's colour differences?

    Every visible group of meshes (`<group>/...`) is read at the pixels it owns in the GT render: its
    mean colour in the render and, at the same pixels, in the photograph. Two neighbouring groups that
    the photograph shows clearly different (CIE76 >= CLEARLY_DIFFERENT) must stay apart in the render
    by at least half that difference; otherwise the pair is `indistinct` and must be fixed or accepted
    with a reason. Per-group colour error is reported, not gated (lighting and material change it).
    """
    first = next(iter(masks.values()))
    h, w = first.shape
    shot = np.asarray(render.convert("RGB").resize((w, h)), float)
    gt = np.asarray(photo.convert("RGB").resize((w, h)), float)
    groups: dict = {}
    for key, mask in masks.items():
        name = key.split("/")[0]
        groups[name] = groups[name] | mask if name in groups else mask.copy()
    labels = np.zeros((h, w), dtype=np.int32)
    names = sorted(groups)
    rows = {}
    for i, name in enumerate(names):
        m = groups[name]
        labels[m] = i + 1
        if m.sum() < max(20, 0.001 * w * h):
            continue
        rows[name] = {"pixels": int(m.sum()), "gt": lab(gt[m].mean(0)), "render": lab(shot[m].mean(0)),
                      "gt_rgb": gt[m].mean(0), "render_rgb": shot[m].mean(0)}
    shared: dict = {}
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        edge = (a != b) & (a > 0) & (b > 0)
        for x, y in zip(a[edge], b[edge]):
            pair = (min(x, y), max(x, y))
            shared[pair] = shared.get(pair, 0) + 1
    pairs = []
    for (x, y), count in shared.items():
        na, nb = names[x - 1], names[y - 1]
        if count < NEIGHBOUR_PX or na not in rows or nb not in rows:
            continue
        gt_d = float(np.linalg.norm(rows[na]["gt"] - rows[nb]["gt"]))
        render_d = float(np.linalg.norm(rows[na]["render"] - rows[nb]["render"]))
        pair = {"pair": f"{na}|{nb}", "shared_px": int(count), "gt_delta": round(gt_d, 1),
                "render_delta": round(render_d, 1)}
        pair["indistinct"] = gt_d >= CLEARLY_DIFFERENT and render_d < 0.5 * gt_d
        pairs.append(pair)
    pairs.sort(key=lambda p: (not p["indistinct"], p["render_delta"] - 0.5 * p["gt_delta"]))
    table_rows = sorted(({"group": n, "pixels": r["pixels"],
                          "gt_hex": "#%02x%02x%02x" % tuple(int(v) for v in r["gt_rgb"]),
                          "render_hex": "#%02x%02x%02x" % tuple(int(v) for v in r["render_rgb"]),
                          "delta": round(float(np.linalg.norm(r["gt"] - r["render"])), 1)}
                         for n, r in rows.items()), key=lambda r: -r["delta"])
    return {"groups": table_rows, "pairs": pairs, "indistinct": [p["pair"] for p in pairs if p["indistinct"]],
            "clearly_different": CLEARLY_DIFFERENT}


def colour_table(report, limit=20) -> str:
    c = report.get("colour")
    if not c:
        return ""
    lines = [f"colour: {len(c['indistinct'])} neighbouring pairs the photograph separates but the render does not",
             f"  {'pair':40} {'GT dE':>6} {'render dE':>9}"]
    for p in c["pairs"][:limit]:
        lines.append(f"  {p['pair'][:40]:40} {p['gt_delta']:6} {p['render_delta']:9}" +
                     ("   INDISTINCT" if p["indistinct"] else ""))
    lines.append(f"  {'group':24} {'GT':8} {'render':8} dE")
    for g in c["groups"][:limit]:
        lines.append(f"  {g['group'][:24]:24} {g['gt_hex']:8} {g['render_hex']:8} {g['delta']}")
    return "\n".join(lines)
