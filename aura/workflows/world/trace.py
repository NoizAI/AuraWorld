"""Validate the image measurements that anchor reconstructed scene geometry."""
from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...scene.subjects import GENERIC
from .measure import Ground, Measure, fit_box

SCOPES = ("observed", "inferred", "declared_completion", "background")
INSTANCE_KINDS = ("upright", "mound", "box", "segment", "point", "metric")
CORNERS = [x + y + z for x in "lr" for y in "fb" for z in "gt"]
NEAR_FLAT = 3.0               # meters around the GT camera kept level (the camera stands there)

_PX = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_M2 = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_PTS = {"type": "array", "items": _PX, "minItems": 2, "maxItems": 64}
_COLOR = {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"}
_ATTR = {"type": "object", "additionalProperties": {"type": ["number", "string", "boolean", "array"]},
         "description": "Free values for the scene program (e.g. extra pixel points, tier counts, cover fraction)"}

INSTANCE = {
    "type": "object", "additionalProperties": False, "required": ["id", "kind"],
    "properties": {
        "id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9-]{0,47}$", "description": "unique within the item, e.g. 'i01'"},
        "kind": {"type": "string", "enum": list(INSTANCE_KINDS)},
        "u": {"type": "number", "description": "upright/point: image column (px)"},
        "v": {"type": "number", "description": "point: image row of the ground contact (px)"},
        "v_base": {"type": "number", "description": "upright: row where it meets the ground (estimate if hidden)"},
        "base_hidden": {"type": "boolean", "description": "upright/point: the ground contact is hidden by something "
                                                          "in front, so v_base is an estimate (e.g. from nearby "
                                                          "visible ground)"},
        "v_top": {"type": "number", "description": "upright: row of its top, omit if outside the frame"},
        "width_px": {"type": "number", "description": "upright: width in px at mid height"},
        "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                "description": "mound: image box [u0, v0, u1, v1]; v1 is the contact row"},
        "on": {"type": "string", "enum": ["ground", "water"], "description": "mound/upright/point support"},
        "support_z": {"type": "number", "description": "Height of a measured support plane in metres relative to the GT camera"},
        "corners": {"type": "object", "additionalProperties": False,
                    "properties": {k: _PX for k in CORNERS},
                    "description": "box: visible corners in px; keys l|r (its left/right), f|b (front, the side "
                                   "facing the camera / back), g|t (ground/top), e.g. lfg, rft"},
        "a": _PX, "b": _PX,
        "position": _M2, "size": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "yaw": {"type": "number"},
        "attributes": _ATTR,
    },
}

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["title", "style", "camera", "terrain", "regions", "items", "sites", "backdrop", "rules", "visibility_regions", "open_regions"],
    "properties": {
        "title": {"type": "string", "minLength": 3, "maxLength": 120},
        "style": {"type": "string", "minLength": 10, "maxLength": 400},
        "camera": {"type": "object", "additionalProperties": False,
                   "required": ["horizontal_fov", "horizon_row", "eye_height", "evidence"],
                   "properties": {
                       "horizontal_fov": {"type": "number", "minimum": 20, "maximum": 120},
                       "horizon_row": {"type": "number", "description": "row (px) of the true horizon (eye level)"},
                       "eye_height": {"type": "number", "minimum": 0.3, "maximum": 40},
                       "evidence": {"type": "string", "maxLength": 800}}},
        "scale_checks": {"type": "array", "maxItems": 8, "items": {
            "type": "object", "additionalProperties": False, "required": ["label", "u", "v_base", "v_top", "height"],
            "properties": {"label": {"type": "string"}, "u": {"type": "number"}, "v_base": {"type": "number"},
                           "v_top": {"type": "number"}, "height": {"type": "number"}}}},
        "terrain": {"type": "object", "additionalProperties": False, "required": ["extent", "rolling", "features"],
                    "properties": {
                        "extent": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                                   "description": "[x0, x1, y0, y1] meters; must contain the camera and reach "
                                                  "behind it"},
                        "rolling": {"type": "number", "minimum": 0, "maximum": 2},
                        "features": {"type": "array", "maxItems": 16, "items": {
                            "type": "object", "additionalProperties": False, "required": ["kind", "label"],
                            "properties": {
                                "kind": {"type": "string", "enum": ["channel", "rise", "slope"]},
                                "label": {"type": "string"},
                                "points": {"type": "array", "items": _PX, "maxItems": 64},
                                "extend": {"type": "array", "items": _M2, "maxItems": 32},
                                "width": {"type": "number"}, "depth": {"type": "number"},
                                "height": {"type": "number"}, "falloff": {"type": "number"},
                                "direction": {"type": "number",
                                              "description": "slope: deg, 0 = rising into the photo (+Y), "
                                                             "90 = rising to the right (+X), -90 = to the left"},
                                "start": {"type": "number", "description": "slope: meters from the camera"},
                                "grade": {"type": "number", "description": "slope: rise per meter (0.2 = 20 %)"}}}}}},
        "regions": {"type": "array", "maxItems": 16, "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "label", "kind", "surface", "points"],
            "properties": {
                "id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9-]{0,47}$"}, "label": {"type": "string"},
                "kind": {"type": "string", "enum": ["strip", "area"]},
                "surface": {"type": "string", "enum": ["ground", "water"]},
                "points": _PTS, "extend": {"type": "array", "items": _M2, "maxItems": 32},
                "widths_px": {"type": "array", "items": {"type": "number"}, "maxItems": 64},
                "extend_widths": {"type": "array", "items": {"type": "number"}, "maxItems": 32,
                                  "description": "Optional widths of unseen extension points in meters; omitted "
                                                 "values continue the nearest measured endpoint width"},
                "drop": {"type": "number", "description": "water: surface below the floor (m)"},
                "color": _COLOR}}},
        "items": {"type": "array", "minItems": 1, "maxItems": 120, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["id", "label", "salient", "scope", "count", "evidence", "instances"],
            "properties": {
                "id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9-]{0,47}$",
                       "description": "lowercase-hyphen, e.g. 'fence-post'"}, "label": {"type": "string"},
                "representation": {"type": "string", "enum": ["individual", "aggregate"],
                                   "description": "individual: exact discrete identities; aggregate: count and instances "
                                                  "refer to coarse envelopes, never the population inside them"},
                "salient": {"type": "boolean"}, "scope": {"type": "string", "enum": list(SCOPES)},
                "count": {"type": "integer", "minimum": 1}, "evidence": {"type": "string", "maxLength": 600},
                "color": _COLOR, "attributes": _ATTR,
                "instances": {"type": "array", "minItems": 1, "maxItems": 400, "items": INSTANCE}}}},
        "focus_regions": {"type": "array", "maxItems": 12, "items": {
            "type": "object", "required": ["id", "box"], "additionalProperties": False,
            "properties": {"id": {"type": "string"}, "box": {"type": "array", "items": {"type": "number"},
                           "minItems": 4, "maxItems": 4}}}},
        "assembly_relations": {"type": "array", "maxItems": 24, "items": {
            "type": "object", "required": ["id", "kind", "a", "b", "tolerance_deg"],
            "properties": {"id": {"type": "string"}, "kind": {"enum": ["parallel"]},
                           "a": {"type": "string"}, "b": {"type": "string"},
                           "tolerance_deg": {"type": "number", "minimum": 0, "maximum": 45}},
            "description": "Optional scene-supplied parallel XY axes of two entity ID prefixes. "
                           "Declare only when the GT supports that relationship."}},
        "open_regions": {"type": "array", "maxItems": 24, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["id", "points", "excluded_items", "max_fraction"],
            "properties": {"id": {"type": "string"},
                           "points": {"type": "array", "items": _PX, "minItems": 3, "maxItems": 32},
                           "excluded_items": {"type": "array", "items": {"type": "string"}},
                           "max_fraction": {"type": "number", "minimum": 0, "maximum": 1}},
            "description": "GT open sightline polygons that must not be filled by specified item IDs. Exclude actual GT foreground occluders from these polygons."}},
        "visibility_regions": {"type": "array", "maxItems": 24, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["id", "item", "instance", "points", "min_fraction"],
            "properties": {"id": {"type": "string"}, "item": {"type": "string"},
                           "instance": {"type": "string"},
                           "points": {"type": "array", "items": _PX, "minItems": 3, "maxItems": 32},
                           "min_fraction": {"type": "number", "minimum": 0.1, "maximum": 1.0}},
            "description": "GT pixels visibly INSIDE an important instance, excluding existing occluders. "
                           "The rendered instance must occupy at least min_fraction of this polygon."}},
        "subject": {"type": ["object", "null"], "additionalProperties": False,
                    "required": ["kind", "label", "u", "v_base", "v_top", "facing"],
                    "properties": {"kind": {"type": "string", "enum": list(GENERIC)}, "label": {"type": "string"},
                                   "u": {"type": "number"}, "v_base": {"type": "number"}, "v_top": {"type": "number"},
                                   "facing": {"type": "number", "description": "deg; 0 = away from the camera (+Y), "
                                                                             "90 = toward the image left"}}},
        "sites": {"type": "array", "minItems": 2, "maxItems": 12, "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"u": {"type": "number"}, "v": {"type": "number"}, "x": {"type": "number"},
                           "y": {"type": "number"}}}},
        "skyline": {"type": "array", "items": _PX, "maxItems": 48,
                    "description": "distant ridge crest in px, left to right (optional)"},
        "backdrop": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "rules": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
        "notes": {"type": "string"},
    },
}


def conforms(value, schema, where="trace", limit=40) -> list[str]:
    """Problems of `value` against the JSON-schema subset these schemas use (no external validator).

    A trace used to arrive through the agent CLI's structured output, which enforced `SCHEMA`; in the
    world workspace the builder writes `trace.json` with its own tools, so the harness checks the same
    schema here: types, required and unknown keys, enums, patterns, lengths, item counts and ranges.
    """
    import re
    problems: list[str] = []

    def kind_ok(v, t):
        types = t if isinstance(t, list) else [t]
        for name in types:
            if name == "object" and isinstance(v, dict) or name == "array" and isinstance(v, list) or \
                    name == "string" and isinstance(v, str) or name == "boolean" and isinstance(v, bool) or \
                    name == "null" and v is None or \
                    name == "integer" and isinstance(v, int) and not isinstance(v, bool) or \
                    name == "number" and isinstance(v, (int, float)) and not isinstance(v, bool):
                return True
        return False

    def walk(v, s, path):
        if len(problems) >= limit:
            return
        if "type" in s and not kind_ok(v, s["type"]):
            problems.append(f"{path}: expected {s['type']}, found {type(v).__name__}")
            return
        if "enum" in s and v not in s["enum"]:
            problems.append(f"{path}: {v!r} is not one of {s['enum']}")
        if isinstance(v, str):
            if "pattern" in s and not re.search(s["pattern"], v):
                problems.append(f"{path}: {v!r} does not match {s['pattern']}")
            if len(v) < s.get("minLength", 0) or len(v) > s.get("maxLength", 1 << 30):
                problems.append(f"{path}: length {len(v)} outside [{s.get('minLength', 0)}, "
                                f"{s.get('maxLength', '-')}]")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if "minimum" in s and v < s["minimum"] or "maximum" in s and v > s["maximum"]:
                problems.append(f"{path}: {v} outside [{s.get('minimum', '-')}, {s.get('maximum', '-')}]")
        if isinstance(v, list):
            if len(v) < s.get("minItems", 0) or len(v) > s.get("maxItems", 1 << 30):
                problems.append(f"{path}: {len(v)} entries outside [{s.get('minItems', 0)}, "
                                f"{s.get('maxItems', '-')}]")
            if isinstance(s.get("items"), dict):
                for i, item in enumerate(v):
                    walk(item, s["items"], f"{path}[{i}]")
        if isinstance(v, dict):
            props = s.get("properties", {})
            for key in s.get("required", []):
                if key not in v:
                    problems.append(f"{path}: missing {key!r}")
            for key, item in v.items():
                if key in props:
                    walk(item, props[key], f"{path}.{key}")
                elif s.get("additionalProperties") is False:
                    problems.append(f"{path}: unknown key {key!r}")
                elif isinstance(s.get("additionalProperties"), dict):
                    walk(item, s["additionalProperties"], f"{path}.{key}")

    walk(value, schema, where)
    return problems


def auto_focus_regions(trace, image_size, limit=3):
    """Choose a few important structured instances for bounded local visual inspection."""
    if trace.get("focus_regions"):
        return trace["focus_regions"][:limit]
    if "visibility_regions" not in trace:
        return []  # Legacy inputs retain their reporting contract.
    w, h = image_size
    candidates = []
    for item in trace["items"]:
        if not item["salient"] or item["scope"] == "background" or item.get("representation") == "aggregate":
            continue
        for inst in item["instances"]:
            if inst["kind"] not in ("box", "segment"):
                continue
            box = _instance_box(inst)
            if not box:
                continue
            x0, y0, x1, y1 = box
            dx, dy = x1 - x0, y1 - y0
            pad = max(20, .5 * max(dx, dy))
            bounds = [max(0, x0-pad), max(0, y0-pad), min(w, x1+pad), min(h, y1+pad)]
            candidates.append((inst["kind"] == "box", dx * dy, {"id": item["id"] + "-" + inst["id"], "box": bounds}))
    return [row[2] for row in sorted(candidates, key=lambda row: (row[0], row[1]), reverse=True)[:limit]]


def _ident(value):
    return isinstance(value, str) and value and all(c.islower() or c.isdigit() or c == "-" for c in value) \
        and value[0].isalnum() and len(value) <= 48


def check(trace, image_size):
    """Problems the JSON schema cannot express (identifiers, ranges, completeness)."""
    w, h = image_size
    problems, seen = [], set()
    cam = trace["camera"]
    if not 0 < cam["horizon_row"] < 2 * h and not -h < cam["horizon_row"] <= 0:
        problems.append(f"camera.horizon_row {cam['horizon_row']} is far outside the image")
    ext = trace["terrain"]["extent"]
    if not (ext[0] < -NEAR_FLAT and ext[1] > NEAR_FLAT and ext[2] < -NEAR_FLAT and ext[3] > 10):
        problems.append("terrain.extent must contain the camera with room behind it (x0 < -3 < 3 < x1, y0 < -3, "
                        "y1 > 10)")

    def inside(p, what):
        if not (-0.05 * w <= p[0] <= 1.05 * w and -0.05 * h <= p[1] <= 1.05 * h):
            problems.append(f"{what}: pixel {p} is outside the {w}x{h} image")

    for item in trace["items"]:
        if not _ident(item["id"]):
            problems.append(f"item id {item['id']!r} must be lowercase-hyphen")
        if item["id"] in seen:
            problems.append(f"duplicate item {item['id']}")
        seen.add(item["id"])
        ids = [i["id"] for i in item["instances"]]
        if len(ids) != len(set(ids)):
            problems.append(f"{item['id']}: duplicate instance ids")
        if item["salient"] and item["scope"] != "background" and item["count"] != len(item["instances"]):
            problems.append(f"{item['id']}: salient items trace every instance (count {item['count']} vs "
                            f"{len(item['instances'])} instances)")
        for inst in item["instances"]:
            where = f"{item['id']}/{inst['id']}"
            kind = inst["kind"]
            need = {"upright": ("u", "v_base"), "mound": ("box",), "box": ("corners",), "segment": ("a", "b"),
                    "point": ("u", "v"), "metric": ("position",)}[kind]
            missing = [k for k in need if k not in inst]
            if missing:
                problems.append(f"{where}: {kind} needs {missing}")
                continue
            if kind == "metric" and item["scope"] == "observed":
                problems.append(f"{where}: observed items are traced in pixels, not placed by meters")
            if "support_z" in inst:
                if kind == "metric" or item["scope"] == "background":
                    problems.append(f"{where}: support_z requires a foreground contact pixel")
                if "on" in inst or not math.isfinite(inst["support_z"]):
                    problems.append(f"{where}: use one finite support_z or an on surface, not both")
            if kind == "box" and len(inst["corners"]) < 4:
                problems.append(f"{where}: a box needs at least four visible corners")
            if kind == "mound":
                u0, v0, u1, v1 = inst["box"]
                if not (u1 > u0 and v1 > v0):
                    problems.append(f"{where}: box must be [u0, v0, u1, v1] with u1 > u0, v1 > v0")
            for key in ("a", "b"):
                if key in inst:
                    inside(inst[key], where)
            for p in (inst.get("corners") or {}).values():
                inside(p, where)
            if kind in ("upright", "point"):
                inside([inst["u"], inst.get("v_base", inst.get("v"))], where)
    if "visibility_regions" in trace and not trace["visibility_regions"] and any(
            i["salient"] and i["scope"] != "background" and i.get("representation", "individual") == "individual"
            for i in trace["items"]):
        problems.append("visibility_regions: provide GT visible-interior evidence for the main individual anchors")
    for region in trace.get("focus_regions", []):
        u0, v0, u1, v1 = region["box"]
        if not (0 <= u0 < u1 <= w and 0 <= v0 < v1 <= h):
            problems.append(f"focus region {region['id']}: invalid image bounds")
    for relation in trace.get("assembly_relations", []):
        if relation.get("kind") != "parallel" or not 0 <= relation.get("tolerance_deg", -1) <= 45:
            problems.append(f"assembly relation {relation.get('id')}: invalid kind/tolerance")
    region_ids = set()
    by_item = {item["id"]: item for item in trace["items"]}
    for region in trace.get("visibility_regions", []):
        key = region.get("id")
        if not key or key in region_ids:
            problems.append("visibility_regions: missing or duplicate id")
        region_ids.add(key)
        item = by_item.get(region.get("item"), {})
        if region.get("instance") not in {i["id"] for i in item.get("instances", [])}:
            problems.append(f"visibility region {key}: unknown item/instance")
        if len(region.get("points", [])) < 3 or not 0.1 <= region.get("min_fraction", 0) <= 1:
            problems.append(f"visibility region {key}: needs a polygon and min_fraction in [0.1, 1]")
        for point in region.get("points", []):
            inside(point, f"visibility region {key}")
    for region in trace.get("open_regions", []):
        if len(region.get("points", [])) < 3 or not 0 <= region.get("max_fraction", -1) <= 1:
            problems.append(f"open region {region.get('id')}: invalid polygon or max_fraction")
        if set(region.get("excluded_items", [])) - set(by_item):
            problems.append(f"open region {region.get('id')}: unknown excluded item")
        for point in region.get("points", []):
            inside(point, f"open region {region.get('id')}")
    for region in trace["regions"]:
        if not _ident(region["id"]):
            problems.append(f"region id {region['id']!r} must be lowercase-hyphen")
        if region["kind"] == "strip" and len(region.get("widths_px", [])) != len(region["points"]):
            problems.append(f"region {region['id']}: a strip needs one widths_px entry per point")
        if region.get("extend") and region["kind"] == "strip" and region.get("extend_widths") and \
                len(region["extend_widths"]) != len(region["extend"]):
            problems.append(f"region {region['id']}: one extend_widths entry per extend point")
        if region["kind"] == "area" and len(region["points"]) + len(region.get("extend", [])) < 3:
            problems.append(f"region {region['id']}: an area needs three or more points")
    for feature in trace["terrain"]["features"]:
        if feature["kind"] in ("channel", "rise") and len(feature.get("points", [])) + \
                len(feature.get("extend", [])) < 2:
            problems.append(f"terrain feature {feature['label']}: needs points")
        if feature["kind"] == "channel" and not (feature.get("width") and feature.get("depth")):
            problems.append(f"terrain feature {feature['label']}: a channel needs width and depth")
    if not any(s.get("x") == 0 and s.get("y") == 0 for s in trace["sites"]):
        problems.append("sites must include the GT camera {x: 0, y: 0}")
    for s in trace["sites"]:
        if not (("u" in s and "v" in s) or ("x" in s and "y" in s)):
            problems.append(f"site {s} needs u/v (pixels) or x/y (meters)")
    return problems


# ------------------------------------------------------------------ measurement

def _seg_distance(p, pts):
    # This runs for each terrain sample. Avoid allocating arrays for two coordinates.
    x, y = p
    best = 1e9
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        t = ((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-12)
        t = min(1.0, max(0.0, t))
        best = min(best, math.hypot(x - (ax + t * dx), y - (ay + t * dy)))
    return best


def _poly_distance(p, poly):
    from ...world.kit import inside
    if inside(p[0], p[1], poly):
        return 0.0
    return _seg_distance(p, list(poly) + [poly[0]])


def _ground_points(camera, points, surface, extend=()):
    """Pixels -> ground points on `surface(x, y)` (ray marching); pixels that miss it are returned too."""
    out, missing = [], []
    for u, v in points:
        d = camera.ray([u / camera.w, v / camera.h])
        hit, t = None, 0.3
        while t < 3000:
            t1 = t * 1.01 + 0.02
            if d[2] * t1 <= surface(d[0] * t1, d[1] * t1):
                hit = d * t1
                break
            t = t1
        if hit is None:
            missing.append([u, v])
        else:
            out.append([float(hit[0]), float(hit[1])])
    return out + [list(map(float, e)) for e in extend], missing


def _slope(f, x, y):
    a = math.radians(f.get("direction", 0.0))           # 0 = +Y (into the photo), 90 = +X (right)
    along = x * math.sin(a) + y * math.cos(a)
    rise = f.get("grade", 0.1) * max(0.0, along - f.get("start", 30.0))
    return min(rise, f["height"]) if f.get("height") else rise


def anchors(trace, camera):
    """Ground points fixed by objects of known height (scale checks): their column, base row and top row give
    the object's horizontal range and the height of the ground under it, independent of any terrain guess."""
    out = []
    for s in trace.get("scale_checks", []):
        db = camera.ray([s["u"] / camera.w, s["v_base"] / camera.h])
        dt = camera.ray([s["u"] / camera.w, s["v_top"] / camera.h])
        kb, kt = db[2] / math.hypot(db[0], db[1]), dt[2] / math.hypot(dt[0], dt[1])
        if kt - kb <= 1e-6:
            continue
        r = s["height"] / (kt - kb)
        if not 0.5 < r < 2000:
            continue
        horiz = np.array([db[0], db[1]]) / math.hypot(db[0], db[1])
        out.append({"label": s["label"], "x": float(horiz[0] * r), "y": float(horiz[1] * r), "z": float(kb * r),
                    "range": float(r)})
    return out


def _anchor_surface(points, floor):
    """Height above the floor through the anchors: the camera stands on level ground (0 under it); with the
    anchors, a least-squares plane plus a smooth inverse-distance residual, so every anchor is met exactly."""
    pts = [(0.0, 0.0, 0.0)] + [(a["x"], a["y"], a["z"] - floor) for a in points]
    A = np.array([[1.0, x, y] for x, y, _ in pts])
    z = np.array([h for _, _, h in pts])
    weights = np.array([3.0] + [1.0] * len(points))             # the camera's own ground counts more
    if len(pts) >= 3:
        coef, *_ = np.linalg.lstsq(A * weights[:, None], z * weights, rcond=None)
    else:
        coef = np.array([float(np.average(z, weights=weights)), 0.0, 0.0])
    grade = math.hypot(coef[1], coef[2])
    if grade > 0.35:                                            # never steeper than 35 % on average
        coef[1:] *= 0.35 / grade
    residual = [(x, y, h - (coef[0] + coef[1] * x + coef[2] * y)) for x, y, h in pts]

    def surface(x, y):
        """Plane plus an interpolating inverse-distance residual: exact at every anchor, smooth between them,
        and fading back to the plane far from all of them."""
        plane = coef[0] + coef[1] * x + coef[2] * y
        num, den, near = 0.0, 0.0, 1e9
        for ax, ay, dz in residual:
            d2 = (x - ax) ** 2 + (y - ay) ** 2
            if d2 < 1e-10:
                return plane + dz
            w = 1.0 / d2 ** 1.5
            num += w * dz
            den += w
            near = min(near, d2)
        fade = 1.0 / (1.0 + near / 400.0)                # beyond ~20 m from every anchor, back to the plane
        return plane + fade * num / den
    surface.reach = max([math.hypot(a["x"], a["y"]) for a in points] or [0.0])
    return surface


def _below_sight_lines(relief, points, floor, margin=0.1):
    """`relief` lowered wherever it would rise above the sight line to a visible object's base.

    Each anchor's base is seen in the photograph, so the ground between the camera and it lies below that
    line; within a corridor around the line (widening with distance) the terrain is capped at the line."""
    rays = [np.array([a["x"], a["y"], a["z"] - floor]) for a in points]

    def clamped(x, y):
        z = relief(x, y)
        for d in rays:
            r2 = d[0] ** 2 + d[1] ** 2
            t = (x * d[0] + y * d[1]) / r2
            if not 0.0 < t < 1.0:
                continue
            off = math.hypot(x - t * d[0], y - t * d[1])
            width = 1.0 + 0.06 * math.sqrt(r2) * t
            if off >= width:
                continue
            cap = t * d[2] + (1 - t) * 0.0 - margin * t      # the line from the camera's ground to the base
            if z > cap:
                w = 1 - (off / width) ** 2
                z = z * (1 - w) + cap * w
        return z
    return clamped


def _occluder(camera, relief, floor, anchor):
    """How far the terrain rises above the line of sight to an anchor before reaching it (None if clear)."""
    d = np.array([anchor["x"], anchor["y"], anchor["z"]])
    worst = 0.0
    for t in np.linspace(0.15, 0.95, 33):
        q = d * t
        if math.hypot(q[0], q[1]) < NEAR_FLAT:
            continue
        worst = max(worst, floor + relief(q[0], q[1]) - q[2])
    return worst if worst > 0.05 else None


def _water_beds(trace, camera, floor, relief, points=(), depth=0.35):
    """`relief` cut down under every water region: inside its outline (an area) or along its center line within
    half its width (a strip), the ground lies `depth` below the water surface, with a 1.5 m bank around it.
    Water outlines are measured on the water plane, so the bed always lies under the traced water."""
    beds = []
    for r in trace["regions"]:
        if r["surface"] != "water":
            continue
        level = -float(r.get("drop", 0.3))                        # water surface, relative to the floor
        pts = []
        for u, v in r["points"]:
            q = camera.at_height([u / camera.w, v / camera.h], floor + level)
            if q is not None:
                pts.append((float(q[0]), float(q[1])))
        pts += [tuple(map(float, e)) for e in r.get("extend", [])]
        if r["kind"] == "area" and len(pts) >= 3:
            beds.append(("area", pts, level, None))
        elif r["kind"] == "strip" and len(pts) >= 2:
            widths = []
            for i, (u, v) in enumerate(r["points"]):
                q = camera.at_height([u / camera.w, v / camera.h], floor + level)
                if q is not None:
                    widths.append(r["widths_px"][i] * float((camera.R.T @ q)[1]) / camera.f)
            widths += list(map(float, r.get("extend_widths", [])))
            beds.append(("strip", pts, level, max(widths or [2.0])))
    if not beds:
        return relief
    pinned = [(a["x"], a["y"]) for a in points]
    bounds = []
    for _, pts, _, width in beds:
        pad = 1.5 + (width or 0.0) / 2
        x0, y0, x1, y1 = _bounds(pts)
        bounds.append((x0 - pad, y0 - pad, x1 + pad, y1 + pad))

    def carved(x, y):
        z = relief(x, y)
        for (kind, pts, level, width), (x0, y0, x1, y1) in zip(beds, bounds):
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            d = _poly_distance((x, y), pts) if kind == "area" else max(0.0, _seg_distance((x, y), pts) - width / 2)
            if d >= 1.5:
                continue
            bed = level - depth + (depth + 0.25) * (d / 1.5) ** 2     # rises to just above the water at the bank
            near = min([math.hypot(x - ax, y - ay) for ax, ay in pinned] or [9.0])
            keep = max(0.0, 1 - max(0.0, near - 0.8) / 1.2)           # known objects (scale checks) keep their ground
            z = min(z, bed) * (1 - keep) + z * keep
        return z
    return carved


def _relief(trace, camera, floor, points=()):
    """Height above the floor as a function of (x, y), and problems found while projecting features.

    The ground through the scale-check anchors is the base (`_anchor_surface`); traced slopes only shape the
    ground beyond the farthest anchor; channel and rise outlines are projected onto that ground and add local
    relief; gentle rolling is added last. The camera's own ground stays level.
    """
    problems = []
    amplitude = float(trace["terrain"]["rolling"])
    slopes = [f for f in trace["terrain"]["features"] if f["kind"] == "slope"]
    anchored = _anchor_surface(points, floor)

    def level(x, y):
        r = math.hypot(x, y)
        t = min(1.0, max(0.0, (r - NEAR_FLAT) / NEAR_FLAT))           # level where the camera stands
        return t * t * (3 - 2 * t)

    def beyond(x, y):
        """Slopes start where the anchors stop (they describe the far ground the anchors cannot reach)."""
        return sum(_slope({**f, "start": max(f.get("start", 30.0), anchored.reach)}, x, y) for f in slopes)

    anchor_xy = [(a["x"], a["y"]) for a in points]

    def pinned(x, y):
        """1 away from the anchors, 0 at each anchor: nothing but the anchor surface moves measured ground."""
        w = 1.0
        for ax, ay in anchor_xy:
            d2 = (x - ax) ** 2 + (y - ay) ** 2
            w *= d2 / (d2 + 9.0)                    # fades out within ~3 m of an anchor
        return w

    def base(x, y):
        rolling = amplitude * (0.6 * math.sin(0.35 * x + 0.2) * math.cos(0.27 * y) + 0.4 * math.sin(0.9 * x + 1.3 * y))
        return anchored(x, y) + (beyond(x, y) + rolling) * level(x, y) * pinned(x, y)

    terms, dropped = [], []
    for f in trace["terrain"]["features"]:
        if f["kind"] not in ("channel", "rise"):
            continue
        pts, missing = _ground_points(camera, f.get("points", []), lambda x, y: floor + base(x, y),
                                      f.get("extend", []))
        if missing:
            dropped.append(f"terrain feature {f['label']}: dropped outline points {missing[:4]} that do not meet "
                           "the ground (trace outlines on the ground, below the skyline)")
        if f["kind"] == "rise" and len(pts) >= 3:
            reach = max(math.hypot(px, py) for px, py in pts)
            if reach > 4 * min(math.hypot(px, py) for px, py in pts) + 20:
                dropped.append(f"terrain feature {f['label']}: its outline spans {reach:.0f} m of depth (part of it was "
                               "traced on the far hillside face); only the ground footprint is used")
                pts = [p for p in pts if math.hypot(*p) <= 4 * min(math.hypot(px, py) for px, py in pts) + 20]
        if len(pts) >= (2 if f["kind"] == "channel" else 3):
            terms.append((f, pts))
        elif f["kind"] == "rise":
            dropped.append(f"terrain feature {f['label']}: fewer than three outline points on the ground, ignored "
                           "(a hillside seen above the ground line belongs to `skyline` or a background item)")

    def relief(x, y):
        z = base(x, y)
        extra = 0.0
        for f, pts in terms:
            if f["kind"] == "channel":
                d = _seg_distance((x, y), pts)
                extra -= f["depth"] * max(0.0, 1 - (d / (f["width"] / 2 + 0.6)) ** 2)
            else:
                d = _poly_distance((x, y), pts)
                extra += f.get("height", 0.5) * max(0.0, 1 - d / max(f.get("falloff", 2.0), 1e-3))
        return z + extra * level(x, y) * pinned(x, y)
    relief.dropped = dropped
    relief.terms = terms
    return relief, problems


def _median_color(image, box):
    if image is None:
        return None
    w, h = image.size
    u0, v0, u1, v1 = (int(round(c)) for c in box)
    u0, u1 = max(0, min(u0, w - 1)), max(1, min(u1, w))
    v0, v1 = max(0, min(v0, h - 1)), max(1, min(v1, h))
    if u1 - u0 < 2 or v1 - v0 < 2:
        return None
    pixels = np.asarray(image.crop((u0, v0, u1, v1)).convert("RGB"), dtype=np.uint8).reshape(-1, 3)
    return "#%02x%02x%02x" % tuple(int(c) for c in np.median(pixels, axis=0))


def _core_box(box, keep=0.5):
    """The central part of a box (keep = fraction of each side): a box's edges are mostly something else."""
    u0, v0, u1, v1 = box
    du, dv = (u1 - u0) * (1 - keep) / 2, (v1 - v0) * (1 - keep) / 2
    return [u0 + du, v0 + dv, u1 - du, v1 - dv]


def _pixels(image, box):
    if image is None:
        return None
    w, h = image.size
    u0, v0, u1, v1 = (int(round(c)) for c in box)
    u0, u1 = max(0, min(u0, w - 1)), max(1, min(u1, w))
    v0, v1 = max(0, min(v0, h - 1)), max(1, min(v1, h))
    if u1 - u0 < 1 or v1 - v0 < 1:
        return None
    return np.asarray(image.crop((u0, v0, u1, v1)).convert("RGB"), dtype=np.uint8).reshape(-1, 3)


def _polygon_pixels(image, points, shrink=0.15):
    """Pixels inside a traced polygon, pulled in towards its centroid so its border is left out."""
    if image is None or len(points) < 3:
        return None
    pts = np.asarray(points, float)
    centre = pts.mean(0)
    inner = centre + (pts - centre) * (1 - shrink)
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in inner], fill=1)
    keep = np.asarray(mask, dtype=bool)
    if keep.sum() < 4:
        return None
    return np.asarray(image.convert("RGB"), dtype=np.uint8)[keep]


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(int(round(float(c))) for c in rgb)


def palette(pixels):
    """{low, mid, high} of a set of pixels: medians of their darkest, middle and brightest thirds by luminance.

    One median over a mixed region is the colour of nothing in it; three tiers keep what the region is
    made of (a lit face and a shaded one, a bright crest and a dark trough) so a builder can pick.
    """
    if pixels is None or len(pixels) < 3:
        return None
    lum = pixels @ np.array([0.2126, 0.7152, 0.0722])
    order = np.argsort(lum)
    thirds = np.array_split(pixels[order], 3)
    return {name: _hex(np.median(part, axis=0)) for name, part in zip(("low", "mid", "high"), thirds)}


def _instance_core(inst):
    """Where an instance's own colour is: a thin strip along an upright, the middle of anything boxed."""
    box = _instance_box(inst)
    if box is None:
        return None
    if inst["kind"] == "upright":
        u0, v0, u1, v1 = box
        return [inst["u"] - (u1 - u0) / 6, v0 + (v1 - v0) * 0.2, inst["u"] + (u1 - u0) / 6, v1 - (v1 - v0) * 0.1]
    if inst["kind"] == "segment":
        return box
    return _core_box(box)


def _instance_box(inst):
    """Image region of an instance, for color sampling and overlays."""
    if inst["kind"] == "mound":
        return inst["box"]
    if inst["kind"] == "upright":
        half = max(inst.get("width_px", 6) / 2, 2)
        top = inst.get("v_top", inst["v_base"] - 8 * half)
        return [inst["u"] - half, top, inst["u"] + half, inst["v_base"]]
    if inst["kind"] == "box":
        pts = np.asarray(list(inst["corners"].values()), float)
        return [*pts.min(0), *pts.max(0)]
    if inst["kind"] == "segment":
        pts = np.asarray([inst["a"], inst["b"]], float)
        return [pts[:, 0].min(), pts[:, 1].min() - 4, pts[:, 0].max(), pts[:, 1].max() + 4]
    return None


def measure_trace(trace, image_size, image=None, seed=0):
    """Metric layout for the scene program, and a report (problems, residuals, scale checks)."""
    w, h = image_size
    cam = trace["camera"]
    floor = -float(cam["eye_height"])
    problems = []
    probe = Measure(image_size, cam["horizontal_fov"], cam["horizon_row"], Ground.build([-1, 1, -1, 1], floor))
    ground_anchors = anchors(trace, probe.camera)
    relief, relief_problems = _relief(trace, probe.camera, floor, ground_anchors)
    problems += relief_problems
    terrain_notes = list(relief.dropped)
    hidden = []
    for a in ground_anchors:                    # a traced feature that would hide a known object's base
        blocked = _occluder(probe.camera, relief, floor, a)
        if blocked is not None:
            hidden.append(a)
            terrain_notes.append(f"a traced rise put ground {blocked:.2f} m above the sight line of "
                                 f"'{a['label']}' (its base is visible, so the ground there is lower); the terrain "
                                 "was lowered along that line - trace the rise around the raised ground only")
    if hidden:
        relief = _below_sight_lines(relief, ground_anchors, floor)
    relief = _water_beds(trace, probe.camera, floor, relief, ground_anchors)
    ext = trace["terrain"]["extent"]
    fine = [max(ext[0], -40), min(ext[1], 40), max(ext[2], -15), min(ext[3], 60)]
    ground = Ground.build(ext, floor, relief, fine=fine, step=0.5, coarse=2.5)
    m = Measure(image_size, cam["horizontal_fov"], cam["horizon_row"], ground)
    rng = random.Random(seed)

    salient = {i["id"] for i in trace["items"] if i["salient"]}
    unplaced, lifted = [], []

    def hit(u, v, where, level=None):
        """Ground point of a pixel; a miss is a problem for salient items, a warning for the rest."""
        try:
            return m.hit(u, v, level)
        except Exception as error:  # noqa: BLE001 - reported to the builder
            if where.split("/")[0] in salient or "/" not in where:
                problems.append(f"{where}: {error}")
            else:
                unplaced.append(f"{where}: {error}")
            return None

    report = {"camera": {"pitch_deg": round(m.pitch, 4), "focal_px": round(m.f, 2), "floor_z": floor},
              "terrain_notes": terrain_notes,
              "anchors": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items()}
                          for a in ground_anchors],
              "scale_checks": [], "residuals": {}, "warnings": []}
    bad_scale = []
    for s in trace.get("scale_checks", []):
        height = None
        try:
            height = m.upright(s["u"], s["v_base"], s["v_top"])[1]
        except Exception as error:  # noqa: BLE001
            problems.append(f"scale check {s['label']}: {error}")
        report["scale_checks"].append({"label": s["label"], "expected": s["height"],
                                       "measured": None if height is None else round(height, 3)})
        if height is not None and not 0.75 * s["height"] <= height <= 1.33 * s["height"]:
            bad_scale.append(f"{s['label']} measures {height:.2f} m (expected {s['height']} m)")
    if bad_scale and len(bad_scale) * 2 > len(trace.get("scale_checks", [])):
        blamed = [n for n in terrain_notes if "sight line" in n]
        cause = ("Traced terrain features rise in front of them (" + "; ".join(blamed[:3]) + "): a rise or channel "
                 "must be traced around the raised ground only, with a height that matches the photo."
                 if blamed else "Revise horizon_row / eye_height / horizontal_fov.")
        problems.append("the scale checks do not measure their known heights: " + "; ".join(bad_scale) + ". " + cause)
    elif bad_scale:
        report["warnings"] += [f"scale check {b}" for b in bad_scale]

    regions = {}
    for r in trace["regions"]:
        level = floor - float(r.get("drop", 0.3)) if r["surface"] == "water" else None
        pts, widths = [], []
        for i, (u, v) in enumerate(r["points"]):
            p = hit(u, v, f"region {r['id']}", level)
            if p is None:
                continue
            pts.append([round(float(p[0]), 3), round(float(p[1]), 3)])
            if r["kind"] == "strip":
                widths.append(round(m.size(r["widths_px"][i], p), 3))
        extensions = [list(map(float, e)) for e in r.get("extend", [])]
        if r["kind"] == "strip" and pts:
            explicit = r.get("extend_widths") or []
            if extensions and not explicit:
                report["warnings"].append(f"region {r['id']}: unobserved extension widths inferred from "
                                          "the nearest measured endpoint; GT widths unchanged")
            for index, point in enumerate(extensions):
                prepend = math.dist(point, pts[0]) < math.dist(point, pts[-1])
                width = float(explicit[index]) if explicit else widths[0 if prepend else -1]
                if prepend:
                    pts.insert(0, point); widths.insert(0, width)
                else:
                    pts.append(point); widths.append(width)
        else:
            pts += extensions
        regions[r["id"]] = {"label": r["label"], "kind": r["kind"], "surface": r["surface"], "points": pts,
                            "widths": widths, "level": level,
                            "color": r.get("color") or _region_color(image, r),
                            "gt_palette": palette(_region_pixels(image, r))}

    items = {}
    far = max(150.0, 1.5 * max(abs(v) for v in ext))
    water = next((g["level"] for g in regions.values() if g["surface"] == "water"), floor - 0.3)

    def support_level(instance):
        return water if instance.get("on") == "water" else instance.get("support_z")

    for item in trace["items"]:
        instances, core = [], []
        envelope_anchors = {}
        if item.get("representation") == "aggregate" and item["scope"] != "background":
            for candidate in item["instances"]:
                box = _instance_box(candidate)
                if box is None:
                    continue
                u, v = (box[0] + box[2]) / 2, box[3]
                if "support_z" in candidate and candidate["kind"] == "segment":
                    # The envelope includes padding below the contact pixels.
                    u, v = max((candidate["a"], candidate["b"]), key=lambda p: p[1])
                try:
                    envelope_anchors[candidate["id"]] = m.hit(u, v, support_level(candidate))
                except ValueError as error:
                    # Only an explicit support plane promises a visible contact.
                    if "support_z" in candidate:
                        problems.append(f"{item['id']}/{candidate['id']}: {error}")
        for inst in item["instances"]:
            where = f"{item['id']}/{inst['id']}"
            if item.get("representation") == "aggregate" and item["scope"] != "background" and inst["kind"] != "metric":
                box = _instance_box(inst)
                if box is not None:
                    anchor = envelope_anchors.get(inst["id"])
                    source = "support-ray" if "support_z" in inst else "ground-ray"
                    ranges = [math.hypot(p[0], p[1]) for p in envelope_anchors.values()]
                    distance = math.hypot(anchor[0], anchor[1]) if anchor is not None else \
                        (float(np.median(ranges)) if ranges else far)
                    if anchor is None:
                        source = "sibling-envelope" if ranges else "unconstrained-far-hint"
                        report["warnings"].append(f"{where}: population envelope has no visible ground contact; "
                                                  f"range is a {source}, not an exact placement")
                    u0, v0, u1, v1 = box
                    corners = [np.round(m.at_range(u, v, distance), 3).tolist()
                               for u,v in ((u0,v1),(u1,v1),(u1,v0),(u0,v0))]
                    instances.append({"id":inst["id"], "kind":"envelope", "box_px":list(box),
                                      "corners":corners, "range":round(distance,3), "range_source":source,
                                      "ground_anchor":np.round(anchor,3).tolist() if anchor is not None else None,
                                      "attributes":inst.get("attributes",{})})
                    core.append(_pixels(image, _core_box(box)))
                    continue
            if item["scope"] == "background" and inst["kind"] != "metric":
                # Distant scenery: its image outline at a far range on its own rays (a silhouette, no ground).
                box = _instance_box(inst)
                if box is None:
                    continue
                u0, v0, u1, v1 = box
                corners = [np.round(m.at_range(u, v, far), 2).tolist() for u, v in ((u0, v1), (u1, v1), (u1, v0),
                                                                                    (u0, v0))]
                # The crest: the skyline points over this box when traced, else its top edge.
                crest_px = sorted([p for p in (trace.get("skyline") or []) if u0 - 1 <= p[0] <= u1 + 1]) or \
                    [[u0, v0], [u1, v0]]
                crest = [np.round(m.at_range(u, v, far), 2).tolist() for u, v in crest_px]
                instances.append({"id": inst["id"], "kind": "silhouette", "range": far, "corners": corners,
                                  "crest": crest, "base_z": round(float(m.at_range(u0, v1, far)[2]), 2),
                                  "box_px": [round(c, 1) for c in box], "attributes": inst.get("attributes", {})})
                core.append(_pixels(image, _core_box(box)))
                continue
            level = support_level(inst)
            out = {"id": inst["id"], "kind": inst["kind"], "attributes": inst.get("attributes", {})}
            if inst["kind"] == "upright":
                use_ray = level is not None or inst["v_base"] > cam["horizon_row"] + 0.5
                p = hit(inst["u"], inst["v_base"], where, level) if use_ray else None
                if p is None and level is not None:
                    continue
                if p is None and inst["v_base"] <= cam["horizon_row"] + 0.5 and inst.get("width_px"):
                    # Base above the eye level: the ground rises there beyond what the terrain models. The trunk's
                    # pixel width and its kind's width (item attribute width_m, else 0.4 m) give its range; it
                    # stands on its own ray at that range, and the far ground is lifted to meet it.
                    true_w = float(item.get("attributes", {}).get("width_m", 0.4))
                    rng_m = m.f * true_w / float(inst["width_px"])
                    p = m.at_range(inst["u"], inst["v_base"], rng_m)
                    lifted.append((float(p[0]), float(p[1]), float(p[2])))
                    report["warnings"].append(f"{where}: base above the eye level; placed at {rng_m:.0f} m from its "
                                              f"width ({true_w} m) on rising ground")
                if p is None:
                    problems.append(f"{where}: base row {inst['v_base']} is above the eye level ({cam['horizon_row']})"
                                    " and it has no width_px to place it by") if item["salient"] else \
                        unplaced.append(f"{where}: base above the eye level")
                    continue
                out.update(base=np.round(p, 3).tolist(), range=round(math.hypot(p[0], p[1]), 2),
                           width=round(m.size(inst.get("width_px", 0), p), 3) if inst.get("width_px") else None)
                if "v_top" in inst:
                    top = m.at_range(inst["u"], inst["v_top"], math.hypot(p[0], p[1]))
                    out["height"] = round(float(top[2] - p[2]), 3)
            elif inst["kind"] == "mound":
                try:
                    fp = m.footprint(inst["box"], level)
                except Exception as error:  # noqa: BLE001
                    problems.append(f"{where}: {error}")
                    continue
                out.update({k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3))
                            for k, v in fp.items()})
            elif inst["kind"] == "box":
                fit = _fit_corners(m, inst, rng, where, problems)
                if fit is None:
                    continue
                out.update(fit)
                report["residuals"][where] = fit["rms_px"]
                attrs = inst.get("attributes", {})
                stated = [attrs[k] for k in ("depth_m", "rim_depth_m", "width_m") if isinstance(attrs.get(k), (int, float))]
                thin = min(fit["width"], fit["depth"]) < 0.08 * max(fit["width"], fit["depth"]) and \
                    not any(v < 0.12 * max(fit["width"], fit["depth"]) for v in stated) and min(fit["width"], fit["depth"]) < 0.1
                if item["salient"] and (fit["rms_px"] > 0.02 * w or thin):
                    problems.append(f"{where}: the corners do not fit one box ({fit['rms_px']} px off; "
                                    f"{fit['width']} x {fit['depth']} m{', collapsed to a wall' if thin else ''}). "
                                    "Check the corner names: l/r is the box's own left/right, f = the face toward "
                                    "the camera, b = the far face, g = ground, t = top of the walls; residuals "
                                    f"{fit['residual_px']}")
                elif fit["rms_px"] > 0.02 * w:
                    report["warnings"].append(f"{where}: corner fit {fit['rms_px']} px; check the corners")
            elif inst["kind"] == "segment":
                a, b = hit(*inst["a"], where, level), hit(*inst["b"], where, level)
                if a is None or b is None:
                    continue
                out.update(a=np.round(a, 3).tolist(), b=np.round(b, 3).tolist())
            elif inst["kind"] == "point":
                p = hit(inst["u"], inst["v"], where, level)
                if p is None:
                    continue
                out.update(position=np.round(p, 3).tolist())
            else:
                x, y = inst["position"]
                out.update(position=[round(x, 3), round(y, 3), round(ground(x, y), 3)],
                           size=inst.get("size"), yaw=inst.get("yaw", 0.0))
            for key in ("size", "yaw"):
                if key in inst and key not in out:
                    out[key] = inst[key]
            box = _instance_core(inst)
            if box is not None:
                core.append(_pixels(image, box))
                own = palette(core[-1])
                if own:
                    out["gt_color"] = own["mid"]
            instances.append(out)
        pixels = [p for p in core if p is not None and len(p)]
        pixels = np.concatenate(pixels) if pixels else None
        items[item["id"]] = {"label": item["label"], "salient": item["salient"], "scope": item["scope"],
                             "count": item["count"], "evidence": item["evidence"], "color": item.get("color"),
                             "representation": item.get("representation", "individual"),
                             "gt_color": None if pixels is None else _hex(np.median(pixels, axis=0)),
                             "gt_palette": palette(pixels), "attributes": item.get("attributes", {}),
                             "instances": instances}
        if item["salient"] and len(instances) != len(item["instances"]):
            problems.append(f"{item['id']}: {len(item['instances']) - len(instances)} instances could not be placed "
                            "(their ground contact is above the modeled ground: trace them on the ground, or make the "
                            "item background)")

    if lifted:
        # Raise the far ground to the bases placed above the eye level, then rebuild the grid (placed points
        # keep their positions; they already stand on their rays).
        extra = [{"label": "far base", "x": x, "y": y, "z": z, "range": math.hypot(x, y)} for x, y, z in lifted]
        relief2, _ = _relief(trace, probe.camera, floor, ground_anchors + extra)
        relief2 = _water_beds(trace, probe.camera, floor, relief2, ground_anchors + extra)
        ground = Ground.build(ext, floor, relief2, fine=fine, step=0.5, coarse=2.5)
        m.ground = ground
    subject = None
    s = trace.get("subject")
    if s:
        p = hit(s["u"], s["v_base"], "subject")
        if p is not None:
            top = m.at_range(s["u"], s["v_top"], math.hypot(p[0], p[1]))
            subject = {"kind": s["kind"], "label": s["label"], "position": np.round(p, 3).tolist(),
                       "height": round(float(top[2] - p[2]), 3), "yaw": float(s["facing"])}
    eye = float(cam["eye_height"])
    sites = [[0.0, 0.0, 0.0]]
    for site in trace["sites"]:
        if "x" in site and "y" in site:
            x, y = float(site["x"]), float(site["y"])
            if x == 0 and y == 0:
                continue
        else:
            p = hit(site["u"], site["v"], "site")
            if p is None:
                continue
            x, y = float(p[0]), float(p[1])
        sites.append([round(x, 3), round(y, 3), round(ground(x, y) + eye, 3)])
    skyline = None
    if trace.get("skyline"):
        # The distant crest as world points at a fixed far range on each pixel's ray (background only).
        far = max(150.0, 1.5 * max(abs(v) for v in ext))
        skyline = {"range": far, "points": [np.round(m.at_range(u, v, far), 2).tolist()
                                            for u, v in sorted(trace["skyline"])]}
    layout = {"schema": "worldharness-layout-v1", "title": trace["title"], "style": trace["style"],
              "camera": {"horizontal_fov": float(cam["horizontal_fov"]), "horizon_row": float(cam["horizon_row"]),
                         "eye_height": eye, "floor_z": floor, "pitch_deg": round(m.pitch, 4),
                         "focal_px": round(m.f, 2), "image": [w, h],
                         "target": np.round(m.camera.R @ [0.0, 1.0, 0.0], 6).tolist()},
              "ground": ground.to_json(), "regions": regions, "items": items, "subject": subject, "sites": sites,
              "skyline": skyline, "backdrop": list(trace["backdrop"]), "rules": list(trace["rules"]),
              "seed": seed, "visibility_regions": trace.get("visibility_regions", []), "open_regions": trace.get("open_regions", []),
              "focus_regions": auto_focus_regions(trace, image_size),
              "assembly_relations": trace.get("assembly_relations", [])}
    if unplaced:
        report["warnings"].append(f"{len(unplaced)} non-salient instances could not be placed and were left out: "
                                  + "; ".join(unplaced[:6]))
    report["problems"] = problems
    return layout, report


def _region_pixels(image, region):
    if region["kind"] == "strip" and len(region.get("widths_px") or []) == len(region["points"]):
        from .align import _strip_polygon
        outline = _strip_polygon(np.asarray(region["points"], float),
                                 np.asarray(region["widths_px"], float) * 0.6).tolist()
        return _polygon_pixels(image, outline, shrink=0.0)
    return _polygon_pixels(image, region["points"])


def _region_color(image, region):
    pixels = _region_pixels(image, region)
    if pixels is None:
        return _median_color(image, _bounds(region["points"]))
    return _hex(np.median(pixels, axis=0))


def _bounds(points):
    pts = np.asarray(points, float)
    return [*pts.min(0), *pts.max(0)]


def _fit_corners(m, inst, rng, where, problems):
    corners = {k: np.asarray(v, float) for k, v in inst["corners"].items()}
    ground_keys = [k for k in corners if k.endswith("g")]
    if len(ground_keys) < 2:
        problems.append(f"{where}: a box needs at least two ground corners (..g)")
        return None
    pts = {}
    for k in ground_keys:
        try:
            pts[k] = m.hit(*corners[k], level=inst.get("support_z"))
        except Exception as error:  # noqa: BLE001
            problems.append(f"{where}: corner {k}: {error}")
            return None
    guess = dict(inst.get("attributes", {}).get("guess", {})) if isinstance(inst.get("attributes", {}).get("guess"),
                                                                            dict) else {}
    center = np.mean([p[:2] for p in pts.values()], axis=0)
    width = depth = None
    for a, b, axis in (("lfg", "rfg", "w"), ("lbg", "rbg", "w"), ("lfg", "lbg", "d"), ("rfg", "rbg", "d")):
        if a in pts and b in pts:
            d = float(np.linalg.norm(pts[a][:2] - pts[b][:2]))
            if axis == "w":
                width = width or d
            else:
                depth = depth or d
    width = width or depth or 2.0
    depth = depth or width
    yaw = 0.0
    for a, b in (("lfg", "rfg"), ("lbg", "rbg")):
        if a in pts and b in pts:
            v = pts[b][:2] - pts[a][:2]
            yaw = math.degrees(math.atan2(v[1], v[0]))
            break
    height = 2.0
    for k, p in corners.items():
        if k.endswith("t") and k[:2] + "g" in pts:
            top = m.at_range(p[0], p[1], math.hypot(*pts[k[:2] + "g"][:2]))
            height = max(0.1, float(top[2] - pts[k[:2] + "g"][2]))
            break
    attrs = inst.get("attributes", {})
    if isinstance(attrs.get("depth_m"), (int, float)) and attrs["depth_m"] > 0:
        depth = float(attrs["depth_m"])
    guess = {"center": guess.get("center", center.tolist()), "yaw": guess.get("yaw", yaw),
             "width": guess.get("width", width), "depth": guess.get("depth", depth),
             "height": guess.get("height", height)}
    if isinstance(attrs.get("depth_m"), (int, float)) and attrs["depth_m"] > 0 and guess["width"] > 0:
        guess["depth_ratio"] = float(attrs["depth_m"]) / guess["width"]
    return fit_box(m, corners, guess, rng, support_z=inst.get("support_z"))


# ------------------------------------------------------------------ pictures for the agents

def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                   # old Pillow
        return ImageFont.load_default()


def draw(trace, image):
    """The GT with what the builder traced: uprights, mounds, boxes, segments, regions, subject, sites."""
    im = image.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    font = _font(max(12, im.width // 110))
    hr = trace["camera"]["horizon_row"]
    d.line([(0, hr), (im.width, hr)], fill=(255, 0, 255), width=1)
    for r in trace["regions"]:
        color = (80, 160, 255) if r["surface"] == "water" else (255, 200, 80)
        d.line([tuple(p) for p in r["points"]], fill=color, width=3)
    for f in trace["terrain"]["features"]:
        if f.get("points"):
            d.line([tuple(p) for p in f["points"]], fill=(160, 100, 255), width=2)
    palette = [(255, 70, 70), (70, 230, 255), (120, 255, 120), (255, 160, 40), (255, 90, 220), (240, 240, 90)]
    for k, item in enumerate(trace["items"]):
        color = palette[k % len(palette)]
        for inst in item["instances"]:
            if inst["kind"] == "mound":
                d.rectangle(inst["box"], outline=color, width=2)
            elif inst["kind"] == "upright":
                top = inst.get("v_top", inst["v_base"] - 60)
                d.line([(inst["u"], inst["v_base"]), (inst["u"], top)], fill=color, width=3)
                d.ellipse([inst["u"] - 4, inst["v_base"] - 4, inst["u"] + 4, inst["v_base"] + 4], outline=color)
            elif inst["kind"] == "box":
                for name, (u, v) in inst["corners"].items():
                    d.ellipse([u - 5, v - 5, u + 5, v + 5], outline=color, width=2)
                    d.text((u + 6, v - 6), name, fill=color, font=font)
            elif inst["kind"] == "segment":
                d.line([tuple(inst["a"]), tuple(inst["b"])], fill=color, width=3)
            elif inst["kind"] == "point":
                d.ellipse([inst["u"] - 4, inst["v"] - 4, inst["u"] + 4, inst["v"] + 4], fill=color)
        anchor = next((_instance_box(i) for i in item["instances"] if _instance_box(i)), None)
        if anchor is not None:
            d.text((anchor[0], max(0, anchor[1] - 14)), item["id"], fill=color, font=font)
    s = trace.get("subject")
    if s:
        d.line([(s["u"], s["v_base"]), (s["u"], s["v_top"])], fill=(255, 255, 255), width=4)
        d.text((s["u"] + 6, s["v_top"]), "subject", fill=(255, 255, 255), font=font)
    for site in trace["sites"]:
        if "u" in site:
            d.rectangle([site["u"] - 5, site["v"] - 5, site["u"] + 5, site["v"] + 5], outline=(255, 255, 255), width=2)
    if trace.get("skyline"):
        d.line([tuple(p) for p in trace["skyline"]], fill=(255, 255, 255), width=2)
    return im
