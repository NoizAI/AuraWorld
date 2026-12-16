"""Render the reference view and nearby views to check geometry, visibility and alignment."""
from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw

from ...core import write
from ...proxy.conditions import colorize, semantic_classes, semantic_map
from ...world.geometry import state_at
from ...world.renderer import Renderer
from .trace import draw as draw_trace

SKY = [199, 210, 223]


def _still(eye, target, fov, additions=()):
    return {"camera": {"eye": [[0, eye], [1, eye]], "target": [[0, target], [1, target]],
                       "up": [[0, [0, 0, 1]], [1, [0, 0, 1]]], "fov": fov}, "additions": list(additions)}


def subject_figure(scene_like, layout):
    """The photograph's subject as a static figure (preview only, never part of the world)."""
    s = layout.get("subject")
    if not s:
        return []
    return subject_additions(scene_like, s)


def subject_additions(scene_like, s):
    """The library figure of `s` scaled so that its top is at the traced height above its feet.

    The library sizes subjects from a person-height reference (a dog of reference 1.7 m is ~0.73 m tall);
    the trace measures the subject itself, so the reference is solved from one unit-reference figure."""
    from ...scene.subjects import generic
    from ...world.geometry import rotate
    unit = generic(scene_like, s["kind"], random.Random(0), at=[0, 0, 0], yaw=0.0, height=1.0)["additions"]
    # `at=[0,0,0]` is an explicit support point, independent of the world's floor.
    # Solve from the unit figure's own bounds, never from its altitude above that floor.
    bounds = np.concatenate([rotate(e["quaternion"], e["vertices"]) + e["position"] for e in unit])
    height = float(bounds[:, 2].max() - bounds[:, 2].min())
    reference = float(s["height"]) / max(height, 1e-6)
    return generic(scene_like, s["kind"], random.Random(0), at=s["position"], yaw=s.get("yaw", 0.0),
                   height=reference)["additions"]


def gt_size(layout, width):
    w, h = layout["camera"]["image"]
    height = int(round(width * h / w / 2)) * 2
    return [int(width), height]


def views(layout):
    cam = layout["camera"]
    eye = [0.0, 0.0, 0.0]
    fov = cam["horizontal_fov"]
    ground = layout["ground"]
    extent = [min(ground["xs"]), max(ground["xs"]), min(ground["ys"]), max(ground["ys"])]
    reach = min(60.0, extent[3] * 0.6)
    return {
        "behind": _still(eye, [0, -10, -0.6], fov),
        "left": _still(eye, [-10, 1, -0.6], fov),
        "right": _still(eye, [10, 1, -0.6], fov),
        "ahead-high": _still([0, -6, max(12.0, 0.25 * reach)], [0, reach * 0.45, cam["floor_z"]], 75),
    }


class _PageView:
    """The `checks()` call site's view of a world, drawn by the scene's own Three.js page.

    `checks` needs four things from whatever renders it: a picture, a depth buffer, an id mask per
    entity, and the camera probe's collisions. A `proxy.threejs.Page` gives the first three and
    draws them the way a production proxy is drawn; pybullet keeps the collision probe, because
    that needs geometry rather than pixels. Before this, the GT view the builder judged its work
    from was always pybullet's — which ignores vertex colours, while the page draws them — so the
    builder was shown a picture the video model never sees.
    """

    def __init__(self, page, world, additions, size, *, near, far, probe_radius):
        self.page, self.size = page, size
        self.additions = list(additions)
        self.probe = Renderer(world, self.additions, size, near_clip=near, far_clip=far,
                              probe_radius=probe_radius)
        self.collidable = self.probe.collidable

    def render(self, state, ids=False):
        if not ids:
            return (self.page.shot(state, self.additions),)
        return (self.page.shot(state, self.additions, size=self.size), self.page.depth(state, self.additions),
                self.page.masks(state, self.additions))

    def collisions(self, state):
        return self.probe.collisions(state)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.probe.close()


def checks(world, layout, trace, folder, proxy, gt, semantics=None, scene_like=None, omitted=(), page=None):
    folder.mkdir(parents=True, exist_ok=True)
    cam = layout["camera"]
    figure = subject_figure(scene_like, layout) if scene_like is not None else []
    near, far = proxy.get("near_clip", 0.05), proxy.get("far_clip", 600.0)
    size = gt_size(layout, proxy["size"][0])
    gt_case = _still([0, 0, 0], cam["target"], cam["horizontal_fov"], figure)
    report = {"schema": "worldharness-world-checks-v1", "problems": [], "warnings": []}
    classes, table = semantic_classes(world, semantics or {}, figure)
    render = (lambda: _PageView(page, world, figure, size, near=near, far=far,
                                probe_radius=proxy.get("camera_probe_radius", 0.12))) if page is not None \
        else (lambda: Renderer(world, figure, size, near_clip=near, far_clip=far, background=SKY,
                               probe_radius=proxy.get("camera_probe_radius", 0.12)))
    with render() as r:
        image, depth, masks = r.render(state_at(world, gt_case, 0), ids=True)
        image.save(folder / "gt-view.png")
        Image.fromarray(colorize(semantic_map(masks, classes, size), table)).save(folder / "semantic.png")
        report["gt_view"] = {"size": size, "covered_fraction": round(float(np.mean(depth < 0.99999)), 4),
                             "entities_visible": len(masks)}
        if report["gt_view"]["covered_fraction"] < 0.05:
            report["problems"].append("GT view is nearly empty")
        report["counts"] = counts(world, layout, masks, size, omitted)
        for row in report["counts"]:
            if row["salient"] and row["built"] + row["omitted"] != row["traced"]:
                report["problems"].append(f"{row['item']}: traced {row['traced']} instances, built {row['built']}"
                                          + (f", omitted {row['omitted']}" if row["omitted"] else "") +
                                          " (build every traced instance, or declare world.omit(item, instance, "
                                          "reason))")
        report["assembly"] = assembly_checks(world, layout)
        report["problems"] += report["assembly"]["problems"]
        evidence = visibility_checks(world, layout, masks, size)
        report["visibility_evidence"] = evidence
        report["problems"] += evidence["problems"] + measured_height_checks(world, layout)
        if not evidence["covered"]:
            report["warnings"].append("GT visibility evidence is absent; counts and contact alignment do not "
                                      "validate silhouettes or occlusion. Request a trace repair before visual PASS.")
        r.collidable -= {e["id"] for e in figure}
        blocked = []
        for i, site in enumerate(layout["sites"]):
            probe = _still(site, [site[0], site[1] + 1, site[2]], 60)
            hits = r.collisions(state_at(world, probe, 0))
            if hits:
                blocked.append({"site": i, "position": site, "inside": hits[:6]})
        report["sites"] = {"count": len(layout["sites"]), "blocked": blocked}
        if blocked:
            report["problems"].append(f"camera sites inside geometry: {[b['site'] for b in blocked]}")
        tiles = []
        for name, case in views(layout).items():
            shot = r.render(state_at(world, {**case, "additions": figure}, 0))[0]
            tiles.append((name, shot))
            arr = np.asarray(shot)
            if arr.std() < 3:
                report["warnings"].append(f"view {name} is nearly uniform (the world may end there)")
        _sheet(tiles, folder / "views.png", cols=2)
        over_eye = [-0.5 * abs(world["floor_z"]) - 8, -14.0, max(30.0, 8 * abs(world["floor_z"]))]
        target = [0.0, min(40.0, max(layout["ground"]["ys"]) * 0.35), world["floor_z"]]
        r.render(state_at(world, _still(over_eye, target, 65, figure), 0))[0].save(folder / "overview.png")
    report["renderer"] = "threejs" if page is not None else "pybullet"
    _compare(gt, folder, trace, size)
    write(folder / "checks.json", report)
    return report


def assembly_checks(world, layout):
    """Check scene-declared horizontal principal axes of related component groups."""
    from ...world.geometry import rotate
    rows, problems = [], []
    def axis(prefix):
        parts = [e for e in world["entities"] if e["id"] == prefix or e["id"].startswith(prefix + "/")]
        if not parts:
            return None
        points = np.concatenate([rotate(e["quaternion"], e["vertices"]) + e["position"] for e in parts])[:, :2]
        # Bounded deterministic sampling keeps large groups inexpensive.
        points = points[::max(1, len(points) // 10000)]
        if len(points) < 3:
            return None
        values, vectors = np.linalg.eigh(np.cov(points.T))
        if values[-1] <= 1e-12 or values[0] / values[-1] > 0.9:
            return None
        return vectors[:, -1]
    for relation in layout.get("assembly_relations", []):
        a, b = axis(relation["a"]), axis(relation["b"])
        if a is None or b is None:
            problems.append(f"assembly {relation['id']}: missing or ambiguous component axis; inspect "
                            f"{relation['a']} and {relation['b']}")
            continue
        angle = math.degrees(math.acos(float(np.clip(abs(np.dot(a, b)), 0, 1))))
        rows.append({"id": relation["id"], "a": relation["a"], "b": relation["b"],
                     "angle_deg": round(angle, 2), "tolerance_deg": relation["tolerance_deg"]})
        if angle > relation["tolerance_deg"]:
            problems.append(f"assembly {relation['id']}: component axes differ by {angle:.1f} degrees "
                            f"(allowed {relation['tolerance_deg']}); build related parts in one shared frame")
    return {"relations": rows, "problems": problems}


def visibility_checks(world, layout, masks, size):
    """Match visible GT interiors to rendered identity; report the actual occluding entities.

    No evidence means no fabricated PASS. Legacy inputs are reported as uncovered, and the
    builder is asked to request measured-input repair rather than accepting counts as appearance.
    """
    w, h = size
    iw, ih = layout["camera"]["image"]
    rows, problems = [], []
    entities = {e["id"]: e for e in world["entities"]}
    for region in layout.get("visibility_regions", []):
        target = {key for key, e in entities.items() if key.split("/")[0] == region["item"]
                  and e.get("instance") == region["instance"]}
        polygon = Image.new("L", (w, h))
        ImageDraw.Draw(polygon).polygon([(round(x * w / iw), round(y * h / ih))
                                         for x, y in region["points"]], fill=1)
        roi = np.asarray(polygon, dtype=bool)
        total = int(roi.sum())
        if not total:
            problems.append(f"visibility region {region['id']}: empty at render resolution")
            continue
        hits = {key: int(np.count_nonzero(mask & roi)) for key, mask in masks.items()}
        matched = np.zeros((h, w), dtype=bool)
        for key in target:
            if key in masks:
                matched |= masks[key]
        fraction = float(np.count_nonzero(matched & roi)) / total
        blockers = [{"entity": key, "fraction": round(count / total, 4)}
                    for key, count in sorted(hits.items(), key=lambda pair: -pair[1])
                    if key not in target and count][:6]
        row = {"region": region["id"], "item": region["item"], "instance": region["instance"],
               "fraction": round(fraction, 4), "minimum": region["min_fraction"], "blockers": blockers}
        rows.append(row)
        if fraction < region["min_fraction"]:
            names = ", ".join(b["entity"] for b in blockers) or "unfilled pixels or displaced geometry"
            problems.append(f"GT visibility {region['id']}: {fraction:.0%} of required interior belongs to "
                            f"{region['item']}/{region['instance']} (need {region['min_fraction']:.0%}); "
                            f"occluders: {names}. Check measured input, placement and depth ordering.")
    for region in layout.get("open_regions", []):
        polygon = Image.new("L", (w, h))
        ImageDraw.Draw(polygon).polygon([(round(x * w / iw), round(y * h / ih))
                                         for x, y in region["points"]], fill=1)
        roi = np.asarray(polygon, dtype=bool)
        total = int(roi.sum())
        if not total:
            problems.append(f"open region {region['id']}: empty at render resolution")
            continue
        blocked = np.zeros((h, w), dtype=bool)
        blockers = []
        for key, mask in masks.items():
            if key.split("/")[0] not in region["excluded_items"]:
                continue
            count = int(np.count_nonzero(mask & roi))
            if count:
                blocked |= mask
                blockers.append({"entity": key, "fraction": round(count / total, 4)})
        fraction = float(np.count_nonzero(blocked & roi)) / total
        blockers.sort(key=lambda row: -row["fraction"])
        rows.append({"region": region["id"], "mode": "open", "blocked_fraction": round(fraction, 4),
                     "maximum": region["max_fraction"], "blockers": blockers[:6]})
        if fraction > region["max_fraction"]:
            problems.append(f"GT open region {region['id']}: {fraction:.0%} filled by forbidden geometry "
                            f"(maximum {region['max_fraction']:.0%}); occluders: "
                            + ", ".join(b["entity"] for b in blockers[:6]))
    return {"covered": bool(rows), "regions": rows, "problems": problems}


def measured_height_checks(world, layout):
    """Reject generated extents that ignore an explicitly measured upright height."""
    from ...world.geometry import rotate
    problems = []
    for item_id, item in layout["items"].items():
        for instance in item["instances"]:
            height = instance.get("height")
            if instance.get("kind") != "upright" or not height or height <= 0:
                continue
            parts = [e for e in world["entities"] if e["id"].split("/")[0] == item_id
                     and e.get("instance") == instance["id"]]
            if not parts:
                continue
            points = np.concatenate([rotate(e["quaternion"], e["vertices"]) + e["position"] for e in parts])
            built = float(np.ptp(points[:, 2]))
            if abs(built - height) > max(0.25, height * 0.35):
                problems.append(f"{item_id}/{instance['id']}: built height {built:.2f} m differs from measured "
                                f"{height:.2f} m; preserve measured height or request a trace repair")
    return problems


def counts(world, layout, masks, size, omitted=()):
    """Per item: traced instances, built instances (entity `instance` tags), omitted ones, visible in the GT view."""
    total = size[0] * size[1]
    rows = []
    for item_id, item in layout["items"].items():
        traced_ids = {i["id"] for i in item["instances"]}
        left_out = {o["instance"] for o in omitted if o["item"] == item_id and o["instance"] in traced_ids}
        entities = [e for e in world["entities"] if e["id"].split("/")[0] == item_id]
        tags = {e.get("instance") for e in entities if e.get("instance") is not None} - left_out
        built = len(tags & traced_ids) if tags & traced_ids else (len(tags) if tags else (1 if entities else 0))
        visible = {e.get("instance", e["id"]) for e in entities if e["id"] in masks and masks[e["id"]].any()}
        pixels = sum(int(masks[e["id"]].sum()) for e in entities if e["id"] in masks)
        rows.append({"item": item_id, "label": item["label"], "salient": item["salient"], "count": item["count"],
                     "traced": len(item["instances"]), "built": built, "omitted": len(left_out),
                     "visible_in_gt_view": len(visible),
                     "screen_fraction": round(pixels / total, 4), "tagged": bool(tags)})
    return rows


def _sheet(tiles, path, cols=2):
    w, h = tiles[0][1].size
    rows = math.ceil(len(tiles) / cols)
    out = Image.new("RGB", (cols * (w + 6) - 6, rows * (h + 22)), "white")
    d = ImageDraw.Draw(out)
    for k, (label, im) in enumerate(tiles):
        x, y = (k % cols) * (w + 6), (k // cols) * (h + 22)
        out.paste(im, (x, y + 20))
        d.text((x + 4, y + 4), label, fill="black")
    out.save(path)


def _compare(gt, folder, trace, size):
    photo = Image.open(gt).convert("RGB")
    left = photo.resize(tuple(size), Image.LANCZOS)
    proxy_view = Image.open(folder / "gt-view.png").convert("RGB")
    Image.blend(left, proxy_view, 0.5).save(folder / "gt-overlay.png")
    traced = draw_trace(trace, photo).resize(tuple(size), Image.LANCZOS)
    _sheet([("GT photograph", left), ("proxy from the GT camera", proxy_view),
            ("GT x proxy, 50 %", Image.open(folder / "gt-overlay.png")), ("traced on the GT", traced)],
           folder / "compare.png", cols=2)
