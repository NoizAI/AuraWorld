"""Planner views of scene geometry, camera limits, fixed shots and held-out routes."""
from __future__ import annotations

import math
from collections import Counter
from copy import deepcopy

import numpy as np

from ...proxy.testsets import route_overview
from ...world.geometry import rotate
from ...scene.events import summary as event_summary

MAP_CELL = 0.25
MARGIN = 6.0


def _bbox(scene, volume, margin=MARGIN):
    pts = np.asarray(volume["ground"], float)
    lo, hi = pts.min(0) - margin, pts.max(0) + margin
    return lo, hi


def groups(scene, support) -> list[dict]:
    rows = {}
    labels = {s["id"]: s.get("label", "") for s in scene.semantics.get("salient_structures", [])}
    for e in scene.world["entities"]:
        if e.get("scope") == "background":
            continue
        g = e.get("parent") or e["id"].split("/")[0]
        pts = rotate(e.get("quaternion", [0, 0, 0, 1]), e["vertices"]) + np.asarray(e["position"])
        row = rows.setdefault(g, {"lo": pts.min(0), "hi": pts.max(0), "parts": 0, "collision": False})
        row["lo"], row["hi"] = np.minimum(row["lo"], pts.min(0)), np.maximum(row["hi"], pts.max(0))
        row["parts"] += 1
        row["collision"] |= bool(e.get("collision", True))
    out = []
    for g, r in sorted(rows.items()):
        centre = (r["lo"] + r["hi"]) / 2
        top = support.walkable(float(centre[0]), float(centre[1]), on=g)
        out.append({"id": g, "label": labels.get(g, ""), "min": [round(float(v), 2) for v in r["lo"]],
                    "max": [round(float(v), 2) for v in r["hi"]], "parts": r["parts"], "solid": r["collision"],
                    "top_at_centre": None if top is None else round(top[0], 2)})
    return out


def _outline(points):
    """Douglas-Peucker on the closed boundary, for model context only."""
    xy = np.asarray([*points, points[0]], float)
    keep = [0]
    pending = [len(points)]
    while pending:
        i, j = keep[-1], pending.pop()
        chord = xy[j] - xy[i]
        p = xy[i:j] - xy[i]
        t = (p @ chord / max(chord @ chord, 1e-12)).clip(0, 1)
        distance = np.linalg.norm(p - t[:, None] * chord, axis=1)
        k = int(distance.argmax())
        if distance[k] > .01:
            pending.extend((j, i+k))
        else:
            keep.append(j)
    return xy[keep[:-1]].round(4).tolist() if len(keep) > 3 else points


def planner_brief(summary):
    """Keep paths and contact targets. The compiler owns the per-frame limb tracks."""
    volume = summary['camera_volume']
    if len(volume['ground']) > 128:
        summary['camera_volume'] = {**volume, 'ground': _outline(volume['ground']),
            'ground_note': 'Approximate outline (1 cm tolerance). Keep clear of edges. Exact geometry checked at compile time.'}
    exploration = summary.get('exploration')
    if exploration and exploration.get('connections'):
        connections = []
        for c in exploration['connections']:
            if c.get('contact_animation'):
                c = {k: v for k, v in c.items() if k not in ('contact_animation', 'body_lean_degrees')}
                c['calibrated_contacts'] = True
            connections.append(c)
        summary['exploration'] = {**exploration, 'connections': connections}
    return summary


def brief(scene, support, volume, *, library_categories=(), proxy=None) -> dict:
    lo, hi = _bbox(scene, volume, margin=2.0)
    samples = []
    for x in np.arange(math.floor(lo[0]), hi[0] + 1e-9, 2.0):
        for y in np.arange(math.floor(lo[1]), hi[1] + 1e-9, 2.0):
            found = support.walkable(float(x), float(y))
            if found is not None:
                samples.append([float(x), float(y), round(found[0], 2), found[1].split("/")[0]])
    gt = scene.world.get("source_camera") or {}
    spec = scene.spec
    clock = proxy if proxy is not None else scene.proxy
    return {"units": "m", "up": "Z", "gt_camera": {k: gt.get(k) for k in ("eye", "target", "horizontal_fov")},
            "proxy_clock": {"fps":clock['fps'], "frames":clock['frames'],
                            "encoded_duration_s":clock['frames']/clock['fps'],
                            "last_sample_s":(clock['frames']-1)/clock['fps']},
            "camera_volume": volume, "person_height": spec.get("person_height", 1.7),
            "camera_sites": spec.get("camera_sites", []), "targets": spec.get("targets", []),
            "rules": spec.get("rules", []), "groups": groups(scene, support),
            "exploration": scene.exploration,
            "npcs": getattr(scene, 'npcs', None),
            "npc_start_supported": bool((getattr(scene, 'npcs', None) or {}).get('actors')),
            "scene_events": event_summary(getattr(scene, 'events', None)),
            "viewpoint_restrictions": [
                {"route": r['id'], "allowed": r['viewpoints'],
                 "constraints": r.get('viewpoint_constraints', {}),
                 "legacy_unexplained": not bool(r.get('viewpoint_constraints'))}
                for r in (scene.exploration or {}).get('routes', [])
                if set(r.get('viewpoints', ['first_person', 'external'])) != {'first_person', 'external'}],
            "walkable_samples": {"fields": ["x", "y", "ground_z", "surface_group"], "rows": samples},
            "library_categories": sorted(library_categories)}


def map_image(scene, support, volume, path, *, groups_rows=None):
    """Top-down map: walkable ground shaded by height, obstacles (something solid within 1.6 m above the
    ground) in brown, non-colliding flat layers (a path, a water surface) tinted and named in [brackets],
    groups outlined and named, the volume, the GT camera."""
    from PIL import Image, ImageDraw, ImageFont
    lo, hi = _bbox(scene, volume)
    nx, ny = int((hi[0] - lo[0]) / MAP_CELL), int((hi[1] - lo[1]) / MAP_CELL)
    scale = max(1, int(1400 / max(nx, ny)))
    heights = np.full((ny, nx), np.nan)
    blocked = np.zeros((ny, nx), bool)
    for j in range(ny):
        for i in range(nx):
            x, y = lo[0] + (i + 0.5) * MAP_CELL, lo[1] + (j + 0.5) * MAP_CELL
            found = support.walkable(x, y)
            if found is not None:
                heights[j, i] = found[0]
                blocked[j, i] = not support.clear(x, y, found[0] + 0.15, 1.6)
    # Flat surfaces that do not collide lie on the ground as their own layer (a path, a water surface):
    # tinted by group and labelled, so the planner can tell where they are.
    from ...world.support import Support
    layer = Support({**scene.world, "entities": [{**e, "collision": True} for e in scene.world["entities"]
                                                 if not e.get("collision", True) and e.get("scope") != "background"]})
    tint = np.full((ny, nx), -1)
    names = []
    for j in range(ny):
        for i in range(nx):
            rows = [r for r in layer.surfaces(lo[0] + (i + 0.5) * MAP_CELL, lo[1] + (j + 0.5) * MAP_CELL) if r[3] > 0.9]
            if rows:
                if rows[0][2] not in names:
                    names.append(rows[0][2])
                tint[j, i] = names.index(rows[0][2])
    ok = np.isfinite(heights)
    zlo, zhi = (np.nanpercentile(heights, 2), np.nanpercentile(heights, 98)) if ok.any() else (0, 1)
    shade = np.where(ok, 225 - 120 * np.clip((heights - zlo) / max(zhi - zlo, 1e-6), 0, 1), 255)
    rgb = np.stack([shade, shade, shade], -1).astype(np.uint8)
    rgb[~ok] = (255, 235, 235)
    palette = [(120, 165, 225), (215, 190, 130), (150, 200, 150), (200, 150, 200), (230, 210, 90)]
    for k in range(len(names)):
        rgb[(tint == k) & ok] = palette[k % len(palette)]
    rgb[blocked] = (150, 75, 60)
    image = Image.fromarray(rgb[::-1]).resize((nx * scale, ny * scale), Image.Resampling.NEAREST).convert("RGB")
    pad = 60
    canvas = Image.new("RGB", (image.width + 2 * pad, image.height + 2 * pad), "white")
    canvas.paste(image, (pad, pad))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    def px(x, y):
        return (pad + (x - lo[0]) / MAP_CELL * scale, pad + (hi[1] - y) / MAP_CELL * scale)

    for x in range(math.ceil(lo[0] / 5) * 5, int(hi[0]) + 1, 5):
        draw.line([px(x, lo[1]), px(x, hi[1])], fill=(205, 205, 230))
        draw.text((px(x, lo[1])[0] - 6, pad + image.height + 6), f"x={x}", fill="black", font=font)
    for y in range(math.ceil(lo[1] / 5) * 5, int(hi[1]) + 1, 5):
        draw.line([px(lo[0], y), px(hi[0], y)], fill=(205, 205, 230))
        draw.text((4, px(lo[0], y)[1] - 6), f"y={y}", fill="black", font=font)
    for row in groups_rows or groups(scene, support):
        (x0, y0), (x1, y1) = row["min"][:2], row["max"][:2]
        if x1 - x0 > (hi[0] - lo[0]) * 0.8 and y1 - y0 > (hi[1] - lo[1]) * 0.8:
            continue          # ground and surroundings span the map; their outline says nothing
        a, b = px(x0, y1), px(x1, y0)
        draw.rectangle([a, b], outline=(30, 110, 40), width=2)
        draw.text((a[0] + 3, a[1] + 2), row["id"], fill=(10, 70, 20), font=font)
    for k, name in enumerate(names):
        jj, ii = np.nonzero(tint == k)
        if len(ii):
            m = len(ii) // 2
            order = np.argsort(jj * nx + ii)
            x, y = lo[0] + (ii[order[m]] + 0.5) * MAP_CELL, lo[1] + (jj[order[m]] + 0.5) * MAP_CELL
            draw.text(px(x, y), f"[{name}]", fill=(20, 40, 120), font=font)
    poly = [px(x, y) for x, y in volume["ground"]]
    draw.line(poly + poly[:1], fill=(30, 80, 230), width=3)
    gt = scene.world.get("source_camera") or {}
    if gt.get("eye") is not None:
        e = np.asarray(gt["eye"], float)
        d = np.asarray(gt["target"], float) - e
        d = d[:2] / max(np.linalg.norm(d[:2]), 1e-9) * 3
        draw.line([px(*e[:2]), px(*(e[:2] + d))], fill=(220, 30, 30), width=4)
        draw.ellipse([px(*e[:2])[0] - 6, px(*e[:2])[1] - 6, px(*e[:2])[0] + 6, px(*e[:2])[1] + 6], fill=(220, 30, 30))
    canvas.save(path)
    return {"bounds": [lo.tolist(), hi.tolist()], "cell_m": MAP_CELL, "pixels_per_cell": scale}


def exclusions(cases, slots, *, limit=24):
    """Bound historical examples, retaining a representative set of relevant routes.

    This is navigation guidance, never the exclusion database. Every original case
    remains available to the sampler, compiler and final admission checks.
    """
    kinds = {s['content'] for s in slots}
    groups = [[c for c in cases if c.get('kind') in kinds],
              [c for c in cases if c.get('kind') not in kinds]]
    selected = []
    for group in groups:
        group.sort(key=lambda c: (c.get('kind') or '', tuple(c['camera']['eye'][0][1]), c['case_id']))
        size = min(len(group), max(0, limit - len(selected)))
        selected.extend(group[int(i)] for i in np.linspace(0, len(group) - 1, size))
    return {'total': len(cases), 'by_content': dict(Counter(c.get('kind', 'unknown') for c in cases)),
            'examples': route_overview(selected),
            'scope': 'Representative planning examples only; the harness checks every original exclusion.'}


def fixed_plans(cases):
    """Share every selected observation and camera, without copying builder calibration."""
    fields = ('id', 'content', 'viewpoint', 'gt_start', 'story', 'shot', 'camera', 'exploration',
              'action_recipe', 'interaction_recipe', 'scene_events', 'event_windows', 'end_state')
    return [{**{k: deepcopy(case[k]) for k in fields if k in case},
             **({'motion_family': case['construction']['family']} if (case.get('construction') or {}).get('family') else {}),
             'subjects': [{k: s[k] for k in ('id', 'kind', 'category') if k in s}
                          for s in case.get('subjects', [])]} for case in cases]


def actors(npcs):
    """Expose actor identity, allowed motion and space, not internal limb calibration."""
    if not npcs:
        return npcs
    return {**{k: deepcopy(v) for k, v in npcs.items() if k != 'actors'},
            'actors': [{k: deepcopy(v) for k, v in a.items() if k not in ('limbs', 'stride_m', 'step_height_m')}
                       for a in npcs.get('actors', [])]}
