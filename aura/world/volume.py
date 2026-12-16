"""Define the camera bounds shared by scene construction and shot planning.

`ground` is an XY polygon in the GT camera frame. Eye height is measured in
metres above local ground. Yaw starts at +Y and increases to the left. Negative
pitch looks down. `fov_scale` multiplies the GT horizontal field of view.
"""
from __future__ import annotations

import math

import numpy as np

from ..core import require

SCHEMA = "worldharness-camera-volume-v1"

#: The default reach of a build: walk 15 m forward, 6 m back, 4 m to each side; raise or lower the
#: eye; turn all the way round; look 35 degrees down, 25 up; zoom in to 0.7x, out to 1.3x the GT fov.
DEFAULT_REACH = {"forward": 15.0, "back": 6.0, "left": 4.0, "right": 4.0, "up": 1.5, "down": 0.8,
                 "yaw_deg": [-180.0, 180.0], "pitch_deg": [-35.0, 25.0], "fov_scale": [0.7, 1.3]}


def from_reach(reach: dict | None, eye_height: float) -> dict:
    """A volume from reaches around the GT camera (missing keys take DEFAULT_REACH)."""
    r = {**DEFAULT_REACH, **(reach or {})}
    for key in ("forward", "back", "left", "right", "up", "down"):
        require(float(r[key]) >= 0, f"camera volume reach {key} must be >= 0")
    ground = [[-r["left"], -r["back"]], [r["right"], -r["back"]], [r["right"], r["forward"]],
              [-r["left"], r["forward"]]]
    return check({"schema": SCHEMA, "ground": [[float(x), float(y)] for x, y in ground],
                  "eye_above_ground": [max(0.3, eye_height - r["down"]), eye_height + r["up"]],
                  "yaw_deg": [float(v) for v in r["yaw_deg"]], "pitch_deg": [float(v) for v in r["pitch_deg"]],
                  "fov_scale": [float(v) for v in r["fov_scale"]]})


def check(volume: dict) -> dict:
    require(volume.get("schema") == SCHEMA, "not a camera volume")
    require(len(volume["ground"]) >= 3, "camera volume ground needs a polygon")
    for key in ("eye_above_ground", "yaw_deg", "pitch_deg", "fov_scale"):
        lo, hi = volume[key]
        require(lo <= hi, f"camera volume {key} must be [low, high]")
    require(contains_xy(volume, 0.0, 0.0), "the camera volume must contain the GT camera")
    return volume


def contains_xy(volume: dict, x: float, y: float) -> bool:
    inside, poly = False, volume["ground"]
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def heading(eye, target) -> tuple[float, float]:
    """(yaw, pitch) in degrees of a look from eye to target (yaw 0 = +Y, positive = towards -X)."""
    d = np.asarray(target, float) - np.asarray(eye, float)
    yaw = math.degrees(math.atan2(-d[0], d[1]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    return yaw, pitch


def violations(volume: dict, eye, target, fov: float, gt_fov: float, ground=None, *, slack=0.05) -> list[str]:
    """Why a camera pose is outside the volume (empty when it is inside). `ground(x, y)` gives the height."""
    out = []
    x, y, z = (float(v) for v in eye)
    if not contains_xy(volume, x, y):
        out.append(f"eye ({x:.2f}, {y:.2f}) is outside the volume's ground polygon")
    if ground is not None:
        above = z - float(ground(x, y))
        lo, hi = volume["eye_above_ground"]
        if not lo - slack <= above <= hi + slack:
            out.append(f"eye {above:.2f} m above the ground, outside [{lo:.2f}, {hi:.2f}]")
    yaw, pitch = heading(eye, target)
    lo, hi = volume["yaw_deg"]
    if hi - lo < 360 - 1e-6 and not lo - 0.5 <= yaw <= hi + 0.5:
        out.append(f"yaw {yaw:.1f} outside [{lo}, {hi}]")
    lo, hi = volume["pitch_deg"]
    if not lo - 0.5 <= pitch <= hi + 0.5:
        out.append(f"pitch {pitch:.1f} outside [{lo}, {hi}]")
    scale = float(fov) / float(gt_fov)
    lo, hi = volume["fov_scale"]
    if not lo - 0.01 <= scale <= hi + 0.01:
        out.append(f"fov {fov:.1f} is {scale:.2f}x the GT fov, outside [{lo}, {hi}]")
    return out


def clamp_xy(volume: dict, x: float, y: float) -> tuple[float, float]:
    """The nearest point of the volume's ground polygon to (x, y)."""
    if contains_xy(volume, x, y):
        return x, y
    best, p = None, np.array([x, y], float)
    poly = [np.asarray(q, float) for q in volume["ground"]]
    for a, b in zip(poly, poly[1:] + poly[:1]):
        t = float(np.clip(np.dot(p - a, b - a) / max(1e-12, np.dot(b - a, b - a)), 0, 1))
        q = a + t * (b - a)
        if best is None or np.linalg.norm(p - q) < np.linalg.norm(p - best):
            best = q
    centre = np.mean(poly, axis=0)
    best = best + (centre - best) * 1e-3          # just inside
    return float(best[0]), float(best[1])


def grid(volume: dict, *, spacing=None) -> list[tuple[float, float]]:
    """Eye positions over the volume's ground polygon, its vertices included."""
    pts = np.asarray(volume["ground"], float)
    lo, hi = pts.min(0), pts.max(0)
    spacing = spacing or max(1.5, float(max(hi - lo)) / 8)
    out = []
    winding = 1 if np.sum(pts[:, 0] * np.roll(pts[:, 1], -1)
                          - pts[:, 1] * np.roll(pts[:, 0], -1)) > 0 else -1
    for i, candidate in enumerate(pts * 0.98 + pts.mean(0) * 0.02):
        candidate = tuple(map(float, candidate))
        if not contains_xy(volume, *candidate):
            # A concave polygon's mean can be outside it. Use local inward edge normals
            # rather than moving a reentrant vertex across an excluded part of the plane.
            vertex = pts[i]
            edges = (vertex - pts[i - 1], pts[(i + 1) % len(pts)] - vertex)
            lengths = [float(np.linalg.norm(e)) for e in edges]
            normals = [winding * np.array([-e[1], e[0]]) / max(length, 1e-15)
                       for e, length in zip(edges, lengths)]
            inward = sum(normals)
            inward /= max(float(np.linalg.norm(inward)), 1e-15)
            step = min(max(float(max(hi - lo)), 1) * 1e-4,
                       min((v for v in lengths if v > 0), default=1) * .01)
            for _ in range(20):
                candidate = tuple(map(float, vertex + inward * step))
                if contains_xy(volume, *candidate):
                    break
                step /= 2
            require(contains_xy(volume, *candidate), "Cannot sample inside the volume boundary")
        out.append(tuple(map(float, candidate)))
    for x in np.arange(lo[0], hi[0] + 1e-9, spacing):
        for y in np.arange(lo[1], hi[1] + 1e-9, spacing):
            if contains_xy(volume, float(x), float(y)):
                out.append((float(x), float(y)))
    return out


def render_grid(volume: dict, *, anchors=(), limit=64) -> list[tuple[float, float]]:
    """Bounded visibility samples; keep ``grid`` for dense geometric collision checks.

    Prioritise valid observation anchors, then spread remaining positions spatially. These
    are sampled depth views, not an exhaustive visibility proof or movement restrictions.
    """
    require(limit > 0, "render grid limit must be positive")
    preferred = [(0.0, 0.0)] + [tuple(map(float, p[:2])) for p in anchors]
    preferred = list(dict.fromkeys(p for p in preferred if contains_xy(volume, *p)))
    candidates = list(dict.fromkeys(preferred + [p for p in grid(volume) if contains_xy(volume, *p)]))
    if not candidates:
        return []
    points = np.asarray(candidates, float)
    selected = []
    nearest = np.full(len(points), np.inf)

    def take(index):
        selected.append(index)
        np.minimum(nearest, ((points - points[index]) ** 2).sum(axis=1), out=nearest)

    # Excess anchors are sampled spatially as well; they cannot bypass the render budget.
    for _ in range(min(len(preferred), limit)):
        take(0 if not selected else int(np.argmax(nearest[:len(preferred)])))
    if not selected:
        take(0)
    # Match the ordinary grid's spacing scale, rather than the number of polygon vertices.
    separation = max(1.5, float(max(np.ptp(points, axis=0))) / 8) / 2
    while len(selected) < min(limit, len(points)) and float(nearest.max()) >= separation ** 2:
        take(int(np.argmax(nearest)))
    return [candidates[i] for i in selected]


def case_violations(volume: dict, world: dict, case: dict, gt_fov: float, *, samples=17) -> list[str]:
    """Every sampled frame of a case's camera that leaves the volume (ground height is not checked here:
    the world document carries no terrain grid; the world build checks heights over its own ground)."""
    from .geometry import state_at
    out = []
    for i in range(samples):
        cam = state_at(world, {k: v for k, v in case.items() if k == "camera"}, i / (samples - 1))["camera"]
        active = volume
        policy = case.get('event_inspection')
        if policy:
            from ..core import sealed
            records = [sealed(r) for r in case.get('scene_event_records', []) if r['id']==policy['event']]
            require(len(records)==1 and records[0].get('inspection') == {k:v for k,v in policy.items() if k!='event'},
                    'Inspection volume requires a bound compiled event')
            if policy.get('mid_event') or i/(samples-1) > policy['establish_fraction']:
                active = {**volume, 'fov_scale':[f/gt_fov for f in policy['horizontal_fov_deg']]}
        found = violations(active, cam["eye"], cam["target"], cam.get("horizontal_fov", cam.get("fov")), gt_fov)
        if found:
            out.append(f"frame {i}/{samples - 1}: " + "; ".join(found))
    return out
