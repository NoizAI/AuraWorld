"""Build primitive subject groups listed in `semantics.json` under `subject_library`.

Each `introduced-<kind>` group has a support site and a scale based on the scene's
person height. Scene builders can register additional kinds with `register_subject`.
"""
from __future__ import annotations

import math

import numpy as np

from ..core import digest, require
from ..world.geometry import primitive, rotate
from ..world.support import STEP, WALKABLE_DEG, Support

_SCENE_SUBJECTS: dict = {}

# Relative proportions (fractions of the scene's person height) and colors.
ANIMAL_KINDS = ("dog", "cat", "deer", "fox", "bird")

GREY, DARK, SKIN, CLOTH, BROWN, GREEN = ([.55, .55, .55, 1], [.25, .25, .27, 1], [.74, .62, .52, 1],
                                         [.28, .45, .61, 1], [.46, .36, .26, 1], [.34, .46, .33, 1])


def register_subject(scene_id: str, kind: str):
    def wrap(function):
        _SCENE_SUBJECTS[(scene_id, kind)] = function
        return function
    return wrap


def _parts(kind, h):
    """(name, shape, offset [x, y, z of part center above floor], size) in scene units."""
    if kind == "person":
        return [("leg-left", "cylinder", [-.06 * h, 0, .25 * h], [.09 * h, .09 * h, .5 * h]),
                ("leg-right", "cylinder", [.06 * h, 0, .25 * h], [.09 * h, .09 * h, .5 * h]),
                ("torso", "box", [0, 0, .64 * h], [.26 * h, .15 * h, .3 * h]),
                ("arm-left", "cylinder", [-.16 * h, 0, .63 * h], [.06 * h, .06 * h, .3 * h]),
                ("arm-right", "cylinder", [.16 * h, 0, .63 * h], [.06 * h, .06 * h, .3 * h]),
                ("neck", "cylinder", [0, 0, .81 * h], [.06 * h, .06 * h, .06 * h]),
                ("head", "sphere", [0, 0, .9 * h], [.13 * h, .14 * h, .15 * h])], CLOTH
    if kind in ("dog", "cat", "deer", "fox"):
        # `scale` is the shoulder height; every part overlaps its neighbour so the
        # subject is one connected body standing on four supported feet.
        scale = {"dog": .34, "cat": .2, "deer": .62, "fox": .26}[kind] * h
        leg = .55 * scale                       # floor to body underside
        body_h = .45 * scale
        body_z = leg + body_h / 2 - .06 * scale
        parts = [("body", "sphere", [0, 0, body_z], [.42 * scale, 1.0 * scale, body_h]),
                 ("neck", "box", [0, .42 * scale, body_z + .22 * scale], [.16 * scale, .22 * scale, .34 * scale]),
                 ("head", "sphere", [0, .55 * scale, body_z + .42 * scale], [.26 * scale, .36 * scale, .26 * scale]),
                 ("tail", "box", [0, -.58 * scale, body_z + .02 * scale], [.07 * scale, .3 * scale, .07 * scale])]
        for i, (x, y) in enumerate(((-.12, .3), (.12, .3), (-.12, -.3), (.12, -.3))):
            top = leg + .08 * scale             # legs reach into the body
            parts.append((f"leg-{i}", "cylinder", [x * scale, y * scale, top / 2], [.1 * scale, .1 * scale, top]))
        return parts, BROWN
    if kind == "bird":
        s = .12 * h
        return [("body", "sphere", [0, 0, .62 * h], [.5 * s, 1.0 * s, .5 * s]),
                ("head", "sphere", [0, .55 * s, .62 * h + .25 * s], [.35 * s, .35 * s, .35 * s]),
                ("wing-left", "box", [-.55 * s, 0, .62 * h], [.7 * s, .5 * s, .05 * s]),
                ("wing-right", "box", [.55 * s, 0, .62 * h], [.7 * s, .5 * s, .05 * s])], BROWN
    if kind == "box":
        s = .28 * h
        return [("body", "box", [0, 0, s / 2], [s, .8 * s, s])], [.62, .5, .36, 1]
    if kind == "barrel":
        s = .5 * h
        return [("body", "cylinder", [0, 0, s / 2], [.55 * s, .55 * s, s])], BROWN
    if kind == "cart":
        s = .5 * h
        return [("bed", "box", [0, 0, .45 * s], [.7 * s, 1.1 * s, .3 * s]),
                ("wheel-left", "cylinder:x", [-.38 * s, 0, .2 * s], [.06 * s, .4 * s, .4 * s]),
                ("wheel-right", "cylinder:x", [.38 * s, 0, .2 * s], [.06 * s, .4 * s, .4 * s])], BROWN
    if kind == "lantern":
        s = .22 * h
        return [("post", "cylinder", [0, 0, .5 * s], [.15 * s, .15 * s, s]),
                ("lamp", "sphere", [0, 0, s + .2 * s], [.45 * s, .45 * s, .5 * s])], [.9, .7, .35, 1]
    if kind == "bicycle":
        s = .55 * h
        return [("wheel-front", "cylinder:x", [0, .42 * s, .3 * s], [.06 * s, .6 * s, .6 * s]),
                ("wheel-back", "cylinder:x", [0, -.42 * s, .3 * s], [.06 * s, .6 * s, .6 * s]),
                ("frame", "box", [0, 0, .5 * s], [.06 * s, .9 * s, .08 * s]),
                ("fork-front", "box", [0, .42 * s, .42 * s], [.05 * s, .05 * s, .2 * s]),
                ("fork-back", "box", [0, -.42 * s, .42 * s], [.05 * s, .05 * s, .2 * s]),
                ("post", "box", [0, -.2 * s, .62 * s], [.05 * s, .05 * s, .2 * s]),
                ("seat", "box", [0, -.2 * s, .74 * s], [.12 * s, .25 * s, .05 * s])], DARK
    raise KeyError(kind)


GENERIC = ("person", *ANIMAL_KINDS, "box", "barrel", "cart", "lantern", "bicycle")
MOVING = {"person": .35, "dog": .45, "cat": .3, "deer": .55, "fox": .45, "bird": .6, "cart": .3, "bicycle": .5}
FLOATING = {"bird"}


def available(scene):
    library = scene.semantics.get("subject_library") or {}
    kinds = list(library.get("kinds", []))
    scene_kinds = [k for (sid, k) in _SCENE_SUBJECTS if sid == scene.id]
    return sorted(set(kinds) | set(scene_kinds))


def builder(scene, kind):
    custom = _SCENE_SUBJECTS.get((scene.id, kind))
    if custom:
        return custom
    require(kind in GENERIC, f"Scene {scene.id} declares unknown subject {kind!r}")
    return lambda *, scene, rng: generic(scene, kind, rng)


def _supported_motion(support, site, delta):
    """Only automate motion whose entire centre path lies on one walkable triangle.

    Linear XYZ interpolation stays on that plane, including between keyframes. More complex
    paths need a dedicated motion builder; sampling endpoints alone could miss a narrow gap.
    """
    if support is None:
        return None
    end = site + delta
    found = support.walkable(*end[:2], near=site[2])
    if found is None:
        return None
    end[2] = found[0]
    for index in support.candidates(*site[:2]):
        if support.nz[index] < math.cos(math.radians(WALKABLE_DEG)):
            continue
        a, b, c = support.tris[index]
        basis = np.column_stack((b[:2] - a[:2], c[:2] - a[:2]))
        uv = np.linalg.solve(basis, (np.array([site, end])[:, :2] - a[:2]).T).T
        if np.all(uv >= -1e-9) and np.all(uv.sum(axis=1) <= 1 + 1e-9):
            heights = a[2] + uv[:, 0] * (b[2] - a[2]) + uv[:, 1] * (c[2] - a[2])
            if np.allclose(heights, [site[2], end[2]], atol=1e-6, rtol=0):
                return (end - site).tolist()
    return None


def generic(scene, kind, rng, *, at=None, yaw=None, height=None):
    """A subject at the scene site (random offset and heading), or exactly `at` / `yaw` when given."""
    library = scene.semantics.get("subject_library") or {}
    site_key = library.get("site", "actor_site")
    h = float(height or scene.spec.get(library.get("height_reference", "person_height"), 1.7))
    site = np.asarray(at if at is not None else scene.spec[site_key], float).copy()
    support = None
    if at is None:
        candidate = site + [rng.uniform(-.15, .15), rng.uniform(-.15, .15), 0]
        if scene.world.get("entities"):
            # A scene's candidate loop shares the index; content binding also covers in-place edits.
            binding = digest(scene.world)
            cached = getattr(scene, "_generic_support", None)
            if cached is None or cached[0] != binding:
                cached = (binding, Support(scene.world))
                scene._generic_support = cached
            support = cached[1]
            anchor = support.walkable(*site[:2], near=site[2])
            require(anchor is not None, "The declared subject site has no walkable support")
            site[2] = anchor[0]
            found = support.walkable(*candidate[:2], near=site[2])
            if found is not None and abs(found[0] - site[2]) <= STEP \
                    and support.clear(*candidate[:2], found[0] + .02, h):
                candidate[2] = found[0]
                site = candidate
            require(support.clear(*site[:2], site[2] + .02, h), "The subject site has no clear standing space")
    yaw = rng.uniform(0, 360) if yaw is None else float(yaw)
    parts, color = _parts(kind, h)
    root = f"introduced-{kind}"
    additions = []
    q = math.radians(yaw)
    for name, shape, offset, size in parts:
        x, y = offset[0] * math.cos(q) - offset[1] * math.sin(q), offset[0] * math.sin(q) + offset[1] * math.cos(q)
        center = (site + [x, y, offset[2]]).tolist()
        shape, _, axis = shape.partition(":")
        extra = {"axis": axis} if axis else {}
        additions.append(primitive(shape, f"{root}-{name}", center, size,
                                   SKIN if name == "head" and kind == "person" else color,
                                   parent=root, scope="declared_completion", yaw=yaw, **extra))
    top = max(e["position"][2] for e in additions)
    focus_z = float(site[2]) + (top - float(site[2])) * .6
    objects = {}
    focus = [[site[0], site[1], focus_z], [site[0], site[1], focus_z]]
    if kind in MOVING and at is None and rng.random() < .75:
        step = MOVING[kind] * h
        direction = [math.cos(q + math.pi / 2), math.sin(q + math.pi / 2), 0]
        delta = _supported_motion(support, site, np.asarray(direction) * step)
        start = rng.uniform(.1, .3)
        if delta is not None:
            objects[root] = {"translation": [[0, [0, 0, 0]], [round(start, 3), [0, 0, 0]], [1, delta]]}
            focus[1] = (np.asarray(focus[0]) + delta).tolist()
    bounds = np.concatenate([rotate(e.get("quaternion", [0, 0, 0, 1]), e["vertices"]) + e["position"]
                             for e in additions])
    # Record measured subject height separately from the person-height scale used to build it.
    metadata = {"root": root, "dimensions": (bounds.max(0) - bounds.min(0)).round(4).tolist(),
                "height_reference": round(float(bounds.max(0)[2] - bounds.min(0)[2]), 4),
                "height_scale": h, "floating": kind in FLOATING}
    return {"additions": additions, "objects": objects, "focus": focus, "metadata": metadata}


def connected(additions, tolerance=0.01):
    """True when the parts form one connected group (axis-aligned bounds touch or overlap)."""
    boxes = []
    for e in additions:
        v = rotate(e.get("quaternion", [0, 0, 0, 1]), e["vertices"]) + e["position"]
        boxes.append((v.min(0) - tolerance, v.max(0) + tolerance))
    reached, frontier = {0}, [0]
    while frontier:
        i = frontier.pop()
        for j, (lo, hi) in enumerate(boxes):
            if j not in reached and np.all(boxes[i][0] <= hi) and np.all(lo <= boxes[i][1]):
                reached.add(j)
                frontier.append(j)
    return len(reached) == len(boxes)
