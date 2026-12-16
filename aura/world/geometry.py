"""Evaluate camera and entity tracks over normalized time [0, 1].

In `worldharness-world-v1`, revolute joints rotate about a pivot in degrees,
prismatic joints translate in scene units, and material joints interpolate
between `off_rgba` and `on_rgba` over [0, 1].
"""
from __future__ import annotations

import math
from bisect import bisect_right
from copy import deepcopy

import numpy as np

from ..core import require

JOINT_KINDS = ("revolute", "prismatic", "material")
SCOPES = ("observed", "inferred", "declared_completion", "background")
EXPORTED_ENTITY_FIELDS={'id','vertices','indices','position','quaternion','rgba',
                        'motion','parent','collision','scope'}


def inherit_export_annotations(source, exported):
    """Bind semantic annotations by exact ID without replacing any exported mesh or motion."""
    originals={e['id']:e for e in source.get('entities',[])}
    entities=[]
    for value in exported['entities']:
        entity=dict(value)
        original=originals.get(entity['id'],{})
        for field,value in original.items():
            if field in EXPORTED_ENTITY_FIELDS:continue
            require(field not in entity or entity[field]==value,
                    f"Exported {field} conflicts with source entity {entity['id']}")
            entity[field]=deepcopy(value)
        entities.append(entity)
    return {**exported,'entities':entities}


def rotate(q, vertices):
    """Rotate (..., 3) points with one XYZW quaternion."""
    x, y, z, w = np.asarray(q, dtype=float)
    vx, vy, vz = np.moveaxis(np.asarray(vertices, dtype=float), -1, 0)
    # Expand v + 2 * cross(q.xyz, cross(q.xyz, v) + w * v) for small per-joint calls.
    tx = y * vz - z * vy + w * vx
    ty = z * vx - x * vz + w * vy
    tz = x * vy - y * vx + w * vz
    return np.stack((vx + 2 * (y * tz - z * ty),
                     vy + 2 * (z * tx - x * tz),
                     vz + 2 * (x * ty - y * tx)), axis=-1)


def multiply(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return [w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X,
            w * Z + x * Y - y * X + z * W, w * W - x * X - y * Y - z * Z]


def axisquat(axis, degrees):
    a = math.radians(degrees) / 2
    return [*(np.asarray(axis, dtype=float) * math.sin(a)), math.cos(a)]


def box(name, center, size, rgba, *, motion="fixed", parent=None, scope="observed", cls=None):
    half = np.asarray(size, dtype=float) / 2
    vertices = [(half * [x, y, z]).tolist() for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
    entity = {"id": name, "vertices": vertices,
              "indices": [0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4,
                          2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5],
              "position": list(center), "quaternion": [0, 0, 0, 1], "rgba": list(rgba),
              "motion": motion, "parent": parent, "collision": True, "scope": scope}
    if cls:
        entity["class"] = cls
    return entity


def euler_quat(rotation_deg):
    """Quaternion for intrinsic rotations about X, then Y, then Z (degrees): q = qz * qy * qx."""
    rx, ry, rz = (float(v) for v in rotation_deg)
    q = [0.0, 0.0, 0.0, 1.0]
    for axis, angle in (([0, 0, 1], rz), ([0, 1, 0], ry), ([1, 0, 0], rx)):
        if angle:
            q = multiply(q, axisquat(axis, angle))
    return q


def _entity(name, vertices, indices, center, rgba, motion, parent, scope, cls, yaw):
    entity = {"id": name, "vertices": [list(map(float, v)) for v in vertices], "indices": list(indices),
              "position": list(map(float, center)), "quaternion": axisquat([0, 0, 1], yaw) if yaw else [0, 0, 0, 1],
              "rgba": list(rgba), "motion": motion, "parent": parent, "collision": True, "scope": scope}
    if cls:
        entity["class"] = cls
    return entity


def _ring(radius_x, radius_y, z, sides):
    return [[radius_x * math.cos(2 * math.pi * i / sides), radius_y * math.sin(2 * math.pi * i / sides), z]
            for i in range(sides)]


_AXIS_ORDER = {"z": (0, 1, 2), "x": (2, 1, 0), "y": (0, 2, 1)}


def _orient(entity, axis):
    """Turn a z-axis primitive so its axis lies along `axis`; keeps outward winding."""
    if axis == "z":
        return entity
    order = _AXIS_ORDER[axis]
    entity["vertices"] = [[v[order[0]], v[order[1]], v[order[2]]] for v in entity["vertices"]]
    tri = entity["indices"]
    entity["indices"] = [i for k in range(0, len(tri), 3) for i in (tri[k], tri[k + 2], tri[k + 1])]
    return entity


def cylinder(name, center, size, rgba, *, sides=12, top_scale=1.0, motion="fixed", parent=None,
             scope="observed", cls=None, yaw=0.0, axis="z"):
    """Elliptic prism/frustum with bounding size = [x, y, z] and its axis along `axis` (z: upright).

    top_scale 0 makes a cone. A wheel is `cylinder(..., size=[thickness, d, d], axis="x")`.
    """
    require(axis in _AXIS_ORDER, f"Unknown cylinder axis {axis!r}")
    if axis != "z":
        order = _AXIS_ORDER[axis]
        canonical = [size[order[0]], size[order[1]], size[order[2]]]
        return _orient(cylinder(name, center, canonical, rgba, sides=sides, top_scale=top_scale, motion=motion,
                                parent=parent, scope=scope, cls=cls, yaw=yaw), axis)
    w, d, h = (float(v) / 2 for v in size)
    bottom = _ring(w, d, -h, sides)
    top = _ring(w * top_scale, d * top_scale, h, sides) if top_scale > 0 else [[0.0, 0.0, h]]
    vertices = bottom + top + [[0.0, 0.0, -h]]
    indices, base = [], len(vertices) - 1
    for i in range(sides):
        j = (i + 1) % sides
        indices += [base, j, i]
        if top_scale > 0:
            indices += [i, j, sides + j, i, sides + j, sides + i]
        else:
            indices += [i, j, sides]
    if top_scale > 0:
        vertices.append([0.0, 0.0, h])
        cap = len(vertices) - 1
        for i in range(sides):
            indices += [cap, sides + i, sides + (i + 1) % sides]
    return _entity(name, vertices, indices, center, rgba, motion, parent, scope, cls, yaw)


def cone(name, center, size, rgba, **kw):
    return cylinder(name, center, size, rgba, top_scale=0.0, **kw)


def sphere(name, center, size, rgba, *, rings=6, sides=12, hemisphere=False, motion="fixed", parent=None,
           scope="observed", cls=None, yaw=0.0):
    """Ellipsoid (or upper half, `hemisphere`) with size = [width, depth, height]."""
    w, d, h = (float(v) / 2 for v in size)
    if hemisphere:
        h *= 2
    lo = 0 if hemisphere else -rings // 2
    levels = [math.pi / 2 * k / (rings // 2) for k in range(lo, rings // 2 + 1)]
    vertices, rows = [], []
    for phi in levels[:-1]:
        rows.append(len(vertices))
        vertices += _ring(w * math.cos(phi), d * math.cos(phi), h * math.sin(phi) - (h / 2 if hemisphere else 0), sides)
    vertices.append([0.0, 0.0, h - (h / 2 if hemisphere else 0)])
    top = len(vertices) - 1
    vertices.append([0.0, 0.0, h * math.sin(levels[0]) - (h / 2 if hemisphere else 0)])
    bottom = len(vertices) - 1
    indices = []
    for a, b in zip(rows, rows[1:]):
        for i in range(sides):
            j = (i + 1) % sides
            indices += [a + i, a + j, b + j, a + i, b + j, b + i]
    last = rows[-1]
    for i in range(sides):
        j = (i + 1) % sides
        indices += [last + i, last + j, top, rows[0] + j, rows[0] + i, bottom]
    return _entity(name, vertices, indices, center, rgba, motion, parent, scope, cls, yaw)


def _triangulate(polygon):
    """Ear clipping for a simple polygon [[x, y], ...] (either winding). Returns index triples."""
    pts = [tuple(map(float, p)) for p in polygon]
    area = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    order = list(range(len(pts))) if area > 0 else list(reversed(range(len(pts))))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0

    triangles = []
    while len(order) > 3:
        for k in range(len(order)):
            i, j, n = order[k - 1], order[k], order[(k + 1) % len(order)]
            a, b, c = pts[i], pts[j], pts[n]
            if cross(a, b, c) <= 1e-12:
                continue
            if any(inside(pts[m], a, b, c) for m in order if m not in (i, j, n)):
                continue
            triangles.append((i, j, n))
            order.pop(k)
            break
        else:
            raise ValueError("polygon is not simple")
    triangles.append(tuple(order))
    return triangles


def prism(name, polygon, z0, z1, rgba, *, motion="fixed", parent=None, scope="observed", cls=None):
    """Vertical extrusion of a simple ground polygon [[x, y], ...] (world coordinates) from z0 to z1."""
    require(len(polygon) >= 3 and z1 > z0, f"{name}: prism needs >= 3 points and z1 > z0")
    n = len(polygon)
    cx = sum(p[0] for p in polygon) / n
    cy = sum(p[1] for p in polygon) / n
    cz = (z0 + z1) / 2
    local = [[p[0] - cx, p[1] - cy] for p in polygon]
    vertices = [[x, y, z0 - cz] for x, y in local] + [[x, y, z1 - cz] for x, y in local]
    tris = _triangulate(local)
    indices = []
    for a, b, c in tris:
        indices += [n + a, n + b, n + c, c, b, a]
    ccw = sum(local[i][0] * local[(i + 1) % n][1] - local[(i + 1) % n][0] * local[i][1] for i in range(n)) > 0
    for i in range(n):
        j = (i + 1) % n
        quad = [i, j, n + j, i, n + j, n + i] if ccw else [j, i, n + i, j, n + i, n + j]
        indices += quad
    return _entity(name, vertices, indices, [cx, cy, cz], rgba, motion, parent, scope, cls, 0.0)


PRIMITIVES = {"box": None, "cylinder": cylinder, "cone": cone, "sphere": sphere,
              "hemisphere": lambda *a, **kw: sphere(*a, hemisphere=True, **kw)}


def primitive(shape, name, center, size, rgba, *, yaw=0.0, rotation=None, **kw):
    """Build one named primitive entity (box | cylinder | cone | sphere | hemisphere).

    `rotation` = [rx, ry, rz] degrees (X, then Y, then Z) replaces `yaw` when given,
    e.g. a pitched roof plane is a thin box with rotation [0, 30, 0].
    """
    require(shape in PRIMITIVES, f"Unknown primitive shape {shape!r}")
    require(len(size) == 3 and all(v > 0 for v in size), f"{name}: size must be three positive numbers")
    if shape == "box":
        entity = box(name, center, size, rgba, **kw)
    else:
        entity = PRIMITIVES[shape](name, center, size, rgba, **kw)
    if rotation is not None and any(rotation):
        entity["quaternion"] = euler_quat(rotation)
    elif yaw:
        entity["quaternion"] = axisquat([0, 0, 1], yaw)
    return entity


def interpolate(keys, fraction):
    """Piecewise smoothstep between keyframes [(t, value), ...] covering [0, 1]."""
    require(keys and keys[0][0] == 0 and keys[-1][0] == 1, "Tracks must cover [0,1]")
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        if fraction <= t1:
            u = max(0.0, min(1.0, (fraction - t0) / (t1 - t0)))
            u = u * u * (3 - 2 * u)
            return (np.asarray(a, dtype=float) * (1 - u) + np.asarray(b, dtype=float) * u).tolist()
    return keys[-1][1]


def validate_world(world):
    """Schema and joint integrity. Not a visual or dynamics verdict."""
    require(world.get("schema") in ("worldharness-world-v1", "data-engine-world-v1"), "Unknown world schema")
    ids = [e["id"] for e in world["entities"]]
    require(len(ids) == len(set(ids)), "Duplicate entity id")
    known = set(ids)
    for e in world["entities"]:
        require(len(e["indices"]) % 3 == 0 and max(e["indices"]) < len(e["vertices"]),
                f"Invalid mesh: {e['id']}")
        require(len(e["rgba"]) == 4 and all(0 <= c <= 1 for c in e["rgba"]), f"Invalid rgba: {e['id']}")
        require(e.get("scope", "observed") in SCOPES, f"Unknown scope: {e['id']}")
        # `parent` is a group key for object tracks (it may name a group, not an entity).
        require(e.get("parent") is None or isinstance(e["parent"], str), f"Invalid parent: {e['id']}")
    for name, joint in world.get("joints", {}).items():
        kind = joint.get("kind", "revolute")
        require(kind in JOINT_KINDS, f"Unknown joint kind: {name}")
        require(joint["members"] and set(joint["members"]) <= known, f"Joint members unknown: {name}")
        lo, hi = joint["limits"]
        require(lo <= 0 <= hi, f"Joint zero pose outside limits: {name}")
        if kind == "material":
            require(len(joint["on_rgba"]) == 4 and len(joint["off_rgba"]) == 4 and lo == 0 and hi == 1,
                    f"Material joint needs on/off rgba and limits [0,1]: {name}")
        else:
            require(len(joint["axis"]) == 3, f"Joint axis must be 3D: {name}")
            if kind == "revolute":
                require(len(joint["pivot"]) == 3, f"Revolute joint needs a pivot: {name}")
    for name, joint in world.get("joints", {}).items():
        for member in joint["members"]:
            entity = next(e for e in world["entities"] if e["id"] == member)
            if joint.get("kind", "revolute") != "material":
                require(entity.get("motion") == name, f"Member {member} must have motion={name}")
    return {"entities": len(ids), "joints": len(world.get("joints", {})),
            "triangles": sum(len(e["indices"]) // 3 for e in world["entities"])}


def _material_colors(world, joints):
    colors = {}
    for name, joint in world.get("joints", {}).items():
        if joint.get("kind") != "material":
            continue
        value = joints.get(name, 0.0)
        mixed = (np.asarray(joint["off_rgba"]) * (1 - value) + np.asarray(joint["on_rgba"]) * value).tolist()
        for member in joint["members"]:
            colors[member] = mixed
    return colors


def state_at(world, case, fraction):
    camera_spec = case["camera"]
    camera = {"eye": interpolate(camera_spec["eye"], fraction),
              "target": interpolate(camera_spec["target"], fraction),
              "up": interpolate(camera_spec["up"], fraction) if "up" in camera_spec else [0, 0, 1],
              "horizontal_fov": interpolate(camera_spec["fov_track"], fraction)
              if "fov_track" in camera_spec else camera_spec.get("fov", 62)}
    joints = dict(case.get("initial_joints", {}))
    joints.update({name: interpolate(track, fraction) for name, track in case.get("joints", {}).items()})
    colors = _material_colors(world, joints)
    objects = {}
    for e in world["entities"] + case.get("additions", []):
        position, quaternion = np.asarray(e["position"], dtype=float), list(e.get("quaternion", [0, 0, 0, 1]))
        exists = e.get("motion") != "asset"
        joint_name = e.get("motion")
        if joint_name in world.get("joints", {}):
            j = world["joints"][joint_name]
            value = joints.get(joint_name, 0)
            require(j["limits"][0] - 1e-9 <= value <= j["limits"][1] + 1e-9, f"Joint outside limits: {joint_name}")
            if j.get("kind") == "prismatic":
                position = position + np.asarray(j["axis"]) * value
            elif j.get("kind", "revolute") == "revolute":
                q, pivot = axisquat(j["axis"], value), np.asarray(j["pivot"])
                position = pivot + rotate(q, position - pivot)
                quaternion = multiply(q, quaternion)
        articulation = case.get("articulations", {}).get(e["id"])
        if articulation:
            q = axisquat(articulation["axis"], interpolate(articulation["degrees"], fraction))
            pivot = np.asarray(articulation["pivot"])
            position = pivot + rotate(q, position - pivot)
            quaternion = multiply(q, quaternion)
        track = case.get("objects", {}).get(e.get("parent") or e["id"])
        if track:
            exists = fraction >= track.get("appears_at", 0)
            if track.get("rotation"):
                rotation = track["rotation"]
                q = axisquat(rotation["axis"], interpolate(rotation["degrees"], fraction))
                pivot = np.asarray(rotation["pivot"])
                position = pivot + rotate(q, position - pivot)
                quaternion = multiply(q, quaternion)
            position = position + np.asarray(interpolate(track["translation"], fraction))
        objects[e["id"]] = {"position": position.tolist(), "quaternion": quaternion, "exists": exists}
        if e["id"] in colors:
            objects[e["id"]]["rgba"] = colors[e["id"]]
    for name, track in case.get("entity_tracks", {}).items():
        times = track["times"]
        index = max(0, min(len(times) - 1, bisect_right(times, fraction + 1e-12) - 1))
        objects[name] = {**objects[name], **track["poses"][index]}
    for name in case.get("environment", {}).get("hidden_entities", []):
        objects[name]["exists"] = False
    return {"camera": camera, "joints": joints, "objects": objects}
