"""Reference-derived object meshes: a compact recipe a model writes after looking at the reference.

The recipe lists parts (ellipsoid, tapered rod, box, cylinder, explicit mesh) in metres around the
body origin; `compile_recipe` expands it into a `proxy.motion.object_assets` asset. Geometry
validation is not likeness approval.
"""
from __future__ import annotations

import math
from copy import deepcopy

import numpy as np

from ...contracts import validate_json
from ...core import digest, require
from ...proxy.motion import object_assets

SCHEMA = "worldharness-object-recipe-v1"
VEC = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}
JSON_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["schema", "units", "description", "parts"],
    "properties": {
        "schema": {"type": "string", "enum": [SCHEMA]}, "units": {"type": "string", "enum": ["m"]},
        "description": {"type": "string"},
        "parts": {"type": "array", "minItems": 1, "maxItems": 64, "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "shape", "rgba", "feature"],
            "properties": {
                "id": {"type": "string"}, "feature": {"type": "string"},
                "shape": {"type": "string", "enum": ["ellipsoid", "taperedrod", "box", "cylinder", "mesh"]},
                "size": VEC, "offset": VEC,
                "rgba": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"}},
                "quaternion": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"}},
                "vertices": {"type": "array", "maxItems": 10000, "items": VEC},
                "indices": {"type": "array", "maxItems": 60000, "items": {"type": "integer"}},
                "segments": {"type": "integer"}, "rings": {"type": "integer"},
                "taper": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}}}}}}


def _ellipsoid(size, segments, rings):
    rx, ry, rz = np.asarray(size) / 2
    vertices = [[0., 0., float(rz)]]
    for i in range(1, rings):
        theta = math.pi * i / rings
        for j in range(segments):
            phi = 2 * math.pi * j / segments
            vertices.append([rx * math.sin(theta) * math.cos(phi), ry * math.sin(theta) * math.sin(phi),
                             rz * math.cos(theta)])
    south = len(vertices)
    vertices.append([0., 0., float(-rz)])
    triangles = []
    for j in range(segments):
        triangles += [0, 1 + j, 1 + (j + 1) % segments]
    for i in range(rings - 2):
        a, b = 1 + i * segments, 1 + (i + 1) * segments
        for j in range(segments):
            k = (j + 1) % segments
            triangles += [a + j, b + j, b + k, a + j, b + k, a + k]
    last = 1 + (rings - 2) * segments
    for j in range(segments):
        triangles += [south, last + (j + 1) % segments, last + j]
    return vertices, triangles


def _rod(size, segments, taper):
    rx, ry, half = np.asarray(size) / 2
    vertices = []
    for z, tx, ty in [(-half, 1., 1.), (half, taper[0], taper[1])]:
        for j in range(segments):
            phi = 2 * math.pi * j / segments
            vertices.append([rx * tx * math.cos(phi), ry * ty * math.sin(phi), z])
    vertices.extend([[0., 0., -half], [0., 0., half]])
    triangles = []
    for j in range(segments):
        k = (j + 1) % segments
        triangles += [j, k, segments + k, j, segments + k, segments + j,
                      2 * segments, k, j, 2 * segments + 1, segments + j, segments + k]
    return vertices, triangles


def _box(size):
    half = np.asarray(size) / 2
    vertices = [(half * v).tolist() for v in [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                                             (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]]
    return vertices, [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6,
                      3, 0, 4, 3, 4, 7]


def compile_recipe(recipe: dict, *, reference: dict) -> dict:
    """The object asset of a recipe (unsealed), bound to its reference image binding."""
    validate_json(recipe, JSON_SCHEMA)
    meshes = []
    for part in recipe["parts"]:
        shape = part["shape"]
        require(1 <= len(part["id"]) <= 80, "part id length 1..80")
        require(shape == "ellipsoid" or "rings" not in part, "rings applies only to ellipsoids")
        require(shape == "taperedrod" or "taper" not in part, "taper applies only to tapered rods")
        require(shape != "taperedrod" or "taper" in part, "a tapered rod needs taper")
        require(shape not in ("box", "mesh") or "segments" not in part, f"a {shape} has no segment count")
        if shape == "mesh":
            require("vertices" in part and "indices" in part and "size" not in part,
                    "a mesh part has vertices and indices, not size")
            vertices, indices = part["vertices"], part["indices"]
        else:
            size = np.asarray(part.get("size"), float)
            require(size.shape == (3,) and np.isfinite(size).all() and ((size > 1e-5) & (size <= 100)).all(),
                    f"part {part['id']}: size must be three positive metres")
            if shape == "ellipsoid":
                vertices, indices = _ellipsoid(size, int(np.clip(part.get("segments", 20), 8, 48)),
                                               int(np.clip(part.get("rings", 10), 4, 24)))
            elif shape == "box":
                vertices, indices = _box(size)
            else:
                taper = part.get("taper", [1, 1]) if shape == "taperedrod" else [1, 1]
                vertices, indices = _rod(size, int(np.clip(part.get("segments", 16), 8, 48)), taper)
        q = np.asarray(part.get("quaternion", [0, 0, 0, 1]), float)
        require(q.shape == (4,) and np.isfinite(q).all() and abs(np.linalg.norm(q) - 1) <= 1e-3,
                f"part {part['id']}: quaternion must be normalized")
        rgba = [float(v) for v in part["rgba"]]
        require(all(0 <= v <= 1 for v in rgba) and rgba[3] > 0, f"part {part['id']}: rgba in 0..1")
        meshes.append({"id": part["id"], "vertices": np.asarray(vertices, float).tolist(), "indices": list(indices),
                       "offset": deepcopy(part.get("offset", [0, 0, 0])), "quaternion": (q / np.linalg.norm(q)).tolist(),
                       "rgba": rgba, "feature": part["feature"]})
    asset = {"schema": object_assets.SCHEMA, "kind": "object", "units": "m", "meshes": meshes,
             "reference": deepcopy(reference), "recipe_sha256": digest(recipe),
             "features": sorted({p["feature"] for p in recipe["parts"]}), "identity_verified": False,
             "description": recipe["description"]}
    object_assets.validate(asset)
    asset["bounds"] = object_assets.bounds(asset)
    require(max(asset["bounds"]["extent"]) > 1e-3, "the recipe has no useful extent")
    return asset


def fits(asset: dict, size_m, tolerance: float = 0.15) -> list[str]:
    """Why the asset's extent is not the declared size (empty when it is within `tolerance`)."""
    extent = asset["bounds"]["extent"]
    return [f"extent {extent[i]:.3f} m on {'XYZ'[i]} against the declared {size_m[i]:.3f} m"
            for i in range(3) if abs(extent[i] / size_m[i] - 1) > tolerance]
