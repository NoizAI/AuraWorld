"""Build animal and object proxies at the requested size using colours from the reference.

`size_m` gives width, depth and height. Shapes face +Y and rest on Z = 0.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SHAPES = ("sphere", "box", "cylinder", "cone", "rod", "container", "flat", "quadruped", "bird")
TOPOLOGY = {'container': 'open-shell-v1', 'bird': 'simple-biped-v1', 'box': 'closed-solid-v1'}
COLLISION_GEOMETRY = {'container': 'component_meshes'}


def palette(image: Path, colours: int = 3) -> list[list[float]]:
    """The reference image's main colours, most common first, away from its plain background."""
    from PIL import Image
    with Image.open(image) as im:
        a = np.asarray(im.convert("RGB").resize((128, 128)), float) / 255
    border = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)])
    background = np.median(border, axis=0)
    pixels = a.reshape(-1, 3)
    pixels = pixels[np.linalg.norm(pixels - background, axis=1) > 0.12]
    if len(pixels) < 50:
        pixels = a.reshape(-1, 3)
    rng = np.random.default_rng(0)
    centres = pixels[rng.choice(len(pixels), colours, replace=False)]
    for _ in range(12):
        label = np.argmin(((pixels[:, None] - centres[None]) ** 2).sum(-1), axis=1)
        centres = np.array([pixels[label == k].mean(0) if (label == k).any() else centres[k] for k in range(colours)])
    counts = np.bincount(label, minlength=colours)
    return [[round(float(v), 3) for v in centres[k]] + [1.0] for k in np.argsort(-counts)]


def _part(pid, shape, size, offset, rgba, feature, **extra):
    return {"id": pid, "shape": shape, "size": [max(float(v), 1e-3) for v in size],
            "offset": [float(v) for v in offset], "rgba": rgba, "feature": feature, **extra}


def recipe(shape: str, size_m, colours) -> dict:
    """An object recipe (`mesh.JSON_SCHEMA`) for a generic shape at `size_m`."""
    x, y, z = (float(v) for v in size_m)
    main, second, third = (colours + colours[:1] * 3)[:3]
    if shape == "sphere":
        parts = [_part("body", "ellipsoid", [x, y, z], [0, 0, z / 2], main, "body")]
    elif shape == "box":
        parts = [_part("body", "box", [x, y, z], [0, 0, z / 2], main, "body"),
                 _part("top", "box", [x * 0.98, y * 0.98, z * 0.06], [0, 0, z * 0.97], main, "top")]
    elif shape == "cylinder":
        parts = [_part("body", "cylinder", [x, y, z * 0.9], [0, 0, z * 0.45], main, "body"),
                 _part("top", "cylinder", [x * 0.85, y * 0.85, z * 0.1], [0, 0, z * 0.95], second, "top")]
    elif shape == "cone":
        parts = [_part("body", "taperedrod", [x, y, z], [0, 0, z / 2], main, "body", taper=[0.05, 0.05])]
    elif shape == "rod":            # lying along y
        q = [0.7071068, 0.0, 0.0, 0.7071068]
        parts = [_part("body", "cylinder", [x, z, y], [0, 0, z / 2], main, "body", quaternion=q)]
    elif shape == "container":      # open vessel: wall, darker inside, base
        thickness = min(x, y) * .05
        base = z * .04
        parts = [_part("wall", "box", [thickness, y, z], [-(x-thickness)/2, 0, z/2], main, "wall"),
                 _part("wall_r", "box", [thickness, y, z], [(x-thickness)/2, 0, z/2], main, "wall"),
                 _part("wall_f", "box", [x-2*thickness, thickness, z], [0, (y-thickness)/2, z/2], main, "wall"),
                 _part("wall_b", "box", [x-2*thickness, thickness, z], [0, -(y-thickness)/2, z/2], main, "wall"),
                 _part("base", "box", [x-2*thickness, y-2*thickness, base], [0, 0, base/2], second, "base")]
    elif shape == "flat":
        parts = [_part("body", "box", [x, y, z], [0, 0, z / 2], main, "body")]
    elif shape == "quadruped":
        leg = z * 0.42
        body_h = z * 0.4
        parts = [_part("body", "ellipsoid", [x * 0.9, y * 0.62, body_h], [0, -y * 0.05, leg + body_h / 2], main, "body"),
                 _part("neck", "ellipsoid", [x * 0.45, y * 0.2, z * 0.3], [0, y * 0.27, z * 0.68], main, "neck"),
                 _part("head", "ellipsoid", [x * 0.6, y * 0.22, z * 0.28], [0, y * 0.36, z * 0.82], main, "head"),
                 _part("snout", "ellipsoid", [x * 0.3, y * 0.14, z * 0.12], [0, y * 0.45, z * 0.78], second, "snout"),
                 _part("tail", "taperedrod", [x * 0.15, x * 0.15, y * 0.3], [0, -y * 0.42, leg + body_h * 0.8], second,
                       "tail", taper=[0.3, 0.3], quaternion=[0.5, 0.0, 0.0, 0.8660254])]
        for i, (sx, sy) in enumerate(((-1, 1), (1, 1), (-1, -1), (1, -1))):
            parts.append(_part(f"leg{i}", "taperedrod", [x * 0.18, x * 0.18, leg * 1.1], [sx * x * 0.28, sy * y * 0.22, leg * 0.55],
                               third, "leg", taper=[0.7, 0.7]))
    elif shape == "bird":
        parts = [_part("body", "ellipsoid", [x * 0.35, y * 0.55, z * 0.5], [0, 0, z * 0.45], main, "body"),
                 _part("neck", "ellipsoid", [x * 0.18, y * 0.24, z * 0.26], [0, y * 0.17, z * 0.64], main, "neck"),
                 _part("head", "ellipsoid", [x * 0.22, y * 0.2, z * 0.3], [0, y * 0.3, z * 0.8], main, "head"),
                 _part("beak", "taperedrod", [x * 0.06, x * 0.06, y * 0.15], [0, y * 0.45, z * 0.78], third, "beak",
                       taper=[0.1, 0.1], quaternion=[-0.7071068, 0.0, 0.0, 0.7071068]),
                 _part("wing_l", "ellipsoid", [x * 0.5, y * 0.4, z * 0.08], [-x * 0.25, -y * 0.02, z * 0.55], second, "wing"),
                 _part("wing_r", "ellipsoid", [x * 0.5, y * 0.4, z * 0.08], [x * 0.25, -y * 0.02, z * 0.55], second, "wing"),
                 _part("tail", "box", [x * 0.2, y * 0.3, z * 0.05], [0, -y * 0.35, z * 0.4], second, "tail")]
        for i, side in enumerate((-1, 1)):
            parts.append(_part(f"leg{i}", "box", [x * 0.05, y * 0.05, z * 0.25],
                               [side * x * 0.09, 0, z * 0.125], third, "leg"))
    else:
        raise ValueError(f"unknown shape {shape!r}")
    return {"schema": "worldharness-object-recipe-v1", "units": "m",
            "description": f"generic {shape} assembled in code at the declared size, coloured from the reference image",
            "parts": parts}


def build(shape: str, size_m, reference: Path, reference_binding: dict) -> dict:
    """The object asset of a code-assembled shape, scaled exactly to `size_m`, lowest point at z = 0."""
    from .mesh import compile_recipe
    asset = compile_recipe(recipe(shape, size_m, palette(reference)), reference=reference_binding)
    asset = fit(asset, size_m)
    asset["assembled"] = {"shape": shape, "method": "code template, colours from the reference image"}
    if shape in TOPOLOGY:asset["assembled"]["topology"] = TOPOLOGY[shape]
    if shape in COLLISION_GEOMETRY:asset['collision_geometry'] = COLLISION_GEOMETRY[shape]
    return asset


def fit(asset, size_m):
    """Scale existing meshes to declared metric extents, preserving identity and topology."""
    from copy import deepcopy
    from ...proxy.motion import object_assets
    asset = deepcopy(asset)
    asset.pop('sha256', None)
    meshes = object_assets.local_geometry(asset)
    points = np.concatenate([np.asarray(m["vertices"]) for m in meshes])
    lo, hi = points.min(0), points.max(0)
    scale = np.asarray(size_m, float) / np.maximum(hi - lo, 1e-6)
    centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    for m in meshes:
        m["vertices"] = ((np.asarray(m["vertices"]) - centre) * scale).tolist()
    asset["meshes"] = meshes
    asset.pop("bounds", None)
    object_assets.validate(asset)
    asset["bounds"] = object_assets.bounds(asset)
    return asset
