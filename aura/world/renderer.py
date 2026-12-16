"""Render CPU proxies with PyBullet TinyRenderer and check camera clearance.

The scene's `near_clip` and `far_clip` settings define the visible depth range.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

from ..core import require

try:  # pybullet is an optional "render" dependency
    import pybullet as p
except ImportError:  # pragma: no cover - reported by `aw doctor`
    p = None

DEFAULT_LIGHT = {"direction": [-3, -4, 8], "ambient": 0.8, "diffuse": 0.2}


class Renderer:
    def __init__(self, world, additions=(), size=(768, 512), *, near_clip=0.025, far_clip=40.0,
                 probe_radius=0.06, background=None):
        require(p is not None, "pybullet is required for proxy rendering (pip install '.[render]')")
        require(0 < near_clip < far_clip, "Invalid clip planes")
        self.client = p.connect(p.DIRECT)
        self.size = tuple(size)
        self.near, self.far = float(near_clip), float(far_clip)
        self.background = background
        self.entities = world["entities"] + list(additions)
        self.mapping, self.translucent = {}, {}
        self.colors = {e["id"]: e["rgba"] for e in self.entities}
        self.collidable = {e["id"] for e in self.entities
                           if e.get("collision", True) and e.get("scope") != "background"}
        for e in self.entities:
            points = np.asarray(e["vertices"], float)
            triangles = points[np.asarray(e["indices"]).reshape(-1, 3)]
            normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            lengths = np.linalg.norm(normal, axis=1)
            normal = np.divide(normal, lengths[:, None], out=np.zeros_like(normal), where=lengths[:, None] > 1e-12)
            mesh = p.createVisualShape(p.GEOM_MESH, vertices=triangles.reshape(-1, 3).tolist(),
                                       indices=list(range(len(triangles) * 3)),
                                       normals=np.repeat(normal, 3, axis=0).tolist(),
                                       rgbaColor=e["rgba"], physicsClientId=self.client)
            collision = p.createCollisionShape(p.GEOM_MESH, vertices=e["vertices"], indices=e["indices"],
                                               flags=p.GEOM_FORCE_CONCAVE_TRIMESH, physicsClientId=self.client)
            self.mapping[e["id"]] = p.createMultiBody(0, collision, mesh, e["position"],
                                                      e.get("quaternion", [0, 0, 0, 1]),
                                                      physicsClientId=self.client)
            if 0 <= e["rgba"][3] < 1:
                self.translucent[e["id"]] = e["rgba"][3]
        sphere = p.createCollisionShape(p.GEOM_SPHERE, radius=probe_radius, physicsClientId=self.client)
        self.probe = p.createMultiBody(0, sphere, -1, physicsClientId=self.client)

    def apply(self, state):
        for name, obj in state["objects"].items():
            p.resetBasePositionAndOrientation(self.mapping[name],
                                              obj["position"] if obj["exists"] else [0, 0, -1000],
                                              obj["quaternion"], physicsClientId=self.client)
            color = obj.get("rgba")
            if color is not None and color != self.colors[name]:
                p.changeVisualShape(self.mapping[name], -1, rgbaColor=color, physicsClientId=self.client)
                self.colors[name] = color
                if color[3] < 1:
                    self.translucent[name] = color[3]
                else:
                    self.translucent.pop(name, None)
        p.resetBasePositionAndOrientation(self.probe, state["camera"]["eye"], [0, 0, 0, 1],
                                          physicsClientId=self.client)

    def _capture(self, view, projection):
        w, h = self.size
        return p.getCameraImage(w, h, view, projection, renderer=p.ER_TINY_RENDERER, shadow=0,
                                lightDirection=DEFAULT_LIGHT["direction"],
                                lightAmbientCoeff=DEFAULT_LIGHT["ambient"],
                                lightDiffuseCoeff=DEFAULT_LIGHT["diffuse"], physicsClientId=self.client)

    def render(self, state, *, ids=False):
        """RGB image and depth; with `ids`, also {entity id: boolean visibility mask}."""
        self.apply(state)
        c = state["camera"]
        w, h = self.size
        fov = math.degrees(2 * math.atan(math.tan(math.radians(c["horizontal_fov"] / 2)) / (w / h)))
        projection = p.computeProjectionMatrixFOV(fov, w / h, self.near, self.far)
        view = p.computeViewMatrix(c["eye"], c["target"], c["up"])
        _, _, rgba, depth, segmentation = self._capture(view, projection)
        rgb = np.asarray(rgba, dtype=np.uint8)[:, :, :3].copy()
        depth = np.asarray(depth)
        visible = [name for name in self.translucent if state["objects"][name]["exists"]]
        if visible:
            # TinyRenderer alpha is unreliable: render the opaque scene without the
            # translucent entities and composite only their front-most pixels.
            for name in visible:
                p.resetBasePositionAndOrientation(self.mapping[name], [0, 0, -1000], [0, 0, 0, 1],
                                                  physicsClientId=self.client)
            _, _, behind, _, _ = self._capture(view, projection)
            behind = np.asarray(behind, dtype=np.uint8)[:, :, :3]
            ids = np.asarray(segmentation) & ((1 << 24) - 1)
            for name in visible:
                alpha, mask = self.translucent[name], ids == self.mapping[name]
                rgb[mask] = np.round(alpha * rgb[mask] + (1 - alpha) * behind[mask]).astype(np.uint8)
                obj = state["objects"][name]
                p.resetBasePositionAndOrientation(self.mapping[name], obj["position"], obj["quaternion"],
                                                  physicsClientId=self.client)
        if self.background is not None:
            rgb[depth >= 0.99999] = np.asarray(self.background, dtype=np.uint8)
        if ids:
            seg = np.asarray(segmentation) & ((1 << 24) - 1)
            present = set(np.unique(seg).tolist())
            masks = {name: seg == uid for name, uid in self.mapping.items() if uid in present}
            return Image.fromarray(rgb), depth, masks
        return Image.fromarray(rgb), depth

    def collisions(self, state):
        self.apply(state)
        return [e["id"] for e in self.entities
                if e["id"] in self.collidable and state["objects"][e["id"]]["exists"]
                and p.getClosestPoints(self.probe, self.mapping[e["id"]], 0, physicsClientId=self.client)]

    def close(self):
        p.disconnect(self.client)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
