"""Pinhole camera shared by scene measurement, alignment and subject placement.

The camera is at the origin, facing +Y before pitch. World Z points up.
Normalized image coordinates start at the top left with v increasing downward.
"""
from __future__ import annotations

import math

import numpy as np

from ...core import require

MAX_RANGE = 3000.0


class Camera:
    def __init__(self, width, height, hfov, pitch_deg=0.0):
        require(10 <= hfov <= 140, f"Horizontal FOV {hfov} is implausible")
        self.w, self.h = float(width), float(height)
        self.hfov, self.pitch = float(hfov), float(pitch_deg)
        self.f = self.w / (2 * math.tan(math.radians(hfov) / 2))
        p = math.radians(pitch_deg)
        self.R = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])

    def local(self, uv):
        u, v = uv
        return np.array([(u - .5) * self.w / self.f, 1.0, (.5 - v) * self.h / self.f])

    def ray(self, uv):
        return self.R @ self.local(uv)

    def project(self, point):
        c = self.R.T @ np.asarray(point, float)
        if c[1] <= 1e-6:
            return None
        return [c[0] * self.f / self.w / c[1] + .5, .5 - c[2] * self.f / self.h / c[1]]

    def on_plane(self, uv, normal, offset):
        d = self.ray(uv)
        denom = float(np.dot(normal, d))
        if abs(denom) < 1e-9:
            return None
        t = offset / denom
        return d * t if 0 < t and np.linalg.norm(d * t) < MAX_RANGE else None

    def at_height(self, uv, z):
        return self.on_plane(uv, np.array([0.0, 0.0, 1.0]), float(z))

    def at_depth(self, uv, depth):
        """Point on the ray whose distance along the optical axis is `depth`."""
        return self.R @ (self.local(uv) * float(depth))

    def at_range(self, uv, horizontal):
        d = self.ray(uv)
        return d * (float(horizontal) / math.hypot(d[0], d[1]))

    def view(self):
        target = self.R @ np.array([0.0, 1.0, 0.0])
        return {"eye": [0.0, 0.0, 0.0], "target": target.round(6).tolist(), "up": [0, 0, 1],
                "horizontal_fov": self.hfov}


def pitch_from_horizon(width, height, hfov, horizon_v):
    f = width / (2 * math.tan(math.radians(hfov) / 2))
    return math.degrees(math.atan((horizon_v - .5) * height / f))
