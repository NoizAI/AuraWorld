"""Recover metric scene geometry from traced features using the calibrated camera."""
from __future__ import annotations

import math

import numpy as np

from ...core import require
from .calibrate import Camera, pitch_from_horizon


class Ground:
    """Terrain heights on a regular-by-segments grid, bilinear between nodes.

    `relief(x, y)` gives the height above `floor_z`; the grid is sampled once so modules and
    measurement read exactly the same surface.
    """

    def __init__(self, xs, ys, z, floor_z):
        self.xs, self.ys = np.asarray(xs, float), np.asarray(ys, float)
        self.z = np.asarray(z, float)
        self.floor_z = float(floor_z)
        require(self.z.shape == (len(self.ys), len(self.xs)), "Height grid shape must be (len(ys), len(xs))")

    @classmethod
    def build(cls, extent, floor_z, relief=None, fine=None, step=0.5, coarse=2.5):
        """Grid over `extent` = [x0, x1, y0, y1]; `fine` = [x0, x1, y0, y1] gets `step`, the rest `coarse`."""
        fine = fine or extent

        def axis(lo, hi, f0, f1):
            values, v = [], float(lo)
            while v < hi - 1e-9:
                values.append(round(v, 3))
                v += step if f0 <= v < f1 else coarse
            return values + [float(hi)]
        xs = axis(extent[0], extent[1], fine[0], fine[1])
        ys = axis(extent[2], extent[3], fine[2], fine[3])
        relief = relief or (lambda x, y: 0.0)
        z = [[round(floor_z + relief(x, y), 4) for x in xs] for y in ys]
        return cls(xs, ys, z, floor_z)

    def __call__(self, x, y):
        xs, ys = self.xs, self.ys
        i = max(0, min(len(xs) - 2, int(np.searchsorted(xs, x)) - 1))
        j = max(0, min(len(ys) - 2, int(np.searchsorted(ys, y)) - 1))
        tx = min(max((x - xs[i]) / (xs[i + 1] - xs[i]), 0.0), 1.0)
        ty = min(max((y - ys[j]) / (ys[j + 1] - ys[j]), 0.0), 1.0)
        z0 = self.z[j][i] * (1 - tx) + self.z[j][i + 1] * tx
        z1 = self.z[j + 1][i] * (1 - tx) + self.z[j + 1][i + 1] * tx
        return float(z0 * (1 - ty) + z1 * ty)

    def to_json(self):
        return {"xs": self.xs.tolist(), "ys": self.ys.tolist(), "z": self.z.round(4).tolist(),
                "floor_z": self.floor_z}

    @classmethod
    def from_json(cls, value):
        return cls(value["xs"], value["ys"], value["z"], value["floor_z"])


class Measure:
    """The GT camera and ground; pixel coordinates are in the GT image (u right, v down)."""

    def __init__(self, image_size, hfov, horizon_row, ground: Ground):
        self.w, self.h = image_size
        self.pitch = pitch_from_horizon(self.w, self.h, hfov, horizon_row / self.h)
        self.camera = Camera(self.w, self.h, hfov, self.pitch)
        self.ground = ground

    @property
    def f(self):
        return self.camera.f

    def ray(self, u, v):
        return self.camera.ray([u / self.w, v / self.h])

    def project(self, point):
        q = self.camera.project(point)
        return None if q is None else np.array([q[0] * self.w, q[1] * self.h])

    def hit(self, u, v, level=None):
        """World point where the ray through pixel (u, v) meets the ground (or the plane z = level)."""
        if level is not None:
            p = self.camera.at_height([u / self.w, v / self.h], level)
            require(p is not None, f"Pixel ({u}, {v}) does not meet the plane z = {level}")
            return np.asarray(p)
        d = self.ray(u, v)
        f = lambda t: d[2] * t - self.ground(d[0] * t, d[1] * t)        # noqa: E731
        t = 0.3
        while t < 3000:
            t1 = t * 1.01 + 0.02
            if f(t1) <= 0:
                a, b = t, t1
                for _ in range(48):
                    m = (a + b) / 2
                    a, b = (m, b) if f(m) > 0 else (a, m)
                return d * b
            t = t1
        raise ValueError(f"Pixel ({u}, {v}) does not meet the ground")

    def depth(self, point):
        return float((self.camera.R.T @ np.asarray(point, float))[1])

    def size(self, pixels, point):
        """Meters spanned by `pixels` at the depth of `point`."""
        return pixels * self.depth(point) / self.f

    def at_range(self, u, v, horizontal):
        """Point on the ray through (u, v) at horizontal distance `horizontal` from the camera."""
        d = self.ray(u, v)
        return d * (horizontal / math.hypot(d[0], d[1]))

    def upright(self, u, v_base, v_top, level=None):
        """Base point and height of an upright object traced by its base row and top row at column u."""
        base = self.hit(u, v_base, level)
        top = self.at_range(u, v_top, math.hypot(base[0], base[1]))
        return base, float(top[2] - base[2])

    def footprint(self, box, level=None, depth_ratio=0.8, max_depth=2.5):
        """Center (on the ground), width, depth and height of a mound-like object from its image box."""
        u0, v0, u1, v1 = box
        uc = (u0 + u1) / 2
        base = self.hit(uc, v1, level)
        width = self.size(u1 - u0, base)
        depth = min(depth_ratio * width, max_depth)
        horizontal = math.hypot(base[0], base[1])
        top = self.at_range(uc, v0, horizontal + depth / 2)
        height = float(np.clip(top[2] - base[2], 0.18 * width, 1.0 * width))
        view = np.array([base[0], base[1]]) / horizontal
        center = np.array([base[0], base[1]]) + view * depth / 2
        return {"center": [float(center[0]), float(center[1]), float(base[2])], "width": float(width),
                "depth": float(depth), "height": height, "facing": math.degrees(math.atan2(view[1], view[0])) - 90,
                "range": float(horizontal)}


# ------------------------------------------------------------------ fitting

def nelder_mead(f, x0, steps, iters=3000, tol=1e-7):
    n = len(x0)
    pts = [np.asarray(x0, float)] + [np.asarray(x0, float) + np.eye(n)[i] * steps[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol:
            break
        c = np.mean(pts[:-1], axis=0)
        r = c + (c - pts[-1])
        fr = f(r)
        if fr < vals[0]:
            e = c + 2 * (c - pts[-1])
            fe = f(e)
            pts[-1], vals[-1] = (e, fe) if fe < fr else (r, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = r, fr
        else:
            k = c + 0.5 * (pts[-1] - c)
            fk = f(k)
            if fk < vals[-1]:
                pts[-1], vals[-1] = k, fk
            else:
                pts = [pts[0] + 0.5 * (p - pts[0]) for p in pts]
                vals = [f(p) for p in pts]
    i = int(np.argmin(vals))
    return pts[i], float(vals[i])


def fit_box(measure: Measure, corners: dict, guess: dict, rng, restarts=6, *, support_z=None):
    """Pose and size of an upright box-like structure from traced corner pixels.

    `corners` names image points of the structure's box in its own frame: keys are
    `{x}{y}{z}` with x in l|r (left/right half-width), y in f|b (front/back, front faces the
    camera), z in g|t (ground/top), e.g. "lfg" = left-front-ground, "rbt" = right-back-top.
    `guess`: center [x, y], yaw (deg), width, depth, height. The base stands on the ground
    with a fitted `lift` unless a measured support plane fixes its elevation.
    Returns the fitted parameters and per-corner residuals.
    """
    keys = [k for k in corners if k[0] != "_"]
    require(len(keys) >= 4, "fit_box needs at least four traced corners")

    def points(q):
        cx, cy, yaw, w, d, h = q[:6]
        base = measure.ground(cx, cy) + q[6] if support_z is None else support_z
        a = math.radians(yaw)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        out = {}
        for k in keys:
            sx = -0.5 if k[0] == "l" else 0.5
            sy = -0.5 if k[1] == "f" else 0.5
            dx, dy = R @ [sx * w, sy * d]
            out[k] = [cx + dx, cy + dy, base + (h if k[2] == "t" else 0.0)]
        return out

    def cost(q):
        if min(q[3:6]) <= 0.05 or (support_z is None and abs(q[6]) > 1.5):
            return 1e12
        pts = points(q)
        total = 0.0
        for k in keys:
            p = measure.project(pts[k])
            total += 1e8 if p is None else float(np.sum((p - corners[k]) ** 2))
        return total + 1e3 * (q[4] / q[3] - guess.get("depth_ratio", q[4] / q[3])) ** 2

    x0 = [*guess["center"], guess.get("yaw", 0.0), guess["width"], guess["depth"], guess["height"]]
    steps = [max(0.5, 0.1 * guess["width"]), max(0.5, 0.1 * guess["depth"]), 8, 0.2 * guess["width"],
             0.2 * guess["depth"], 0.2 * guess["height"]]
    if support_z is None:
        x0.append(0.0)
        steps.append(0.2)
    best = (np.asarray(x0, float), cost(x0))
    for k in range(restarts):
        start = best[0] + (np.array([rng.uniform(-1, 1) for _ in steps]) * steps if k else 0)
        x, v = nelder_mead(cost, start, steps)
        if v < best[1]:
            best = (x, v)
    q = [float(v) for v in best[0]]
    pts = points(q)
    residual = {k: (measure.project(pts[k]) - corners[k]).round(1).tolist() for k in keys}
    center = [round(q[0], 3), round(q[1], 3)]
    lift = q[6] if support_z is None else support_z - measure.ground(*center)
    return {"center": center, "yaw": round(q[2], 2), "width": round(q[3], 3),
            "depth": round(q[4], 3), "height": round(q[5], 3), "lift": round(lift, 3),
            "rms_px": round(math.sqrt(best[1] / len(keys)), 2), "residual_px": residual}
