"""Find support surfaces and clearance from collidable scene triangles.

An XY grid indexes local triangles. Large triangles retain cell bounds to avoid
duplicating them across the grid. Surface queries return hits from highest to lowest.
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import rotate

#: Steepest surface a person, an animal or a resting object stands on.
WALKABLE_DEG = 35.0
#: Highest step from one walkable surface onto the next.
STEP = 0.6
CELL = 1.0
MAX_INDEX_CELLS = 1024


def group_of(entity: dict) -> str:
    return entity.get("parent") or entity["id"].split("/")[0]


class Support:
    def __init__(self, world: dict, *, cell: float = CELL):
        tris, owners = [], []
        self.floor_z = world.get("floor_z")
        self.groups = {}
        for entity in world["entities"]:
            if not entity.get("collision", True) or entity.get("scope") == "background" \
                    or entity.get("motion") == "asset":
                continue
            vertices = rotate(entity.get("quaternion", [0, 0, 0, 1]), entity["vertices"]) + np.asarray(entity["position"])
            faces = vertices[np.asarray(entity["indices"]).reshape(-1, 3)]
            tris.append(faces)
            owners.extend([entity["id"]] * len(faces))
            self.groups[entity["id"]] = group_of(entity)
        self.tris = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        self.owners = np.asarray(owners)
        normal = np.cross(self.tris[:, 1] - self.tris[:, 0], self.tris[:, 2] - self.tris[:, 0])
        length = np.linalg.norm(normal, axis=1)
        self.nz = np.abs(normal[:, 2]) / np.maximum(length, 1e-12)
        self.cell = float(cell)
        lo = np.floor(self.tris[:, :, :2].min(1) / cell).astype(int)
        hi = np.floor(self.tris[:, :, :2].max(1) / cell).astype(int)
        large = (hi - lo + 1).prod(axis=1) > MAX_INDEX_CELLS
        self.large = np.flatnonzero(large)
        self.bounds = lo[large].T.copy(), hi[large].T.copy()
        self.index = {}
        for n, (a, b) in enumerate(zip(lo, hi)):
            if large[n]:
                continue
            for i in range(a[0], b[0] + 1):
                for j in range(a[1], b[1] + 1):
                    self.index.setdefault((i, j), []).append(n)
        self.index = {k: np.asarray(v) for k, v in self.index.items()}

    def candidates(self, x, y):
        """Triangles overlapping this cell, in original order to preserve ties at equal height."""
        i, j = math.floor(x / self.cell), math.floor(y / self.cell)
        ids = self.index.get((i, j), ())
        if not self.large.size:
            return ids
        (left, bottom), (right, top) = self.bounds
        extra = self.large[(left <= i) & (i <= right) & (bottom <= j) & (j <= top)]
        if not len(ids):
            return extra
        return np.sort(np.concatenate((ids, extra))) if extra.size else ids

    def surfaces(self, x: float, y: float) -> list[tuple[float, str, str, float]]:
        """Every triangle covering (x, y): (z, entity, group, |nz|), highest first."""
        ids = self.candidates(x, y)
        if not len(ids):
            return []
        t = self.tris[ids]
        a = t[:, 0]
        b, c = t[:, 1] - a, t[:, 2] - a
        det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        ok = np.abs(det) > 1e-12
        det = np.where(ok, det, 1.0)
        dx, dy = x - a[:, 0], y - a[:, 1]
        u = (dx * c[:, 1] - dy * c[:, 0]) / det
        v = (b[:, 0] * dy - b[:, 1] * dx) / det
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        z = a[:, 2] + u * b[:, 2] + v * c[:, 2]
        rows = [(float(z[k]), str(self.owners[ids[k]]), self.groups[str(self.owners[ids[k]])], float(self.nz[ids[k]]))
                for k in np.flatnonzero(hit)]
        return sorted(rows, key=lambda r: -r[0])

    def walkable(self, x: float, y: float, *, near: float | None = None, on: str | None = None,
                 headroom: float = 1.0):
        """Return the support height and entity at (x, y), or None.

        `on` selects a specific entity or group and `near` selects the nearest flat
        surface by height. Otherwise climb from the floor in steps of at most `STEP`,
        checking headroom at each higher surface.
        """
        rows = self.surfaces(x, y)
        if on is not None:
            mine = [r for r in rows if (r[1] == on or r[2] == on or r[1].startswith(on + "/")) and r[3] >= 0.5]
            return (mine[0][0], mine[0][1]) if mine else None
        flat = [r for r in rows if r[3] >= math.cos(math.radians(WALKABLE_DEG))]
        if not flat:
            return None
        if near is not None:
            row = min(flat, key=lambda r: abs(r[0] - near))
            return row[0], row[1]
        # A closed world may have a deep foundation below the camera's actual floor.
        if self.floor_z is not None and flat[-1][0] < self.floor_z - STEP:
            level = [r for r in flat if abs(r[0] - self.floor_z) <= STEP]
            if level:
                flat = [r for r in flat if r[0] >= level[-1][0]]
        current = flat[-1]
        for row in reversed(flat[:-1]):
            if row[0] - current[0] > STEP:
                break
            above = [r[0] for r in rows if r[0] > row[0] + 1e-3]
            if not above or min(above) - row[0] >= headroom:
                current = row
        return current[0], current[1]

    def ground(self, x: float, y: float, *, near: float | None = None) -> float | None:
        found = self.walkable(x, y, near=near)
        return None if found is None else found[0]

    def clear(self, x: float, y: float, z: float, height: float) -> bool:
        """Nothing collidable between z and z + height at (x, y)."""
        return not any(z + 1e-3 < r[0] < z + height for r in self.surfaces(x, y))
