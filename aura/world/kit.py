"""Build triangle meshes in metres with X right, Y forward from the GT camera and Z up.

A mesh pairs N × 3 vertices with triangle index triples. `Assembly` converts meshes
to world entities and splits them at the renderer's per-shape limits.
"""
from __future__ import annotations

import math

import numpy as np

from ..core import require

MAX_VERTICES = 90000          # pybullet TinyRenderer rejects larger visual shapes (~1e5 vertices)
MAX_TRIANGLES = 30000         # the renderer un-indexes each triangle (3 vertices each), so this is the real cap
BOX_FACES = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4),
             (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]


# ------------------------------------------------------------------ rotations

def rot_x(deg):
    """3x3 rotation about +X (degrees)."""
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def rot_y(deg):
    """3x3 rotation about +Y (degrees)."""
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_z(deg):
    """3x3 rotation about +Z (degrees), counter-clockwise seen from above."""
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def transform(mesh, R=None, t=(0, 0, 0)):
    """Rotate the mesh by the 3x3 matrix R (about the origin), then translate it by t."""
    v, f = mesh
    v = np.asarray(v, float).reshape(-1, 3)
    if R is not None:
        v = v @ np.asarray(R, float).T
    return v + np.asarray(t, float), list(f)


def _is_mesh(part):
    """(vertices, faces) with faces a sequence of index triples."""
    if not (isinstance(part, (tuple, list)) and len(part) == 2):
        return False
    v, f = part
    if not hasattr(v, "__len__"):
        return False
    if isinstance(f, np.ndarray):
        return f.ndim == 2 and f.shape[1] == 3 or f.size == 0
    return len(f) == 0 or (isinstance(f[0], (tuple, list, np.ndarray)) and len(f[0]) == 3
                           and not hasattr(f[0][0], "__len__"))


def _meshes(parts):
    """Flatten parts: a mesh is (vertices, faces); tuples of meshes (e.g. cone_tree's trunk and crown) nest."""
    for part in parts:
        if _is_mesh(part):
            yield part
        elif isinstance(part, (tuple, list)):
            yield from _meshes(part)
        else:
            raise ValueError(f"not a mesh: {type(part).__name__}")


def merge(parts):
    """One mesh from several (vertex indices offset); nested tuples of meshes are flattened."""
    vs, fs, offset = [], [], 0
    for v, f in _meshes(parts):
        f = np.asarray(f, dtype=np.int64).reshape(-1, 3).tolist()
        v = np.asarray(v, float).reshape(-1, 3)
        if not len(v):
            continue
        vs.append(v)
        fs += [(a + offset, b + offset, c + offset) for a, b, c in f]
        offset += len(v)
    return (np.concatenate(vs) if vs else np.zeros((0, 3))), fs


def double(mesh):
    """Both windings, for thin parts seen from either side (the renderer culls nothing but lights one side)."""
    v, f = mesh
    return v, list(f) + [(a, c, b) for a, b, c in f]


# ------------------------------------------------------------------ solids

def box(center, size, R=None):
    """Box centered at `center` with size [x, y, z], optionally rotated by the 3x3 matrix R."""
    sx, sy, sz = (float(s) / 2 for s in size)
    v = np.array([[x, y, z] for z in (-sz, sz) for y in (-sy, sy) for x in (-sx, sx)], float)
    return transform((v, BOX_FACES), R, center)


def beam(a, b, width, height=None):
    """A box from point a to point b with a width x height section; its width stays horizontal."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = float(np.linalg.norm(d))
    require(length > 1e-9, "beam needs two distinct points")
    ex = d / length
    side = np.cross(ex, [0, 0, 1])
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0, 0])
    up = np.cross(side, ex)
    return box((a + b) / 2, [width, length, height or width], np.stack([side, ex, up], axis=1))


def cylinder(a, b, r0, r1=None, sides=8, caps=True):
    """Tapered cylinder between points a and b (r1 = 0 gives a cone)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r1 = r0 if r1 is None else r1
    ez = (b - a) / np.linalg.norm(b - a)
    ex = np.cross(ez, [0, 0, 1]) if abs(ez[2]) < 0.99 else np.array([1.0, 0, 0])
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = np.cos(ang)[:, None] * ex + np.sin(ang)[:, None] * ey
    v = np.concatenate([a + r0 * ring, b + r1 * ring, [a, b]])
    f = []
    for k in range(sides):
        j = (k + 1) % sides
        f += [(k, j, sides + j), (k, sides + j, sides + k)]
        if caps:
            f += [(2 * sides, j, k), (2 * sides + 1, sides + k, sides + j)]
    return v, f


def lathe(profile, center, sides=10, phase=0.0, squash=(1.0, 1.0), jitter=None):
    """Surface of revolution of [(radius, z), ...] about the vertical through `center`, capped.

    `jitter[i][k]` scales the radius of profile point i at segment k (star-shaped rims).
    """
    cx, cy, cz = center
    v, f = [], []
    for i, (r, z) in enumerate(profile):
        for k in range(sides):
            a = 2 * math.pi * k / sides + phase
            n = jitter[i][k] if jitter is not None else 1.0
            v.append([cx + r * n * squash[0] * math.cos(a), cy + r * n * squash[1] * math.sin(a), cz + z])
    for i in range(len(profile) - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            f += [(a, b, b + sides), (a, b + sides, a + sides)]
    bottom, top, last = len(v), len(v) + 1, (len(profile) - 1) * sides
    v += [[cx, cy, cz + profile[0][1]], [cx, cy, cz + profile[-1][1]]]
    for k in range(sides):
        f += [(bottom, (k + 1) % sides, k), (top, last + k, last + (k + 1) % sides)]
    return np.asarray(v), f


def rock(base, size, yaw, rng, sides=12, rings=6, rough=0.12):
    """A bedded lumpy dome: footprint size[0] x size[1], height size[2], its flat base at `base`."""
    noise = [[1 + rng.uniform(-rough, rough) for _ in range(sides)] for _ in range(rings + 1)]
    for i in range(rings + 1):                      # smooth around each ring: lumps, not spikes
        row = noise[i]
        noise[i] = [(row[k - 1] + 2 * row[k] + row[(k + 1) % sides]) / 4 for k in range(sides)]
    lean = rng.uniform(-0.12, 0.12)
    v, f = [], []
    for i in range(rings + 1):
        phi = -0.1 * math.pi + i / rings * 0.6 * math.pi
        h = (math.sin(phi) + 0.31) / 1.31
        for k in range(sides):
            a, n = 2 * math.pi * k / sides, noise[i][k]
            v.append([size[0] / 2 * math.cos(phi) * math.cos(a) * n + lean * h * size[0],
                      size[1] / 2 * math.cos(phi) * math.sin(a) * n, size[2] * h * (0.9 + 0.1 * n)])
    for i in range(rings):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            f += [(a, b, b + sides), (a, b + sides, a + sides)]
    top, bottom, last = len(v), len(v) + 1, rings * sides
    v += [[lean * size[0], 0, size[2]], [0, 0, 0]]
    for k in range(sides):
        f += [(top, last + k, last + (k + 1) % sides), (bottom, (k + 1) % sides, k)]
    return transform((np.asarray(v), f), rot_z(yaw), base)


def cap(mesh, base, from_height, lift=0.02):
    """The faces of `mesh` above `from_height` (relative to `base` z), pushed outward by `lift`."""
    v, f = mesh
    v = np.asarray(v, float)
    c = np.asarray(base, float)
    keep = [t for t in f if min(v[i][2] for i in t) - c[2] >= from_height]
    used = sorted({i for t in keep for i in t})
    index = {old: new for new, old in enumerate(used)}
    out = v[used] - c
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    out = out * (1 + lift / np.maximum(norm, 1e-6)) + c
    return out.reshape(-1, 3), [tuple(index[i] for i in t) for t in keep]


def prism(polygon, z0, z1):
    """Vertical extrusion of a simple polygon [[x, y], ...] from z0 to z1."""
    from .geometry import _triangulate
    pts = [list(map(float, p)) for p in polygon]
    n = len(pts)
    require(n >= 3 and z1 > z0, "prism needs >= 3 points and z1 > z0")
    v = [[x, y, z0] for x, y in pts] + [[x, y, z1] for x, y in pts]
    f = []
    for a, b, c in _triangulate(pts):
        f += [(n + a, n + b, n + c), (c, b, a)]
    ccw = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)) > 0
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i)] if ccw else [(j, i, n + i), (j, n + i, n + j)]
    return np.asarray(v, float), f


# ------------------------------------------------------------------ surfaces

def heightfield(xs, ys, z):
    """Grid mesh over axes xs, ys with heights z[j][i]."""
    xs, ys = list(xs), list(ys)
    v = [[x, y, z[j][i]] for j, y in enumerate(ys) for i, x in enumerate(xs)]
    n, f = len(xs), []
    for j in range(len(ys) - 1):
        for i in range(n - 1):
            a = j * n + i
            f += [(a, a + 1, a + n + 1), (a, a + n + 1, a + n)]
    return np.asarray(v, float), f


def catmull(points, samples=6):
    pts = np.asarray(points, float)
    dense = []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, len(pts) - 1)]
        for s in range(samples):
            t = s / samples
            dense.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                                + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    dense.append(pts[-1])
    return np.asarray(dense)


def ribbon(points, widths, z_of, lift=0.0, samples=6, wobble=0.0, seed=0):
    """Strip along a polyline [[x, y], ...] (Catmull-Rom), draped on z_of(x, y) + lift.

    `wobble` (fraction of the width) roughens the two edges so a path or stream does not
    read as a ruled band.
    """
    dense = catmull(points, samples)
    w = np.interp(np.linspace(0, len(widths) - 1, len(dense)), np.arange(len(widths)), widths)
    v, f = [], []
    for i, p in enumerate(dense):
        d = dense[min(i + 1, len(dense) - 1)] - dense[max(i - 1, 0)]
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        for side in (-1, 0, 1):
            e = 1.0 + (wobble * math.sin(i * 1.7 + side * 2.3 + seed) + 0.5 * wobble * math.sin(i * 4.1 + seed)
                       if side else 0.0)
            q = p + side * n * w[i] / 2 * e
            v.append([q[0], q[1], z_of(q[0], q[1]) + lift])
    for i in range(len(dense) - 1):
        for k in range(2):
            a = 3 * i + k
            f += [(a, a + 3, a + 1), (a + 1, a + 3, a + 4)]
    return np.asarray(v, float), f


def inside(x, y, polygon):
    """True if (x, y) lies inside the polygon [[x, y], ...]."""
    c = False
    for (x1, y1), (x2, y2) in zip(polygon, list(polygon[1:]) + [polygon[0]]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            c = not c
    return c


def patch(polygon, z_of, lift=0.03, step=0.4):
    """A polygon draped on z_of(x, y) + lift as step x step cells (follows the ground, never floats)."""
    poly = [list(map(float, p)) for p in polygon]
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    nx, ny = int((max(xs) - min(xs)) / step) + 2, int((max(ys) - min(ys)) / step) + 2
    x0, y0 = min(xs) - step / 2, min(ys) - step / 2
    index, v, f = {}, [], []

    def vertex(i, j):
        if (i, j) not in index:
            x, y = x0 + i * step, y0 + j * step
            index[(i, j)] = len(v)
            v.append([x, y, z_of(x, y) + lift])
        return index[(i, j)]

    for j in range(ny):
        for i in range(nx):
            if inside(x0 + (i + .5) * step, y0 + (j + .5) * step, poly):
                a, b, c, d = vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)
                f += [(a, b, c), (a, c, d)]
    return np.asarray(v, float).reshape(-1, 3), f


def blade(points, widths):
    """A thin double-sided strip through 3D points with a horizontal width at each point."""
    pts = np.asarray(points, float)
    v = []
    for i, p in enumerate(pts):
        d = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        n = np.cross(d, [0, 0, 1])
        n = n / (np.linalg.norm(n) + 1e-9)
        v += [p - n * widths[i] / 2, p + n * widths[i] / 2]
    f = []
    for i in range(len(pts) - 1):
        a = 2 * i
        f += [(a, a + 2, a + 1), (a + 1, a + 2, a + 3)]
    return double((np.asarray(v), f))


# ------------------------------------------------------------------ vegetation

def whorl(center, radius, droop, sides, rng, phase):
    """One branch layer of a conifer: a drooping star-shaped skirt (top and underside)."""
    star = [1.0 if k % 2 == 0 else rng.uniform(0.55, 0.75) for k in range(sides)]
    tips = [s * rng.uniform(0.88, 1.12) for s in star]
    profile = [(0.04, droop * 0.9), (radius * 0.5, droop * 0.35), (radius, -droop * 0.25), (radius * 0.35, -droop * 0.05)]
    jitter = [[1.0] * sides, [0.85 + 0.15 * s for s in star], tips, [1.0] * sides]
    return lathe(profile, center, sides, phase, jitter=jitter)


def cone_tree(base, height, crown_radius, trunk_radius, rng, *, crown_base=0.2, layers=14, sides=10, split=None):
    """Trunk plus stacked overlapping whorls from `crown_base` (fraction of height) up to the leader.

    Returns (trunk, crown), or with `split` = f (trunk, upper crown, lower crown) cut at fraction f
    of the crown, so the sunlit top and the shaded skirt can take different colors.
    """
    x, y, z = base
    lean = (rng.uniform(-0.01, 0.01) * height, rng.uniform(-0.01, 0.01) * height)
    top = [x + lean[0], y + lean[1], z + height]
    trunk = cylinder([x, y, z - 0.3], top, trunk_radius, trunk_radius * 0.12, 8 if trunk_radius > 0.12 else 6)
    upper, lower = [], []
    z0 = z + height * crown_base
    span = height - (z0 - z) - 0.25
    for k in range(layers):
        t = k / max(layers - 1, 1)
        zc = z0 + span * t ** 0.92
        r = crown_radius * (1 - t) ** 0.95 * (0.9 + 0.2 * math.sin(math.pi * min(1, t * 1.6)))
        r = max(r * rng.uniform(0.86, 1.1), 0.12)
        droop = max(0.38 * r + 0.15, 1.2 * span / layers)          # layers overlap: one continuous cone
        layer = whorl([x + lean[0] * (zc - z) / height, y + lean[1] * (zc - z) / height, zc], r, droop, sides, rng,
                      rng.uniform(0, 6.28))
        (upper if split is None or t >= split else lower).append(layer)
    upper.append(cylinder([top[0], top[1], top[2] - 0.6], [top[0], top[1], top[2] + 0.5], 0.05, 0.005, 5))
    if split is None:
        return trunk, merge(upper)
    return trunk, merge(upper), merge(lower)


def round_tree(base, height, crown_radius, trunk_radius, rng, *, crown_base=0.35, lobes=5):
    """Broadleaf tree: trunk plus overlapping lumpy crown lobes."""
    x, y, z = base
    trunk = cylinder([x, y, z - 0.2], [x, y, z + height * 0.75], trunk_radius, trunk_radius * 0.5, 8)
    zc = z + height * (crown_base + 1) / 2
    lobes_ = []
    for k in range(lobes):
        a = 2 * math.pi * k / lobes + rng.uniform(-0.4, 0.4)
        off = crown_radius * rng.uniform(0.25, 0.5)
        r = crown_radius * rng.uniform(0.55, 0.8)
        center = [x + off * math.cos(a), y + off * math.sin(a), zc + rng.uniform(-0.15, 0.25) * height * 0.3]
        lobes_.append(rock([center[0], center[1], center[2] - r * 0.7], [2 * r, 2 * r, 1.5 * r], rng.uniform(0, 360),
                           rng, 9, 5, 0.18))
    lobes_.append(rock([x, y, zc - crown_radius * 0.6], [1.6 * crown_radius] * 2 + [1.4 * crown_radius], 0, rng, 9, 5))
    return trunk, merge(lobes_)


def tuft(base, radius, rng, blades=7, rise=0.6):
    """Arching blades from a point outward and down (fern, grass clump, reeds)."""
    x, y, z = base
    parts = []
    for k in range(blades):
        a = 2 * math.pi * k / blades + rng.uniform(-0.3, 0.3)
        d = np.array([math.cos(a), math.sin(a), 0.0])
        r = radius * rng.uniform(0.75, 1.1)
        h = radius * rise * rng.uniform(0.75, 1.25)
        pts = [np.array([x, y, z + 0.02]) + d * r * s + [0, 0, h * 4 * s * (1 - s) * 0.9 - 0.15 * h * s]
               for s in (0.0, 0.35, 0.7, 1.0)]
        parts.append(blade(pts, [0.0, r * 0.36, r * 0.26, 0.0]))
    return merge(parts)


# ------------------------------------------------------------------ reference

API = ("box", "beam", "cylinder", "lathe", "rock", "cap", "prism", "heightfield", "ribbon", "patch", "inside",
       "blade", "whorl", "cone_tree", "round_tree", "tuft", "merge", "double", "transform", "rot_x", "rot_y",
       "rot_z", "rgba_of")


def reference():
    """Signatures and first docstring lines of the public kit (handed to the builder agent)."""
    import inspect
    lines = []
    for name in API:
        fn = globals()[name]
        doc = (inspect.getdoc(fn) or "").split("\n")[0]
        lines.append(f"kit.{name}{inspect.signature(fn)}  # {doc}")
    lines.append("world.add(name, mesh, color, *, scope='observed', motion='fixed', collision=True, cls=None, "
                 "instance=None)  # " + (inspect.getdoc(Assembly.add) or "").split("\n")[0])
    lines.append("# Meshes are (vertices, faces); lists, tuples and numpy arrays are all accepted, and a tuple of "
                 "meshes (cone_tree returns trunk and crown) is merged wherever one mesh is expected.")
    lines.append("world.joint(name, *, kind, members, limits, meaning, axis=None, pivot=None, on_color=None, label=None)")
    lines.append("world.omit(item, instance, reason)  # " + (inspect.getdoc(Assembly.omit) or "").split("\n")[0])
    return "\n".join(lines)


# ------------------------------------------------------------------ assembly

def rgba_of(color, alpha=1.0):
    """'#rrggbb' or [r, g, b] (0-1) -> [r, g, b, a]."""
    if isinstance(color, str):
        h = color.lstrip("#")
        require(len(h) == 6, f"Bad color {color!r}")
        return [round(int(h[i:i + 2], 16) / 255, 4) for i in (0, 2, 4)] + [alpha]
    require(len(color) in (3, 4), f"Bad color {color!r}")
    return [float(c) for c in color[:3]] + [float(color[3]) if len(color) == 4 else alpha]


class Assembly:
    """Collects named meshes as world entities; splits meshes above the renderer's vertex limit.

    Entity ids follow "<item>/<part>" so inventories, joints and reviews can group them by item.
    """

    def __init__(self):
        self.entities, self.joints, self.ids, self.omitted = [], {}, set(), []

    def add(self, name, mesh, color, *, scope="observed", motion="fixed", collision=True, cls=None, instance=None):
        """Add one named mesh; `instance` = the traced instance it builds (trunk and crown of a tree share one).

        The harness counts instances per item from these tags."""
        v, f = mesh if _is_mesh(mesh) else merge([mesh])      # a tuple of meshes (cone_tree) is merged
        v = np.asarray(v, float).reshape(-1, 3)
        f = [tuple(int(i) for i in t) for t in np.asarray(f, dtype=np.int64).reshape(-1, 3)]
        if not f:
            return []
        require("/" in name, f"Entity {name!r} must be named <item>/<part>")
        chunks = _split(v, f) if len(v) > MAX_VERTICES or len(f) > MAX_TRIANGLES else [(v, f)]
        names = [name] if len(chunks) == 1 else [f"{name}-{k + 1}" for k in range(len(chunks))]
        for part, (cv, cf) in zip(names, chunks):
            require(part not in self.ids, f"Duplicate entity {part}")
            self.ids.add(part)
            c = (cv.min(0) + cv.max(0)) / 2
            entity = {"id": part, "vertices": (cv - c).round(4).tolist(), "indices": [int(i) for t in cf for i in t],
                      "position": c.round(4).tolist(), "quaternion": [0, 0, 0, 1], "rgba": rgba_of(color),
                      "motion": motion, "parent": name.split("/")[0], "collision": bool(collision), "scope": scope}
            if cls:
                entity["class"] = cls
            if instance is not None:
                entity["instance"] = str(instance)
            self.entities.append(entity)
        return names

    def omit(self, item, instance, reason):
        """Declare that a traced instance is deliberately not built (e.g. a review found it spurious).

        The harness counts it as accounted for and shows the reason to the reviewer; an instance that is
        neither built nor omitted is a count problem."""
        require(reason and len(reason) >= 10, "omit() needs the reason")
        self.omitted.append({"item": str(item), "instance": str(instance), "reason": str(reason)[:400]})

    def joint(self, name, *, kind, members, limits, meaning, axis=None, pivot=None, on_color=None, label=None):
        require(name not in self.joints, f"Duplicate joint {name}")
        joint = {"kind": kind, "members": list(members), "limits": list(limits), "meaning": meaning}
        if label is not None:
            require(isinstance(label, str) and label.strip(), "Joint label must be a nonempty display name")
            joint['label'] = label.strip()
        if kind == "material":
            first = next(e for e in self.entities if e["id"] == members[0])
            joint.update(off_rgba=list(first["rgba"]), on_rgba=rgba_of(on_color))
        else:
            joint["axis"] = list(map(float, axis))
            if kind == "revolute":
                joint["pivot"] = list(map(float, pivot))
        for e in self.entities:
            if e["id"] in members and kind != "material":
                e["motion"] = name
        self.joints[name] = joint


def _split(v, f):
    """Faces in spatial order, cut into chunks of at most MAX_TRIANGLES faces and MAX_VERTICES vertices."""
    tris = np.asarray(f, int)
    order = np.argsort(v[tris].mean(axis=1) @ [1.0, 1e-3, 1e-6])
    chunks, mapping, faces = [], {}, []
    for t in tris[order]:
        if len(mapping) + 3 > MAX_VERTICES or len(faces) >= MAX_TRIANGLES:
            chunks.append((v[list(mapping)], faces))
            mapping, faces = {}, []
        faces.append(tuple(mapping.setdefault(int(i), len(mapping)) for i in t))
    if faces:
        chunks.append((v[list(mapping)], faces))
    return chunks
