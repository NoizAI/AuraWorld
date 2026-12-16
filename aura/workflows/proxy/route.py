"""Keep clear walking segments and reroute blocked legs with eight-neighbour A*.

Each step needs walkable ground, a reachable change in height and clearance
for the walker's footprint from knees to head.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

CELL = 0.2
KNEE = 0.25
STEP = 0.3


class Walkways:
    def __init__(self, support, *, radius=0.25, height=1.7, cell=CELL):
        self.support, self.radius, self.height, self.cell = support, radius, height, cell
        self._cache = {}

    def ground(self, x, y, near=None, *, radius=None):
        """The ground z at (x, y) if a walker fits there, else None."""
        found = self.support.walkable(x, y, near=near)
        if found is None:
            return None
        z = found[0]
        r = self.radius if radius is None else radius
        for dx, dy in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r), (.7 * r, .7 * r), (-.7 * r, -.7 * r),
                       (.7 * r, -.7 * r), (-.7 * r, .7 * r)):
            here = self.support.walkable(x + dx, y + dy, near=z)
            if here is None or abs(here[0] - z) > STEP:
                return None
            if not self.support.clear(x + dx, y + dy, here[0] + KNEE, self.height - KNEE):
                return None
        return z

    def _cell(self, key, near):
        if key not in self._cache:
            # A cell is passable with half a cell to spare, so a straight step between neighbours is clear too.
            self._cache[key] = self.ground((key[0] + .5) * self.cell, (key[1] + .5) * self.cell, near,
                                           radius=self.radius + self.cell * .75)
        return self._cache[key]

    def clear_line(self, a, b, near=None) -> bool:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(math.ceil(np.linalg.norm(b - a) / (self.cell / 2))))
        z = near
        for u in np.linspace(0, 1, n):
            z2 = self.ground(*(a + (b - a) * u), near=z)
            if z2 is None or (z is not None and abs(z2 - z) > STEP):
                return False
            z = z2
        return True

    def snap(self, p, near=None, reach=1.2):
        """The nearest point to `p` where a walker fits (within `reach`), or None."""
        p = np.asarray(p, float)
        if self.ground(*p, near=near) is not None:
            return p
        best = None
        for r in np.arange(self.cell, reach + 1e-9, self.cell):
            for k in range(int(2 * math.pi * r / self.cell) + 4):
                a = 2 * math.pi * k / (int(2 * math.pi * r / self.cell) + 4)
                q = p + r * np.array([math.cos(a), math.sin(a)])
                if self.ground(*q, near=near) is not None:
                    best = q
                    break
            if best is not None:
                return best
        return None

    def route(self, a, b, near=None, margin=4.0):
        """Clear XY points from a to b (a and b included), or None when there is no way within margin."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        if self.clear_line(a, b, near):
            return [a, b]
        key = lambda p: (int(math.floor(p[0] / self.cell)), int(math.floor(p[1] / self.cell)))
        start, goal = key(a), key(b)
        lo = np.minimum(a, b) - margin
        hi = np.maximum(a, b) + margin
        z0 = self._cell(start, near)
        if z0 is None or self._cell(goal, near) is None:
            return None
        frontier = [(0.0, start)]
        cost, came, level = {start: 0.0}, {start: None}, {start: z0}
        while frontier:
            _, cur = heapq.heappop(frontier)
            if cur == goal:
                break
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if not di and not dj:
                        continue
                    nxt = (cur[0] + di, cur[1] + dj)
                    x, y = (nxt[0] + .5) * self.cell, (nxt[1] + .5) * self.cell
                    if not (lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]):
                        continue
                    z = self._cell(nxt, level[cur])
                    if z is None or abs(z - level[cur]) > STEP:
                        continue
                    if di and dj and (self._cell((cur[0] + di, cur[1]), level[cur]) is None
                                      or self._cell((cur[0], cur[1] + dj), level[cur]) is None):
                        continue        # no corner cutting past an obstacle
                    c = cost[cur] + math.hypot(di, dj) * self.cell
                    if c < cost.get(nxt, math.inf):
                        cost[nxt], came[nxt], level[nxt] = c, cur, z
                        h = math.hypot((goal[0] - nxt[0]), (goal[1] - nxt[1])) * self.cell
                        heapq.heappush(frontier, (c + h, nxt))
        if goal not in came:
            return None
        cells = []
        cur = goal
        while cur is not None:
            cells.append(np.array([(cur[0] + .5) * self.cell, (cur[1] + .5) * self.cell]))
            cur = came[cur]
        cells = cells[::-1]
        cells = ([a] if self.clear_line(a, cells[0], near) else [a, cells[0]]) + cells[1:-1] + \
                ([b] if self.clear_line(cells[-1], b, near) else [cells[-1], b])
        # Keep only the turns: drop every point the walker can skip in a clear straight line.
        out, i = [cells[0]], 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not self.clear_line(cells[i], cells[j], near):
                j -= 1
            out.append(cells[j])
            i = j
        return out


def reroute(walk: Walkways, path: list[dict], *, label: str) -> tuple[list[dict], list[str], list[str]]:
    """The path with blocked legs replaced by clear routes: (path, notes, issues).

    Times are kept at the planner's waypoints; within a rerouted leg they are spread by distance."""
    notes, issues = [], []
    rows = [dict(r) for r in sorted(path, key=lambda r: r["t"])]
    if any(r.get("height") for r in rows):
        return rows, notes, issues          # in the air: nothing to walk round
    z = None
    for r in rows:
        snapped = walk.snap(r["at"], near=z)
        if snapped is None:
            issues.append(f"{label}: no room to stand at ({r['at'][0]:.2f}, {r['at'][1]:.2f}) at {r['t']:.2f} s "
                          "(an obstacle or the edge of the walkable ground is there)")
            return rows, notes, issues
        if np.linalg.norm(snapped - r["at"]) > 1e-6:
            notes.append(f"{label}: waypoint at {r['t']:.2f} s moved {np.linalg.norm(snapped - r['at']):.2f} m clear "
                         "of an obstacle")
        r["at"] = snapped.tolist()
        z = walk.support.ground(*snapped, near=z)
    out = [rows[0]]
    for a, b in zip(rows, rows[1:]):
        if np.linalg.norm(np.subtract(b["at"], a["at"])) < 1e-6:
            out.append(b)
            continue
        z = walk.support.ground(*a["at"])
        way = walk.route(a["at"], b["at"], near=z)
        if way is None:
            issues.append(f"{label}: no clear way from ({a['at'][0]:.2f}, {a['at'][1]:.2f}) to "
                          f"({b['at'][0]:.2f}, {b['at'][1]:.2f}) between {a['t']:.2f} s and {b['t']:.2f} s")
            return rows, notes, issues
        if len(way) > 2:
            notes.append(f"{label}: the walk from {a['t']:.2f} s to {b['t']:.2f} s goes round an obstacle "
                         f"({len(way) - 2} turns)")
            lengths = np.cumsum([0] + [float(np.linalg.norm(q - p)) for p, q in zip(way, way[1:])])
            for p, s in zip(way[1:-1], lengths[1:-1]):
                out.append({"t": a["t"] + (b["t"] - a["t"]) * s / lengths[-1], "at": p.tolist()})
        out.append(b)
    return out, notes, issues
