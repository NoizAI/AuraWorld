"""Proxy-only evaluation inputs and physical route exclusion, independent of video quality."""
from functools import cached_property
from pathlib import Path

import numpy as np

from ..core import read, require, verify
from ..contracts.input_rules import motion_exclusion


class RouteCache:
    """Process-local exact exclusion inputs, without retaining render geometry.

    File replacement or modification invalidates the entry. Artifact verification
    remains the caller's responsibility, as it is for an ordinary read.
    """
    def __init__(self):
        self._entries = {}
        self._content = {}

    def read(self, path, *, content_sha256=None):
        """Reuse verified identical frozen copies when the caller supplies their checked hash."""
        path = Path(path).resolve()
        stat = path.stat()
        version = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        entry = self._entries.get(path)
        if entry is None or entry[0] != version:
            route = self._content.get(content_sha256) if content_sha256 else None
            if route is None:
                route = comparison_case(read(path))
                if not route['motion_signature']:
                    route.pop('motion_signature')  # Camera-only entries need no motion samples.
                if content_sha256:
                    self._content[content_sha256] = route
            entry = self._entries[path] = (version, route)
        return entry[1]


class _Route(dict):
    """Cache samples on each comparison snapshot, outside the serialized exclusion record."""

    @cached_property
    def timed(self):
        return _camera(self)

    @cached_property
    def spatial(self):
        eye, direction = self.timed
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(eye, axis=0), axis=1))]
        if distance[-1] < .01:
            return self.timed
        steps = np.linspace(0, distance[-1], len(distance))
        return tuple(np.column_stack([np.interp(steps, distance, field[:, i]) for i in range(3)])
                     for field in (eye, direction))


def comparison_case(case):
    """Normalize each executed motion once before an all-pairs exclusion comparison."""
    route = _Route((k, case[k]) for k in ('case_id', 'camera', 'fingerprint', 'kind', 'description') if k in case)
    if motion_exclusion(case):
        route['motion_exclusion'] = True
    route['motion_signature'] = motion_signature(case)
    return route


def difficulty_slots(count):
    """A deterministic 30/40/30 allocation; tiers are planning objectives, not quality verdicts."""
    from fractions import Fraction
    weights = {'basic': 3, 'medium': 4, 'hard': 3}
    exact = {k: Fraction(count * v, 10) for k, v in weights.items()}
    sizes = {k: int(v) for k, v in exact.items()}
    for k in sorted(weights, key=lambda k: -(exact[k] - sizes[k]))[:count - sum(sizes.values())]:
        sizes[k] += 1
    return [k for k in weights for _ in range(sizes[k])]


def _camera(case):
    c = case['camera']
    times = np.linspace(.2, 1, 32)
    def track(keys):
        return np.column_stack([np.interp(times, [k[0] for k in keys], [k[1][i] for k in keys])
                                for i in range(3)])
    eye, target = track(c['eye']), track(c['target'])
    direction = target - eye
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    return eye, direction


def route_overview(cases):
    """Bound planner context: exclusion routes, not full per-frame simulation traces."""
    result = []
    for case in cases:
        camera = case['camera']
        tracks = {}
        for key in ('eye', 'target'):
            values = camera[key]
            indices = sorted(set(int(i) for i in np.linspace(0, len(values) - 1, min(6, len(values)))))
            tracks[key] = [[round(float(values[i][0]), 3), [round(float(v), 3) for v in values[i][1]]]
                           for i in indices]
        result.append({'case_id': case['case_id'], 'kind': case.get('kind'),
                       'camera': {**tracks, 'fov': camera.get('fov')},
                       'description': str(case.get('description', ''))[:240]})
    return result


def overlapping(a, b):
    """Reject camera-route near copies even if IDs, prose, NPC seeds or timing labels differ."""
    return overlap_reason(a, b) is not None


def overlap_reason(a, b):
    """Identify the exclusion evidence so repair targets the actual copied input."""
    if a.get('fingerprint') and a.get('fingerprint') == b.get('fingerprint'):
        return 'fingerprint'
    if (motion_exclusion(a) or motion_exclusion(b)) and same_motion(a, b):
        return 'executed_motion'

    def close(x, y):
        if np.linalg.norm(x[0] - y[0], axis=1).mean() >= .35:
            return False
        angle = np.degrees(np.arccos(np.clip((x[1] * y[1]).sum(axis=1), -1, 1))).mean()
        return angle < 10

    x = a if isinstance(a, _Route) else _Route(a)
    y = b if isinstance(b, _Route) else _Route(b)
    return 'camera_route' if close(x.timed, y.timed) or close(x.spatial, y.spatial) else None


def motion_signature(case):
    """Sample executed articulation independently of camera, prose, identity and minor offsets.

    Empty/static motion is not evidence of a duplicate interaction. This is a conservative
    programmatic check, not proof of semantic independence or visual acceptance.
    """
    if 'motion_signature' in case:
        return case['motion_signature']
    members = {eid for row in case.get('introduced_subjects', []) for eid in row['entities']}
    subjects = {row['id'] for row in case.get('motion_subjects', [])}
    members.update(subjects)
    while True:
        expanded = members | {e['id'] for e in case.get('additions', [])
                              if e.get('motion_subject') in subjects or e.get('parent') in members}
        if expanded == members: break
        members = expanded
    tracks = []
    for keys in case.get('joints', {}).values():
        if not isinstance(keys, list) or len(keys) < 2: continue
        values = np.asarray([k[1] for k in keys], float)
        if values.ndim != 1 or np.ptp(values) < .01: continue
        sampled = np.interp(np.linspace(0, 1, 32), [k[0] for k in keys], values - values[0])
        tracks.append(sampled[:, None].round(4).tolist())
    articulated = bool(tracks)
    for eid, track in case.get('entity_tracks', {}).items():
        if members and eid not in members:
            continue
        if not members and (articulated or case.get('kind') in ('camera_exploration', 'transition')):
            continue  # Shared ambient movement is not a copied interaction.
        if not isinstance(track, dict):
            continue
        poses = track.get('poses', [])
        if len(poses) < 2 or not all('position' in p for p in poses):
            continue
        positions = np.asarray([p['position'] for p in poses], float)
        rotations = np.asarray([p.get('quaternion', [0, 0, 0, 1]) for p in poses], float)
        if np.ptp(positions, axis=0).max() < .05 and np.ptp(rotations, axis=0).max() < .05:
            continue
        positions -= positions[0]
        indices = np.linspace(0, len(poses)-1, 32)
        values = np.column_stack([positions, rotations])
        samples = np.column_stack([np.interp(indices, np.arange(len(poses)), values[:, i]) for i in range(7)])
        tracks.append(samples.round(4).tolist())
    return sorted(tracks, key=lambda t: tuple(np.asarray(t).ravel()))


def same_motion(a, b):
    x, y = motion_signature(a), motion_signature(b)
    if not x or len(x) != len(y):
        return False
    remaining = list(y)
    def close(track, other):
        if np.shape(track) != np.shape(other): return False
        if np.allclose(track, other, atol=.12, rtol=0): return True
        def spatial(samples):
            values = np.asarray(samples)
            distance = np.r_[0, np.linalg.norm(np.diff(values, axis=0), axis=1).cumsum()]
            if distance[-1] < .01: return values
            return np.column_stack([np.interp(np.linspace(0, distance[-1], 32), distance, values[:, i])
                                    for i in range(values.shape[1])])
        if np.allclose(spatial(track), spatial(other), atol=.12, rtol=0): return True
        def unit_extent(samples):
            values = np.asarray(samples, dtype=float).copy()
            dimensions = 3 if values.shape[1] == 7 else 1
            extent = np.ptp(values[:, :dimensions], axis=0).max()
            if extent >= .05:
                values[:, :dimensions] /= extent
            return spatial(values)
        # Longer travel or a changed excursion alone does not establish a new interaction.
        return np.allclose(unit_extent(track), unit_extent(other), atol=.22, rtol=0)
    for track in x:
        match = next((i for i, other in enumerate(remaining)
                      if close(track, other)), None)
        if match is None:
            return False
        remaining.pop(match)
    return True


def assert_disjoint(training, tests):
    candidates, held_cases = ([comparison_case(c) for c in group] for group in (training, tests))
    for candidate in candidates:
        for held in held_cases:
            require(candidate.get('case_id') != held.get('case_id'), 'Training and test set share case IDs')
            reason = overlap_reason(candidate, held)
            require(reason is None,
                    f"Training/test {reason} overlap: {candidate.get('case_id')} / {held.get('case_id')}")


def validate(manifest):
    require(manifest.get('cases') and manifest.get('count') == len(manifest['cases']), 'Empty or incomplete test set')
    ids = [c['case_id'] for c in manifest['cases']]
    require(len(ids) == len(set(ids)), 'Duplicate test IDs')
    for row in manifest['cases']:
        require(row.get('difficulty') in ('basic', 'medium', 'hard'), 'Test case needs a difficulty tier')
        require('video' not in row and 'reference_video' not in row, 'Test inputs cannot contain target videos')
        for ref in row.get('condition', {}).get('references', []):
            require(ref.get('role') == 'subject_identity' and ref.get('subject_id'),
                    'Only named required subject references belong in a test condition')
            verify(ref['reference'])
        verify(row['case'])
        verify(row['proxy'])
        require(read(row['case']['path'])['case_id'] == row['case_id'], 'Test identity differs')
    return manifest
