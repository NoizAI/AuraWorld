"""Cheap geometric framing checks for external shots of principal people.

Projection checks cropping, not visibility through other geometry. The exact GT
opening is exempt; no camera or pose is changed by this checker.
"""
from bisect import bisect_right
from itertools import product
import math

import numpy as np

from ...world.geometry import interpolate, rotate


POLICY = {'opening_fraction': .2, 'min_body_fraction': .055,
          'margin': .025, 'max_bad_fraction': .15, 'samples': 25}


def opening(camera, points, *, size=(768, 416)):
    """A coarse opening-context guard; recognizability still needs visual inspection."""
    xy, depth = project(points, camera_at(camera, 0), size[0]/size[1])
    return bool(np.all(depth > .05) and np.all(xy > -.02) and np.all(xy < 1.02))


def project(points, camera, aspect):
    eye = np.asarray(camera['eye'], float)
    forward = np.asarray(camera['target'], float) - eye
    forward /= max(np.linalg.norm(forward), 1e-9)
    right = np.cross(forward, camera.get('up', [0, 0, 1]))
    right /= max(np.linalg.norm(right), 1e-9)
    up = np.cross(right, forward)
    delta = np.asarray(points, float) - eye
    depth = delta @ forward
    divisor = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    span = math.tan(math.radians(camera['horizontal_fov']) / 2)
    xy = np.column_stack((.5 + (delta @ right) / (2 * divisor * span),
                          .5 - (delta @ up) * aspect / (2 * divisor * span)))
    return xy, depth


def camera_at(camera, fraction):
    return {'eye': interpolate(camera['eye'], fraction),
            'target': interpolate(camera['target'], fraction),
            'up': interpolate(camera['up'], fraction) if 'up' in camera else [0, 0, 1],
            'horizontal_fov': interpolate(camera['fov_track'], fraction)
            if 'fov_track' in camera else camera.get('fov', 62)}


def assess(camera, bounds_at, *, size=(768, 416), policy=None):
    policy = {**POLICY, **(policy or {})}
    bad = []
    fractions = np.linspace(policy['opening_fraction'], policy.get('end_fraction', 1), policy['samples'])
    for fraction in fractions:
        points = bounds_at(float(fraction))
        xy, depth = project(points, camera_at(camera, float(fraction)), size[0] / size[1])
        lower, upper = xy.min(axis=0), xy.max(axis=0)
        margin = policy['margin']
        reason = None
        if np.any(depth <= .05): reason = 'behind or too close to camera'
        elif np.any(lower < margin) or np.any(upper > 1-margin): reason = 'body cropped at frame edge'
        elif upper[1]-lower[1] < policy['min_body_fraction']: reason = 'principal person too small'
        if reason: bad.append({'fraction': round(float(fraction), 4), 'reason': reason,
                               'bounds': np.round([lower, upper], 4).tolist()})
    return {'passed': len(bad)/len(fractions) <= policy['max_bad_fraction'],
            'samples': len(fractions), 'bad_samples': bad,
            'scope': 'projected body bounds after establishing opening; occlusion not assessed'}


def compiled(case, plan, *, size=(768, 416), world=None, duration=None):
    if plan.get('viewpoint') != 'external': return {}, []
    people = {s['id'] for s in plan.get('subjects', []) if s['kind'] == 'person'}
    reports, issues = {}, []
    for person in sorted(people):
        parts = [e for e in (world or {}).get('entities',[])+case.get('additions', [])
                 if e.get('motion_subject') == person or e.get('parent') == person]
        if not parts: continue
        corners = {}
        for e in parts:
            vertices = np.asarray(e['vertices'], float)
            corners[e['id']] = np.array(list(product(*zip(vertices.min(axis=0), vertices.max(axis=0)))))

        def bounds_at(fraction):
            points = []
            for e in parts:
                pose = e
                track = case.get('entity_tracks', {}).get(e['id'])
                if track:
                    index = max(0, min(len(track['times'])-1, bisect_right(track['times'], fraction+1e-12)-1))
                    pose = {**e, **track['poses'][index]}
                points.append(rotate(pose.get('quaternion', [0, 0, 0, 1]), corners[e['id']]) + pose['position'])
            return np.concatenate(points)

        phase = None
        if case.get('event_inspection'):
            from ...contracts.scene_events import inspection_policy
            from ...core import require, sealed
            records = [sealed(r) for r in case.get('scene_event_records', [])]
            data = {'events':[{'id':r['id'],'type':r['type'],'inspection':r.get('inspection')} for r in records]}
            bound = inspection_policy(plan, data)
            require(bound == case['event_inspection'], 'Framing inspection binding mismatch')
            phase = {'opening_fraction':.05, 'end_fraction':bound['establish_fraction']}
        result = assess(case['camera'], bounds_at, size=size, policy=phase)
        if phase:
            if any(not p.get('exists',True) for e in parts for p in case.get('entity_tracks',{}).get(e['id'],{}).get('poses',[])):
                result['passed']=False
                result['bad_samples'].append({'reason':'inspection requires the physical person to remain present throughout'})
            result['scope'] = 'establishment body readability; later event visibility checked separately'
            result['phase'] = phase
        reports[person] = result
        if not result['passed']:
            samples = [{**r, 'time_s': round(r['fraction'] * duration, 3) if duration is not None else None}
                       for r in result['bad_samples'][:3] if 'fraction' in r]
            issues.append(f"Third-person framing: {person} has cropped or unreadable body in "
                          f"{len(result['bad_samples'])}/{result['samples']} post-opening samples; "
                          f"keep head, body and feet inside the frame with a margin; failing samples={samples}; "
                          f"bounds are normalized XY, required margin={POLICY['margin']}, "
                          f"minimum body height fraction={POLICY['min_body_fraction']}")
    return reports, issues
