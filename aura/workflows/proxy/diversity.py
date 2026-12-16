"""Batch-wide camera and action comparisons; prose and declared labels cannot create novelty."""
from __future__ import annotations

import numpy as np

DEFAULT_POLICY = {"position_m": .6, "direction_degrees": 12., "fov_fraction": .08,
                  "ignore_opening_fraction": .2, "samples": 32}


def _sample(keys, times, field):
    return np.column_stack([np.interp(times, [k['t'] for k in keys], [field(k)[i] for k in keys])
                            for i in range(len(field(keys[0])))])


def _identities(plan):
    # Local actor names are arbitrary; normalize them by role/category and occurrence.
    return {s['id']: (s['kind'], s['category'], i) for i, s in enumerate(plan.get('subjects', []))}


def _event_signature(compiled):
    """Compare executed bindings and partitions, not asset names, hashes or random seeds."""
    signatures = []
    for record in compiled.get('scene_event_records', []):
        if record['type'] == 'anchored_sway':
            continue  # Shared ambient movement alone does not add another observation.
        evidence = record.get('evidence', {})
        signature = {'type':record['type'], 'sources':sorted(record.get('sources', []))}
        if record['type'] == 'source_release':
            signature['pieces'] = [{k:piece.get(k) for k in
                ('source','source_triangle_indices','volume_m3','cut_normal','cuts_local_z','partition_planes')}
                for piece in evidence.get('linkage', [])]
            signature['partitions'] = [[{'volume_m3':child.get('volume_m3'),
                                         'local_centroid':child.get('local_centroid')}
                                        for child in partition.get('children', [])]
                                       for partition in evidence.get('secondary_partitions', [])]
            signature['receivers'] = sorted({contact['other'] for contact in evidence.get('contacts', [])
                                             if contact.get('other')})
        elif record['type'] == 'native_action':
            signature.update({k:evidence.get(k) for k in ('actor','profile','hop_height_m')})
        signatures.append(signature)
    return signatures


def _same_actions(a, b, duration, compiled_a=None, compiled_b=None):
    names_a, names_b = _identities(a), _identities(b)
    def canonical(value, names, key=''):
        if isinstance(value, str):
            return names.get(value, value)
        if isinstance(value, list):
            return [canonical(v, names, key) for v in value]
        if isinstance(value, dict):
            result = {k: canonical(v, names, k) for k, v in value.items()
                      if k not in ('description', 'purpose', 'connection')}
            path = value.get('path')
            if path:
                result['path'] = _sample(sorted(path, key=lambda k: k['t']),
                    np.linspace(0, duration, 16), lambda k: [*k['at'], k.get('z', k.get('height', 0))]).tolist()
            return result
        return value
    def close(x, y, key=''):
        if isinstance(x, dict) and isinstance(y, dict):
            return x.keys() == y.keys() and all(close(x[k], y[k], k) for k in x)
        if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            return len(x) == len(y) and all(close(i, j, key) for i, j in zip(x, y))
        if isinstance(x, (float, int)) and isinstance(y, (float, int)):
            tolerance = duration * .12 if key in ('t', 'start', 'end', 'from', 'to', 'release') else .35
            return abs(x - y) <= tolerance
        return x == y
    def controlled(plan):
        execution=plan.get('interaction_execution')
        if not execution:return None
        definition=execution['definition']
        # Recipe names, prose and evidence tiers do not make another physical event.
        fields=('kind','sources','pivot','trajectory','grips','pickup_s','placed_s','seat','wheels')
        return {**{k:definition.get(k)for k in fields},
                'actor':{k:v for k,v in definition['actor'].items()if k!='identity_reference'},
                **{k:execution[k]for k in ('start_s','end_s','time_scale')}}
    # Gentle ambient drift is shared background, not a different event. Deliberate articulated
    # or object actions and the actors' paths/gestures do distinguish otherwise identical shots.
    if compiled_a is not None and compiled_b is not None:
        same_events = close(_event_signature(compiled_a), _event_signature(compiled_b))
    else:
        # Different declarative IDs are not proof of different physics. Defer to the compiled
        # bindings rather than rejecting genuinely different implementations before they exist.
        same_events = a.get('scene_events', []) == b.get('scene_events', [])
    return (same_events and
        list(names_a.values()) == list(names_b.values()) and
        close(canonical(controlled(a),names_a),canonical(controlled(b),names_b)) and all(
            close(canonical(a.get(k, []), names_a), canonical(b.get(k, []), names_b))
            for k in ('people', 'things', 'parts')))


def _camera(plan, duration, policy, compiled=None):
    times = np.linspace(0, duration, policy['samples'])
    if compiled is not None:
        camera = compiled['camera']
        keys = [{'t': t * duration, 'eye': eye, 'target': target[1], 'fov': fov[1]}
                for (t, eye), target, fov in zip(camera['eye'], camera['target'],
                    camera.get('fov_track') or [[t, camera['fov']] for t, _ in camera['eye']])]
        eyes = _sample(keys, times, lambda k: k['eye'])
        targets = _sample(keys, times, lambda k: k['target'])
        fovs = _sample(keys, times, lambda k: [k['fov']])
        mode = 'compiled'
    else:
        keys = sorted(plan['camera']['keys'], key=lambda k: k['t'])
        mode = 'absolute' if all('z' in k for k in keys) else 'relative'
        eyes = _sample(keys, times, lambda k: [*k['eye'], k.get('z', k.get('height', 1.7))])
        if not all(isinstance(k['look'], list) for k in keys):
            # Dynamic targets need actual compiled camera rays, not a made-up height.
            return None
        targets = _sample(keys, times, lambda k: k['look'])
        fovs = _sample(keys, times, lambda k: [k.get('fov_scale', 1.)])
    direction = targets - eyes
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    return eyes, direction, fovs, mode


def _metrics(a, b):
    angle = np.degrees(np.arccos(np.clip((a[1] * b[1]).sum(1) /
        np.maximum(np.linalg.norm(a[1],axis=1)*np.linalg.norm(b[1],axis=1),1e-9), -1, 1)))
    return (float(np.linalg.norm(a[0]-b[0],axis=1).mean()), float(angle.mean()),
            float((np.abs(a[2]-b[2])/np.maximum(b[2],1e-6)).mean()))


def _by_distance(camera):
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(camera[0],axis=0),axis=1))]
    if distance[-1] < .1:
        return camera[:3]
    times = np.linspace(0,distance[-1],len(distance))
    return tuple(np.column_stack([np.interp(times,distance,field[:,i]) for i in range(field.shape[1])])
                 for field in camera[:3])


def assess(plans, *, duration, policy=None, compiled=None, preferred=()):
    """Keep an accepted representative and flag later near duplicates, across all content labels.

    Planning coordinates are a cheap early filter; compiled rays include actual GT starts, terrain
    elevations and moving targets. Thresholds are engineering defaults, not visual acceptance.
    """
    policy = {**DEFAULT_POLICY, **(policy or {})}
    cameras = {cid: _camera(p, duration, policy, (compiled or {}).get(cid)) for cid, p in plans.items()}
    paths = {cid: _by_distance(c) for cid, c in cameras.items() if c is not None}
    kept = []; pairs = []; issues = {}
    order = list(dict.fromkeys([c for c in preferred if c in plans] + sorted(plans)))
    for cid in order:
        current = cameras[cid]
        if current is None:
            kept.append(cid)
            continue
        for other in kept:
            previous = cameras[other]
            if previous is None or current[3] != previous[3]:
                continue
            if not policy.get('independent_camera') and not _same_actions(
                    plans[cid], plans[other], duration, (compiled or {}).get(cid), (compiled or {}).get(other)):
                continue
            opening = int(policy['samples'] * policy['ignore_opening_fraction'])
            temporal = _metrics(tuple(f[opening:] for f in current[:3]), tuple(f[opening:] for f in previous[:3]))
            spatial = _metrics(paths[cid], paths[other])
            bounds = (policy['position_m'], policy['direction_degrees'], policy['fov_fraction'])
            matched = [v for v in (temporal, spatial) if all(x <= bound for x,bound in zip(v,bounds))]
            if matched:
                position, angle, fov = min(matched, key=lambda v: sum(x/b for x,b in zip(v,bounds)))
                pairs.append({'case': cid, 'representative': other, 'mean_position_m': round(position, 4),
                              'mean_direction_degrees': round(angle, 3), 'mean_fov_fraction': round(fov, 4)})
                issues[cid] = [f'Near duplicate of {other}: ' + (
                    'camera composition and trajectory need a meaningful change; changing subjects or events '
                    'does not resolve this camera-only match' if policy.get('independent_camera', False) else
                    'change observation, trajectory or actual event; new titles, speed labels and small '
                    'offsets do not add coverage')]
                break
        else:
            kept.append(cid)
    routes = {}; motions = {}
    for cid, plan in plans.items():
        for histogram, label in ((routes, plan.get('exploration', {}).get('route', 'unassigned')),
                                 (motions, plan.get('shot', {}).get('motion', 'undeclared'))):
            histogram.setdefault(label, []).append(cid)
    exploration = {cid:p for cid,p in plans.items() if p.get('content')=='camera_exploration'}
    coverage_issues = []
    if len(exploration) >= 6 and all(p.get('shot') for p in exploration.values()):
        counts = {}
        for cid,p in exploration.items():counts.setdefault(p['shot']['motion'],[]).append(cid)
        if len(counts) < 3:
            coverage_issues.append('Camera exploration needs at least three realized motion families; '
                                   'report missing scene capabilities instead of repeating one traversal')
            dominant = max(counts.values(),key=len)
            for cid in dominant[2:]:
                if cid not in preferred:
                    issues.setdefault(cid,[]).extend(coverage_issues)
    return {'issues': issues, 'near_duplicates': pairs, 'route_coverage': routes, 'motion_coverage': motions,
            'coverage_issues': coverage_issues,
            'policy': policy, 'scope': 'programmatic_similarity_only', 'independent_visual_review': False}


def check_shot(plan, camera, *, native_targets=(), event_targets=()):
    """Reject unsupported motion labels using the actual compiled camera, without changing physics."""
    shot = plan.get('shot')
    if not shot:
        return ['Whole-batch planning requires shot objective, motion, phases and targets']
    eyes = np.asarray([p for _, p in camera['eye']]); targets = np.asarray([p for _, p in camera['target']])
    direction = targets - eyes
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    path = float(np.linalg.norm(np.diff(eyes, axis=0), axis=1).sum())
    movement = eyes[-1] - eyes[0]
    turn = np.degrees(np.arccos(np.clip(direction @ direction[0], -1, 1))).max()
    motion = shot['motion']
    controlled_actor=((plan.get('interaction_execution')or{}).get('definition')or{}).get('actor',{}).get('id')
    targets = set(shot.get('targets', []))
    tracked = set(native_targets) | set(event_targets) | set(plan.get('authored_motion', {}).get('subjects', []))
    if controlled_actor:
        tracked.add(controlled_actor)
    valid = {'rise': movement[2] >= .8, 'lower': movement[2] <= -.8,
             'advance': float(movement @ direction[0]) >= 1.,
             'retreat': float(movement @ direction[0]) <= -1.,
             'lateral': abs(float(np.cross(direction[0], movement)[2])) >= 1.,
             'arc': path >= 2. and turn >= 30., 'look_back': turn >= 100.,
             'tilt': np.ptp(np.degrees(np.arcsin(np.clip(direction[:, 2], -1, 1)))) >= 20.,
             'revisit': path >= 2. and np.linalg.norm(movement) <= max(1., path * .25),
             'follow': (bool(plan.get('people')) or bool(tracked & targets)) and path >= 1., 'observe': True}
    if valid.get(motion, False):
        return []
    forward = float(movement @ direction[0])
    lateral = abs(float(np.cross(direction[0], movement)[2]))
    tilt = float(np.ptp(np.degrees(np.arcsin(np.clip(direction[:, 2], -1, 1)))))
    required = {'rise': 'vertical displacement >=0.8m', 'lower': 'vertical displacement <=-0.8m',
                'advance': 'forward displacement >=1m', 'retreat': 'forward displacement <=-1m',
                'lateral': 'lateral displacement >=1m', 'arc': 'path >=2m and turn >=30deg',
                'look_back': 'turn >=100deg', 'tilt': 'pitch span >=20deg',
                'revisit': 'path >=2m and endpoint distance <=max(1m, path*0.25)',
                'follow': 'an authorized follow target and path >=1m'}
    return [f'Declared shot.motion {motion} is not realized by compiled camera; '
            f'required: {required.get(motion, "supported motion label")}; measured: '
            f'path={path:.3f}m, displacement={np.round(movement, 4).tolist()}, '
            f'forward={forward:.3f}m, lateral={lateral:.3f}m, turn={turn:.2f}deg, pitch span={tilt:.2f}deg']
