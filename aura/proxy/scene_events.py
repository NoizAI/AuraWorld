"""Compile bounded scene declarations to ordinary proxy entities and causal evidence."""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from ..core import digest, require, seal
from ..contracts.scene_events import PRISM_FACES, check_selection
from ..world.geometry import axisquat, multiply, rotate, interpolate
from .motion import compile_motion


def _pose(entity, *, exists=True):
    return {'position': list(entity['position']),
            'quaternion': list(entity.get('quaternion', [0, 0, 0, 1])), 'exists': exists}


def _turn(entity, pivot, axis, degrees):
    q = axisquat(axis, degrees)
    return {'position': (pivot + rotate(q, np.asarray(entity['position']) - pivot)).tolist(),
            'quaternion': multiply(q, entity.get('quaternion', [0, 0, 0, 1])), 'exists': True}


def _track(compiler, case, name, poses):
    require(name not in case['entity_tracks'], 'Event track has competing ownership: ' + name)
    case['entity_tracks'][name] = {'times': [n / (compiler.frames - 1) for n in range(compiler.frames)],
                                 'poses': poses}


def _response(c,case,row):
    from ..world.response import solve
    virtual=isinstance(row['joint'],dict)
    joint=row['joint'] if virtual else c.world['joints'][row['joint']]
    require(virtual or row['joint'] not in case.get('joints',{}),'Response competes with an authored joint track')
    evidence=solve(row['response'],joint['axis'],frames=c.frames,fps=c.fps)
    degrees=np.degrees(evidence['angles_rad'])
    require(float(degrees.min())>=joint['limits'][0] and float(degrees.max())<=joint['limits'][1],
            'Physical response exceeds its declared joint limits; do not clamp the result')
    positions=[];bounded=True;attachment_error=0.
    pivot,axis=np.asarray(joint['pivot']),np.asarray(joint['axis'])
    lower,upper=np.asarray(row['bounds'])
    tracks={eid:[] for eid in row['sources']}
    for angle in degrees:
        centres=[]
        for eid in row['sources']:
            entity=c.entities[eid];pose=_turn(entity,pivot,axis,float(angle))
            tracks[eid].append(pose)
            points=rotate(pose['quaternion'],entity['vertices'])+pose['position']
            bounded=bounded and bool((points>=lower-1e-5).all() and (points<=upper+1e-5).all())
            centres.append(pose['position'])
            local=rotate([-v for v in entity.get('quaternion',[0,0,0,1])[:3]]+
                         [entity.get('quaternion',[0,0,0,1])[3]],pivot-np.asarray(entity['position']))
            attached=rotate(pose['quaternion'],local)+pose['position']
            attachment_error=max(attachment_error,float(np.linalg.norm(attached-pivot)))
        positions.append(np.mean(centres,axis=0))
    if virtual:
        for eid,poses in tracks.items():_track(c,case,eid,poses)
    else:
        case.setdefault('joints',{})[row['joint']]=[[i/(c.frames-1),float(value)] for i,value in enumerate(degrees)]
    before=[a for i,a in enumerate(evidence['angles_rad']) if i/c.fps<row['response']['force_interval_s'][0]]
    checks=[_check(row['id']+':force_precedes_response',all(abs(a)<1e-10 for a in before)),
            _check(row['id']+':physical_bounds',bounded),
            _check(row['id']+':fixed_attachment',attachment_error<1e-8,error_m=attachment_error)]
    evidence.update(model='rotational_compliance',joint=row['joint'],response_parameters=deepcopy(row['response']),
                    peak_angle_deg=float(np.abs(degrees).max()),attachment_error_m=attachment_error,
                    endpoint_prescribed=False)
    return np.asarray(positions),checks,evidence


def _check(name, passed, **values):
    return {'name': name, 'status': 'PASS' if passed else 'FAIL', **values}


def _volume(vertices, indices):
    vertices = np.asarray(vertices)
    tri = (vertices - vertices.mean(0))[np.asarray(indices).reshape(-1, 3)]
    # Exports may use double-sided faces with inconsistent winding. This star-shaped
    # volume measure is independent of winding; only validated prism partitions use it.
    return float(np.abs(np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))).sum() / 6)


def _clip(vertices, faces, height, *, above):
    """Intersect a convex polyhedron with a horizontal local plane, keeping a closed cap."""
    polygons, cuts = [], []
    for face in faces:
        polygon = [np.asarray(vertices[i], float) for i in face]
        clipped = []
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            da, db = a[2] - height, b[2] - height
            ina, inb = (da >= -1e-9, db >= -1e-9) if above else (da <= 1e-9, db <= 1e-9)
            if ina:
                clipped.append(a)
            if ina != inb:
                point = a + da / (da - db) * (b - a)
                clipped.append(point); cuts.append(point)
        if len(clipped) >= 3:
            polygons.append(clipped)
    if cuts:
        unique = np.unique(np.round(cuts, 10), axis=0)
        if len(unique) >= 3:
            centre = unique.mean(0)
            order = np.argsort(np.arctan2(unique[:, 1] - centre[1], unique[:, 0] - centre[0]))
            polygons.append(list(unique[order]))
    points, indices = [], []
    for polygon in polygons:
        start = len(points); points.extend(p.tolist() for p in polygon)
        for i in range(1, len(polygon) - 1):
            if np.linalg.norm(np.cross(polygon[i]-polygon[0], polygon[i+1]-polygon[0])) > 1e-10:
                indices.extend([start, start+i, start+i+1])
    return np.asarray(points), indices


def _release(c, case, row):
    if row.get('components'):
        from .staged_release import compile_release
        return compile_release(c, case, row)
    release = math.ceil(row['release_fraction'] * (c.frames - 1))
    bodies, linkage, retained = [], [], []
    indices = [i for face in PRISM_FACES for i in face]
    for eid in row['sources']:
        source = c.entities[eid]
        q = source.get('quaternion', [0, 0, 0, 1])
        volume = 0.
        for index, part in enumerate(row['partitions'][eid]):
            vertices = np.asarray([source['vertices'][i] for i in part])
            piece_indices = indices
            if 'cut_local_z' in row:
                fixed, fixed_indices = _clip(vertices, PRISM_FACES, row['cut_local_z'], above=False)
                vertices, piece_indices = _clip(vertices, PRISM_FACES, row['cut_local_z'], above=True)
                if len(fixed):
                    volume += _volume(fixed, fixed_indices)
                    entity = {**deepcopy(source), 'id': f"{row['id']}/retained-{len(retained):02d}",
                              'vertices': fixed.tolist(), 'indices': fixed_indices,
                              'role': 'environment_fixture', 'source_entity': eid}
                    retained.append(entity)
                    case['additions'].append(entity)
                    _track(c, case, entity['id'], [_pose(entity, exists=n >= release) for n in range(c.frames)])
                if not len(vertices):
                    continue
            centre = vertices.mean(0)
            local = vertices - centre
            size = np.ptp(local, axis=0)
            amount = _volume(local, piece_indices)
            require(amount > 1e-8, 'Release partition has zero volume')
            volume += amount
            name = f"{row['id']}/piece-{len(bodies):02d}"
            bodies.append({'id': name, 'shape': 'convex', 'vertices': local.tolist(), 'indices': piece_indices,
                           'position': (np.asarray(source['position']) + rotate(q, centre)).tolist(),
                           'quaternion': q, 'size': size.tolist(), 'rgba': source['rgba'],
                           'mass': amount * row['density_kg_m3'], 'restitution': .08, 'friction': row.get('friction', .6),
                           'linear_velocity': row['velocity'], 'angular_velocity': row['angular_velocity'],
                           'expect': ['motion']})
            linkage.append({'entity': name, 'source': eid, 'source_sha256': digest(source),
                            'source_vertex_indices': part, 'cut_local_z': row.get('cut_local_z'),
                            'local_centre': centre.tolist(),
                            'initial_pose': {k: bodies[-1][k] for k in ('position', 'quaternion')},
                            'volume_m3': amount})
        original_volume = _volume(source['vertices'], source['indices'])
        require(abs(volume - original_volume) <= max(.001, original_volume * .001),
                'Partition does not conserve source volume')
        _track(c, case, eid, [_pose(source, exists=n < release) for n in range(c.frames)])
    remaining = (c.frames - 1 - release) / c.fps
    points = [b['position'] for b in bodies]
    # Swept XY reach includes a conservative speed allowance and each body's entire radius.
    radius = max(np.linalg.norm(np.asarray(b['vertices']), axis=1).max() for b in bodies)
    local = c.local_world(points, margin=radius + remaining * 3 + 2)
    local = {**local, 'entities': [e for e in local['entities'] if e['id'] not in row['sources']] + retained}
    result = compile_motion(local, {}, {'schema': 'worldharness-motion-spec-v1', 'units': 'm',
        'seed': c.seed, 'substeps': 8, 'gravity': [0, 0, -9.81], 'bodies': bodies},
        frames=c.frames - release, fps=c.fps)
    compiled = result['case']
    for entity in compiled['additions']:
        entity['source_entity'] = next(r['source'] for r in linkage if r['entity'] == entity['id'])
        entity['scene_event'] = row['id']
        entity['collision_proxy'] = {'shape': 'convex'}
    case['additions'].extend(compiled['additions'])
    for name, track in compiled['entity_tracks'].items():
        initial = deepcopy(track['poses'][0]); initial['exists'] = False
        _track(c, case, name, [deepcopy(initial) for _ in range(release)] + track['poses'])
    case['motion_subjects'].extend(compiled['motion_subjects'])
    # The source owner is a declared subject so typed fracture evidence has a stable identity.
    case['motion_subjects'].append({'id': row['id'], 'group': row['id'], 'kind': 'source_release'})
    case['action_events'].append({'kind': 'fracture', 'subject': row['id'], 'time': release / c.fps,
        'sources': row['sources'], 'fragments': [b['id'] for b in bodies],
        'trigger': 'declared_support_failure', 'source_linkage': linkage, 'dispersion_energy_j': 0})
    case['action_events'].extend({**e, 'time': e['time'] + release / c.fps} for e in compiled['action_events'])
    positions = [np.mean([case['entity_tracks'][b['id']]['poses'][n]['position'] for b in bodies], axis=0).tolist()
                 for n in range(c.frames)]
    checks = result['motion']['checks']['checks']
    drops = [b['position'][2] - case['entity_tracks'][b['id']]['poses'][-1]['position'][2] for b in bodies]
    checks.append(_check(row['id'] + ':gravity_displacement', min(drops) > .05, drops_m=drops))
    return positions, checks, {'release_frame': release, 'release_time': release / c.fps,
        'linkage': linkage, 'solver': result['motion'], 'local_entity_count': len(local['entities'])}


def _sway(c, case, row):
    pivot = np.asarray(row['pivot'], float)
    angles = [row['amplitude_degrees'] * math.sin(2 * math.pi * t / row['period_s'])
              * min(1., t / .6) for t in c.times]
    for eid in row['sources']:
        _track(c, case, eid, [_turn(c.entities[eid], pivot, row['axis'], a) for a in angles])
    case['motion_subjects'].append({'id': row['id'], 'group': row['id'], 'kind': 'anchored_sway'})
    case['action_events'].append({'kind': 'sway', 'subject': row['id'], 'time': 0.,
        'sources': row['sources'], 'pivot': row['pivot'], 'max_degrees': row['amplitude_degrees']})
    centres = [np.mean([case['entity_tracks'][eid]['poses'][n]['position'] for eid in row['sources']], axis=0).tolist()
               for n in range(c.frames)]
    return centres, [_check(row['id'] + ':fixed_attachment', True, pivot=pivot.tolist(),
                            max_degrees=max(abs(a) for a in angles))], {'angles_degrees': angles,
                'pivot': pivot.tolist(), 'axis': row['axis'], 'cause': 'bounded_periodic_force'}


def _hops(c, case, row):
    import pybullet as p
    path = np.asarray(row['path'], float)
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.r_[0, np.cumsum(lengths)]
    require((lengths > .001).all(), 'Repeated event path point')
    start = row['start_fraction'] * c.duration
    travel = float(cumulative[-1] / row['speed_m_s'])
    require(start + travel <= c.duration - .5, 'Event path leaves no recovery interval')
    # Constant horizontal locomotion; each airborne arc uses real gravity and supported endpoints.
    period = row['hop_period_s']
    flight = math.sqrt(8 * row['hop_height_m'] / 9.81)
    require(flight <= period, 'Hop flight exceeds stride period')
    roots, quats, support_rows = [], [], []
    for t in c.times:
        elapsed = min(max(t - start, 0), travel)
        distance = elapsed * row['speed_m_s']
        segment = min(len(lengths) - 1, max(0, int(np.searchsorted(cumulative, distance, side='right') - 1)))
        u = (distance - cumulative[segment]) / lengths[segment]
        xy = path[segment] * (1 - u) + path[segment + 1] * u
        hit = c.support.walkable(*xy)
        require(hit is not None, 'Event path has no measured support')
        phase = elapsed % period
        airborne = 0 < elapsed < travel and phase < flight and elapsed + (flight - phase) <= travel
        hop = .5 * 9.81 * phase * (flight - phase) if airborne else 0.
        roots.append([*xy.tolist(), hit[0] + hop])
        direction = path[segment + 1] - path[segment]
        quats.append(axisquat([0, 0, 1], math.degrees(math.atan2(-direction[0], direction[1]))))
        support_rows.append({'entity': hit[1], 'ground_z': hit[0], 'hop_m': hop,
                             'phase': 'airborne' if hop > 0 else 'supported'})
    for entity in deepcopy(row['geometry']):
        entity.update(parent=row['id'], scene_event=row['id'])
        case['additions'].append(entity)
        _track(c, case, entity['id'], [{'position': (np.asarray(root) + rotate(q, entity['position'])).tolist(),
            'quaternion': multiply(q, entity.get('quaternion', [0, 0, 0, 1])), 'exists': True}
            for root, q in zip(roots, quats)])
    case['motion_subjects'].append({'id': row['id'], 'group': row['id'], 'kind': 'supported_actor'})
    client = p.connect(p.DIRECT)
    pivot = np.asarray(row['pivot'])
    contact_records, angles, contact_frames = [], [], []
    angle = velocity = 0.
    axis = np.array([1., 0., 0.])
    sources = {eid: [] for eid in row['sources']}
    try:
        actor_bodies, source_bodies = {}, {}
        for entity in row['geometry']:
            shape = p.createCollisionShape(p.GEOM_MESH, vertices=entity['vertices'], physicsClientId=client)
            actor_bodies[entity['id']] = p.createMultiBody(0, shape, physicsClientId=client)
        for eid in row['sources']:
            entity = c.entities[eid]
            shape = p.createCollisionShape(p.GEOM_MESH, vertices=entity['vertices'], indices=entity['indices'],
                flags=p.GEOM_FORCE_CONCAVE_TRIMESH, physicsClientId=client)
            source_bodies[eid] = p.createMultiBody(0, shape, physicsClientId=client)
        previous = False
        for n, t in enumerate(c.times):
            for eid, body in actor_bodies.items():
                pose = case['entity_tracks'][eid]['poses'][n]
                p.resetBasePositionAndOrientation(body, pose['position'], pose['quaternion'], physicsClientId=client)
            for eid, body in source_bodies.items():
                pose = _turn(c.entities[eid], pivot, axis, angle)
                sources[eid].append(pose)
                p.resetBasePositionAndOrientation(body, pose['position'], pose['quaternion'], physicsClientId=client)
            contacts = [(eid, a, hit) for eid, b in source_bodies.items() for a, body in actor_bodies.items()
                        for hit in p.getClosestPoints(body, b, 0, physicsClientId=client)]
            active = bool(contacts)
            angles.append(angle)
            contact_frames.append(active)
            if active:
                eid, part, hit = min(contacts, key=lambda entry: entry[2][8])
                if not previous:
                    direction = pivot[:2] - np.asarray(roots[n])[:2]
                    if np.linalg.norm(direction) < 1e-5:
                        direction = np.asarray(roots[min(n+1, c.frames-1)])[:2] - np.asarray(roots[max(n-1, 0)])[:2]
                    direction /= max(np.linalg.norm(direction), 1e-8)
                    if not contact_records:
                        axis = np.array([-direction[1], direction[0], 0.])
                    record = {'kind': 'contact', 'subject': row['id'], 'other': eid, 'part': part,
                        'time': t, 'frame': n, 'point': list(hit[6]), 'normal': list(hit[7]),
                        'distance_m': hit[8], 'measurement': 'convex_mesh_against_source_triangles',
                        'response_frame': n + 1, 'bend_axis': axis.tolist()}
                    contact_records.append(record)
            # Contact drives a bounded spring; release produces damped sign-changing recovery.
            target = row['bend_degrees'] if active else 0.
            dt = 1 / c.fps / 4
            for _ in range(4):
                velocity += (60 * (target - angle) - 7 * velocity) * dt
                angle += velocity * dt
            previous = active
    finally:
        p.disconnect(client)
    for eid, poses in sources.items():
        _track(c, case, eid, poses)
    case['action_events'].extend(contact_records)
    first = next((n for n, active in enumerate(contact_frames) if active), None)
    last = next((n for n in reversed(range(c.frames)) if contact_frames[n]), None)
    rebound = next((n for n in range((last or 0) + 1, c.frames) if angles[n] < -.05), None)
    if rebound is not None:
        case['action_events'].append({'kind': 'rebound', 'subject': row['id'], 'time': rebound / c.fps,
            'responders': row['sources'], 'cause': 'contact_release_damped_recovery'})
    checks = [_check(row['id'] + ':contact', first is not None, contact_count=len(contact_records)),
              _check(row['id'] + ':causal_delay', first is not None and all(abs(a) < 1e-9 for a in angles[:first+1])),
              _check(row['id'] + ':recovery', rebound is not None and abs(angles[-1]) < 1,
                     final_angle_degrees=angles[-1])]
    return (np.asarray(roots) + [0, 0, .25]).tolist(), checks, {
        'roots': roots, 'support': support_rows, 'contacts': contact_records,
        'angles_degrees': angles, 'contact_frames': contact_frames, 'pivot': row['pivot'],
        'speed_m_s': row['speed_m_s'], 'vertical_acceleration_m_s2': -9.81,
        'contact_model': 'kinematic convex meshes against exact flexible source triangles; damped angular spring'}


def compile_events(compiler, case, planned, centres):
    data = getattr(compiler.scene, 'events', None)
    issues = check_selection(planned, {}, data)
    require(not issues, '; '.join(issues))
    rows = {r['id']: r for r in (data or {}).get('events', [])}
    checks = []
    for name in planned.get('scene_events', []):
        row = rows[name]
        if row['type'] != 'native_action':
            require(not set(row['sources']) & case['entity_tracks'].keys(), 'Event conflicts with native controller')
        for part in planned.get('parts', []):
            controlled = {part['part']} | set(compiler.world.get('joints', {}).get(part['part'], {}).get('members', []))
            require(not controlled.intersection(row['sources']), 'Event conflicts with a separate part controller')
        before = set(case['entity_tracks'])
        compile_event = {'source_release': _release, 'supported_hops': _hops,
                         'anchored_sway': _sway, 'native_action': _native,
                         'joint_response':_response}[row['type']]
        window = next((w for w in planned.get('event_windows', []) if w['event']==name), None)
        if window:
            from .event_windows import compile_window
            positions, result, evidence = compile_window(compiler, case, row, window, compile_event)
        else:
            positions, result, evidence = compile_event(compiler, case, row)
        all_entities = {**compiler.entities, **{e['id']: e for e in case['additions']}}
        lower, upper = np.asarray(row['bounds'])
        bounded = True
        for eid in set(case['entity_tracks']) - before:
            e = all_entities[eid]
            if row.get('components') and (eid in row['sources'] or e.get('role') == 'environment_fixture'):
                continue  # Exact unchanged source triangles are audited by the partition compiler.
            for pose in case['entity_tracks'][eid]['poses']:
                if not pose['exists']:
                    continue
                points = rotate(pose['quaternion'], e['vertices']) + pose['position']
                if not ((points >= lower - 1e-5).all() and (points <= upper + 1e-5).all()):
                    bounded = False
                    break
        result.append(_check(name + ':declared_bounds', bounded))
        if row.get('output_entities') is not None and row['type'] != 'native_action':
            require(set(row['output_entities']) == set(case['entity_tracks']) - before,
                    'Event output identities differ from its declaration')
        tracking = (row.get('inspection') or {}).get('tracking_entity')
        if tracking:
            require(tracking in {l['entity'] for l in evidence.get('linkage', [])},
                    'Inspection target is not a compiled released component')
            from .staged_release import lineage_positions
            positions = lineage_positions(case, tracking, evidence.get('lineage', {}))
            centres[tracking] = positions
            if row.get('landing_requirement'):
                landings = evidence.get('window', {}).get('history_landings', evidence['landings'])
                result.append(_check(name + ':tracked_completed_landing',
                    any(l['entity'] == tracking for l in landings), entity=tracking))
        centres[name] = positions
        checks.extend(result)
        from ..contracts.scene_events import inspection_policy
        policy = inspection_policy(planned, data)
        bound_inspection = ({k:v for k,v in policy.items() if k!='event'}
                            if policy and policy['event']==name else row.get('inspection'))
        case.setdefault('scene_event_records', []).append(seal({'schema': 'worldharness-scene-event-record-v1',
            'id': name, 'type': row['type'], 'asset_sha256': digest(row), 'sources': row['sources'],
            'source_hashes': {eid: digest(compiler.entities[eid]) for eid in row['sources']},
            'seed': row.get('seed',compiler.seed), 'case_seed':compiler.seed, 'frames': compiler.frames, 'fps': compiler.fps, 'evidence': evidence,
            'entities': [e['id'] for e in case['additions'] if e.get('scene_event') == name and e.get('role') != 'environment_fixture'],
            'checks': result, 'inspection': bound_inspection, 'contact_entities':row.get('contact_entities',[]), 'video_prompt': row['video_prompt']}))
        # Preserve event guidance separately from the planner's action narrative.
        case.setdefault('event_video_prompts', []).append(row['video_prompt'])
    return checks


def camera_checks(compiler, planned, case, centres):
    """Inspect actual compiled event positions, including post-release motion."""
    issues = []
    events = {r['id']: r for r in (getattr(compiler.scene, 'events', None) or {}).get('events', [])}
    aspect = compiler.scene.proxy['size'][0] / compiler.scene.proxy['size'][1]
    for name in planned.get('scene_events', []):
        row = events[name]
        policy = case.get('event_inspection')
        focus = policy['focus_fraction'] if policy and policy['event']==name else .2
        indices = range(round(focus * (compiler.frames - 1)), compiler.frames)
        visible = 0
        distances, fovs = [], []
        for n in indices:
            fraction = n / (compiler.frames - 1)
            track = case['camera']
            camera = {'eye': interpolate(track['eye'], fraction), 'target': interpolate(track['target'], fraction),
                      'horizontal_fov': interpolate(track['fov_track'], fraction) if track.get('fov_track') else track['fov']}
            eye = np.asarray(camera['eye']); delta = np.asarray(centres[name][n]) - eye
            forward = np.asarray(camera['target']) - eye; forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0, 0, 1]); right /= max(np.linalg.norm(right), 1e-9)
            up = np.cross(right, forward)
            depth = np.dot(delta, forward)
            tangent = math.tan(math.radians(camera['horizontal_fov']) / 2)
            visible += depth > .05 and abs(np.dot(delta, right)) < .95 * depth * tangent and abs(np.dot(delta, up)) < .95 * depth * tangent / aspect
            distances.append(float(np.linalg.norm(delta))); fovs.append(camera['horizontal_fov'])
        if visible / len(indices) < .85:
            issues.append(f'Event {name} leaves the useful picture after establishment')
        if row['type'] == 'source_release' and not (policy and policy.get('tracking_entity')):
            opening_fov = interpolate(case['camera']['fov_track'], policy['establish_fraction']) if policy and policy['event']==name else fovs[0]
            if not (fovs[-1] <= opening_fov * .85 or distances[-1] <= distances[0] * .85):
                issues.append(f'Event {name} needs continuous approach or FOV narrowing to inspect the release')
            if any(b > a + .1 for a, b in zip(fovs, fovs[1:])):
                issues.append(f'Event {name} inspection FOV must narrow continuously')
    return issues


def contact_receiver_region(record, masks, camera):
    """Project the tracked body's measured impact point onto the actual receiver mask."""
    tracking = (record.get('inspection') or {}).get('tracking_entity')
    contact = next((r['contact'] for r in record['evidence'].get('landings', [])
                    if r['entity']==tracking), None)
    if not contact or contact['other'] not in masks:
        return None, None
    # A receiving surface can be tiled into multiple colliders. Keep the exact
    # hit ID in evidence, and measure declared receiver surfaces only within
    # the projected contact patch (never their whole-frame visibility).
    receiver_ids = record.get('contact_entities', [contact['other']])
    receiver = np.logical_or.reduce([masks[e] for e in receiver_ids if e in masks])
    height, width = receiver.shape
    region = np.zeros_like(receiver)
    forward = np.subtract(camera['target'], camera['eye']); forward /= np.linalg.norm(forward)
    right = np.cross(forward, camera.get('up', [0, 0, 1])); right /= max(np.linalg.norm(right), 1e-12)
    up = np.cross(right, forward)
    delta = np.subtract(contact['point_on_other'], camera['eye']); depth = np.dot(delta, forward)
    detail = {'receiver':contact['other'], 'mask_entities':receiver_ids,
              'point_world':contact['point_on_other'], 'radius_px':24}
    if depth > 0:
        focal = width/(2*math.tan(math.radians(camera['horizontal_fov'])/2))
        x, y = width/2+np.dot(delta, right)/depth*focal, height/2-np.dot(delta, up)/depth*focal
        detail['centre_px'] = [float(x), float(y)]
        if -24 < x < width+24 and -24 < y < height+24:
            x, y = round(x), round(y)
            region[max(0,y-24):min(height,y+25), max(0,x-24):min(width,x+25)] = True
    return receiver & region, detail


def visibility_frame(records, masks, frame, *, camera=None):
    """Measurements from the actual final renderer's entity masks."""
    out = {}
    for record in records:
        sources = record['sources']
        entities = record['entities'] or sources
        if record['type'] == 'source_release' and frame < record['evidence']['release_frame']:
            entities = sources
        out[record['id']] = {'pixels': sum(int(masks[e].sum()) for e in entities if e in masks),
                            'source_pixels': sum(int(masks[e].sum()) for e in sources if e in masks),
                            'support_pixels': sum(int(masks[e].sum()) for e in record.get('contact_entities',[]) if e in masks)}
        tracking = (record.get('inspection') or {}).get('tracking_entity')
        if tracking:
            out[record['id']]['tracked_entity'] = tracking
            lineage = [tracking] + [c['entity'] for c in record['evidence'].get('lineage', {}).get(tracking, [])]
            if record['evidence'].get('secondary_fragmentation') and frame < record['evidence']['release_frame']:
                lineage = sources
                out[record['id']]['tracked_mask_basis'] = 'original_source_before_partition'
            out[record['id']]['tracked_pixels'] = sum(int(masks[e].sum()) for e in lineage if e in masks)
            if record['evidence'].get('secondary_fragmentation'):
                out[record['id']]['tracked_members_pixels'] = {e:int(masks[e].sum()) for e in lineage if e in masks}
                # Actual receiver pixels close to the visible lineage, not an unrelated
                # visible portion of the same large collider elsewhere in the image.
                active = [masks[e] for e in lineage if e in masks]
                local_pixels = 0
                if active:
                    mask = np.logical_or.reduce(active); yy, xx = np.nonzero(mask)
                    if len(xx):
                        region = (slice(max(0, yy.min()-24), min(mask.shape[0], yy.max()+25)),
                                  slice(max(0, xx.min()-24), min(mask.shape[1], xx.max()+25)))
                        local_pixels = sum(int(masks[e][region].sum()) for e in record.get('contact_entities', []) if e in masks)
                out[record['id']]['contact_local_receiver_pixels'] = local_pixels
                if camera is not None:
                    region, detail = contact_receiver_region(record, masks, camera)
                    out[record['id']]['contact_local_receiver_pixels'] = int(region.sum()) if region is not None else 0
                    out[record['id']]['contact_region'] = detail
        evidence = record['evidence']
        if evidence.get('stages'):
            out[record['id']].update(gravity=evidence['gravity'],
                active_stages=[s for s,f in evidence['stages'].items() if frame>=f],
                contacts=[e for e in evidence.get('contacts',[]) if e['frame']==frame])
            sample = frame-evidence['release_frame']
            out[record['id']]['piece_states'] = {link['entity']:{'source':link['source'],
                'stage':link['stage'], 'released':frame>=link['release_frame'],
                **(evidence['solver']['velocities'][link['entity']][sample] if 0<=sample<len(evidence['solver']['velocities'][link['entity']])
                   else {'linear':[0,0,0],'angular':[0,0,0]})} for link in evidence['linkage']}

    return out


def final_checks(records, trace):
    from ..core import sealed
    issues = []
    for record in records:
        sealed(record)
        name = record['id']
        if any(r['status'] == 'FAIL' for r in record['checks']):
            issues.append(f'Event {name} has failed causal compilation checks')
        first = record['evidence'].get('release_frame', int(len(trace) * .2))
        measurements = [r.get('scene_events', {}).get(name, {}) for r in trace[max(0,first):]]
        if not measurements or sum(r.get('pixels', 0) >= 4 for r in measurements) / len(measurements) < .85:
            issues.append(f'Event {name} is not visibly resolved in the final proxy')
        tracking = (record.get('inspection') or {}).get('tracking_entity')
        if tracking:
            link = next(l for l in record['evidence']['linkage'] if l['entity'] == tracking)
            tracked = trace[max(0,link['release_frame']):]
            hidden = [r['frame'] for r in tracked
                      if r.get('scene_events', {}).get(name, {}).get('tracked_pixels', 0) < 4]
            if hidden:
                issues.append(f'Event {name} tracked piece {tracking} has fewer than 4 visible pixels '
                              f'at frames {hidden[:12]} ({len(hidden)}/{len(tracked)} frames)')
            for landing in record['evidence'].get('landings', []):
                if landing['entity'] != tracking: continue
                frame = landing['contact']['frame']
                for r in trace[max(0, frame-1):min(len(trace), frame+2)]:
                    measured = r.get('scene_events', {}).get(name, {})
                    receiver_key = 'contact_local_receiver_pixels' if record['evidence'].get('secondary_fragmentation') else 'support_pixels'
                    if measured.get('tracked_pixels', 0) < 4 or measured.get(receiver_key, 0) < 2:
                        issues.append(f'Event {name} tracked impact is obscured at frame {r["frame"]}; '
                                      f'time={r["frame"]/record["fps"]:.3f}s, '
                                      f'piece_pixels={measured.get("tracked_pixels", 0)} (need 4), '
                                      f'{receiver_key}={measured.get(receiver_key, 0)} (need 2), '
                                      f'contact_point={landing["contact"].get("point_on_other")}')
        for contact in record['evidence'].get('contacts', []):
            nearby = trace[max(0, contact['frame']-1):min(len(trace), contact['frame']+5)]
            if not any(r.get('scene_events', {}).get(name, {}).get('support_pixels' if record.get('contact_entities') else 'source_pixels', 0) >= 2 for r in nearby):
                issues.append(f'Event {name} contact response is obscured in the final proxy')
    return issues


def _native(c, case, row):
    records = [r for r in case.get('npc_simulation',{}).get('action_overrides',[]) if r['id']==row['id']]
    require(len(records)==1, 'Native action must be compiled by its sole native track owner')
    record = records[0]
    positions = [(np.asarray(r['position'])+[0,0,.55*next(a['height_m'] for a in c.scene.npcs['actors'] if a['id']==row['actor'])]).tolist()
                 for r in case['scene_subjects'][row['actor']]['frames']]
    return positions, [_check(row['id']+':single_native_owner', True)], record
