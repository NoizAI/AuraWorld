"""Executable state at a clip boundary. Video pixels never write world state."""
from copy import deepcopy
import math

import numpy as np

from ..core import artifact, digest, require
from ..world.behavior import Simulation
from ..world.geometry import rotate, state_at
from ..scene.controls import declared


def _simulation(scene, snapshot=None):
    return Simulation(scene.world, scene.npcs, snapshot=snapshot, seed=scene.npcs.get('seed', 7),
                      world_binding=artifact(scene.root / 'world.json')['sha256'])


def initial(scene, fps):
    sites = scene.spec.get('camera_sites') or [{}]
    camera = scene.world.get('source_camera') or sites[0]
    require(isinstance(camera, dict) and 'eye' in camera and 'target' in camera, 'Scene needs a source camera')
    return dict(schema='aura-world-state-v1', step_id='initial', parent_step=None,
                camera={**camera, 'up': camera.get('up', [0, 0, 1]),
                        'horizontal_fov': camera.get('horizontal_fov', scene.proxy.get('fov', 62))},
                joints={j: 0. for j in scene.world.get('joints', {})}, subjects={}, processes={},
                objects={}, additions=[], held_contacts={}, fps=fps, tick=0, world_time_s=0.,
                npc_geometry=_npc_geometry(scene) if scene.npcs else None,
                npc_snapshot=_simulation(scene).snapshot() if scene.npcs else None)


def advance(scene, state, seconds):
    # Wall time never advances a session.
    require(math.isfinite(seconds) and 0 <= seconds <= 3600, 'Advance by 0–3600 seconds')
    ticks = round(seconds * state['fps'])
    if not ticks:
        return
    state['tick'] += ticks
    state['world_time_s'] = state['tick'] / state['fps']
    for process in state['processes'].values():
        if process['active']:
            process['active_ticks'] += ticks
            process['accumulated_s'] = process['active_ticks'] / state['fps']
    if scene.npcs:
        sim = _simulation(scene, state['npc_snapshot'])
        sim.advance(state['world_time_s'])
        state['npc_snapshot'] = sim.snapshot()


def rebind(state, scene):
    """A verified revision can add controls but cannot silently reset existing state."""
    result = deepcopy(state)
    known = {e['id'] for e in scene.world['entities']}
    additions = {e['id'] for e in state['additions']}
    require(not known & additions and set(state['objects']) <= known | additions,
            'Scene revision changes persistent entity IDs. An explicit migration is needed.')
    joints = scene.world.get('joints', {})
    require(state['joints'].keys() <= joints.keys(), 'Scene revision removed a joint')
    for name, joint in joints.items():
        value = result['joints'].setdefault(name, 0.)
        require(joint['limits'][0] <= value <= joint['limits'][1], 'Incompatible joint: ' + name)
    # A new joint takes over its members. A saved free-object track would
    # otherwise override that joint even after it starts moving.
    members = {member for j in joints.keys() - state['joints'].keys() for member in joints[j]['members']}
    for entity in scene.world['entities']:
        eid = entity['id']
        if eid in members and eid in result['objects']:
            pose = result['objects'].pop(eid)
            require(pose.get('exists', True) and math.dist(pose['position'], entity['position']) < 1e-5
                    and abs(np.dot(pose['quaternion'], entity.get('quaternion', [0, 0, 0, 1]))) > .99999,
                    'New control needs a matching rest pose for ' + eid)
    snapshot = result['npc_snapshot']
    if snapshot:
        require(scene.npcs and snapshot.get('continuation_supported', True),
                'Cannot resume this NPC action without a validated rejoin')
        sim = _simulation(scene)
        if sim.binding != snapshot['binding']:
            # Scene Builder protects the NPC definition. Recheck paths and actor geometry too.
            from ..proxy.npcs import check_support
            from ..world.support import Support
            owned = {i for a in scene.npcs['actors'] for i in a['entities']}
            require(result.get('npc_geometry') == _npc_geometry(scene), 'NPC rest geometry changed')
            check_support(scene.npcs, Support({**scene.world, 'entities': [
                e for e in scene.world['entities'] if e['id'] not in owned]}))
            snapshot['binding'] = sim.binding
            _simulation(scene, snapshot)
    return result


def _npc_geometry(scene):
    owned = {i for a in scene.npcs['actors'] for i in a['entities']}
    return digest([scene.npcs, [e for e in scene.world['entities'] if e['id'] in owned]])


def attach_npcs(case, scene, state, proxy):
    if not scene.npcs:
        return
    from ..proxy.npcs import compile_npcs
    snapshot = state['npc_snapshot']
    result = compile_npcs(scene.world, scene.npcs, {'npc_start': {'policy': 'continue'}},
                          frames=proxy['frames'], fps=proxy['fps'], seed=snapshot['seed'],
                          snapshot=snapshot, world_binding=artifact(scene.root / 'world.json')['sha256'])
    case['entity_tracks'].update(result['entity_tracks'])
    case.update(npc_asset=scene.npcs, npc_simulation=result['npc_simulation'],
                scene_subjects=result['scene_subjects'])


def inherit_controls(case, state):
    """Passive values are inputs, never synthetic two-keyframe animations."""
    case['initial_joints'] = {k: v for k, v in state['joints'].items() if v}


def _flow_cues(case, state, scene):
    """Animate declared flow meshes on their process clock without loading scene scripts."""
    tracks = case['entity_tracks']
    for op in (declared(scene) or {}).get('operations', []):
        flow = op.get('flow')
        if not isinstance(flow, dict) or flow.get('process') != op['joint']:
            continue
        owned = {cue['entity'] for cue in op.get('visibility_states', [])}
        if flow.get('jet') not in owned:
            continue
        jet = tracks[flow['jet']]['poses']
        tick = state['processes'].get(op['joint'], {}).get('active_ticks', 0)
        times = (tick + np.cumsum([p['exists'] for p in jet]) - 1) / state['fps']

        def offset(eid, delta):
            if eid not in owned:
                return
            poses = tracks[eid]['poses']
            x, y, z = poses[0]['position']
            for pose, dz in zip(poses, delta):
                if pose['exists']:
                    pose['position'] = [x, y, z + float(dz)]
            # Also resume older takes that only toggled visibility.
            if eid in state['objects']:
                poses[0]['position'] = state['objects'][eid]['position']

        for cue in flow.get('streaks', []):
            period = cue['period_s']
            require(period > 0, 'Flow streak period must be positive')
            phase = (times / period + cue['phase']) % 1
            offset(cue['entity'], (.5 - phase) * cue['spacing_m'])
        for cue in flow.get('spray', []):
            v, g = cue['vertical_speed_m_s'], flow['gravity_m_s2']
            require(v > 0 and g > 0, 'Spray speed and gravity must be positive')
            duration = 2 * v / g
            t = (times + cue['phase'] * duration) % duration
            offset(cue['entity'], t * (v - .5 * g * t))


def next_person_color(additions, assigned=()):
    """Choose a distinct proxy colour for a new actor in this take."""
    from ..workflows.proxy.library import PERSON_PROXY_PALETTE
    used = [part['rgba'] for part in additions if part['id'].endswith('-body')]
    used.extend(assigned)
    palette = [[.38, .5, .73, 1.], *PERSON_PROXY_PALETTE]
    if not used:
        return palette[0]
    return max(palette, key=lambda color: min(math.dist(color, other) for other in used))


def preserve(case, state, scene):
    """Restore parked actors and props. Each track has exactly one owner."""
    from ..contracts.content import bind
    _flow_cues(case, state, scene)
    rows = {}
    live = {e['id'] for e in case['additions']}
    old = {e['id']: e for e in state['additions']}
    authored = {r['id'] for r in case.get('motion_subjects', []) if r.get('authored')}
    for row in case.get('introduced_subjects', []):
        sid = row['id']
        rows[sid] = row['kind']
        if sid in authored:
            members = set(row['entities'])
            prior = state['subjects'].get(sid, {}).get('entities')
            require(members == set(prior) if prior else not members.intersection(old),
                    'Keep the original parts of each actor: ' + sid)
    colors = {}
    for part in case['additions']:
        sid = part.get('motion_subject') or part.get('parent')
        if rows.get(sid) != 'person' or sid in authored:
            continue
        prior = old.get(part['id']) or old.get(sid + '-body')
        if prior:
            part['rgba'] = prior['rgba']
        else:
            if sid not in colors:
                colors[sid] = next_person_color(state['additions'], colors.values())
            part['rgba'] = colors[sid]
    for sid, subject in state['subjects'].items():
        members = subject.get('entities', [])
        if not members:
            continue
        if sid in rows:
            require(rows[sid] == subject['kind'], 'Subject kind changed: ' + sid)
            continue
        require(not live.intersection(members), 'Partial subject replacement: ' + sid)
        rows[sid] = subject['kind']
        case['additions'].extend(old[i] for i in members)
        for group in [sid, *members]:
            if group in state['held_contacts']:
                case.setdefault('held_contacts', {})[group] = state['held_contacts'][group]
    # Never strand a held prop when its owner moves. Explicit carried tracks
    # are compiled by the harness and checked against the prior hand pose.
    for sid, subject in state['subjects'].items():
        holder = subject.get('held_by')
        if holder and holder in state['subjects']:
            moving = live.intersection(state['subjects'][holder]['entities'])
            require(not moving or live.intersection(subject['entities']),
                    f'{holder} must keep carrying or place {sid}')
    # A parked part needs its saved pose. A replaced limb has no track in this rig.
    retired = old.keys() - {e['id'] for e in case['additions']}
    tracks = case['entity_tracks']
    for eid, pose in state['objects'].items():
        if eid not in retired and eid not in tracks and eid not in live and eid not in case.get('articulations', {}):
            tracks[eid] = {'times': [0., 1.], 'poses': [pose, pose]}
    bind(case, scene.world, [{'id': sid, 'kind': kind} for sid, kind in rows.items()])


def camera_track(camera):
    return {**{k: [[0., camera[k]], [1., camera[k]]] for k in ('eye', 'target', 'up')},
            'fov': camera['horizontal_fov']}


def posed_entities(scene, state):
    case = {'camera': camera_track(state['camera']), 'initial_joints': state['joints']}
    poses = state_at(scene.world, case, 0.)['objects']
    poses.update(state['objects'])
    if state['npc_snapshot'] and state['npc_snapshot'].get('continuation_supported', True):
        poses.update(_simulation(scene, state['npc_snapshot']).poses()[0])
    return [{**e, **poses[e['id']]} for e in scene.world['entities'] + state['additions']
            if poses[e['id']].get('exists', True)]


def _changed_limbs(state, case, first):
    """Studio and batch walking use different legs. Compare soles at a standing handoff."""
    retired = set()
    for row in case.get('introduced_subjects', []):
        sid = row['id']
        prior = state['subjects'].get(sid, {})
        old, new = set(prior.get('entities', [])), set(row['entities'])
        if row['kind'] != 'person' or not old or old == new:
            continue
        simple = {sid + '-' + side + '-leg' for side in ('left', 'right')}
        split = {sid + '-pelvis'} | {sid + '-' + side + '-' + part
                                    for side in ('left', 'right') for part in ('thigh', 'shin', 'foot')}
        require(prior.get('posture') == 'standing' and
                (old - new, new - old) in ((simple, split), (split, simple)),
                'Incompatible person geometry: ' + sid)
        height = prior['height']
        straight, bent = (state['objects'], first) if simple <= old else (first, state['objects'])
        for side in ('left', 'right'):
            prefix = sid + '-' + side
            leg, foot = straight[prefix + '-leg'], bent[prefix + '-foot']
            # Local half-lengths of the rounded leg and the separate sole.
            a = leg['position'] + rotate(leg['quaternion'], [[0, 0, -.275 * height]])[0]
            b = foot['position'] + rotate(foot['quaternion'], [[0, 0, -.0125 * height]])[0]
            require(leg.get('exists', True) and foot.get('exists', True) and math.dist(a, b) < .025,
                    'Foot discontinuity: ' + prefix)
        retired.update(old - new)
    return retired


def check_boundary(state, case, first):
    """Check measured frame zero against the parent, including off-screen entities."""
    for key, value in state['joints'].items():
        require(abs(first['joints'].get(key, 0.) - value) < 1e-5, 'Joint discontinuity: ' + key)
    retired = _changed_limbs(state, case, first['entities'])
    for name, old in state['objects'].items():
        if name in retired:
            continue
        pose = first['entities'].get(name)
        require(pose is not None and pose.get('exists', True) == old.get('exists', True),
                'Missing or replaced entity: ' + name)
        require(math.dist(pose['position'], old['position']) < .025 and
                abs(np.dot(pose['quaternion'], old['quaternion'])) > .999,
                'Pose discontinuity: ' + name)
    for sid, person in state['subjects'].items():
        if person.get('entities') or person.get('position') is None:
            continue
        body = first['entities'].get(sid + '-body')
        require(body and math.dist(body['position'][:2], person['position'][:2]) < .05,
                'The new person must start at the selected position')
    if not state.get('camera_cut'):
        a, b = state['camera'], first['camera']
        def direction(c):
            v = np.subtract(c['target'], c['eye'])
            return v / max(np.linalg.norm(v), 1e-9)
        require(math.dist(a['eye'], b['eye']) < .02 and np.dot(direction(a), direction(b)) > .9998
                and abs(a['horizontal_fov'] - b['horizontal_fov']) < .1
                and math.dist(a['up'], b['up']) < .02,
                'Camera discontinuity. Start from the previous camera or request a cut.')
    if state['npc_snapshot']:
        require(case['npc_simulation']['initial_snapshot'] == state['npc_snapshot'],
                'NPC simulation did not start at the parent tick')


def _processes(scene, state, trace):
    # Count intervals [frame, frame + 1) including the final displayed sample.
    result = deepcopy(state['processes'])
    thresholds = {op['joint']: min((c['threshold'] for c in op.get('visibility_states', [])), default=1e-6)
                  for op in (declared(scene) or {}).get('operations', [])}
    for frame in trace:
        for name, value in frame['joints'].items():
            active = abs(value) > thresholds.get(name, 1e-6)
            if not active and name not in result:
                continue
            row = result.setdefault(name, dict(active=False, active_ticks=0))
            if active != row['active']:
                row.update(active=active, started_at_s=(state['tick'] + frame['frame']) / state['fps']
                           if active else None)
            row['active_ticks'] += int(active)
            row['accumulated_s'] = row['active_ticks'] / state['fps']
    return result


def transition(scene, state, case, trace, step, plan):
    check_boundary(state, case, trace[0])
    last, fps = trace[-1], state['fps']
    tick = state['tick'] + len(trace)
    out = {**state, 'step_id': step, 'parent_step': state['step_id'], 'tick': tick,
           'world_time_s': tick / fps, 'camera': last['camera'],
           'processes': _processes(scene, state, trace), 'joints': {**state['joints'], **last['joints']},
           'held_contacts': case.get('held_contacts', {}), 'additions': case['additions']}
    out.pop('camera_cut', None)
    out.pop('sha256', None)
    driven = {e['id'] for e in scene.world['entities'] if e.get('motion') in out['joints']}
    if scene.npcs:
        snapshot = case['npc_simulation']['end_snapshot']
        if snapshot.get('continuation_supported', True):
            sim = _simulation(scene, snapshot)
            sim.advance(tick / fps)
            snapshot = sim.snapshot()
            driven.update(i for a in scene.npcs['actors'] for i in a['entities'])
        out.update(npc_snapshot=snapshot, npc_geometry=_npc_geometry(scene))
    out['objects'] = {k: v for k, v in last['entities'].items() if k not in driven}
    out['subjects'] = deepcopy(state['subjects'])
    refs = plan.get('identity_refs', {})
    motion = plan.get('authored_motion')
    if motion:
        # Each branch inherits only its own last verified program, never a sibling take.
        out['motion_sources'] = [dict(family=motion['family'], content=plan['content'],
                                      story=plan['story'], motion=motion, level='program_verified')]
    for row in case['introduced_subjects']:
        sid = row['id']
        subject = out['subjects'].setdefault(sid, {'kind': row['kind'], 'reference': refs.get(sid)})
        subject['entities'] = row['entities']
        body = last['entities'].get(sid + '-body') or last['entities'][row['entities'][0]]
        info = next((p for p in plan.get('subjects', []) if p['id'] == sid), None)
        if info:
            subject.update({k: info[k] for k in ('category', 'shape', 'size_m') if k in info})
        if sid in case.get('actor_end', {}):
            subject.update(case['actor_end'][sid])
        elif row['kind'] == 'person' and motion and sid in motion['subjects']:
            from ..proxy.authored import anchor
            forward = rotate(body['quaternion'], [0, 1, 0])
            subject.update(height=info['size_m'][2], position=anchor(case, sid, -1),
                           yaw_deg=math.degrees(math.atan2(-forward[0], forward[1])), posture='authored', seat=None)
        elif row['kind'] == 'person' and sid + '-body' in last['entities']:
            if info:
                height = info['size_m'][2]
                q = body['quaternion']
                subject.update(height=height, position=[*body['position'][:2], body['position'][2] - .63*height],
                               yaw_deg=math.degrees(2*math.atan2(q[2], q[3])), posture='standing')
                for rec in case.get('interaction_records', []):
                    if rec['definition']['actor']['id'] == sid:
                        pose = rec['actor_frames'][-1]
                        seated = pose.get('seated', 0) >= 1 - 1e-6
                        subject.update(position=pose['root'], yaw_deg=pose['yaw'],
                                       posture='seated' if seated else 'standing',
                                       seat=rec['definition'].get('seat') if seated else None)
        else:
            subject.update(position=body['position'], quaternion=body['quaternion'])
    for thing in plan.get('things', []):
        subject = out['subjects'][thing['subject']]
        carried = thing.get('carried') or {}
        held = thing['mode'] == 'carried' and round(carried['to'] * fps) >= len(trace)-1
        subject['held_by'] = carried.get('person') if held else None
        subject['supported_by'] = None if held else carried.get('place_on', thing.get('on'))
    for sid, subject in out['subjects'].items():
        if subject['kind'] == 'person':
            subject['holding'] = [k for k, s in out['subjects'].items() if s.get('held_by') == sid]
    require(all(s.get('entities') for s in out['subjects'].values()), 'A requested subject is missing')
    return out
