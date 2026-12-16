"""Small deterministic controls. Anything ambiguous goes to the normal builder."""
import math
import re

import numpy as np

from ..core import require
from ..proxy import control_states
from ..scene.controls import declared, motion_conflicts
from . import state


def vector(value):
    xyz = np.asarray(value, dtype=float)
    require(xyz.shape == (3,) and np.isfinite(xyz).all() and np.max(abs(xyz)) < 1e6, 'Invalid coordinate')
    return xyz.tolist()


def camera(row):
    eye, target = vector(row['eye']), vector(row['target'])
    require(math.dist(eye, target) > .001, 'Camera needs a look direction')
    return dict(eye=eye, target=target)


def actor_site(view, walkways):
    eye = np.array(view['eye'])
    forward = np.subtract(view['target'], eye)[:2]
    forward /= max(np.linalg.norm(forward), 1e-8)
    for d in (3., 3.5, 2.5, 2., 1.5, 1., .6, 4.):
        for angle in (0., .35, -.35, .65, -.65):
            x, y = eye[:2] + d*(forward + angle*np.array([-forward[1], forward[0]]))
            z = walkways.ground(x, y, near=walkways.support.floor_z)
            if z is not None and .6 < eye[2]-z < 3.:
                return [float(x), float(y), z]


def resolve_subject(start, prompt, request):
    """Explicit IDs take precedence over the Studio selection, including for Agent."""
    people = [sid for sid, subject in start['subjects'].items() if subject['kind'] == 'person']
    selected = request.get('subject')
    if selected:
        require(selected in people, f'Unknown person: {selected}')
    mentioned = [sid for sid in people if re.search(r'(?<![a-zA-Z0-9_])' + re.escape(sid) +
                                                     r'(?![a-zA-Z0-9_])', prompt)]
    for name in re.findall(r'(?<![a-zA-Z0-9_])person_\d+(?![a-zA-Z0-9_])', prompt):
        require(name in people, f'Unknown person: {name}')
    if len(mentioned) == 1:
        selected = mentioned[0]
    elif not selected and len(people) == 1:
        selected = people[0]
    new = [sid for sid in people if not start['subjects'][sid].get('entities')]
    if not selected and len(new) == 1:
        selected = new[0]
    if not selected and len(people) > 1 and not mentioned:
        from .movement import _goal
        mode, _ = _goal(prompt.strip(' .。!！'))
        pronoun = re.search(r'这个人|这个角色|这名人物|^人物|(?<!其)他(?!们)|她(?!们)|\b(this person|he|she)\b', prompt, re.I)
        require(not pronoun and mode not in ('sit', 'walk', 'rise'),
                'Select a person or name their ID in the prompt.')
    if selected:
        request['subject'] = selected


def _joint(scene, prompt):
    # Match only a single declared control, never drop extra actions from the request.
    text = re.sub(r'^(?:保持现在的视角|保持当前视角|保持视角不变)[，, ]*', '', prompt)
    text = re.sub(r'[，, ]*其他一切保持不变$', '', text)
    match = re.fullmatch(r'(open|close|turn on|turn off|打开|关上|关闭)\s*(?:the )?(.+?)(?:到一半| halfway)?', text, re.I)
    half = text.endswith('到一半') or text.lower().endswith(' halfway')
    if match:
        verb, target = (x.lower() for x in match.groups())
        opening = verb in ('open', 'turn on', '打开')
    else:
        match = re.fullmatch(r'(?:把|将)?(?:刚才关掉的)?(.+?)(?:缓缓|慢慢)?(?:打开到一半|开到一半|半开)', text)
        if not match:
            return
        target, opening, half = match[1].lower(), True, True
    names = {k.lower(): k for k in scene.world.get('joints', {})}
    for operation in (declared(scene) or {}).get('operations', []):
        names.setdefault(operation['id'].lower(), operation['joint'])
    key = names.get(target)
    if key and (opening or not half):
        limits = scene.world['joints'][key]['limits']
        value = max(limits, key=abs) if opening else 0.
        return key, value * .5 if half else value


def _record(case, rows, duration):
    require(isinstance(rows, list) and 1 <= len(rows) <= 600, 'Expected 1–600 path samples')
    times = [float(r['t']) for r in rows]
    require(0 <= times[0] <= .25 and times[-1] <= duration + .5 and
            all(a < b for a, b in zip(times, times[1:])), 'Invalid recording clock')
    views = [camera(r) for r in rows]
    times[0] = 0.
    for key in ('eye', 'target'):
        keys = [[min(t / duration, 1.), v[key]] for t, v in zip(times, views) if t < duration]
        case['camera'][key] = keys + [[1., views[-1][key]]]


def build(scene, start, prompt, proxy, request, *, movement=None):
    text = prompt.strip(' .。!！')
    rows = request.get('recording')
    count, fps = proxy['frames'], proxy['fps']
    duration = (count - 1) / fps
    joint = None if movement else _joint(scene, text)
    actor = any(r.get('position') is not None for r in rows or [])
    people = [k for k, s in start['subjects'].items() if s['kind'] == 'person']
    new = [k for k in people if not start['subjects'][k].get('entities')]
    sid = request.get('subject')
    if not sid and len(people) == 1:
        sid = people[0]
    if sid:
        text = re.sub(r'^(?:让)?' + re.escape(sid) + r'(?![a-zA-Z0-9_])[，, ]*', '', text)
    hold = text.lower() in ('hold', 'wait', '静止', '等待', '保持不动')
    case = dict(case_id='direct', camera=state.camera_track(start['camera']), additions=[],
                entity_tracks={}, joints={}, action_events=[])
    state.inherit_controls(case, start)
    if rows:
        _record(case, rows, duration)
    elif joint:
        name, value = joint
        old = start['joints'][name]
        require(old != value, f'{name} is already in that state')
        end = .9 if re.search('缓缓|慢慢', text) else .65
        case['joints'][name] = [[0., old], [.15, old], [end, value], [1., value]]
        case['action_events'].append({'event': f'{name} -> {value}', 'time': end * duration})
    if actor or new or (not rows and not joint and not hold):
        from .movement import move
        if new and (hold or joint):
            for person in new:
                if not move(scene, start, case, proxy, 'hold', person, request):
                    return None
        elif any(person != sid for person in new) or not move(scene, start, case, proxy, text, sid, request, movement):
            return None
    inv = declared(scene)
    conflicts = motion_conflicts(case, inv)
    require(not conflicts, ' '.join(conflicts))
    control_states.bind(case, scene.world, inv, count)
    state.attach_npcs(case, scene, start, proxy)
    state.preserve(case, start, scene)
    return case, dict(mode='recording' if rows else 'direct', goal=prompt,
                      actors=case.get('actor_end', {}), joints=case['joints'])
