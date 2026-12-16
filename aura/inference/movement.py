"""Grounded direct locomotion, including browser trajectories and supported seating."""
import math
import re

import numpy as np

from ..core import identifier, read, require
from ..core.paths import config_path
from ..proxy.seating import travel
from ..world.geometry import rotate
from ..world.support import Support
from ..workflows.proxy.route import Walkways
from .direct import actor_site, vector
from .state import posed_entities


def _goal(text, aliases=None):
    text = re.sub(r'^(?:让)?(?:当前的?)?(?:这个人(?:物)?|这名人物|这个角色|人物|他|她)[，, ]*', '', text)
    if text.lower() in ('stand up', 'get up'):
        return 'rise', None
    if text.lower() in ('hold', 'wait', '静止', '等待', '保持不动', 'add person', '加入人物', '添加人物'):
        return 'hold', None
    match = re.fullmatch(r'(?:walk to (?:the )?)?([\w.-]+) and sit down|sit (?:down )?on (?:the )?([\w.-]+)', text, re.I)
    if match:
        return 'sit', next(x for x in match.groups() if x)
    match = re.fullmatch(r'(?:(?:stand up|get up)(?: from (?:the )?[\w.-]+)? and )?walk to (?:the )?([\w.-]+)', text, re.I)
    if match:
        return 'walk', match[1]
    # Consume only a complete single-person instruction. Keep extra actions for the planner.
    text = re.sub(r'\s+', '', text)
    text = re.sub(r'^(?:让)?(?:一个人)?(?:从[\w.-]+?(?=站起|起身|起来|走到|走向))?', '', text)
    if text in ('起身', '起来', '站起来', '站起身', '站起身来'):
        return 'rise', None
    text = re.sub(r'^(?:站起身来?|站起来|起身|起来)?[，,]*(?:然后|再|后)?', '', text)
    walk = r'(?:走到了?|走向|走去|去|前往|回到|走回到?|返回)'
    sit = re.fullmatch(rf'(?:{walk}|坐到|坐在|在)(.+?)(?:前面|前|上)?[，,]*(?:并|然后|再)?坐下(?:来)?', text)
    match = sit or re.fullmatch(walk + r'(.+?)(?:边上|旁边|边|前面|前|口)?(?:[，,]*(?:然后)?停[下住])?', text)
    if not match:
        return None, None
    name = match[1]
    target = (aliases or {}).get(name) or read(config_path('inference.json'))['aliases'].get(name, name)
    return ('sit' if sit else 'walk'), target


def _destinations(entities, target):
    return [e for e in entities if e.get('collision', True) and
            target.lower() in (e['id'].lower(), (e.get('parent') or '').lower(), e['id'].split('/')[0].lower())]


def _approach_cell(walk, point):
    # A valid endpoint near furniture may not fit the route grid's extra margin.
    # Join it to a nearby clear cell without snapping the saved pose.
    xy = np.asarray(point[:2])
    center = (np.floor(xy / walk.cell) + .5) * walk.cell
    offsets = range(-2, 3)
    nearby = [center + walk.cell * np.array([x, y]) for x in offsets for y in offsets]
    for cell in sorted(nearby, key=lambda c: math.dist(xy, c)):
        if (walk.ground(*cell, near=point[2], radius=walk.radius + .75 * walk.cell) is not None
                and walk.clear_line(xy, cell, near=point[2])):
            return cell


def _destination(items, walk, start, sitting, height):
    boxes = []
    for e in items:
        points = rotate(e.get('quaternion', [0,0,0,1]), e['vertices']) + e['position']
        boxes.append((points.min(0), points.max(0), e['id']))
    if not sitting:
        lo = np.min([v[0] for v in boxes], axis=0)
        hi = np.max([v[1] for v in boxes], axis=0)
        boxes = [(lo, hi, '')]
    options = []
    for lo, hi, eid in boxes:
        middle = (lo+hi)/2
        if sitting and not (.25 < hi[2]-start[2] < .85 and min((hi-lo)[:2]) > .33):
            continue
        for yaw, shift in ((a, u) for a in (0, 90, 180, -90) for u in (0., .27, -.27)):
            angle = math.radians(yaw)
            direction = np.array([-math.sin(angle), math.cos(angle), 0.])
            lateral = np.array([direction[1], -direction[0], 0.])
            edge = middle + direction * (hi-lo)/2 + shift*lateral*(hi-lo)
            root = edge + direction * (.36 if sitting else .65)
            z = walk.ground(*root[:2], near=start[2])
            if z is None or abs(z-start[2]) > .3:
                continue
            root[2] = z
            seat = None
            if sitting:
                point = edge - direction * .22
                point[2] = hi[2]
                patch = [point + lateral*dx*height + direction*dy*height
                         for dx in (-.11, 0., .11) for dy in (-.07, 0., .07)]
                if not all(any(name == eid and abs(h-point[2]) < .025 and nz > .8
                               for h, name, _, nz in walk.support.surfaces(*p[:2])) for p in patch):
                    continue
                if not all(walk.support.clear(*p[:2], point[2]+.01, height*.62) for p in patch):
                    continue
                feet = [(root + sign * lateral * .075 * height).tolist() for sign in (-1, 1)]
                seat = dict(entity=eid, point=point.tolist(), yaw=yaw, feet=feet, contacts=[eid],
                            foot_contacts=[walk.support.walkable(*p[:2], near=z)[1] for p in feet])
            options.append((math.dist(root, start), root, yaw if sitting else yaw+180, seat))
    for _, root, yaw, seat in sorted(options, key=lambda row: row[0]):
        path = walk.route(start[:2], root[:2], near=start[2])
        if path is not None:
            return path, yaw, seat
    entry = _approach_cell(walk, start)
    if entry is not None:
        for _, root, yaw, seat in sorted(options, key=lambda row: row[0]):
            end = _approach_cell(walk, root)
            if end is not None:
                path = walk.route(entry, end, near=start[2])
                if path is not None:
                    return [start[:2], *path, root[:2]], yaw, seat
    raise ValueError('No supported approach. Use a different start or target.')


def _route(path, yaw, duration, begin, end, start, heading, support):
    points = [start]
    for p in path[1:]:
        z = support.ground(*p, near=points[-1][2])
        require(z is not None, 'Path has no ground')
        points.append([*p, z])
    lengths = np.r_[0., np.cumsum([math.dist(a,b) for a,b in zip(points, points[1:])])]
    require(end > begin and lengths[-1] <= (end-begin)*2.2, 'Route too long. Split the walk into two takes.')
    rows = []
    def add(t, pos, angle):
        if rows:
            angle = rows[-1]['yaw'] + (angle-rows[-1]['yaw']+180)%360-180
        rows.append(dict(t=float(t), position=list(pos), yaw=float(angle)))
    add(0., start, heading)
    if begin:
        add(begin, start, heading)
    if lengths[-1] > .01:
        for a, b, offset in zip(points, points[1:], lengths[1:]):
            if offset > 0 and math.dist(a, b) > 1e-6:
                angle = math.degrees(math.atan2(a[0]-b[0], b[1]-a[1]))
                add(begin+(end-begin)*offset/lengths[-1], b, angle)
    add(min(duration, end+.42), points[-1], yaw)
    if rows[-1]['t'] < duration:
        add(duration, points[-1], yaw)
    return rows


def _samples(rows, duration, start, heading, walk):
    keys = []
    for r in rows:
        t = min(duration, float(r['t'])) if keys else 0.
        if keys and t <= keys[-1]['t']:
            break
        x, y, _ = vector(r['position'])
        previous = keys[-1]['position'] if keys else start
        z = walk.ground(x, y, near=previous[2])
        require(z is not None and walk.clear_line(previous[:2], [x, y], near=previous[2]),
                f'Recorded path is blocked or leaves the floor at {t:.2f}s. Clear it and record another path.')
        angle = keys[-1]['yaw'] if keys else heading
        angle += (float(r['yaw_deg']) - angle + 180) % 360 - 180
        if keys:
            require(math.dist(keys[-1]['position'], [x, y, z]) <= .15+3*(t-keys[-1]['t']),
                    'Recorded path jumps across a surface')
        keys.append(dict(t=t, position=[x,y,z], yaw=angle))
    if keys[-1]['t'] < duration:
        keys.append({**keys[-1], 't': duration})
    return keys


def _follow(camera, frames):
    """Pan from the saved view to the torso, keeping the eye and lens fixed."""
    eye = np.array(camera['eye'][0][1])
    start = np.subtract(camera['target'][0][1], eye)
    def angles(v):
        return math.atan2(v[1], v[0]), math.atan2(v[2], math.hypot(*v[:2]))
    yaw, pitch = angles(start)
    keys = []
    for i, frame in enumerate(frames):
        t = i / (len(frames) - 1)
        offset = np.subtract(frame['body_position'], eye)
        a, b = angles(offset)
        u = min(t / .18, 1.)
        blend = u * u * (3 - 2 * u)
        a = yaw + blend * ((a - yaw + math.pi) % math.tau - math.pi)
        b = pitch + blend * (b - pitch)
        direction = np.array([math.cos(b)*math.cos(a), math.cos(b)*math.sin(a), math.sin(b)])
        distance = (1 - blend) * np.linalg.norm(start) + blend * max(.1, np.linalg.norm(offset))
        keys.append([t, (eye + distance * direction).tolist()])
    camera['target'] = keys


def move(scene, start, case, proxy, text, sid, request, movement=None):
    rows = request.get('recording')
    mode, target = ('record', None) if rows else movement or _goal(text, scene.spec.get("inference_aliases"))
    if not mode:
        return False
    require(sid or not any(s['kind'] == 'person' for s in start['subjects'].values()),
            'Select a person or name their ID in the prompt.')
    sid = identifier(sid or 'person_01')
    subject = start['subjects'].get(sid, {})
    if subject.get('kind', 'person') != 'person':
        return False
    if subject.get('posture') == 'authored':
        # The stock walking rig cannot reproduce this actor's opening pose.
        require(not rows, 'Use a prompt to animate a custom rig instead of a recorded walk')
        return False
    rise = subject.get('posture') == 'seated'
    if rise and mode in ('record', 'sit', 'hold'):
        return False
    if mode == 'rise':
        require(rise, 'The person must be seated before standing up')
    excluded = set(subject.get('entities', []))
    entities = [e for e in posed_entities(scene, start) if e['id'] not in excluded]
    entities.extend(case['additions'])
    destinations = _destinations(entities, target) if target else []
    if target and not destinations:
        # Prefer the exact region ID. A short name must resolve unambiguously.
        regions = (scene.exploration or {}).get('regions', [])
        anchors = [r['anchor'] for r in regions if r['id'] == target]
        if not anchors:
            anchors = [r['anchor'] for r in regions if r['id'].endswith('-' + target)
                       and not r['id'].startswith('approach-')]
        require(len(anchors) <= 1, 'Several regions match. Specify the region ID.')
        if not anchors or mode != 'walk':
            return False
    terrain = Support({**scene.world, 'entities': entities})
    height = subject.get('height', scene.spec.get('person_height', 1.7))
    walk = Walkways(terrain, height=height, radius=.23, cell=.14)
    origin = subject.get('position') or (rows and rows[0].get('position'))
    origin = vector(origin) if origin is not None else actor_site(start['camera'], walk)
    require(origin is not None, 'No clear spawn in view. Position a person in Studio.')
    z = terrain.ground(*origin[:2], near=origin[2])
    require(z is not None, 'No floor at the requested start')
    origin[2] = z
    heading = float(subject.get('yaw_deg') if subject.get('entities') else request.get('yaw_deg', 0))
    times = np.arange(proxy['frames']) / proxy['fps']
    duration = float(times[-1])
    seat = subject.get('seat') if rise else None
    if rise:
        require(seat, 'This pose has no calibrated standing transition')
    if rows:
        keys = _samples(rows, duration, origin, heading, walk)
    elif target:
        departure = origin
        if walk.ground(*origin[:2], near=z) is None:
            # The saved feet may be closer to the cushion than the walking clearance.
            # Step straight out along the seat normal before routing around furniture.
            angle = math.radians(heading)
            departure = [origin[0] - .35*math.sin(angle), origin[1] + .35*math.cos(angle), origin[2]]
            step = Walkways(terrain, height=height, radius=.18, cell=walk.cell)
            require(step.clear_line(origin[:2], departure[:2], near=z) and
                    walk.ground(*departure[:2], near=z) is not None, 'No room to step forward')
        if destinations:
            path, yaw, landing = _destination(destinations, walk, departure, mode == 'sit', height)
        else:
            path = walk.route(departure[:2], anchors[0][:2], near=z)
            require(path is not None, 'No supported path to the requested region')
            a, b = path[-2:]
            yaw = math.degrees(math.atan2(a[0]-b[0], b[1]-a[1]))
            landing = None
        if departure is not origin:
            path = [origin[:2], *path]
        seat = landing or seat
        keys = _route(path, yaw, duration, 1.65 if rise else 0., duration-(1.95 if landing else .5),
                      origin, heading, terrain)
    else:
        keys = [dict(t=t, position=origin, yaw=heading) for t in (0., duration)]
    if seat:
        require(duration >= 2., 'Seating needs at least two seconds')
        # Routing unwraps turns. Interpolating 360 to 0 would spin the torso over planted feet.
        seat_yaw = keys[0 if rise else -1]['yaw']
        seat = {**seat, 'yaw': seat_yaw, 'sit_start': duration-1.38, 'sit_end': duration-.18}
    frames = travel(case, dict(id=sid, height=height, keys=keys), times, terrain, seat=seat, rise=rise)
    if mode in ('walk', 'sit', 'rise') and not request.get('fixed_camera'):
        _follow(case['camera'], frames)
    last = frames[-1]
    case.setdefault('actor_end', {})[sid] = dict(
        position=last['root'], yaw_deg=last['yaw'], height=height,
        posture='seated' if last['seated'] else 'standing', seat=seat if last['seated'] else None)
    case.setdefault('introduced_subjects', []).append({'id': sid, 'kind': 'person'})
    return True
