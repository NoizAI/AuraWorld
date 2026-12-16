"""Scene-owned persistent actors; capability declarations are not motion evidence."""
from __future__ import annotations

import math
from pathlib import Path

from ..core import read, require

SCHEMA = 'worldharness-npcs-v1'


def _point(p):
    return isinstance(p, list) and len(p) == 3 and all(type(v) in (int, float) and math.isfinite(v) for v in p)


def validate(value, world):
    require(value.get('schema') == SCHEMA, 'Unknown NPC asset schema')
    require(value.get('tick_hz', 120) == 120, 'NPC simulation uses fixed 120 Hz ticks')
    actors = value.get('actors')
    require(isinstance(actors, list), 'NPC actors must be a list')
    entities = {e['id']: e for e in world['entities']}
    ids, used = set(), set()
    for a in actors:
        name = a.get('id')
        require(isinstance(name, str) and name and name not in ids, 'Duplicate or missing NPC id')
        ids.add(name)
        members = a.get('entities', [])
        require(members and len(set(members)) == len(members) and set(members) <= entities.keys(), 'NPC members must exist')
        require(not used.intersection(members), 'NPC ownership overlaps')
        used.update(members)
        require(_point(a.get('pivot')), 'NPC needs a finite rest pivot')
        require(type(a.get('dynamic')) is bool, 'NPC dynamic choice must be explicit')
        channels=a.get('gait_channels',[])
        require(isinstance(channels,list) and all(isinstance(c,dict) for c in channels),
                'NPC gait_channels must be a list of joint channels')
        if not a['dynamic']:
            require(not channels,'Gait channels require an articulated dynamic NPC')
            require(a.get('static_reason'), 'A static NPC needs an explicit reason')
            continue
        path = a.get('path', [])
        require(len(path) >= 2 and all(_point(p) for p in path), 'Dynamic NPC needs a supported path')
        require(math.dist(path[0], a['pivot']) < .001, 'NPC path must start at its GT rest pivot')
        require(all(math.dist(p, q) > .05 for p, q in zip(path, path[1:])), 'NPC path contains zero segments')
        area = a.get('area', [])
        require(len(area) >= 3 and all(isinstance(p, list) and len(p) == 2 and all(type(v) in (int,float) and math.isfinite(v) for v in p) for p in area), 'NPC needs an XY activity polygon')
        mode=a.get('motion_mode','articulated')
        require(mode in ('articulated','root'),'Unknown NPC motion representation')
        for key in ('speed_m_s', 'acceleration_m_s2', 'turn_deg_s', 'radius_m', 'height_m') + (('stride_m',) if mode=='articulated' else ()):
            require(type(a.get(key)) in (int,float) and math.isfinite(a[key]) and a[key] > 0, f'Invalid NPC {key}')
        require(a['speed_m_s'] <= 6 and a['turn_deg_s'] <= 360, 'NPC motion exceeds supported limits')
        dwell = a.get('dwell_s', [.6, 1.4])
        require(len(dwell) == 2 and all(type(v) in (int,float) and math.isfinite(v) for v in dwell) and 0 <= dwell[0] <= dwell[1] <= 30, 'Invalid NPC dwell interval')
        limbs = a.get('limbs', [])
        require(mode=='root' or len(limbs) >= 2, 'Articulated walking NPC needs articulated limbs')
        require(mode!='root' or not limbs, 'Root motion must not declare active limb chains')
        bound = set()
        for limb in limbs:
            require(all(_point(limb.get(k)) for k in ('hip', 'knee', 'ankle')), 'Limb needs rest hip/knee/ankle')
            for key in ('upper', 'lower', 'foot'):
                group = limb.get(key, [])
                require(group and set(group) <= set(members) and not bound.intersection(group), 'Limb parts overlap or are outside NPC')
                bound.update(group)
            require(0 <= limb.get('phase', -1) < 1, 'Limb phase must be in [0,1)')
            require(math.dist(limb['hip'], limb['knee']) > .02 and math.dist(limb['knee'], limb['ankle']) > .02, 'Limb bones are too short')
        head = a.get('attention')
        if head:
            require(head.get('entities') and set(head['entities']) <= set(members) and not bound.intersection(head['entities']), 'Invalid attention assembly')
            require(_point(head.get('pivot')) and _point(head.get('axis')) and math.dist(head['axis'], [0,0,0]) > .1, 'Invalid attention joint')
            require(0 < head.get('degrees', 0) <= 30, 'Invalid attention angle')
            bound.update(head['entities'])
        require(not channels or mode=='articulated','Gait channels require an articulated dynamic NPC')
        for channel in channels:
            group=channel.get('entities')
            require(isinstance(group,list) and group and all(isinstance(e,str) and e for e in group)
                    and len(set(group))==len(group) and set(group)<=set(members) and not bound.intersection(group),
                    'Gait channel members overlap or are outside NPC')
            bound.update(group)
            require(_point(channel.get('pivot')) and _point(channel.get('axis'))
                    and math.dist(channel['axis'],[0,0,0])>1e-6,'Invalid gait channel joint')
            angle=channel.get('amplitude_deg');phase=channel.get('phase')
            require(type(angle) in (int,float) and math.isfinite(angle) and 0<angle<=45,
                    'Invalid gait channel amplitude')
            require(type(phase) in (int,float) and math.isfinite(phase) and 0<=phase<1,
                    'Gait channel phase must be in [0,1)')
    return value


def load(root: Path, spec, world):
    name = spec.get('npcs')
    if name is None:
        return None
    require(isinstance(name, str) and not Path(name).is_absolute() and '..' not in Path(name).parts, 'Invalid NPC asset path')
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(), 'Missing NPC asset')
    return validate(read(path), world)
