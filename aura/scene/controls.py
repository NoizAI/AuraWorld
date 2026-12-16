"""Explicit scene control capabilities, authored with the world and frozen with it."""
from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

from ..core import read, require

SCHEMA = 'worldharness-scene-controls-v1'


def validate(value: dict, world: dict) -> dict:
    require(isinstance(value, dict) and value.get('schema') == SCHEMA, 'Invalid scene controls schema')
    require(value.get('policy') == 'explicit', 'Scene controls need an explicit policy')
    known = {e['id']: e for e in world['entities']}
    parts = value.get('movable_parts', [])
    require(isinstance(parts, list) and len(parts) == len(set(parts)) and set(parts) <= known.keys(),
            'Declared movable parts must be unique existing entities')
    operations = value.get('operations')
    require(isinstance(operations, list), 'Scene controls need an operations list')
    limit = value.get('max_active_operations', 1)
    require(type(limit) is int and limit >= 1, 'Control concurrency must be a positive integer')
    ids, used_joints, owned, state_entities = set(), set(), set(), set()
    for op in operations:
        require(isinstance(op, dict) and isinstance(op.get('id'), str) and op['id'] and op['id'] not in ids,
                'Control operation ids must be unique')
        ids.add(op['id'])
        name = op.get('joint')
        require(name in world.get('joints', {}), 'Control operation needs an existing joint')
        require(name not in used_joints, 'Each controlled joint needs one operation')
        used_joints.add(name)
        joint = world['joints'][name]
        members = op.get('members', [])
        require(members and len(members) == len(set(members)) and set(members) == set(joint['members']),
                'Control operation must include the complete joint assembly')
        require(not owned.intersection(members), 'Control assemblies must not share members')
        owned.update(members)
        require(all(known[e].get('motion') == name for e in members), 'Control members must use their joint')
        require(op.get('limits') == joint['limits'], 'Control limits must match the actual joint')
        require(isinstance(op.get('description'), str) and op['description'].strip(), 'Control needs a description')
        for key in ('approach', 'contact'):
            xyz = op.get(key)
            require(isinstance(xyz, list) and len(xyz) == 3 and all(isinstance(x, (float, int)) and math.isfinite(x) for x in xyz),
                    'Control approach and contact need finite XYZ points')
        for state in op.get('visibility_states', []):
            eid=state.get('entity');threshold=state.get('threshold')
            require(eid in known and eid not in state_entities and known[eid].get('motion')=='asset'
                    and not known[eid].get('collision',True),
                    'Control visibility needs a unique, initially hidden noncolliding asset')
            require(isinstance(threshold,(int,float)) and math.isfinite(threshold)
                    and 0<threshold<=max(abs(v) for v in joint['limits']),
                    'Control visibility threshold must lie within the operation range')
            state_entities.add(eid)
    require(not owned.intersection(parts), 'Joint members cannot also be free movable parts')
    require(used_joints == set(world.get('joints', {})), 'Every world joint needs a control operation')
    reason = value.get('none_reason')
    require(operations or parts or (isinstance(reason, str) and reason.strip()),
            'An empty control inventory needs an explicit reason')
    return deepcopy(value)


def workspace(root: Path, world: dict, *, required=False) -> dict | None:
    path = Path(root) / 'controls.json'
    require(path.is_file() or not required, 'controls.json is required: inventory controllable assemblies or explain none')
    return validate(read(path), world) if path.is_file() else None


def declared(scene) -> dict | None:
    value = scene.semantics.get('controls')
    return validate(value, scene.world) if value is not None else None


def motion_conflicts(case: dict, inventory: dict | None) -> list[str]:
    """Require restoration between independently verified assemblies unless concurrency is declared."""
    if inventory is None:
        return []
    from ..world.geometry import interpolate
    limit = inventory.get('max_active_operations', 1)
    tracks = {op['joint']: case.get('joints', {}).get(op['joint']) for op in inventory['operations']}
    tracks = {key: value for key, value in tracks.items() if value}
    knots = sorted({0., 1., *[float(row[0]) for rows in tracks.values() for row in rows]})
    times = sorted(set(knots + [(a + b) / 2 for a, b in zip(knots, knots[1:])]))
    for t in times:
        active = [name for name, track in tracks.items() if abs(float(interpolate(track, t))) > 1e-6]
        if len(active) > limit:
            return [f'Control concurrency exceeds {limit}: restore an assembly before operating another ({active})']
    return []
