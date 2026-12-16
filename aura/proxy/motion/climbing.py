"""Deterministic two-bone contact animation with scene-calibrated world anchors."""
import math
from pathlib import Path

import numpy as np

from ...core import artifact, require
from ...world.geometry import primitive, rotate

PROFILE = 'contact-step-v2'


def controller_digest():
    return artifact(Path(__file__))['sha256']


def validate(spec, entities=None):
    require(spec.get('profile') == PROFILE, 'Unknown contact animation profile')
    require(set(spec.get('limbs', {})) == {'left_foot', 'right_foot', 'left_hand', 'right_hand'},
            'Contact animation needs all four limb schedules')
    pelvis=spec.get('pelvis',[])
    require(len(pelvis)>=2 and pelvis[0]['phase']==0 and pelvis[-1]['phase']==1
            and all(a['phase']<b['phase'] for a,b in zip(pelvis,pelvis[1:])),
            'Contact animation needs a calibrated pelvis trajectory')
    require(all(np.asarray(k['point']).shape==(3,) and np.isfinite(k['point']).all() for k in pelvis),
            'Invalid pelvis trajectory')
    for keys in spec['limbs'].values():
        require(len(keys) >= 2 and keys[0]['phase'] == 0 and keys[-1]['phase'] == 1,
                'Contact schedules must span the connection')
        require(all(a['phase'] < b['phase'] for a, b in zip(keys, keys[1:])),
                'Contact phases must be strictly ordered')
        for key in keys:
            point = np.asarray(key['point'], float)
            require(point.shape == (3,) and np.isfinite(point).all(), 'Invalid contact anchor')
            require(0 <= key['phase'] <= 1 and isinstance(key.get('planted'), bool), 'Invalid contact phase')
            require(key.get('entity') or not key['planted'], 'Planted contact needs a source entity')
            if entities is not None and key.get('entity'):
                require(key['entity'] in entities, 'Contact anchor source is absent')
        # Equal points form a hold. Moving intervals explicitly release contact.
        for a, b in zip(keys, keys[1:]):
            require(not a['planted'] or np.linalg.norm(np.subtract(a['point'], b['point'])) < 1e-8,
                    'Planted contact cannot move to a new anchor')
    return spec


def validate_anchors(connection, world, distance):
    """A label alone is not contact evidence: bind anchors to actual source surfaces."""
    entities = {e['id']:e for e in world['entities']}
    spec = validate(connection['contact_animation'], entities)
    seen = set()
    for keys in spec['limbs'].values():
        for key in keys:
            if not key.get('entity'): continue
            signature = (key['entity'],tuple(key['point']))
            if signature in seen: continue
            seen.add(signature)
            require(key['entity'] in connection['contact_entities'], 'Animation uses an undeclared support')
            e = entities[key['entity']]
            vertices = rotate(e.get('quaternion',[0,0,0,1]),e['vertices']) + np.asarray(e['position'])
            triangles = vertices[np.asarray(e['indices']).reshape(-1,3)]
            require(distance(key['point'],triangles) <= .06, 'Contact anchor is detached from its source surface')


def _progress(root, path):
    p = np.asarray(path, float); d = np.diff(p, axis=0)
    lengths = np.linalg.norm(d, axis=1)
    require(float(lengths.sum()) > 1e-6, 'Contact animation needs a nonzero connection')
    u = np.clip(((root - p[:-1]) * d).sum(1) / np.maximum(lengths**2, 1e-12), 0, 1)
    nearest = np.argmin(((p[:-1] + u[:, None] * d - root)**2).sum(1))
    return float((np.r_[0., np.cumsum(lengths)][nearest] + u[nearest] * lengths[nearest]) / lengths.sum())


def _target(keys, phase, forward, clearance):
    a, b = next(((a,b) for a,b in zip(keys, keys[1:]) if a['phase'] <= phase < b['phase']),
                (keys[-2], keys[-1]))
    u = float(np.clip((phase-a['phase']) / (b['phase']-a['phase']), 0, 1))
    smooth = u*u*u*(10 + u*(-15 + 6*u))
    point = np.asarray(a['point'])*(1-smooth) + np.asarray(b['point'])*smooth
    moving = np.linalg.norm(np.subtract(b['point'], a['point'])) > 1e-8
    if moving:
        # Clear the surface during swing; exact world anchor is recovered at either end.
        point += (np.array([0.,0.,clearance]) - forward*clearance*.45) * math.sin(math.pi*u)**2
    contact = (a if u < 1-1e-9 else b)
    return point, bool(contact['planted'] and not moving or u >= 1-1e-9 and b['planted']), contact.get('entity')


def apply(additions, tracks, rows, height, connection, *, ik, quat):
    spec = validate(connection['contact_animation'])
    name = additions[0]['parent']; rgba = additions[0]['rgba']
    obsolete = {f'{name}-{side}-{part}' for side in ('left','right') for part in ('leg','arm')}
    additions[:] = [e for e in additions if e['id'] not in obsolete]
    for eid in obsolete: tracks.pop(eid, None)
    segments = {}; errors = []; swing_errors = []; slides = []; last = {}; angles = []; support_counts = []; supported = []
    for row in rows:
        root = np.asarray(row['root']); yaw = math.radians(row['yaw'])
        lateral = np.array([math.cos(yaw),math.sin(yaw),0.])
        forward = np.array([-math.sin(yaw),math.cos(yaw),0.])
        phase = _progress(root, connection['path']); row['contact_phase'] = phase
        targets = {key:_target(keys, phase, forward, height*(.09 if key.endswith('foot') else .045))
                   for key,keys in spec['limbs'].items()}
        # The pelvis follows each supporting leg's extension, rather than following the
        # mean of two feet that have already moved to the same height.
        a,b=next(((a,b) for a,b in zip(spec['pelvis'],spec['pelvis'][1:])
                  if a['phase']<=phase<=b['phase']), (spec['pelvis'][-2],spec['pelvis'][-1]))
        u=float(np.clip((phase-a['phase'])/(b['phase']-a['phase']),0,1))
        pelvis=np.asarray(a['point'])*(1-u)+np.asarray(b['point'])*u
        actual_root=pelvis-rotate(row['body_rotation'],[[0,0,height*.55]])[0]
        correction=actual_root-root
        require(np.linalg.norm(correction)<=float(spec.get('maximum_root_offset_m',.85)),
                'Calibrated pelvis leaves its declared root offset bound')
        row['authored_root'] = root.tolist(); root = root+correction; row['root'] = root.tolist()
        row['weight_transfer_offset_m'] = correction.tolist()
        for part,offset in (('body',[0,0,.63]),('head',[0,0,.93])):
            tracks[name+'-'+part][len(support_counts)]['position'] = (
                root+rotate(row['body_rotation'],[np.asarray(offset)*height])[0]).tolist()
        row['feet'] = {}; row['hands'] = {}; row['articulation'] = PROFILE
        for side, sign in (('left',-1),('right',1)):
            for kind in ('foot','hand'):
                key = side+'_'+kind
                target, planted, entity = targets[key]
                leg = kind == 'foot'; offset = lateral*sign*height*(.075 if leg else .15) + [0,0,height*(.55 if leg else .76)]
                start = root + rotate(row['body_rotation'], [offset])[0]
                length = height*(.27 if leg else .23)
                # Knees bend toward travel; elbows outwards and away from the support.
                pole = forward+lateral*sign*.2 if leg else lateral*sign-forward*.4
                middle, end, angle, error = ik(start,target,length,pole)
                (errors if planted else swing_errors).append(error); angles.append(angle)
                contacts = row['feet'] if leg else row['hands']
                contacts[side] = {'support_candidate':planted, 'planted':planted,
                    'ankle' if leg else 'hand':end.tolist(), 'support_point':target.tolist(), 'entity':entity,
                    'joint_flexion_deg':angle}
                if planted and key in last and last[key][0] and entity == last[key][1]:
                    slides.append(float(np.linalg.norm(end-last[key][2])))
                last[key] = (planted,entity,end)
                for label,a,b in (('thigh' if leg else 'upper-arm',start,middle),
                                  ('shin' if leg else 'forearm',middle,end)):
                    eid=f'{name}-{side}-{label}'
                    segments.setdefault(eid, (length, []))[1].append({'position':((a+b)/2).tolist(),
                        'quaternion':quat(b-a), 'exists':True})
        support_counts.append(sum(c['planted'] for contacts in (row['feet'],row['hands']) for c in contacts.values()))
        supported.append(any(c['planted'] for c in row['feet'].values())
                         and support_counts[-1] >= (2 if phase < spec.get('free_balance_from_phase',.7) else 1))
    for eid,(length,poses) in segments.items():
        entity=primitive('cylinder',eid,poses[0]['position'],[height*.06,height*.06,length],rgba,
                         scope='declared_completion')
        entity.update(parent=name,motion_subject=name)
        additions.append(entity); tracks[eid]=poses
    reach=max(errors,default=0.); slip=max(slides,default=0.); extension_checks=[]
    for span in spec.get('support_phases',[]):
        if span.get('kind')!='ascent':continue
        samples=[r for r in rows if span['start']<=r['contact_phase']<span['end']]
        side=span['foot'];other='right' if side=='left' else 'left'
        values=[r['feet'][side]['joint_flexion_deg'] for r in samples]
        extension_checks.append({'foot':side,'start':span['start'],'end':span['end'],
            'minimum_flexion_deg':min(values,default=180.),'maximum_flexion_deg':max(values,default=0.),
            'pass':bool(samples) and min(values)<=30 and max(values)>=45
                   and all(r['feet'][side]['planted'] for r in samples)
                   and any(not r['feet'][other]['planted'] for r in samples)})
    result = [{'name':name+':contact_reach','status':'PASS' if reach <= .025 else 'FAIL','maximum_error_m':reach},
            {'name':name+':swing_reach_adjustment','status':'PASS' if max(swing_errors,default=0.) <= height*.15 else 'FAIL',
             'maximum_adjustment_m':max(swing_errors,default=0.),'scope':'Unplanted swing targets may adjust to the limb reach; planted anchors remain fixed.'},
            {'name':name+':planted_contact_slide','status':'PASS' if slip <= .01 else 'FAIL','maximum_slide_m':slip},
            {'name':name+':supported_transfer','status':'PASS' if all(supported) else 'FAIL',
             'minimum_contact_count':min(support_counts)},
            {'name':name+':contact_joint_flexion','status':'PASS' if max(angles,default=0.) >= 15 else 'FAIL',
             'maximum_flexion_deg':max(angles,default=0.)}]
    if extension_checks:
        result.append({'name':name+':alternating_support_extension',
                       'status':'PASS' if all(c['pass'] for c in extension_checks) else 'FAIL',
                       'phases':extension_checks})
    return result
