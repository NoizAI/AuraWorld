"""Bounded pre-cut releases using the shared rigid-body compiler, not stress simulation."""
from copy import deepcopy
import math
import numpy as np
from scipy.spatial import ConvexHull
from ..core import digest, require
from ..world.geometry import rotate
from ..world.partitions import component, split, closed_volume, volume_centroid, partition_cells
from .motion import compile_motion


def _secondary(body, config, density, receivers):
    pieces = []
    for n, (points, faces) in enumerate(partition_cells(body['vertices'], body['indices'], config['planes'])):
        volume, centre = volume_centroid(points)
        pieces.append({'id': body['id'] + f'/fragment-{n:02d}', 'shape': 'convex',
            'vertices': (points-centre).tolist(), 'indices': faces, 'position': centre.tolist(),
            'size': np.ptp(points, axis=0).tolist(), 'mass': density*volume,
            'rgba': body['rgba'], 'friction': config.get('friction', .6),
            'restitution': config.get('restitution', .08),
            **({'damping': body['damping']} if 'damping' in body else {})})
    mass = sum(p['mass'] for p in pieces)
    centre = np.average([p['position'] for p in pieces], axis=0, weights=[p['mass'] for p in pieces])
    require(abs(mass-body['mass']) < max(1e-7, mass*1e-8) and np.linalg.norm(centre)<1e-8,
            'Secondary cells must conserve parent volume, mass and centroid')
    body['fracture'] = {'contact_entities': receivers, 'fragments': pieces,
        'min_impact_energy_j': config['min_impact_energy_j'],
        'dispersion_energy_fraction': config.get('dispersion_energy_fraction', 0)}
    body['expect'].extend(['impact', 'fracture'])
    return {'parent': body['id'], 'model': 'authored_exact_convex_partition',
        'parent_volume_m3': body['mass']/density, 'children_volume_m3': mass/density,
        'volume_error_m3': (mass-body['mass'])/density, 'mass_error_kg': mass-body['mass'],
        'centroid_error_m': float(np.linalg.norm(centre)), 'planes': config['planes'],
        'children': [{'entity': p['id'], 'mass_kg': p['mass'], 'volume_m3': p['mass']/density,
                      'local_centroid': p['position']} for p in pieces]}


def lineage_positions(case, root, lineage):
    """Follow only this source lineage, weighted by actual surviving mass."""
    poses = case['entity_tracks'][root]['poses']
    children = lineage.get(root, [])
    return [p['position'] if p['exists'] or not children else np.average(
        [case['entity_tracks'][child['entity']]['poses'][n]['position'] for child in children
         if case['entity_tracks'][child['entity']]['poses'][n]['exists']], axis=0,
        weights=[child['mass_kg'] for child in children
                 if case['entity_tracks'][child['entity']]['poses'][n]['exists']]).tolist()
        if any(case['entity_tracks'][child['entity']]['poses'][n]['exists'] for child in children)
        else p['position'] for n, p in enumerate(poses)]


def compile_release(c, case, row):
    from .scene_events import _track, _pose, _check
    schedule_frames = round(row['timeline']['schedule_duration_s']*c.fps) if row.get('timeline') else c.frames
    stages = {s['id']: math.ceil(s['fraction']*(schedule_frames-1)) for s in row['stages']}
    first = min(stages.values())
    bodies, retained, links, accounting = [], [], [], []
    secondary = row.get('secondary_fracture'); partitions = []
    selected = {e: set() for e in row['sources']}
    for entry in row['components']:
        eid = entry['source']; source = c.entities[eid]
        selected[eid].update(entry['triangles'])
        vertices, indices, original_volume = component(source, entry['triangles'])
        parts = (partition_cells(vertices, indices, entry['partition_planes']) if 'partition_planes' in entry
                 else split(vertices, indices, entry.get('cuts_local_z', []), entry.get('cut_normal')))
        volumes = []
        for (points, faces), stage in zip(parts, entry['stages']):
            amount = float(ConvexHull(points).volume); volumes.append(amount)
            centre = points.mean(0); q = source.get('quaternion', [0,0,0,1])
            if secondary:
                amount, centre = volume_centroid(points)
            name = f"{row['id']}/{'retained' if stage is None else 'piece'}-{len(retained) if stage is None else len(bodies):02d}"
            entity = {**deepcopy(source), 'id': name, 'vertices': (points-centre).tolist(),
                      'indices': faces, 'position': (np.asarray(source['position'])+rotate(q, centre)).tolist(),
                      'quaternion': q, 'source_entity': eid, 'scene_event': row['id']}
            if stage is None:
                entity['role'] = 'environment_fixture'; entity['collision_proxy']={'shape':'convex'}; retained.append(entity)
            else:
                bodies.append({'id': name, 'shape': 'convex', 'vertices': entity['vertices'], 'indices': faces,
                    'position': entity['position'], 'quaternion': q, 'size': np.ptp(points, axis=0).tolist(),
                    'rgba': source['rgba'], 'mass': amount*row['density_kg_m3'],
                    'friction': entry.get('friction',row.get('friction', .6)), 'restitution': .08,
                    'linear_velocity': row['velocity'], 'angular_velocity': row['angular_velocity'],
                    'release_frame': stages[stage]-first, 'expect': ['motion']})
                bodies[-1].update(deepcopy(row.get('body_dynamics', {})))
                if secondary and len(bodies)-1 in secondary['piece_indices']:
                    partitions.append(_secondary(bodies[-1], secondary, row['density_kg_m3'], row['contact_entities']))
                links.append({'entity': name, 'source': eid, 'source_sha256': digest(source),
                    'source_triangle_indices': entry['triangles'], 'cuts_local_z': entry.get('cuts_local_z', []), 'cut_normal':entry.get('cut_normal',[0,0,1]),
                    'stage': stage, 'release_frame': stages[stage], 'release_time': stages[stage]/c.fps,
                    **({'partition_planes': entry['partition_planes']} if 'partition_planes' in entry else {}),
                    'volume_m3': amount, 'mass_kg': amount*row['density_kg_m3'],
                    'initial_pose': {'position': entity['position'], 'quaternion': q}})
        require(abs(sum(volumes)-original_volume) <= max(1e-7, original_volume*1e-5),
                'Pre-cut source volume not conserved')
        accounting.append({'source': eid, 'triangles': entry['triangles'], 'source_component_volume_m3': original_volume,
            'retained_volume_m3': sum(v for v,s in zip(volumes, entry['stages']) if s is None),
            'released_volume_m3': sum(v for v,s in zip(volumes, entry['stages']) if s is not None),
            'error_m3': sum(volumes)-original_volume})
    for eid in row['sources']:
        source = c.entities[eid]; triangles = np.asarray(source['indices']).reshape(-1,3)
        unused = [i for i in range(len(triangles)) if i not in selected[eid]]
        if unused:
            entity = {**deepcopy(source), 'id': f"{row['id']}/retained-{len(retained):02d}",
                      'indices': triangles[unused].flatten().tolist(), 'source_entity': eid,
                      'scene_event': row['id'], 'role': 'environment_fixture'}
            retained.append(entity)
            accounting.append({'source': eid, 'unchanged_triangle_indices': unused,
                               'unchanged_geometry_sha256': digest({'vertices':source['vertices'],'indices':entity['indices']})})
        source_volume=closed_volume(source)
        untouched_volume=closed_volume(source,unused)
        selected_rows=[r for r in accounting if r['source']==eid and 'source_component_volume_m3' in r]
        fixed=untouched_volume+sum(r['retained_volume_m3'] for r in selected_rows)
        released=sum(r['released_volume_m3'] for r in selected_rows)
        require(abs(fixed+released-source_volume)<=max(1e-7,source_volume*1e-5), 'Full source volume is not conserved')
        accounting.append({'source':eid,'full_source_volume_m3':source_volume,
                           'fixed_remainder_volume_m3':fixed,'released_volume_m3':released,
                           'relative_tolerance':1e-5,'error_m3':fixed+released-source_volume})
        _track(c, case, eid, [_pose(source, exists=n < first) for n in range(c.frames)])
    for entity in retained:
        case['additions'].append(entity)
        _track(c, case, entity['id'], [_pose(entity, exists=n >= first) for n in range(c.frames)])
    # Bounds are swept bounds; collision selection includes every intersecting source entity.
    local = c.local_world([row['bounds'][0], row['bounds'][1]], margin=2,
                          required_entities=set(row['contact_entities']))
    local = {**local, 'entities': [e for e in local['entities'] if e['id'] not in row['sources']]+retained}
    result = compile_motion(local, {}, {'schema':'worldharness-motion-spec-v1', 'units':'m',
        'seed': row['seed'], 'substeps':row.get('substeps', 8), 'gravity':[0,0,-9.81], 'bodies':bodies},
        frames=c.frames-first, fps=c.fps)
    compiled = result['case']
    lineage = {p['parent']: p['children'] for p in partitions}
    owners = {l['entity']: l for l in links}
    owners.update({child['entity']: owners[parent] for parent, children in lineage.items() for child in children})
    for entity in compiled['additions']:
        entity.update(source_entity=owners[entity['id']]['source'],
                      scene_event=row['id'], collision_proxy={'shape':'convex'})
    case['additions'].extend(compiled['additions'])
    for name, track in compiled['entity_tracks'].items():
        initial = {**deepcopy(track['poses'][0]), 'exists': False}
        _track(c, case, name, [deepcopy(initial) for _ in range(first)]+track['poses'])
    case['motion_subjects'].extend(compiled['motion_subjects'])
    case['motion_subjects'].append({'id':row['id'], 'group':row['id'], 'kind':'source_release'})
    for stage, frame in stages.items():
        case['action_events'].append({'kind':'fracture', 'subject':row['id'], 'time':frame/c.fps,
            'frame':frame, 'stage':stage, 'trigger':'authored_pre_cut_seam_release',
            'sources':row['sources'], 'fragments':[l['entity'] for l in links if l['stage']==stage],
            'gravity':[0,0,-9.81], 'source_linkage':[l for l in links if l['stage']==stage], 'dispersion_energy_j':0})
    step_offset = first*result['motion']['solver']['effective_substeps']
    events = [{**e, 'time':e['time']+first/c.fps,
               **({'physical_time':e['physical_time']+first/c.fps} if 'physical_time' in e else {}),
               **({key:e[key]+step_offset for key in ('substep', 'parent_disappears_step', 'children_appear_step')
                   if key in e} if secondary else {}),
               **({'frame':e['frame']+first} if 'frame' in e else {})} for e in compiled['action_events']]
    case['action_events'].extend(events)
    contacts = []
    for e in events:
        if (e['kind']=='contact' and e['other'] in row['contact_entities'] and e['normal_force']>0
                and e['normal'][2]>.5 and e['velocity_before'][2]<-.5):
            link = owners[e['subject']]
            if e['frame'] > link['release_frame']+2:
                contacts.append({**e, 'source':link['source'], 'stage':link['stage'],
                    'drop_to_contact_m':link['initial_pose']['position'][2]-e['point_on_other'][2]})
    # A contact alone may be a brief touch followed by continued falling. The opt-in
    # requirement measures centre displacement at a sampled solver pose, distinct
    # from the initial-centre-to-contact-surface distance recorded above.
    requirement = row.get('landing_requirement')
    landings = []
    for link in links:
        name = link['entity']; velocities = result['motion']['velocities'][name]
        members = [child['entity'] for child in lineage.get(name, [])
                   if case['entity_tracks'][child['entity']]['poses'][-1]['exists']] or [name]
        settled = 0
        for n in range(len(velocities)-1, -1, -1):
            if not all(compiled['entity_tracks'][member]['poses'][n]['exists'] and
                    np.linalg.norm(result['motion']['velocities'][member][n]['linear']) < .03 and
                    np.linalg.norm(result['motion']['velocities'][member][n]['angular']) < .03 and
                    any(e['kind']=='contact' and e['subject']==member and e['other'] in row['contact_entities']
                        and e['normal'][2]>.5 and e['normal_force']>0 for e in events)
                    for member in members):
                break
            settled += 1
        for contact in contacts:
            if contact['subject'] != name or contact['normal'][2] < .9:
                continue
            if np.dot(contact['velocity_before'], contact['normal']) >= -.5:
                continue
            frame = contact['frame']; poses = case['entity_tracks'][name]['poses']
            drop = link['initial_pose']['position'][2] - poses[frame]['position'][2]
            post = c.frames - 1 - frame
            tail = min(settled, post)
            measured = {'entity': name, 'source': link['source'], 'volume_m3': link['volume_m3'],
                'contact': contact, 'measured_drop_m': drop, 'measurement_frame': frame,
                'drop_measurement': 'initial centre minus sampled centre at contact frame',
                'post_contact_frames': post, 'settled_frames': tail,
                'settled_from_frame': c.frames-tail if tail else None,
                'settled_thresholds': {'linear_m_s': .03, 'angular_rad_s': .03},
                'final_position': poses[-1]['position'], 'final_velocity': velocities[-1]}
            if name in lineage:
                measured.update(final_position=lineage_positions(case, name, lineage)[-1],
                    final_velocity=None, final_members=members,
                    final_state={member: {'pose': case['entity_tracks'][member]['poses'][-1],
                        'velocity': result['motion']['velocities'][member][-1]} for member in members},
                    settled_basis='all surviving descendants, existence and actual receiver contact')
            if requirement and (drop < requirement['min_drop_m'] or
                    link['volume_m3'] < requirement['min_volume_m3'] or
                    post < requirement['post_contact_frames'] or tail < requirement['settled_frames']):
                continue
            landings.append(measured)
            break  # Count distinct pieces, never repeated bounce contacts.
    positions = [np.mean([case['entity_tracks'][b['id']]['poses'][n]['position'] for b in bodies],axis=0).tolist()
                 for n in range(c.frames)]
    checks = result['motion']['checks']['checks']
    for parent, children in lineage.items():
        conserved = all(
            (int(compiled['entity_tracks'][parent]['poses'][n]['exists']) +
             sum(int(compiled['entity_tracks'][child['entity']]['poses'][n]['exists']) for child in children)/len(children)) == 1
            for n in range(c.frames-first))
        checks.append(_check(parent+':secondary_lineage_conservation', conserved,
            members=[child['entity'] for child in children],
            basis='parent exists XOR every declared child exists at each solver sample'))
    checks.append(_check(row['id']+':named_support_contact', bool(contacts), count=len(contacts)))
    if requirement:
        checks.append(_check(row['id']+':completed_landings', len(landings) >= requirement['min_pieces'],
                             count=len(landings), requirement=requirement))
    return positions, checks, {'release_frame':first, 'release_time':first/c.fps, 'stages':stages,
        'linkage':links, 'volume_accounting':accounting, 'contacts':contacts, 'landings':landings, 'gravity':[0,0,-9.81],
        'solver':result['motion'], 'local_entity_count':len(local['entities']),
        'model':'precut convex components; authored staggered support failure, shared real gravity and contacts',
        'secondary_fragmentation':bool(secondary),
        **({'lineage':lineage, 'secondary_partitions':partitions,
            'fractures':[e for e in events if e['kind']=='fracture'],
            'body_dynamics':row.get('body_dynamics', {})} if secondary else {})}
