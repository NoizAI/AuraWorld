"""Data-only, opt-in event assets. No executable scene hooks or implicit activation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..core import read, require
from ..contracts.scene_events import PRISM_FACES
from ..world.geometry import rotate, validate_world

SCHEMA = 'worldharness-scene-events-v1'
CAPABILITIES = {'supported_hops', 'anchored_sway', 'source_release', 'native_action', 'joint_response'}


def local_asset(root, name):
    require(isinstance(name, str) and not Path(name).is_absolute(), 'Asset path must be relative')
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(), 'Asset must stay inside the scene')
    return path


def vector(value, count=3):
    arr = np.asarray(value, float)
    require(arr.shape == (count,) and np.isfinite(arr).all(), 'Expected finite event vector')
    return arr


def scalar(value, low, high):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and low <= value <= high, 'Event parameter outside bounds')


def load(root, spec, world):
    if not spec.get('events'):
        return None
    data = read(local_asset(root, spec['events']))
    validate(data, world)
    if any(r['type']=='native_action' for r in data['events']):
        require(spec.get('npcs'), 'Native actions require a native asset')
        actors = {a['id']:a for a in read(local_asset(root,spec['npcs']))['actors']}
        for row in data['events']:
            if row['type']!='native_action':continue
            actor=actors.get(row['actor'],{})
            require(actor.get('motion_mode')=='root' and not actor.get('limbs')
                    and set(row['sources'])==set(actor.get('entities',[])),
                    'Native event must bind the exact original rigid assembly')
    return data


def validate(data, world):
    require(data.get('schema') == SCHEMA, 'Unknown scene event schema')
    require(set(data.get('capabilities', [])) <= CAPABILITIES, 'Unknown event capability')
    rows = data.get('events', [])
    require(isinstance(rows, list) and 1 <= len(rows) <= 32, 'Event budget exceeded')
    entities = {e['id']: e for e in world['entities']}
    names = set()
    for row in rows:
        name = row.get('id')
        require(isinstance(name, str) and name and name not in names and name not in entities,
                'Event IDs must be unique')
        names.add(name)
        kind = row.get('type')
        require(kind in CAPABILITIES and kind in data['capabilities'], 'Undeclared event capability')
        if 'introduced_subjects' in row:
            from ..contracts.content import SUBJECTS
            from ..contracts import validate_json
            validate_json(row['introduced_subjects'], SUBJECTS)
        require(row.get('description') and row.get('video_prompt'), 'Event needs descriptions')
        if 'min_duration_s' in row:
            scalar(row['min_duration_s'], .1, 600)
        if 'timeline' in row:
            clock = row['timeline']
            require(kind == 'source_release' and row.get('components'),
                    'Event timelines currently require staged source releases')
            require(isinstance(clock, dict) and set(clock) == {'duration_s', 'schedule_duration_s', 'start_range_s'},
                    'Invalid event timeline fields')
            scalar(clock['duration_s'], .1, 600)
            scalar(clock['schedule_duration_s'], .1, clock['duration_s'])
            lo, hi = vector(clock['start_range_s'], 2)
            require(0 <= lo <= hi < clock['duration_s'], 'Invalid timeline start range')
        sources = row.get('sources', [])
        require(isinstance(sources, list) and 1 <= len(sources) <= 64
                and len(sources) == len(set(sources)) and set(sources) <= entities.keys(),
                'Event must bind exact existing source IDs')
        if kind=='joint_response':
            virtual=isinstance(row.get('joint'),dict)
            joint=row['joint'] if virtual else world.get('joints',{}).get(row.get('joint'),{})
            if virtual:
                require(set(joint)=={'kind','axis','pivot','limits'} and joint['kind']=='revolute' and
                        all(entities[e].get('motion','fixed')=='fixed' for e in sources),
                        'A local response constraint may only own fixed sources')
                limits=vector(joint['limits'],2)
                require(-180<=limits[0]<0<limits[1]<=180,'Response limits must include recovery around rest')
            else:
                require(joint.get('kind','revolute')=='revolute' and set(joint.get('members',[]))==set(sources)
                        and all(entities[e].get('motion')==row.get('joint') for e in sources),
                        'Response must own one complete existing revolute assembly')
            require(abs(np.linalg.norm(vector(joint['axis']))-1)<1e-6,'Response axis must be normalized')
        else:
            require(all(entities[e].get('motion', 'fixed') == 'fixed' for e in sources),
                    'Event cannot own an already controlled entity')
        bounds = np.asarray(row.get('bounds'), float)
        # Long vertical releases keep the same bounded horizontal collision sweep.
        vertical_limit = 200 if row.get('components') and row.get('landing_requirement') else 100
        require(bounds.shape == (2, 3) and np.isfinite(bounds).all() and (bounds[1] > bounds[0]).all()
                and (bounds[1, :2] - bounds[0, :2]).max() <= 100
                and bounds[1, 2] - bounds[0, 2] <= vertical_limit, 'Invalid event locality bounds')
        for eid in sources:
            if row.get('components'):
                continue  # Only selected closed components change; the complement is byte-exact geometry.
            e = entities[eid]
            pts = rotate(e.get('quaternion', [0, 0, 0, 1]), e['vertices']) + e['position']
            require((pts >= bounds[0] - 1e-5).all() and (pts <= bounds[1] + 1e-5).all(),
                    'Source outside event bounds')
        inspection = row.get('inspection')
        if inspection:
            require(kind == 'source_release', 'Inspection requires source release authorization')
            required = {'horizontal_fov_deg', 'establish_fraction', 'focus_fraction', 'person_policy'}
            require(required <= set(inspection) <= required | {'tracking_entity'},
                    'Unknown inspection field')
            lo, hi = vector(inspection['horizontal_fov_deg'], 2)
            tracking = inspection.get('tracking_entity')
            require((8 if tracking else 15) <= lo <= hi <= 70, 'Invalid event inspection FOV')
            if tracking is not None:
                require(isinstance(tracking, str) and tracking in row.get('output_entities', [])
                        and tracking.startswith(name + '/piece-'), 'Inspection must track a declared released piece')
            scalar(inspection['establish_fraction'], .05 if tracking else .2, .35)
            scalar(inspection['focus_fraction'], .1 if tracking else .4, .6)
            require(inspection['establish_fraction'] < inspection['focus_fraction'], 'Inspection phases must increase')
            require(inspection['person_policy'] == 'establish_then_event', 'Unknown inspection person policy')
        if kind=='joint_response':
            from ..world.response import validate as validate_response
            require(row['content']=='physics','Joint response is a physics event')
            require('geometry' not in row,'Joint response must use its existing assembly')
            validate_response(row.get('response'))
            pivot=vector(joint['pivot'])
            points=np.concatenate([rotate(entities[e].get('quaternion',[0,0,0,1]),entities[e]['vertices'])
                                   +entities[e]['position'] for e in sources])
            for key in ('center_of_mass_relative_m','force_point_relative_m'):
                point=pivot+vector(row['response'][key])
                require((point>=points.min(0)-.02).all() and (point<=points.max(0)+.02).all(),
                        'Response application point lies outside its assembly: '+key)
            require((pivot>=points.min(0)-.02).all() and (pivot<=points.max(0)+.02).all(),
                    'Response pivot lies outside its source attachment region')
        elif kind == 'native_action':
            require(row['content'] == 'scene_control', 'Native action content mismatch')
            require(row['profile'] in ('approach', 'forward_bound'), 'Unknown native profile')
            require(isinstance(row['actor'], str) and row['actor'], 'Native actor required')
            require('geometry' not in row, 'Native action must reuse the original assembly')
            scalar(row['start_fraction'], .1, .4)
            scalar(row['duration_s'], .1, 5)
            scalar(row['speed_m_s'], .7 if row['profile']=='approach' else 2, 1.2 if row['profile']=='approach' else 3)
            scalar(row.get('hop_height_m', 0), 0 if row['profile']=='approach' else .3, 0 if row['profile']=='approach' else .6)
            vector(row['direction_xy'], 2)
            require(abs(np.linalg.norm(row['direction_xy'])-1)<1e-6, 'Action direction must be normalized')
            require(len(row['start_window_s'])==2 and 0 <= row['start_window_s'][0] <= row['start_window_s'][1] <= 300,
                    'Invalid native start window')
            scalar(row['turn_s'], .1, 3)
            vector(row['target_point'])
            scalar(row['clearance_m'], .05, 2)
            require(set(row.get('clearance_entities', [])) <= entities.keys(), 'Unknown clearance source')
        elif kind == 'supported_hops':
            require(row['content'] in ('animal_nature', 'physics'), 'Incompatible event content')
            path = np.asarray(row.get('path'), float)
            require(path.ndim == 2 and path.shape[1] == 2 and 2 <= len(path) <= 16
                    and np.isfinite(path).all() and (path >= bounds[0, :2]).all()
                    and (path <= bounds[1, :2]).all(), 'Invalid supported event path')
            scalar(row['speed_m_s'], 1.5, 2.5)
            scalar(row['hop_height_m'], .015, .15)
            scalar(row['hop_period_s'], .25, .8)
            scalar(row['start_fraction'], .1, .35)
            scalar(row['bend_degrees'], 1, 30)
            vector(row['pivot'])
            geometry = row['geometry']
            require(2 <= len(geometry) <= 32, 'Event geometry budget exceeded')
            validate_world({'schema': 'worldharness-world-v1', 'entities': geometry, 'joints': {}})
            require(not {e['id'] for e in geometry} & entities.keys(), 'Event geometry ID collision')
            pts = np.concatenate([rotate(e.get('quaternion', [0, 0, 0, 1]), e['vertices'])
                                  + e['position'] for e in geometry])
            require(np.abs(pts).max() <= 2 and abs(pts[:, 2].min()) < 1e-5,
                    'Event actor must be local, bounded and supported at zero')
            require(all(not entities[e].get('collision', True) for e in sources),
                    'Flexible contact sources must already be non-solid')
        elif kind == 'anchored_sway':
            require(row['content'] == 'scene_control', 'Incompatible event content')
            vector(row['pivot'])
            require(abs(np.linalg.norm(vector(row['axis'])) - 1) < 1e-6, 'Axis must be normalized')
            scalar(row['amplitude_degrees'], .1, 3)
            scalar(row['period_s'], 2, 10)
        elif row.get('components'):
            validate_staged(row, entities, bounds)
        else:
            require(row['content'] == 'physics', 'Incompatible event content')
            scalar(row['release_fraction'], 2 / 3, .8)
            require(1 <= len(sources) <= 4, 'Release source budget exceeded')
            require(set(row['partitions']) == set(sources), 'Every release source needs a partition')
            require(np.linalg.norm(vector(row['velocity'])) <= 1, 'Release impulse too large')
            require(np.linalg.norm(vector(row['angular_velocity'])) <= 1, 'Release spin too large')
            scalar(row['density_kg_m3'], 100, 4000)
            if 'cut_local_z' in row:
                scalar(row['cut_local_z'], -50, 50)
            scalar(row.get('friction', .6), 0, 2)
            for eid, parts in row['partitions'].items():
                e = entities[eid]
                require(2 <= len(parts) <= 16, 'Partition budget exceeded')
                # Each piece is a closed triangular prism defined by two corresponding source faces.
                # The exterior triangle multiset must equal the source exactly; internal faces cancel.
                from collections import Counter
                exterior = Counter(tuple(sorted(tuple(e['vertices'][i]) for i in e['indices'][j:j+3]))
                                   for j in range(0, len(e['indices']), 3))
                partition = Counter()
                boundary = Counter()
                polygons = {}
                used = set()
                for part in parts:
                    require(len(part) == 6 and all(type(i) is int and 0 <= i < len(e['vertices']) for i in part),
                            'Partition must use six exact source vertices')
                    v = np.asarray([e['vertices'][i] for i in part])
                    used.update(tuple(p) for p in v)
                    for face in ((0,1,2), (3,4,5)):
                        require(tuple(sorted(tuple(v[i]) for i in face)) in exterior,
                                'Partition end faces must be exact source triangles')
                    require(np.linalg.norm(np.cross(v[1]-v[0], v[2]-v[0])) > 1e-8
                            and np.allclose(v[3:] - v[:3], v[3] - v[0], atol=2e-4),
                            'Invalid source prism')
                    for face in PRISM_FACES:
                        partition[tuple(sorted(tuple(v[i]) for i in face))] += 1
                    for face in ((0,1,2), (3,4,5), (0,1,4,3), (1,2,5,4), (2,0,3,5)):
                        key = tuple(sorted(tuple(v[i]) for i in face))
                        boundary[key] += 1
                        polygons[key] = v[list(face)]
                require(used == {tuple(p) for p in e['vertices']} and max(boundary.values()) <= 2,
                        'Partition must cover source vertices without repeated pieces')
                def area(polygon):
                    return sum(np.linalg.norm(np.cross(polygon[i]-polygon[0], polygon[i+1]-polygon[0]))/2
                               for i in range(1,len(polygon)-1))
                original_area = sum(area(np.asarray(e['vertices'])[e['indices'][j:j+3]])
                                    for j in range(0,len(e['indices']),3))
                split_area = sum(area(polygons[k]) for k,v in boundary.items() if v == 1)
                require(abs(original_area-split_area) <= max(.001,original_area*.001),
                        'Partition boundary must preserve the source surface')
                require(sum(exterior.values()) > 0 and partition, 'Empty source partition')
    return data




def assign(slots, data, production, *, seed=0):
    """Bind event coverage and appearance without changing any allocated quota."""
    events = {r['id']: r for r in (data or {}).get('events', [])}
    coverage = production.get('event_coverage', {})
    counts = {}
    for slot in slots:
        choices = coverage.get(slot['content'], [])
        if choices:
            index = counts.get(slot['content'], 0)
            choice = choices[index % len(choices)]
            variants = choice['variants'] if isinstance(choice,dict) else [choice]
            require(variants and all(n in events and events[n]['content'] == slot['content'] for n in variants),
                    'Event coverage names an incompatible event')
            variant = (seed + index//len(choices)) % len(variants)
            selected = variants[variant]
            slot['scene_events'] = [selected]
            from ..core import digest
            slot['event_selection'] = {'seed':seed, 'coverage_index':index % len(choices),
                'variant_index':variant, 'asset_sha256':digest(events[selected]),
                'subcoverage':choice.get('subcoverage') if isinstance(choice,dict) else None}
            if events[selected].get('type')=='native_action':
                slot['npc_start'] = {'policy':'gt'} if slot['gt_start'] else {
                    'policy':'sample','window_s':events[selected]['start_window_s']}
            counts[slot['content']] = index + 1
        profile = production.get('external_person_profile')
        if profile and slot['viewpoint'] == 'external':
            slot['person_profile'] = profile
    return slots


def summary(data):
    """Planner-readable capabilities and exact identities, without raw triangle payloads."""
    if data is None:
        return None
    return {**data, 'events': [{k: v for k, v in row.items() if k not in ('geometry', 'partitions', 'components')}
                              for row in data['events']]}


def validate_staged(row, entities, bounds):
    from ..world.partitions import component, split, partition_cells
    from scipy.spatial import ConvexHull
    require(row['type']=='source_release' and row['content']=='physics', 'Invalid staged content')
    require(type(row['seed']) is int, 'Staged event needs explicit seed')
    require(1 <= len(row['stages']) <= 4, 'Stage budget exceeded')
    stages = {s['id'] for s in row['stages']}
    require(len(stages)==len(row['stages']), 'Duplicate stages')
    fractions = [s['fraction'] for s in row['stages']]
    require(fractions==sorted(set(fractions)), 'Stages must increase')
    for f in fractions: scalar(f, .1, .82)
    require(np.linalg.norm(vector(row['velocity'])) <= 1, 'Release velocity too large')
    require(np.linalg.norm(vector(row['angular_velocity'])) <= 1, 'Release spin too large')
    scalar(row['density_kg_m3'], 100, 4000); scalar(row.get('friction', .6), 0, 2)
    if 'substeps' in row:
        require(type(row['substeps']) is int and 1 <= row['substeps'] <= 64, 'Invalid release substeps')
    if 'body_dynamics' in row:
        require(isinstance(row['body_dynamics'], dict) and
                set(row['body_dynamics']) <= {'damping', 'aerodynamics'}, 'Unknown release dynamics')
    require(row['contact_entities'] and set(row['contact_entities']) <= entities.keys(), 'Named support required')
    require(not set(row['contact_entities']) & set(row['sources']), 'Support cannot be released source')
    require(1 <= len(row['components']) <= 24, 'Component budget exceeded')
    used = {e:set() for e in row['sources']}; pieces = 0
    for entry in row['components']:
        scalar(entry.get('friction',row.get('friction',.6)),0,2)
        eid = entry['source']; require(eid in used, 'Component source not owned')
        require(not used[eid].intersection(entry['triangles']), 'Repeated source ownership')
        used[eid].update(entry['triangles'])
        v, ix, volume = component(entities[eid], entry['triangles'])
        cuts = entry.get('cuts_local_z', [])
        require(cuts == sorted(set(cuts)) and len(cuts)<=8, 'Invalid pre-cut planes')
        planes = entry.get('partition_planes')
        if planes is not None:
            require(not cuts and 'cut_normal' not in entry, 'Choose one source partition method')
            require(isinstance(planes, list) and 1 <= len(planes) <= 3, 'Invalid source partition planes')
            for plane in planes:
                require(set(plane) == {'normal', 'fractions'} and
                        abs(np.linalg.norm(vector(plane['normal']))-1) < 1e-6,
                        'Invalid source plane normal')
                fractions = plane['fractions']
                require(1 <= len(fractions) <= 8 and fractions == sorted(set(fractions)),
                        'Invalid source plane fractions')
                for fraction in fractions: scalar(fraction, .01, .99)
        parts = partition_cells(v, ix, planes) if planes is not None else split(v, ix, cuts, entry.get('cut_normal'))
        require(len(entry['stages'])==len(parts) and set(entry['stages']) <= stages | {None}, 'Invalid component stages')
        pieces += sum(s is not None for s in entry['stages'])
        require(abs(sum(ConvexHull(p).volume for p,_ in parts)-volume)<max(1e-7,volume*1e-5),
                'Pre-cuts do not conserve volume')
        for (points,_), stage in zip(parts,entry['stages']):
            if stage is None: continue
            pts = rotate(entities[eid].get('quaternion',[0,0,0,1]),points)+entities[eid]['position']
            require((pts >= bounds[0]).all() and (pts <= bounds[1]).all(), 'Changed component outside locality')
    require(all(used.values()) and 1 <= pieces <= 48, 'Released piece budget or source ownership invalid')
    secondary = row.get('secondary_fracture')
    if secondary is not None:
        require(set(secondary) <= {'piece_indices', 'planes', 'min_impact_energy_j',
                'dispersion_energy_fraction', 'friction', 'restitution'}, 'Unknown secondary fracture field')
        selected = secondary['piece_indices']
        require(selected and len(selected)==len(set(selected)) and
                all(type(i) is int and 0 <= i < pieces for i in selected), 'Invalid secondary parent selection')
        scalar(secondary['min_impact_energy_j'], 1e-9, 1e6)
        scalar(secondary.get('dispersion_energy_fraction', 0), 0, .5)
        scalar(secondary.get('friction', .6), 0, 2)
        scalar(secondary.get('restitution', .08), 0, 1)
        require(1 <= len(secondary['planes']) <= 5, 'Invalid secondary planes')
        for plane in secondary['planes']:
            require(set(plane)=={'normal', 'fractions'} and
                    abs(np.linalg.norm(vector(plane['normal']))-1)<1e-6, 'Invalid secondary plane normal')
            fractions = plane['fractions']
            require(1 <= len(fractions) <= 8 and fractions==sorted(set(fractions)), 'Invalid secondary fractions')
            for fraction in fractions: scalar(fraction, .01, .99)
    landing = row.get('landing_requirement')
    if landing is not None:
        require(set(landing) == {'min_drop_m', 'min_volume_m3', 'min_pieces',
                                 'post_contact_frames', 'settled_frames'}, 'Invalid landing requirement')
        scalar(landing['min_drop_m'], .01, 200)
        scalar(landing['min_volume_m3'], 1e-6, 1000)
        for key, low, high in (('min_pieces', 1, pieces), ('post_contact_frames', 1, 1800),
                               ('settled_frames', 0 if secondary else 1, 1800)):
            require(type(landing[key]) is int and low <= landing[key] <= high,
                    'Invalid landing evidence count')
