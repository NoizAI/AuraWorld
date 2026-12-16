"""Evidence-bound action blocks; cameras and ambient simulation are never copied as actions."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ...core import artifact, digest, file_lock, now, read, require, resolve, seal, sealed, verified_read, verify, write_new, write_text
from ...core.paths import data_root
from .plan import responsive_pair

FIELDS = ('subjects', 'people', 'things', 'parts')
CONTRACT = 'calibrated-actions-v1'


def root():
    return data_root() / 'action-library'


def scene_key(scene):
    # Reuse requires matching assets and calibrated connections.
    return digest({'world': scene.world, 'exploration': scene.exploration,
                   'motion': scene.proxy.get('motion'), 'contract': CONTRACT})


def kind(plan, scene=None):
    if plan.get('interaction_execution'):
        return plan['interaction_execution']['definition']['kind']
    people = plan.get('people', [])
    if any(p.get('seat') for p in people):
        return 'seated_wait'
    if len(people) == 2:
        return 'two_person'
    if any(t.get('mode') == 'carry' or t.get('carried') for t in plan.get('things', [])):
        return 'carry'
    connections = {c['id']:c for c in (getattr(scene, 'exploration', None) or {}).get('connections', [])}
    if any(connections.get(p.get('connection'), {}).get('mode') == 'climb' for p in people):
        return 'climb'
    if any(p.get('connection') for p in people):
        return 'connected_motion'
    animals = {s['id'] for s in plan.get('subjects', []) if s['kind'] == 'animal'}
    if any(t['subject'] in animals and t.get('mode') == 'path' for t in plan.get('things', [])):
        return 'animal_motion'
    return None


def admit(batch, case_id, *, state=None):
    """Capture a completed complex case. READY is program evidence, never visual approval."""
    if state is None:
        state = batch.store.snapshot()
    row = state['cases'][case_id]
    require(row['status'] == 'READY', 'Only READY actions can enter the library')
    plan = row['plan']
    motion = plan.get('authored_motion')
    if not motion and (not kind(plan, batch.scene) or plan.get('scene_events') or plan.get('scene_motion')
                       or any(t.get('physics') for t in plan.get('things', []))):
        return None
    folder = batch.root / row['folder']
    receipt_path = folder / 'render/completion.json'
    receipt = sealed(read(receipt_path))
    require(not receipt['issues'], 'Rejected render cannot enter the action library')
    verify(receipt['source_case'], batch.root)
    require(receipt['source_case']['sha256'] == artifact(folder/'case.json')['sha256'],
            'Action source does not match the completed render')
    verify(receipt['batch'], batch.root)
    for binding in receipt['outputs'].values():
        verify(binding, receipt_path.parent)
    verify(receipt['sheet'], receipt_path.parent)
    compiled = read(folder/'compile.json')
    require(not compiled['issues'], 'Rejected compilation cannot enter the action library')
    checks = receipt['outputs'].get('proxy_check')
    if checks:
        checks = verified_read(checks, receipt_path.parent)
        require(checks['status'] == 'PASS' and not checks['issues'], 'Source checks did not pass')
    source_case = read(folder/'case.json')
    scene = batch.scene
    if source_case.get('scene_revision') != state.get('active_scene'):
        from ...scene import load
        from .capabilities import revision_root
        scene = load(revision_root(batch.root, source_case.get('scene_revision')), with_module=False)
    key = scene_key(scene)
    origin = {'split': batch.config.get('split', 'train'), 'source_batch': str(batch.root),
              'source_case': case_id, 'source_folder': row['folder'],
              'source_receipt': artifact(receipt_path), 'scene_key': key, 'level': 'program_verified'}
    if motion:
        # Only the source is reusable. New cases must generate and verify their own tracks.
        from ...proxy.authored import load_motion
        source = load_motion(motion)['source']
        record = seal({**origin, 'family': motion['family'], 'source': source, 'story': plan['story'],
                       'content': plan['content']})
        target = root() / key / record['sha256'] / 'motion.json'
        with file_lock(root()/'.lock'):
            if not target.exists():
                write_new(target, record)
        return target
    payload = {key: deepcopy(plan.get(key, [])) for key in FIELDS}
    if plan.get('interaction_execution'):
        payload.update({k:deepcopy(plan[k]) for k in ('interaction_execution','interaction_recipe')})
    signature = digest({'split': origin['split'], 'actions': payload, 'scene_key': key, 'duration': batch.duration,
                        'source_receipt': origin['source_receipt']['sha256']})
    folder_out = root() / key / signature
    with file_lock(root()/'.lock'):
        target = folder_out/'recipe.json'
        if target.exists():
            return target
        folder_out.mkdir(parents=True, exist_ok=True)
        evidence = {}
        snapshots = {'plan':plan, 'compile':compiled, 'case':source_case,
                     'render_receipt':receipt}
        if checks:
            snapshots['proxy_check'] = checks
        for name, value in snapshots.items():
            path = folder_out/f'{name}.json'
            write_new(path, value)
            evidence[name] = artifact(path, folder_out)
        profiles = batch.config.get('subject_profiles', {})
        categories = {s['category'] for s in payload['subjects']}
        profile_bindings = {cat: profiles[cat]['reference']['sha256'] for cat in categories if cat in profiles
                            and profiles[cat].get('identity_selection') != 'pool'}
        record = {'schema':'worldharness-action-recipe-v1', 'contract':CONTRACT,
            'id':signature, **origin, 'kind':kind(plan, scene), 'actions':payload,
            'duration':batch.duration, 'content':plan['content'], 'story':plan['story'],
            **({'clip_duration':batch.config['proxy']['frames']/batch.config['proxy']['fps']}
               if payload.get('interaction_execution') else {}),
            'end_state':plan['end_state'], 'route':row['slot'].get('exploration_route'),
            'profile_bindings':profile_bindings, 'created_at':now(),
            'evidence':evidence,
            'controller_bindings':{r['recipe']['profile']:r['recipe']['controller_sha256']
                for r in snapshots['case'].get('contact_animation_records',[])},
            'limits':{'min_time_scale':1., 'max_time_scale':1.5,
                      'spatial_transform':False, 'camera_reuse':False,
                      'must_recompile_and_check':True}}
        write_new(target, seal(record))
    return target


def _catalog(key, split, filename):
    """Scope the library to one split and read each source decision once per lookup."""
    sources = {}
    for path in sorted((root() / key).glob('*/' + filename)):
        record = sealed(read(path))
        if record.get('split') != split or record['scene_key'] != key:
            continue
        batch = Path(record['source_batch'])
        if batch not in sources:
            try:
                state = read(batch / 'state.json')
            except FileNotFoundError:
                # An unavailable source cannot establish eligibility for reuse.
                sources[batch] = {}, None
                continue
            decision = state.get('decision')
            approval = sealed(verified_read(decision, batch)) if decision else None
            ready = {cid: row.get('folder') for cid, row in state['cases'].items() if row['status'] == 'READY'}
            sources[batch] = ready, approval
        ready, approval = sources[batch]
        if ready.get(record['source_case']) != record['source_folder'] or (approval and approval['decision'] == 'REJECT'):
            continue
        yield path, record, approval


def compatible(record, scene, proxy, profiles, *, key=None):
    for profile, sha in record.get('controller_bindings',{}).items():
        from ...proxy.motion.climbing import PROFILE,controller_digest
        if profile != PROFILE or sha != controller_digest():
            return False
    scale = (proxy['frames']/proxy['fps']/record['clip_duration'] if record.get('clip_duration')
             else (proxy['frames']-1)/proxy['fps']/record['duration'])
    spec=getattr(scene,'spec',{});production=spec.get('proxy_production')or{}
    if production.get('person_proxy_mode')=='coarse-v1' and spec.get('person_height'):
        if any(s['kind']=='person' and abs(s['size_m'][2]-spec['person_height'])>.01
               for s in record['actions']['subjects']):
            return False
    return (record['contract'] == CONTRACT and record['scene_key'] == (key or scene_key(scene))
            and record['limits']['min_time_scale'] <= scale <= record['limits']['max_time_scale']
            and all((profiles.get(cat) or {}).get('reference', {}).get('sha256') == sha
                    for cat, sha in record['profile_bindings'].items()))


def freeze_sources(key, split, destination):
    """Keep source examples isolated by scene and split, including held-out tasks."""
    result = {}
    for _, item, _ in _catalog(key, split, 'motion.json'):
        name = digest(item['source'])
        if name in result:
            continue
        verify(item['source_receipt'])
        target = destination / 'inputs/motion-sources' / (name + '.json')
        write_new(target, item)
        result[name] = {**artifact(target, destination), 'family': item['family'], 'content': item['content']}
        if len(result) >= 32:
            break
    return list(result.values())


def _family(row):
    plan = row.get('plan') or {}
    return (plan.get('construction') or plan.get('authored_motion') or {}).get('family', '')


def _examples(batch, state):
    yield from batch.config.get('motion_sources', [])
    for row in state['cases'].values():
        plan = row.get('plan') or {}
        if (row['status'] in ('PLANNED', 'COMPILED', 'READY') and row.get('proxy_build_acceptance')
                and plan.get('authored_motion') and not row.get('proxy_build_repair')):
            yield {'family': _family(row), 'content': plan['content'], 'story': plan['story'],
                   'motion': plan['authored_motion'], 'level': 'draft_checked'}


def build_groups(batch, state, pending):
    """Build one example for each new family before launching its siblings together."""
    known = {item['family'] for item in _examples(batch, state)}
    leaders, groups = {}, {}
    for cid in pending:
        row = state['cases'][cid]
        family = _family(row)
        leader = cid
        if family and family not in known and not row.get('proxy_build_attempts'):
            leader = leaders.setdefault(family, cid)
        if cid == leader:
            groups[cid] = []
        else:
            groups[leader].append(cid)
    return groups


def motion_examples(batch, row, work):
    """Provide source text for inspection in the sandbox. Never import it on the host."""
    family = _family(row)
    # Broad content labels alone are poor evidence that two shots share a motion.
    # In inference the single parent program also identifies the rig to continue.
    continuation = batch.config.get('planning_task') == 'inference'
    if not family and not continuation:
        return []
    candidates = [item for item in _examples(batch, batch.store.snapshot())
                  if continuation or item['family'] == family]
    result = {}
    # A peer candidate may include dense poses. Bound reads before decoding those files.
    for item in candidates[:3]:
        if 'motion' in item:
            from ...proxy.authored import load_motion
            source = load_motion(item['motion'])['source']
        else:
            item = sealed(verified_read(item, batch.root))
            source = item['source']
        path = 'recipes/motion-' + digest(source)[:16] + '.py'
        if path not in result:
            write_text(work / path, source)
            result[path] = {'path': path, **{k: item[k] for k in ('family', 'story', 'level')}}
    return list(result.values())


def freeze(scene, proxy, profiles, destination, *, portable=False, key=None, split='train'):
    """A batch sees a bounded immutable catalog; later library additions cannot change its inputs."""
    result = []
    key = key or scene_key(scene)
    for path, record, approval in _catalog(key, split, 'recipe.json'):
        if not compatible(record, scene, proxy, profiles, key=key):
            continue
        verify(record['source_receipt'])
        target = destination/'inputs/action-recipes'/record['id']
        target.mkdir(parents=True, exist_ok=True)
        if portable:
            # Training reports can include local paths. Export proof of the verified inputs only.
            proof = {}
            for name, binding in record['evidence'].items():
                verify(binding, path.parent)
                proof[name] = binding['sha256']
            write_new(target/'evidence.json', proof)
        else:
            for binding in record['evidence'].values():
                write_new(target/binding['path'], verified_read(binding, path.parent))
        # Approval is bound to the source page and captured separately from the original recipe.
        if approval and approval['decision'] == 'APPROVE':
            require(approval['cases'].get(record['source_case']) == 'READY',
                    'Approval did not include this READY source case')
            verify(approval['page'], Path(record['source_batch']))
            record = seal({**{k:v for k,v in record.items() if k != 'sha256'},
                           'level':'user_approved', 'approval':approval})
        if portable:
            public = {k: v for k, v in record.items() if not k.startswith('source_') and k != 'approval'}
            public.update(origin_sha256=record['sha256'], evidence={'digests': artifact(target/'evidence.json', target)})
            record = seal(public)
        write_new(target/'recipe.json', record)
        result.append(artifact(target/'recipe.json', destination))
        if len(result) >= 32:
            break
    return result


def _candidates(batch, slots):
    """Use the same shortlist for the planner and the selected action."""
    rows = []
    for binding in batch.config.get('action_recipes', []):
        record = sealed(verified_read(binding, batch.root))
        interaction = record['actions'].get('interaction_execution')
        matches = [s['id'] for s in slots if s['content'] == record['content']
                   and (s.get('behavior') != 'two_person' or responsive_pair(record['actions']['people']))
                   and not s.get('npc_only') and not s.get('scene_events')
                   and (not s.get('exploration_route') or s['exploration_route'] == record['route'])
                   and (not s.get('behavior') or s['behavior'] == record['kind']
                        or interaction and s['behavior']=='scene_interaction')
                   and (not interaction or s.get('viewpoint')=='external'
                        and (not s.get('gt_start') or interaction['start_s']==0))
                   and (not s.get('person_profile') or s['person_profile'] in {
                       p['category'] for p in record['actions']['subjects']})]
        if matches:
            rows.append((record, binding, matches))
    return sorted(rows, key=lambda row: (row[0]['level'] != 'user_approved', row[0]['id']))[:12]


def choices(batch, slots):
    """Expose the matching controls without embedding source evidence or local paths."""
    from .interaction_recipes import planner_case

    fields = ('id', 'kind', 'level', 'story', 'end_state', 'duration', 'limits')
    return [{**{k: record[k] for k in fields}, 'slots': matches, 'actions': planner_case(record['actions'])}
            for record, _, matches in _candidates(batch, slots)]


def apply(batch, plan, slot):
    """Resolve a selected recipe into ordinary actions before every existing validator/compiler."""
    recipe_id = plan.get('action_recipe')
    if not recipe_id:
        return plan
    selected = next((row for row in _candidates(batch, [slot]) if row[0]['id'] == recipe_id), None)
    require(selected, 'Action recipe is not compatible with this slot or frozen catalog')
    record, binding, _ = selected
    path = resolve(binding, batch.root)
    require(path.parent.name == recipe_id, 'Action recipe ID differs from its folder')
    for evidence in record['evidence'].values():
        verify(evidence, path.parent)
    require(compatible(record, batch.scene, batch.config['proxy'], batch.config.get('subject_profiles', {})),
            'Action recipe calibration or duration changed')
    require(not any(plan.get(key) for key in FIELDS + ('scene_events', 'scene_motion')),
            'A recipe selection must leave action fields empty; do not mix old and new actions')
    scale = (batch.config['proxy']['frames']/batch.config['proxy']['fps']/record['clip_duration']
             if record.get('clip_duration') else batch.duration/record['duration'])
    actions = deepcopy(record['actions'])
    for person in actions['people']:
        for key in ('path','face'):
            for row in person.get(key, []):row['t'] *= scale
        for row in person.get('hands', []):
            row['start'] *= scale; row['end'] *= scale
    for thing in actions['things']:
        require(not thing.get('physics'), 'Physics actions require a newly planned simulation')
        for row in thing.get('path', []):row['t'] *= scale
        if thing.get('carried'):
            for key in ('from','to'):thing['carried'][key] *= scale
    for row in actions['parts']:
        row['start'] *= scale; row['end'] *= scale
    if actions.get('interaction_execution'):
        actions['interaction_execution']['time_scale'] *= scale
        actions['interaction_binding'] = binding
    return {**plan, **actions, 'action_recipe_binding':binding, 'action_time_scale':scale}
