"""Create a batch and freeze its scene, planned slots and runtime policies."""
from __future__ import annotations

import shutil
from copy import deepcopy
from pathlib import Path

from ...core import (Store, artifact, identifier, initial_state, now, read, require, seal, sealed, verify, write,
                     write_new)
from ...core.paths import data_root
from ...core.templates import freeze as freeze_templates
from ...scene import load
from . import library, plan as plans

SCHEMA = "worldharness-proxy-batch-v1"
TEMPLATES = (
    "batch/planner", "batch/planner-augmentation", "batch/proxy-builder", "batch/scene-builder",
    "batch/subject-reference", "batch/subject-mesh", "worldbuild/subject-removal",
)
DEFAULT_BUDGETS = {"planner_calls": None, "mesh_calls": 40, "image_calls": 40, "technical_retries": 2,
                   "max_replans": 2, "builder_calls": None, "max_build_rounds": None}


def batches_root() -> Path:
    return data_root() / "proxy-batches"


def source_profiles(batch):
    """Resolve the frozen references and pinned variants for a derived batch."""
    profiles = {}
    for key, profile in batch.config.get('subject_profiles', {}).items():
        item = {**profile, 'reference': str(verify(profile['reference'], batch.root))}
        item.pop('variant', None)
        if item.get('variant_folder'):
            item['variant'] = item['variant_folder']
        profiles[key] = item
    return profiles


def create(batch_id: str, *, scene: str | Path, count: int | None = None, environment: str, seed: int = 0,
           ratios: dict | None = None, frames: int | None = None, budgets: dict | None = None,
           library_rule: dict | None = None, authorization: dict, render_workers: int | str = 'auto',
           check_every: int = 4, plan_chunk: int | None = None, subject_workers: int = 8,
           subject_mesh: str = "template", ambient_scene_motion: bool = False,
           required_routes: list[str] | None = None, subject_profiles: dict | None = None,
           planning_notes: str = "", slot_requirements: dict | None = None, coverage_scope: str = 'scene', npc_seed=None,
           planning_mode: str = 'hybrid', compile_workers: int | str = 'auto', render_backend: str | None = None,
           render_capture: str | None = None, execution_mode: str = 'staged', event_seed: int | None = None,
           use_scene_capabilities: bool = True, split: str = "train", holdouts: list | None = None,
           production: dict | None = None, exclude_batches: list | None = None,
           person_identity_pool: dict | None = None, case_prefix: str = 'c',
           honor_scene_required: bool = True, proxy_builder: dict | None = None,
           planning_task: str = 'generation', testset_owner: str = 'batch', test_difficulty: str | None = None,
           motion_exclusion: bool = True, camera_exploration: dict | None = None,
           subject_observation: dict | None = None, extend_from: str | Path | None = None) -> Path:
    """Freeze the scene, the templates and the batch's slots; no model is called here."""
    from . import Batch
    from .proxy_builder import configuration as builder_configuration

    identifier(batch_id)
    identifier(case_prefix)
    builder = builder_configuration(proxy_builder)
    require(planning_task in ('generation', 'augmentation'), 'Unknown planning task')
    require(type(honor_scene_required) is bool, 'Scene route coverage must be boolean')
    count = count if count is not None else (20 if split == "test" else 10)
    require(split in ('train', 'test'), 'Unknown proxy split')
    require(testset_owner in ('batch', 'round'), 'Test set owner must be batch or round')
    require(test_difficulty in (None, 'basic', 'medium', 'hard'), 'Unknown test difficulty')
    require(type(motion_exclusion) is bool, 'Motion exclusion must be boolean')
    if subject_observation is not None:
        from ...proxy.shot_context import observation_policy
        subject_observation = observation_policy(subject_observation)
    require(type(count) is int and count > 0, 'Positive batch count required')
    budget_overrides = deepcopy(budgets or {})
    if split == 'test' and testset_owner == 'batch':
        require(10 <= count <= 20, 'Test proxy batches contain 10–20 cases')
        budgets = {**(budgets or {}), 'builder_calls': 0, 'max_build_rounds': 0}
    if production is not None:
        production = {'train': 200, 'test': 20, **production}
        require(split == 'train' and type(production['train']) is int and production['train'] > 0
                and type(production['test']) is int and 10 <= production['test'] <= 20,
                'Invalid automatic production counts')
    for name in ('builder_calls','max_build_rounds'):
        value = (budgets or {}).get(name, DEFAULT_BUDGETS[name])
        require(value is None or type(value) is int and value >= 0, 'Invalid scene construction budget: '+name)
    require(authorization.get("actor") and str(authorization.get("evidence", "")).strip(),
            "A batch needs the user's actual authorization text")
    require(planning_mode in ('whole_batch', 'hybrid'), 'Unknown batch planning mode')
    require(render_capture in (None,'canvas','raw'),'Unknown batch capture mode')
    require(execution_mode in ('staged','pipeline'), 'Unknown compile/render execution mode')
    require(render_workers == 'auto' or type(render_workers) is int and render_workers >= 1,
            'Render workers must be auto or a positive integer')
    require(planning_mode != 'whole_batch' or plan_chunk in (None, 0),
            'Whole-batch mode does not use plan_chunk')
    require(plan_chunk is None or type(plan_chunk) is int and plan_chunk >= 0, 'Invalid model planning chunk')
    require(compile_workers == 'auto' or type(compile_workers) is int and compile_workers >= 1,
            'Compile workers must be auto or a positive integer')
    require(render_backend in (None,'threejs','pybullet'), 'Unknown render backend')
    root = batches_root() / batch_id
    require(not root.exists(), f"Batch {batch_id} already exists")
    previous = None
    if extend_from is not None:
        from .retention import extension_source
        previous = extension_source(extend_from, count=count, split=split, environment=environment)
        require(production is None, 'Expansion does not create another pilot production request')
        if ratios is None:
            ratios = previous.config['ratios']
        require(person_identity_pool is None or person_identity_pool == previous.config.get('person_identity_pool', {}),
                'Expansion must preserve its source identity pool')
        person_identity_pool = previous.config.get('person_identity_pool', {})
        if npc_seed is None:
            npc_seed = previous.config.get('npc_seed')
        if test_difficulty is None:
            test_difficulty = previous.config.get('test_difficulty')
        require(test_difficulty == previous.config.get('test_difficulty'), 'Extension difficulty policy differs')
        if subject_profiles is None:
            subject_profiles = source_profiles(previous)
    source = load(scene, with_module=False)
    from .capabilities import inherit
    from ...core.provenance import scene_digest
    origin, inherited = scene_digest(source.root), None
    if previous:
        require(origin == scene_digest(previous.scene.root), 'Expansion must freeze the accepted source scene')
        inherited = previous.store.snapshot().get('active_scene') or previous.config.get('inherited_capabilities')
        if inherited:
            inherited = artifact(verify(inherited, previous.root))
        origin = previous.config.get('capability_origin', origin)
    elif use_scene_capabilities:
        source, origin, inherited = inherit(source)
    scene_production = source.spec.get('proxy_production') or {}
    from ...scene.events import local_asset, assign as assign_events
    inherited_profiles = {}
    if scene_production.get('subject_profiles'):
        inherited_profiles = read(local_asset(source.root, scene_production['subject_profiles']))
        inherited_profiles = {k: {**p, 'reference': str(local_asset(source.root, p['reference']))}
                              for k, p in inherited_profiles.items()}
    subject_profiles = {**inherited_profiles, **(subject_profiles or {})}
    require(coverage_scope=='scene','Dedicated NPC observation batches are no longer produced')
    require(not any((r.get('npc_start') or {}).get('policy')=='behavior' for r in (slot_requirements or {}).values()),
            'NPC behavior-selected observation cases are no longer produced')
    root.mkdir(parents=True)
    person_pool = library.freeze_person_pool(root, person_identity_pool)
    profiles = {}
    for category, profile in (subject_profiles or {}).items():
        key = library.category_key(category)
        require(key not in profiles and profile.get("kind") == "person", "Profiles need unique person categories")
        reference = Path(profile["reference"]).resolve()
        require(reference.is_file() and profile.get("description"), "Profile needs a reference and description")
        target = root / "inputs" / "subjects" / (key + reference.suffix.lower())
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(reference, target)
        profiles[key] = {"kind": "person", "description": str(profile["description"]),
                         "reference": artifact(target, root), "source": artifact(reference)}
        if person_pool["members"] and profile.get("identity_selection") != "fixed":
            profiles[key].update(identity_selection="pool", description=
                "Person selected per case from the identity catalog; use the assigned picture for appearance. "
                "Plan actions without prescribing a fixed face or outfit.")
        elif profile.get("identity_selection") == "fixed":
            profiles[key]["identity_selection"] = "fixed"
        if profile.get("variant"):
            variant_path = Path(profile["variant"]).resolve() / "variant.json"
            variant = sealed(read(variant_path))
            require(variant["kind"] == "person" and variant["category"] == key, "Pinned variant must match its person profile")
            verify(variant["reference"])
            pinned = target.with_name(key + "-variant.json")
            shutil.copy2(variant_path, pinned)
            profiles[key].update(variant=artifact(pinned, root), variant_folder=str(variant_path.parent))
    from ...scene import freeze
    binding = freeze(source, root)
    scene_ratios = scene_production.get('ratios') or {}
    shares = plans.ratios(environment, {**scene_ratios, **(ratios or {})})
    planning_notes = '\n'.join(str(n) for n in (scene_production.get('notes'), planning_notes) if n)
    require(subject_mesh in ("template", "agent"), "subject_mesh is template or agent")
    previous_state = previous.store.snapshot() if previous else {}
    retained_ids = ([s['id'] for s in previous.config['slots']
                     if previous_state['cases'][s['id']]['status'] == 'READY'] if previous else [])
    additional = count - len(retained_ids)
    scaled = {"image_calls": 2 * additional + 8, "mesh_calls": 2 * additional + 8}
    proxy = deepcopy(previous.config['proxy'] if previous else source.proxy)
    proxy['reuse_browser'] = True
    if proxy.get('threejs'):
        proxy['threejs'].setdefault('capture','canvas')
        proxy['threejs'].setdefault('reuse_passes',True)
        proxy['threejs'].setdefault('quality','standard')
        if render_capture:proxy['threejs']['capture']=render_capture
    require(not render_capture or proxy.get('threejs'),'Explicit capture needs a scene page')
    if render_backend:
        require(render_backend != 'threejs' or (proxy.get('threejs') or {}).get('world'),
                'Three.js rendering needs a scene module')
        proxy['threejs'] = {**proxy.get('threejs',{}),'backend':render_backend}
    if frames:
        proxy["frames"] = int(frames)
    from ...scene.exploration import assign
    if previous:
        from .retention import extension_slots
        allocation = extension_slots(previous, count, shares, production=scene_production, seed=seed, prefix=case_prefix)
    else:
        allocation = plans.scene_slots(count, shares, seed=seed, production=scene_production)
    covered = {s.get('exploration_route') for s in previous.config['slots']} if previous else set()
    pending_routes = set(required_routes or ()) - covered
    if previous and honor_scene_required:
        pending_routes |= {r['id'] for r in (source.exploration or {}).get('routes', [])
                           if r.get('required') and r['id'] not in covered}
    slots = assign(allocation, source.exploration,
                   duration=proxy["frames"] / proxy["fps"], required_routes=pending_routes, flexible=True,
                   honor_scene_required=not previous and coverage_scope=='scene' and honor_scene_required)
    if not previous:
        for index, slot in enumerate(slots, 1):
            slot['id'] = f'{case_prefix}{index:03d}'
    if coverage_scope == 'scene':
        require(event_seed is None or type(event_seed) is int, 'Event selection seed must be an integer')
        assign_events(slots, source.events, scene_production, seed=seed if event_seed is None else event_seed)
    require(all(s.get('person_profile') in profiles for s in slots if s.get('person_profile')),
            'Required external person profile is not bound')
    requests = slot_requirements or {}
    require(set(requests) <= {s['id'] for s in slots}, 'Unknown slot requirement ID')
    routes = {r['id']:r for r in (source.exploration or {}).get('routes',[])}
    for slot in slots:
        request = requests.get(slot['id'], {})
        require(set(request) <= {'exploration_route','behavior','speed_profile','npc_start','scene_events','objective'}, 'Unsupported slot requirement')
        if 'objective' in request:
            objective = request['objective']
            require(isinstance(objective, dict) and isinstance(objective.get('goal'), str)
                    and objective['goal'].strip() and isinstance(objective.get('acceptance'), list)
                    and objective['acceptance'] and all(isinstance(c, str) and c.strip() for c in objective['acceptance'])
                    and set(objective) <= {'goal', 'acceptance', 'context'}, 'Invalid assigned planning objective')
        if 'scene_events' in request:
            declared = {e['id']: e for e in (source.events or {}).get('events', [])}
            require(isinstance(request['scene_events'], list) and len(request['scene_events']) <= 3
                    and all(e in declared and declared[e]['content'] == slot['content'] for e in request['scene_events']),
                    'Requested event is incompatible with slot')
            require(not slot.get('scene_events') or request['scene_events'] == slot['scene_events'],
                    'Slot requirements cannot omit scene event coverage')
        if request.get('exploration_route'):
            route = routes.get(request['exploration_route'])
            require(route is not None and slot['content'] in route.get('contents', plans.CONTENT)
                    and slot['viewpoint'] in route.get('viewpoints', plans.VIEWPOINTS)
                    and (not slot['gt_start'] or route.get('gt_start',False)), 'Requested route is incompatible with slot')
        slot.update(request)
    required = set(required_routes or ()) | {r['id'] for r in routes.values()
        if coverage_scope=='scene' and honor_scene_required and r.get('required')}
    require(required <= {s.get('exploration_route') for s in slots + (previous.config['slots'] if previous else [])},
            'Slot requirements omit a required route')
    library.assign_people(slots, person_pool, seed=seed)
    extension = None
    if previous:
        extension = {'source_batch': artifact(previous.root / 'batch.json'),
                     'source_count': previous.config['count'],
                     'mode': 'expand' if count > previous.config['count'] else 'fill',
                     'retained_ids': retained_ids,
                     'added_ids': [s['id'] for s in slots], 'authorization': authorization}
        slots = deepcopy(previous.config['slots']) + slots
        extension['pending_ids'] = [s['id'] for s in slots if s['id'] not in retained_ids]
    from .diversity import DEFAULT_POLICY
    from . import actions
    scene_key = actions.scene_key(source)
    action_recipes = actions.freeze(source, proxy, profiles, root, key=scene_key, split=split)
    motion_sources = actions.freeze_sources(scene_key, split, root)
    from ...scene.testsets import discover
    holdouts = list(holdouts or [])
    inherited_holdouts = []
    if previous:
        inherited_holdouts = [str(verify(h, previous.root)) for h in previous.config.get('holdouts', [])]
        holdouts.extend(inherited_holdouts)
    holdouts.extend(str(p) for p in discover(source.id))
    # Explicit source batches or existing completed training cases form a frozen exclusion set.
    sources = list(exclude_batches or [])
    if previous:
        sources.append(str(previous.root))
    if split == 'test' and not sources and exclude_batches is None:
        sources = [str(p.parent) for p in batches_root().glob('*/batch.json')
                   if p.parent != root and read(p).get('split', 'train') == 'train'
                   and read(p).get('scene', {}).get('scene_id') == source.id]
    excluded = []
    for batch_path in dict.fromkeys(map(Path, sources)):
        # Only the manifest and case records are needed, not every previous world's geometry.
        training = Store(batch_path if batch_path.exists() else batches_root() / batch_path, config='batch.json')
        require(training.config['scene']['scene_id'] == source.id, 'Excluded batch uses another scene')
        for cid, row in training.snapshot()['cases'].items():
            if row.get('folder') and row['status'] in ('COMPILED', 'READY'):
                case_path = training.root / row['folder'] / 'case.json'
                excluded.append({'case_id': training.config['id'] + '-' + cid, 'case': artifact(case_path)})
    if excluded:
        path = root / 'inputs' / 'training-exclusion.json'
        write_new(path, seal({'cases': excluded, **({'apply_to_case_ids': extension['pending_ids']} if extension else {})}))
        holdouts.append(str(path))
    frozen_holdouts = []
    for index, path in enumerate(dict.fromkeys(map(str, holdouts))):
        manifest = sealed(read(path))
        if str(path) in inherited_holdouts and manifest.get('apply_to_case_ids'):
            manifest = seal({**manifest, 'apply_to_case_ids': extension['pending_ids'], 'inherited_from': artifact(path)})
        scope = manifest.get('apply_to_case_ids')
        require(scope is None or isinstance(scope, list) and scope
                and len(scope) == len(set(scope)) and set(scope) <= {s['id'] for s in slots},
                'Exclusion scope must name unique existing slots')
        for row in manifest['cases']:
            verify(row['case'])
        dest = root / 'inputs' / 'holdouts' / f'{index:03d}.json'
        write_new(dest, manifest)
        frozen_holdouts.append(artifact(dest, root))
    if split == 'test' and not previous:
        from ...proxy.testsets import difficulty_slots
        for slot, tier in zip(slots, difficulty_slots(count)):
            slot['difficulty'] = test_difficulty or tier
    config = seal({"schema": SCHEMA, "id": batch_id, "created_at": now(), "scene": binding,
                   "proxy_builder": builder,
                   "scene_source": str(source.root), "capability_origin": origin, "inherited_capabilities": inherited,
                   "environment": environment, "count": count, "seed": seed, "case_prefix": case_prefix,
                   "split": split, "holdouts": frozen_holdouts, "production": production,
                   "testset_owner": testset_owner, "test_difficulty": test_difficulty, "motion_exclusion": motion_exclusion, "camera_exploration": camera_exploration,
                   "subject_observation": subject_observation,
                   "coverage_scope":coverage_scope, "honor_scene_required":honor_scene_required,
                   "npc_seed":int(npc_seed if npc_seed is not None else (source.npcs or {}).get('seed',7)),
                   "deferred_environment_routes":[r['id'] for r in routes.values() if not honor_scene_required and r.get('required') and r['id'] not in required],
                   "ratios": shares, "slots": slots,
                   "proxy": proxy, "budgets": {**DEFAULT_BUDGETS, **scaled, **(budgets or {})},
                   "budget_overrides": budget_overrides,
                   "library_rule": {**library.DEFAULT_RULE, **(library_rule or {})},
                   "render_workers": render_workers, "execution_mode":execution_mode, "check_every": int(check_every),
                   "planning_mode": planning_mode, "planning_task": planning_task, "plan_chunk": int(plan_chunk or 12),
                   "compile_workers": compile_workers,
                   "diversity_policy": {**DEFAULT_POLICY, 'enforce':True, 'independent_camera':True},
                   "person_framing_policy": "projected-body-v1",
                   "human_motion_policy": "contact-phases-v2",
                   "subject_workers": int(subject_workers), "subject_mesh": subject_mesh,
                   "ambient_scene_motion": bool(ambient_scene_motion),
                   "required_routes": list(required_routes or []),
                   "slot_requirements": requests,
                   "subject_profiles": profiles, "planning_notes": str(planning_notes),
                   "person_identity_pool": person_pool, "person_proxy_colour_policy": "nearby-contrast-v1",
                   "action_recipes": action_recipes, "motion_sources": motion_sources,
                   "authorization": authorization, "prompt_templates": freeze_templates(TEMPLATES, root)})
    if extension:
        config = seal({**config, 'extension': extension})
    write(root / "batch.json", config)
    state = initial_state()
    state.update(stage="PLAN", waiting=None, cases={}, subjects={}, round=0, rounds=[])
    write(root / "state.json", state)
    if previous:
        Batch(root).retain(previous, extension['retained_ids'], actor=authorization['actor'], evidence=authorization['evidence'])
    return root
