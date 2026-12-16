"""Run a single intent through the existing checked Proxy and Scene Builder workspaces."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil

from ..agents import AgentCall, run_charged
from ..contracts import validate_json
from ..core import (Store, artifact, identifier, initial_state, read, require, seal, sealed,
                    verify, write_new)
from ..core.templates import freeze as freeze_templates
from ..workflows.rounds.automation import proxy_agents
from ..scene import freeze, load
from ..workflows.proxy import Batch, actions, capabilities, interaction_recipes, mesh, plan, proxy_builder, templates
from ..workflows.proxy.proxy_builder_tools import check_intent


CASE = 'step'
PROMPTS = ('inference/intent', 'inference/proxy-builder', 'batch/proxy-builder', 'batch/scene-builder')


def _recipes(root, recipes, scene, proxy, profiles):
    result = []
    if recipes is None:
        return result
    paths = sorted(Path(recipes).glob('*/recipe.json'))
    key = actions.scene_key(scene) if paths else None
    for path in paths:
        record = sealed(read(path))
        if record.get('split') != 'train' or not actions.compatible(record, scene, proxy, profiles, key=key):
            continue
        target = root / 'inputs/action-recipes' / path.parent.name
        for binding in record['evidence'].values():
            source = verify(binding, path.parent)
            destination = target / source.relative_to(path.parent.resolve())
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            verify(binding, target)
        write_new(target / 'recipe.json', record)
        result.append(artifact(target / 'recipe.json', root))
    return result


class _Step(Batch):
    """Only the builder-facing Batch interface. All mutable state belongs to this step."""

    def __init__(self, root, source, state, proxy, seed, recipes):
        from .package import profiles
        self.root = Path(root).resolve()
        self.initial_state = deepcopy(state)
        self._support = None
        self.variants = {}
        self.parked = set()
        self.identity_refs = {}
        binding = freeze(source, self.root)
        self.scene = load(self.root / 'inputs/scene', with_module=False)
        require(self.scene.world == source.world, 'Scene changed while preparing inference')
        people = profiles(self.scene)
        config = {
            'planning_task': 'inference', 'scene': binding, 'seed': seed, 'proxy': proxy,
            'check_every': 1, 'render_workers': 1,
            'environment': (source.spec.get('proxy_production') or {}).get('environment', 'indoor'),
            'prompt_templates': freeze_templates(PROMPTS, self.root),
            'proxy_builder': proxy_builder.configuration(),
            'subject_profiles': people, 'human_motion_policy': 'contact-phases-v2',
            'action_recipes': _recipes(self.root, recipes, self.scene, proxy, people),
            'motion_sources': self.initial_state.pop('motion_sources', []),
            'budgets': {'builder_calls': None, 'max_build_rounds': 3},
        }
        write_new(self.root / 'batch.json', seal(config))
        write_new(self.root / 'state.json', {**initial_state(), 'stage': 'INTENT', 'round': 1})
        self.store = Store(self.root, config='batch.json')
        self.config = self.store.config

    def template(self, template_id):
        template = super().template(template_id)
        if template_id == 'batch/proxy-builder':
            instructions = super().template('inference/proxy-builder')
            return replace(template, text=template.text + '\n\n' + instructions.text)
        return template

    def _groups(self):
        # A parked subject can remain a camera target without acquiring a new motion track.
        return super()._groups() | self.parked

    def inspect_entities(self):
        from .state import posed_entities
        return posed_entities(self.scene, self.initial_state)

    def check_initial_pose(self, case):
        from .state import check_boundary
        from ..world.geometry import state_at
        first = state_at(self.scene.world, case, 0.)
        check_boundary(self.initial_state, case, {**first, 'entities': first['objects']})

    def variant(self, cid, sid, *, state=None):
        require(cid == CASE and sid in self.variants, 'Unknown inference subject ' + sid)
        return self.variants[sid]

    def prepare_subject_geometry(self, case_ids):
        # Runs before the first draft and again when packaging a scene-change request.
        for cid in case_ids:
            for subject in self.store.snapshot()['cases'][cid]['plan']['subjects']:
                sid = identifier(subject['id'])
                if sid in self.variants:
                    continue
                prior = self.initial_state['subjects'].get(sid)
                profile = self.config['subject_profiles'].get(subject['category'], {})
                ref = prior.get('reference') if prior else profile.get('reference')
                variant = {**subject, 'reference': ref}
                if ref:
                    image = verify(ref)
                    self.identity_refs[sid] = ref
                if subject['kind'] != 'person':
                    shape, size = subject.get('shape'), subject['size_m']
                    require(shape in templates.SHAPES, 'Object or animal needs a proxy shape')
                    if ref:
                        asset = templates.build(shape, size, image, ref)
                    else:
                        # Bind geometry to its actual descriptor. This is not an appearance image.
                        path = self.root / 'inputs/subjects' / (sid + '.json')
                        write_new(path, seal(subject))
                        variant['reference'] = artifact(path)
                        recipe = templates.recipe(shape, size, [[.52, .58, .65, 1.]])
                        asset = templates.fit(mesh.compile_recipe(recipe, reference=variant['reference']), size)
                        if shape in templates.COLLISION_GEOMETRY:
                            asset['collision_geometry'] = templates.COLLISION_GEOMETRY[shape]
                    variant['asset_record'] = asset
                self.variants[sid] = variant


def _intent(step, prompt, agents, selected, fixed_camera):
    fields = plan.case_schema([CASE])['properties']
    keys = ['content', 'viewpoint', 'subjects', 'end_state', 'construction']
    properties = {key: fields[key] for key in keys}
    # Let the intent planner reuse the planted walking controller for paraphrases.
    properties['movement'] = {'type': 'object', 'additionalProperties': False,
        'required': ['action', 'target'], 'properties': {
            'action': {'type': 'string', 'enum': ['walk', 'sit', 'rise', 'builder']},
            'target': {'type': 'string'}}}
    schema = {'type': 'object', 'additionalProperties': False, 'required': list(properties), 'properties': properties}
    slots = [dict(id=CASE, content=c, viewpoint='external', gt_start=False) for c in plan.CONTENT]
    context = {
        'request': prompt, 'duration_s': step.duration, 'selected_person': selected,
        # The intent planner needs poses and identities, never local image paths.
        'subjects': {sid: {k: v for k, v in row.items() if k != 'reference'}
                     for sid, row in step.initial_state['subjects'].items()},
        'camera': step.initial_state['camera'],
        'camera_cut': bool(step.initial_state.get('camera_cut')),
        'world_time_s': step.initial_state['world_time_s'], 'processes': step.initial_state['processes'],
        'joints': step.initial_state.get('joints', {}),
        'profiles': sorted(step.config['subject_profiles']),
        'regions': [r['id'] for r in (step.scene.exploration or {}).get('regions', [])],
        'groups': sorted(step._groups()), 'controls': step.scene.semantics.get('controls'),
        'landmarks': step.scene.semantics.get('salient_structures', []),
        'npc_ids': [a['id'] for a in (step.scene.npcs or {}).get('actors', [])],
        'actions': [{k: r[k] for k in ('id', 'story', 'content')} | {'subjects': r['actions']['subjects']}
                    for r in (sealed(read(verify(b, step.root))) for b in step.config['action_recipes'])],
        'interactions': interaction_recipes.choices(step, slots),
    }
    settings = agents['planner']
    require(settings and settings.get('transport'), 'No inference planner or builder agent configured')
    call = AgentCall(role='planner', system=step.template('inference/intent').text,
                     prompt=json.dumps(context, ensure_ascii=False), schema=schema)
    result = run_charged(step.store, 'intent', call, settings, step.root/'calls/intent',
                         stage='BUILD', limit=None, retries=0)
    require(result.status == 'SUCCEEDED', f'Intent agent {result.status}: {result.receipt.get("problems", [])}')
    intent = result.output
    validate_json(intent, schema)
    movement = intent.pop('movement')
    ids = {s['id'] for s in intent['subjects']}
    require(len(ids) == len(intent['subjects']) and not ids.intersection(e['id'] for e in step.scene.world['entities']),
            'Duplicate subject or existing scene identity')
    existing = step.initial_state['subjects']
    require(all(sid in ids or s.get('entities') for sid, s in existing.items()),
            'Intent omits a requested subject')
    for subject in intent['subjects']:
        prior = existing.get(subject['id'])
        if prior:
            require(prior['kind'] == subject['kind'], 'Intent changed an existing subject kind')
            if prior.get('size_m'):
                subject['size_m'] = prior['size_m']
            elif prior.get('height'):
                subject['size_m'][2] = prior['height']
            for field in ('category', 'shape'):
                if prior.get(field):
                    subject[field] = prior[field]
    if (movement['action'] != 'builder' and selected and ids == {selected}
            and existing[selected].get('entities') and existing[selected]['kind'] == 'person'
            and intent['viewpoint'] == 'external' and intent['content'] == 'human_environment'):
        from . import direct
        target = movement['target']
        mode = movement['action']
        if mode == 'rise' or target in context['groups'] or target in context['regions']:
            request = dict(subject=selected, fixed_camera=fixed_camera)
            result = direct.build(step.scene, step.initial_state, prompt, step.config['proxy'], request,
                                  movement=(mode, None if mode == 'rise' else target))
            if result:
                case, action = result
                return case, {**action, 'movement': movement}
    goal = intent['construction']
    goal.update(goal=prompt, acceptance=list(dict.fromkeys([prompt, *goal['acceptance']])))
    slot = dict(id=CASE, content=intent['content'], viewpoint=intent['viewpoint'], gt_start=False)
    frozen = {**slot, **intent, 'title': prompt, 'story': prompt, 'people': [], 'things': []}
    slot['allow_free_exploration'] = True
    step.parked = existing.keys() - ids
    check_intent(frozen, slot, step.scene.world, groups=step._groups())
    write_new(step.root/'intent.json', seal({'plan': frozen, 'state': step.initial_state,
                                             'scene': step.config['scene']}))
    with step.store.transaction() as st:
        st['cases'][CASE] = dict(slot=slot, plan=frozen, status='PLANNED', history=[], problems=[])
        st['stage'] = 'PROXY_BUILD'
    step.prepare_subject_geometry([CASE])


def _migrate(step, old):
    from .state import rebind
    current = step.initial_state
    new = {e['id']: e for e in step.scene.world['entities']}
    additions = {e['id'] for e in current.get('additions', [])}
    moved = {member for name, value in current['joints'].items() if value
             for member in old.world['joints'][name]['members']}
    prior = {e['id']: e for e in old.world['entities']}
    for eid in moved.union(current['objects']):
        if eid in additions:
            continue
        require(eid in prior and eid in new and all(prior[eid].get(k) == new[eid].get(k)
                for k in ('vertices', 'indices', 'position', 'quaternion', 'parent')),
                'Scene change conflicts with persisted object ' + eid)
    step.initial_state = rebind(current, step.scene)


def _failure(step, state):
    row = state['cases'][CASE]
    errors = [state.get('waiting'), *row.get('problems', [])]
    for key, call in state['agent_calls'].items():
        if call.get('receipt') and call['status'] != 'SUCCEEDED':
            receipt = read(verify(call['receipt'], step.root))
            errors.extend(f'{key}: {problem}' for problem in receipt.get('problems', []))
    return f"{row['status']}: " + ' '.join(filter(None, errors))


def build(folder, scene, state, prompt, proxy, seed, providers, progress, recipes=None, selected=None, fixed_camera=False):
    """Resolve the intent to a local motion or a checked Proxy Builder draft."""
    require(isinstance(prompt, str) and prompt.strip(), 'Inference needs a user request')
    agents = proxy_agents(providers.get('agents', {}))
    progress('Planner · Interpreting the request', .13)
    step = _Step(folder, scene, state, proxy, seed, recipes)
    config = step.config['proxy_builder']
    settings = proxy_builder.profile(agents, config)
    movement = _intent(step, prompt, agents, selected, fixed_camera)
    if movement:
        return scene, *movement
    while True:
        snapshot = step.store.snapshot()
        row = snapshot['cases'][CASE]
        if snapshot.get('waiting'):
            raise ValueError(_failure(step, snapshot))
        if row.get('proxy_build_acceptance'):
            accepted = sealed(read(verify(row['proxy_build_acceptance'])))
            evidence = sealed(read(verify(accepted['evidence'])))
            executable = read(verify(evidence['plan']))
            executable['identity_refs'] = step.identity_refs
            return (step.scene if snapshot.get('active_scene') else scene,
                    read(verify(evidence['case'])), executable)
        if row['status'] == 'CAPABILITY_PENDING':
            attempt = len(snapshot.get('capability_attempts', [])) + 1
            progress(f'Scene Builder · Building and verifying controls · Attempt {attempt}', .25)
            prior = step.scene
            capabilities.advance(step, agents, publish_revision=False)
            if step.scene is not prior:
                _migrate(step, prior)
            continue
        if row['status'] != 'PLANNED' or not proxy_builder.requested(row):
            raise ValueError(_failure(step, snapshot))
        attempt = len(row.get('proxy_build_attempts', [])) + 1
        progress(f'Proxy Builder · Checking the action · Attempt {attempt}', .29 if attempt > 1 else .20)
        proxy_builder._advance_case(step, CASE, settings, config)
