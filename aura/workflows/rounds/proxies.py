"""Round learning targets -> ordinary proxy batches -> verified video handoffs.

This coordinator owns A/B allocation and replenishment. Batch owns planning,
construction, scene changes, rendering and bounded repair; no agent is launched here.
"""
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
import time

from ...core import (HarnessError, Store, artifact, digest, file_lock, identifier, now, read, require,
                    seal, sealed, verify, write, write_new)
from ...proxy.testsets import comparison_case, overlap_reason, route_overview
from ...scene import freeze, load
from ..proxy import Batch, create as create_batch
from ..proxy import plan
from ..handoff import capture


# Continuation route B uses these content shares; ordinary batches retain environment defaults.
COMPLEX_CONTENT = {
    'camera_exploration': 20, 'human_environment': 20, 'human_object': 20,
    'animal_nature': 10, 'new_object': 10, 'physics': 10, 'scene_control': 10,
    'transition': 0,
}

CHALLENGES = {
    'camera_exploration': 'Combine travel, a reveal and a return or change of observation direction; keep the fast travel readable.',
    'human_environment': 'Connect approach, a supported action and departure or a visible state change; vary the observation direction.',
    'human_object': 'Use coordinated roles, supported contact and a completed outcome. Where feasible use two people or several interacting subjects, within the schema limit.',
    'animal_nature': 'Connect travel, a response and a changed final state. Where feasible show two animals or an animal responding to another subject; coarse limb movement is sufficient.',
    'new_object': 'Introduce referenced subjects with distinct roles and a changing spatial relationship; use more than one when their interaction adds a visible consequence.',
    'physics': 'Show an initial state, a force or contact, its response and settling; where supported connect more than one physical event.',
    'scene_control': 'Show a controlled assembly changing state, its attached or supported elements responding, and a clear final state.',
    'transition': 'Connect distinct regions with an intervening reveal and a readable final observation.',
}


def validate_agents(agents, builder):
    """Check the actual tool profile before admitting a production configuration."""
    from ...agents import AgentCall
    from ...agents.profiles import codex_options, runtime_paths
    from ..proxy.proxy_builder import profile
    require(agents.get('planner'), 'Configure the planner connection explicitly')
    settings = profile(agents, builder)
    require(settings['transport'] in ('codex', 'fixture'), 'Proxy production agents require Codex CLI')
    if settings['transport'] == 'codex':
        from ...agents.transport import _codex_binary
        call = AgentCall(role='proxy_builder', system='', prompt='', tools='Bash,Read,Write,Edit,Glob,Grep',
                         workspace=True)
        codex_options(call, settings)
        runtime_paths(call, settings, _codex_binary(settings.get('binary', 'codex')))


def configure_agents(current, agents, *, actor, evidence):
    """Amend execution connections only after active proxy work has drained."""
    require(actor and evidence.strip(), 'Agent configuration needs its actual authorization')
    folder = current.root / 'proxy-production'
    with file_lock(folder / '.serve.lock', blocking=False), current.store.transaction() as state:
        config = sealed(read(folder / 'config.json'))
        validate_agents(agents, config['proxy_builder'])
        previous = state.get('proxy_agent_execution')
        if previous and sealed(read(verify(previous)))['agents'] == agents:
            return verify(previous)
        rows = list((folder / 'agent-execution').glob('*.json'))
        path = folder / 'agent-execution' / f'{len(rows)+1:03d}.json'
        write_new(path, seal({'at': now(), 'agents': agents, 'actor': actor, 'evidence': evidence,
                             'policy': artifact(folder / 'config.json'), 'previous': previous}))
        state['proxy_agent_execution'] = artifact(path)
        current.store.event(state, 'PROXY_AGENTS_CONFIGURED', execution=artifact(path))
    return path


def target_batch_limits(current, config, state=None):
    """Read bound replenishment extensions without changing the frozen policy."""
    state = current.store.snapshot() if state is None else state
    limits = {}
    policy = artifact(current.root / 'proxy-production/config.json')
    for binding in state.get('proxy_replenishment_extensions', []):
        record = sealed(read(verify(binding)))
        require(record['policy'] == policy and record['actor'] and record['evidence'],
                'Replenishment extension has no matching policy or authorization evidence')
        require(type(record['max_batches']) is int, 'Invalid replenishment batch limit')
        for rid, request in record['requests'].items():
            require(request == artifact(current.root / 'proxy-requests' / (rid + '.json')),
                    'Replenishment extension belongs to another request')
            previous = limits.get(rid, config.get('max_target_batches'))
            require(record['previous_limits'][rid] == previous and previous is not None
                    and record['max_batches'] > previous, 'Invalid replenishment extension chain')
            limits[rid] = record['max_batches']
    return limits


def extend_replenishment(current, request_ids, *, max_batches, actor, evidence):
    """Record a bounded, authorized extension for unmet targets after the coordinator drains."""
    ids = sorted(set(request_ids))
    require(ids and actor and evidence.strip() and type(max_batches) is int,
            'Replenishment extension needs targets, an integer limit and actual authorization evidence')
    for rid in ids: identifier(rid)
    folder = current.root / 'proxy-production'
    with file_lock(folder / '.serve.lock', blocking=False), current.store.transaction() as state:
        require(not state.get('active_testset'), 'Frozen test inputs cannot request replenishment')
        config = sealed(read(folder / 'config.json'))
        requests = {rid: artifact(current.root / 'proxy-requests' / (rid + '.json')) for rid in ids}
        proposal = {'policy': artifact(folder / 'config.json'), 'requests': requests,
                    'max_batches': max_batches, 'actor': actor, 'evidence': evidence}
        for binding in state.get('proxy_replenishment_extensions', []):
            record = sealed(read(verify(binding)))
            if all(record.get(k) == v for k, v in proposal.items()): return verify(binding)
        limits = target_batch_limits(current, config, state)
        previous = {rid: limits.get(rid, config.get('max_target_batches')) for rid in ids}
        require(not set(ids).intersection(state['proxies']), 'Replenishment targets must remain unmet')
        require(all(limit is not None and max_batches > limit for limit in previous.values()),
                'Replenishment extension must increase a finite limit')
        record = {**proposal, 'previous_limits': previous}
        path = folder / 'replenishment-extensions' / (digest(record) + '.json')
        if path.exists():
            saved = sealed(read(path))
            require(all(saved.get(k) == v for k, v in record.items()), 'Unbound replenishment extension record')
        else:
            write_new(path, seal({**record, 'at': now()}))
        binding = artifact(path)
        state.setdefault('proxy_replenishment_extensions', []).append(binding)
        current.store.event(state, 'PROXY_REPLENISHMENT_EXTENDED', extension=binding)
    return path


def configure_workers(current, workers, *, actor, evidence):
    """Allocate per-route construction, compilation and rendering concurrency."""
    require(type(workers) is int and workers >= 2 and actor and evidence.strip(),
            'Allocate at least two builder workers and record the authorization')
    folder = current.root / 'proxy-production'
    require((folder / 'config.json').exists(), 'Configure proxy production first')
    with current.store.transaction() as state:
        previous = state.get('proxy_worker_execution')
        if previous and sealed(read(verify(previous)))['workers'] == workers:
            return verify(previous)
        path = folder / 'worker-execution' / f'{len(list((folder / "worker-execution").glob("*.json")))+1:03d}.json'
        write_new(path, seal({'at': now(), 'workers': workers, 'actor': actor, 'evidence': evidence,
                             'policy': artifact(folder / 'config.json'), 'previous': previous}))
        state['proxy_worker_execution'] = artifact(path)
        current.store.event(state, 'PROXY_WORKERS_CONFIGURED', execution=artifact(path))
    return path


def _workers(current, config, route):
    state = current.store.snapshot()
    binding = state.get('proxy_worker_execution')
    count = sealed(read(verify(binding)))['workers'] if binding else config['proxy_builder']['workers']
    admitted = Counter(entry['route'] for entry in state['proxies'].values())
    targets = {'A': len(state['sources']) * current.config['augmentation']['variants'],
               'B': current.config['complex_count']}
    allocation = current.root / 'test-allocation.json'
    if current.config.get('test_policy'):
        if not allocation.exists():
            return count // 2 + (count % 2 if route == 'B' else 0)
        value = sealed(read(allocation))
        targets['A'] += len(value['sources'])
        targets['B'] += value['complex_count']
    complete = {'A': state.get('diagnostics_complete', False) and admitted['A'] == targets['A'],
                'B': admitted['B'] == targets['B']}
    if complete[route]: return 0
    if complete['B' if route == 'A' else 'A']: return count
    return count // 2 + (count % 2 if route == 'B' else 0)


def _render_budget(current, route):
    from .produce import proxy_workers
    resources = current.video_resources()
    total = proxy_workers(resources.get("video_gpus"), resources)
    return total, max(1, total // 2 + (total % 2 if route == "B" else 0))


def _configure_batch_workers(current, config, batch, route):
    from ..proxy.proxy_builder import configure_workers as amend
    workers = _workers(current, config, route)
    if not workers: return  # A completed route can still be finalizing its page, without new work.
    records = batch.store.snapshot().get('proxy_builder_execution', [])
    actual = sealed(read(verify(records[-1])))['workers'] if records else batch.config['proxy_builder']['workers']
    if actual != workers:
        amend(batch, workers, actor='harness-round', reason='Apply the round builder worker allocation')
    if current.store.snapshot().get('proxy_worker_execution'):
        # Use an execution view; never mutate Store's sealed configuration.
        # Each CPU pool records its actual capacity when the phase starts.
        _, cap = _render_budget(current, route)
        batch.config = {**batch.config, 'compile_workers': workers, 'render_workers': min(workers, cap)}


def configure(current, spec, *, actor, evidence):
    """Activate proxy production with a frozen policy; leave the existing round inputs intact."""
    require(actor and evidence.strip(), 'Proxy policy needs its actual authorization')
    require(spec.get('agents', {}).get('planner'), 'Configure the planner connection explicitly')
    folder = current.root / 'proxy-production'
    with file_lock(folder / '.configure.lock'):
        path = folder / 'config.json'
        if path.exists():
            require(read(path)['spec_digest'] == digest(spec), 'Proxy production policy is already frozen')
            return path
        scene = load(spec['scene'], with_module=False)
        inputs = read(current.diagnostic_root / 'diagnostics.json')['inputs']
        require(scene.id == current.config['scene_id'], 'Proxy production must use the round scene')
        require(all(scene.proxy[k] == inputs[k] for k in ('frames', 'fps', 'size')),
                'Scene proxy geometry differs from the training protocol')
        shares = plan.ratios(spec['environment'], {'content': COMPLEX_CONTENT, **(spec.get('ratios') or {})})
        from ..proxy.proxy_builder import configuration
        builder = configuration(spec.get('proxy_builder'))
        require(builder['mode'] == 'adaptive', 'Learning objectives require the proxy builder')
        validate_agents(spec['agents'], builder)
        batch_options = deepcopy(spec.get('batch', {}))
        cap = spec.get('max_target_batches', 3 if current.config.get('test_policy') else None)
        require(cap is None or type(cap) is int and cap > 0, 'Positive target batch limit required')
        allowed = {'render_workers', 'compile_workers', 'subject_workers', 'plan_chunk', 'budgets',
                   'subject_profiles', 'person_identity_pool', 'library_rule', 'check_every', 'subject_observation'}
        require(set(batch_options) <= allowed, 'Unknown round batch option')
        # These two branches share the declared worker budget instead of each inheriting it.
        require(builder['workers'] >= 2, 'Allocate at least one builder worker to each route')
        from ...proxy.camera_metrics import policy as camera_policy
        binding = freeze(scene, folder)
        config = seal({'schema': 'worldharness-round-proxy-production-v1', 'spec_digest': digest(spec),
            'scene': binding, 'environment': spec['environment'], 'ratios': shares,
            'seed': spec.get('seed', 42), 'agents': spec['agents'], 'batch': batch_options,
            'max_target_batches': cap,
            'proxy_builder': builder, 'baseline': _baseline(current),
            **({'camera_exploration': camera_policy(spec['camera_exploration'])} if spec.get('camera_exploration') else {}),
            'authorization': {'actor': actor, 'evidence': evidence}, 'at': now()})
        write_new(path, config)
    return path


def _previous_cases(current):
    dataset = sealed(read(verify(current.config['parent_dataset'])))
    return [{'case_id': row['case_id'], 'case': artifact(Path(row['source']['export']).parents[2] /
            'cases' / row['source'].get('case_id', row['case_id']) / 'case.json')} for row in dataset['records']]


def exclusion_rows(current, *, exporting=False):
    rows = []
    for binding in current.config.get('exclusion_datasets', [current.config['parent_dataset']]):
        dataset = sealed(read(verify(binding)))
        for row in dataset['records']:
            source = row['source']
            rows.append({'case_id': row['case_id'], 'proxy': row['proxy'],
                         'case': artifact(Path(source['export']).parents[2] / 'cases' /
                                          source.get('case_id', row['case_id']) / 'case.json')})
    from ...scene.testsets import discover
    paths = [verify(current.config['testset']), *discover(current.config['scene_id'])]
    for path in dict.fromkeys(paths):
        manifest = sealed(read(path))
        if exporting and manifest.get('id') == current.config['id'] + '-tests':
            require(manifest.get('source_round') == artifact(current.root / 'continuation.json'),
                    'Registered test inputs belong to another round')
            continue  # Recover registration completed just before the round state commit.
        rows.extend(manifest['cases'])
    for binding in current.config.get('exclude_handoffs', []):
        path = verify(binding)
        products = sealed(read(path))['products']
        rows.append({k: artifact(verify(products[k], path.parent)) for k in ('case', 'proxy')})
    return rows


class DuplicateProxy(HarnessError):
    """A quality rejection that can be replenished, unlike a broken artifact."""
    def __init__(self, source, case_id, match):
        super().__init__(f'Proxy {match} overlap with {case_id}')
        self.details = {'reason': source, 'conflicts': [case_id], 'match': match}


def check_admission(current, case, proxy_hash, admitted):
    """Compare once under the submission lock, including the latest A/B winners."""
    candidate = comparison_case({**case, 'motion_exclusion': True})

    def check(row, source, root=None):
        other = current.routes.read(verify(row['case'], root), content_sha256=row['case']['sha256'])
        if candidate['case_id'] == other['case_id']:
            match = 'case_id'
        elif proxy_hash == (row.get('proxy') or {}).get('sha256'):
            match = 'media_sha256'
        else:
            match = overlap_reason(candidate, other)
        if match:
            raise DuplicateProxy(source, other['case_id'], match)

    for row in exclusion_rows(current):
        check(row, 'excluded_input_near_duplicate')
    for entry in admitted.values():
        path = verify(entry['handoff'])
        check(sealed(read(path))['products'], 'cross_branch_route_overlap', path.parent)


def camera_status(current):
    path = current.root / 'proxy-production/config.json'
    config = sealed(read(path)) if path.exists() else {}
    if not config.get('camera_exploration'): return None
    from ...proxy.camera_metrics import summarize
    rows = []
    for entry in current.store.snapshot()['proxies'].values():
        if entry['route'] != 'B': continue
        path = verify(entry['handoff'])
        case = read(verify(sealed(read(path))['products']['case'], path.parent))
        rows.append({'split': entry.get('split', 'train'), 'content': case['kind'],
                     'camera_metrics': entry['camera_metrics']})
    return summarize(rows, config['camera_exploration'])


def _source_content(case):
    """Translate case types produced by the first-round designer into batch slots."""
    kind = case["kind"]
    if kind == "subject":
        from ...scene.subjects import ANIMAL_KINDS
        declared = {s["kind"] for s in case.get("introduced_subjects", [])}
        subject = case.get("subject")
        if "person" in declared or subject == "person":
            return "human_environment"
        if "animal" in declared or subject in ANIMAL_KINDS:
            return "animal_nature"
        return "new_object"
    return {"camera": "camera_exploration", "environment": "camera_exploration",
            "joint": "scene_control", "boundary": "transition",
            "dynamics": "physics", "human": "human_environment"}.get(kind, kind)


def _baseline(current):
    """Small measurable reference for planning harder cases, without video traces in prompts."""
    import numpy as np
    rows = defaultdict(list)
    for entry in _previous_cases(current):
        case = read(verify(entry['case']))
        camera = case['camera']
        eye = np.asarray([k[1] for k in camera['eye']])
        rows[_source_content(case)].append({'camera_path_m': float(np.linalg.norm(np.diff(eye, axis=0), axis=1).sum()),
            'action_events': len(case.get('action_events', [])),
            'introduced_subjects': len(case.get('introduced_subjects', case.get('motion_subjects', [])))})
    return {kind: {'count': len(items), 'median': {k: round(float(np.median([r[k] for r in items])), 3)
            for k in items[0]}} for kind, items in rows.items()}


def _purpose_objective(objective, request):
    """The held-out contract preserves a weakness, not the source's exact action script."""
    value = deepcopy(objective)
    if request['route'] != 'A' or request.get('split') != 'test':
        return value
    value['goal'] = 'Create a held-out variation of the diagnosed weak capability with a substantively different executable arrangement.'
    value['acceptance'] = [
        'Preserve the diagnosed weak capability and the evidence needed to assess it, not the exact source action script.',
        'Change a causal dependency, contact/support relation, ownership transition or ordered action phases. For camera-only tasks, change the observed spatial relationship or reveal/revisit structure.',
        'Changing only camera, identity, color, speed, motion distance/scale or minor coordinates does not create an independent test variation.',
        'Keep the intended weak capability observable in the executed proxy and explain the substantive variation in the shot objective.']
    value.setdefault('context', {}).update(split='test', variation_contract='weak_capability_with_distinct_action_structure',
        source_intent_role='capability_reference_and_exclusion_not_action_template')
    return value


def _target_view(current, request_id, state=None):
    identifier(request_id)
    path = current.root / 'proxy-production/targets' / (request_id + '.json')
    value, binding = sealed(read(path)), artifact(path)
    state = current.store.snapshot() if state is None else state
    for revision in state.get('proxy_target_revisions', []):
        record = sealed(read(verify(revision)))
        if record['request_id'] != request_id: continue
        require(record['previous_target'] == binding, 'Planning target revision chain changed')
        value = seal({**{k: v for k, v in value.items() if k != 'sha256'},
                      'content': record['content'], 'objective': record['objective']})
        binding = revision
    return value, binding


def resolved_target(current, request_id):
    """One effective planning target, with immutable earlier targets retained."""
    return _target_view(current, request_id)[0]


def record_target_findings(current, request_id, *, guidance, findings, actor, evidence):
    """Append bound planning feedback without changing the learning goal or content quota."""
    identifier(request_id)
    require(actor and evidence.strip() and guidance.strip() and findings,
            'Target feedback needs accountable guidance and bound findings')
    proofs = [artifact(verify(binding)) for binding in findings]
    proposal = {'kind': 'target_findings', 'request_id': request_id, 'guidance': guidance,
                'findings': proofs, 'actor': actor, 'evidence': evidence}
    folder = current.root / 'proxy-production'
    with file_lock(folder / '.serve.lock', blocking=False), current.store.transaction() as state:
        require(not state.get('active_testset'), 'Frozen test inputs cannot change planning targets')
        for binding in state.get('proxy_target_revisions', []):
            saved = sealed(read(verify(binding)))
            if all(saved.get(k) == v for k, v in proposal.items()): return verify(binding)
        require(request_id not in state['proxies'], 'Accepted test inputs cannot change planning targets')
        target, previous = _target_view(current, request_id, state)
        objective = deepcopy(target['objective'])
        objective.setdefault('context', {}).setdefault('coordinator_findings', []).append(
            {'guidance': guidance, 'findings': proofs})
        record = {**proposal, 'previous_target': previous, 'content': target['content'], 'objective': objective}
        path = folder / 'target-revisions' / (digest(record) + '.json')
        if path.exists():
            saved = sealed(read(path))
            require(all(saved.get(k) == v for k, v in record.items()), 'Unbound target feedback record')
        else:
            write_new(path, seal({**record, 'at': now()}))
        binding = artifact(path)
        state.setdefault('proxy_target_revisions', []).append(binding)
        current.store.event(state, 'TARGET_FINDINGS_RECORDED', revision=binding)
    return path


def replace_unavailable_capability(current, request_id, content, *, actor, evidence, findings):
    """Plan a supported complex test before generation, explicitly retaining the capability gap."""
    identifier(request_id)
    require(content in plan.CONTENT and content != 'camera_exploration' and actor and evidence.strip() and findings,
            'Capability replacement needs a non-exploration content, authorization and bound findings')
    proofs = [artifact(verify(binding)) for binding in findings]
    folder = current.root / 'proxy-production'
    with file_lock(folder / '.serve.lock', blocking=False), current.store.transaction() as state:
        require(not state.get('active_testset'), 'Frozen test inputs cannot change planning targets')
        for binding in state.get('proxy_target_revisions', []):
            saved = sealed(read(verify(binding)))
            if all(saved.get(k) == v for k, v in {'request_id': request_id, 'content': content,
                    'actor': actor, 'evidence': evidence, 'findings': proofs}.items()): return verify(binding)
        require(request_id not in state['proxies'], 'Accepted test inputs cannot change planning targets')
        target, previous = _target_view(current, request_id, state)
        require(target['route'] == 'B' and target['split'] == 'test' and target['content'] != 'camera_exploration',
                'Only unmet non-exploration complex tests can replace an unavailable capability')
        require(content != target['content'], 'Capability replacement must change the unavailable content')
        request = sealed(read(verify(target['request'])))
        config = sealed(read(folder / 'config.json'))
        objective = _objective(current, request, content, config['baseline'])
        objective['acceptance'].append('Use at least three observable phases with a causal dependency, '
            'ownership or support change and a clear final state. Camera or identity changes alone '
            'do not establish a distinct complex interaction.')
        objective['context']['unavailable_capability'] = {'content': target['content'], 'findings': proofs}
        record = {'request_id': request_id, 'previous_target': previous, 'requested_content': target['content'],
                  'content': content, 'objective': objective, 'actor': actor, 'evidence': evidence, 'findings': proofs}
        path = folder / 'target-revisions' / (digest(record) + '.json')
        if path.exists():
            saved = sealed(read(path))
            require(all(saved.get(k) == v for k, v in record.items()), 'Unbound planning target revision')
        else: write_new(path, seal({**record, 'at': now()}))
        binding = artifact(path)
        state.setdefault('proxy_target_revisions', []).append(binding)
        current.store.event(state, 'UNAVAILABLE_TEST_CAPABILITY_REPLACED', revision=binding)
    return path


def capability_gaps(current):
    return [{**{k: record[k] for k in ('request_id', 'requested_content', 'content', 'evidence', 'findings')},
             'revision': binding}
            for binding in current.store.snapshot().get('proxy_target_revisions', [])
            for record in [sealed(read(verify(binding)))] if record.get('kind') != 'target_findings']


def _objective(current, request, content, baseline):
    round_context = {'route': request['route'], 'round': request.get('round'),
                     'comparison_dataset': current.config.get('parent_dataset'),
                     'comparison_basis': 'immediately_previous_round_training_data'}
    if request['route'] == 'A':
        source = read(verify(request['source']['case']))
        binding = request['diagnosis']['outcome']
        outcome = read(verify(binding, None if Path(binding['path']).is_absolute() else current.diagnostic_root / 'evaluation'))
        weak = {k: {'score': v['score'], 'reason': v['reason']}
                for k, v in outcome['dimensions'].items() if v['score'] < current.config['augmentation']['threshold']}
        protocol = read(current.diagnostic_root / 'evaluation/evaluation.json')['scoring']['cases'][request['parent']]
        return _purpose_objective({'goal': 'Create a distinct executable variation of the diagnosed capability, preserving its learning target.',
            'acceptance': ['Keep the required participants and observable action/state completion from the source intent.',
                           'Make the diagnosed weak capabilities clearly observable throughout the relevant phases.',
                           'Use a distinct camera route and action arrangement, not a timing or identity-only duplicate.'],
            'context': {**round_context, 'source': request['source']['case'], 'variant': request['variant'],
                        'source_intent': protocol['intent'], 'source_route': route_overview([source])[0],
                        'source_environment_choice': source.get('environment_choice'),
                        'weak_dimensions': weak, 'defects': outcome.get('defects', [])}}, request)
    context = {**round_context, 'challenge': CHALLENGES[content], 'baseline': baseline,
               'variation': request['id'], 'reference_policy': 'Each introduced subject requires its own identity image.'}
    if content == 'camera_exploration':
        distance = baseline.get(content, {}).get('median', {}).get('camera_path_m', 0)
        context['sampling_profile'] = {'kind': 'camera_revisit', 'min_path_m': max(2., round(distance * 1.1, 3))}
    return {'goal': 'Create a more demanding, feasible example: ' + CHALLENGES[content],
        'acceptance': ['Show at least three connected phases with an observable initial state, transition and final state.',
                       'Demonstrate the assigned challenge with concrete motion/contact/timing evidence in the proxy checks.',
                       'Identify one measurable increase over the immediately previous round: route complexity, action stages, interacting participants, contacts or controlled state changes.',
                       'Keep the intended subjects and interaction visible; difficulty must preserve executable geometry.'],
        'context': context}


def targets(current, config):
    """Allocate B once globally; admit A incrementally without rounding each replacement cohort."""
    root = current.root / 'proxy-production/targets'
    b_slots = plan.allocate(current.config['complex_count'], config['ratios'], seed=config['seed']) \
        if current.config['complex_count'] else []
    b_content = {f'B-{i:04d}': slot['content'] for i, slot in enumerate(b_slots, 1)}
    allocation = current.root / 'test-allocation.json'
    if allocation.exists():
        policy = current.config['test_policy']
        count = read(allocation)['complex_count']
        other = plan.allocate(count - policy['camera_count'], {**config['ratios'], 'content': policy['complex_content']}, seed=config['seed']) if count > policy['camera_count'] else []
        contents = ['camera_exploration'] * policy['camera_count'] + [s['content'] for s in other]
        b_content.update({f'B-test-{i:04d}': c for i, c in enumerate(contents, 1)})
    camera_ids = {split: [k for k, v in b_content.items() if v == 'camera_exploration' and ('test' if k.startswith('B-test-') else 'train') == split]
                  for split in ('train', 'test')}
    brisk_ids = {rid for ids in camera_ids.values() for rid in ids[:(len(ids) + 1) // 2]}
    rows = {}
    for path in sorted((current.root / 'proxy-requests').glob('*.json')):
        request = sealed(read(path))
        target = root / path.name
        if not target.exists():
            content = (_source_content(read(verify(request['source']['case']))) if request['route'] == 'A'
                       else b_content[request['id']])
            require(content in plan.CONTENT, 'Source content has no planner slot')
            objective = _objective(current, request, content, config['baseline'])
            split = request.get('split', 'train')
            brisk = request['id'] in brisk_ids
            if request['route'] == 'B' and content == 'camera_exploration' and config.get('camera_exploration'):
                objective['context']['camera_time_policy'] = config['camera_exploration']
                brisk = request['id'] in camera_ids[split][:config['camera_exploration']['brisk_count']]
                objective['context'].pop('sampling_profile', None)
                count = len(camera_ids[split])
                fast_count = min(config['camera_exploration']['brisk_count'], count)
                shares = config['camera_exploration']['shares']
                fast_share = max(config['camera_exploration']['brisk_fraction'], shares['fast'])
                brisk_shares = (dict(shares) if fast_share == shares['fast'] else
                                {k: (fast_share if k == 'fast' else v * (1-fast_share) / (1-shares['fast']))
                                 for k, v in shares.items()})
                assigned = (brisk_shares if brisk else
                            {k: (count*v-fast_count*brisk_shares[k]) / (count-fast_count) for k, v in shares.items()})
                require(all(0 <= v <= 1 for v in assigned.values()), 'Exploration count cannot satisfy the brisk time allocation')
                objective['context']['assigned_camera_time_shares'] = assigned
                objective['context']['camera_motion_goal'] = ('look_back', 'arc', 'revisit', 'lateral')[camera_ids[split].index(request['id']) % 4]
            write_new(target, seal({'request': artifact(path), 'id': request['id'], 'route': request['route'],
                'parent': request.get('parent'), 'content': content, 'split': split,
                'motion_exclusion': True, 'brisk': brisk, 'objective': objective}))
        rows[request['id']] = resolved_target(current, request['id'])
    return rows


def _cohorts(current):
    return [sealed(read(p)) for p in sorted((current.root / 'proxy-production/cohorts').glob('*.json'))]


def _next_cohort(remaining, cohorts, capacity):
    """Keep sibling variants together without letting one difficult source starve later work."""
    attempts = Counter(rid for cohort in cohorts for rid in cohort['assignments'].values())
    groups = defaultdict(list)
    for row in remaining:
        groups[(row.get('split', 'train'), row.get('parent') or row['id'])].append(row)
    ordered = sorted(groups.values(), key=lambda rows: (min(attempts[r['id']] for r in rows), rows[0]['id']))
    selected = []
    for rows in ordered:
        if selected and rows[0].get('split', 'train') != selected[0].get('split', 'train'): continue
        if selected and len(selected) + len(rows) > capacity:
            break
        selected.extend(rows)
        if len(selected) >= capacity:
            break
    return selected


def _previous_attempts(current, requests):
    """Carry the latest rejected implementation across a bounded batch boundary."""
    remaining = {r['id'] for r in requests}
    previous = {}
    for cohort in reversed(_cohorts(current)):
        matches = {cid: rid for cid, rid in cohort['assignments'].items() if rid in remaining}
        if not matches:
            continue
        state = Store(verify(cohort['batch']).parent, config='batch.json').snapshot()
        require(state['stage'] == 'DONE', 'Replenishment requires the preceding batch to finish')
        for cid, rid in matches.items():
            row = state['cases'].get(cid, {})
            rejected = current.root / 'proxy-production/rejected' / (cid + '.json')
            rejection = sealed(read(rejected)) if rejected.exists() else None
            previous[rid] = {'batch': cohort['batch'], 'case_id': cid, 'status': row.get('status'),
                'story': row.get('plan', {}).get('story'),
                'construction': row.get('plan', {}).get('construction'),
                'findings': row.get('problems', []), 'admission_rejection': rejection}
            remaining.remove(rid)
        if not remaining:
            break
    return previous


def _new_batch(current, config, rows, route):
    """Only unfilled targets get another bounded batch; accepted proxies are never reproduced."""
    number = len(_cohorts(current)) + 1
    name = f'{current.config["id"]}-{route.lower()}-{number:03d}'
    prefix = name + '-'
    seed = config['seed'] + number * 1009
    shares = {**config['ratios'], 'content': dict(Counter(r['content'] for r in rows))}
    queues = defaultdict(list)
    for row in rows: queues[row['content']].append(row)
    assignment = {}
    requirements = {}
    previous = _previous_attempts(current, rows)
    for slot in plan.allocate(len(rows), shares, seed=seed, prefix=prefix):
        row = queues[slot['content']].pop(0)
        assignment[slot['id']] = row['id']
        objective = _purpose_objective(row['objective'], row)
        if row['id'] in previous:
            objective.setdefault('context', {})['previous_proxy_attempt'] = previous[row['id']]
        requirements[slot['id']] = {'objective': objective}
        if row['route'] == 'B' and row['content'] == 'camera_exploration':
            requirements[slot['id']]['speed_profile'] = 'brisk' if row.get('brisk') else 'balanced'
    excluded = exclusion_rows(current)
    for entry in current.store.snapshot()['proxies'].values():
        handoff = verify(entry['handoff'])
        products = sealed(read(handoff))['products']
        excluded.append({'case_id': entry['case_id'], 'case': artifact(verify(products['case'], handoff.parent))})
    exclusion = current.root / 'proxy-production/exclusions' / (name + '.json')
    if not exclusion.exists(): write_new(exclusion, seal({'cases': excluded}))
    from ..proxy import batches_root
    batch_root = batches_root() / name
    if not (batch_root / 'batch.json').exists():
        workers = _workers(current, config, route)
        _, cap = _render_budget(current, route)
        options = {'compile_workers': min(2, workers), 'subject_workers': min(2, workers),
                   'plan_chunk': 8, **config['batch']}
        requested = options.get('render_workers', 'auto')
        options['render_workers'] = cap if requested == 'auto' else min(requested, cap)
        if current.config.get('test_policy'): options.setdefault('subject_observation', {})
        create_batch(name, scene=current.root / 'proxy-production/inputs/scene', environment=config['environment'],
            count=len(rows), seed=seed, ratios=shares, case_prefix=prefix, planning_mode='hybrid',
            split=rows[0].get('split', 'train'), testset_owner='round',
            test_difficulty='hard' if current.config.get('test_policy') else None,
            motion_exclusion=True,
            camera_exploration=config.get('camera_exploration'),
            slot_requirements=requirements, honor_scene_required=False,
            planning_task='augmentation' if route == 'A' else 'generation',
            proxy_builder={**config['proxy_builder'], 'workers': workers},
            holdouts=[verify(current.config['testset']), exclusion], exclude_batches=[],
            authorization=config['authorization'],
            planning_notes='Assigned slot objectives are authoritative. Preserve their learning target and acceptance. '
                'Plan distinct routes across the entire batch. Existing routes provide exclusions, not mandatory coverage. '
                'When previous_proxy_attempt is supplied, resolve its concrete findings; do not repeat a rejected '
                'mechanism or impose reference-image appearance as a proxy geometry requirement.',
            **options)
    record = seal({'batch': artifact(batch_root / 'batch.json'), 'route': route, 'assignments': assignment})
    write_new(current.root / 'proxy-production/cohorts' / f'{number:04d}.json', record)
    return record


def _harvest(current, cohort):
    batch = Store(verify(cohort['batch']).parent, config='batch.json')
    # A full render pass owns acceptance; do not race an in-flight repair/adoption.
    state = batch.snapshot()
    if state['stage'] not in ('PAGE', 'DONE'): return
    with file_lock(current.root / 'proxy-production/.harvest.lock'):
        admitted = current.store.snapshot()['proxies']
        worker = None
        for cid, request_id in cohort['assignments'].items():
            if request_id in admitted: continue
            row = state['cases'].get(cid, {})
            if row.get('status') != 'READY': continue
            case_path = batch.root / row['folder'] / 'render/cases' / cid / 'case.json'
            from .testsets import is_rejected
            binding = artifact(case_path)
            if is_rejected(current, cid, binding['sha256']):
                continue
            if worker is None:
                require(batch.config.get('scene') or batch.config.get('fixture'), 'Missing frozen batch scene')
                worker = Batch(batch.root)
            handoff = capture(batch.root, row, cid, current.root / 'proxy-production/handoffs' / cid,
                actor='round', evidence=current.config['authorization'] + ' (automatic admission without user review)',
                scope='continuation' if batch.config.get('scene') else 'selected_proxy_pilot', batch=worker)
            try:
                current.submit_proxy(request_id, handoff)
            except DuplicateProxy as error:
                # Keep the target unfilled. The next cohort receives the winner as an exclusion.
                path = current.root / 'proxy-production/rejected' / (cid + '.json')
                write_new(path, seal({'case': binding, 'request': request_id, **error.details,
                    'requirement': 'Use an independent camera route and executable action arrangement.'}))


def status(current):
    path = current.root / 'proxy-production/config.json'
    if not path.exists(): return {'enabled': False, 'batches': []}
    batches = []
    for cohort in _cohorts(current):
        store = Store(verify(cohort['batch']).parent, config='batch.json')
        state = store.snapshot()
        batches.append({'route': cohort['route'], 'batch': store.config['id'], 'stage': state['stage'],
            'ready_count': sum(r['status'] == 'READY' for r in state['cases'].values()),
            'target_count': store.config['count'], 'waiting': state.get('waiting'), 'page': state.get('page')})
    return {'enabled': True, 'policy': artifact(path), 'batches': batches,
            'capability_gaps': capability_gaps(current),
            'target_batch_limits': target_batch_limits(current, sealed(read(path))),
            'stop_requested': (path.parent / 'STOP').exists(),
            'camera_statistics': camera_status(current),
            'builder_workers': {route: _workers(current, sealed(read(path)), route) for route in ('A', 'B')},
            'agent_execution': current.store.snapshot().get('proxy_agent_execution')}


def _advance(current, cohort, batch, agents):
    """Keep expensive capture in its route lane, including during a graceful drain."""
    from contextlib import nullcontext
    rendering = batch.store.snapshot()["stage"] == "RENDER"
    single = rendering and _render_budget(current, cohort["route"])[0] == 1
    with file_lock(current.root / ".render.lock") if single else nullcontext():
        status = batch.advance(agents=agents, providers=current.config['providers'], max_steps=1)
        # A supervisor poll must not spend the next image attempt after a service failure.
        if status['stage'] in ('PLAN', 'SUBJECTS', 'BLOCKED'):
            require(not status.get('waiting'), status.get('waiting'))
    _harvest(current, cohort)


def serve(root, interval=5):
    """Two independent batch lanes, bounded builder pools, and a single admission authority."""
    from .continuation import Continuation
    current = Continuation(root)
    folder = current.root / 'proxy-production'
    config = sealed(read(folder / 'config.json'))
    with file_lock(folder / '.serve.lock', blocking=False), ThreadPoolExecutor(2) as pool:
        execution = current.store.snapshot().get('proxy_agent_execution')
        agents = sealed(read(verify(execution)))['agents'] if execution else config['agents']
        validate_agents(agents, config['proxy_builder'])
        active = {}
        batches = {}
        while not (folder / 'STOP').exists():
            for route, (cohort, future) in list(active.items()):
                if future.done():
                    future.result()  # Do not disguise infrastructure failure as a quality rejection.
                    path = verify(cohort['batch']).parent
                    if batches[path].store.snapshot()['stage'] == 'DONE': batches.pop(path)
                    del active[route]
            all_targets = targets(current, config)
            limits = target_batch_limits(current, config)
            for route in ('A', 'B'):
                if route in active: continue
                cohorts = [c for c in _cohorts(current) if c['route'] == route]
                cohort = next((c for c in cohorts if Store(verify(c['batch']).parent, config='batch.json').snapshot()['stage'] != 'DONE'), None)
                if cohort:
                    path = verify(cohort['batch']).parent
                    if path not in batches: batches[path] = Batch(path)
                    batch = batches[path]
                    if batch.store.snapshot()['stage'] == 'BLOCKED': continue
                else:
                    admitted = current.store.snapshot()['proxies']
                    remaining = [r for rid, r in all_targets.items() if r['route'] == route and rid not in admitted]
                    if not remaining: continue
                    cap = config.get('max_target_batches')
                    attempts = Counter(rid for c in cohorts for rid in c['assignments'].values())
                    capped = [r['id'] for r in remaining if limits.get(r['id'], cap) is not None
                              and attempts[r['id']] >= limits.get(r['id'], cap)]
                    if capped:
                        write(folder / 'progress.json', {**status(current), 'at': now(), 'unfilled_targets': capped,
                              'reason': 'proxy_target_batch_limit'})
                        require(False, 'Proxy capability targets remain unfilled after the configured batch limit: ' + ', '.join(capped))
                    capacity = max(config['batch'].get('plan_chunk', 8), _workers(current, config, route))
                    remaining = _next_cohort(remaining, cohorts, capacity)
                    cohort = _new_batch(current, config, remaining, route)
                    batch = Batch(verify(cohort['batch']).parent)
                    batches[batch.root] = batch
                _configure_batch_workers(current, config, batch, route)
                active[route] = (cohort, pool.submit(_advance, current, cohort, batch, agents))
            state = current.store.snapshot()
            published = not current.config.get("test_policy") or state.get("published_request_count") == len(all_targets)
            if published and state.get('diagnostics_complete') and len(state['proxies']) == len(all_targets) and not active:
                if current.config.get('test_policy'):
                    from .testsets import export
                    testset = export(current)
                    measured = camera_status(current)
                    require(testset is not None, 'Test inputs incomplete or exploration camera quota has a shortfall; inspect progress')
                    require(not measured or not measured['train']['cases'] or measured['train']['complete'],
                            'Training exploration camera quota has a shortfall; inspect progress')
                if not (folder / 'complete.json').exists():
                    write_new(folder / 'complete.json', {'at': now(), 'accepted': len(all_targets)})
                return
            write(folder / 'progress.json', {**status(current), 'at': now()})
            if active:
                wait([future for _, future in active.values()], timeout=interval, return_when=FIRST_COMPLETED)
            else:
                time.sleep(interval)
        # Drain includes admission, and must still surface an in-flight phase failure.
        for _, future in active.values():
            future.result()
