"""Round-owned split quotas and frozen test inputs, using the ordinary proxy coordinator."""
from collections import defaultdict
from ...contracts.input_rules import schema_name
from copy import deepcopy
from pathlib import Path

from ...core import artifact, file_lock, initial_state, read, require, seal, sealed, verify, write_new


def configuration(value):
    result = {'schema': 'worldharness-round-test-policy', 'weak_count': 10, 'complex_count': 10,
              'weak_shortfall': 'transfer_to_complex', 'camera_count': 3,
              'complex_content': {'human_environment': 2, 'human_object': 1, 'animal_nature': 1,
                                  'new_object': 1, 'physics': 1, 'scene_control': 1},
              **value}
    result['schema'] = schema_name(result['schema'])
    require(result['schema'] == 'worldharness-round-test-policy', 'Unknown test policy')
    require(all(type(result[k]) is int and result[k] >= 0 for k in ('weak_count', 'complex_count', 'camera_count')),
            'Test quotas must be nonnegative integers')
    require(result['weak_count'] + result['complex_count'] > 0 and result['camera_count'] <= result['complex_count'],
            'Invalid total or exploration test quota')
    require(result['weak_shortfall'] in ('report', 'transfer_to_complex'), 'Unknown weak-source shortage rule')
    return result


def stratified_sources(sources, cases, count, diagnostic_root):
    strata = defaultdict(list)
    for cid, source in sorted(sources.items(), key=lambda item: (item[1]['score'], item[0])):
        binding = source['outcome']
        outcome = sealed(read(verify(binding, None if Path(binding['path']).is_absolute() else diagnostic_root / 'evaluation')))
        dimensions = outcome.get('dimensions', {})
        weakest = min(dimensions, key=lambda k: dimensions[k]['score']) if dimensions else 'unknown'
        content = read(verify(cases[cid]['case']))['kind']
        strata[(weakest, content)].append(cid)
    selected = []
    while len(selected) < count and any(strata.values()):
        for key in sorted(strata):
            if strata[key] and len(selected) < count:
                selected.append(strata[key].pop(0))
    return selected


def split_requests(current, requests, common, cases):
    policy = current.config.get('test_policy')
    if not policy:
        return requests
    state = current.store.snapshot()
    # Freeze A's family membership before planning any of its training or test variants.
    if not state.get('diagnostics_complete'):
        return [{**r, 'split': 'train', 'motion_exclusion': True} for r in requests if r['route'] == 'B']
    selected = stratified_sources(state['sources'], cases, policy['weak_count'], current.diagnostic_root)
    shortage = policy['weak_count'] - len(selected)
    allocation = seal({'policy': policy, 'sources': selected, 'weak_shortfall': shortage,
                       'complex_count': policy['complex_count'] + (shortage if policy['weak_shortfall'] == 'transfer_to_complex' else 0),
                       'interpretation': 'new_variants_of_diagnosed_weak_capabilities',
                       'timing': current.config.get('test_timing', 'before_training')})
    path = current.root / 'test-allocation.json'
    if path.exists():
        require(sealed(read(path)) == allocation, 'Frozen training/test allocation changed')
    else:
        write_new(path, allocation)
    for r in requests:
        r.update(split='train', motion_exclusion=True)
    for cid in selected:
        requests.append({**common, 'id': f'A-{cid}-test', 'route': 'A', 'parent': cid,
                         'variant': current.config['augmentation']['variants'] + 1, 'split': 'test', 'motion_exclusion': True,
                         'source': cases[cid], 'diagnosis': state['sources'][cid],
                         'objective': 'New held-out variation of the same diagnosed weakness; alter executable action arrangement, not identity, color, speed or minor offsets.'})
    for i in range(1, allocation['complex_count'] + 1):
        requests.append({**common, 'id': f'B-test-{i:04d}', 'route': 'B', 'split': 'test', 'motion_exclusion': True,
                         'objective': 'Independent complex evaluation input, outside the training quota.'})
    return requests


def create_supplement(round_id, source_round, *, test_policy, proxy_production, authorization,
                      timing="post_training_supplement"):
    """Create independent test inputs after training, or alongside explicitly allocated training."""
    from .continuation import Continuation
    from ...core.paths import rounds_root
    from ...core import identifier
    old = Continuation(source_round)
    state = old.store.snapshot()
    root = rounds_root() / identifier(round_id)
    require(timing in ('before_training_supplement', 'post_training_supplement', 'during_training_supplement'),
            'Unknown supplement timing')
    require(state.get('diagnostics_complete'), 'Completed diagnostics required')
    require(str(authorization).strip(), 'Supplement needs actual authorization')
    before = timing == 'before_training_supplement'
    if before:
        require((old.root / 'proxy-production/complete.json').exists(), 'Frozen proxy production required')
        scope = artifact(old.root / 'proxy-production/complete.json')
        request = seal({'test_policy': configuration(test_policy), 'proxy_production': proxy_production,
                        'authorization': authorization, 'source_round': artifact(old.root / 'continuation.json'),
                        'source_proxy_scope': scope,
                        'exclude_handoffs': [r['handoff'] for r in state['proxies'].values()]})
        with file_lock(root / '.create.lock'):
            if (root / 'continuation.json').exists():
                saved = sealed(read(root / 'continuation.json'))
                require(saved.get('pretraining_request') == request, 'Supplement configuration changed')
                return root
        require(not state.get('experiment'), 'Pretraining supplement must precede the allocated experiment')
    else:
        require(state.get('experiment') and state.get('dataset'),
                'Completed diagnostics and a frozen experiment and dataset required')
        experiment = verify(state['experiment']).parent
    if timing == 'post_training_supplement':
        require(read(experiment / 'train-latest.json')['returncode'] == 0, 'Supplement requires completed training')
    elif timing == 'during_training_supplement':
        receipt = experiment / 'train-latest.json'
        resumed_after_training = ((root / 'continuation.json').exists() and state['stage'] == 'DONE'
                                  and receipt.exists() and read(receipt).get('returncode') == 0)
        require(state['stage'] == 'TRAINING' or resumed_after_training,
                'Concurrent supplement requires an allocated training experiment')
        require(not receipt.exists() or read(receipt).get('returncode') in (None, 0),
                'Inspect failed training before preparing concurrent test inputs')
    config = deepcopy(old.config)
    config.pop('sha256', None)
    config.update(id=round_id, authorization=authorization, purpose='supplementary_test_inputs', resources={},
                  test_policy=configuration(test_policy), test_timing=timing, complex_count=0,
                  diagnostic_source=artifact(old.diagnostic_root / 'diagnostics.json'),
                  diagnostic_ranking=artifact(old.diagnostic_root / 'evaluation/ranking.json'),
                  source_round=artifact(old.root / 'continuation.json'), source_experiment=state['experiment'],
                  exclusion_datasets=[old.config['parent_dataset']] + ([state['dataset']] if state.get('dataset') else []),
                  exclude_handoffs=[r['handoff'] for r in state['proxies'].values()])
    if before:
        config.update(pretraining_request=request, source_proxy_scope=scope)
    config['augmentation'] = {**config['augmentation'], 'variants': 0}
    with file_lock(root / '.create.lock'):
        if (root / 'continuation.json').exists():
            saved = sealed(read(root / 'continuation.json'))
            comparable = {k: v for k, v in saved.items() if k != 'sha256'}
            comparable['test_policy'] = configuration(comparable['test_policy'])
            require(comparable == config, 'Supplement configuration changed')
        else:
            write_new(root / 'continuation.json', seal(config))
            write_new(root / 'state.json', {**initial_state(), 'stage': 'DIAGNOSTICS', 'sources': {},
                'proxies': {}, 'controllers': [], 'dataset': None, 'experiment': None})
    current = Continuation(root)
    current.refresh()
    from .proxies import configure
    configure(current, proxy_production, actor='user', evidence=authorization)
    return root


def is_rejected(current, case_id, case_sha256):
    path = current.root / 'proxy-production/rejected' / (case_id + '.json')
    return path.exists() and sealed(read(path))['case']['sha256'] == case_sha256


def export(current):
    with file_lock(current.root / '.submit.lock'):
        return _export(current)


def _export(current):
    """Freeze the complete accepted test split only; retain trajectory and acceptance evidence."""
    from ...proxy.testsets import assert_disjoint, validate
    from ...scene.testsets import register
    requests = [sealed(read(p)) for p in sorted((current.root / 'proxy-requests').glob('*.json'))]
    wanted = [r for r in requests if r.get('split') == 'test']
    state = current.store.snapshot()
    if not state.get('diagnostics_complete') or not wanted or any(r['id'] not in state['proxies'] for r in wanted):
        return None
    if state.get('active_testset'):
        return verify(state['active_testset'])
    from .proxies import camera_status, capability_gaps, exclusion_rows, resolved_target
    measured = camera_status(current)
    if measured and measured['test']['cases'] and not measured['test']['complete']:
        return None
    rows = []
    for request in wanted:
        entry = state['proxies'][request['id']]
        handoff = verify(entry['handoff']); value = sealed(read(handoff)); products = value['products']
        case = read(verify(products['case'], handoff.parent))
        require(not is_rejected(current, case['case_id'], products['case']['sha256']),
                'Rejected test input remains active; replay pre-freeze revalidation')
        target = resolved_target(current, request['id'])
        groups = {'route': request['route'], 'content': case['kind']}
        weak = target['objective'].get('context', {}).get('weak_dimensions', {})
        if weak: groups['weak_dimension'] = min(weak, key=lambda k: weak[k]['score'])
        rows.append({'case_id': case['case_id'], 'kind': case['kind'], 'difficulty': 'hard', 'split': 'test',
                     **{k: artifact(verify(products[k], handoff.parent)) for k in ('case', 'proxy', 'trace', 'controls', 'proxy_check')},
                     'condition': {'prompt': '', 'references': [{'subject_id': sid, 'role': 'subject_identity',
                        'reference': artifact(verify(ref['identity'], handoff.parent))} for sid, ref in value.get('subject_references', {}).items()]},
                     'groups': groups, 'complexity_target': target['objective'],
                     'parent': request.get('parent'), 'variant': request.get('variant'),
                     'source_case': request.get('source', {}).get('case'), 'weaknesses': weak,
                     'request': entry['request'], 'handoff': entry['handoff'],
                     'camera_metrics': entry['camera_metrics'], 'motion_exclusion': True})
    excluded = exclusion_rows(current, exporting=True)
    for entry in state['proxies'].values():
        if entry.get('split', 'train') != 'train': continue
        path = verify(entry['handoff']); products = sealed(read(path))['products']
        excluded.append({k: artifact(verify(products[k], path.parent)) for k in ('case', 'proxy')})
    tests = [read(verify(r['case'])) for r in rows]
    assert_disjoint([read(verify(r['case'])) for r in excluded], tests)
    for i, case in enumerate(tests):
        assert_disjoint([case], tests[:i])
    require(len({r['proxy']['sha256'] for r in rows}) == len(rows), 'Duplicate test media')
    require(not {r['proxy']['sha256'] for r in rows} & {r['proxy']['sha256'] for r in excluded if r.get('proxy')},
            'Test export shares excluded media')
    exclusion_report = seal({'schema': 'worldharness-test-exclusion-audit', 'test_count': len(rows),
                             'excluded': [{k: r[k] for k in ('case', 'proxy') if k in r} for r in excluded],
                             'checks': ['case_id', 'media_sha256', 'camera_route', 'executed_motion_near_duplicate'],
                             'scope': 'programmatic_comparison_not_semantic_independence_proof', 'conflicts': []})
    old = sealed(read(verify(current.config['testset'])))
    manifest = seal({**{k: old[k] for k in ('scene_id', 'reference', 'frames', 'fps', 'size', 'policy')},
                     'schema': 'worldharness-testset-v2', 'id': current.config['id'] + '-tests',
                     'count': len(rows), 'cases': rows, 'timing': current.config.get('test_timing', 'before_training'),
                     'source_round': artifact(current.root / 'continuation.json'),
                     'allocation': artifact(current.root / 'test-allocation.json'), 'camera_statistics': measured,
                     'exclusion_audit': exclusion_report,
                     'capability_gaps': capability_gaps(current),
                     'motion_exclusion': True, 'input_contract': 'proxy_and_required_subject_references'})
    validate(manifest)
    path = register(manifest)
    with current.store.transaction() as state:
        state['active_testset'] = artifact(path)
    return path


def revalidate(current, *, actor, reason, findings=None):
    """Recheck rendered test candidates and provisional admissions, retaining every input.

    Frozen test sets cannot change. Before freezing, the active index may lose a rejected
    candidate only after its complete admission and rejection evidence are durably recorded.
    """
    from ...core import digest, now, sha256_file
    from ...proxy import testsets
    from .proxies import exclusion_rows
    require(actor and reason.strip(), 'Revalidation needs an accountable actor and reason')
    with file_lock(current.root / 'proxy-production/.serve.lock', blocking=False), file_lock(current.root / '.submit.lock'):
        state = current.store.snapshot()
        require(not state.get('active_testset'), 'Frozen test inputs cannot be revised; use a separate test set')
        excluded = exclusion_rows(current)
        entries = state['proxies']
        cases, origins = {}, {}
        for rid, entry in entries.items():
            handoff = verify(entry['handoff']); products = sealed(read(handoff))['products']
            row = {k: artifact(verify(products[k], handoff.parent)) for k in ('case', 'proxy')}
            if entry.get('split', 'train') == 'test': cases[rid] = row
            else: excluded.append(row)
        # Rendered candidates can be rejected before the coordinator admits the batch.
        for path in sorted((current.root / 'proxy-production/cohorts').glob('*.json')):
            cohort = sealed(read(path)); batch = verify(cohort['batch']).parent
            if sealed(read(batch / 'batch.json')).get('split', 'train') != 'test': continue
            batch_state = read(batch / 'state.json')
            for cid, rid in cohort['assignments'].items():
                candidate = batch_state['cases'].get(cid, {})
                if rid in cases or candidate.get('status') != 'READY': continue
                folder = batch / candidate['folder'] / 'render/cases' / cid
                row = {key: artifact(folder / filename) for key, filename in
                       (('case', 'case.json'), ('proxy', 'proxy.mp4'))}
                require(read(verify(row['case'])).get('split') == 'test', 'Candidate purpose differs from its batch')
                if is_rejected(current, cid, row['case']['sha256']): continue
                cases[rid] = row
                origins[rid] = {'cohort': artifact(path), 'batch': cohort['batch'], 'case_state': candidate}
        findings = findings or {}
        recorded = {}
        for path in (current.root / 'proxy-production/rejected').glob('*.json'):
            rejection = sealed(read(path))
            if rejection.get('finding'): recorded[rejection['request']] = rejection['finding']
        require(all(rid in cases or recorded.get(rid) == finding for rid, finding in findings.items()),
                'Findings must identify provisional inputs or match their recorded rejection')
        for finding in findings.values():
            require(finding.get('reason') and finding.get('evidence'), 'A finding needs its reason and bound evidence')
            for binding in finding['evidence']: verify(binding)
        prior = [(r, current.routes.read(verify(r['case']), content_sha256=r['case']['sha256'])) for r in excluded]
        rejected, kept = {}, []
        for rid, row in sorted(cases.items()):
            case = current.routes.read(verify(row['case']), content_sha256=row['case']['sha256'])
            conflicts = [r for r, other in prior + kept if case['case_id'] == other['case_id']
                         or testsets.overlapping(case, other) or row['proxy']['sha256'] == r.get('proxy', {}).get('sha256')]
            if conflicts or rid in findings:
                rejected[rid] = {'admission': entries.get(rid), 'candidate_origin': origins.get(rid),
                                 'input': row, 'conflicts': conflicts,
                                 'finding': findings.get(rid)}
            else:
                kept.append((row, case))
        if not rejected:
            return {'checked': len(cases), 'rejected': [], 'record': None}
        payload = {'schema': 'worldharness-test-input-revalidation', 'actor': actor, 'reason': reason,
                   'checker_source_sha256': sha256_file(Path(testsets.__file__)), 'checked': cases, 'rejected': rejected,
                   'scope': 'pre_freeze_input_exclusion_only; no model performance used'}
        path = current.root / 'testset-revalidations' / (digest(payload) + '.json')
        if path.exists():
            saved = sealed(read(path))
            require(all(saved[k] == v for k, v in payload.items()), 'Revalidation evidence changed')
        else:
            write_new(path, seal({**payload, 'at': now()}))
        binding = artifact(path)
        for rid, value in rejected.items():
            candidate = read(verify(value['input']['case']))
            rejection = current.root / 'proxy-production/rejected' / (candidate['case_id'] + '.json')
            if not rejection.exists():
                write_new(rejection, seal({'case': value['input']['case'], 'request': rid,
                    'reason': 'pre_freeze_revalidation', 'evidence': binding,
                    'finding': value['finding'], 'conflicts': value['conflicts'],
                    'requirement': 'Change executable action arrangement; camera, identity, timing or motion scaling alone is insufficient.'}))
        with current.store.transaction() as state:
            require(not state.get('active_testset'), 'Test set froze during revalidation')
            for rid, value in rejected.items():
                require(state['proxies'].get(rid) == value['admission'], 'Admission changed during revalidation')
                state['proxies'].pop(rid, None)  # The full entry and its immutable files remain in the rejection record.
            state.setdefault('testset_revalidations', []).append(binding)
            current.store.event(state, 'TEST_INPUTS_REJECTED', requests=sorted(rejected), evidence=binding)
        return {'checked': len(cases), 'rejected': sorted(rejected), 'record': binding}
