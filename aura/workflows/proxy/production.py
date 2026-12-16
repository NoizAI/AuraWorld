"""Approved proxy pilot -> paired train/test proxy batches, no additional human gates.

A frozen production request on the pilot supplies counts and authorization. Test planning starts
once training cases have compiled, while training rendering continues. Both use the same Batch
planner/compiler, worker policies, recipe library and bounded repair machinery.
"""

from pathlib import Path

from ...core import artifact, digest, file_lock, identifier, read, require, seal, sealed, verified_read, verify, write_new
from ...proxy.testsets import assert_disjoint, comparison_case, validate
from ...scene.testsets import register
from .definition import source_profiles


def create(pilot):
    approval = verify(pilot.store.snapshot()['decision'], pilot.root)
    decision = read(approval)
    require(decision['decision'] == 'APPROVE', 'Proxy pilot must be approved')
    require(pilot.status()['complete'], 'Proxy pilot has unresolved cases')
    path = pilot.root / 'production' / 'production.json'
    if path.exists():
        return path
    spec = pilot.config['production']
    write_new(path, seal({'id': pilot.config['id'] + '-production', 'pilot': artifact(pilot.root / 'batch.json'),
                          'approval': artifact(approval),
                          'train': spec['train'], 'test': spec['test']}))
    return path


def _child(pilot, split, count, holdouts=()):
    from . import Batch, batches_root, create as create_batch
    name = pilot.config['id'] + '-production-' + split
    root = batches_root() / name
    if not (root / 'batch.json').exists():
        # Inherit explicit limits; count-dependent defaults belong to the child.
        c = pilot.config
        keys = ('environment', 'ratios', 'render_workers', 'compile_workers', 'check_every',
                'planning_mode', 'plan_chunk', 'subject_workers', 'subject_mesh', 'ambient_scene_motion',
                'execution_mode', 'npc_seed', 'proxy_builder')
        require("budget_overrides" in c, "Recreate the pilot with explicit budget settings")
        budgets = dict(c['budget_overrides'])
        if pilot.store.snapshot().get('planner_call_policy'):
            budgets['planner_calls'] = pilot.planner_call_limit()
        create_batch(name, scene=pilot.scene.root, count=count, split=split,
                     frames=c['proxy']['frames'], seed=c['seed'] + (100003 if split == 'test' else 1009),
                     holdouts=list(holdouts), exclude_batches=[pilot.root] if split == 'train' else None,
                     authorization=c['authorization'], subject_profiles=source_profiles(pilot),
                     person_identity_pool=c.get('person_identity_pool', {}),
                     budgets=budgets,
                     planning_notes=c.get('planning_notes', '') + '\n' +
                         ('Plan independent held-out coverage across all assigned difficulty tiers; '
                          'excluded cases are training routes, not examples to repeat.' if split == 'test' else ''),
                     **{k: c[k] for k in keys if k in c and (k != 'plan_chunk' or c['planning_mode'] == 'hybrid')})
    return Batch(root)


def _rows(batch, state):
    return [{'case_id': batch.config['id'] + '-' + cid,
             'case': artifact(batch.root / row['folder'] / 'case.json')}
            for cid, row in sorted(state['cases'].items()) if row.get('folder')]


def advance(pilot, *, agents, providers):
    with file_lock(pilot.root / 'production' / '.advance.lock'):
        return _advance(pilot, agents=agents, providers=providers)


def _advance(pilot, *, agents, providers):
    spec = sealed(read(create(pilot)))
    selection = pilot.store.snapshot().get('production_selection')
    if selection:
        from . import Batch
        selected = sealed(verified_read(selection))
        path = _result_path(pilot, verify(selected['result']))
        result = sealed(read(path))
        require(path == (_export_root(pilot, 'production', result.get('revision')) / 'result.json').resolve(),
                'Selected export revision differs from its publication path')
        previous = verify(result['supersedes']) if result.get('supersedes') else None
        return export(pilot, Batch(result['train_batch']), Batch(result['test_batch']),
                      revision=result.get('revision'), supersedes=previous)
    train = _child(pilot, 'train', spec['train'])
    exclusion = pilot.root / 'production' / 'training-routes.json'
    test = None
    for _ in range(80):
        if not exclusion.exists():
            train.advance(agents=agents, providers=providers, max_steps=1)
            state = train.store.snapshot()
            if len(state['cases']) == spec['train'] and all(
                    r['status'] in ('COMPILED', 'READY') for r in state['cases'].values()):
                write_new(exclusion, seal({'cases': _rows(train, state), 'source': artifact(train.root / 'batch.json')}))
            elif state['stage'] in ('DONE', 'BLOCKED') or state.get('waiting'):
                return {'train': train.status(), 'test': 'WAITING_FOR_TRAIN_ROUTES'}
            else:
                continue
        if test is None:
            test = _child(pilot, 'test', spec['test'], [exclusion])
        # Each batch retains its bounded worker policy; avoid two simultaneous render pools.
        if train.store.snapshot()['stage'] == 'RENDER' and test.store.snapshot()['stage'] == 'PLAN':
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(2) as pool:
                tasks = [pool.submit(b.advance, agents=agents, providers=providers, max_steps=1)
                         for b in (train, test)]
                statuses = [task.result() for task in tasks]
        else:
            statuses = [b.advance(agents=agents, providers=providers, max_steps=1) for b in (train, test)]
        if all(s['complete'] for s in statuses):
            return export(pilot, train, test)
        if any(s['stage'] == 'BLOCKED' or s.get('waiting') for s in statuses):
            break
        if all(s['stage'] == 'DONE' for s in statuses):
            break
    return {'train': train.status(), 'test': test.status() if test else None}


def _export_root(batch, directory, revision):
    root = batch.root / directory
    return root if revision is None else root / 'revisions' / identifier(revision)


def _references(batch, cid, row, state):
    references = []
    for subject in row['plan'].get('subjects', []):
        reference = batch.variant(cid, subject['id'], state=state)['reference']
        verify(reference)
        references.append({'subject_id': subject['id'], 'kind': subject['kind'],
                           'role': 'subject_identity', 'reference': reference})
    return references


def _exclusion_keys(cases):
    """The effective comparison contract is independent of duplicate exclusion sources."""
    return sorted({digest(comparison_case(case)) for case in cases})


def _scope_keys(pairs):
    scopes = {}
    for case, scope in pairs:
        key = digest(comparison_case(case))
        if key not in scopes:
            scopes[key] = sorted(scope) if scope is not None else None
        elif scope is None or scopes[key] is None:
            scopes[key] = None
        else:
            scopes[key] = sorted(set(scopes[key]) | set(scope))
    return dict(sorted(scopes.items()))


def _test_inputs(test_inputs, train_cases):
    train_keys = _exclusion_keys(train_cases)
    inputs = {'test': test_inputs, 'exclusion_keys': sorted(set(test_inputs['held_exclusion_keys']) | set(train_keys))}
    # Current training exclusions always apply to every test, even if a historical source
    # binds the same route to a narrower replacement scope.
    if 'held_exclusion_scopes' in test_inputs:
        inputs['exclusion_scopes'] = {**test_inputs['held_exclusion_scopes'], **dict.fromkeys(train_keys)}
    return seal(inputs)


def _check_exclusions(test, train_cases, cases, asset_id):
    held = test._held_cases(with_scope=True)
    training = [comparison_case(case) for case in train_cases]
    by_id = {case['case_id']: case for case in cases}
    ids = sorted(test.store.snapshot()['cases'])
    require(set(by_id) == {asset_id + '-' + cid for cid in ids}, 'Exported test case IDs differ')
    for cid in ids:
        exclusions = training + [case for case, scope in held if scope is None or cid in scope]
        assert_disjoint(exclusions, [by_id[asset_id + '-' + cid]])


def _export_inputs(batch):
    """Bind actual completed revisions, including their historical renderer receipts."""
    rows = []
    state = batch.store.snapshot()
    for cid, row in sorted(state['cases'].items()):
        require(row.get('status') == 'READY', 'Proxy case is no longer READY: ' + cid)
        folder = batch.root / row['folder']
        receipt = sealed(read(folder / 'render/completion.json'))
        require(not receipt['issues'], 'Proxy has unresolved render checks')
        media = receipt['outputs']['proxy']
        path = verify(media, folder / 'render')
        rows.append({'id': cid, 'case': artifact(folder / 'case.json'),
                     'receipt': artifact(folder / 'render/completion.json'),
                     'proxy': {'path': str(path), 'sha256': media['sha256'], 'size_bytes': path.stat().st_size},
                     'references': _references(batch, cid, row, state)})
    held = batch._held_cases(with_scope=True)
    held_cases = [case for case, scope in held]
    value = {'batch': artifact(batch.root / 'batch.json'), 'cases': rows,
             'held_cases_sha256': digest(held_cases), 'held_exclusion_keys': _exclusion_keys(held_cases)}
    if any(scope is not None for case, scope in held):
        value['held_exclusion_scopes'] = _scope_keys(held)
    return value


def _verify_bindings(value):
    if isinstance(value, dict):
        if {'path', 'sha256'} <= value.keys():
            verify(value)
        else:
            for child in value.values():
                _verify_bindings(child)
    elif isinstance(value, list):
        for child in value:
            _verify_bindings(child)


def _result_path(pilot, path):
    path = Path(path).resolve(strict=True)
    root = (pilot.root / 'production').resolve()
    relative = path.relative_to(root) if path.is_relative_to(root) else None
    require(relative is not None and (relative.parts == ('result.json',) or
            (len(relative.parts) == 3 and relative.parts[0] == 'revisions'
             and relative.parts[2] == 'result.json')), 'Export result does not belong to this pilot')
    if len(relative.parts) == 3:
        identifier(relative.parts[1])
    return path


def export(pilot, train, test, *, revision=None, supersedes=None):
    """Publish immutable proxy inputs; repaired rounds require a distinct explicit revision."""
    with file_lock(pilot.root / 'production/.export.lock'):
        require(train.status()['complete'] and test.status()['complete'], 'Both proxy splits must be complete')
        require(revision is not None or supersedes is None, 'Superseding an export requires a revision')
        root = _export_root(pilot, 'production', revision)
        path = root / 'result.json'
        require(revision is None or not (pilot.root / 'production/result.json').exists() or supersedes is not None,
                'A revision of an existing export must identify the superseded result')
        previous = artifact(_result_path(pilot, supersedes)) if supersedes is not None else None
        if previous:
            prior = sealed(verified_read(previous))
            require(prior.get('pilot', artifact(pilot.root / 'batch.json')) == artifact(pilot.root / 'batch.json'),
                    'Superseded export source differs')
        require(previous is None or Path(previous['path']) != path.resolve(), 'An export cannot supersede itself')
        inputs = seal({'pilot': artifact(pilot.root / 'batch.json'),
                       'train': _export_inputs(train), 'test': _export_inputs(test),
                       'supersedes': previous})
        if path.exists():
            result = sealed(read(path))
            require(result.get('inputs'), 'Legacy export lacks input bindings; use an explicit revision')
            require(sealed(verified_read(result['inputs'])) == inputs,
                    'Export inputs changed; use a new explicit revision')
            _verify_bindings(inputs)
            _verify_bindings(sealed(verified_read(result['testset'])))
            return result
        input_path = root / 'inputs.json'
        if not input_path.exists():
            write_new(input_path, inputs)
        require(sealed(read(input_path)) == inputs, 'Interrupted export inputs changed; use a new explicit revision')
        train_cases = [verified_read(r['case']) for r in inputs['train']['cases']]
        testset = export_testset(test, train_cases=train_cases, revision=revision)
        result = seal({'pilot': artifact(pilot.root / 'batch.json'), 'inputs': artifact(input_path),
                       'revision': revision, 'supersedes': previous,
                       'train_batch': str(train.root), 'test_batch': str(test.root), 'testset': artifact(testset),
                       'training_video_started': False})
        require(_export_inputs(train) == inputs['train'] and _export_inputs(test) == inputs['test'],
                'Proxy inputs changed during export')
        _verify_bindings(inputs)
        write_new(path, result)
        return result


def select_export(pilot, result, *, actor, reason):
    """Select a verified publication for status consumers, without changing any quality gate."""
    require(isinstance(actor, str) and actor.strip() and isinstance(reason, str) and reason.strip(),
            'Export selection needs an actor and reason')
    path = _result_path(pilot, result)
    value = sealed(read(path))
    require(value.get('pilot') == artifact(pilot.root / 'batch.json') and value.get('inputs'),
            'Export result lacks this pilot source binding')
    inputs = sealed(verified_read(value['inputs']))
    require(inputs['pilot'] == value['pilot'] and
            Path(inputs['train']['batch']['path']).parent == Path(value['train_batch']) and
            Path(inputs['test']['batch']['path']).parent == Path(value['test_batch']),
            'Export result source binding differs')
    _verify_bindings(inputs)
    testset = sealed(verified_read(value['testset']))
    test_inputs = sealed(verified_read(testset['export_inputs']))
    train_cases = [verified_read(row['case']) for row in inputs['train']['cases']]
    require(testset['source_batch'] == inputs['test']['batch'] and test_inputs == _test_inputs(inputs['test'], train_cases),
            'Export testset source differs')
    _verify_bindings(testset)
    with pilot.store.transaction() as state:
        previous = state.get('production_selection')
        selection = sealed(verified_read(previous)) if previous else None
        binding = artifact(path)
        if selection and selection['result'] == binding:
            return selection
        record = seal({'pilot': value['pilot'], 'result': binding, 'actor': actor,
                       'reason': reason, 'previous': previous, 'quality_gate': False})
        destination = pilot.root / 'production/selections' / (record['sha256'] + '.json')
        if not destination.exists():
            write_new(destination, record)
        require(sealed(read(destination)) == record, 'Export selection changed')
        state['production_selection'] = artifact(destination)
        pilot.store.event(state, 'proxy_export_selected', selection=artifact(destination), actor=actor, reason=reason)
        return record


def export_testset(test, *, train_cases=(), revision=None):
    """The same proxy-only exporter serves both automatic and standalone test batches."""
    with file_lock(test.root / 'exports/.export.lock'):
        return _export_testset(test, train_cases=list(train_cases), revision=revision)


def _export_testset(test, *, train_cases, revision):
    require(test.status()['complete'], 'Test proxy batch is incomplete')
    root = _export_root(test, 'exports', revision)
    marker = root / 'testset-asset.json'
    test_inputs = _export_inputs(test)
    inputs = _test_inputs(test_inputs, train_cases)
    asset_id = identifier(test.config['id'] if revision is None else test.config['id'] + '-' + revision)
    if marker.exists():
        published = sealed(read(marker))
        require(published.get('inputs'), 'Legacy test export lacks input bindings; use an explicit revision')
        require(sealed(verified_read(published['inputs'])) == inputs,
                'Test export inputs changed; use a new explicit revision')
        path = verify(published['testset'])
        manifest = sealed(read(path))
        _verify_bindings(manifest)
        _check_exclusions(test, train_cases, [read(r['case']['path']) for r in manifest['cases']], asset_id)
        return path
    input_path = root / 'inputs.json'
    if not input_path.exists():
        write_new(input_path, inputs)
    require(sealed(read(input_path)) == inputs, 'Interrupted test export inputs changed')
    rows = []
    # Recover metadata from the allocation without rewriting historical case/export copies.
    slots = {slot['id']: slot for slot in test.config.get('slots', [])}
    for row in test_inputs['cases']:
        cid = row['id']
        difficulty = slots.get(cid, {}).get('difficulty')
        require(difficulty in ('basic', 'medium', 'hard'), 'Test case lacks frozen difficulty allocation: ' + cid)
        case = verified_read(row['case'])
        require(case.get('difficulty', difficulty) == difficulty,
                'Test case differs from frozen difficulty allocation: ' + cid)
        # Batch-local IDs can match across batches. Namespace the input case copy once at export.
        namespaced = {**case, 'case_id': asset_id + '-' + cid}
        case_path = root / 'test-cases' / (cid + '.json')
        if not case_path.exists():
            write_new(case_path, namespaced)
        require(read(case_path) == namespaced, 'Interrupted test export input changed')
        rows.append({'case_id': namespaced['case_id'], 'kind': case['kind'],
                     'difficulty': difficulty, 'case': artifact(case_path),
                     'condition': {'prompt': '', 'references': row['references']},
                     'proxy': row['proxy'],
                     'fingerprint': case.get('fingerprint')})
    _check_exclusions(test, train_cases, [read(r['case']['path']) for r in rows], asset_id)
    p = test.config['proxy']
    from ...review.policy import compose
    policy = compose(test.scene.review, next(iter(test.scene.review['profiles'])))
    manifest = seal({'schema': 'worldharness-testset-v2', 'id': asset_id, 'scene_id': test.scene.id,
                     'scene_digest': test.config['scene']['digest'], 'frames': p['frames'], 'fps': p['fps'],
                     'size': p['size'], 'input_contract': 'proxy_and_required_subject_references', 'cases': rows, 'count': len(rows),
                     'reference': artifact(test.scene.reference) if test.scene.reference else None,
                     'difficulty_policy': 'basic:30/medium:40/hard:30', 'policy': policy, 'source_batch': artifact(test.root / 'batch.json'), 'export_inputs': artifact(input_path)})
    validate(manifest)
    testset = register(manifest)
    _verify_bindings(sealed(read(testset)))
    require(_export_inputs(test) == inputs['test'], 'Proxy inputs changed during test export')
    _verify_bindings(inputs)
    write_new(marker, seal({'testset': artifact(testset), 'inputs': artifact(input_path)}))
    return testset
