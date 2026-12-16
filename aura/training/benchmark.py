"""Frozen test inputs -> quantitative pair scores -> complete-epoch model selection.

Owns the benchmark lifecycle, not inference or the scoring rubric. Results and
ranking are rebuildable views of immutable assignments, receipts and outcomes.
"""
from pathlib import Path

from ..contracts.content import FIELDS, SCHEMA as CONTENT_SCHEMA
from ..core import (Store, artifact, digest, file_lock, initial_state, now, read,
                    require, seal, sealed, verify, write, write_new)
from ..review import scoring
from ..review.scoring import rubric
from .selection import DEFAULT as SELECTION_POLICY


def inputs(testset):
    """Strip executable geometry and history; preserve declared tasks and reference roles."""
    require(testset.get('reference'), 'Benchmark requires an approved appearance reference')
    appearance = artifact(verify(testset['reference']))
    rows = {}
    for row in testset['cases']:
        case = read(verify(row['case']))
        refs = row.get('condition', {}).get('references', [])
        introduced = {r['subject_id'] for r in refs}
        if any(key in case for key in FIELDS):
            require(case.get('content_schema') == CONTENT_SCHEMA and all(key in case for key in FIELDS),
                    'Incomplete or unsupported case content manifest')
            declared = {s['id'] for s in case['introduced_subjects']}
        else:
            declared = {s['id'] for s in case.get('motion_subjects', [])}
        require(declared <= introduced, 'Declared introduced subjects require identity references')
        subjects = {}
        for subject in (*case.get('motion_subjects', []), *case.get('introduced_subjects', [])):
            subjects.setdefault(subject['id'], {}).update(
                {key: subject[key] for key in ('id', 'kind', 'posture') if key in subject})
        for sid in case.get('scene_subjects', {}):
            subjects.setdefault(sid, {'id': sid, 'kind': 'existing_scene_subject'})
        for sid in introduced:
            subjects.setdefault(sid, {'id': sid})
        intent = {k: case[k] for k in ('description', 'constraints', 'action_events', 'joints') if k in case}
        intent.update(subjects=[{**s, 'introduced': sid in introduced} for sid, s in sorted(subjects.items())],
                      viewpoint=case.get('proxy_viewpoint'), camera_follow=case.get('proxy_follow', False))
        rows[row['case_id']] = {'intent': intent, 'case': row['case'], 'proxy': row['proxy'],
            'groups': row.get('groups', {'content': case.get('kind', 'unknown')}),
            'camera_metrics': row.get('camera_metrics'),
            'complexity_target': row.get('complexity_target'),
            'difficulty': row.get('difficulty', 'unclassified'), 'appearance_reference': appearance,
            'subject_references': [{'subject_id': r['subject_id'], 'reference': r['reference']} for r in refs]}
    return rows


def protocol(testset):
    return {'kind': 'pair-quality', 'rubric': rubric.definition(), 'cases': inputs(testset)}


def create(root, testset, reviewer, label, *, purpose='model_selection'):
    """Create a versioned benchmark over existing epoch inference; never rewrite an old evaluation."""
    root = Path(root).resolve()
    require(label and Path(label).name == label and label not in ('.', '..'), 'Invalid benchmark label')
    require(purpose in ('model_selection', 'training_diagnostic'), 'Unknown benchmark purpose')
    folder = root / 'evaluation' / 'benchmarks' / label
    with file_lock(folder / '.create.lock'):
        experiment = read(root / 'experiment.json')
        config = {'schema': 'worldharness-benchmark-v1', 'testset': testset['id'],
                  'testset_sha256': testset['sha256'], 'scoring': protocol(testset),
                  'reviewer': reviewer, 'source_tasks': str(root / 'evaluation/tasks'),
                  'purpose': purpose, 'selection_policy': SELECTION_POLICY,
                  'expected_epochs': experiment.get('config', {}).get('lora', {}).get('max_train_epochs')}
        if (folder / 'benchmark.json').exists():
            require(sealed(read(folder / 'benchmark.json')) == seal(config), 'Benchmark inputs changed')
        else:
            write_new(folder / 'benchmark.json', seal(config))
            write_new(folder / 'state.json', initial_state())
    return Store(folder, config='benchmark.json')


def activate(root, store):
    """Select the verified benchmark for reporting and subsequent model selection."""
    write(Path(root) / 'evaluation/benchmark-current.json',
          {'benchmark': artifact(store.root / 'benchmark.json'),
           'report': '../benchmark-report/index.html', 'at': now()})


def current(root):
    pointer = Path(root) / 'evaluation/benchmark-current.json'
    if not pointer.exists():
        return None
    path = verify(read(pointer)['benchmark'])
    return Store(path.parent, config='benchmark.json')


def _fixture_settings(settings, packet, folder):
    if settings.get('transport') != 'fixture' or settings.get('fixture_output'):
        return settings
    # Fixture deductions must cite delivered evidence to satisfy the scoring rubric.
    low = {name: int(rating) for name, rating in (settings.get('fixture_ratings') or {}).items()}
    require(set(low) <= set(packet['applicable']),
            'Fixture ratings name dimensions this assignment does not ask about')
    evidence = [e['id'] for e in packet['evidence']]
    frames = [e['frame'] for e in packet['evidence'] if e['role'] == 'paired_frame']
    hints = {'independent': True, 'no_production_involvement': True,
             'inspected_frames': packet['sampling']['frames'], 'supplemental_frames': [],
             'defects': [{'id': f'fixture-{name}', 'dimension': name, 'severity': 'major',
                          'description': f'Fixture rehearsal: {name} is rated {rating}/4 on purpose.',
                          'frames': frames[:1], 'evidence': evidence[:1]}
                         for name, rating in sorted(low.items())],
             'dimensions': {k: {'rating': low.get(k, 4), 'assessability': 'sufficient',
                                'reason': 'Fixture contract rehearsal; no model judged this video.'}
                            for k in packet['applicable']}}
    if low:
        require(evidence and frames, 'A fixture deduction needs paired frame evidence to cite')
    path = folder / 'fixture-reply.json'
    if not path.exists():
        write_new(path, hints)
    else:
        require(read(path) == hints, 'Fixture scoring contract changed')
    return {**settings, 'fixture_output': str(path)}


def score_tasks(store, tasks, reviewer, *, limit=None, max_calls=None, retry_budget=2):
    """Recover receipts or score ready videos; definite failures get distinct bounded attempts."""
    policy = store.config['scoring']
    require(digest(policy['rubric']) == digest(rubric.definition()), 'Benchmark rubric changed; create a new version')
    done = 0
    for task_path in tasks:
        if limit is not None and done >= limit:
            break
        task_path = Path(task_path)
        source = task_path.parent
        if not (source / 'receipt.json').exists():
            continue
        task = read(task_path)
        folder = store.root / 'results' / task['task_id']
        try:
            with file_lock(folder / '.score.lock', blocking=False):
                projected = read(folder / 'result.json') if (folder / 'result.json').exists() else None
                if projected and projected['status'] in ('SCORED', 'UNCERTAIN'):
                    continue
                attempts = sorted((folder / 'attempts').glob('*.json'))
                if projected and projected['status'] == 'FAILED' and len(attempts) > retry_budget:
                    continue
                if not attempts or projected and projected['status'] == 'FAILED':
                    frozen = policy['cases'][task['case_id']]
                    require(task['proxy_sha256'] == frozen['proxy']['sha256'], 'Inference used a different benchmark proxy')
                    generation = read(source / 'receipt.json')
                    if generation.get('video'):
                        verify(generation['video'])
                    binding = scoring.prepare(store, proxy=verify(frozen['proxy']), video=source / 'video.mp4',
                        intent=frozen['intent'], settings=reviewer, evaluator='independent-pair-evaluator', producer='video-producer',
                        appearance_references=[verify(frozen['appearance_reference'])],
                        subject_references=[{'subject_id': r['subject_id'], 'path': verify(r['reference'])}
                                            for r in frozen['subject_references']])
                    attempt = {'assignment': binding, 'task': artifact(task_path),
                               'generation_receipt': artifact(source / 'receipt.json')}
                    write_new(folder / 'attempts' / f'{len(attempts)+1:06d}.json', attempt)
                else:
                    attempt = read(attempts[-1])
                    verify(attempt['task']); verify(attempt['generation_receipt'])
                    binding = attempt['assignment']
                packet = sealed(read(verify(binding, store.root)))
                result = scoring.execute(store, binding, _fixture_settings(reviewer, packet, verify(binding, store.root).parent),
                                         limit=max_calls if max_calls is not None else 2**63-1)
                outcome = verify(binding, store.root).parent / 'outcome.json'
                write(folder / 'result.json', {**{k: v for k, v in result.items() if k != 'sha256'},
                      'epoch': task['epoch'], 'case_id': task['case_id'],
                      'attempt': len(list((folder / 'attempts').glob('*.json'))),
                      'outcome': artifact(outcome, store.root) if outcome.exists() else None})
                done += 1
        except BlockingIOError:
            continue
    return done


def rank(store, tasks):
    """Only complete test sets compete; mean total, then P10, then earlier epoch."""
    cases = store.config['scoring']['cases']
    epochs = {}
    generation_calls = store.snapshot().get('calls', {})
    for path in tasks:
        task = read(path)
        entry = epochs.setdefault(task['epoch'], {'epoch': task['epoch'], 'checkpoint': task['checkpoint'],
            'checkpoint_sha256': task.get('checkpoint_sha256'), 'case_scores': {}})
        result = store.root / 'results' / task['task_id'] / 'result.json'
        if result.exists():
            value = read(result)
            if value.get('outcome'):
                bound = value['outcome']
                verified = sealed(read(verify(bound) if Path(bound['path']).is_absolute() else verify(bound, store.root)))
                require(verified['status'] == value['status'] and verified.get('score') == value.get('score'),
                        'Benchmark result view differs from immutable outcome')
                value.update({k: v for k, v in verified.items() if k != 'sha256'})
            entry['case_scores'][task['case_id']] = value
        elif generation_calls.get(task['task_id'], {}).get('status') in ('FAILED', 'UNCERTAIN'):
            call = generation_calls[task['task_id']]
            entry['case_scores'][task['case_id']] = {'status': call['status'], 'score': None,
                'origin': 'inference', 'reason': call.get('reason', 'Inference requires settlement')}
    table = []
    protocol_path = store.root / 'inference-protocol.json'
    inference = sealed(read(protocol_path)) if protocol_path.exists() else {}
    for epoch in inference.get('expected_epochs', []):
        epochs.setdefault(epoch, {'epoch': epoch, 'checkpoint': None, 'checkpoint_sha256': None, 'case_scores': {}})
    for entry in epochs.values():
        values = entry['case_scores']
        rows = [values.get(cid, {'status': 'PENDING'}) for cid in cases]
        summary = scoring.summarize(rows)
        entry.update({k: summary[k] for k in ('score', 'p10', 'scored', 'complete', 'dimensions', 'status_counts', 'critical_defects')},
                     cases=len(cases), difficulty={})
        for tier in sorted({v['difficulty'] for v in cases.values()}):
            subset = [values.get(cid, {'status': 'PENDING'}) for cid, c in cases.items() if c['difficulty'] == tier]
            entry['difficulty'][tier] = scoring.summarize(subset)
        entry['groups'] = {}
        for group in sorted({k for c in cases.values() for k in c.get('groups', {})}):
            entry['groups'][group] = {value: scoring.summarize([
                values.get(cid, {'status': 'PENDING'}) for cid, c in cases.items()
                if c.get('groups', {}).get(group) == value])
                for value in sorted({c['groups'][group] for c in cases.values() if group in c.get('groups', {})})}
        table.append(entry)
    selection = store.config.get('purpose', 'model_selection') == 'model_selection'
    from .selection import choose
    decision = choose(table if selection else [], store.config.get('selection_policy', {'kind': 'highest_mean'}))
    baseline = next((e for e in table if e['epoch'] == 0), None)
    if inference.get('baseline') and selection:
        if not baseline or not baseline['complete']:
            decision.update(epoch=None, reason='initial_model_evaluation_incomplete')
        else:
            selected = next((e for e in table if e['epoch'] == decision['epoch']), None)
            best = next((e for e in table if e['epoch'] == decision['highest_mean_epoch']), None)
            if not best or best['score'] <= baseline['score']:
                decision.update(epoch=0, reason=('initial_model_retained_pending_evaluation'
                    if any(not e['complete'] for e in table) else 'no_improvement_over_initial_model'))
            elif selected and selected['score'] <= baseline['score']:
                decision.update(epoch=best['epoch'], reason='highest_complete_mean_above_initial_model')
    if baseline:
        for entry in table:
            entry['baseline_deltas'] = {cid: value['score'] - baseline['case_scores'][cid]['score']
                for cid, value in entry['case_scores'].items() if value.get('status') == 'SCORED'
                and baseline['case_scores'].get(cid, {}).get('status') == 'SCORED'}
    selected = next((e for e in table if e['epoch'] == decision['epoch']), None)
    result = seal({'schema': 'worldharness-evaluation-ranking-v2', 'testset': store.config['testset'],
        'testset_sha256': store.config['testset_sha256'], 'rubric': store.config['scoring']['rubric']['id'],
        'epochs': sorted(table, key=lambda e: e['epoch']), 'ranking': decision['ranking'],
        'best': decision['epoch'],
        'purpose': store.config.get('purpose', 'model_selection'),
        'initial_model': inference.get('baseline'),
        'incomplete': sorted(e['epoch'] for e in table if not e['complete']),
        'selection': decision, 'rule': decision['reason'], 'at': now()})
    # Selection records bind the ranking by hash. A status refresh must preserve that binding.
    path = store.root / 'ranking.json'
    previous = sealed(read(path)) if path.exists() else None
    if previous and seal({**result, 'at': previous['at']}) == previous:
        result = previous
    else:
        write(path, result)
    write(store.root / 'selection.json', {'epoch': result['best'],
        'checkpoint': ({'path': selected['checkpoint'], 'sha256': selected['checkpoint_sha256']} if selected else None),
        'ranking': artifact(path), 'rule': result['rule']})
    return result


def revalidate_task(store, task_path):
    """Apply a corrected local validator to a completed answer, retaining both outcomes."""
    task = read(task_path)
    folder = store.root / 'results' / task['task_id']
    with file_lock(folder / '.score.lock'):
        attempt = read(sorted((folder / 'attempts').glob('*.json'))[-1])
        binding = scoring.revalidate(store, attempt['assignment'], store.config['reviewer'])
        outcome = sealed(read(verify(binding, store.root)))
        previous = read(folder / 'result.json')
        write(folder / 'result.json', {**{k: v for k, v in outcome.items() if k != 'sha256'},
            'epoch': task['epoch'], 'case_id': task['case_id'], 'attempt': previous['attempt'], 'outcome': binding})
    return outcome


def import_results(store, source, tasks):
    """Reuse identical benchmark observations; preserve the original charged ledger and provenance."""
    require(store.config['reviewer'] == source.config['reviewer'], 'Cannot reuse another evaluator profile')
    require(digest(store.config['scoring']['rubric']) == digest(source.config['scoring']['rubric']),
            'Cannot reuse another benchmark rubric')
    imported = 0
    for path in tasks:
        task = read(path)
        src = source.root / 'results' / task['task_id'] / 'result.json'
        if not src.exists():
            continue
        value = read(src)
        if value['status'] != 'SCORED':
            continue
        require(store.config['scoring']['cases'][task['case_id']] == source.config['scoring']['cases'][task['case_id']],
                'Cannot reuse different benchmark inputs')
        binding = value['outcome']
        outcome = verify(binding, source.root)
        record = sealed(read(outcome))
        assignment = sealed(read(verify(record['assignment'], source.root)))
        require(assignment['sources']['video'] == artifact(path.parent / 'video.mp4'), 'Reused video differs')
        target = store.root / 'results' / task['task_id'] / 'result.json'
        require(not target.exists(), 'Benchmark already has a result for this task')
        write_new(target, {**{k: v for k, v in value.items() if k != 'sha256'}, 'outcome': artifact(outcome),
                           'source_benchmark': artifact(source.root / source.config_name)})
        imported += 1
    return imported


def freeze_runtime(store, *, version='runtime', resources=()):
    """Freeze a reproducible source snapshot for standalone benchmark execution."""
    import shutil
    from ..core.paths import repo_root
    from ..core.provenance import freeze_source, private_file
    require(Path(version).name == version and version not in ('.', '..'), 'Invalid runtime version')
    target = store.root / version
    require(not target.exists(), 'Benchmark runtime already exists')
    files = freeze_source(target)
    root = repo_root().resolve()
    for relative in resources:
        relative = Path(relative)
        require(not relative.is_absolute() and '..' not in relative.parts, 'Runtime resources must be repository-relative')
        source = root / relative
        require(source.is_file() and source.resolve() == source and not any(private_file(p) for p in relative.parents)
                and not private_file(relative), 'Expected a public, local benchmark resource')
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        files[str(relative)] = artifact(destination, target)
    write_new(target / 'manifest.json', seal({'benchmark': artifact(store.root / store.config_name),
                                              'files': [files[k] for k in sorted(files, key=Path)]}))
    return target


def _worker(root, config, done, interval):
    store = Store(Path(config).parent, config=Path(config).name)
    while not done.is_set():
        tasks = sorted(Path(store.config['source_tasks']).glob('*/task.json'))
        made = score_tasks(store, tasks, store.config['reviewer'], limit=1)
        if not made:
            done.wait(interval)


def serve(root, store, *, workers=2, interval=5):
    """CPU scoring workers follow new inference receipts and keep the benchmark page current."""
    import multiprocessing
    from ..reporting.training_report import publish
    root = Path(root)
    require(type(workers) is int and 1 <= workers <= 8, 'Declare 1..8 scoring workers')
    expected_epochs = store.config.get('expected_epochs')
    require(type(expected_epochs) is int and expected_epochs > 0, 'Benchmark needs a frozen epoch count')
    expected = expected_epochs * len(store.config['scoring']['cases'])
    ctx = multiprocessing.get_context('spawn')
    done = ctx.Event()
    children = [ctx.Process(target=_worker, args=(str(root), str(store.root / store.config_name), done, interval))
                for _ in range(workers)]
    with file_lock(store.root / '.serve.lock', blocking=False):
        for child in children:
            child.start()
        previous = None
        stopped = False
        try:
            while True:
                require(all(p.exitcode in (None, 0) for p in children), 'A benchmark worker failed; preserve its call records')
                tasks = sorted(Path(store.config['source_tasks']).glob('*/task.json'))
                result = rank(store, tasks)
                counts = {k: sum(e['status_counts'][k] for e in result['epochs'])
                          for k in ('SCORED', 'FAILED', 'PENDING', 'UNCERTAIN')}
                finished = len(tasks) == expected and counts['SCORED'] == expected
                state = {'at': now(), 'status': 'COMPLETE' if finished else 'RUNNING',
                    'expected': expected, 'counts': counts, 'best': result['best'],
                    'workers': [{'pid': p.pid, 'exitcode': p.exitcode} for p in children]}
                write(store.root / 'progress.json', state)
                publish(root, out=root / 'benchmark-report')
                status = (tuple(counts.items()), result['best'])
                if status != previous:
                    print('BENCHMARK', counts, '/', expected, 'best epoch', result['best'], flush=True)
                    previous = status
                if finished:
                    write_new(store.root / 'complete.json', seal({'at': now(), 'ranking': artifact(store.root / 'ranking.json'),
                        'selection': artifact(store.root / 'selection.json'), 'expected': expected}))
                    break
                done.wait(interval)
        except KeyboardInterrupt:
            stopped = True
            print('Coordinator stopping; finishing active agent calls before exit.', flush=True)
        finally:
            done.set()
            for child in children:
                child.join()
        if stopped:
            write(store.root / 'progress.json', {'at': now(), 'status': 'STOPPED', 'expected': expected,
                                                'reason': 'Coordinator stopped after draining active calls'})
        require(all(p.exitcode == 0 for p in children), 'Benchmark worker stopped technically')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    serve(args.root, Store(args.config.parent, config=args.config.name), workers=args.workers)
