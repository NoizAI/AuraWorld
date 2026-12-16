"""Live experiment page: loss, independently scored epoch results, and synchronized conditions.

Read-only consumers of training/evaluation records. Presentation never grants a verdict or score.
"""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import os
import shutil
import tempfile

from ..core import artifact, digest, file_lock, now, read, require, verify, write, write_text


@lru_cache(maxsize=512)
def _binding(path, size, mtime):
    return artifact(path)


@lru_cache(maxsize=512)
def _description(path, size, mtime):
    return read(path).get('description', '')


def _media(path, out, expected=None):
    path = Path(path)
    stat = path.stat()
    binding = _binding(str(path), stat.st_size, stat.st_mtime_ns)
    require(expected is None or expected == binding['sha256'], 'Report media changed')
    name = binding['sha256'] + path.suffix.lower()
    target = out / 'media' / name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.' + name, suffix='.copy', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(path, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return 'media/' + name


def losses(root):
    rows = defaultdict(dict)
    warnings = []
    for path in sorted((root / 'metrics').glob('rank-*.jsonl')):
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if i != len(lines) - 1:
                    warnings.append('Unreadable training log entry in ' + path.name)
                continue   # A concurrent writer may not have finished its final line yet.
            values = [x['loss/video'] for x in row.get('losses', []) if 'loss/video' in x]
            if values:
                # A resumed epoch may supersede an earlier partial attempt on the same rank.
                rows[row['step']][path.name] = sum(values) / len(values)
    return [{'step': step, 'loss': sum(v.values()) / len(v), 'ranks': len(v)} for step, v in sorted(rows.items())], warnings


def snapshot(root, out, *, name="evaluation"):
    root, out = Path(root), Path(out)
    experiment = read(root / 'experiment.json')
    config = experiment.get('config', {})
    quality_root = root / name
    pointer = quality_root / 'benchmark-current.json'
    if pointer.exists():
        quality_root = verify(read(pointer)['benchmark']).parent
    config_path = quality_root / ('benchmark.json' if pointer.exists() else 'evaluation.json')
    evaluation_config = read(config_path) if config_path.exists() else {}
    labels = {'camera': 'Camera', 'spatial': 'Spatial layout', 'action_physics': 'Action and physics', 'subjects': 'Subjects',
              'temporal': 'Temporal stability', 'appearance': 'Scene appearance', 'visual_quality': 'Visual quality'}
    weights = evaluation_config.get('scoring', {}).get('rubric', {}).get('dimensions', {})
    weight_text = ', '.join(f"{labels.get(k, k)} {v['weight']}%" for k, v in weights.items())
    ranking_path = quality_root / 'ranking.json'
    ranking = read(ranking_path) if ranking_path.exists() else {'epochs': [], 'best': None}
    if ranking.get('testset_sha256') and evaluation_config.get('testset_sha256'):
        require(ranking['testset_sha256'] == evaluation_config['testset_sha256'], 'Report ranking belongs to a different test set')
    rubric = evaluation_config.get('scoring', {}).get('rubric', {})
    if ranking.get('rubric') and rubric.get('id'):
        require(ranking['rubric'] == rubric['id'], 'Report ranking uses a different scoring rule')
    initial_model = ranking.get('initial_model')
    tasks = []
    for path in sorted((root / name / 'tasks').glob('*/task.json')):
        row, folder = read(path), path.parent
        binding = row.get('model_binding', {})
        if row['epoch'] == 0 and binding.get('kind') in ('initial_lora', 'original_base'):
            require(initial_model is None or initial_model == binding, 'Epoch zero model bindings disagree')
            initial_model = binding
        video_path = folder / 'video.mp4'
        receipt = folder / 'receipt.json'
        result_path = quality_root / 'results' / row.get('task_id', folder.name) / 'result.json'
        verdict = read(result_path) if result_path.exists() else next((
            e.get('case_scores', {}).get(row['case_id'], {}) for e in ranking['epochs']
            if e['epoch'] == row['epoch']), {})
        states = {'SCORED': 'Scored', 'FAILED': 'Scoring failed',
                  'UNCERTAIN': 'Scoring outcome unconfirmed', 'PENDING': 'Scoring'}
        state = (states.get(verdict.get('status')) or ('Awaiting score' if receipt.exists() else 'Inference in progress or unconfirmed' if (folder / 'started.json').exists() else 'Awaiting inference'))
        if verdict.get('origin') == 'inference':
            state = 'Inference failed' if verdict['status'] == 'FAILED' else 'Inference outcome unconfirmed'
        references = [{**{k: v for k, v in ref.items() if k != 'reference'},
                       'url': _media(ref['reference']['path'], out, ref['reference']['sha256'])}
                      for ref in row.get('condition', {}).get('references', [])]
        case_path = Path(row['case'])
        case_stat = case_path.stat()
        description = _description(str(case_path), case_stat.st_size, case_stat.st_mtime_ns)
        scored = verdict if verdict.get('status') == 'SCORED' else None
        tasks.append({'epoch': row['epoch'], 'case_id': row['case_id'], 'difficulty': row.get('difficulty'),
                      'description': description, 'state': state, 'groups': row.get('groups', {}),
                      'delta_from_initial': next((e.get('baseline_deltas', {}).get(row['case_id']) for e in ranking['epochs'] if e['epoch'] == row['epoch']), None),
                      'camera_metrics': evaluation_config.get('scoring', {}).get('cases', {}).get(row['case_id'], {}).get('camera_metrics'),
                      'complexity_target': evaluation_config.get('scoring', {}).get('cases', {}).get(row['case_id'], {}).get('complexity_target'),
                      'status': verdict.get('status'), 'score': scored['score'] if scored else None,
                      'dimensions': verdict.get('dimensions', {}),
                      'evidence_limited_dimensions': verdict.get('evidence_limited_dimensions', []),
                      'technical_reason': verdict.get('reason'),
                      'reasons': [d['description'] for d in verdict.get('defects', [])],
                      'proxy': _media(row['proxy'], out, row['proxy_sha256']),
                      'video': _media(video_path, out) if receipt.exists() and video_path.exists() else None,
                      'condition': {'prompt': row.get('condition', {}).get('prompt', ''), 'references': references}})
    points, warnings = losses(root)
    ready = [read(p) for p in sorted((root / 'checkpoints/ready').glob('epoch-*.json'))]
    boundaries = {int(r['epoch']): int(r['step']) for r in ready if r.get('step')}
    last = 0
    epoch_losses = {}
    for epoch, end in sorted(boundaries.items()):
        values = [p['loss'] for p in points if last < p['step'] <= end]
        epoch_losses[epoch] = sum(values) / len(values) if values else None
        last = end
    live = read(root / name / 'live.json') if (root / name / 'live.json').exists() else None
    protocol = root / name / 'inference-protocol.json'
    settings = config.get('evaluation', {})
    first = 0 if settings.get('include_base') or settings.get('baseline') else 1
    expected = (read(protocol)['expected_epochs'] if protocol.exists() else
                list(range(first, config.get('lora', {}).get('max_train_epochs', 0) + 1)))
    epochs = [{**r, 'score_complete': r.get('complete', False)}
              for r in ranking['epochs']]
    policy = ranking.get('selection', {}).get('policy', evaluation_config.get('selection_policy', {}))
    selection_text = (f"Within {policy.get('tolerance', 0.5)} points of the highest mean, prefer a local peak followed by {policy.get('decline_epochs', 2)} consecutive epochs of decline"
                      if policy.get('kind') == 'near_best_peak' else 'Select the highest mean score. Break ties by P10, then by the earliest epoch')
    return {'experiment': config.get('experiment', root.name), 'fixture': experiment.get('fixture', False),
            'updated_at': now(), 'tasks': tasks, 'epochs': epochs, 'best': ranking.get('best'),
            'loss': points, 'epoch_losses': epoch_losses, 'ready_epochs': [r['epoch'] for r in ready],
            'warnings': warnings, 'live': live, 'evaluation_namespace': name,
            'testset': evaluation_config.get('testset'), 'testset_sha256': evaluation_config.get('testset_sha256'),
            'evaluated_at': ranking.get('at'), 'initial_model': initial_model,
            'comparison_key': {'testset_sha256': evaluation_config.get('testset_sha256'), 'rubric_sha256': digest(rubric)},
            'rubric': rubric.get('id'), 'purpose': evaluation_config.get('purpose', 'model_selection'),
            'expected_epochs': expected,
            'case_count': len(evaluation_config.get('scoring', {}).get('cases', {})),
            'selection': ranking.get('selection'),
            'score_rule': ('Overall score (0–100)' + (' · ' + weight_text if weight_text else '') + '. ' +
                           ('Training diagnostics identify weaknesses. They do not affect model selection.' if evaluation_config.get('purpose') == 'training_diagnostic' else
                            'Only complete test sets count toward model selection. ' + selection_text + '.')),
            'input_contract': 'Inputs include the proxy and any required subject references. Scene repairs are excluded.'}


def publish(root, *, out=None, scene_id=None, entry_id=None, name="evaluation"):
    """Publish the live experiment view; with `scene_id`, register it in the report hub.

    The hub supplies the source document's base URL, so data and media keep resolving
    against the running publisher. A standalone view also accepts a `source` URL parameter.
    """
    root = Path(root)
    out = Path(out) if out is not None else (root / 'report' if name == 'evaluation' else root / name / 'report')
    out.mkdir(parents=True, exist_ok=True)
    # A single publisher owns a live report; preserve playing videos via incremental browser updates.
    data = snapshot(root, out, name=name)
    write(out / 'progress.json', data)
    page = publish_view(out)
    _register_view(root, page, data)
    if scene_id:
        page = register_in_hub(page, out, scene_id, entry_id or (root.name if name == 'evaluation' else
                               root.name + '-' + Path(name).name), root=root, name=name)
    return page


def register_in_hub(page, out, scene_id, entry_id, *, root=None, name="evaluation"):
    """Link this experiment's view into the hub without copying its media or its data."""
    from . import hub
    root = Path(root) if root is not None else Path(out).parent
    config = read(root / 'experiment.json')['config']
    progress = read(Path(out) / 'progress.json')
    diagnostic = progress.get('purpose') == 'training_diagnostic'
    # Every namespace is selectable inside the experiment's single training page.
    source = page if diagnostic else publish_view(root / 'report')
    if name != 'evaluation' and not (root / 'report/progress.json').exists():
        publish(root)
    return hub.register(scene_id, 'diagnostics' if diagnostic else 'training',
                        config.get('experiment', entry_id), source,
                        title='Training diagnostics' if diagnostic else entry_id, status='Training and evaluation',
                        experiment_id=config.get('experiment', entry_id),
                        round_number=None if diagnostic else hub.experiment_round(root),
                        members=['evaluation/' + entry_id] if name != 'evaluation' else ())


def _register_view(root, page, data, *, label=None):
    from . import hub
    destination = hub.report_root()
    registry = root / 'report/evaluations.json'
    testset = data.get('testset') or data.get('evaluation_namespace', 'evaluation')
    test_entry = {}
    if (destination / 'catalog.json').exists():
        test_entry = next((r for scene in read(destination / 'catalog.json')['scenes'].values()
                           for r in scene['entries'].values() if r.get('testset_id') == testset
                           and r.get('stage') == 'proxy-test'), {})
    label = label or test_entry.get('title')
    if not label:
        count = data.get('case_count') or len({r['case_id'] for r in data['tasks']})
        label = 'Test set · ' + hub.case_count(count)
    with file_lock(registry.with_suffix('.lock')):
        value = read(registry) if registry.exists() else {'views': {}}
        previous = value['views'].get(testset)
        if data.get('pending_reason') and previous and not previous.get('pending'):
            return
        value['round_number'] = hub.experiment_round(root)
        value['views'][testset] = {'label': label, 'source': os.path.relpath(page, root / 'report'),
                                  'testset': testset, 'round_number': test_entry.get('round_number'),
                                  'comparison_key': data.get('comparison_key'),
                                  'pending': bool(data.get('pending_reason'))}
        write(registry, value)


@lru_cache(maxsize=32)
def _initial_model(root):
    config = read(Path(root) / 'experiment.json')['config']
    initial = config.get('initial_lora')
    if not initial:
        return {'kind': 'original_base', 'epoch': 0}
    source = Path(initial['path']).parent.parent
    binding = {**initial, 'kind': 'initial_lora', 'epoch': 0, 'source_epoch': None}
    for path in sorted((source / 'checkpoints/ready').glob('epoch-*.json')):
        marker = read(path)
        if (marker['checkpoint']['path'] == initial['path']
                and marker['checkpoint']['sha256'] == initial['sha256']):
            binding.update(source_epoch=marker['epoch'], source_experiment=artifact(source / 'experiment.json'))
            break
    return binding


def pending_testset(experiment, testset_id, *, accepted, target, label, frozen=False):
    """Show a declared, unfinished test input set without creating evaluation tasks."""
    root = Path(experiment).resolve()
    registry = root / 'report/evaluations.json'
    if registry.exists():
        previous = read(registry)['views'].get(testset_id)
        if previous and not previous.get('pending'):
            return
    config = read(root / 'experiment.json')['config']
    base = read(root / 'report/progress.json') if (root / 'report/progress.json').exists() else snapshot(root, root / 'report')
    initial = _initial_model(str(root))
    if initial and initial.get('source_experiment'):
        from .hub import experiment_round
        source = Path(initial['source_experiment']['path']).parent
        initial = {**initial, 'source_round': experiment_round(source)}
    data = {**base, 'updated_at': now(), 'tasks': [], 'epochs': [], 'best': None, 'selection': None,
            'testset': testset_id, 'testset_sha256': None, 'comparison_key': None, 'rubric': None,
            'initial_model': initial, 'case_count': target,
            'expected_epochs': list(range(config['lora']['max_train_epochs'] + 1)),
            'pending_reason': f'Accepted {accepted}/{target} test inputs · ' + ('Frozen' if frozen else 'Pending freeze') + '. Inference and scoring have yet to start.',
            'warnings': [], 'live': None, 'evaluation_namespace': None}
    out = root / 'report/testsets' / testset_id
    write(out / 'progress.json', data)
    page = publish_view(out)
    _register_view(root, page, data, label=label)


def publish_view(out):
    """Publish presentation assets separately from a running experiment's frozen publisher.

    The view can read another report through its ``source`` URL parameter. No experiment,
    evaluation record, media binding or progress snapshot is rewritten here.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assets = Path(__file__).with_name('training_assets')
    for name in ('index.html', 'training.css', 'training.js'):
        target = out / name
        content = (assets / name).read_text()
        if not target.exists() or target.read_text() != content:
            write_text(target, content)
    return out / 'index.html'


class LiveReport:
    """A CPU-only publisher also keeps loss visible when no concurrent inference GPU was assigned."""
    def __init__(self, root, interval=3):
        import threading
        self.root, self.interval = Path(root), interval
        self.done = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name='training-report', daemon=True)

    def _run(self):
        try:
            while not self.done.wait(self.interval):
                publish(self.root)
        except Exception as error:
            self.error = error

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.done.set()
        self.thread.join()
        if exc_type is None:
            if self.error:
                raise self.error
            publish(self.root)
