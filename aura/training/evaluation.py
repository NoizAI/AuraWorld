"""Per-epoch evaluation: inference, quantitative pair benchmark and model selection.

    plan(root, testset)            one task per (epoch, case): proxy + required subject references, fixed seed
    work(root, providers)          a GPU worker claims tasks by file lock and generates the video
    review(root, testset, agents)  charged quantitative scoring via training.benchmark
    rank(root, testset)            complete test-set quality scores -> ranking + selection

Training diagnostics use the same scorer with purpose=training_diagnostic and
an independent name. They never select the test-set checkpoint.
"""
from __future__ import annotations

import fcntl
from pathlib import Path

from ..core import Store, artifact, file_lock, initial_state, now, read, require, seal, sealed, verify, write, write_new
from ..providers import h3
from .experiment import epoch_checkpoints

SCHEMA = "worldharness-evaluation-v1"

def _folder(root: Path, name="evaluation") -> Path:
    path = Path(name)
    require(not path.is_absolute() and '..' not in path.parts and path.parts, 'Invalid evaluation namespace')
    return Path(root) / path


def _store(root: Path, testset=None, policy=None, name="evaluation", purpose="model_selection"):
    folder = _folder(root, name)
    if not (folder / "evaluation.json").exists():
        require(testset is not None and policy is not None, "Plan the evaluation first")
        folder.mkdir(parents=True, exist_ok=True)
        from .benchmark import protocol
        from .selection import DEFAULT as SELECTION_POLICY
        require(purpose in ('model_selection', 'training_diagnostic'), 'Unknown evaluation purpose')
        score_rule = protocol(testset)
        write(folder / "evaluation.json", seal({"schema": SCHEMA, "testset": testset["id"],
                                                "testset_sha256": testset["sha256"], "policy": policy,
                                                "scoring": score_rule, "purpose": purpose, "selection_policy": SELECTION_POLICY, "created_at": now()}))
        write(folder / "state.json", {**initial_state(), "schema": "worldharness-evaluation-state-v1"})
    return Store(folder, config="evaluation.json")


def plan(root: Path, testset: dict, *, policy: dict, include_base=False, seed=42, epochs=None, checkpoints=None,
         name="evaluation", purpose="model_selection", baseline=None, generation=None, reviewer=None):
    with file_lock(_folder(root, name) / '.plan.lock'):
        return _plan(root, testset, policy=policy, include_base=include_base, seed=seed,
                     epochs=epochs, checkpoints=checkpoints, name=name, purpose=purpose,
                     baseline=baseline, generation=generation, reviewer=reviewer)


def _plan(root: Path, testset: dict, *, policy: dict, include_base=False, seed=42, epochs=None, checkpoints=None,
          name="evaluation", purpose="model_selection", baseline=None, generation=None, reviewer=None):
    """Create missing tasks. `checkpoints` overrides discovery: [{"epoch": n, "path": p}, ...]."""
    require(not (include_base and baseline), 'Original base and initial-model epoch zero cannot share a label')
    require(baseline is None or baseline == 'initial_model',
            'Baseline must bind the initial model at epoch zero')
    folder = _folder(root, name)
    protocol_path = folder / 'inference-protocol.json'
    if baseline == 'initial_model':
        from .checkpoints import initial_model
        baseline = (read(protocol_path)['baseline'] if protocol_path.exists() else initial_model(root))
    if baseline is not None or generation is not None or reviewer is not None:
        experiment = Path(root) / 'experiment.json'
        count = read(experiment).get('config', {}).get('lora', {}).get('max_train_epochs') if experiment.exists() else None
        protocol = seal({'schema': 'worldharness-frozen-inference', 'testset': testset['sha256'],
                         'baseline': baseline, 'include_base': include_base, 'seed': seed,
                         'expected_epochs': ([0] if baseline or include_base else []) +
                             (list(epochs) if epochs is not None else list(range(1, count + 1)) if count else []),
                         'generation': generation or {}, 'reviewer': reviewer})
        if protocol_path.exists():
            from ..contracts.input_rules import protocol_content
            require(protocol_content(sealed(read(protocol_path))) == protocol_content(protocol), 'Frozen inference protocol changed')
        else:
            require(not list((folder / 'tasks').glob('*/task.json')), 'Use a separate evaluation namespace for a different inference protocol')
            write_new(protocol_path, protocol)
    else:
        require(not protocol_path.exists(), 'Pass the frozen inference protocol on resume')
    binding = artifact(protocol_path) if protocol_path.exists() else None
    store = _store(root, testset, policy, name, purpose)
    require(store.config["testset_sha256"] == testset["sha256"], "Evaluation was planned with another test set")
    tasks = _folder(root, name) / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    from .checkpoints import ready
    found = checkpoints if checkpoints is not None else (ready(root, verify_contents=False) if protocol_path.exists() else epoch_checkpoints(root))
    rows = ([baseline] if baseline else [{"epoch": 0, "path": None}] if include_base else []) + [c for c in found
                                                                       if epochs is None or c["epoch"] in epochs]
    require(len({r['epoch'] for r in rows}) == len(rows), 'Duplicate epoch model bindings')
    created = 0
    for epoch in rows:
        if epoch["path"] is not None and not epoch.get("sha256"):
            epoch = {**epoch, **artifact(epoch["path"])}
        for case in testset["cases"]:
            task_id = f"epoch-{epoch['epoch']:06d}-{case['case_id']}"
            folder = tasks / task_id
            task = {"task_id": task_id, "epoch": epoch["epoch"], "checkpoint": epoch["path"],
                                         "checkpoint_sha256": epoch.get("sha256"),
                                         "case_id": case["case_id"], "case": case["case"]["path"],
                                         "proxy": case["proxy"]["path"], "proxy_sha256": case["proxy"]["sha256"],
                                         "seed": seed, "frames": testset["frames"], "fps": testset["fps"],
                                         "size": testset["size"],
                                         "difficulty": case.get("difficulty", "unclassified"),
                                         "condition": case.get("condition", {"prompt": "", "references": []}), "prompt": ""}
            if binding:
                task.update(model_binding=epoch, inference_protocol=binding,
                            generation=generation or {}, groups=case.get('groups', {}))
                task = seal(task)
            if (folder / "task.json").exists():
                if binding:
                    require(read(folder / 'task.json') == task, 'Existing evaluation task binding changed')
                continue
            write_new(folder / 'task.json', task)
            created += 1
    return {"epochs": [e["epoch"] for e in rows], "cases": len(testset["cases"]), "created": created}


def _claim(folder: Path):
    handle = (folder / "task.lock").open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _tasks(root, name="evaluation"):
    return sorted((_folder(root, name) / "tasks").glob("*/task.json"))


def _request(path):
    folder = path.parent
    task = read(path)
    if task.get('inference_protocol'):
        sealed(task)
        verify(task['inference_protocol'])
    verify({'path': task['proxy'], 'sha256': task['proxy_sha256']})
    renderer = {"name": f"epoch{task['epoch']}",
                "lora": {"path": task["checkpoint"], "multiplier": 1.0,
                         **({"sha256": task["checkpoint_sha256"]} if task.get("checkpoint_sha256") else {})}
                if task["checkpoint"] else None}
    if task.get("checkpoint_sha256"):
        verify({"path":task["checkpoint"],"sha256":task["checkpoint_sha256"]})
    condition = task.get('condition', {})
    refs = condition.get('references', [])
    from ..contracts.conditioning import images as condition_images
    images = condition_images({'prompt': condition.get('prompt', ''), 'references': refs})
    request = {"proxy": task["proxy"], "images": images, "prompt": condition.get('prompt', ''),
               "image_roles": [{k: v for k, v in r.items() if k != 'reference'} for r in refs], "seed": task["seed"],
               "frames": task["frames"], "fps": task["fps"], "size": task["size"], "renderer": renderer}
    from ..core import write_new
    if (folder / 'request.json').exists():
        require(read(folder / 'request.json') == request, 'Interrupted evaluation request changed')
    else:
        write_new(folder / 'request.json', request)
    return request


def recover(root, *, name='evaluation'):
    """Settle locally proven inference outcomes; an intent is never sent again."""
    from ..core import ledger
    store = _store(root, name=name)
    known = store.snapshot().get('calls', {})
    for task_path in _tasks(root, name):
        folder = task_path.parent
        intent_path = folder / 'send-intent.json'
        if not intent_path.exists() or known.get(folder.name, {}).get('status') in ('SUCCEEDED', 'FAILED'):
            continue
        lock = _claim(folder)
        if lock is None: continue
        try:
            intent = read(intent_path)
            with store.transaction() as state:
                calls = ledger.book(state)
                calls.setdefault(folder.name, {**{k: intent[k] for k in ('case_id', 'stage', 'attempt', 'pid', 'host')},
                                               'folder': str(folder), 'status': 'INTENT', 'intent_at': intent['at']})
                call = calls[folder.name]
                if call['status'] not in ledger.OPEN + ('UNCERTAIN',): continue
                receipt = folder / 'receipt.json'
                evidence = {'host': ledger.host(), 'at': now()}
                if receipt.exists():
                    value = read(receipt)
                    verify(value['video'])
                    ledger.settle(state, folder.name, 'SUCCEEDED',
                                  evidence={**evidence, 'kind': 'provider_receipt', 'receipt': artifact(receipt)},
                                  output=value['video'])
                elif intent['host'] == ledger.host() and not ledger.process_alive(intent['pid']):
                    ledger.settle(state, folder.name, 'FAILED',
                                  evidence={**evidence, 'kind': 'pid_gone', 'pid': intent['pid']},
                                  reason='Inference process is gone without a complete provider receipt; never resend this task')
        finally:
            lock.close()


def work(root: Path, providers: dict, *, limit=None, name="evaluation", generator=None):
    """Claim independent tasks, encode a bounded group and sample them sequentially."""
    from contextlib import ExitStack
    from ..core import ledger
    protocol = _folder(root, name) / 'inference-protocol.json'
    store = _store(root, name=name) if protocol.exists() else None
    if store:
        recover(root, name=name)
    if protocol.exists():
        expected = read(protocol)['generation']
        # Empty legacy protocols did not bind a provider configuration. Once
        # explicitly frozen, bind every key; omitted defaults stay omitted.
        require(not expected or providers['video'] == expected,
                'Inference settings differ from the frozen protocol')
    fixture = providers['video'].get('kind') == 'fixture'
    owned = generator is None and not fixture
    generator = generator or (None if fixture else h3.ResidentH3(providers['video']))
    group_size = 1 if fixture else generator.group_size
    paths = iter(_tasks(root,name))
    done = 0
    exhausted = False
    try:
        while not exhausted and (limit is None or done < limit):
            with ExitStack() as claims:
                items = []
                while len(items) < group_size and (limit is None or done+len(items) < limit):
                    path = next(paths,None)
                    if path is None:
                        exhausted = True
                        break
                    folder = path.parent
                    if (folder/'receipt.json').exists() or (folder/'started.json').exists() or (folder/'send-intent.json').exists():
                        continue
                    lock = _claim(folder)
                    if lock is None:
                        continue
                    claims.callback(lock.close)
                    if (folder/'receipt.json').exists() or (folder/'started.json').exists() or (folder/'send-intent.json').exists():
                        continue
                    request = _request(path)
                    if store:
                        task = read(path)
                        with store.transaction() as state:
                            ledger.reserve(state, task['task_id'], case_id=task['case_id'], stage='VIDEO', attempt=1,
                                           limit=None, folder=folder, request_binding=artifact(folder / 'request.json'))
                    write(folder/'started.json',{'at':now(),'automatic_retry':False})
                    items.append((request,folder))
                if not items:
                    continue
                if fixture:
                    receipts = ((i,h3.fixture(request,folder,providers['video'])) for i,(request,folder) in enumerate(items))
                else:
                    receipts = generator.generate_many(items)
                for index,receipt in receipts:
                    write(items[index][1]/'receipt.json',receipt)
                    if store:
                        folder = items[index][1]
                        with store.transaction() as state:
                            ledger.mark(state, folder.name, 'SUCCEEDED', receipt=artifact(folder / 'receipt.json'),
                                        output=receipt.get('video'), gpu_seconds=receipt.get('gpu_seconds'))
                    done += 1
    finally:
        if owned:
            generator.close()
    return done


def review(root: Path, testset: dict, agents: dict, *, limit=None, max_calls=None, retry_budget=2, name="evaluation"):
    """Score generated pairs through the shared quantitative benchmark."""
    from . import benchmark
    active = benchmark.current(root) if name == 'evaluation' else None
    store = active or _store(root, name=name)
    require(isinstance(store.config.get('scoring'), dict),
            'Evaluation requires a quantitative benchmark configuration')
    require(store.config['testset_sha256'] == testset['sha256'], 'Benchmark test inputs differ')
    protocol_path = _folder(root, name) / 'inference-protocol.json'
    frozen = read(protocol_path).get('reviewer') if protocol_path.exists() else None
    reviewer = active.config['reviewer'] if active else frozen or agents['reviewer']
    if frozen:
        require(agents['reviewer'] == frozen, 'Evaluator differs from the frozen protocol')
    return benchmark.score_tasks(store, _tasks(root, name), reviewer, limit=limit,
                                 max_calls=max_calls, retry_budget=retry_budget)


def rank(root: Path, testset: dict, *, name="evaluation"):
    """Aggregate and select models using complete quantitative test scores."""
    from . import benchmark
    store = (benchmark.current(root) if name == 'evaluation' else None) or _store(root, name=name)
    require(isinstance(store.config.get('scoring'), dict),
            'Evaluation requires a quantitative benchmark configuration')
    require(store.config['testset_sha256'] == testset['sha256'], 'Benchmark test inputs differ')
    return benchmark.rank(store, _tasks(root, name))


def pending(root: Path, name="evaluation"):
    """Tasks without a generation receipt: (never started, started without a receipt = uncertain)."""
    fresh, uncertain = [], []
    for path in _tasks(root, name):
        folder = path.parent
        if (folder / "receipt.json").exists():
            continue
        (uncertain if (folder / "started.json").exists() or (folder / 'send-intent.json').exists() else fresh).append(folder.name)
    return fresh, uncertain


def status(root: Path, name="evaluation"):
    from . import benchmark
    active = benchmark.current(root) if name == 'evaluation' else None
    results = (active.root if active else _folder(root, name)) / 'results'
    state_path = _folder(root, name) / 'state.json'
    calls = read(state_path).get('calls', {}) if state_path.exists() else {}
    rows = {}
    for path in _tasks(root, name):
        task = read(path)
        folder = path.parent
        score = results / task['task_id'] / 'result.json'
        terminal = calls.get(task['task_id'], {}).get('status')
        state = (read(score)['status'].lower() if score.exists() else "generated" if (folder / "receipt.json").exists()
                 else terminal.lower() if terminal in ('FAILED', 'UNCERTAIN')
                 else "started" if (folder / "started.json").exists() else "pending")
        rows.setdefault(task["epoch"], {}).setdefault(state, 0)
        rows[task["epoch"]][state] += 1
    return rows


def prepare_supplement(root, label, testset, *, settings, providers, authorization):
    """Freeze an additive evaluation namespace without editing the trained experiment."""
    from ..core import identifier, sealed
    from .checkpoints import ready
    root = Path(root).resolve()
    name = 'supplementary-evaluations/' + identifier(label)
    folder = _folder(root, name)
    require(authorization and read(root / 'train-latest.json')['returncode'] == 0,
            'Supplement requires authorization and completed training')
    from ..proxy.testsets import validate
    validate(sealed(testset))
    require(testset.get('timing') in ('before_training_supplement', 'post_training_supplement', 'during_training_supplement'),
            'Label supplementary test inputs explicitly')
    settings = {**settings, 'name': name, 'include_base': False, 'baseline': 'initial_model',
                'reviewer': settings['agents']['reviewer'], 'generation': providers['video']}
    checkpoints = ready(root)
    expected = read(root / 'experiment.json')['config']['lora']['max_train_epochs']
    require({r['epoch'] for r in checkpoints} == set(range(1, expected + 1)), 'Saved complete checkpoints are missing')
    with file_lock(folder / '.prepare.lock'):
        config = seal({'schema': 'worldharness-supplementary-evaluation', 'source': artifact(root / 'experiment.json'),
                       'testset': testset, 'settings': settings, 'providers': providers,
                       'authorization': authorization, 'expected_epochs': [0, *range(1, expected + 1)]})
        path = folder / 'supplement.json'
        if path.exists():
            from ..contracts.input_rules import protocol_content
            require(protocol_content(sealed(read(path))) == protocol_content(config), 'Supplement inputs changed')
        else: write_new(path, config)
        plan(root, testset, policy=testset.get('policy', {}), checkpoints=checkpoints, name=name,
             seed=settings.get('seed', 42), baseline='initial_model',
             generation=settings['generation'], reviewer=settings['reviewer'])
    return path
