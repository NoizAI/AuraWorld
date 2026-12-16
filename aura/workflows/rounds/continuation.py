"""Automatic post-training rounds, with a durable handoff to proxy construction.

The round owns selection, diagnostics, branch requests, video fallback, dataset
mixing and training. Proxy construction fulfils requests through submit_proxy;
it does not own video retries, dataset adoption or resource authorization.
"""
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
import multiprocessing
import sys
import time

from ...core import (Store, artifact, digest, file_lock, identifier, initial_state, now,
                    read, require, seal, sealed, verify, write, write_new)
from ...core.paths import rounds_root
from ...training import benchmark, diagnostics, evaluation
from ...training.selection import choose

SCHEMA = 'worldharness-continuation-v1'


def _evaluations_complete(ranking, config):
    expected = set(range(1, config.get('lora', {}).get('max_train_epochs', 10)+1))
    if config.get('evaluation', {}).get('baseline') == 'initial_model': expected.add(0)
    return expected <= {e['epoch'] for e in ranking['epochs'] if e['complete']}


def production_settings(spec):
    a = {'threshold': 85, 'max_sources': 30, 'variants': 4, **spec.get('augmentation', {})}
    require(type(a['threshold']) in (int, float) and 0 <= a['threshold'] <= 100, 'Invalid weak-score threshold')
    require(type(a['max_sources']) is int and a['max_sources'] > 0 and type(a['variants']) is int and a['variants'] > 0,
            'Positive source and variant counts required')
    b = spec.get('complex_count', 80)
    require(type(b) is int and b >= 0, 'Invalid complex proxy count')
    require(set(a) == {'threshold', 'max_sources', 'variants'}, 'Unknown augmentation option')
    attempts = {'quality_attempts': 3, 'fallback_attempts': 3, **spec.get('production', {})}
    require(set(attempts) == {'quality_attempts', 'fallback_attempts'} and
            all(type(v) is int and v > 0 for v in attempts.values()), 'Invalid VIDEO attempt limits')
    return a, b, attempts


def create(round_id, spec):
    identifier(round_id)
    root = rounds_root() / round_id
    require(spec.get('authorization'), 'Record the authorization for automatic continuation')
    parent = Path(spec['parent_experiment']).resolve()
    experiment = read(parent / 'experiment.json')
    require(read(parent / 'train-latest.json')['returncode'] == 0, 'Parent training did not finish successfully')
    quality = benchmark.current(parent)
    quality_root = quality.root if quality else parent / 'evaluation'
    ranking = sealed(read(quality_root / 'ranking.json'))
    expected = experiment['config'].get('lora', {}).get('max_train_epochs', 10)
    required_epochs = set(range(1, expected+1)) | ({0} if ranking.get('initial_model') else set())
    require({e['epoch'] for e in ranking['epochs'] if e['complete']} >= required_epochs,
            'Finish the complete parent benchmark before starting another round')
    decision = ranking['selection'] if ranking.get('initial_model') else choose(ranking['epochs'])
    if spec.get('selection_record'):
        selection_path = verify(spec['selection_record'])
        record = sealed(read(selection_path))
        shown = sealed(read(verify(record['presentation'], selection_path.parents[2])))
        require(shown['rows'][-1]['sha256'] == ranking['sha256'], 'Selection belongs to a different ranking')
        require(record['gate'] == 'select' and record['decision'] == 'APPROVE', 'Missing checkpoint release')
        decision = {'epoch': record['selection'], 'policy': {'kind': 'round_decision',
                    'record': spec['selection_record']}}
    selected = next((e for e in ranking['epochs'] if e['epoch'] == decision['epoch'] and e['complete']), None)
    require(selected, 'The selected epoch must have complete evaluation results')
    require(selected.get('checkpoint'),
            'The initial base model remains selected; no trained adapter is eligible for automatic continuation')
    checkpoint = {**artifact(selected['checkpoint']), 'epoch': selected['epoch']}
    require(checkpoint['sha256'] == selected['checkpoint_sha256'], 'Selected checkpoint changed')
    dataset = Path(experiment['config']['dataset']) / 'manifest.json'
    testset = Path(experiment['config']['testset'])
    source = sealed(read(dataset))
    from ...contracts.conditioning import CONTRACT, POLICY
    require(source.get('contract', CONTRACT if spec.get('mode') == 'fixture' else None) == CONTRACT,
            'Parent training input contract is not supported for continuation')
    exclusions = [artifact(dataset)]
    for path in spec.get('exclusion_datasets', []):
        binding = artifact(path)
        excluded = sealed(read(verify(binding)))
        require(excluded.get('records'), 'Exclusion dataset is empty')
        if binding not in exclusions:
            exclusions.append(binding)
    require(not source.get('fixture') or spec.get('mode') == 'fixture', 'Fixture data needs fixture mode')
    require(source['records'], 'Parent dataset is empty')
    first_run = Path(source['records'][0]['source']['export']).parents[2] / 'run.json'
    first = sealed(read(first_run))
    a, b, attempts = production_settings(spec)
    training = deepcopy(experiment['config'])
    for key in ('experiment', 'dataset', 'gpus', 'evaluation_gpus', 'initial_lora', 'cache_root', 'case_ids', 'output_root'):
        training.pop(key, None)
    training.get('evaluation', {}).pop('gpus', None)
    reviewer = spec['agents']['reviewer']
    training.setdefault('evaluation', {})['agents'] = spec['agents']
    training['initial_lora'] = {k: checkpoint[k] for k in ('path', 'sha256')}
    reference = sealed(read(testset))['reference']
    from .testsets import configuration as test_configuration
    training['evaluation'].update(include_base=False, baseline='initial_model')
    config = seal({'schema': SCHEMA, 'id': round_id, 'spec_digest': digest(spec),
        'parent_experiment': artifact(parent / 'experiment.json'), 'parent_dataset': artifact(dataset),
        'exclusion_datasets': exclusions,
        'testset': artifact(testset), 'first_run': artifact(first_run),
        'parent_ranking': artifact(quality_root / 'ranking.json'), 'checkpoint': checkpoint,
        'selection_policy': decision['policy'], 'augmentation': a, 'complex_count': b,
        'authorization': spec['authorization'], 'scene_id': source['records'][0]['scene_id'],
        'providers': spec['providers'], 'diagnostic_providers': spec.get('diagnostic_providers', spec['providers']),
        'base_weights_lock': artifact(spec['base_weights_lock']) if spec.get('base_weights_lock') else None,
        'agents': spec['agents'], 'resources': spec.get('resources', {}),
        'share_diagnostic_devices': spec.get('share_diagnostic_devices', False),
        'mode': spec.get('mode', 'production'), 'training': training,
        'test_policy': test_configuration(spec.get('test_policy') or {}),
        'production': {**attempts, 'new_to_old': [2, 1],
            'round_config': {**{k: first[k] for k in ('reference_policy', 'prompt_budget') if k in first},
                             'input_policy': POLICY},
            'profile': first['profile']}})
    with file_lock(root / '.create.lock'):
        if (root / 'continuation.json').exists():
            require(sealed(read(root / 'continuation.json')) == config, 'Round inputs changed')
        else:
            if (root / 'selection.json').exists():
                recorded = sealed(read(root / 'selection.json'))
                require(recorded['checkpoint'] == checkpoint and recorded['epoch'] == decision['epoch'], 'Selection changed')
            else:
                write_new(root / 'selection.json', seal({**decision, 'checkpoint': checkpoint,
                    'source_ranking': config['parent_ranking']}))
            diagnostics.prepare(root / 'diagnostics', dataset=dataset, checkpoint=checkpoint,
                reference=reference, providers=config['diagnostic_providers'], reviewer=reviewer)
            write_new(root / 'state.json', {**initial_state(), 'stage': 'DIAGNOSTICS', 'sources': {},
                'proxies': {}, 'controllers': [], 'dataset': None, 'experiment': None})
            write_new(root / 'continuation.json', config)
    result = Continuation(root)
    if spec.get('proxy_production'):
        from .proxies import configure
        configure(result, spec['proxy_production'], actor='user', evidence=spec['authorization'])
    result.refresh()
    return root


class Continuation:
    def __init__(self, root):
        path = Path(root)
        self.root = path if path.is_absolute() else rounds_root() / path
        self.store = Store(self.root, config='continuation.json')
        self.config = self.store.config
        require(self.config['schema'] == SCHEMA, 'Unknown continuation schema')
        from ...proxy.testsets import RouteCache
        self.routes = RouteCache()

    @property
    def diagnostic_root(self):
        binding = self.config.get('diagnostic_source')
        return verify(binding).parent if binding else self.root / 'diagnostics'

    def authorize_training(self, *, gpus, evaluation_gpus=None,
                           agent_overrides=None, actor, evidence):
        """Allocate the next training stage without rewriting the round's frozen inputs."""
        require(actor and str(evidence).strip(), 'Training allocation needs the actual authorization')
        gpus = list(gpus or [])
        evaluation_gpus = list(evaluation_gpus or [])
        devices = gpus + evaluation_gpus
        require(gpus and all(type(g) is int and g >= 0 for g in devices),
                'Allocate explicit nonnegative GPU indices')
        require(len(set(devices)) == len(devices),
                'Training and concurrent evaluation require distinct GPU indices')
        require(isinstance(agent_overrides or {}, dict) and
                set(agent_overrides or {}) <= {'reviewer', 'proposer'} and
                all(isinstance(v, dict) for v in (agent_overrides or {}).values()), 'Invalid evaluation agent overrides')
        with self.store.transaction() as state:
            require(state['stage'] not in ('TRAINING', 'DONE'), 'Do not change resources during or after training')
            record = seal({'at': now(), 'actor': actor, 'evidence': evidence,
                           'training_gpus': gpus, 'evaluation_gpus': evaluation_gpus,
                           'agent_overrides': agent_overrides or {}})
            path = self.root / 'allocations' / (digest(record) + '.json')
            write_new(path, record)
            state['training_allocation'] = artifact(path)
        return record

    def authorize_video(self, *, gpus, actor, evidence, agent_overrides=None, workers=None):
        """Record an idle VIDEO allocation; keep frozen runs and their model inputs intact."""
        require(actor and str(evidence).strip(), 'Video allocation needs the actual authorization')
        require(gpus and all(type(g) is int and g >= 0 for g in gpus) and len(set(gpus)) == len(gpus),
                'Allocate distinct nonnegative GPU indices')
        require(set(agent_overrides or {}) <= {'reviewer', 'proposer'}, 'Invalid VIDEO agent roles')
        # The supervisor owns dispatch; change allocation only while it is stopped.
        with file_lock(self.root / '.serve.lock', blocking=False):
            for path in (self.root / 'controllers').glob('*/controller.json'):
                with file_lock(path.parent / 'serve.lock', blocking=False):
                    from ...controller import Controller, ACTIVE
                    jobs = Controller(path.parent).store.snapshot()['tasks'].values()
                    require(not any(j['status'] in (*ACTIVE, 'UNCERTAIN') for j in jobs),
                            'Drain or settle VIDEO work before changing resources')
            record = seal({'at': now(), 'actor': actor, 'evidence': evidence,
                           'video_gpus': list(gpus), 'agent_overrides': agent_overrides or {},
                           'production_workers': {**self.config['resources'].get('production_workers', {}),
                                                  **(workers or {})}})
            path = self.root / 'allocations' / (digest(record) + '.json')
            write_new(path, record)
            with self.store.transaction() as state:
                state['video_allocation'] = artifact(path)
        return record

    def video_resources(self):
        resources = dict(self.config['resources'])
        binding = self.store.snapshot().get('video_allocation')
        if binding:
            allocation = sealed(read(verify(binding)))
            resources.update({k: allocation[k] for k in ('video_gpus', 'agent_overrides', 'production_workers')})
        if self.config.get("share_diagnostic_devices") and not resources.get("diagnostic_gpus"):
            resources["diagnostic_gpus"] = resources.get("video_gpus", [])
        return resources

    def training_resources(self):
        resources = dict(self.config['resources'])
        binding = self.store.snapshot().get('training_allocation')
        allocation = sealed(read(verify(binding))) if binding else resources
        require(not allocation.get('evaluation_slurm'), 'Assign local evaluation GPUs before training')
        if binding:
            resources.update({k: allocation[k] for k in ('training_gpus', 'evaluation_gpus')})
            resources['agent_overrides'] = allocation.get('agent_overrides') or {}
        return resources

    def refresh(self):
        """Admit weak sources once, up to the frozen cap; publish durable proxy work requests."""
        rules = self.config['augmentation']
        diag = self.diagnostic_root
        ranking_path = (verify(self.config['diagnostic_ranking']) if self.config.get('diagnostic_ranking')
                        else diag / 'evaluation/ranking.json')
        ranking = read(ranking_path) if ranking_path.exists() else {'epochs': []}
        complete = bool(ranking['epochs']) and all(e['complete'] for e in ranking['epochs'])
        inputs = read(diag / 'diagnostics.json')['inputs']
        cases = {r['case_id']: r for r in inputs['cases']}
        admitted_ids = None
        if self.config.get('test_policy'):
            from .testsets import stratified_sources
            candidates = {cid: score for epoch in ranking['epochs'] for cid, score in epoch['case_scores'].items()
                          if score['status'] == 'SCORED' and score['score'] < rules['threshold']}
            admitted_ids = set(stratified_sources(candidates, cases, rules['max_sources'], diag)) if complete else set()
        with self.store.transaction() as state:
            for epoch in ranking['epochs']:
                for cid, score in sorted(epoch['case_scores'].items()):
                    if admitted_ids is not None and cid not in admitted_ids: continue
                    if (cid in state['sources'] or len(state['sources']) >= rules['max_sources'] or
                            score['status'] != 'SCORED' or score['score'] >= rules['threshold']):
                        continue
                    source = diag / 'evaluation/results' / f"epoch-{epoch['epoch']:06d}-{cid}" / 'result.json'
                    outcome = score.get('outcome')
                    require(outcome, 'Weak-source selection needs an immutable scoring outcome')
                    verify(outcome) if Path(outcome['path']).is_absolute() else verify(outcome, diag / 'evaluation')
                    state['sources'][cid] = {'score': score['score'], 'result': artifact(source),
                                            'outcome': outcome, 'admitted_at': now()}
            state['diagnostics_complete'] = complete
            if not state.get('dataset'):
                building = 'TESTSET_READY' if state.get('active_testset') else 'TEST_PROXIES'
                state['stage'] = (building if self.config.get('purpose') == 'supplementary_test_inputs' else
                                  'PROXIES_AND_VIDEO' if state['proxies'] or (self.root / 'proxy-production/config.json').exists()
                                  else 'WAITING_PROXY_BUILDER' if complete else 'DIAGNOSTICS')
        state = self.store.snapshot()
        common = {'schema': 'worldharness-round-proxy-request-v1', 'round': artifact(self.root / 'continuation.json'),
            'exclude_datasets': self.config.get('exclusion_datasets', [self.config['parent_dataset']]), 'holdouts': [self.config['testset']],
            'deduplicate_across_branches': True, 'acceptance': 'program_checked_unique_proxy_with_subject_references',
            'authorization': self.config['authorization'],
            'proxy_settings': {k: inputs[k] for k in ('frames', 'fps', 'size')}}
        requests = []
        for cid, source in state['sources'].items():
            for index in range(1, rules['variants']+1):
                requests.append({**common, 'id': f'A-{cid}-{index}', 'route': 'A', 'parent': cid, 'variant': index,
                    'source': cases[cid], 'diagnosis': source,
                    'objective': 'Preserve the observed weak capability; design distinct executable controls.'})
        for index in range(1, self.config['complex_count']+1):
            requests.append({**common, 'id': f'B-{index:04d}', 'route': 'B',
                'objective': 'Increase measured camera, route, subject or physical complexity within scene capabilities.'})
        from .testsets import split_requests
        requests = split_requests(self, requests, common, cases)
        for request in requests:
            path = self.root / 'proxy-requests' / (request['id'] + '.json')
            if not path.exists():
                write(path, seal(request))
        # The proxy worker may finish B while A and the evaluation split are still being published.
        if complete and state.get("published_request_count") != len(requests):
            with self.store.transaction() as latest:
                latest["published_request_count"] = len(requests)
        return self.status()

    def submit_proxy(self, request_id, handoff):
        """Builder integration boundary: accept a verified standard handoff exactly once."""
        from ..video.imported import validate, create_run
        from ..video.images import POLICY_FIELDS
        from ...prompting import BUDGET_FIELDS, INPUT_STRATEGY_FIELDS
        from .proxies import check_admission
        identifier(request_id)
        request_path = self.root / 'proxy-requests' / (request_id + '.json')
        request = sealed(read(request_path))
        handoff = Path(handoff).resolve()
        manifest = sealed(read(handoff))
        case = validate(manifest, handoff.parent)
        from .testsets import is_rejected
        if self.config.get('test_policy'):
            require('subject_observation' in case, 'Round test policy requires rendered subject observation evidence')
        if request.get('proxy_settings'):
            require(all(manifest['proxy_settings'][k] == v for k,v in request['proxy_settings'].items()),
                    'Proxy geometry differs from the frozen training protocol')
        with file_lock(self.root / '.submit.lock'):
            require(not is_rejected(self, case['case_id'], manifest['products']['case']['sha256']),
                    'This exact proxy input has a recorded admission rejection')
            state = self.store.snapshot()
            if request_id in state['proxies']:
                require(state['proxies'][request_id]['handoff'] == artifact(handoff), 'Request already has another proxy')
                return state['proxies'][request_id]
            check_admission(self, case, manifest['products']['proxy']['sha256'], state['proxies'])
            split = request.get('split', 'train')
            require(case.get('split', 'train') == split, 'Proxy purpose differs from frozen request')
            from ...proxy.camera_metrics import measure
            metrics = measure(case, **{k: manifest['proxy_settings'][k] for k in ('frames', 'fps')})
            if split == 'test':
                entry = {'request': artifact(request_path), 'handoff': artifact(handoff), 'route': request['route'],
                         'split': split, 'case_id': case['case_id'], 'camera_metrics': metrics}
                with self.store.transaction() as state:
                    state['proxies'][request_id] = entry
                return entry
            parent_data = sealed(read(verify(self.config['parent_dataset'])))
            cfg = deepcopy(self.config['production']['round_config'])
            # Parent runs store complete records; creation accepts configurable fields only.
            # Keep the frozen records intact and translate at the run-creation boundary.
            for name, fields in (('prompt_budget', BUDGET_FIELDS), ('reference_policy', POLICY_FIELDS),
                                 ('input_strategy', INPUT_STRATEGY_FIELDS)):
                if name in cfg:
                    cfg[name] = {k: v for k, v in cfg[name].items() if k in fields}
            cfg.update(dataset_round=max(int(r.get('dataset_round') or 1) for r in parent_data['records'])+1, renderer='previous', renderers={'previous': {'kind': 'h3',
                'lora': {k: self.config['checkpoint'][k] for k in ('path', 'sha256')}}},
                budgets={'max_rounds': self.config['production']['quality_attempts']},
                continuation=artifact(self.root / 'continuation.json'), fallback_input_source=self.config['first_run'])
            run = create_run(self.config['id'] + '-' + request_id, handoff,
                providers=self.config['providers'], agents=self.config['agents'],
                profile=self.config['production']['profile'], mode=self.config['mode'], round_config=cfg)
            entry = {'request': artifact(request_path), 'handoff': artifact(handoff), 'route': request['route'],
                     'case_id': case['case_id'], 'split': split, 'camera_metrics': metrics, 'run': str(run.root), 'fallback': None, 'export': None}
            with self.store.transaction() as state:
                state['proxies'][request_id] = entry
            return entry

    def advance_video(self):
        """Settle accepted outputs and create the one allowed base-model fallback."""
        from ..video import Run, is_capped, live_videos
        for key, entry in self.store.snapshot()['proxies'].items():
            if entry.get('split') == 'test': continue
            run = Run(entry['fallback'] or entry['run'])
            row = run.store.snapshot()['cases'][entry['case_id']]
            if row['status'] == 'PASS' and not entry['export']:
                name = self.config['id']
                path = run.root / 'exports' / name / 'manifest.json'
                if not path.exists():
                    run.export(name, actor='harness-round')
                with self.store.transaction() as state:
                    state['proxies'][key]['export'] = artifact(path)
            elif row['status'] == 'REWORK' and is_capped(row) and not entry['fallback']:
                videos = live_videos(row)
                require(len(videos) >= self.config['production']['quality_attempts'], 'Fallback before quality allowance exhausted')
                child_path = run.root.with_name(run.root.name + '-h3')
                if (child_path / 'run.json').exists():
                    child = Run(child_path)
                    require(child.config.get('fallback', {}).get('parent', {}).get('run') == run.config['id'],
                            'Fallback child does not belong to the parent')
                else:
                    child_path = run.renderer_fallback([entry['case_id']], actor='harness-round',
                        reason='Previous model exhausted its quality attempts', evidence=self.config['authorization'],
                        budgets={'max_rounds': self.config['production']['fallback_attempts']},
                        lock=verify(self.config['base_weights_lock']) if self.config.get('base_weights_lock') else None)
                with self.store.transaction() as state:
                    state['proxies'][key]['fallback'] = str(child_path)

    def controller(self):
        """Freeze the next ready cohort into the existing shared production controller."""
        from ...controller import create
        from ..video import Run, is_final
        from .produce import controller_workers
        members = []
        for entry in self.store.snapshot()['proxies'].values():
            if entry.get('split') == 'test': continue
            run = Run(entry['fallback'] or entry['run'])
            row = run.store.snapshot()['cases'][entry['case_id']]
            if not is_final(row):
                members.append({'run': str(run.root), 'cases': [entry['case_id']]})
        if not members:
            return None
        resources = self.video_resources()
        gpus = resources.get('video_gpus', [])
        require(gpus or self.config['mode'] == 'fixture', 'Video generation needs allocated GPUs')
        diag = self.diagnostic_root
        if gpus and not (diag / 'inference-finished.json').exists() and not (diag / 'complete.json').exists():
            gpus = [g for g in gpus if g not in resources.get('diagnostic_gpus', [])]
            if not gpus:
                return None
        resources['video_gpus'] = gpus = gpus[:len(members)]
        name = 'video-' + digest({'members': members, 'resources': resources})[:16]
        path = self.root / 'controllers' / name
        if not (path / 'controller.json').exists():
            create(name, members=members, parent=self.root / 'controllers',
                lanes=[{'name': 'round', 'kind': 'inline' if self.config['mode'] == 'fixture' else 'local',
                        'slots': ['cpu:0'] if self.config['mode'] == 'fixture' else ['gpu:'+str(g) for g in gpus]}],
                providers=self.config['providers'], agents=self.config['agents'], mode=self.config['mode'],
                resources=controller_workers(len(gpus) or 1, resources),
                agent_overrides=resources.get('agent_overrides'))
        return path

    def finalize_dataset(self):
        from ..video import Run, is_capped
        from ...core.results import waiting_for
        from ...training.dataset import assemble
        state = self.store.snapshot()
        require(self.config.get('purpose') != 'supplementary_test_inputs', 'Supplementary tests cannot assemble training data')
        expected = len(list((self.root / 'proxy-requests').glob('*.json')))
        if not state.get('diagnostics_complete') or len(state['proxies']) != expected:
            return None
        for entry in state['proxies'].values():
            if entry.get('split') == 'test': continue
            row = Run(entry['fallback'] or entry['run']).store.snapshot()['cases'][entry['case_id']]
            reference_capped = row['status'] == 'REFERENCE_CAPPED' and bool(row.get('reference_stop'))
            closed_failure = row['status'] == 'FAILED' and waiting_for(row) == 'closed'
            if not (entry['export'] or reference_capped or closed_failure
                    or (entry['fallback'] and row['status'] == 'REWORK' and is_capped(row))):
                return None
        if self.config.get('test_policy'):
            from .testsets import export
            if export(self) is None: return None
            state = self.store.snapshot()
        if state.get('dataset'):
            return verify(state['dataset']).parent
        exports = [verify(r['export']) for r in state['proxies'].values() if r.get('export')]
        require(exports, 'No accepted new pairs; do not create an empty training round')
        parent = sealed(read(verify(self.config['parent_dataset'])))
        spec = {'id': self.config['id'], 'sources': [{'export': str(p), 'cohort': 'new'} for p in exports] +
            [{'dataset': str(verify(self.config['parent_dataset'])), 'cohort': 'old', 'sample': 'auto', 'seed': 42}],
            'mixture': {'new': 2, 'old': 1}, 'holdouts': [str(verify(self.config['testset']))] +
                ([str(verify(state['active_testset']))] if state.get('active_testset') else []),
            **{k: parent['spec'][k] for k in ('frames', 'fps', 'size')}}
        from ...core.paths import data_root
        folder = data_root() / 'datasets' / spec['id']
        if (folder / 'manifest.json').exists():
            require(read(folder / 'manifest.json')['spec']['sources'] == spec['sources'], 'Dataset sources changed')
        else:
            assemble(spec, allow_fixture=self.config['mode'] == 'fixture')
        with self.store.transaction() as state:
            state.update(dataset=artifact(folder / 'manifest.json'), stage='DATASET_READY')
        return folder

    def train(self, *, simulate=False):
        from ...training import experiment
        state = self.store.snapshot()
        require(self.config.get('purpose') != 'supplementary_test_inputs', 'Supplementary evaluation never trains')
        require(not self.config.get('test_policy') or state.get('active_testset'), 'Freeze the active round test set before creating the experiment')
        require(state.get('dataset'), 'Freeze the dataset before training')
        resources = self.training_resources()
        if simulate:
            require(self.config['mode'] == 'fixture', 'Simulation requires a fixture round')
        else:
            require(resources.get('training_gpus'), 'Training resources have not been allocated')
            require('evaluation_gpus' in resources, 'Allocate evaluation resources with training')
        config = deepcopy(self.config['training'])
        for inherited_receipt in ('cache_adoption', 'recovery'):
            config.pop(inherited_receipt, None)
        # Parent evaluation paths belong to its experiment. A continuation compares against
        # its actual starting adapter and owns a fresh evaluation namespace.
        config.setdefault('evaluation', {}).pop('reuse_from', None)
        config['evaluation'].update(include_base=False, baseline='initial_model')
        config.update(experiment=self.config['id'], dataset=str(verify(state['dataset']).parent),
                      testset=str(verify(state.get('active_testset') or self.config['testset'])))
        for role, override in (resources.get('agent_overrides') or {}).items():
            agents = config['evaluation']['agents']
            agents[role] = {**agents[role], **override}
        path = experiment.output_root(config) / config['experiment']
        if simulate:
            checkpoints = experiment.fixture_train(path, config['lora']['max_train_epochs'],
                dataset=Path(config['dataset']), testset=Path(config['testset']), initial_lora=config['initial_lora'])
        elif not (path / 'experiment.json').exists():
            experiment.prepare(config, self.config['providers'])
        with self.store.transaction() as state:
            state.update(experiment=artifact(path / 'experiment.json'), stage='TRAINING')
        if simulate:
            testset = sealed(read(config['testset']))
            agents = config['evaluation']['agents']
            evaluation.plan(path, testset, policy=testset['policy'], baseline='initial_model',
                checkpoints=checkpoints, generation=self.config['providers']['video'], reviewer=agents['reviewer'])
            ranking = _evaluate_fixture(path, testset, self.config['providers'], agents)
        else:
            ranking = self._train_live(path, config, resources)
        require(_evaluations_complete(ranking, config), 'Finish every configured epoch evaluation before completing the round')
        with self.store.transaction() as state:
            state.update(stage='DONE', ranking=artifact(path / 'evaluation/ranking.json'))
        return path

    def _train_live(self, path, config, resources):
        from ...training import experiment
        finished = path / 'train-latest.json'
        if not finished.exists() or read(finished)['returncode'] != 0:
            experiment.cache(path, self.config['providers'], resources['training_gpus'])
            experiment.train(path, resources['training_gpus'], providers=self.config['providers'],
                evaluation_gpus=resources.get('evaluation_gpus'), resume=(experiment.latest_state(path) or (None, None))[1])
        testset = sealed(read(config['testset']))
        ranking = evaluation.rank(path, testset) if (path / 'evaluation/evaluation.json').exists() else None
        if not ranking or not _evaluations_complete(ranking, config):
            from ...training.live import serve as evaluate
            done = multiprocessing.get_context('spawn').Event()
            done.set()
            settings = config['evaluation']
            providers = experiment.evaluation_providers(self.config['providers'], settings)
            devices = resources.get('evaluation_gpus') or resources['training_gpus']
            evaluate(path, providers, testset, settings, experiment.gpu_uuids(devices), done)
            ranking = evaluation.rank(path, testset)
        return ranking

    def status(self):
        from ..video import Run
        from .proxies import status as proxy_status
        state = self.store.snapshot()
        gate = state['gates'].get('select', {})
        selected = None
        if gate.get('decision') == 'APPROVE':
            selected = sealed(read(verify(gate['record'], self.root)))['selection']
        routes = {'A': {'target': len(state['sources'])*self.config['augmentation']['variants'], 'proxy': 0, 'pass': 0, 'rework': 0},
                  'B': {'target': self.config['complex_count'], 'proxy': 0, 'pass': 0, 'rework': 0}}
        if self.config.get('test_policy'):
            requests = [read(p) for p in (self.root / 'proxy-requests').glob('*.json')]
            for route, branch in routes.items():
                branch.update(target=sum(r['route'] == route for r in requests), test=0,
                              test_target=sum(r['route'] == route and r.get('split') == 'test' for r in requests))
        for entry in state['proxies'].values():
            branch = routes[entry['route']]
            branch['proxy'] += 1
            if entry.get('split') == 'test':
                branch['test'] += 1
                continue
            row = Run(entry['fallback'] or entry['run']).store.snapshot()['cases'][entry['case_id']]
            branch['pass'] += row['status'] == 'PASS'
            branch['rework'] += row['status'] == 'REWORK'
        for branch in routes.values():
            branch['train_target'] = branch['target'] - branch.get('test_target', 0)
            branch['train_proxy'] = branch['proxy'] - branch.get('test', 0)
        return {'id': self.config['id'], 'scene_id': self.config['scene_id'], 'stage': state['stage'],
            'updated_at': now(), 'parent_epoch': self.config['checkpoint']['epoch'], 'selected_epoch': selected,
            'selection': gate, 'ranking': state.get('ranking'),
            'diagnostics': evaluation.status(self.diagnostic_root), 'sources': state['sources'],
            'routes': routes, 'dataset': state.get('dataset'), 'experiment': state.get('experiment'),
            'proxy_production': proxy_status(self), 'proxies': state['proxies'],
            'test_timing': self.config.get('test_timing'), 'active_testset': state.get('active_testset'),
            'purpose': self.config.get('purpose'), 'variants': self.config['augmentation']['variants'],
            'service_failure': state.get('service_failure'),
            'video_paused': (self.root / 'STOP_VIDEO').exists()}

    def publish_selection(self):
        """Refresh the final report after the decision without undoing a recorded choice."""
        from ...reporting.continuation import publish
        try:
            publish(self.root, self.status())
        except Exception as error:
            print('Could not refresh the selection report:', error, file=sys.stderr, flush=True)


def _produce(path):
    from ...controller import Controller
    from ...controller.serve import serve
    serve(Controller(path))


@contextmanager
def _service_report(current):
    """Expose a failed supervisor on its report without retrying any production call."""
    with current.store.transaction() as state:
        if state.pop('service_failure', None):
            current.store.event(state, 'SERVICE_RESUMED')
    try:
        yield
    except Exception as error:
        failure = {'at': now(), 'type': type(error).__name__, 'message': str(error)}
        with current.store.transaction() as state:
            state['service_failure'] = failure
            current.store.event(state, 'SERVICE_FAILED', failure=failure)
        from ...reporting.continuation import publish
        try:
            publish(current.root, current.status())
        except Exception as report_error:
            print('Failure report could not be published:', report_error, file=sys.stderr, flush=True)
        raise


def _evaluate_fixture(root, inputs, providers, agents):
    require(providers['video']['kind'] == 'fixture', 'CPU simulation requires fixture inference')
    evaluation.work(root, providers)
    evaluation.review(root, inputs, agents)
    ranking = evaluation.rank(root, inputs)
    require(ranking['epochs'] and not ranking['incomplete'], 'Incomplete fixture evaluation')
    return ranking


def serve(root, *, interval=5, once=False):
    """One harness supervisor owns the round; separate queues run only on allocated resources."""
    from ...reporting.continuation import publish
    current = Continuation(root)
    if current.store.snapshot()['stage'] == 'DONE':
        return
    ctx = multiprocessing.get_context('spawn')
    producer = None
    diagnostic = None
    proxy_worker = None
    progress = None
    with file_lock(current.root / '.serve.lock', blocking=False), _service_report(current):
        fixture = current.config['mode'] == 'fixture'
        if fixture and not once and not current.store.snapshot().get('diagnostics_complete'):
            diag = current.diagnostic_root
            config = sealed(read(diag / 'diagnostics.json'))
            _evaluate_fixture(diag, config['inputs'], config['providers'], {'reviewer': config['reviewer']})
            current.refresh()
        while True:
            proxy_root = current.root / 'proxy-production'
            if proxy_worker and not proxy_worker.is_alive():
                proxy_worker.join()
                require(proxy_worker.exitcode == 0, 'Proxy coordinator stopped; inspect its preserved calls')
                proxy_worker = None
            if (not once and (proxy_root / 'config.json').exists() and not proxy_worker
                    and not any((proxy_root / name).exists() for name in ('complete.json', 'STOP'))):
                from .proxies import serve as build_proxies
                try:
                    with file_lock(proxy_root / '.serve.lock', blocking=False):
                        proxy_worker = ctx.Process(target=build_proxies, args=(str(current.root),))
                except BlockingIOError:
                    pass  # An existing coordinator still owns the frozen queue.
                else:
                    proxy_worker.start()
            resources = current.video_resources()
            diag = current.root / 'diagnostics'
            if diagnostic and not diagnostic.is_alive():
                diagnostic.join()
                require(diagnostic.exitcode == 0, 'Training diagnostics stopped; inspect preserved calls')
                diagnostic = None
            if not fixture and not diagnostic and not (diag / 'complete.json').exists() and resources.get('diagnostic_gpus'):
                try:
                    with file_lock(diag / '.serve.lock', blocking=False):
                        diagnostic = ctx.Process(target=diagnostics.serve, args=(str(diag),), kwargs={
                            'gpus': resources['diagnostic_gpus'], 'score_workers': resources.get('score_workers', 2),
                            'scene_id': current.config['scene_id']})
                except BlockingIOError:
                    pass  # An already-running harness diagnostic owns the same frozen queue.
                else:
                    diagnostic.start()
            current.refresh()
            current.advance_video()
            status = current.status()
            publish(current.root, status)
            # Preserve stdout for the CLI result even when a round runs for hours.
            update = (status['stage'], status['routes'])
            if update != progress:
                print('ROUND', *update, file=sys.stderr, flush=True)
                progress = update
            if producer and not producer.is_alive():
                producer.join()
                require(producer.exitcode == 0, 'Video controller failed; retain records and inspect before resume')
                producer = None
            if not producer and not (current.root / 'STOP_VIDEO').exists():
                controller = current.controller()
                if controller:
                    producer = ctx.Process(target=_produce, args=(str(controller),))
                    producer.start()
            complete = not (proxy_root / 'config.json').exists() or (proxy_root / 'complete.json').exists()
            dataset = current.finalize_dataset() if complete else None
            if dataset and not producer and not diagnostic and (fixture or current.training_resources().get('training_gpus')):
                current.train(simulate=fixture)
                publish(current.root, current.status())
                return
            if once or current.store.snapshot()['stage'] == 'DONE':
                if producer:
                    producer.join()
                if proxy_worker:
                    proxy_worker.join()
                return
            time.sleep(interval)
