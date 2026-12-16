"""Goal-driven proxy construction inside the batch state machine.

This module owns dispatch, revision state and adoption. Geometry tools live next
to it; transport, scene changes, compilation and production rendering are reused.
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
import shutil
from threading import Event

from ...agents import AgentCall, run_charged
from ...contracts import validate_json
from ...contracts.proxy_build import DELIVERY
from ...core import artifact, file_lock, identifier, ledger, now, read, require, seal, sealed, verified_read, verify, write_new, write_text
from ...core.paths import asset_path
from ...proxy.recipes import catalog
from .proxy_builder_tools import Workbench, serve


def configuration(overrides=None):
    defaults = read(asset_path('configs', 'proxy-builder.json'))
    require(not set(overrides or {}) - set(defaults), 'Unknown proxy builder setting')
    config = {**defaults, **(overrides or {})}
    config['agent'] = {**defaults['agent'], **(overrides or {}).get('agent', {})}
    require(config['mode'] in ('adaptive', 'disabled'), 'Unknown proxy construction mode')
    for key in ('workers', 'max_calls_per_case', 'max_drafts_per_call', 'draft_frames'):
        require(type(config[key]) is int and config[key] > 0, 'Positive builder limit required: ' + key)
    require(0 < config['draft_scale'] <= 1, 'Invalid draft scale')
    return config


def profile(agents, config):
    explicit = agents.get('proxy_builder')
    settings = deepcopy(explicit or agents.get('planner') or {})
    require(settings.get('transport'), 'Proxy builder needs a configured agent connection')
    if not explicit:
        require(settings['transport'] in (config['agent']['transport'], 'fixture'),
                'Default proxy builder transport needs its own configured connection')
        if settings['transport'] != 'fixture': settings.update(config['agent'])
    if settings['transport'] == 'codex':
        settings.setdefault('effort', config['agent'].get('effort', 'xhigh'))
    if settings['transport'] != 'fixture':
        require((settings.get('sandbox') or {}).get('kind') == 'bubblewrap',
                'Proxy builder requires an OS-isolated workspace')
        settings['sandbox'].update(write_workspace=False, write_subdirs=['work', 'outputs'])
    return settings


def enabled(batch):
    return batch.config.get('proxy_builder', {}).get('mode') == 'adaptive'


def requested(row):
    return bool(row.get('plan', {}).get('construction') or row.get('proxy_build_repair'))


def ready(batch):
    return enabled(batch) and any(r['status'] == 'PLANNED' and requested(r)
                                  for r in batch.store.snapshot()['cases'].values())


def configure_workers(batch, workers, *, actor, reason):
    """Set concurrency for the next dispatch; an existing pool keeps its original size."""
    require(type(workers) is int and workers > 0 and actor and reason.strip(),
            'Worker amendment needs a positive count, actor and reason')
    with batch.store.transaction() as state:
        rows = state.setdefault('proxy_builder_execution', [])
        if rows and sealed(read(verify(rows[-1])))['workers'] == workers:
            return verify(rows[-1])
        path = batch.root / 'authorizations' / f'proxy-builder-workers-{len(rows)+1:03d}.json'
        write_new(path, seal({'at': now(), 'workers': workers, 'actor': actor, 'reason': reason,
                             'batch': artifact(batch.root / 'batch.json'), 'previous': rows[-1] if rows else None}))
        rows.append(artifact(path))
        batch.store.event(state, 'PROXY_BUILDER_WORKERS_CONFIGURED', workers=workers, evidence=rows[-1])
    return path


def repair_candidates(batch, state):
    """One routing decision shared by the sequential and overlapping dispatchers."""
    if not enabled(batch): return []
    eligible = set(batch.repair_case_ids(state))
    planning_failures = set()
    for binding in state.get('diversity_reports', []):
        report = sealed(read(verify(binding, batch.root)))
        if report.get('enforced'):
            planning_failures.update(cid for cid, issues in report['issues'].items()
                if state['cases'].get(cid, {}).get('problems') == issues)
    return [cid for cid, row in state['cases'].items()
        if cid in eligible and row['status'] in ('COMPILE_REJECTED', 'CHECK_REJECTED')
        and row.get('planning_source') != 'procedural'
        and row.get('plan') and cid not in planning_failures
        and sum(a['status'] != 'FAILED' for a in row.get('proxy_build_attempts', []))
            < batch.config['proxy_builder']['max_calls_per_case']]


def queue_repairs(batch):
    """Implementation failures retain the intent; planning/diversity failures stay with planner."""
    with batch.store.transaction() as state:
        cases = repair_candidates(batch, state)
        if cases:
            state['round'] += 1
            batch._reserve_repairs(state,cases,state['round'],'proxy_builder')
        for cid in cases: state['cases'][cid].update(status='PLANNED', proxy_build_repair=True)
        if cases: state['stage'] = 'PROXY_BUILD'
    return bool(cases)


def resume_failed(batch, case_ids, *, actor, reason):
    """Resume definite technical failures after an operator fixes their cause; never refund a call."""
    require(actor and reason.strip() and case_ids, 'Resuming construction needs cases and a reason')
    with batch.store.transaction() as state:
        require(state['stage']=='BLOCKED' and not any(r['status'] in ledger.OPEN+('UNCERTAIN',)
                for r in state['agent_calls'].values()), 'Resume only after every call is settled')
        rows=[state['cases'][cid] for cid in case_ids]
        require(all(row['status']=='PROXY_BUILD_FAILED' for row in rows), 'Only technical construction failures can resume')
        for row in rows: row.update(status='PLANNED',proxy_build_repair=True,problems=[reason])
        state.update(stage='PROXY_BUILD',waiting=None)
        batch.store.event(state,'PROXY_BUILD_RESUMED',cases=list(case_ids),actor=actor,reason=reason)


def _previous_workspaces(batch, cid, row, current):
    """Resolve settled work from its bound delivery, restricted to this case's retention lineage."""
    owners = {batch.root.resolve()}
    for historical in [row, *row.get('history', [])]:
        origin = historical.get('retained_from')
        if origin:
            source = verify(origin['source_batch']).resolve()
            require(source.name == 'batch.json', 'Retained builder source must bind a batch manifest')
            owners.add(source.parent)
    workspaces = []
    for attempt in row.get('proxy_build_attempts', []):
        key = identifier(attempt['id'])
        if key == current:
            continue
        require(attempt.get('result'), 'Previous builder attempt lacks its bound result: ' + key)
        result = verify(attempt['result']).resolve()
        root = result.parent
        require(result.name == 'result.json' and root.name == key and root.parent.name == 'proxy-builds'
                and root.parent.parent in owners, 'Builder attempt is outside this case retention lineage: ' + key)
        sealed(read(result))
        require(read(root / 'workspace/inputs/task.json')['case'] == cid,
                'Previous builder workspace belongs to another case: ' + key)
        workspaces.append({'attempt': key, 'root': str(root)})
    return workspaces


def _workspace(batch, cid, row, root, config):
    from . import plan, interaction_recipes, actions
    from .capabilities import REQUEST
    from .brief import brief
    previous_workspaces = _previous_workspaces(batch, cid, row, root.name)
    work = root / 'workspace'; work.mkdir(parents=True, exist_ok=True)
    for name in ('work', 'outputs', 'tools', 'inputs', 'recipes'):
        (work / name).mkdir(exist_ok=True)
    if (work / 'inputs/task.json').exists():
        require(read(work / 'inputs/task.json')['previous_workspaces'] == previous_workspaces,
                'Frozen builder workspace sources changed')
        return work
    inventory = catalog(execution=True)
    for item in inventory:
        source = verify(item['implementation'])
        target = work / 'recipes' / source.name
        if not target.exists():
            shutil.copyfile(source, target)
        item['implementation'] = str(target.relative_to(work))
    write_new(work / 'recipes/index.json', inventory)
    goal = row['plan'].get('construction')
    if not goal and row.get('proxy_build_acceptance'):
        accepted = sealed(read(verify(row['proxy_build_acceptance'])))
        goal = read(verify(accepted['goal']))['goal']
    if not goal and row['slot'].get('objective'):
        objective = row['slot']['objective']
        goal = {'goal': objective['goal'], 'acceptance': objective['acceptance'],
                'targets': row['plan'].get('shot', {}).get('targets', [])}
    proposal = interaction_recipes.planner_case(row['plan'])
    proposal.pop('construction', None)  # The frozen goal is supplied once, outside the editable plan.
    variants = {s['id']: batch.variant(cid, s['id']) for s in proposal['subjects']}
    write_new(work / 'inputs/references.json', {
        'scene': artifact(batch.scene.root / 'world.json'),
        'subjects': {sid: v['reference'] for sid, v in variants.items() if v.get('reference')},
    })
    task = {'schema': 'worldharness-proxy-build-task-v2', 'case': cid,
            'planning_task': batch.config.get('planning_task', 'generation'),
            'goal': goal or {
                'goal': row['plan']['story'], 'acceptance': [row['plan']['end_state']], 'targets': []},
            'slot': row['slot'], 'plan': proposal,
            'findings': row.get('problems', []), 'limits': config,
            'scene_summary': brief(batch.scene, batch.support, batch.volume(), proxy=batch.config['proxy']),
            'scene_recipes': interaction_recipes.choices(batch, [row['slot']]),
            'action_recipes': actions.choices(batch, [row['slot']]),
            'generic_recipes': [item['id'] for item in inventory],
            'motion_examples': actions.motion_examples(batch, row, work),
            'subjects': {sid: {k: v[k] for k in ('kind', 'size_m', 'rgba', 'shape') if k in v}
                         for sid, v in variants.items()},
            'previous_attempts': row.get('proxy_build_attempts', []),
            'previous_workspaces': previous_workspaces}
    if batch.config.get('planning_task') == 'inference':
        task['initial_state'] = batch.initial_state
    write_new(work / 'inputs/task.json', task)
    write_new(work / 'inputs/case-schema.json', plan.case_schema([cid]))
    write_new(work / 'inputs/scene-request-schema.json', REQUEST)
    # This is documentation input, not a writable engine checkout.
    write_text(work / 'recipes/README.md', asset_path('interaction-recipes.md').read_text())
    return work


def _local_output(work, name):
    path = (work / name).resolve()
    require(path.is_relative_to((work / 'outputs').resolve()) and path.is_file(),
            'Delivery file must belong to this task outputs directory')
    return path


def _adopt(batch, cid, attempt, root, output):
    state = batch.store.snapshot()
    row = state["cases"][cid]
    work = root / 'workspace'
    validate_json(output, DELIVERY)
    status = output['status']
    if status in ('revise', 'unsupported', 'replan'):
        renders = [sealed(read(p)) for p in (root / 'drafts').glob('*/render-result.json')]
        latest = max(renders, key=lambda r: r['at'], default={})
        if latest.get('technical_failure'):
            return {'status': 'FAILED', 'reason': 'Proxy preview failed technically: ' +
                    '; '.join(latest['issues'])}
    acceptance = root / 'acceptance.json'
    if row.get('proxy_build_acceptance') and acceptance.is_file() and row['proxy_build_acceptance'] == artifact(acceptance):
        return {'status': 'ACCEPTED', 'acceptance': artifact(acceptance)}
    if status == 'revise':
        return {'status': 'REWORK', 'reason': output['summary']}
    if status == 'scene_change':
        from .capabilities import queue
        require(batch.config['budgets'].get('builder_calls', 0) != 0, 'Scene building is disabled for this batch')
        request = read(_local_output(work, output['request_file']))
        require(request['case_ids'] == [cid], 'Builder request must name only its current case')
        declared = {(s['id'], s['kind']) for s in row['plan']['subjects']}
        require({(s['id'], s['kind']) for s in request.get('introduced_subjects', [])} <= declared,
                'Scene request invents a new subject')
        request['id'] = cid + '-' + str(len(row['proxy_build_attempts']))
        previous_request = next((r for r in state.get('capability_requests', [])
                                 if r['request']['id'] == request['id']), None)
        if previous_request:
            require(previous_request['request'] == request, 'Scene request changed during construction recovery')
            # The capability stage can finish before this attempt's result is recorded.
            # Keep its accepted/rejected outcome instead of submitting the same request again.
            return {'status': 'WAITING_SCENE', 'summary': output['summary']}
        with batch.store.transaction() as st:
            deferred, problems = queue(batch, st, {'capability_requests': [request]}, [row['slot']], st['round'])
            require(not problems and cid in deferred, str(problems))
            st['cases'][cid].update(status='CAPABILITY_PENDING', proxy_build_waiting_scene=True)
            # Finish collecting this construction phase before dispatching the
            # combined scene request. A crash must resume this active attempt first.
            if st['stage'] != 'BLOCKED': st['stage'] = 'PROXY_BUILD'
        return {'status': 'WAITING_SCENE', 'summary': output['summary']}
    if status in ('unsupported', 'replan'):
        with batch.store.transaction() as st:
            st['cases'][cid].update(status='PLAN_REJECTED', problems=['Proxy builder: ' + output['summary']])
        return {'status': status.upper(), 'summary': output['summary']}
    task = read(work/'inputs/task.json')
    if task['schema'] == 'worldharness-proxy-build-task-v2':
        checks = output.get('acceptance_checks', [])
        require(sorted(c['criterion'] for c in checks) == list(range(len(task['goal']['acceptance']))),
                'Candidate must assess every frozen acceptance criterion exactly once')
        require(all(c['met'] and c['evidence'].strip() for c in checks),
                'Goal criteria not met: ' + str([c['criterion'] for c in checks if not c['met']]))
    require(output.get('observations') and all(s.strip() for s in output['observations']),
            'Final candidate needs concrete producer visual observations')
    draft = output.get('draft', '')
    require(len(draft) == 20 and all(c in '0123456789abcdef' for c in draft), 'Invalid draft ID')
    evidence_path = root / 'drafts' / draft / 'render-result.json'
    require(evidence_path.is_file(), 'Final draft has no rendered evidence')
    evidence = sealed(read(evidence_path))
    require(evidence['rendered'] and not evidence['issues'], 'Final draft did not pass program checks')
    require(evidence['scene'] == artifact(batch.scene.root / 'world.json'), 'Draft belongs to an older scene')
    for key in ('candidate', 'case'): verify(evidence[key])
    for binding in evidence['outputs'].values(): verify(binding, root / 'drafts' / draft / 'media')
    plan = verified_read(evidence['plan'])
    receipt = seal({'at': now(), 'attempt': attempt, 'evidence': artifact(root / 'drafts' / draft / 'render-result.json'),
                    'observations': output['observations'], 'observation_evidence': 'producer_declared',
                    'acceptance_checks': output.get('acceptance_checks'),
                    'independent_visual_review': False, 'summary': output['summary'],
                    'goal': artifact(work / 'inputs/task.json'), 'scene': evidence['scene']})
    if not acceptance.exists(): write_new(acceptance, receipt)
    else:
        saved = sealed(read(acceptance))
        require(saved['evidence'] == receipt['evidence'] and saved['goal'] == receipt['goal'],
                'Acceptance recovery differs from the verified candidate')
    with batch.store.transaction() as st:
        current = st['cases'][cid]
        current['history'].append({k:deepcopy(current[k]) for k in
                                   ('status', 'plan', 'folder', 'problems', 'render_receipt', 'retained_from') if k in current})
        if current.get('folder'):
            st['round'] += 1; current['round'] = st['round']
        for k in ('folder', 'render_receipt', 'retained_from', 'geometry_preflight', 'proxy_build_repair'):
            current.pop(k, None)
        current.update(plan=plan, status='PLANNED', problems=[], proxy_build_acceptance=artifact(root/'acceptance.json'))
        batch.store.event(st, 'PROXY_BUILD_ACCEPTED', case=cid, attempt=attempt, acceptance=current['proxy_build_acceptance'])
    return {'status': 'ACCEPTED', 'acceptance': artifact(root / 'acceptance.json')}


def _advance_case(batch, cid, settings, config, stop=None):
    from ...agents.sessions import previous
    while True:
        state = batch.store.snapshot(); row = state['cases'][cid]
        if state.get('waiting') or (stop is not None and stop.is_set()): return
        attempts = row.get('proxy_build_attempts', [])
        active = next((a for a in reversed(attempts) if a['status'] == 'RUNNING'), None)
        if active is None and (row['status'] != 'PLANNED' or not requested(row)): break
        if active is None:
            if sum(a['status'] != 'FAILED' for a in attempts) >= config['max_calls_per_case']:
                with batch.store.transaction() as st:
                    st['cases'][cid].update(status='PROXY_BUILD_CAPPED', problems=row.get('problems', []) + ['Proxy construction call limit reached'])
                break
            key = f'proxy-build-{cid}-{len(attempts)+1:02d}'
            active = {'id': key, 'status': 'RUNNING', 'at': now()}
            with batch.store.transaction() as st:
                st['cases'][cid].setdefault('proxy_build_attempts', []).append(active)
        key = active['id']; root = batch.root / 'proxy-builds' / key; calls = batch.root / 'calls' / key
        work = _workspace(batch, cid, row, root, config)
        call_record = batch.store.snapshot()['agent_calls'].get(key)
        if call_record and call_record['status'] in ledger.OPEN + ('UNCERTAIN',):
            batch._set('BLOCKED', waiting=key + ' requires settlement'); return
        if call_record:
            output = read(calls/'output.json') if call_record['status']=='SUCCEEDED' and (calls/'output.json').exists() else None
        else:
            preceding = read(work / 'inputs/task.json')['previous_workspaces']
            workbench = Workbench(batch, cid, root/'drafts', config)
            from ...agents.profiles import python_workspace
            local = (python_workspace(settings, work, local_services=True) if settings['transport'] != 'fixture'
                     else deepcopy(settings))
            if local.get('sandbox'):
                local['sandbox']['read_roots'] = list(dict.fromkeys(local['sandbox'].get('read_roots', []) +
                    [str(batch.scene.root), str(root/'drafts')] +
                    [a['root'] for a in preceding]))
                variants = [batch.variant(cid, s['id']) for s in row['plan']['subjects']]
                refs = [str(verify(v['reference'])) for v in variants
                        if batch.config.get('planning_task') != 'inference' or v.get('reference')]
                local['sandbox']['read_roots'].extend(refs)
            persist = bool(config.get('session_resume')) and settings['transport'] != 'fixture'
            with serve(workbench, work):
                call = AgentCall(role='proxy_builder', system=batch.template('batch/proxy-builder').text,
                    prompt='Complete inputs/task.json. Use tools/proxy.py and deliver the structured result '
                           'according to the construction instructions. '
                           'Remaining agent invocations including this one: ' + str(config['max_calls_per_case']-sum(
                               a['id'] != key and a['status'] != 'FAILED' for a in attempts)) + '. '
                           'This is not a shell/tool-call limit. Each invocation permits ' +
                           str(config['max_drafts_per_call']) + ' distinct preview render attempts. '
                           'Inspection, calculation, check and waiting for command completion do not consume '
                           'that preview allowance. Preserve diagnostics and return revise at the preview limit.',
                    schema=DELIVERY, workdir=work, tools='Bash,Read,Write,Edit,Glob,Grep', workspace=True,
                    persist_session=persist)
                if persist and preceding:
                    from ...agents.transport import request_binding
                    for prior in reversed(preceding):
                        prior_calls = Path(prior['root']).parent.parent / 'calls' / prior['attempt']
                        call.resume_from = previous(prior_calls, settings, binding=request_binding(call, local))
                        # A definite pre-send failure has no conversation to supersede the prior one.
                        receipt = read(prior_calls / 'receipt.json') if (prior_calls / 'receipt.json').exists() else {}
                        if call.resume_from or not (receipt.get('status') == 'FAILED' and
                                                    (receipt.get('sandbox') or {}).get('model_request_sent') is False):
                            break
                result = run_charged(batch.store, key, call, local, calls, stage='BUILD', case_id=cid,
                                     # Per-case attempts above are the bound; BUILD also includes other roles.
                                     limit=None, retries=0)
                if result.status == 'UNCERTAIN':
                    batch._set('BLOCKED', waiting=key + ' requires settlement'); return
                output = result.output if result.status == 'SUCCEEDED' else None
                if output is not None and not (calls/'output.json').exists(): write_new(calls/'output.json', output)
        result_path = root/'result.json'
        if result_path.exists(): outcome = read(result_path)
        else:
            try:
                outcome = (_adopt(batch, cid, key, root, output) if output is not None else
                           {'status':'FAILED','reason':'Proxy builder technical failure; inspect the charged receipt'})
            except ValueError as error:
                outcome = {'status': 'REWORK', 'reason': str(error)}
            except (OSError, KeyError, TypeError) as error:
                outcome = {'status': 'FAILED', 'reason':
                    f'Proxy builder acceptance failed technically ({type(error).__name__}): {error}'}
            write_new(result_path, seal({'at': now(), **outcome}))
        with batch.store.transaction() as st:
            current = st['cases'][cid]
            next(a for a in current['proxy_build_attempts'] if a['id']==key).update(
                status=outcome['status'], result=artifact(result_path))
            if outcome['status'] == 'REWORK': current['problems'] = [outcome['reason']]
            if outcome['status']=='FAILED':
                current.update(status='PROXY_BUILD_FAILED',problems=[outcome['reason']])
                st.update(stage='BLOCKED',waiting=key+' failed technically; fix the cause before resuming construction')
        if outcome['status']=='FAILED': return
        if outcome['status'] != 'REWORK': break


def advance(batch, agents, *, on_available=None):
    """Independent case workspaces run concurrently; scene changes wait for all workers."""
    from ...agents.ledgered import settle_receipts
    # One dispatcher owns case assignment, even if another operator invokes advance.
    with file_lock(batch.root / '.proxy-build.lock', blocking=False):
        settle_receipts(batch.store)
        config = batch.config['proxy_builder']; settings = profile(agents, config)
        state = batch.store.snapshot()
        pending = [cid for cid, row in sorted(state['cases'].items())
                   if (row['status'] == 'PLANNED' and requested(row))
                   or any(a['status'] == 'RUNNING' for a in row.get('proxy_build_attempts', []))]
        if pending and batch.config['proxy'].get('threejs'):
            from ...proxy.threejs import missing
            problems = missing()
            require(not problems, 'Proxy preview runtime unavailable: ' + '; '.join(problems))
        execution = state.get('proxy_builder_execution', [])
        worker_count = sealed(read(verify(execution[-1])))['workers'] if execution else config.get('workers', 1)
        workers = min(len(pending), worker_count)
        if workers:
            stop = Event()
            def run_case(cid):
                try: _advance_case(batch, cid, settings, config, stop)
                except BaseException:
                    stop.set()
                    raise
            from .actions import build_groups
            groups = build_groups(batch, state, pending)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_case, cid): cid for cid in groups}
                try:
                    if on_available: on_available(state['cases'].keys() - set(pending))
                    while futures:
                        done, _ = wait(futures, return_when=FIRST_COMPLETED)
                        completed = []
                        for future in done:
                            future.result()
                            completed.append(futures.pop(future))
                        if stop.is_set() or batch.store.snapshot().get('waiting'):
                            stop.set()
                            continue
                        # Dispatch all released peers before compilation can block on rendering.
                        for cid in sorted(completed):
                            for peer in groups.get(cid, ()):
                                futures[pool.submit(run_case, peer)] = peer
                        if on_available: on_available(completed)
                except BaseException:
                    stop.set()
                    raise
        # A failed worker must not be hidden by a successful peer or a scene request.
        if batch.store.snapshot().get('waiting'): return
        _finish_phase(batch)


def _finish_phase(batch):
    batch._check_diversity('plan')
    rows = batch.store.snapshot()['cases'].values()
    if ready(batch):
        batch._set('PROXY_BUILD')
    elif any(r['status'] in ('PLANNED', 'COMPILED') for r in rows):
        batch._set('COMPILE')
    else:
        batch._finish_execution()
