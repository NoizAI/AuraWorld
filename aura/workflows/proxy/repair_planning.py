"""Prepare repairs during unrelated case work; adopt serially at a verified barrier.

There is one durable planning assignment and one coordinator. A process restart
reuses the assignment and charged outputs, never creates a second owner or send.
Shared scene construction is deliberately outside this overlap window.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import re
from uuid import uuid4

from ...core import artifact, digest, file_lock, ledger, now, read, require, seal, sealed, verify, write_new
from ...contracts import validate_json
from .proxy_builder import repair_candidates
from .repairs import REJECTED


def _scene(batch, state):
    return {'revision': state.get('active_scene'), 'world': digest(batch.scene.world)}


def settle_failed(batch, assignment, *, actor, reason):
    """Explicitly close an all-failed assignment after its technical retries expire.

    This is neither call reconciliation nor a quality result. All paid evidence and
    reserved opportunities remain; a subsequent normal repair needs its own allowance.
    Partial successes, uncertain sends and budget-only stops need separate resolution.
    """
    require(actor and isinstance(reason, str) and reason.strip() and assignment,
            'Repair settlement needs an assignment, actor and reason')
    path = (batch.root / Path(assignment)).resolve()
    require(path.parent.parent == batch.root/'repair-planning' and path.name == 'assignment.json',
            'Repair assignment must belong to this batch')
    target = path.with_name('settlement.json')
    with file_lock(batch.root/'.advance.lock', blocking=False), batch.store.transaction() as state:
        binding = artifact(path, batch.root)
        previous = next((r for r in state.get('settled_repairs', []) if r['assignment'] == binding), None)
        if previous:
            record = sealed(read(verify(previous['settlement'], batch.root)))
            require(record['actor'] == actor and record['reason'] == reason,
                    'Repair settlement already recorded with different attribution')
            for call in record['calls'].values():
                for evidence in call['evidence'].values(): verify(evidence, batch.root)
            return target
        require(state.get('repair_planning') == binding and state['stage'] == 'BLOCKED'
                and not state.get('decision'), 'Settle only the current blocked repair assignment')
        require(not any(row['status'] in ledger.OPEN + ('UNCERTAIN',)
                        for book in ledger.BOOKS for row in state[book].values()),
                'Settle every open or uncertain call first')
        work = sealed(read(verify(binding, batch.root)))
        require(not (batch.root/work['result']).exists(), 'Prepared repair result must not be discarded')
        require(work['scene'] == _scene(batch, state) and all(
            digest(state['cases'].get(cid)) == value for cid, value in work['cases'].items()),
            'Failed repair assignment inputs changed')
        number = work['snapshot']['round'] + 1
        require(state['round'] == work['snapshot']['round'], 'Repair round advanced before settlement')
        counts, _ = batch.repair_accounting(state)  # Validates bound dispatch schemas and receipts.
        reservations = [r for r in state['rounds'] if r['round'] == number and 'repair' in r]
        require(reservations and all(r['repair']['source'] == 'planner' and
                r['repair']['assignment'] == binding for r in reservations),
                'Settlement requires this assignment\'s reserved planner opportunity')
        calls = {}; groups = {}; participants = set()
        pattern = rf'plan-r{number:02d}(?:-c\d+)?(?:-retry\d+)?'
        for key, row in sorted(state['agent_calls'].items()):
            if not re.fullmatch(pattern, key): continue
            require(row['status'] == 'FAILED' and row['stage'] == 'PROPOSE',
                    'Only definitively failed planner calls may be settled')
            folder = batch.root/'calls'/key
            require(row.get('receipt'), 'Failed planner call needs a bound receipt')
            receipt = read(verify(row['receipt'], batch.root))
            invocation = read(verify(receipt['invocation']))
            require(receipt['status'] == 'FAILED' and receipt['role'] == 'planner',
                    'Failed planner receipt required')
            schema = invocation['input']['schema']
            ids = schema['properties']['cases']['items']['properties']['id']['enum']
            require(set(ids) <= work['cases'].keys(), 'Repair call belongs to another assignment')
            participants.update(ids)
            prefix = re.sub(r'-retry\d+$', '', key)
            groups.setdefault(prefix, []).append(key)
            evidence = {name: artifact(folder/name, batch.root)
                        for name in ('send-intent.json', 'invocation.json', 'receipt.json')}
            output = folder/'output.json'
            if output.exists():
                try: validate_json(read(output), schema)
                except ValueError: pass
                else: require(False, 'Usable planner output must not be discarded')
                evidence['output.json'] = artifact(output, batch.root)
            calls[key] = {'ledger': deepcopy(row), 'evidence': evidence}
        require(participants == set(work['cases']), 'Assignment contains unsent repair cases')
        retries = int(batch.config['budgets']['technical_retries'])
        require(groups and all(set(keys) == {prefix, *(f'{prefix}-retry{i}' for i in range(1, retries+1))}
                               for prefix, keys in groups.items()),
                'Planner technical attempts are not exhausted')
        require(state.get('waiting') in {
            f'{prefix} exhausted technical attempts or configured budget; unresolved repair assignment retained'
            for prefix in groups}, 'Blocked reason is not an exhausted planner assignment')
        body = {'actor': actor, 'reason': reason, 'assignment': binding,
                'batch': artifact(batch.root/'batch.json', batch.root), 'calls': calls,
                'round': number, 'repair_counts': counts, 'previous_waiting': state['waiting'],
                'resolution': 'failed_assignment_closed', 'quality_result': None}
        if target.exists():
            record = sealed(read(target))
            require({k: v for k, v in record.items() if k not in ('at', 'sha256')} == body,
                    'Interrupted repair settlement inputs changed')
        else: write_new(target, seal({'at': now(), **body}))
        state.setdefault('settled_repairs', []).append({'assignment': binding,
            'settlement': artifact(target, batch.root)})
        state.pop('repair_planning')
        state.update(round=number, stage='REPLAN', waiting=None)
        require(batch.repair_accounting(state)[0] == counts, 'Settlement changed repair opportunities')
        batch.store.event(state, 'REPAIR_PLANNING_SETTLED', actor=actor, reason=reason,
                          settlement=artifact(target, batch.root), repair_counts=counts)
    return target


def _assignment(batch):
    state = batch.store.snapshot()
    if state.get('waiting') or state['stage'] == 'BLOCKED': return None
    if state.get('repair_planning'):
        return sealed(read(verify(state['repair_planning'], batch.root)))
    excluded = set(repair_candidates(batch, state))
    ids = [cid for cid in batch.repair_case_ids(state) if cid not in excluded]
    if not ids: return None
    # Retain all peer plans for cross-batch comparison but make their failures
    # ineligible for this assignment. The real state and peer ownership are unchanged.
    snapshot = deepcopy(state)
    for cid, row in snapshot['cases'].items():
        if cid not in ids and row['status'] in REJECTED: row['status'] = 'PEER_REPAIR'
    path = batch.root / 'repair-planning' / f'r{state["round"]+1:02d}-{uuid4().hex[:12]}' / 'assignment.json'
    record = seal({'at': now(), 'scene': _scene(batch, state), 'snapshot': snapshot,
                   'cases': {cid: digest(state['cases'][cid]) for cid in ids},
                   'result': str(path.with_name('result.json').relative_to(batch.root))})
    write_new(path, record)
    with batch.store.transaction() as st:
        st['repair_planning'] = artifact(path, batch.root)
        batch.store.event(st, 'REPAIR_PLANNING_STARTED', cases=ids, assignment=st['repair_planning'])
    return record


def _prepare(batch, agents, assignment):
    path = batch.root / assignment['result']
    if path.exists(): return sealed(read(path))
    packet = batch._prepare_replan(agents, assignment['snapshot'])
    # A blocked/uncertain call is resumable only after settlement. Do not turn
    # it into an empty completed assignment or hide it behind a peer's success.
    state = batch.store.snapshot()
    blocked = state.get('waiting')
    if blocked: return {'blocked': blocked}
    if packet is None:
        message='Repair planner produced no usable packet; resolve technical failure or configured budget before resuming'
        batch._set('BLOCKED',waiting=message)
        return {'blocked':message}
    record = seal({'at': now(), 'packet': packet})
    write_new(path, record)
    return record


def _adopt(batch, assignment, result):
    state = batch.store.snapshot()
    if result.get('blocked'):
        batch._set('BLOCKED', waiting=result['blocked'])
        return
    if state.get('waiting') or state['stage'] == 'BLOCKED': return
    if any(r['status'] in ledger.OPEN + ('UNCERTAIN',) for r in state['agent_calls'].values()):
        batch._set('BLOCKED', waiting='Settle open calls before adopting prepared repairs')
        return
    unchanged = (assignment['scene'] == _scene(batch, state)
                 and all(digest(state['cases'].get(cid)) == value for cid, value in assignment['cases'].items()))
    # The same coordinator holds .advance.lock; adoption rechecks full current
    # coverage, holdouts, bindings and scene capabilities, not the old snapshot.
    if unchanged and result['packet']:
        batch._adopt_replan(result['packet'])
    with batch.store.transaction() as st:
        binding = st.pop('repair_planning')
        st.setdefault('prepared_repairs', []).append({'assignment': binding,
            'result': artifact(batch.root / assignment['result'], batch.root),
            'adopted': bool(unchanged and result['packet'])})
        # Consume the reserved round even on stale input; its old paid answer
        # cannot be assigned to a different repair request on the next iteration.
        st['round'] = max(st['round'], assignment['snapshot']['round'] + 1)
        statuses = {r['status'] for r in st['cases'].values()}
        if 'CAPABILITY_PENDING' in statuses:
            st['stage'] = ('SUBJECTS' if 'PLANNED' in statuses else
                           'RENDER' if 'COMPILED' in statuses else 'CAPABILITY_BUILD')
        batch.store.event(st, 'REPAIR_PLANNING_FINISHED', adopted=bool(unchanged and result['packet']))


def overlap(batch, agents, work):
    assignment = _assignment(batch)
    if assignment is None: return work()
    # Foreground may use process pools; only the isolated planner uses this thread.
    # Drain both before scene mutation or adoption, including exception paths.
    with ThreadPoolExecutor(max_workers=1) as pool:
        planning = pool.submit(_prepare, batch, agents, assignment)
        value = work()
        # Keep useful peer work moving when a short compile finishes before the
        # model. Never cross the shared-scene barrier or begin a second planner.
        for stage in ('COMPILE', 'RENDER'):
            state = batch.store.snapshot()
            if planning.done() or state.get('waiting'): break
            if state['stage'] != stage: continue
            if stage == 'COMPILE': batch.compile()
            else: batch.render()
        result = planning.result()
    _adopt(batch, assignment, result)
    return value
