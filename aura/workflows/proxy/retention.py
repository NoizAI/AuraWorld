"""Retain verified distinct outputs in a new bounded production without rewriting their provenance."""
from copy import deepcopy
from collections import Counter
from pathlib import Path

from ...core import artifact, now, read, require, seal, sealed, verify, write_new


def extension_source(path, *, count, split, environment):
    """Validate a settled source before allocating a larger, independent batch."""
    from . import Batch
    source = Batch(path)
    state = source.store.snapshot()
    ids = {s['id'] for s in source.config['slots']}
    require(len(ids) == len(source.config['slots']) == source.config['count'], 'Source allocation is incomplete')
    require(split == source.config.get('split', 'train'), 'Extension split differs')
    require(environment == source.config['environment'], 'Expansion environment differs')
    require(count >= source.config['count'], 'Expansion count cannot shrink the source target')
    require(state['stage'] == 'DONE' and set(state['cases']) == ids, 'Extension requires a settled source')
    if count > source.config['count']:
        require(split == 'train', 'Only training batches can expand')
        require(all(r['status'] == 'READY' for r in state['cases'].values()),
                'Expansion requires a complete READY source')
    else:
        require(any(r['status'] != 'READY' for r in state['cases'].values()), 'No missing slots to fill')
    require(not any(c['status'] in ('INTENT', 'RUNNING', 'UNCERTAIN')
                    for book in ('calls', 'agent_calls') for c in state.get(book, {}).values()),
            'Expansion source has unsettled calls')
    require(all(state['cases'][s['id']]['slot'] == s for s in source.config['slots']),
            'Expansion source slots differ from their frozen allocation')
    return source


def extension_slots(source, count, shares, *, production, seed, prefix):
    """Allocate the remaining marginal quotas without reshuffling retained slots."""
    from . import plan
    old = source.config['slots']
    target = plan.scene_slots(count, deepcopy(shares), seed=seed, production=production)
    if count == len(old):
        require(all(Counter(s.get(k, False) for s in old) == Counter(s.get(k, False) for s in target)
                    for k in ('content', 'viewpoint', 'gt_start', 'follow')), 'Fill quotas differ from the source')
        return []
    remaining = Counter(s['content'] for s in target)
    remaining.subtract(s['content'] for s in old)
    size = count - len(old)
    starts = sum(s['gt_start'] for s in target) - sum(s['gt_start'] for s in old)
    follows = sum(bool(s.get('follow')) for s in target) - sum(bool(s.get('follow')) for s in old)
    require(all(n >= 0 for n in remaining.values()) and 0 <= starts <= size
            and 0 <= follows <= remaining['human_environment'], 'Retained slots exceed the expanded quotas')
    residual = {**deepcopy(shares), 'content': dict(remaining), 'gt_start': starts / size,
                'follow': follows / remaining['human_environment'] if remaining['human_environment'] else 0}
    slots = plan.scene_slots(size, residual, seed=seed, production=production)
    used = {s['id'] for s in old}
    number = max((int(cid[len(prefix):]) for cid in used
                  if cid.startswith(prefix) and cid[len(prefix):].isdigit()), default=0)
    for slot in slots:
        while True:
            number += 1
            cid = f'{prefix}{number:03d}'
            if cid not in used:
                break
        slot['id'] = cid
        used.add(cid)
    combined = old + slots
    require(all(Counter(s.get(k, False) for s in combined) == Counter(s.get(k, False) for s in target)
                for k in ('content', 'viewpoint', 'gt_start', 'follow')),
            'Expanded allocation does not match the total quotas')
    return slots


def production_history(batch, state=None):
    """Read the retention chain, including explicit expansions, without changing records.

    CASES_RETAINED binds the immediate parent; per-case origins may skip generations.
    An explicit extension can increase the target; other cross-target reuse stays separate.
    """
    root, config = batch.root.resolve(), batch.config
    state = state if state is not None else batch.store.snapshot()
    history, seen = [], set()
    while True:
        require(root not in seen, 'Cyclic batch retention history')
        seen.add(root)
        record = sealed(read(verify(state['retention'], root))) if state.get('retention') else None
        history.append({'root': root, 'config': config, 'state': state, 'retention': record})
        if not record:
            break
        events = [e for e in state.get('events', []) if e['kind'] == 'CASES_RETAINED']
        require(len(events) == 1, 'Retention history requires one immediate source batch')
        parent = verify(events[0]['source_batch']).parent
        require(parent == Path(record['source_state']['path']).resolve().parent,
                'Retention history source differs from its recorded state')
        previous = read(parent / 'batch.json')
        extension = config.get('extension')
        expanding = bool(extension and verify(extension['source_batch']).parent == parent
                         and set(extension['retained_ids']) == set(record['cases']))
        if (previous['scene']['scene_id'] != config['scene']['scene_id'] or
                (previous['count'] != config['count'] and not expanding) or
                previous.get('split', 'train') != config.get('split', 'train') or
                bool(previous.get('production')) != bool(config.get('production')) or
                ({s['id'] for s in previous['slots']} != {s['id'] for s in config['slots']} and not expanding)):
            break
        root, config, state = parent, previous, read(parent / 'state.json')
    return list(reversed(history))


def retain(batch, source, case_ids, *, actor, evidence):
    require(actor and str(evidence).strip(), 'Retention requires an explicit authorization')
    require(batch.root != source.root, 'Retain into a new batch, not its source')
    require(batch.config['split'] == source.config['split'], 'Cannot retain cases across data splits')
    extension = batch.config.get('extension')
    ids = list(case_ids)
    require((ids or extension and extension.get('mode') == 'fill') and len(ids) == len(set(ids)),
            'Retained case IDs must be unique')
    if extension:
        require(artifact(source.root / 'batch.json') == extension['source_batch']
                and set(ids) == set(extension['retained_ids']), 'Expansion retention source or cases differ')
    state = source.store.snapshot()
    source_state = artifact(source.root/'state.json')
    require(not state.get('decision') or read(verify(state['decision'], source.root))['decision'] != 'REJECT',
            'A rejected source batch cannot be retained')
    slots = {s['id']: s for s in batch.config['slots']}
    for target_path, source_path in ((batch.scene.root/batch.scene.spec.get('world','world.json'),
                                      source.scene.root/source.scene.spec.get('world','world.json')),
                                     (batch.scene.reference,source.scene.reference)):
        require(artifact(target_path)['sha256'] == artifact(source_path)['sha256'],
                'Retained outputs require the same protected scene inputs')
    require(batch.scene.spec.get('camera_volume') == source.scene.spec.get('camera_volume'),
            'Retained outputs require the same camera constraints')
    require(bool(batch.scene.spec.get('npcs')) == bool(source.scene.spec.get('npcs')),
            'Retained actor configuration differs')
    if source.scene.spec.get('npcs'):
        require(artifact(batch.scene.root/batch.scene.spec['npcs'])['sha256'] ==
                artifact(source.scene.root/source.scene.spec['npcs'])['sha256'],
                'Retained actor configuration differs')
    require(batch.config['proxy']['frames'] == source.config['proxy']['frames'] and
            batch.config['proxy']['fps'] == source.config['proxy']['fps'] and
            batch.config['proxy']['size'] == source.config['proxy']['size'], 'Retained media format differs')
    rows = {}; subjects = {}; sources = {}
    for cid in ids:
        original = state['cases'].get(cid)
        require(original and original['status'] == 'READY' and cid in slots, 'Only completed matching slots can be retained')
        if extension:
            require(original['slot'] == slots[cid], 'Expansion must preserve the complete source slot')
        require(all(original['slot'].get(k) == slots[cid].get(k) for k in ('content','viewpoint','gt_start')),
                'Retention must preserve slot content and starting-view quotas')
        folder = (source.root/original['folder']).resolve()
        receipt_path = folder/'render/completion.json'
        receipt = sealed(read(receipt_path))
        require(not receipt['issues'], 'Retained render has unresolved issues')
        origin = Path(verify(original['retained_from']['source_batch'])).parent if original.get('retained_from') else source.root
        require(verify(receipt['source_case'], origin) == folder/'case.json', 'Retained case receipt points to another case')
        verify(receipt['batch'], origin)
        media = verify(receipt['outputs']['proxy'], receipt_path.parent)
        sources[cid] = {'source_case': artifact(folder/'case.json'), 'receipt': artifact(receipt_path),
                        'proxy': artifact(media), 'source_batch': artifact(origin/'batch.json')}
        row = deepcopy(original)
        row.update(folder=str(folder), slot=deepcopy(slots[cid]), planning_source='retained',
                   retained_from=sources[cid])
        rows[cid] = row
        subjects.update({k:deepcopy(v) for k,v in state.get('subjects',{}).items() if k.startswith(cid+'/')})
    with batch.store.transaction() as target:
        require(target['stage'] == 'PLAN' and not target['agent_calls'] and not target['cases'],
                'Retention is allowed only before new planning starts')
        verify(source_state)
        require(read(source.root/'state.json') == state, 'Source state changed during retention')
        path = batch.root/'retention/source.json'
        write_new(path, seal({'at':now(), 'actor':actor, 'evidence':evidence,
            'source_state':source_state, 'cases':sources,
            'independent_visual_review':False, 'user_approval':None}))
        target['cases'].update(rows)
        target.setdefault('subjects',{}).update(subjects)
        target['retention'] = artifact(path,batch.root)
        batch.store.event(target,'CASES_RETAINED',cases=ids,source_batch=artifact(source.root/'batch.json'))
    return path
