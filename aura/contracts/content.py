"""Explicit subject identities and checked semantic origins of case geometry.

An entry in ``additions`` is a storage operation, not necessarily a new subject.
Labels alone do not establish origin: require the sealed compiler record, bound
source bytes, output membership and connected primary/secondary lineage.
"""
from copy import deepcopy

from . import validate_json
from ..core import digest, require

SCHEMA = 'worldharness-case-content-v1'
FIELDS = ('content_schema', 'introduced_subjects', 'geometry_origins')
SUBJECT = {'type': 'object', 'additionalProperties': False, 'required': ['id', 'kind'],
           'properties': {'id': {'type': 'string', 'minLength': 1},
                          'kind': {'enum': ['person', 'animal', 'object']}}}
SUBJECTS = {'type': 'array', 'items': SUBJECT, 'maxItems': 32}


def planned_subjects(plan, events=None):
    """Planner declarations plus explicit identities of selected asset operations."""
    declarations = [{'id': s['id'], 'kind': s['kind']} for s in plan.get('subjects', [])]
    notes = []
    for event in (events or {}).get('events', []):
        if event['id'] not in plan.get('scene_events', []):
            continue
        if 'introduced_subjects' in event:
            validate_json(event['introduced_subjects'], SUBJECTS)
            declarations.extend(event['introduced_subjects'])
        else:
            # Events without explicit declarations use the operation type to identify new subjects.
            notes.append({'compatibility': 'LEGACY_ASSET_SUBJECT_COMPAT', 'event': event['id']})
            if event['type'] == 'supported_hops':
                declarations.append({'id': event['id'], 'kind': 'animal'})
    unique = {}
    for row in declarations:
        require(row['id'] not in unique or unique[row['id']] == row,
                'Conflicting planned subject declarations')
        unique[row['id']] = row
    return list(unique.values()), notes


def bind(case, world, declarations):
    """Compiler-owned finalization from planner/selected-asset declarations.

    Geometry keeps living in additions. Subject membership follows explicit
    ownership metadata, never a naming prefix or the fact that an ID is new.
    """
    validate_json(declarations, SUBJECTS)
    additions = case.get('additions', [])
    origins = existing_origins(case, world)
    known = {e['id'] for e in world['entities']}
    introduced, claimed = [], set()
    for declaration in declarations:
        sid = declaration['id']
        members, changed = set(), True
        while changed:
            before = len(members)
            members.update(e['id'] for e in additions if e['id'] == sid
                           or e.get('motion_subject') == sid or e.get('parent') == sid
                           or e.get('parent') in members)
            changed = len(members) != before
        require(members, 'Declared subject has no geometry: ' + sid)
        require(not members & claimed, 'Subject geometry has multiple owners: ' + sid)
        claimed.update(members)
        introduced.append({**declaration, 'entities': sorted(members)})
    geometry = {}
    for entity in additions:
        eid = entity['id']
        if eid in claimed:
            continue
        if eid in known:
            geometry[eid] = {'kind': 'existing', 'source': eid}
        elif eid in origins:
            geometry[eid] = {'kind': 'derived', 'source': origins[eid]}
        elif entity.get('role') == 'environment_fixture':
            geometry[eid] = {'kind': 'fixture'}
        else:
            require(False, 'Unclassified geometry; declare a subject or checked origin: ' + eid)
    value = {**case, 'content_schema': SCHEMA, 'introduced_subjects': introduced,
             'geometry_origins': geometry}
    validate(value, world, expected=declarations)
    case.update({key: value[key] for key in FIELDS})
    return case


def validate(case, world, *, expected=None):
    """Validate an explicit manifest; partial/new formats never use legacy inference."""
    require(case.get('content_schema') == SCHEMA, 'Missing or unsupported content_schema')
    require(all(key in case for key in FIELDS), 'Incomplete case content manifest')
    rows, geometry = case['introduced_subjects'], case['geometry_origins']
    require(isinstance(rows, list) and len(rows) <= 32 and isinstance(geometry, dict),
            'Invalid content manifest fields')
    known = {e['id'] for e in world['entities']}
    additions = {e['id']: e for e in case.get('additions', [])}
    require(len(additions) == len(case.get('additions', [])), 'Duplicate geometry IDs')
    ids, claimed, declarations = set(), set(), []
    for row in rows:
        require(isinstance(row, dict) and set(row) == {'id', 'kind', 'entities'},
                'Subject needs id, kind and exact geometry members')
        sid, members = row['id'], row['entities']
        require(isinstance(sid, str) and sid and sid not in ids and sid not in known,
                'Duplicate or existing introduced subject ID')
        require(row['kind'] in ('person', 'animal', 'object'), 'Invalid introduced subject kind')
        require(isinstance(members, list) and members
                and all(isinstance(eid, str) and eid for eid in members)
                and len(set(members)) == len(members),
                'Subject geometry members must be unique and nonempty')
        require(set(members) <= additions.keys() and not set(members) & known,
                'Subject geometry is missing or belongs to the fixed world')
        require(all(additions[eid].get('role') != 'environment_fixture' for eid in members),
                'Introduced subject geometry cannot be an environment fixture')
        require(not claimed.intersection(members), 'Subject geometry has multiple owners')
        ids.add(sid); claimed.update(members)
        declarations.append({'id': sid, 'kind': row['kind']})
    if expected is not None:
        validate_json(expected, SUBJECTS)
        require(len({r['id'] for r in expected}) == len(expected), 'Duplicate subject declarations')
        require(sorted(declarations, key=lambda r: r['id']) == sorted(expected, key=lambda r: r['id']),
                'Compiled subjects differ from planner declarations')
    require(not claimed.intersection(geometry), 'Introduced geometry also has an existing origin')
    require(claimed | geometry.keys() == additions.keys(), 'Unclassified or unknown geometry in content manifest')
    checked = existing_origins(case, world)
    for eid, origin in geometry.items():
        require(isinstance(origin, dict), 'Invalid geometry origin')
        kind = origin.get('kind')
        if kind == 'existing':
            require(set(origin) == {'kind', 'source'} and origin['source'] == eid and eid in known,
                    'Existing origin must name its fixed-world entity')
        elif kind == 'derived':
            require(set(origin) == {'kind', 'source'} and checked.get(eid) == origin['source'],
                    'Derived geometry lacks checked source evidence: ' + eid)
        elif kind == 'fixture':
            require(set(origin) == {'kind'} and additions[eid].get('role') == 'environment_fixture',
                    'Fixture origin is not a compiler fixture')
        else:
            require(False, 'Unknown geometry origin kind')
    return {'schema': SCHEMA, 'compatibility': False, 'introduced_subjects': deepcopy(rows),
            'geometry_origins': deepcopy(geometry)}


def read(case, world, *, expected=None):
    if any(key in case for key in FIELDS):
        return validate(case, world, expected=expected)
    require(expected is None, 'Explicit declarations require an explicit content manifest')
    return _legacy_content(case, world)


def _legacy_content(case, world):
    """Infer ownership from IDs only for frozen cases that lack an explicit content manifest."""
    known = {e['id'] for e in world['entities']}
    origins = existing_origins(case, world)
    rows = [{'id': e['id'], 'kind': 'object', 'entities': [e['id']]}
            for e in case.get('additions', []) if e['id'] not in known and e['id'] not in origins
            and e.get('role') != 'environment_fixture']
    return {'schema': 'legacy-additions', 'compatibility': True,
            'compatibility_reason': 'LEGACY_CONTENT_COMPAT: no explicit content manifest',
            'introduced_subjects': rows, 'geometry_origins': {eid: {'kind': 'derived', 'source': source}
                                                            for eid, source in origins.items()}}


def existing_origins(case, world):
    """Map checked derived output IDs to their original fixed-world source IDs.

    Missing, stale or incomplete evidence grants no exemption. This consumes
    compiler evidence; it does not replace compilation or geometry validation.
    """
    known = {e['id']: e for e in world['entities']}
    additions = {e['id']: e for e in case.get('additions', [])}
    source_digests = {}
    result = {}
    for record in case.get('scene_event_records', []):
        if (record.get('schema') != 'worldharness-scene-event-record-v1'
                or record.get('sha256') != digest({k: v for k, v in record.items() if k != 'sha256'})):
            continue
        checks = record.get('checks', [])
        if (not any(c.get('status') == 'PASS' for c in checks)
                or any(c.get('status') not in ('PASS', 'NOT_APPLICABLE') for c in checks)):
            continue
        outputs = set(record.get('entities', []))
        evidence = record.get('evidence', {})
        origins = {}

        def belongs(eid, source):
            entity = additions.get(eid, {})
            return (eid in outputs and entity.get('scene_event') == record['id']
                    and entity.get('source_entity') == source)

        for link in evidence.get('linkage', []):
            source = link.get('source')
            if source not in known or source not in record.get('sources', []):
                continue
            bound = record.get('source_hashes', {}).get(source)
            if source not in source_digests:
                source_digests[source] = digest(known[source])
            if bound != source_digests[source] or link.get('source_sha256') != bound:
                continue
            if belongs(link.get('entity'), source):
                origins[link['entity']] = source
        pending = dict(evidence.get('lineage', {}))
        while pending:
            connected = set(pending) & origins.keys()
            if not connected:
                break
            for parent in connected:
                for child in pending.pop(parent):
                    if belongs(child.get('entity'), origins[parent]):
                        origins[child['entity']] = origins[parent]
        result.update(origins)
    return result
