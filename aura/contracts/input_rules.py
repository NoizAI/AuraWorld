"""Read persisted input contracts as capabilities without changing their sealed records."""

_SCHEMA_NAMES = {
    'worldharness-supplementary-evaluation-v1': 'worldharness-supplementary-evaluation',
    'worldharness-round-test-policy-v2': 'worldharness-round-test-policy',
    'worldharness-camera-time-v2': 'worldharness-camera-interval-measurement',
    'worldharness-inference-protocol-v2': 'worldharness-frozen-inference',
    'worldharness-test-exclusion-audit-v2': 'worldharness-test-exclusion-audit',
    'worldharness-subject-observation-v1': 'worldharness-subject-observation',
    'worldharness-test-input-revalidation-v1': 'worldharness-test-input-revalidation',
}


def schema_name(value):
    return _SCHEMA_NAMES.get(value, value)


def protocol_content(record):
    """Compare verified records by meaning; keep the original bytes for artifact bindings."""
    return {**{k: v for k, v in record.items() if k != 'sha256'}, 'schema': schema_name(record.get('schema'))}


def motion_exclusion(record):
    return record.get('motion_exclusion', False)


def batch_rules(record):
    """Resolve optional input policies for both planning and standalone media handoffs."""
    return {'testset_owner': record.get('testset_owner', 'batch'),
            'test_difficulty': record.get('test_difficulty'),
            'motion_exclusion': record.get('motion_exclusion', True),
            'subject_observation': record.get('subject_observation')}
