"""Intent and delivery contracts for goal-driven proxy construction."""

INTENT = {
    'type': 'object', 'additionalProperties': False,
    'required': ['goal', 'acceptance', 'targets'],
    'properties': {
        'goal': {'type': 'string', 'minLength': 1,
                 'description': 'Visible action, spatial relationship and outcome; Builder chooses execution details.'},
        'acceptance': {'type': 'array', 'minItems': 1, 'items': {'type': 'string', 'minLength': 1},
                       'description': 'Observable requirements at the assigned task granularity. Do not invent exact footfall counts, joint schedules or anatomical precision.'},
        'targets': {'type': 'array', 'uniqueItems': True, 'items': {'type': 'string'}},
        'family': {'type': 'string', 'maxLength': 64},
        'recipe': {'type': 'string'},
    },
}

DELIVERY = {
    'type': 'object', 'additionalProperties': False,
    'required': ['status', 'summary'],
    'properties': {
        'status': {'type': 'string', 'enum': ['candidate', 'revise', 'scene_change', 'replan', 'unsupported']},
        'summary': {'type': 'string', 'minLength': 1},
        'draft': {'type': 'string'},
        'observations': {'type': 'array', 'items': {'type': 'string'}},
        'acceptance_checks': {'type': 'array', 'items': {
            'type': 'object', 'additionalProperties': False,
            'required': ['criterion', 'met', 'evidence'],
            'properties': {'criterion': {'type': 'integer', 'minimum': 0},
                           'met': {'type': 'boolean'}, 'evidence': {'type': 'string', 'minLength': 1}}}},
        'request_file': {'type': 'string'},
    },
}
