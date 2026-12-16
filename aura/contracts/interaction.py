"""Required interaction inputs, shared by recipe discovery and execution.

The engine additionally checks timing, ownership, reach and actual support geometry.
Optional controller fields remain governed by their mechanism implementation.
"""
from copy import deepcopy

from ..core import require


NUMBER = {'type': 'number'}
NAME = {'type': 'string', 'minLength': 1}
XYZ = {'type': 'array', 'minItems': 3, 'maxItems': 3, 'items': NUMBER}
IDS = {'type': 'array', 'items': NAME, 'uniqueItems': True}


def _object(properties, *, required=None):
    return {'type': 'object', 'properties': properties,
            'required': list(properties if required is None else required)}


def _array(item, minimum=0):
    return {'type': 'array', 'items': item, 'minItems': minimum}


POSE = _object({'t': NUMBER, 'position': XYZ, 'yaw': NUMBER}, required=['t', 'position'])
CONTACTS = {'type': 'array', 'minItems': 2, 'maxItems': 2, 'items': XYZ}
GRIP = _object({'side': {'enum': ['left', 'right']}, 'point': XYZ,
                'start': NUMBER, 'end': NUMBER})
SEAT = {
    'entity': NAME, 'point': XYZ, 'foot_level_z': NUMBER, 'yaw': NUMBER,
    'sit_start': NUMBER, 'sit_end': NUMBER, 'contacts': IDS,
    'foot_contacts': IDS, 'feet': CONTACTS,
}
COMMON = {
    'id': NAME, 'kind': {'enum': ['seating', 'transfer', 'drive']}, 'duration_s': NUMBER,
    'sources': {**IDS, 'minItems': 1}, 'pivot': XYZ,
    'actor': _object({'id': NAME, 'height': NUMBER, 'keys': _array(POSE, 2)}),
    'trajectory': _array(POSE, 2),
    'phases': _array(_object({'start': NUMBER, 'end': NUMBER, 'state': NAME})),
}
SCHEMAS = {
    'seating': _object({**COMMON, 'seat': _object({**SEAT, 'hands': CONTACTS,
        'hand_contacts': IDS}, required=list(SEAT))}),
    'transfer': _object({**COMMON, 'pickup_s': NUMBER, 'placed_s': NUMBER,
        'grips': _array(GRIP)}),
    'drive': _object({**COMMON, 'seat': _object({**SEAT, 'drive_start': NUMBER,
        'hands': CONTACTS, 'hand_contacts': IDS}),
        'wheels': _array(_object({'sources': {**IDS, 'minItems': 1}, 'pivot': XYZ,
                                 'axis': XYZ, 'radius': NUMBER}), 2)}),
}
for _kind, _schema in SCHEMAS.items():
    _schema['properties']['kind'] = {'const': _kind}
    _schema['properties']['grips'] = _array(GRIP)


def schema(kind):
    require(isinstance(kind, str) and kind in SCHEMAS, 'Unknown interaction kind')
    return deepcopy(SCHEMAS[kind])
