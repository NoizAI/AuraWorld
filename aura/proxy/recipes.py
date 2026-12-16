"""Discoverable generic mechanisms; calibrated instances belong to scene/run data."""
from pathlib import Path

from ..core import artifact
from ..contracts.interaction import schema

_ROOT = Path(__file__).resolve().parent
_ROWS = (
    ('supported_steps', 'motion/steps.py', 'Alternating supported travel and angle-aware turns.',
     ['timed root positions', 'heading', 'height', 'support query']),
    ('seating', 'seating.py', 'Approach, settle feet, descend and retain bearing contact.',
     ['actor', 'sources', 'pivot', 'trajectory', 'seat', 'phases']),
    ('transfer', 'interactions.py', 'Reach, grasp, lift, move, place and release.',
     ['actor', 'sources', 'pivot', 'trajectory', 'grips', 'pickup_s', 'placed_s']),
    ('drive', 'interactions.py', 'Supported mounted movement with coordinated controls.',
     ['actor', 'sources', 'pivot', 'trajectory', 'seat', 'wheels']),
    ('contact_steps', 'motion/climbing.py', 'Articulated support transitions on calibrated contacts.',
     ['contact_animation', 'pelvis', 'support_phases']),
    ('animal_steps', 'motion/steps.py', 'Two or four simple limbs; coarse flight, landing and supported travel.',
     ['compatible segmented animal asset', 'path', 'heading', 'support query']),
)
_LIMITS = {
    'supported_steps': ['Supported locomotion; elevation transitions require explicit contact controls.'],
    'seating': ['One actor with calibrated bearing surfaces and phase timing.'],
    'transfer': ['One actor and one rigid assembly of declared scene or case bodies.',
                 'Trajectory controls translation and yaw, not arbitrary-axis rotation.',
                 'No multiple-owner handoff or worn-body attachment timeline.'],
    'drive': ['Requires a compatible calibrated scene assembly and supported actor.'],
    'contact_steps': ['Explicit reachable contacts and support phases; no automatic mechanism synthesis.'],
    'animal_steps': ['Two or four single-segment limbs; no detailed knees, separate feet or articulated head.',
                     'Subject preparation supplies compatible bird/quadruped template geometry while retaining its identity reference.',
                     'Template flight/ground transitions use the declared path height; coarse wing settling needs compatible parts.'],
}


def catalog(*, execution=False):
    if not execution:
        return [{'id': name, 'description': description} for name, _, description, _ in _ROWS]
    return [{'id': name, 'description': description, 'parameters': parameters,
             **({'input_schema': schema(name)} if name in ('seating', 'transfer', 'drive') else {}),
             'limits': _LIMITS[name],
             'implementation': artifact(_ROOT / path)}
            for name, path, description, parameters in _ROWS]
