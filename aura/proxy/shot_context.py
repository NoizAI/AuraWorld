"""Record target pixels across the clip and declared observation intervals."""
from copy import deepcopy
from math import ceil, floor

from ..contracts.video_shot import validate
from ..core import require


OBSERVATION_SCHEMA = 'worldharness-subject-observation'
OBSERVATION_DEFAULT = {'opening_fraction': .2, 'min_visible_fraction': .75,
                       'min_pixels': 16, 'min_frame_fraction': .0005}


def observation_policy(value=None):
    value = {**OBSERVATION_DEFAULT, **(value or {})}
    require(set(value) == set(OBSERVATION_DEFAULT), 'Unknown subject observation setting')
    require(all(type(v) in (int, float) for v in value.values()), 'Numeric subject observation settings required')
    require(0 <= value['opening_fraction'] < 1 and 0 < value['min_visible_fraction'] <= 1
            and 0 < value['min_frame_fraction'] < 1 and value['min_pixels'] >= 1,
            'Invalid subject observation limits')
    return value


class SubjectObservation:
    """Dense rendered-mask evidence for declared subjects and moving articulated parts.

    Presence and projected size are necessary, but do not prove semantic action readability.
    Ambient scene movement is deliberately outside this acceptance contract.
    """
    def __init__(self, case, world, *, frames, size, hidden=()):
        self.policy = observation_policy(case['subject_observation'])
        self.frames = frames
        self.first = ceil(frames * self.policy['opening_fraction'])
        self.threshold = max(self.policy['min_pixels'], ceil(size[0] * size[1] * self.policy['min_frame_fraction']))
        self.targets = {s['id']: sorted(s['entities'])
                        for s in case.get('introduced_subjects', []) if not set(s['entities']) & set(hidden)}
        for name, track in case.get('joints', {}).items():
            if isinstance(track, list) and len(track) > 1 and any(row[1] != track[0][1] for row in track[1:]):
                self.targets['joint:' + name] = sorted(set(world.get('joints', {}).get(name, {}).get('members', [])) - set(hidden))
        self.targets = {k: v for k, v in self.targets.items() if v}
        self.samples = []

    def add(self, frame, masks, state, *, scale=1):
        self.samples.append({'frame': frame, 'targets': {target: {
            'active': any(state['objects'].get(e, {}).get('exists', False) for e in ids),
            'pixels': round(sum(int(masks[e].sum()) for e in ids if e in masks) / scale ** 2)
        } for target, ids in self.targets.items()}})

    def finish(self):
        issues, measured = [], {}
        for target, ids in self.targets.items():
            rows = [s['targets'][target] for s in self.samples if s['frame'] >= self.first]
            active = [r for r in rows if r['active']]
            visible = sum(r['pixels'] >= self.threshold for r in active)
            fraction = visible / len(active) if active else 0
            measured[target] = {'entities': ids, 'active_frames': len(active), 'visible_frames': visible,
                                'visible_fraction': fraction, 'max_pixels': max((r['pixels'] for r in rows), default=0)}
            if fraction < self.policy['min_visible_fraction']:
                issues.append(f'Subject observation: {target} visible in {visible}/{len(active)} active frames '
                              f'after opening; need {self.policy["min_visible_fraction"]:.0%} at >= {self.threshold} pixels')
        if len(self.samples) != self.frames:
            issues.append('Subject observation: incomplete rendered frame evidence')
        return {'schema': OBSERVATION_SCHEMA, 'policy': self.policy, 'status': 'REWORK' if issues else 'PASS',
                'frames_measured': len(self.samples), 'first_checked_frame': self.first,
                'pixel_threshold': self.threshold, 'targets': measured, 'samples': self.samples,
                'scope': 'Rendered entity pixels, presence and projected size only; not semantic action readability.',
                'issues': issues}


def sample_frames(context, count, fps):
    """Keep clip overview samples and observe each interval's beginning, middle and end."""
    frames = {round((count - 1) * n / 4) for n in range(5)}
    for row in context['environment']:
        first = max(0, ceil(row['start'] * fps))
        last = min(count - 1, floor(row['end'] * fps))
        if first <= last:
            frames.update((first, round((first + last) / 2), last))
    return frames


def target_entities(world, context):
    targets = {t for r in context['environment'] for t in r['targets']}
    known={e['id']:e for e in world['entities']}
    def matches(entity,target):
        seen=set()
        while entity and entity['id'] not in seen:
            seen.add(entity['id'])
            if entity['id']==target or entity.get('parent')==target or entity['id'].startswith(target+'/'):
                return True
            source=entity.get('source_entity')
            if source==target:return True
            entity=known.get(source)
        return False
    return {target: [e['id'] for e in world['entities'] if matches(e,target)]
            for target in sorted(targets)}


def record_sample(frame, fps, masks, entities):
    return {'frame': frame, 'time': frame / fps,
            'targets': {target: {'pixels': sum(int(masks[e].sum()) for e in ids if e in masks),
                                 'resolved': bool(ids)} for target, ids in entities.items()}}


def with_samples(context, samples):
    result = deepcopy(validate(context))
    result.update(samples=samples, occlusion='sampled_entity_masks' if samples else 'not_measured',
                  evidence_scope='Entity pixels at sampled frames only; surface orientation and descriptive states are planner intent.')
    return result
