"""Per-shot intent and sampled render evidence; no scene-wide inventory expansion."""
from copy import deepcopy
import math

from ..core import require

SCHEMA = 'worldharness-video-shot-v1'

def validate(context, *, duration=None, known=None):
    require(context.get('schema') == SCHEMA, 'Unknown VIDEO shot context')
    require(isinstance(context.get('summary'), str) and context['summary'].strip(), 'Shot needs a summary')
    require(len(context['summary']) <= 600, 'Shot summary is too long')
    segments = context.get('environment', [])
    require(isinstance(segments, list) and len(segments) <= 8, 'Shot has too many environment segments')
    previous = -1.
    for row in segments:
        start, end = row['start'], row['end']
        require(all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end))
                and 0 <= start < end and start >= previous, 'Invalid shot environment timing')
        require(duration is None or end <= duration + .1, 'Shot environment exceeds clip duration')
        require(isinstance(row['description'], str) and 0 < len(row['description'].strip()) <= 1000,
                'Shot environment needs a bounded description')
        require(row['targets'] and all(isinstance(t, str) for t in row['targets']), 'Shot environment needs target IDs')
        unknown = set(row['targets']) - known if known is not None else set()
        require(not unknown, f'Shot environment has unknown target IDs at {start:g}–{end:g}s: {sorted(unknown)}')
        previous = start
    require(sum(len(r['description']) for r in segments) <= 1600, 'Shot environment text exceeds 1600 characters')
    return context


def compile_context(planned, camera, duration):
    shot = planned.get('shot') or {}
    summary = shot.get('objective') or planned.get('title') or planned.get('story', '').split('\n')[0]
    context = {'schema': SCHEMA, 'summary': summary,
               'environment': deepcopy(shot.get('environment', [])),
               'semantic_source': 'planner_intent', 'occlusion': 'not_measured', 'samples': []}
    validate(context, duration=duration)
    poses = camera.get('eye', [])
    indices = sorted({round((len(poses) - 1) * n / 4) for n in range(5)}) if poses else []
    context['camera_samples'] = [{'time': poses[i][0] * duration, 'eye': poses[i][1],
                                 'target': camera['target'][i][1]} for i in indices]
    return context


def environment_text(context):
    validate(context)
    lines = []
    for row in context['environment']:
        samples = [s for s in context.get('samples', []) if row['start'] <= s['time'] <= row['end']]
        evidence = [s['targets'].get(t, {'resolved': False}) for s in samples for t in row['targets']]
        # Absence in samples does not fail the proxy. Omit an unsupported descriptive block;
        # unresolved IDs and unsampled intervals are never treated as proof of absence.
        if evidence and all(e['resolved'] and e['pixels'] == 0 for e in evidence):
            continue
        lines.append(f"Environment {row['start']:g}–{row['end']:g}s: {row['description'].strip()}")
    return '\n'.join(lines)
