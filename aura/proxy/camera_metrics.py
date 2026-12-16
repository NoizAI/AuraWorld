"""Frame-interval camera measurements; actor motion never participates in speed quotas."""
import math
import numpy as np

from ..core import require
from ..world.geometry import interpolate

BANDS = (("stationary", .05, 3.), ("slow", .7, 18.), ("medium", 1.7, 45.), ("fast", math.inf, math.inf))
DEFAULT = {'shares': {'fast': .4, 'medium': .4, 'slow': .15, 'stationary': .05},
           'tolerance': .08, 'brisk_count': 2, 'brisk_fraction': .65, 'sustained_fast_seconds': 2.}


def policy(value):
    result = {**DEFAULT, **value}
    require(set(result) == set(DEFAULT), 'Unknown camera exploration policy field')
    require(set(result['shares']) == {b[0] for b in BANDS} and
            all(type(v) in (int, float) and 0 <= v <= 1 for v in result['shares'].values()) and
            abs(sum(result['shares'].values()) - 1) < 1e-6, 'Camera time shares must sum to one')
    require(0 <= result['tolerance'] < 1 and type(result['brisk_count']) is int and result['brisk_count'] >= 0
            and 0 < result['brisk_fraction'] <= 1 and result['sustained_fast_seconds'] > 0, 'Invalid camera tolerance or brisk requirement')
    return result


def measure(case, *, frames, fps):
    camera = case['camera']
    times = np.arange(frames) / fps
    normalized = np.linspace(0, 1, frames)
    def sample(keys):
        return np.asarray([interpolate(keys, fraction) for fraction in normalized])
    eyes, targets = sample(camera['eye']), sample(camera['target'])
    direction = targets - eyes
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    fov_keys = camera.get('fov_track') or [[0, camera.get('fov', 62)], [1, camera.get('fov', 62)]]
    fov = sample(fov_keys)
    dt = np.diff(times)
    distance = np.linalg.norm(np.diff(eyes, axis=0), axis=1)
    turn = np.degrees(np.arccos(np.clip((direction[:-1] * direction[1:]).sum(1), -1, 1)))
    speed, angular = distance / dt, (turn + abs(np.diff(fov))) / dt
    seconds = {b[0]: 0. for b in BANDS}
    longest = current = 0.
    for translation, rotation, duration in zip(speed, angular, dt):
        band = next(k for k, ms, ds in BANDS if translation <= ms and rotation <= ds)
        seconds[band] += float(duration)
        current = current + float(duration) if band == 'fast' else 0.
        longest = max(longest, current)
    span = float(np.degrees(np.arccos(np.clip(direction @ direction[0], -1, 1))).max())
    return {'schema': 'worldharness-camera-interval-measurement', 'intervals': frames - 1,
            'seconds': seconds, 'duration_s': float(times[-1]),
            'shares': {k: v / times[-1] for k, v in seconds.items()},
            'longest_fast_s': longest, 'path_m': float(distance.sum()),
            'peak_translation_m_s': float(speed.max()), 'peak_turn_deg_s': float((turn / dt).max()),
            'view_span_deg': span, 'look_back': span >= 100,
            'revisit': bool(distance.sum() >= 2 and np.linalg.norm(eyes[-1] - eyes[0]) <= max(1, distance.sum() * .25)),
            'occlusion_reappearance': 'requires_visibility_evidence',
            'bands': [{'name': k, 'translation_max_m_s': ms if math.isfinite(ms) else None,
                       'angular_with_zoom_max_deg_s': ds if math.isfinite(ds) else None} for k, ms, ds in BANDS]}


def summarize(rows, requested):
    """Aggregate accepted exploration inputs only, separately for each training/test split."""
    requested = policy(requested)
    result = {}
    for split in ('train', 'test'):
        subset = [r['camera_metrics'] for r in rows if r['split'] == split and r['content'] == 'camera_exploration']
        seconds = {k: sum(r['seconds'][k] for r in subset) for k in requested['shares']}
        duration = sum(seconds.values())
        measured = {k: v / duration if duration else None for k, v in seconds.items()}
        shortfall = {k: max(0., v - requested['tolerance'] - (measured[k] or 0)) for k, v in requested['shares'].items()}
        excess = {k: max(0., (measured[k] or 0) - v - requested['tolerance']) for k, v in requested['shares'].items()}
        brisk = sum(r['shares']['fast'] >= requested['brisk_fraction'] and
                    r['longest_fast_s'] >= requested['sustained_fast_seconds'] for r in subset)
        result[split] = {'denominator': 'accepted_camera_exploration_frame_intervals', 'cases': len(subset),
                         'duration_s': duration, 'requested': requested, 'measured': measured,
                         'shortfall': shortfall, 'excess': excess, 'brisk': brisk,
                         'complete': bool(subset) and not any(shortfall.values()) and not any(excess.values())
                                     and brisk >= requested['brisk_count']}
    return result
