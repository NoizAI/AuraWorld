"""Checkpoint selection from complete, comparable epoch scores."""
from ..core import require

DEFAULT = {'kind': 'near_best_peak', 'tolerance': 0.5, 'decline_epochs': 2}


def choose(epochs, policy=None):
    policy = dict(DEFAULT if policy is None else policy)
    require(policy.get('kind') in ('near_best_peak', 'highest_mean'), 'Unknown selection policy')
    complete = sorted((e for e in epochs if e['complete']), key=lambda e: e['epoch'])
    ordered = sorted(complete, key=lambda e: (-e['score'], -e['p10'], e['epoch']))
    peaks = []
    if ordered and policy['kind'] == 'near_best_peak':
        tolerance, count = policy['tolerance'], policy['decline_epochs']
        require(type(tolerance) in (int, float) and 0 <= tolerance <= 100, 'Invalid score tolerance')
        require(type(count) is int and count >= 1, 'Invalid decline window')
        # Do not skip incomplete evaluations when identifying a continuous decline window.
        timeline = sorted(epochs, key=lambda e: e['epoch'])
        for i in range(1, len(timeline) - count):
            previous, candidate = timeline[i-1], timeline[i]
            after = timeline[i+1:i+1+count]
            if (previous['complete'] and candidate['complete'] and
                    all(e['complete'] for e in after) and
                    candidate['score'] > previous['score'] and
                    all(e['score'] < candidate['score'] for e in after) and
                    ordered[0]['score'] - candidate['score'] <= tolerance):
                peaks.append(candidate)
    selected = min(peaks, key=lambda e: (-e['score'], -e['p10'], e['epoch'])) if peaks else (ordered[0] if ordered else None)
    return {'policy': policy, 'epoch': selected['epoch'] if selected else None,
            'highest_mean_epoch': ordered[0]['epoch'] if ordered else None,
            'eligible_peaks': [e['epoch'] for e in peaks],
            'reason': 'near_best_internal_peak' if peaks else 'highest_complete_mean',
            'ranking': [e['epoch'] for e in ordered]}
