"""Read-only route collections: requests are the counting unit, cohorts are provenance."""
from collections import defaultdict
from html import escape
from pathlib import Path

from ..core import read, verify, write, write_text
from . import case_browser, hub, video_collection


def _proxy_card(batch, state, cid, destination):
    row = state['cases'][cid]
    plan = row.get('plan') or {}
    url = lambda path: hub.media_url(path, destination)
    text = f'<p class="tags">{escape(batch.name)} · {escape(cid)} · {escape(row["status"])}</p>'
    text += f'<h3>{escape(plan.get("title", "Awaiting plan"))}</h3><p>{escape(plan.get("story", ""))}</p>'
    if row.get('folder'):
        video = batch / row['folder'] / 'render/cases' / cid / 'proxy.mp4'
        if video.is_file():
            poster = video.with_name('proxy-0000.png')
            cover = f' poster="{url(poster)}"' if poster.is_file() else ''
            text += f'<video src="{url(video)}"{cover} controls muted playsinline loop preload="none"></video>'
    text += '<div class="condition-images">'
    for subject in plan.get('subjects', []):
        reference = state.get('subjects', {}).get(cid + '/' + subject['id'])
        if reference:
            path = Path(reference['folder']) / 'reference.png'
            if path.is_file():
                text += (f'<figure><img loading="lazy" width="160" src="{url(path)}" '
                         f'alt="{escape(subject["id"], quote=True)} subject reference">'
                         f'<figcaption>{escape(subject["id"])}</figcaption></figure>')
    text += '</div>'
    if row.get('problems'):
        text += '<ul>' + ''.join(f'<li>{escape(str(p))}</li>' for p in row['problems']) + '</ul>'
    if (batch / 'review.html').is_file():
        text += f'<p><a href="{url(batch / "review.html")}">Source batch and full plan</a></p>'
    return text


def publish(root, status, *, destination=None):
    """Refresh applicable route views from requests, case states and actual run outputs."""
    root = Path(root)
    inputs_only = status.get('purpose') == 'supplementary_test_inputs' or status.get('test_timing') == 'post_training_supplement'
    destination = Path(destination or hub.report_root()).resolve()
    number = status.get('round_number') or hub.production_round(root)
    if inputs_only:
        from . import testsets
        return {'testset': testsets.publish_round(root, status, destination=destination)}
    histories = defaultdict(list)
    members = defaultdict(list)
    requests = {}
    splits = {}
    for path in sorted((root / 'proxy-requests').glob('*.json')):
        request = read(path)
        requests[path.stem] = request['route']
        splits[path.stem] = request.get('split', 'train')
    for path in sorted((root / 'proxy-production/cohorts').glob('*.json')):
        cohort = read(path)
        batch = verify(cohort['batch']).parent
        state = read(batch / 'state.json')
        members[cohort['route']].append('proxy-batch/' + batch.name)
        for cid, request_id in cohort['assignments'].items():
            requests[request_id] = cohort['route']
            # Cohorts allocate IDs before Planner materializes case rows.
            if cid in state['cases']:
                histories[request_id].append((batch, state, cid))
    for request_id, entry in status.get('proxies', {}).items():
        requests[request_id] = entry['route']
    pages = {}
    for route in ('A', 'B'):
        selected = sorted(k for k, value in requests.items() if value == route and splits.get(k, 'train') != 'test')
        cards, videos, pending = [], [], []
        for request_id in selected:
            entry = status.get('proxies', {}).get(request_id)
            attempts = histories[request_id]
            current = next((a for a in attempts if entry and a[2] == entry['case_id']),
                           attempts[-1] if attempts else None)
            row = current[1]['cases'][current[2]] if current else {}
            state = 'ADMITTED' if entry else row.get('status', 'WAITING_PLAN')
            card = (f'<article class="case-card" id="{escape(request_id, quote=True)}" '
                    + case_browser.attributes(row.get('plan') or {}, status=state, slot=row.get('slot'))
                    + f'><h2>{escape(request_id)} · {escape(state)}</h2>')
            card += _proxy_card(*current, destination) if current else '<p>Awaiting scheduling and planning.</p>'
            history = [a for a in attempts if a is not current]
            if history:
                card += f'<details><summary>Previous attempts · {len(history)} (excluded from totals)</summary>'
                card += ''.join(_proxy_card(*a, destination) for a in history) + '</details>'
            cards.append(card + '</article>')
            if entry and entry.get('split') != 'test':
                videos.append({'id': request_id, 'run': entry['fallback'] or entry['run'],
                               'case_id': entry['case_id'], 'origin': entry['case_id'],
                               'previous_runs': [entry['run']] if entry['fallback'] else []})
            elif not entry and splits.get(request_id, 'train') != 'test':
                pending.append({'id': request_id})
        counts = {**status['routes'][route], 'target': status['routes'][route]['target'] - status['routes'][route].get('test_target', 0), 'proxy': sum(k in status.get('proxies', {}) for k in selected)}
        title = f'{status["id"]} · Proxy route {route}'
        body = (f'<h1>{escape(title)}</h1><p class="lede">Accepted proxies · {counts["proxy"]}/{counts["target"]}'
                f' · Planned requests {len(selected)}</p><p>Each request counts once. Its history includes failures and retries. '
                'ADMITTED means the proxy passed automated checks and deduplication. Video review is separate.</p>')
        body += case_browser.controls() + '<div class="case-grid">' + ''.join(cards) + '</div>' + case_browser.script()
        body = '<link rel="stylesheet" href="/assets/video-collection.css">' + body
        source = root / 'report' / f'proxy-{route.lower()}.html'
        write_text(source, hub._page(title, body))
        entry_id = status['id'] + '-' + route.lower()
        pages['proxy-' + route] = hub.register(status['scene_id'], 'proxy-batch', entry_id, source,
            root=destination, round_id=status['id'], round_number=number, route=route, members=members[route],
            count=counts['proxy'], status=f'{counts["proxy"]}/{counts["target"]} accepted')
        manifest = root / 'report' / f'video-{route.lower()}.json'
        write(manifest, {'schema': video_collection.SCHEMA, 'scene_id': status['scene_id'],
            'id': entry_id, 'cases': videos, 'pending': pending, 'paused': status.get('video_paused', False)})
        pages['video-' + route] = video_collection.publish(manifest, root=destination,
            title=status['id'] + f' · Video route {route}', round_id=status['id'], route=route, round_number=number)
    if 'test' in splits.values():
        from . import testsets
        pages['testset'] = testsets.publish_round(root, status, destination=destination)
    return pages
