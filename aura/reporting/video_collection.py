"""Publish a scene's selected runs as one read-only, refreshable video collection."""
from collections import Counter
from html import escape
from pathlib import Path
import re

from ..core import read, require, verify, write, write_text, identifier
from . import case_browser, hub
from .comparison import render_conditions, render_pair, render_review, render_image_comparison

SCHEMA = 'worldharness-video-collection-v1'


def publish(manifest, *, root=None, entry_id=None, title=None, stage=None, round_id=None, route=None, round_number=None):
    """Read current run results for a fixed selection; never dispatch or change a run."""
    manifest = Path(manifest).resolve(strict=True)
    config = read(manifest)
    require(config.get('schema') == SCHEMA, 'Unsupported video collection schema')
    scene_id = config['scene_id']
    entry_id = entry_id or config['id']
    identifier(scene_id); identifier(entry_id)
    stage = stage or config.get('stage', 'video-batch')
    require(stage in ('video-trial', 'video-batch'), 'A collection needs a video stage')
    root = Path(root or hub.report_root()).resolve()
    items = config['cases']
    batch_number = re.fullmatch(r'batch(\d+)', entry_id) if stage == 'video-batch' else None
    title = title or (hub.STAGES[stage][0] + (f' {batch_number[1]}' if batch_number else '') + f' · {len(items)}')
    require(isinstance(items, list), 'A video collection needs a case list')
    require(len({item['id'] for item in items}) == len(items), 'Duplicate collection case ID')
    selections = [(str((manifest.parent / item['run']).resolve()), item['case_id']) for item in items]
    require(len(set(selections)) == len(items), 'The same run case cannot count twice')
    cards, counts, generated = [], Counter(), 0
    reference = None
    url = lambda path: hub.media_url(path, root)
    previous_run = None
    for item, (run_path, cid) in zip(items, selections):
        run = Path(run_path)
        # Adjacent cases from the same run share one snapshot, even for large batches.
        if run != previous_run:
            require(read(run / 'run.json')['scene']['scene_id'] == scene_id, 'Collection run belongs to another scene')
            run_state = read(run / 'state.json')
            previous_run = run
        state = run_state['cases'][cid]
        status = state['status']
        objection = item.get('objection') or {}
        display_status = 'WITHHELD' if objection.get('blocks_acceptance') else status
        counts[display_status] += 1
        handoff = state.get('proxy_handoff')
        case = read(verify(handoff, run)).get('intent', {}) if handoff else {}
        label = escape(str(item['id']))
        card = f'<article class="case-card" id="{label}" {case_browser.attributes(case, status=display_status, slot=item.get("slot"))}>'
        card += f'<h2>{label} · {escape(case.get("title", str(item["id"])))}</h2>'
        card += f'<p class="tags">{escape(item.get("origin", ""))} · {escape(status)}</p>'
        attempts = state.get('attempts', [])
        outputs = [a for a in attempts if a.get('output')]
        if outputs:
            generated += 1
        latest = outputs[-1] if outputs else attempts[-1] if attempts else None
        def input_url(path):
            source = Path(path)
            return url(source if source.is_absolute() else run / source)
        def review(attempt, fps=24):
            if not attempt.get('review'):
                return '<p class="muted">Awaiting independent review.</p>'
            outcome_path = run / 'reviews' / attempt['review'] / 'outcome.json'
            outcome = read(outcome_path) if outcome_path.is_file() else {}
            if not outcome.get('result'):
                return '<p class="muted">No valid review verdict yet.</p>'
            return render_review(read(verify(outcome['result'], run)), fps=fps)
        blocks = []
        for number, attempt in enumerate(attempts, 1):
            request_path = verify(attempt['request'], run) if attempt.get('request') else None
            request = read(request_path) if request_path else {}
            block = f'<section class="attempt"><h3>Attempt {number} · {escape(attempt.get("status", ""))}</h3>'
            if attempt.get('output'):
                video = verify(attempt['output'], run)
                proxy = Path(request['proxy'])
                proxy = proxy if proxy.is_absolute() else run / proxy
                # A provider can generate a shorter clock and return a retimed output.
                # Compare that output against the original frozen target clock.
                if request.get('frames') != request.get('target_frames', request.get('frames')):
                    proxy = verify(state['bindings']['proxy'], run)
                require(proxy.is_file(), 'Actual requested proxy is missing')
                block += render_pair(url(proxy), url(video))
                if attempt.get('real_model') is not True:
                    block += '<p class="notice">Test or unverified output. Excluded from model training.</p>'
            else:
                block += '<p>No video yet.</p>'
            if request_path:
                if reference is None and request.get('images'):
                    source = Path(request['images'][0])
                    reference = source if source.is_absolute() else run / source
                block += render_conditions(request, input_url, url(request_path))
            block += review(attempt, request.get('fps', 24)) + '</section>'
            if attempt is latest:
                blocks.insert(0, block)
            else:
                blocks.append('<details><summary>Other attempt · Video, inputs and review</summary>' + block + '</details>')
        card += ''.join(blocks) if blocks else '<p>No video yet.</p>'
        if outputs and latest is not attempts[-1]:
            card += '<p>Showing the latest available output. Later attempts have yet to produce a video.</p>'
        if objection:
            card += '<aside class="notice"><strong>Quality reassessment · Original review retained</strong><p>' + escape(objection.get('reason', '')) + '</p></aside>'
        if state.get('failure'):
            card += '<p class="notice">Technical failure · ' + escape(state['failure'].get('reason', '')) + '</p>'
        repairs = []
        for attempt in state.get('images', []):
            block = '<h3>' + escape(str(attempt.get('id', 'Reference repair'))) + ' · ' + escape(attempt.get('status', '')) + '</h3>'
            binding = attempt.get('output')
            if binding:
                source = url(verify(binding, run))
                block += f'<a href="{source}"><img loading="lazy" class="repair-image" src="{source}" alt="Repaired reference image"></a>'
                withdrawn = run_state.get('retracted_references', {}).get(binding['sha256'])
                if withdrawn:
                    block += '<p class="notice">Withdrawn from reuse · ' + escape(withdrawn.get('reason', '')) + '</p>'
            block += review(attempt)
            request_path = run / 'calls' / attempt['call_id'] / 'request.json'
            if request_path.is_file():
                block += '<details><summary>Image inputs and full prompt</summary>' + render_conditions(
                    read(request_path), input_url, url(request_path)) + '</details>'
            for crop in attempt.get('crops', []):
                record = read(verify(crop['record'], run))
                source = url(verify(record['image'], run))
                block += '<h4>Crop · ' + escape(crop['id']) + '</h4>'
                token = crop.get('scoped_review')
                assignment = run / 'reviews' / str(token) / 'assignment.json'
                evidence = read(assignment).get('evidence', []) if assignment.is_file() else []
                if len(evidence) > 1:
                    block += render_image_comparison(input_url(evidence[1]['path']), source, frame=attempt.get('frame'))
                else:
                    block += f'<a href="{source}"><img loading="lazy" class="repair-image" src="{source}" alt="Image crop"></a>'
                block += '<p>This review applies only to the crop. The full image keeps its original verdict.</p>' + review({'review': token})
            repairs.append(block)
        if repairs:
            card += '<details><summary>Reference image repairs</summary>' + ''.join(repairs) + '</details>'
        for previous in item.get('previous_runs', []):
            page = Path(previous) / 'report.html'
            if page.is_file():
                card += f'<p><a href="{url(page)}">Videos and reviews before the model switch</a></p>'
        if (run / 'report.html').is_file():
            card += f'<p><a href="{url(run / "report.html")}" target="_blank" rel="noopener">Full revision and production history</a></p>'
        cards.append(card + '</article>')
    pending = config.get('pending', [])
    require(not ({i['id'] for i in items} & {i['id'] for i in pending}), 'Pending case already has a run')
    for item in pending:
        label = escape(str(item['id']))
        cards.append(f'<article class="case-card" id="{label}" '
                     + case_browser.attributes({}, status='WAITING_PROXY')
                     + f'><h2>{label}</h2><p>Awaiting proxy approval before video generation.</p></article>')
    total = len(items) + len(pending)
    if pending:
        counts['WAITING_PROXY'] = len(pending)
    summary = ' / '.join(f'{n} {status}' for status, n in sorted(counts.items()))
    body = f'<h1>{escape(title)}</h1><p class="lede">Videos available · {generated}/{total} · {escape(summary)}</p>'
    if config.get('paused'):
        body += '<p class="notice">Video generation paused until the assigned resources become available.</p>'
    body += '<p>Only PASS results count as approved by review. Sampled reviews cover selected frames. User approval is separate.</p>'
    body += f'<p><a href="{url(manifest)}">Batch contents and sources</a></p>'
    body += case_browser.controls() + '<div class="case-grid">' + ''.join(cards) + '</div>' + case_browser.script()
    body += '<script src="/assets/sync-media.js"></script>'
    body = '<link rel="stylesheet" href="/assets/video-collection.css">' + body
    source = root / '_sources' / scene_id / stage / entry_id / 'index.html'
    write_text(source, hub._page(title, body))
    return hub.register(scene_id, stage, entry_id, source, root=root, title=title,
                        scene_title=config.get('scene_title'), reference=reference, count=total, round_id=round_id, route=route, round_number=round_number,
                        status=f'{generated}/{total} generated · {summary}')


def publish_session(session, *, root=None, scene_id=None, stage='video-trial', entry_id=None, title=None):
    """Use the same collection renderer for automatic and explicit session reports."""
    root = Path(root or hub.report_root()).resolve()
    groups = {}
    for key, member in session.store.snapshot().get('runs', {}).items():
        run = Path(member['path'])
        sid = read(run / 'run.json')['scene']['scene_id']
        if scene_id and sid != scene_id:
            continue
        groups.setdefault(sid, []).append({'id': key, 'run': str(run.resolve()),
                                           'case_id': member['case_id']})
    pages = []
    for sid, cases in groups.items():
        eid = entry_id or session.config['id']
        manifest = root / 'collections' / sid / (stage + '-' + eid + '.json')
        write(manifest, {'schema': SCHEMA, 'scene_id': sid, 'id': eid, 'stage': stage, 'cases': cases})
        pages.append(publish(manifest, root=root, title=title, stage=stage))
    return pages
