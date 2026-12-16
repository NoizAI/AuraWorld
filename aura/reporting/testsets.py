"""Accepted test inputs, grouped by test set and stable request position."""
from collections import Counter
from html import escape
import json
from pathlib import Path

from ..core import read, sealed, verify, write, write_text
from . import hub


def _publish(value, rows, out, *, destination, title=None, round_number=None, members=(), frozen=False):
    counts = Counter(row.get('groups', {}).get('route', '') for row in rows)
    count, target = len(rows), value.get('target_count', len(rows))
    metadata = dict(id=value['id'], stage='proxy-test', title=title or 'Test set',
                    artifact_type='proxy', purpose='test', count=count, target_count=target,
                    round_number=round_number, difficulty=value.get('difficulty'))
    if title:
        metadata['label'] = title
    heading = hub.entry_title(metadata)
    groups = []
    for route in ('A', 'B', ''):
        selected = [r for r in rows if r.get('groups', {}).get('route', '') == route]
        if not selected and route not in value.get('targets', {}):
            continue
        cards = []
        for row in selected:
            case = read(verify(row['case']))
            url = hub.media_url(verify(row['proxy']), destination)
            details = {k: row[k] for k in ('difficulty', 'groups', 'parent', 'variant', 'complexity_target', 'camera_metrics') if k in row}
            if isinstance(details.get('complexity_target'), dict):
                # The planning context contains local evidence paths, not test criteria.
                details['complexity_target'] = {k: v for k, v in details['complexity_target'].items() if k != 'context'}
            images = ''.join('<figure><img loading="lazy" width="160" src="' +
                escape(hub.media_url(verify(ref['reference']), destination), quote=True) +
                '"><figcaption>' + escape(ref.get('subject_id', 'Subject reference')) + '</figcaption></figure>'
                for ref in row.get('condition', {}).get('references', []))
            origin = ('<p><a href="' + escape(hub.media_url(row['source_page'], destination), quote=True) +
                      '">Build history</a></p>') if row.get('source_page') and Path(row['source_page']).is_file() else ''
            cards.append('<article class="case-card" data-test-slot="' + escape(row.get('request_id', row['case_id']), quote=True) +
                         '"><h3>' + escape(row['case_id']) + '</h3><p>' + escape(case.get('description', '')) +
                         '</p><video controls muted playsinline preload="none" src="' + escape(url, quote=True) +
                         '"></video><div class="condition-images">' + images + '</div>' + origin +
                         '<details><summary>Test requirements and measurements</summary><pre>' +
                         escape(json.dumps(details, ensure_ascii=False, indent=2)) + '</pre></details></article>')
        label = f'Route {route}' if route else 'Test cases'
        target_route = value.get('targets', {}).get(route, len(selected))
        groups.append(f'<section data-route="{route}"><h2>{label} · {len(selected)}/{target_route}</h2>' +
                      '<div class="case-grid">' + ''.join(cards) + '</div></section>')
    gaps = ''.join('<p>Uncovered capability · ' + escape(row['requested_content']) + ' · Supplemental category · ' +
                   escape(row['content']) + '. This substitute leaves the original capability untested.</p>' for row in value.get('capability_gaps', []))
    body = '<link rel="stylesheet" href="/assets/video-collection.css"><h1>' + escape(heading) + '</h1>'
    body += f'<p>Accepted {count}/{target} inputs. Each slot shows its final accepted proxy.</p>'
    body += '<p>' + ('Test set frozen.' if frozen else 'Test set incomplete or awaiting freeze. Counts include accepted builds only.') + '</p>'
    if value.get('sha256'):
        body += '<details><summary>Test set ID and hash</summary><p>' + escape(value['id']) + ' · ' + value['sha256'] + '</p></details>'
    write_text(out, hub._page(heading, body + gaps + ''.join(groups)))
    write(out.with_name('progress.json'), {'id': value['id'], 'accepted': count, 'target': target,
          'routes': dict(counts), 'frozen': frozen, 'cases': rows})
    return hub.register(value['scene_id'], 'proxy-test', value['id'], out, root=destination,
        title=title, count=count, target_count=target, round_number=round_number,
        testset_id=value['id'], difficulty=value.get('difficulty'), members=members,
        status=f'{count}/{target} accepted' + (' · Frozen' if frozen else ' · Awaiting freeze'))


def publish(manifest, *, title=None, destination=None, round_number=None):
    path = Path(manifest).resolve()
    value = sealed(read(path))
    if value.get('source_round'):
        round_number = round_number or hub.production_round(Path(value['source_round']['path']).parent)
    rows = value['cases']
    value = {**value, 'difficulty': 'hard' if rows and all(r.get('difficulty') == 'hard' for r in rows) else None}
    return _publish(value, rows, path.parent / 'report/index.html',
                    destination=Path(destination or hub.report_root()).resolve(), title=title,
                    round_number=round_number, frozen=True,
                    members=['testsets/' + value['id']])


def publish_round(root, status, *, destination=None):
    """Read admissions, never a candidate's READY flag or its latest construction attempt."""
    root = Path(root)
    requests = {p.stem: read(p) for p in sorted((root / 'proxy-requests').glob('*.json'))}
    wanted = {key: r for key, r in requests.items() if r.get('split') == 'test'}
    targets = Counter(r['route'] for r in wanted.values())
    if not wanted:
        targets = {r: c['target'] for r, c in status['routes'].items()}
    rows, members = [], []
    for path in sorted((root / 'proxy-production/cohorts').glob('*.json')):
        cohort = read(path)
        if wanted and not set(cohort['assignments'].values()).intersection(wanted):
            continue
        batch_id = read(verify(cohort['batch']))['id']
        members.extend(stage + '/' + batch_id for stage in ('training', 'proxy-batch', 'proxy-test', 'production'))
    # A frozen manifest is authoritative; do not reconstruct it from handoffs.
    admissions = {} if status.get('active_testset') else status.get('proxies', {})
    for rid, entry in sorted(admissions.items()):
        if entry.get('split') != 'test' or (wanted and rid not in wanted):
            continue
        path = verify(entry['handoff'])
        handoff = sealed(read(path)); products = handoff['products']
        row = {key: {**products[key], 'path': str(verify(products[key], path.parent))} for key in ('case', 'proxy')}
        case = read(verify(row['case']))
        request = wanted.get(rid, {})
        row.update(case_id=entry['case_id'], request_id=rid, groups={'route': entry['route']}, difficulty=request.get('difficulty', 'hard'),
            parent=request.get('parent'), variant=request.get('variant'),
            camera_metrics=entry.get('camera_metrics'), condition={'references': [
                {'subject_id': sid, 'reference': {**ref['identity'], 'path': str(verify(ref['identity'], path.parent))}}
                for sid, ref in handoff.get('subject_references', {}).items()]})
        row['groups']['content'] = case.get('kind')
        rows.append(row)
    inputs_only = status.get('purpose') == 'supplementary_test_inputs' or status.get('test_timing') == 'post_training_supplement'
    for stage in (('proxy-batch', 'video-batch') if inputs_only else ()):
        members.extend(f'{stage}/{status["id"]}-{route}' for route in ('a', 'b'))
    members.extend(stage + '/' + status['id'] for stage in (('testsets', 'training') if inputs_only else ('testsets',)))
    members.append('testsets/' + status['id'] + '-tests')
    value = {'id': status['id'] + '-tests', 'scene_id': status['scene_id'], 'difficulty': 'hard',
             'target_count': sum(targets.values()), 'targets': targets}
    active = status.get('active_testset')
    if active:
        frozen = sealed(read(verify(active)))
        rows = frozen['cases']; value.update(id=frozen['id'], sha256=frozen['sha256'])
    page = _publish(value, rows, root / 'report/testset/index.html', destination=Path(destination or hub.report_root()).resolve(),
                    round_number=status.get('round_number') or hub.production_round(root), members=members, frozen=bool(active))
    config_path = root / 'continuation.json'
    if config_path.exists():
        config = read(config_path)
        if config.get('source_experiment'):
            from .training_report import pending_testset
            number = hub.production_round(root)
            pending_testset(Path(config['source_experiment']['path']).parent, value['id'],
                            accepted=len(rows), target=value['target_count'], frozen=bool(active),
                            label=(f'Round {number} · ' if number else '') + 'Hard test set · '
                                  + hub.case_count(len(rows), value['target_count']))
    return page
