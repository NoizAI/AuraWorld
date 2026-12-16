"""One scene-organized presentation hub over existing outputs; never advances production."""
from html import escape, unescape
from html.parser import HTMLParser
import hashlib
import os
from pathlib import Path
import re
from urllib.parse import quote, unquote, urlsplit

from ..core import artifact, file_lock, identifier, now, read, require, write, write_text
from ..core.paths import data_root, scenes_root

STAGES = {
    'preview': ('Scene preview', 'preview'),
    'proxy-trial': ('Proxy pilot', 'proxy/trials'),
    'proxy-batch': ('Proxy batch', 'proxy/batches'),
    'video-trial': ('Video pilot', 'video/trials'),
    'video-batch': ('Video batch', 'video/batches'),
    'training': ('Training and test results', 'training'),
    'proxy-test': ('Test proxies', 'proxy/testsets'),
    'testsets': ('Test proxies', 'testsets'),
    'production': ('Production log', 'production'),
    'diagnostics': ('Diagnostics', 'diagnostics'),
    'evaluation': ('Evaluation by epoch', 'evaluation'),
}
NAVIGATION = [
    ('Scene assets', ('preview',)),
    ('Proxy', ('proxy-trial', 'proxy-batch', 'proxy-test', 'testsets')),
    ('Video', ('video-trial', 'video-batch')),
    ('Training and evaluation', ('training', 'evaluation')),
    ('Production and diagnostics', ('production', 'diagnostics')),
]
ASSETS = Path(__file__).with_name('site_assets')


def case_count(count, target=None):
    amount = f'{count}/{target}' if target is not None and count != target else str(count)
    return amount + (' case' if (target if target is not None else count) == 1 else ' cases')


def entry_title(row):
    """Display declared product metadata; identifiers are never classification rules."""
    number = row.get('round_number')
    prefix = f'Round {number} · ' if number is not None else ''
    if row.get('artifact_type') == 'proxy' and row.get('purpose') == 'test':
        label = row.get('label') or (prefix + ('Hard test set' if row.get('difficulty') == 'hard' else 'Test set'))
        count, target = row.get('count'), row.get('target_count')
        if count is not None:
            return label + ' · ' + case_count(count, target)
        return label
    if row.get('artifact_type') == 'training' and number is not None:
        return prefix + 'Training and evaluation'
    stage = row.get('stage', '')
    if row.get('round_id') and row.get('artifact_type') in ('proxy', 'video'):
        label = (prefix or row['round_id'] + ' · ') + row['artifact_type'].title()
        if row.get('route'):
            label += ' route ' + row['route']
    elif stage in STAGES and stage.endswith('-batch') and row.get('ordinal'):
        label = f'{STAGES[stage][0]} {row["ordinal"]}'
    elif stage in STAGES and stage.endswith('-trial'):
        label = STAGES[stage][0]
    else:
        return row['title']
    return label + (' · ' + case_count(row['count']) if row.get('count') is not None else '')


def visible_entries(scene):
    members = {key for row in scene['entries'].values() for key in row.get('members', [])}
    return [row for key, row in scene['entries'].items()
            if key not in members and not row.get('archived') and not row.get('grouped_by')]


def experiment_round(root, seen=None):
    """Read model ancestry, rather than parsing experiment directory names."""
    root = Path(root).resolve()
    seen = set(seen or ())
    require(root not in seen, 'Cyclic experiment ancestry')
    seen.add(root)
    config = read(root / 'experiment.json')['config']
    if config.get('round_number') is not None:
        return config['round_number']
    initial = config.get('initial_lora')
    if not initial:
        return 1
    parent = Path(initial['path']).parent.parent
    if (parent / 'experiment.json').is_file():
        number = experiment_round(parent, seen)
        return number + 1 if number is not None else None
    return None


def production_round(root):
    path = Path(root) / 'continuation.json'
    if not path.is_file():
        return None
    config = read(path)
    if config.get('round_number') is not None:
        return config['round_number']
    if config.get('source_round'):
        return production_round(Path(config['source_round']['path']).parent)
    if config.get('parent_experiment'):
        number = experiment_round(Path(config['parent_experiment']['path']).parent)
        return number + 1 if number is not None else None
    return None


def report_root():
    override = os.environ.get('WORLDHARNESS_REPORT')
    if override:
        return Path(override).resolve()
    return (data_root() / 'report').resolve()

def automatic_root(source_root):
    """Auto-publish managed workflows; custom data roots keep their reports isolated."""
    if os.environ.get('WORLDHARNESS_REPORT') or Path(source_root).resolve().is_relative_to(data_root()):
        return report_root()
    return None


def _catalog(root):
    path = root / 'catalog.json'
    return read(path) if path.is_file() else {'schema': 'worldharness-report-hub-v1', 'scenes': {}}


def media_url(path, root, *, asset_root=None):
    """Publish a single file and keep its relative URL without exposing sibling files."""
    path = Path(path).resolve(strict=True)
    require(path.is_file(), 'Report assets must be files')
    if path.is_relative_to(root):
        return '/' + quote(path.relative_to(root).as_posix(), safe='/')
    roots = [Path(asset_root).resolve()] if asset_root else [data_root().resolve(), scenes_root().resolve()]
    base = next((p for p in roots if path.is_relative_to(p)), path.parent)
    key = hashlib.sha256(str(base).encode()).hexdigest()[:20]
    target = root / 'media' / ('files-' + key) / path.relative_to(base)
    require(target.parent.resolve().is_relative_to(root), 'Invalid report media directory')
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.symlink_to(path)
    except FileExistsError:
        require(target.resolve() == path, 'Report media link changed')
    return '/' + quote(target.relative_to(root).as_posix(), safe='/')


def training_base(source, root):
    """Publish the live progress files for the main and supplementary evaluation views."""
    experiment = source.parent.parent
    registry = source.with_name('evaluations.json')
    pages = [source]
    if registry.is_file():
        media_url(registry, root, asset_root=experiment)
        pages.extend(source.parent / row['source'] for row in read(registry)['views'].values())
    for page in pages:
        progress = page.with_name('progress.json').resolve()
        if progress.is_relative_to(experiment) and progress.is_file():
            media_url(progress, root, asset_root=experiment)
    return media_url(source, root, asset_root=experiment).rsplit('/', 1)[0] + '/'


def _linked_assets(text, source, root, asset_root):
    """Resolve each HTML asset against its source, including links outside that tree."""
    offsets = [0]
    for line in text.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    replacements = []
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            raw = self.get_starttag_text()
            def replace(match):
                url = unescape(match[3])
                parsed = urlsplit(url)
                if not parsed.path or parsed.scheme or parsed.netloc or url.startswith('/'):
                    return match[0]
                path = (source.parent / unquote(parsed.path)).resolve()
                if not path.is_file():
                    return match[0]
                value = media_url(path, root, asset_root=asset_root)
                value += ('?' + parsed.query if parsed.query else '') + ('#' + parsed.fragment if parsed.fragment else '')
                return match[1] + match[2] + escape(value, quote=True) + match[2]
            linked = re.sub(r'''(\b(?:href|src|poster)\s*=\s*)(["'])(.*?)\2''', replace, raw, flags=re.I | re.S)
            if linked != raw:
                line, col = self.getpos()
                start = offsets[line - 1] + col
                replacements.append((start, start + len(raw), linked))
    parser = Links(convert_charrefs=False)
    parser.feed(text)
    for start, end, linked in reversed(replacements):
        text = text[:start] + linked + text[end:]
    return text


def _page(title, body):
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(title)}</title><link rel="stylesheet" href="/assets/hub.css">'
            '</head><body class="content"><main>' + body + '</main></body></html>')


def _render(root, catalog):
    for name in ('index.html', 'hub.css', 'hub.js', 'sync-media.js', 'video-collection.css'):
        target = root / ('index.html' if name == 'index.html' else 'assets/' + name)
        text = (ASSETS / name).read_text()
        if not target.exists() or target.read_text() != text:
            write_text(target, text)
    for path, text in overview_pages(catalog).items():
        write_text(root / path, text)


def overview_pages(catalog):
    """Render current navigation views without changing any report or production record."""
    pages = {}
    covers = []
    for sid, scene in sorted(catalog['scenes'].items()):
        if scene.get('superseded_by') in catalog['scenes']:
            continue
        title = escape(scene['title'])
        cover = (f'<img src="{escape(scene["reference"], quote=True)}" alt="{title} GT" loading="lazy">'
                 if scene.get('reference') else '<div class="empty-cover">No reference image</div>')
        overview = 'scenes/' + sid + '/index.html'
        covers.append(f'<article class="scene-row"><a href="/{overview}">{cover}</a>'
                      f'<div><h2><a href="/{overview}">{title}</a></h2>'
                      '<p>Reference image, scene preview and results</p></div></article>')
        parts = ['<div class="scene-hero">',
                 f'<figure class="reference">{cover}<figcaption>Reference image</figcaption></figure>',
                 f'<div><h1>{title}</h1><p class="lede">View scene assets, batch results and training metrics.</p></div></div>',
                 '<div class="stage-grid">']
        entries = visible_entries(scene)
        for label, stages in NAVIGATION:
            rows = [r for r in entries if r['stage'] in stages]
            if not rows:
                continue
            rows.sort(key=lambda r: (stages.index(r['stage']), r.get('round_number', float('inf')),
                                    tuple((1, int(s)) if s.isdigit() else (0, s) for s in re.split(r'(\d+)', r['id']))))
            parts.append(f'<section class="stage"><h2>{label}</h2>')
            for row in rows:
                parts.append(f'<p><a href="/{escape(row["page"], quote=True)}">{escape(entry_title(row))}</a>'
                             f' <span class="muted">{escape(row.get("status", ""))}</span></p>')
            parts.append('</section>')
        parts.append('</div>')
        pages[overview] = _page(scene['title'], ''.join(parts))
    body = '<h1>All scenes</h1><p class="lede">Select a scene to explore its reference image, preview and production results.</p>'
    body += ('<div class="scene-gallery">' + ''.join(covers) + '</div>') if covers else '<p>No scenes yet. Preview a scene or publish a report to add it here.</p>'
    pages['scenes.html'] = _page('All scenes', body)
    return pages


def build(root=None):
    root = Path(root or report_root()).resolve()
    with file_lock(root / '.publish.lock'):
        value = _catalog(root)
        _render(root, value)
        if not (root / 'catalog.json').exists():
            write(root / 'catalog.json', value)
    return root / 'index.html'


def register(scene_id, stage, entry_id, source, *, title=None, scene_title=None,
             reference=None, status='', root=None, asset_root=None, scene_source=None, scene_binding=None,
             scene_revision=None,
             superseded_by=None, series=None, count=None, ordinal=None,
             round_id=None, route=None, members=(), artifact_type=None, purpose=None,
             round_number=None, testset_id=None, experiment_id=None, target_count=None, difficulty=None):
    """Publish an HTML view and link its original assets. No gates or records are modified."""
    identifier(scene_id); identifier(entry_id)
    if superseded_by:
        identifier(superseded_by)
        require(superseded_by != scene_id, 'A scene cannot supersede itself')
    require(stage in STAGES, 'Unknown presentation stage')
    source = Path(source).resolve(strict=True)
    require(source.is_file() and source.suffix.lower() == '.html', 'Presentation source must be an HTML file')
    root = Path(root or report_root()).resolve()
    relative = f'scenes/{scene_id}/{STAGES[stage][1]}/{entry_id}/index.html'
    target = root / relative
    with file_lock(root / '.publish.lock'):
        value = _catalog(root)
        scene = value['scenes'].setdefault(scene_id, {'id': scene_id, 'title': scene_title or scene_id, 'entries': {}})
        old_metadata = {k: v for k, v in scene.items() if k != 'entries'}
        if superseded_by is not None:
            scene['superseded_by'] = superseded_by
        if scene_title:
            scene['title'] = str(scene_title)
        if reference and (stage == 'preview' or not scene.get('reference')):
            scene['reference'] = media_url(reference, root, asset_root=asset_root)
        if scene_source:
            scene['source'] = str(Path(scene_source).resolve(strict=True))
            scene['source_digest'] = scene_binding
            scene['source_revision'] = scene_revision or scene_id
        if source != target:
            if stage in ('training', 'diagnostics'):
                base = training_base(source, root)
            else:
                base = media_url(source, root, asset_root=asset_root).rsplit('/', 1)[0] + '/'
            text = _linked_assets(source.read_text(), source, root, asset_root)
            if stage == 'preview':
                text = text.replace("fetch('/npc-chunk?", "fetch('/scene-state/" + scene_id + "?")
            require(not re.search(r'<base\b', text, re.I), 'Publish the original report, not an already published copy')
            base_tag = '<base href="' + escape(base, quote=True) + '">'
            if re.search(r'<head\b[^>]*>', text, re.I):
                text = re.sub(r'(<head\b[^>]*>)', lambda m: m[0] + base_tag, text, count=1, flags=re.I)
            else:
                text = re.sub(r'(?i)(<!doctype[^>]*>)', lambda m: m[0] + base_tag, text, count=1) if '<!doctype' in text.lower() else base_tag + text
            write_text(target, text)
        key = stage + '/' + entry_id
        previous = scene['entries'].get(key, {})
        if round_id is not None:
            identifier(round_id)
            require(route in (None, 'A', 'B'), 'Unknown production route')
        if stage.endswith('-batch') and round_id is None:
            related = set(members) | set(previous.get('members', [])) | {key}
            ordinals = [r['ordinal'] for k, r in scene['entries'].items()
                        if r['stage'] == stage and r.get('ordinal') and
                        (k in related or key in r.get('members', []))]
            ordinal = ordinal or (min(ordinals) if ordinals else None) or (1 + max(
                (r.get('ordinal', 0) for r in scene['entries'].values() if r['stage'] == stage), default=0))
        elif series == 'scene-assets':
            title = 'Interactive preview and reference'
        count = count if count is not None else previous.get('count')
        row = {'id': entry_id, 'stage': stage, 'title': title or entry_id, 'page': relative,
               'status': str(status), 'source': artifact(source)}
        if round_id is not None:
            row.update(round_id=round_id, route=route)
        if previous.get('grouped_by'):
            row['grouped_by'] = previous['grouped_by']
        members = sorted(set(previous.get('members', [])) | set(members))
        for member in members:
            require(member != key, 'A collection cannot contain itself')
            if member in scene['entries']:
                scene['entries'][member]['grouped_by'] = key
        if members:
            row['members'] = members
        for owner_key, owner in scene['entries'].items():
            if key in owner.get('members', []):
                row['grouped_by'] = owner_key
        defaults = {'proxy-test': ('proxy', 'test'), 'testsets': ('proxy', 'test'),
                    'training': ('training', 'train'), 'evaluation': ('evaluation', 'test'),
                    'production': ('process', 'production'), 'diagnostics': ('process', 'diagnostic')}
        kind, use = defaults.get(stage, (stage.split('-')[0], 'train'))
        for field, metadata_value in dict(artifact_type=artifact_type or kind, purpose=purpose or use,
                round_number=round_number, testset_id=testset_id, experiment_id=experiment_id,
                target_count=target_count, difficulty=difficulty).items():
            if metadata_value is not None:
                row[field] = metadata_value
            elif field in previous:
                row[field] = previous[field]
        if title and stage == 'proxy-test':
            row['label'] = title
        if count is not None:
            row['count'] = count
        if ordinal is not None:
            row['ordinal'] = ordinal
        if series:
            row['series'] = str(series)
        row['title'] = entry_title(row)
        if (not members and {k: v for k, v in previous.items() if k != 'updated_at'} == row
                and old_metadata == {k: v for k, v in scene.items() if k != 'entries'}):
            return target
        row['updated_at'] = now()
        scene['entries'][key] = row
        if series:
            for old_key, old_row in scene['entries'].items():
                if old_key != key and old_row.get('series') == series:
                    old_row['archived'] = True
        _render(root, value)
        write(root / 'catalog.json', value)
    return target
