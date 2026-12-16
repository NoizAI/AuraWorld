"""Serve the presentation hub and explicitly supplied read-only state callbacks."""
from functools import partial
from http.server import ThreadingHTTPServer
import io
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .serve import ReportHandler


def presentation_asset(url):
    """Serve shared navigation from the current package, independent of report publishers."""
    from .hub import ASSETS
    path = urlsplit(url).path
    names = {'/': 'index.html', '/index.html': 'index.html',
             '/assets/hub.js': 'hub.js', '/assets/hub.css': 'hub.css',
             '/assets/sync-media.js': 'sync-media.js', '/assets/video-collection.css': 'video-collection.css'}
    if Path(path).name in ('training.js', 'training.css'):
        return Path(__file__).with_name('training_assets') / Path(path).name
    return ASSETS / names[path] if path in names else None


def presentation_document(url, directory):
    """Rebuild only directory views from the latest catalog, never the result pages."""
    from ..core import read
    from .hub import entry_title, overview_pages
    path = urlsplit(url).path.lstrip('/')
    parts = path.split('/')
    catalog = Path(directory) / 'catalog.json'
    if not catalog.is_file():
        return None
    if path != 'catalog.json' and not path.endswith('.html'):
        return None
    value = read(catalog)
    if path == 'catalog.json':
        for scene in value['scenes'].values():
            scene.pop('source', None)
            for row in scene['entries'].values():
                row.pop('source', None)
                row['title'] = entry_title(row)
        return json.dumps(value, ensure_ascii=False)
    if path == 'scenes.html' or (len(parts) == 3 and parts[0] == 'scenes' and parts[2] == 'index.html'):
        return overview_pages(value).get(path)
    # Explicitly registered training views use the shared template even while a
    # frozen evaluator refreshes its own report. Result data stays at its source.
    for scene in value['scenes'].values():
        for row in scene['entries'].values():
            if row.get('page') == path and row.get('artifact_type') == 'training':
                return _training_document(Path(row['source']['path']), directory)
    return None


def _training_document(source, directory):
    from html import escape
    from .hub import training_base
    base = training_base(source, Path(directory).resolve())
    text = (Path(__file__).with_name('training_assets') / 'index.html').read_text()
    return text.replace('<head>', '<head><base href="' + escape(base, quote=True) + '">', 1)


def _linked_document(link, directory):
    """Resolve assets when a subreport is opened, once per page instead of once per card."""
    from .hub import _linked_assets
    source = link.resolve(strict=True)
    if source.name == 'index.html' and source.with_name('training.js').is_file():
        return _training_document(source, directory)
    return _linked_assets(source.read_text(), source, Path(directory).resolve(), None)


def _report_json(path):
    """Return report fields without publishing local run paths or worker metadata."""
    from ..core import read
    from .video_collection import SCHEMA as collection_schema

    def fields(record, *names):
        return {k: record[k] for k in names if k in record}

    value = read(path)
    if not isinstance(value, dict):
        return None
    if value.get('schema') == collection_schema:
        summary = fields(value, 'id', 'scene_id', 'stage', 'paused')
        for key in ('cases', 'pending'):
            summary[key] = [fields(row, 'id', 'case_id', 'origin') for row in value.get(key, [])]
    elif value.get('schema') in ('worldharness-video-request-v1', 'worldharness-image-request-v1'):
        summary = fields(value, 'call_id', 'case_id', 'stage', 'attempt', 'round', 'strategy', 'purpose',
                         'prompt', 'input_policy', 'input_mode', 'input_roles', 'size', 'frames', 'target_frames',
                         'fps', 'frame', 'time', 'seed', 'prompt_sha256')
    elif path.name == 'progress.json' and 'evaluation_namespace' in value:
        summary = value
        summary.pop('live', None)
        if summary.get('initial_model'):
            summary['initial_model'] = fields(summary['initial_model'], 'kind', 'epoch', 'sha256',
                                              'source_epoch', 'source_round')
        for epoch in summary['epochs']:
            epoch.pop('checkpoint', None)
            epoch.pop('case_scores', None)  # The display already receives per-case scores in tasks.
        for task in summary.get('tasks', []):
            if isinstance(task.get('complexity_target'), dict):
                task['complexity_target'].pop('context', None)
    else:
        return None
    return json.dumps(summary, ensure_ascii=False)


def handler(directory, *, state_handlers=None):
    callbacks = state_handlers or {}

    class Handler(ReportHandler):
        def translate_path(self, path):
            asset = presentation_asset(path)
            # Empty/custom report roots still serve their own landing page.
            if urlsplit(path).path in ('/', '/index.html') and not (Path(directory) / 'catalog.json').is_file():
                asset = None
            if asset:
                return str(asset)
            target = Path(super().translate_path(path))
            if target == Path(self.directory) / 'catalog.json':
                # Only the public projection in presentation_document may serve the catalog.
                return str(Path(self.directory) / '.unpublished')
            # Live training publishes content-addressed clips after registration.
            if target.parent.name == 'media' and re.fullmatch(r'[0-9a-f]{64}\.(mp4|png|jpe?g|webp)', target.name):
                progress = target.parent.parent / 'progress.json'
                if progress.is_symlink():
                    clip = progress.resolve().parent / 'media' / target.name
                    if not clip.is_symlink() and not clip.parent.is_symlink():
                        return str(clip)
            return str(target)

        def send_head(self):
            parsed = urlsplit(self.path)
            document = None
            target = Path(self.translate_path(self.path))
            if target.suffix == '.html' and target.is_symlink() and target.is_file():
                document = _linked_document(target, directory)
            elif target.suffix == '.json' and target.is_file() and (Path(directory) / 'catalog.json').is_file():
                document = _report_json(target)
            if document is None:
                document = presentation_document(self.path, directory)
            if document is not None:
                data = document.encode()
                self._remaining = None
                self.send_response(200)
                mime = 'application/json' if target.suffix == '.json' or parsed.path == '/catalog.json' else 'text/html'
                self.send_header('Content-Type', mime + '; charset=utf-8')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                return io.BytesIO(data)
            if parsed.path.startswith('/scene-state/'):
                key = unquote(parsed.path.removeprefix('/scene-state/'))
                try:
                    callback = callbacks(key) if callable(callbacks) else callbacks.get(key)
                except (ValueError, KeyError, TypeError) as error:
                    self.send_error(409, str(error)); return None
                if callback is None:
                    self.send_error(404, 'No state service for this scene'); return None
                try:
                    query = parse_qs(parsed.query)
                    value = callback(query.get('session', [''])[0], float(query.get('time', ['0'])[0]))
                    data = json.dumps(value, separators=(',', ':')).encode()
                except (ValueError, KeyError, TypeError) as error:
                    self.send_error(400, str(error)); return None
                self._remaining = None
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                return io.BytesIO(data)
            return super().send_head()

        def end_headers(self):
            self.send_header('Cache-Control', 'no-store')
            super().end_headers()

    return partial(Handler, directory=str(Path(directory).resolve()))


def server(directory, *, host='127.0.0.1', port=18760, state_handlers=None):
    return ThreadingHTTPServer((host, int(port)), handler(directory, state_handlers=state_handlers))
