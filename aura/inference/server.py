"""Loopback-only Studio. A single worker owns the Playwright context and session writer."""
import base64
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
from statistics import median
from threading import Lock
from time import monotonic
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from ..core import identifier, parse_json, require, resolve, verify
from ..proxy.probe import first_person_self_entities
from ..proxy.render import close_page_cache
from ..world.geometry import state_at
from ..world.support import Support
from ..workflows.proxy.route import Walkways
from . import renderer
from .direct import actor_site
from .state import next_person_color, posed_entities

WEB = Path(__file__).parent / 'web'
STATIC = {'/' + p.name: p for p in WEB.iterdir() if p.suffix in ('.js', '.css', '.html')}
STATIC['/'] = WEB / 'index.html'
STATIC['/vendor/three.module.js'] = WEB.parent.parent / 'proxy/page/vendor/three.module.js'


def _standing_person(height, color, site, terrain):
    """Build a local-space preview of the planted rig at the proposed spawn."""
    import numpy as np
    from ..proxy.seating import travel
    case = {}
    origin = site or [0., 0., 0.]
    keys = [dict(t=t, position=origin, yaw=0.) for t in (0., 1.)]
    travel(case, dict(id='preview', height=height, rgba=color, keys=keys), np.array([0., .5, 1.]),
           terrain if site else None)
    for part in case['additions']:
        part['position'] = np.subtract(part['position'], origin).tolist()
    return case['additions']


def world_view(session, parent):
    snapshot = session.snapshot(parent)
    scene = session.scene(snapshot)
    people = {k: s for k, s in snapshot['subjects'].items() if s['kind'] == 'person'}
    hidden = {i for p in people.values() for i in p['entities']}
    posed = posed_entities(scene, snapshot)
    entities = [e for e in posed if e['id'] not in hidden]
    walk = Walkways(Support({**scene.world, 'entities': posed}))
    width, height = session.proxy['size']
    subjects = {}
    for sid, person in people.items():
        view = {key: person.get(key) for key in ('kind', 'position', 'yaw_deg', 'height', 'posture')}
        view['parts'] = [e for e in posed if e['id'] in person['entities']]
        subjects[sid] = view
    reserved = set(snapshot['subjects']) | {e.get('parent') or e['id'].split('/')[0] for e in entities}
    site = actor_site(snapshot['camera'], walk)
    person_height = scene.spec.get('person_height', 1.7)
    return dict(entities=entities, reserved_ids=sorted(reserved), person_height=person_height,
                new_person=_standing_person(person_height, next_person_color(snapshot['additions']), site, walk.support),
                width=width, height=height, actor_site=site, subjects=subjects,
                **{k: snapshot[k] for k in ('camera', 'joints', 'processes', 'world_time_s')})


def draft_view(world, case, first, proxy):
    """Use the renderer's pose evaluator. Send static scenery once and sample only driven meshes."""
    hidden = first_person_self_entities(case)
    driven = set(case.get('entity_tracks', {})) | set(case.get('articulations', {}))
    driven.update(case.get('environment', {}).get('hidden_entities', []))
    for key in case.get('joints', {}):
        driven.update(world['joints'][key]['members'])
    fixed, moving = [], []
    for e in world['entities']:
        if e['id'] in driven or (e.get('parent') or e['id']) in case.get('objects', {}):
            moving.append(e)
        elif first['objects'][e['id']]['exists']:
            fixed.append({**e, **first['objects'][e['id']]})
    meshes = [e for e in moving + case.get('additions', []) if e['id'] not in hidden]
    dynamic = {**world, 'entities': moving}
    count, fps = proxy['frames'], proxy['fps']
    length = min(count, max(2, round(count * 12 / fps)))
    frames = []
    for i in range(length):
        index = round(i * (count - 1) / (length - 1))
        view = state_at(dynamic, case, index / (count - 1))
        frames.append(dict(camera=view['camera'], poses=[view['objects'][e['id']] for e in meshes]))
    return dict(fixed=fixed, meshes=meshes, frames=frames, duration=count/fps)


class Jobs:
    def __init__(self, session, providers, gpu):
        self.session, self.providers, self.gpu = session, providers, gpu
        self.pool = ThreadPoolExecutor(1)
        self.lock = Lock()
        self.job = None
        self.adapter = session.world['renderer']
        self.video = dict(gpu=str(gpu) if gpu is not None else 'Auto', lora=None, error=None)
        if self.adapter:
            lora = self.adapter['lora']
            source = session.world['source']
            self.video.update(round=source.get('round'), epoch=source.get('epoch'))
            self.video['lora'] = dict(name=source.get('checkpoint') or lora.get('source', Path(lora['path']).name),
                                      sha256=lora['sha256'], multiplier=lora['multiplier'])
            try:
                self.video['gpu'] = renderer.device_id(gpu)
                renderer._video_config(providers)
            except (ValueError, OSError) as exc:
                self.video['error'] = str(exc)

    def status(self):
        st = self.session.store.snapshot()
        history = []
        for key in st['history']:
            row = st['cases'][key]
            item = {k: row[k] for k in ('id', 'parent', 'prompt', 'seconds', 'adopted', 'mode')}
            for media in ('proxy', 'video'):
                item[media] = f'/media/{key}/{media}.mp4' if row[media] else None
            history.append(item)
        with self.lock:
            job = self.job and self.job.copy()
            if job and not job['done']:
                elapsed = monotonic() - self.started
                job.update(elapsed_s=elapsed, eta_s=max(1, self.finish - monotonic())
                           if self.finish > monotonic() else None)
        return dict(session=self.session.store.config['name'], scene=self.session.world['scene_id'],
                    head=st['head'], history=history, job=job, renderer=bool(self.adapter), video=self.video,
                    frames=self.session.proxy['frames'], fps=self.session.proxy['fps'])

    def submit(self, payload):
        require(isinstance(payload, dict) and payload.get('action') in ('step','proxy','adopt','render'),
                'Invalid operation')
        action = payload['action']
        params = {k: payload[k] for k in ('subject','step','prompt','camera_cut','camera','spawn',
                                         'yaw_deg','recording','fixed_camera') if k in payload}
        if payload.get('builder'):
            require(payload['builder'] is True and action in ('step', 'proxy') and not params.get('recording')
                    and str(params.get('prompt') or '').strip(), 'Agent mode requires a text prompt')
            params['builder'] = True
        if payload.get('image'):
            raw = payload['image'].split(',', 1)[-1]
            params['subject'] = identifier(params.get('subject') or 'person_01')
            params['identities'] = {params['subject']: base64.b64decode(raw, validate=True)}
        with self.lock:
            require(not self.job or self.job['done'], 'A take is already in progress')
            st = self.session.store.snapshot()
            rows = list(st['cases'].values())[-12:]
            def typical(key, default, mode=None):
                values = [r[key] for r in rows if key in r and (not mode or r['mode'] == mode)]
                return median(values) if values else default
            self.build_s = typical('build_s', 45, 'direct')
            self.agent_s = typical('build_s', 240, 'agent')
            self.video_s = typical('render_s', 300) if action == 'render' or (
                action == 'step' and self.session.world['renderer']) else 0
            if self.video['error']:
                self.video_s = 0
            self.started = monotonic()
            self.finish = self.started + (self.build_s if action in ('step', 'proxy') else 0) + self.video_s
            self.target = params.get('step')
            self.frames_started = None
            parent = payload.get('from') or st['head']
            self.job = dict(id=uuid4().hex, parent=parent, phase='Queued', progress=0., error=None, done=False,
                            action=action, stage='video' if action == 'render' else 'proxy', step=None)
            self.pool.submit(self._run, action, parent, params)
            return self.job['id']

    def progress(self, phase, part, frame=None, count=None):
        with self.lock:
            now = monotonic()
            if phase == 'Planning action':
                self.finish = now + self.agent_s + self.video_s
            elif phase.startswith('Scene Builder'):
                self.finish = now + 300 + self.agent_s + self.video_s
            elif phase.startswith('Proxy Builder') and self.job['phase'].startswith('Scene Builder'):
                self.finish = now + self.agent_s + self.video_s
            elif phase == 'Rendering proxy' and frame is None:
                self.finish = now + self.build_s + self.video_s
            elif phase == 'Checking H3 inputs':
                self.job.update(stage='video', step=self.target or self.session.store.snapshot()['head'])
                self.job.pop('draft', None)
                self.draft = None
            elif phase.startswith('Waiting for GPU'):
                self.finish = now
            elif phase == 'Rendering H3':
                self.finish = now + self.video_s
            elif frame is not None:
                if self.frames_started is None:
                    self.frames_started = now
                if frame > 2:
                    self.finish = now + (now-self.frames_started)*(count-frame)/(frame-1) + self.video_s
                phase += f' · {frame}/{count}'
            self.job.update(phase=phase, progress=part)

    def preview(self, world, case, first):
        with self.lock:
            self.job['draft'] = case['case_id']
            self.draft = (world, case, first)

    def _run(self, action, parent, params):
        try:
            row = self.session.execute(action, parent=parent, providers=self.providers,
                                       gpu=self.gpu, progress=self.progress, preview=self.preview, **params)
            result = dict(phase='Ready', step=row['id'], progress=1.)
        except Exception as error:
            result = dict(phase='Failed', error=str(error) or type(error).__name__)
        with self.lock:
            self.draft = None
            self.job.pop('draft', None)
            self.job.update(result, done=True, elapsed_s=monotonic()-self.started, eta_s=0)


@lru_cache(maxsize=64)
def _verified_media(path, sha256, size, revision):
    """Reuse the digest across range requests only while the file identity is unchanged."""
    return verify({'path': str(path), 'sha256': sha256, 'size_bytes': size})


class Handler(BaseHTTPRequestHandler):
    def _local(self):
        port = self.server.server_port
        host = self.headers.get('Host')
        return host in (f'127.0.0.1:{port}', f'localhost:{port}') and (
            not self.headers.get('Origin') or self.headers['Origin'] == 'http://' + host)

    def _send(self, code, body, mime='application/json', headers=None):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        headers = headers or {}
        if len(body) > 16384 and 'gzip' in self.headers.get('Accept-Encoding', ''):
            body = gzip.compress(body, compresslevel=2)
            headers['Content-Encoding'] = 'gzip'
        self._headers(code, mime, len(body), headers)
        self.wfile.write(body)

    def _headers(self, code, mime, length, headers):
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header('Content-Length', str(length))
        self.end_headers()

    def _media(self, session, step, kind):
        ref = session.row(step)[kind]
        require(ref, 'No saved clip for this take')
        path = resolve(ref, session.root)
        with path.open('rb') as stream:
            info = os.fstat(stream.fileno())
            revision = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
            _verified_media(path, ref['sha256'], ref['size_bytes'], revision)
            size = info.st_size
            headers = {'Accept-Ranges': 'bytes'}
            first, last = 0, size - 1
            span = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range', ''))
            if span:
                start, end = span.groups()
                if start:
                    first, last = int(start), min(int(end or last), last)
                else:
                    first = max(0, size - int(end or 0))
                if first > last:
                    return self._send(416, b'', headers={'Content-Range': f'bytes */{size}'})
                headers['Content-Range'] = f'bytes {first}-{last}/{size}'
            count = last - first + 1
            self._headers(206 if span else 200, 'video/mp4', count, headers)
            self.connection.sendfile(stream, offset=first, count=count)

    def do_GET(self):
        if not self._local():
            return self._send(403, {'error': 'Loopback requests only'})
        url = urlsplit(self.path)
        jobs = self.server.jobs
        try:
            if url.path in STATIC:
                path = STATIC[url.path]
                return self._send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0])
            if url.path == '/api/status':
                return self._send(200, jobs.status())
            if url.path == '/api/draft':
                with jobs.lock:
                    step = parse_qs(url.query).get('step', [None])[0]
                    require(step and jobs.job and step == jobs.job.get('draft'), 'Draft unavailable')
                    draft = jobs.draft
                return self._send(200, draft_view(*draft, jobs.session.proxy))
            if url.path == '/api/state':
                step = parse_qs(url.query)['step'][0]
                state = jobs.session.snapshot(step)
                colors = {e['id']: e['rgba'][:3] for e in state['additions']}
                people = [dict(id=sid, posture=row.get('posture', row['kind']), position=row.get('position'),
                               reference=(row.get('reference') or {}).get('sha256'), color=colors.get(sid + '-body'))
                          for sid, row in sorted(state['subjects'].items())]
                return self._send(200, dict(subjects=people, processes=state['processes'], seconds=state['world_time_s']))
            thumb = re.fullmatch(r'/media/([0-9]+)/poster.png', url.path)
            if thumb:
                step = thumb[1]
                jobs.session.row(step)
                folder = jobs.session.root / 'steps' / step / 'cases' / step
                last = jobs.session.proxy['frames'] - 1
                return self._send(200, (folder / f'proxy-{last:04d}.png').read_bytes(), 'image/png')
            if url.path == '/api/world':
                parent = parse_qs(url.query).get('from', [None])[0]
                return self._send(200, world_view(jobs.session, parent))
            media = re.fullmatch(r'/media/([0-9]+)/(proxy|video)\.mp4', url.path)
            if media:
                return self._media(jobs.session, media[1], media[2])
            self._send(404, {'error': 'Unknown resource'})
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, KeyError, OSError) as error:
            self._send(400, {'error': str(error)})

    def do_POST(self):
        if not self._local() or self.path != '/api/run' or self.headers.get_content_type() != 'application/json':
            return self._send(403, {'error': 'Expected a local JSON request'})
        try:
            size = int(self.headers.get('Content-Length', 0))
            require(0 < size <= 16*1024*1024, 'Request must fit in 16 MiB')
            job = self.server.jobs.submit(parse_json(self.rfile.read(size).decode('utf-8')))
            self._send(202, {'id': job})
        except (ValueError, TypeError, AttributeError) as error:
            self._send(400, {'error': str(error)})

    def log_message(self, *args):
        pass


def serve(session, port, providers, gpu):
    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        server.jobs = Jobs(session, providers, gpu)
        print(f'http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.jobs.pool.submit(close_page_cache)
            server.jobs.pool.shutdown(wait=True)
