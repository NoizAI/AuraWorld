"""A session is an append-only tree of verified takes with a movable head."""
from io import BytesIO
from pathlib import Path
import shutil
import time
from uuid import uuid4

from PIL import Image, ImageOps

from ..core import (HarnessError, Store, artifact, file_lock, identifier, initial_state, read, require,
                    seal, sealed, verified_read, verify, write_new)
from ..core.paths import data_root
from ..core.provenance import scene_digest
from ..scene import load
from . import package, renderer, state


def _root(name):
    return data_root() / 'inference' / identifier(name)


def create(name, **inputs):
    root = _root(name)
    try:
        root.mkdir(parents=True)
    except FileExistsError as exc:
        raise HarnessError(f'Session {name} already exists. Use "aw inference serve {name}" to reopen it.') from exc
    try:
        (root / 'inputs').mkdir()
        world = package.initialize(root / 'inputs', **inputs)
        scene = load(root / 'inputs/scene', with_module=False)
        start = state.initial(scene, world['proxy']['fps'])
        start.update(scene_path='inputs/scene', scene_revision=scene_digest(scene.root))
        write_new(root / 'initial.json', seal(start))
        write_new(root / 'session.json', seal(dict(schema='aura-session-v1', name=name,
                  initial=artifact(root / 'initial.json', root), world=world)))
        write_new(root / 'state.json', dict(initial_state(), head='initial', history=[]))
    except BaseException:
        shutil.rmtree(root)
        raise
    return Session(name)


def studio(name, scene_id=None, round_id=None):
    """Start from a round's frozen world or keep the existing session's history."""
    session = Session(name) if _root(name).exists() else None
    if session:
        require(not scene_id or scene_id == session.world['scene_id'], 'Session belongs to another scene')
    if not round_id:
        require(session, 'Create a session first or provide --round')
        return session
    scene, adapter, source = package.selection(round_id)
    trained = load(scene, with_module=False)
    require(not scene_id or scene_id == trained.id, 'Training round belongs to another scene')
    source = dict(source, checkpoint=Path(adapter['path']).name)
    if not session:
        return create(name, selected=(scene, adapter, source))
    require(session.world['scene_id'] == trained.id, 'Session and training round belong to different scenes')
    current = session.world['renderer']
    if current:
        lora = current['lora']
        require(lora['sha256'] == adapter['sha256'] and lora['multiplier'] == adapter.get('multiplier', 1.),
                'Session has a different LoRA. Choose a new session name.')
        verify(lora)
        session.world['source'] = source
    else:
        session.bind(Path(adapter['path']), expected=adapter, source=source)
    return session


def _identity(folder, sid, image):
    with Image.open(BytesIO(image) if isinstance(image, bytes) else image) as im:
        require(im.width * im.height <= 25000000, 'Image exceeds 25 megapixels')
        path = folder / 'subjects' / (identifier(sid) + '.png')
        path.parent.mkdir(exist_ok=True)
        ImageOps.exif_transpose(im).convert('RGB').save(path)
    return artifact(path)


class Session:
    def __init__(self, name):
        self.root = _root(name)
        self.store = Store(self.root, config='session.json')
        self.world = self.store.config['world'].copy()
        binding = self.root / 'renderer.json'
        if not self.world['renderer'] and binding.exists():
            saved = sealed(read(binding))
            self.world['renderer'] = saved['renderer']
            self.world['source'] = saved.get('source', self.world['source'])
        self.proxy = self.world['proxy']

    def bind(self, path, *, expected=None, source=None):
        """Add one adapter without changing existing takes or the frozen world."""
        with file_lock(self.root / '.writer', blocking=False):
            require(not self.world['renderer'] and not (self.root / 'renderer.json').exists(),
                    'This session already has a LoRA. Use a new session for a different adapter.')
            path = Path(path)
            require(path.is_file() and path.suffix == '.safetensors', 'Expected a trained .safetensors LoRA')
            target = self.root / 'inputs' / 'adapter.safetensors'
            require(not target.exists(), 'Unexpected adapter already present in session inputs')
            tmp = target.with_name(uuid4().hex + '.safetensors')
            try:
                shutil.copyfile(path, tmp)
                package._check_adapter(tmp)
                copied = artifact(tmp)
                require(not expected or copied['sha256'] == expected['sha256'],
                        'Selected LoRA differs from the recorded checkpoint')
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
            binding = dict(name='h3-' + self.world['scene_id'],
                           lora=dict(copied, path=str(target.resolve()), source=path.name,
                                     multiplier=(expected or {}).get('multiplier', 1.)))
            saved = dict(renderer=binding, source=source or self.world['source'])
            write_new(self.root / 'renderer.json', seal(saved))
            self.world.update(saved)
            return binding

    def row(self, step):
        record = self.store.snapshot()
        step = step or record['head']
        require(step in record['cases'], f'Unknown take: {step}')
        return record['cases'][step]

    def snapshot(self, step=None, *, record=None):
        """Resolve the head and its take from the same state revision."""
        if record is None:
            record = self.store.snapshot()
        step = step or record['head']
        if step == 'initial':
            ref = self.store.config['initial']
        else:
            require(step in record['cases'], f'Unknown take: {step}')
            ref = record['cases'][step]['state']
        return sealed(verified_read(ref, self.root))

    def scene(self, snapshot):
        path = (self.root / snapshot['scene_path']).resolve()
        require(path.is_relative_to(self.root) and scene_digest(path) == snapshot['scene_revision'],
                'The saved scene has changed')
        return load(path, with_module=False)

    def status(self):
        record = self.store.snapshot()
        current = self.snapshot(record=record)
        return dict(session=self.store.config['name'], scene=self.world['scene_id'], head=record['head'],
                    source=self.world['source'],
                    renderer=bool(self.world['renderer']), frames=self.proxy['frames'], fps=self.proxy['fps'],
                    lora=self.world['renderer'] and self.world['renderer']['lora'],
                    history=[record['cases'][i] for i in record['history']],
                    **{k: current[k] for k in ('scene_revision', 'world_time_s', 'subjects', 'joints', 'processes')})

    def execute(self, action, *, parent=None, step=None, providers=None, gpu=None,
                progress=lambda *args: None, seed=None, preview=None, **request):
        """Serialize writers across tabs and CLI processes. Status reads never wait for a model."""
        try:
            with file_lock(self.root / '.writer', blocking=False):
                if action in ('proxy', 'step'):
                    take = self._build(parent, request, seed if seed is not None else 42, providers, progress, preview)
                    if action == 'proxy':
                        return take
                    step = take['id']
                require(action in ('step', 'adopt', 'render') and step, 'Select a take')
                if action in ('step', 'adopt'):
                    # A failed video job must leave the accepted proxy available for retry.
                    take = self._adopt(step)
                    if action == 'adopt' or not self.world['renderer']:
                        return take
                take = self._render(step, providers, gpu, seed, progress)
                return take if take['adopted'] else self._adopt(step)
        except BlockingIOError as error:
            raise HarnessError('Another request is running in this session') from error

    def _adopt(self, step):
        record = self.store.snapshot()
        self.snapshot(step, record=record)
        verify(record['cases'][step]['proxy'], self.root)
        with self.store.transaction() as st:
            st['cases'][step]['adopted'] = True
            st['head'] = step
        return st['cases'][step]

    def _build(self, parent, request, seed, providers, progress, preview):
        from ..proxy.render import page_proxy, render_case
        from . import direct
        started = time.monotonic()
        progress('Loading scene', .02)
        prompt = request.get('prompt', '').strip()
        require((prompt or request.get('recording')) and len(prompt) <= 8000, 'Enter a prompt or record a path')
        record = self.store.snapshot()
        before = self.snapshot(parent, record=record)
        scene = self.scene(before)
        start = state.rebind(before, scene)
        state.advance(scene, start, float(request.get('advance', 0)))
        number = len(record['history']) + 1
        while (self.root / 'steps' / f'{number:03d}').exists():
            number += 1
        step = f'{number:03d}'
        folder = self.root / 'steps' / step
        folder.mkdir(parents=True)
        write_new(folder / 'state_before.json', before)
        identities = request.pop('identities', {})
        for sid, image in identities.items():
            require(sid not in start['subjects'], f'{sid} already has a persistent identity')
            start['subjects'][identifier(sid)] = dict(kind='person', reference=_identity(folder, sid, image),
                    height=scene.spec.get('person_height', 1.7), position=None, yaw_deg=0., posture='standing')
        if request.get('spawn') is not None:
            sid = identifier(request.get('subject') or 'person_01')
            person = start['subjects'].setdefault(sid, dict(kind='person', reference=None,
                    height=scene.spec.get('person_height', 1.7), posture='standing'))
            require(not person.get('entities'), 'A saved person must continue from the previous position')
            person.update(position=direct.vector(request['spawn']), yaw_deg=float(request.get('yaw_deg', 0)))
        direct.resolve_subject(start, prompt, request)
        if request.get('camera_cut'):
            start['camera_cut'] = True
            if request.get('camera'):
                start['camera'].update(direct.camera(request['camera']))
        write_new(folder / 'request.json', seal(dict(request, seed=seed, parent=before['step_id'],
                  identities={k: start['subjects'][k]['reference'] for k in identities})))
        progress('Preparing controls', .06)
        result = None if request.get('builder') else direct.build(scene, start, prompt, self.proxy, request)
        if result is None:
            from ..providers import load as load_providers
            from .builder import build
            progress('Planning action', .10)
            recipes = self.root / 'inputs/recipes'
            scene, case, plan = build(folder / 'builder', scene, start, prompt, self.proxy, seed,
                                      load_providers(providers), progress,
                                      recipes if recipes.is_dir() else None, selected=request.get('subject'),
                                      fixed_camera=request.get('fixed_camera', False))
            start = state.rebind(start, scene)
        else:
            case, plan = result
        # A direct take inherits its verified parent. Only a builder revision can change the scene.
        if scene.root != self.root / before['scene_path']:
            start.update(scene_path=str(scene.root.relative_to(self.root)), scene_revision=scene_digest(scene.root))
        write_new(folder / 'plan.json', plan)
        from ..world.geometry import state_at
        first = state_at(scene.world, case, 0.)
        state.check_boundary(start, case, {**first, 'entities': first['objects']})
        case['case_id'] = step
        if preview:
            preview(scene.world, case, first)
        progress('Rendering proxy', .32)
        proxy = page_proxy({**self.proxy, 'reuse_static_frames': True}, scene.root)
        if proxy.get('threejs'):
            proxy['threejs']['batch_readback'] = True
            # Direct takes need NPC visibility only on evidence frames.
            proxy['sample_npc_visibility'] = result is not None or plan.get('mode') == 'direct'
        bindings = render_case(folder, case, scene.world, proxy, check_every=4,
                               on_frame=lambda n, total: progress('Rendering proxy', .32 + .42*n/total, n, total))
        progress('Checking continuity', .75)
        report = verified_read(bindings['proxy_check'], folder)
        require(report['status'] == 'PASS', 'Proxy rejected: ' + ' / '.join(report['issues'][:4]))
        trace = verified_read(bindings['trace'], folder)
        after = state.transition(scene, start, case, trace, step, plan)
        write_new(folder / 'state_after.json', seal(after))
        write_new(folder / 'validation.json', seal(dict(continuity='PASS', proxy_check=bindings['proxy_check'])))
        proxy_file = verify(bindings['proxy'], folder)
        row = dict(id=step, parent=before['step_id'], prompt=prompt or 'Recorded path',
                   state=artifact(folder / 'state_after.json', self.root),
                   proxy={**bindings['proxy'], 'path': str(proxy_file.relative_to(self.root))}, video=None,
                   seconds=after['world_time_s'], adopted=False, seed=seed,
                   mode='agent' if result is None else 'direct', build_s=time.monotonic()-started)
        with self.store.transaction() as st:
            st['history'].append(step)
            st['cases'][step] = row
        return row

    def _render(self, step, providers, gpu, seed, progress):
        record = self.store.snapshot()
        require(step in record['cases'], f'Unknown take: {step}')
        row = record['cases'][step]
        require(self.world['renderer'], 'Initialize a session with a trained LoRA to render video')
        progress('Checking H3 inputs', .78)
        started = time.monotonic()
        folder = self.root / 'steps' / step / 'renders' / uuid4().hex
        folder.mkdir(parents=True)
        receipt = renderer.render(folder, verify(row['proxy'], self.root), self.proxy,
                                  self.world['renderer'], self.snapshot(step, record=record)['subjects'],
                                  row['seed'] if seed is None else seed, providers, gpu, progress)
        # The renderer verified the digest and exact output path before returning.
        video = {**receipt['video'], 'path': str((folder / 'video.mp4').relative_to(self.root))}
        with self.store.transaction() as st:
            st['cases'][step].update(video=video,
                                     receipt=artifact(folder / 'receipt.json', self.root),
                                     render_s=time.monotonic() - started)
        return st['cases'][step]
