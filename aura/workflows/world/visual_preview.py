"""Version-bound offline world previews and actual human feedback; no model calls."""
from __future__ import annotations

import base64
from copy import deepcopy
import io
import json
import logging
from pathlib import Path
import re
import shutil
import tempfile
from types import SimpleNamespace

from ...core import (Store, artifact, digest, file_lock, now, read, require, seal, sha256_file,
                    write, write_new, write_text, sealed)
from ...core.provenance import scene_digest

SCHEMA = 'worldharness-visual-feedback-v1'
TEMPLATE = Path(__file__).with_name('preview.html')


def _candidate(build, state=None):
    state = state or build.store.snapshot()
    require(state['stage'] == 'READY' and state.get('accepted'),
            'Visual confirmation requires a READY candidate')
    require(not any(c['status'] in ('RUNNING', 'UNCERTAIN') for c in state.get('agent_calls', {}).values()),
            'Settle all model calls before presenting or deciding')
    return state['accepted']


def binding(build, revision):
    """Bind all scene inputs, displayed sources and the renderer; detect stale feedback."""
    from . import threejs_program as js
    folder = build.revision(revision)
    paths = [build.reference]
    for name in ('layout.json', 'trace.json', 'checks.json', 'self-review.json', 'program-notes.json',
                 'workspace-notes.json', 'program-run.json', 'builder/invocation.json', 'probe/review/result.json', 'gt-view.png'):
        p = folder / name
        if p.is_file():
            paths.append(p)
    paths += sorted(p for p in (folder / 'program').rglob('*') if p.is_file())
    # The moving-camera probe's clips are shown on the page, so they are part of what was presented.
    paths += sorted((folder / 'probe' / 'cases').glob('*/proxy.mp4'))
    for pattern in ('*/case.json', '*/proxy-check.json'):
        paths += sorted((folder / 'probe' / 'cases').glob(pattern))
    if (folder / 'probe/cases.json').is_file():
        paths.append(folder / 'probe/cases.json')
    paths += sorted(p for p in (folder / 'scene/build/references').rglob('*') if p.is_file())
    paths += sorted((folder / 'workbench/review').glob('*/findings.json'))
    for name in ('notes.json', 'views.json'):
        p = folder / 'scene/build' / name
        if p.is_file():
            paths.append(p)
    return {'build': build.config['id'], 'revision': revision,
            'files': {str(p.relative_to(build.root)): artifact(p, build.root) for p in paths},
            'scene_digest': scene_digest(folder / 'scene'),
            'renderer': js.engine_shell_digest() if getattr(build, 'route', None) == js.ROUTE else {},
            'exporter_sha256': sha256_file(Path(__file__)),
            'template_sha256': sha256_file(TEMPLATE)}


def _frame(image):
    stream = io.BytesIO()
    image.convert('RGB').save(stream, format='PNG')
    return {'data_url': 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode(),
            'size': list(image.size)}


def _geometry_document(document):
    # Ignore packaging annotations without copying the vertex and index arrays.
    return {**document, 'entities': [{k: v for k, v in entity.items() if k != 'instance'}
                                     for entity in document['entities']]}


def payload(build, revision, version):
    from . import threejs_program as js
    from .checks import subject_figure, SKY
    from ...proxy.threejs import Page
    from ...world.geometry import state_at
    from ...world.renderer import Renderer
    folder = build.revision(revision)
    layout = read(folder / 'layout.json')
    run_log = read(folder / 'program-run.json') if (folder / 'program-run.json').exists() else {}
    if run_log.get('shell'):
        require(all(run_log['shell'].get(k) == v for k, v in js.engine_shell_digest().items()),
                'Renderer shell changed since compilation; recompile before presenting')
    record = next(r for r in build.store.snapshot()['revisions'] if r['id'] == revision)
    checks = read(folder / 'checks.json')
    modules = {f['path']: f['content'] for f in js.load_files(folder / 'program')}
    module_layout = js.module_layout(layout)
    compiled_module = folder / 'scene/module'
    if compiled_module.is_dir():
        require(all((compiled_module / k).is_file() and (compiled_module / k).read_text() == v
                    for k, v in modules.items()), 'Source differs from the compiled package; recompile first')
        require(read(compiled_module / 'layout.json') == module_layout,
                'Layout differs from the compiled package; recompile first')
    subject = subject_figure(SimpleNamespace(world={'floor_z': layout['camera']['floor_z']},
                                             spec={}, semantics={}), layout)
    cam = module_layout['camera']
    size = (768, 2 * max(1, round(768 * cam['image'][1] / cam['image'][0] / 2)))
    still = lambda v: [[0, list(v)], [1, list(v)]]
    case = {'camera': {'eye': still([0, 0, 0]), 'target': still(cam['target']), 'up': still([0, 0, 1]),
                       'fov': cam['horizontal_fov']}, 'joints': {}, 'objects': {}, 'additions': subject}
    references = _reference_views(folder)
    with tempfile.TemporaryDirectory(prefix='wh-visual-preview-') as tmp:
        program = Path(tmp) / 'program'
        js.write_files(program, [{'path': k, 'content': v} for k, v in modules.items()])
        js.install_shell(program)
        with Page(program, width=size[0], height=size[1]) as page:
            page.init(module_layout)
            world = page.export()
            if (folder / 'scene/provenance.json').exists():
                require(_geometry_document(js.world_document(world, layout, layout['title'])) ==
                        _geometry_document(read(folder / 'scene/world.json')),
                        'Re-rendered geometry differs from the checked world; recompile or remove nondeterminism')
            pose = state_at(world, case, 0)
            canonical = page.shot(pose, subject)
            _render_reference_views(page, world, references, revision,
                                    size=_production_proxy_size(folder, build.config, layout))
    with Renderer(world, subject, size, near_clip=.05, far_clip=600, background=SKY,
                  probe_radius=.12) as renderer:
        formal, _, _ = renderer.render(pose, ids=True)
    agent = build.config.get('agents', {}).get('builder', {})
    if not isinstance(agent, dict):
        agent = {}
    invocation = folder / 'builder/invocation.json'
    if invocation.exists():
        argv = read(invocation).get('argv', [])
        for key in ('model', 'effort'):
            flag = '--' + key
            if flag in argv and argv.index(flag) + 1 < len(argv):
                agent = {**agent, key: argv[argv.index(flag) + 1]}
    control_file = folder / 'scene/semantics.json'
    inventory = read(control_file).get('controls') if control_file.is_file() else None
    notes = folder / 'scene' / 'build' / 'notes.json'
    verdict = (read(notes).get('verdict') if notes.is_file() else None) or record.get('self_review_verdict')
    return {'metadata': {'build': build.config['id'], 'revision': revision,
                         'trace_revision': record.get('trace_from', revision), 'stage': 'READY',
                         'accepted': revision, 'presentation_version': version,
                         'model': agent.get('model'), 'effort': agent.get('effort'),
                         'self_review': verdict, 'checks': checks,
                         'probe_verdict': record.get('probe_verdict'), 'problems': record.get('problems', []),
                         'probe_problems': record.get('probe_problems', []),
                         'review_findings': _review_findings(folder / 'workbench/review',
                                                           read(notes) if notes.is_file() else {}),
                         'render_binding': {'revision': revision, 'size': list(size)}},
            'modules': modules, 'layout': module_layout, 'subject': subject,
            'exploration': read(folder / 'scene/exploration.json') if (folder / 'scene/exploration.json').is_file() else None,
            'npcs': read(folder / 'scene/npcs.json') if (folder / 'scene/npcs.json').is_file() else None,
            'evidence_frames': {'threejs': _frame(canonical), 'formal': _frame(formal)},
            'control_preview': control_preview(world, inventory),
            'probe_videos': _probe_videos(folder), 'reference_views': references,
            'motion_preview': _checked_motion(folder, world)}


def _production_proxy_size(folder, config, layout):
    scene = folder / 'scene/scene.json'
    if scene.is_file():
        return read(scene)['proxy']['size']
    base = config.get('proxy') or {}
    if base.get('size'):
        from .probing import scene_proxy
        return scene_proxy(base, layout)['size']
    return None


def _render_reference_views(page, world, references, revision, *, size=None):
    """Render the delivered world at the accepted reference cameras, retaining original proxies."""
    from ...world.geometry import state_at
    for reference in references:
        view = reference['view']
        width, height = reference['proxy']['size']
        target_size = tuple(size or (width, height))
        require(width * target_size[1] == height * target_size[0],
                f"Reference {reference['id']} aspect differs from the production proxy")
        still = lambda v: [[0, list(v)], [1, list(v)]]
        case = {'camera': {'eye': still(view['eye']), 'target': still(view['target']),
                           'up': still([0, 0, 1]), 'fov': view['fov']}}
        pose = state_at(world, case, 0)
        reference['current_proxy'] = {**_frame(page.shot(pose, [], size=target_size)),
                                      'revision': revision}


def _reference_views(folder):
    """Display only references accepted by the builder and packaged with this candidate."""
    from PIL import Image
    packaged = folder / 'scene/build/references'
    notes = folder / 'scene/build/notes.json'
    decisions = read(notes).get('references', {}) if notes.is_file() else {}
    out = []
    for metadata in sorted(packaged.glob('*.json')):
        key = metadata.stem
        decision = decisions.get(key, {})
        if decision.get('verdict') not in ('accepted', 'consistent'):
            continue
        entry = read(metadata)
        image = packaged / f'{key}.png'
        require(image.is_file(), f'Accepted reference {key} is missing')
        with Image.open(image) as im:
            frame = _frame(im)
        proxy = packaged / f'{key}-proxy.png'
        require(proxy.is_file(), f'Accepted reference {key} proxy is missing')
        with Image.open(proxy) as im:
            proxy_frame = _frame(im)
        out.append({'id': key, 'verdict': decision['verdict'], 'reason': decision.get('reason', ''),
                    'view': entry['view'], 'image': frame, 'proxy': proxy_frame})
    return out


def _review_findings(review_folder, notes):
    """Keep snapshot findings distinct from the builder's version-bound replies."""
    findings = []
    for path in sorted(Path(review_folder).glob('*/findings.json')):
        reviewed = read(path)
        answers = notes.get('review', {})
        matching = (str(answers.get('request')) == path.parent.name and
                    answers.get('digest') == reviewed.get('digest'))
        for finding in reviewed.get('findings', []):
            answer = answers.get('findings', {}).get(finding['id'], {}) if matching else {}
            status = {'fixed': 'Fixed by builder', 'not_fixed': 'Unchanged by builder'}.get(
                answer.get('status'), 'Previous review')
            reply = answer.get('how') or answer.get('why')
            findings.append(f"Snapshot {path.parent.name} / {finding['id']} · {status} · "
                            f"{finding['severity']} · {finding['where']}: "
                            f"GT: {finding['photograph']} / proxy: {finding['render']}"
                            + (f" / Builder response · {reply}" if reply else ''))
    return findings


def control_preview(world, controls):
    """Sample only declared assemblies through the canonical state evaluator for offline inspection."""
    if controls is None:
        return []
    from ...scene.controls import validate
    from ...world.geometry import state_at
    controls = validate(controls, world)
    entities = {e['id']: e for e in world['entities']}
    camera = {'eye': [[0, [0, 0, 0]], [1, [0, 0, 0]]],
              'target': [[0, [0, 1, 0]], [1, [0, 1, 0]]], 'fov': 62}
    result = []
    for op in controls['operations']:
        name = op['joint']
        subset = {**world, 'entities': [entities[e] for e in op['members']],
                  'joints': {name: world['joints'][name]}}
        lo, hi = op['limits']
        values = sorted(set([0., *[lo + (hi - lo) * i / 20 for i in range(21)]]))
        frames = []
        for value in values:
            case = {'camera': camera, 'joints': {name: [[0, value], [1, value]]}, 'objects': {}}
            frames.append({'value': value, 'objects': state_at(subset, case, 0)['objects']})
        result.append({**op, 'kind': world['joints'][name].get('kind', 'revolute'), 'frames': frames})
    return result


def _probe_videos(folder):
    """The probe's own clips (cameras moving through the world, an introduced subject), as rendered in
    the audit: the user sees the world in motion before confirming it, at no extra cost."""
    cases = read(folder / 'probe' / 'cases.json').get('cases', []) if (folder / 'probe' / 'cases.json').is_file() else []
    out = []
    for case in cases:
        clip = folder / 'probe' / 'cases' / case['case_id'] / 'proxy.mp4'
        # A rule, not a nicety: the preview shows every probe clip, or none is presented.
        require(clip.is_file(), f"probe clip {case['case_id']} is missing; the preview shows every probe clip")
        check = folder / 'probe' / 'cases' / case['case_id'] / 'proxy-check.json'
        out.append({'case_id': case['case_id'], 'description': case.get('description') or '',
                    'status': read(check).get('status') if check.is_file() else None,
                    'data_url': 'data:video/mp4;base64,' + base64.b64encode(clip.read_bytes()).decode()})
    return out


def _checked_motion(folder, world):
    """Replay native entities from a passing probe; never invent untested motion for the viewer."""
    from ...world.geometry import state_at
    cases_file = folder / 'probe/cases.json'
    if not cases_file.is_file():
        return None
    entities = {e['id']: e for e in world['entities']}
    for entry in read(cases_file).get('cases', []):
        root = folder / 'probe/cases' / entry['case_id']
        if not (root / 'case.json').is_file() or not (root / 'proxy-check.json').is_file():
            continue
        check = read(root / 'proxy-check.json')
        if check.get('status') != 'PASS' or check.get('issues'):
            continue
        total = int(check.get('frames_rendered') or 0)
        if total < 2:
            continue
        case = read(root / 'case.json')
        members = set(case.get('entity_tracks', {})) | set(case.get('articulations', {}))
        for name in case.get('joints', {}):
            members.update(world.get('joints', {}).get(name, {}).get('members', []))
        for eid, entity in entities.items():
            if (entity.get('parent') or eid) in case.get('objects', {}):
                members.add(eid)
        members.intersection_update(entities)
        if not members:
            continue
        count = min(49, total)
        indices = [round(i * (total - 1) / (count - 1)) for i in range(count)]
        frames = []
        # state_at also poses untracked entities. Retaining only native moving members
        # keeps runtime additions and the recorded camera out of interactive exploration.
        for index in indices:
            state = state_at(world, case, index / (total - 1))
            frames.append({eid: state['objects'][eid] for eid in sorted(members)})
        if all(frame == frames[0] for frame in frames[1:]):
            continue
        spec = folder / 'scene/scene.json'
        fps = read(spec).get('proxy', {}).get('fps', 24) if spec.is_file() else 24
        return {'case_id': entry['case_id'], 'frames': frames, 'frame_indices': indices,
                'duration': total / fps,
                'source': 'Passing program-checked probe; inspect its clip for sampled visual evidence.'}
    return None


def _offline_html(data, reference):
    """Bundle renderer/modules and the original GT without any network dependency."""
    from . import threejs_program as js
    from PIL import Image
    data = deepcopy(data)
    modules = data.pop('modules')
    with tempfile.TemporaryDirectory(prefix='wh-visual-assets-') as tmp:
        assets = Path(tmp)
        js.install_shell(assets)
        sources = {'proxy/' + k: v for k, v in modules.items() if k.endswith('.js')}
        sources['proxy/vendor/three.module.js'] = (assets / 'vendor/three.module.js').read_text()
        shell = (assets / 'shell.js').read_text().replace('document.body.appendChild(renderer.domElement);',
                      "document.getElementById('proxy-canvas').appendChild(renderer.domElement);")
        sources['viewer/shell.js'] = shell + '\nwindow.__proxyViewerAccess = () => shell;\n'
        license_text = (assets / 'vendor/LICENSE.threejs').read_text()
    def url(content, mime):
        return 'data:' + mime + ';base64,' + base64.b64encode(content).decode()
    def rewrite(source):
        def replace(match):
            name = match.group(2)[2:]
            if 'proxy/' + name in sources:
                return match.group(1) + 'proxy/' + name + match.group(1)
            if name in modules and name.endswith('.json'):
                return match.group(1) + url(modules[name].encode(), 'application/json') + match.group(1)
            return match.group(0)
        return re.sub(r'''(['"])(\./[^'"\n]+)\1''', replace, source)
    imports = {k: url(rewrite(v).encode(), 'text/javascript') for k, v in sources.items()}
    with Image.open(reference) as image:
        image = image.convert('RGB'); stream = io.BytesIO(); image.save(stream, format='PNG')
    return (TEMPLATE.read_text().replace('__IMPORTMAP__', json.dumps({'imports': imports}))
            .replace('__PAYLOAD__', json.dumps(data, ensure_ascii=False).replace('<', '\\u003c'))
            .replace('__REFERENCE__', url(stream.getvalue(), 'image/png'))
            + '\n<!-- Three.js license:\n' + license_text.replace('--', '—') + '\n-->\n')


def publish_scene(scene, *, root=None):
    """Publish a scene package with its authored module, without rendering or changing acceptance."""
    from ...reporting.hub import register, report_root
    from ...core import identifier
    identifier(scene.id)
    output = Path(root or report_root()).resolve()
    from . import threejs_program as js
    source_version = scene_digest(scene.root)
    version = digest({'scene': source_version, 'renderer': js.engine_shell_digest(),
                      'template': sha256_file(TEMPLATE), 'publisher': sha256_file(__file__)})
    entry_id = version[:16]
    target = output / 'scenes' / scene.id / 'preview' / entry_id / 'index.html'
    threejs = scene.proxy.get('threejs') or {}
    if threejs.get('world'):
        module = (scene.root / threejs['world']).resolve()
        layout = read(module / 'layout.json')
        modules = {p.name: p.read_text() for p in module.iterdir() if p.suffix in ('.js', '.json')}
    else:
        camera = scene.world.get('source_camera') or scene.world.get('camera', {})
        layout = {'camera': {'image': scene.proxy['size'], 'horizontal_fov': camera.get('fov', scene.proxy.get('fov', 65)),
                             'target': camera.get('target', [0, 4, 1.5])}}
        # Packages without an authored page still have an executable mesh representation.
        modules = {'world.js': "import * as THREE from './vendor/three.module.js';\n" +
            'const world=' + json.dumps(scene.world) + ';\n' + '''
export function buildWorld(){const root=new THREE.Group();const meta={};
for(const e of world.entities){const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(e.vertices.flat(),3));g.setIndex(e.indices);g.computeVertexNormals();
const color=e.rgba||[.6,.6,.6,1];const material=new THREE.MeshStandardMaterial({color:new THREE.Color().setRGB(...color.slice(0,3),THREE.SRGBColorSpace),side:THREE.DoubleSide});
const mesh=new THREE.Mesh(g,material);mesh.name=e.id;mesh.position.fromArray(e.position||[0,0,0]);mesh.quaternion.fromArray(e.quaternion||[0,0,0,1]);root.add(mesh);meta[e.id]={scope:e.scope||'observed',collision:e.collision!==false};}
root.userData.meta=meta;return root;}
'''}
    reference = scene.photograph
    require(reference and reference.is_file(), 'Scene preview needs its input reference image')
    data = {'metadata': {'build': scene.id, 'revision': entry_id, 'trace_revision': entry_id,
                         'stage': 'PUBLISHED', 'read_only': True, 'presentation_version': version,
                         'checks': {}, 'problems': [], 'probe_problems': []},
            'modules': modules, 'layout': layout, 'subject': [], 'exploration': scene.exploration,
            'npcs': scene.npcs, 'reference_views': _published_references(scene),
            'control_preview': control_preview(scene.world, scene.semantics.get('controls')),
            'motion_preview': None, 'probe_videos': []}
    if not target.exists():
        page = _offline_html(data, reference)
        page = page.replace("fetch('/npc-chunk?", "fetch('/scene-state/" + scene.id + "?")
        write_text(target, page)
    catalog = read(output / 'catalog.json') if (output / 'catalog.json').is_file() else {'scenes': {}}
    scene_title = catalog['scenes'].get(scene.id, {}).get('title', scene.spec.get('title', scene.id))
    return register(scene.id, 'preview', entry_id, target, reference=reference, root=output,
                    title='Interactive view and references', scene_title=scene_title,
                    scene_source=scene.root, scene_binding=source_version, status='Scene preview', series='scene-assets')


def _published_references(scene):
    """Display packaged references; absent comparison frames remain explicitly absent."""
    from PIL import Image
    from ...core import verify
    index = scene.root / 'references/index.json'
    rows = []
    if index.is_file():
        published = read(index)
        entries = published.get('entries', []) + [e for e in published.get('appearance_entries', [])
                                                  if e.get('status') == 'APPROVED']
        for entry in entries:
            image_binding = entry['image'].get('artifact', entry['image'])
            image = verify(image_binding, scene.root)
            proxy = entry.get('current_proxy') or entry.get('proxy')
            if proxy:
                proxy = verify(proxy.get('artifact', proxy), scene.root)
            rows.append((entry['id'], image, proxy, entry.get('view', {})))
    else:
        notes = scene.root / 'build/notes.json'
        decisions = read(notes).get('references', {}) if notes.is_file() else {}
        for key, decision in decisions.items():
            if decision.get('verdict') not in ('accepted', 'consistent'):
                continue
            folder = scene.root / 'build/references'
            image, proxy, metadata = folder / (key + '.png'), folder / (key + '-proxy.png'), folder / (key + '.json')
            if image.is_file():
                rows.append((key, image, proxy if proxy.is_file() else None,
                             read(metadata).get('view', {}) if metadata.is_file() else {}))
    result = []
    for key, image, proxy, view in rows:
        with Image.open(image) as frame:
            appearance = _frame(frame)
        comparison = None
        if proxy:
            with Image.open(proxy) as frame:
                comparison = _frame(frame)
        result.append({'id': key, 'image': appearance, 'proxy': comparison, 'view': view})
    return result


def present(build):
    # Concurrent callers must reuse the immutable export, never race its creation.
    with file_lock(build.root / ".preview-export.lock"):
        return _present(build)


def _present(build):
    from . import threejs_program as js
    require(getattr(build, 'route', None) == js.ROUTE,
            'Interactive visual previews currently require the program-js route')
    if build.store.snapshot()['stage'] != 'READY':
        return present_diagnostic(build)
    revision = _candidate(build)
    inputs = binding(build, revision)
    version = digest(inputs)
    folder = build.root / 'previews' / revision / version
    record_path = folder / 'presentation.json'
    if record_path.exists():
        record = sealed(read(record_path))
        require(record['binding'] == inputs and record['version'] == version, 'Saved presentation binding changed')
        require(sha256_file(build.root / record['page']['path']) == record['page']['sha256'],
                'Saved preview page changed; inspect rather than overwrite history')
        require(sha256_file(build.root / record['payload']['path']) == record['payload']['sha256'],
                'Saved preview payload changed; inspect rather than overwrite history')
    else:
        data = payload(build, revision, version)
        require(_candidate(build) == revision and binding(build, revision) == inputs,
                'Candidate changed while exporting; present the current revision')
        write(folder / 'payload.json', data)
        write_text(folder / 'viewer.html', _offline_html(data, build.reference))
        record = seal({'schema': 'worldharness-visual-presentation-v1', 'build': build.config['id'],
                       'revision': revision, 'version': version, 'binding': inputs, 'at': now(),
                       'page': artifact(folder / 'viewer.html', build.root),
                       'payload': artifact(folder / 'payload.json', build.root),
                       'human_visual_acceptance': 'PENDING'})
        write_new(record_path, record)
    with build.store.transaction() as state:
        require(_candidate(build, state) == revision, 'Candidate changed before presentation registration')
        previous = state.get('visual_preview', {})
        same = previous.get('version') == version
        state['visual_preview'] = {'revision': revision, 'version': version,
                                   'record': artifact(record_path, build.root), 'page': record['page'],
                                   'status': previous.get('status', 'PENDING') if same else 'PENDING'}
        if not same:
            state.pop('preview_decision', None)
        state.pop('preview_export_error', None)
        state['waiting'] = ('user confirmed this revision' if state['visual_preview']['status'] == 'APPROVE'
                            else 'user visual confirmation: ' + record['page']['path'])
        Store.event(state, 'VISUAL_PREVIEW', revision=revision, version=version)
    # Reuse the exact review export. Promotion replaces this entry with the read-only scene.
    from ...reporting import hub
    destination = hub.automatic_root(build.root)
    if destination and not state.get('promoted'):
        try:
            if same and (destination / 'catalog.json').is_file():
                scene = read(destination / 'catalog.json')['scenes'].get(build.config['scene_id'], {})
                row = scene.get('entries', {}).get('preview/' + version[:16])
                if row and (destination / row['page']).is_file():
                    return record
            hub.register(build.config['scene_id'], 'preview', version[:16], build.root / record['page']['path'],
                         reference=build.reference, root=destination, scene_source=build.revision(revision) / 'scene',
                         scene_binding=inputs['scene_digest'], scene_revision=revision,
                         status='Build review', series='scene-assets')
        except (OSError, ValueError) as error:
            logging.warning('Could not add the world preview to the report hub: %s', error)
    return record


def present_diagnostic(build):
    """Export an audited delivery without granting acceptance or changing its workflow stage."""
    from . import threejs_program as js
    from .session import _reference_sources
    state = build.store.snapshot()
    require(not any(c['status'] in ('RUNNING', 'INTENT', 'UNCERTAIN')
                    for c in state.get('agent_calls', {}).values()), 'Settle model calls before delivery')
    audited = {r.get('audit_of') for r in state['revisions'] if r['stage'] == 'AUDIT'}
    source = next((r for r in reversed(state['revisions'])
                   if r['stage'] == 'BUILD' and r['id'] in audited and
                   r.get('status') in ('DELIVERED', 'FAILED', 'SETTLED_FAILED', 'RECONCILED_FAILED')), None)
    require(source, 'No audited saved world exists to preview')
    audit = next((r for r in reversed(state['revisions'])
                  if r['stage'] == 'AUDIT' and r.get('audit_of') == source['id']), None)
    require(audit, 'Audit the delivered world before presenting it')
    folder = build.revision(audit['id']); work = folder / 'workbench'
    files = [f for f in js.load_files(work / 'program') if not js.is_engine_file(f['path'])]
    refs = _reference_sources(build)
    paths = [build.reference, folder / 'audit.json', work / 'trace.json', work / 'measure.py',
             work / 'notes.json', work / '.wb/layout.json', work / '.wb/checks/checks.json']
    paths += [work / 'program' / f['path'] for f in files]
    paths += [p for p in (work / '.wb/probe-run').rglob('*')
              if p.is_file() and (p.suffix == '.json' or p.name == 'proxy.mp4')]
    paths += list((work / 'review').glob('*/findings.json'))
    paths += [p for image, _ in refs.values() for p in (image, image.parent / 'proxy.png')]
    paths.append(work / 'references/views.json')
    inputs = {'revision': audit['id'], 'source_revision': source['id'],
              'source_status': source['status'], 'source_problems': source.get('problems') or [],
              'files': {str(p): artifact(p) for p in paths if p.is_file()},
              'template_sha256': sha256_file(TEMPLATE), 'renderer': js.engine_shell_digest(),
              'exporter_sha256': sha256_file(Path(__file__))}
    version = digest(inputs); out = build.root / 'previews' / audit['id'] / version
    record_path = out / 'presentation.json'
    if record_path.exists():
        record = sealed(read(record_path))
        require(record['binding'] == inputs, 'Diagnostic binding changed')
        for key in ('page', 'payload'):
            require(artifact(build.root / record[key]['path'], build.root) == record[key],
                    'Saved diagnostic changed; preserve its history')
    else:
        notes = read(work / 'notes.json')
        with tempfile.TemporaryDirectory(prefix='wh-diagnostic-') as tmp:
            staged = Path(tmp)
            js.write_files(staged / 'program', files)
            shutil.copy2(work / '.wb/layout.json', staged / 'layout.json')
            checks = work / '.wb/checks/checks.json'
            write(staged / 'checks.json', read(checks) if checks.is_file() else {})
            (staged / 'probe').symlink_to(work / '.wb/probe-run', target_is_directory=True)
            packaged = staged / 'scene/build'; write(packaged / 'notes.json', notes)
            views = work / 'references/views.json'
            active = {v['id'] for v in read(views).get('views', [])} if views.is_file() else set()
            for key, (image, entry) in refs.items():
                if key not in active or notes.get('references', {}).get(key, {}).get('verdict') not in ('accepted', 'consistent'):
                    continue
                target = packaged / 'references'; target.mkdir(exist_ok=True)
                (target / f'{key}.png').symlink_to(image)
                (target / f'{key}-proxy.png').symlink_to(image.parent / 'proxy.png')
                write(target / f'{key}.json', {'view': entry['view']})
            adapter = SimpleNamespace(root=build.root, config=build.config, store=build.store,
                                      route=build.route, revision=lambda _: staged)
            data = payload(adapter, audit['id'], version)
        findings = _review_findings(work / 'review', notes)
        data['metadata'].update(stage='REWORK', accepted=None, delivery_mode='diagnostic',
                                source_status=source['status'],
                                trace_revision=source['id'], self_review=notes.get('verdict'),
                                probe_verdict='PASS' if data['probe_videos'] and all(
                                    v['status'] == 'PASS' for v in data['probe_videos']) else None,
                                problems=([f"Builder call status · {source['status']}"] if source['status'] != 'DELIVERED' else []) +
                                (source.get('problems') or []) + [notes.get('summary', '')] + audit.get('problems', []) + findings)
        write(out / 'payload.json', data)
        write_text(out / 'viewer.html', _offline_html(data, build.reference))
        record = seal({'schema': 'worldharness-visual-presentation-v1', 'build': build.config['id'],
                       'revision': audit['id'], 'source_revision': source['id'], 'version': version,
                       'binding': inputs, 'at': now(), 'delivery_mode': 'diagnostic',
                       'page': artifact(out / 'viewer.html', build.root),
                       'payload': artifact(out / 'payload.json', build.root),
                       'human_visual_acceptance': 'UNAVAILABLE'})
        write_new(record_path, record)
    with build.store.transaction() as current:
        require(current['stage'] == state['stage'], 'Workflow changed during export')
        current['diagnostic_preview'] = record
        current.pop('preview_export_error', None)
        Store.event(current, 'DIAGNOSTIC_PREVIEW', revision=audit['id'], version=version)
    return record


def preview_server(build, *, host='127.0.0.1', port=8765):
    """Serve the latest immutable harness delivery at a stable local URL; never dispatch work."""
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit,parse_qs
    from .live_npcs import LiveNPCs
    live=LiveNPCs(build)

    class Handler(SimpleHTTPRequestHandler):
        def send_head(self):
            if urlsplit(self.path).path=='/npc-chunk':
                try:
                    query=parse_qs(urlsplit(self.path).query)
                    value=live.chunk(query.get('session',[''])[0],float(query.get('time',['0'])[0]))
                    data=json.dumps(value,separators=(',',':')).encode()
                except (ValueError,KeyError,TypeError) as error:
                    self.send_error(400,str(error));return None
                self.send_response(200);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(data)));self.end_headers()
                return io.BytesIO(data)
            if urlsplit(self.path).path not in ('/', '/viewer.html'):
                self.send_error(404)
                return None
            state = build.store.snapshot()
            shown = (state.get('visual_preview') if state['stage'] == 'READY' else None)
            shown = shown or state.get('diagnostic_preview') or state.get('visual_preview')
            if not shown:
                self.send_error(503, 'No harness delivery is available yet')
                return None
            bound = shown['page']; path = (build.root / bound['path']).resolve()
            if not path.is_relative_to(build.root.resolve()) or not path.is_file():
                self.send_error(404)
                return None
            if artifact(path, build.root) != bound:
                self.send_error(409, 'The immutable delivery changed')
                return None
            self.directory = str(path.parent)
            self.path = '/' + path.name
            return super().send_head()

        def end_headers(self):
            self.send_header('Cache-Control', 'no-store')
            super().end_headers()

    return ThreadingHTTPServer((host, int(port)), Handler)


def decide(build, request):
    """Import an explicit human answer; choosing REWORK schedules, never sends, a repair."""
    require(isinstance(request, dict) and request.get('schema') == SCHEMA, 'Invalid visual feedback schema')
    revision = _candidate(build)
    require(request.get('build') == build.config['id'] and request.get('revision') == revision,
            'Feedback is for another build or stale revision')
    require(request.get('basis', 'interactive') in ('interactive', 'canonical_frame'), 'Invalid viewing basis')
    decision = request.get('decision')
    require(decision in ('APPROVE', 'REWORK'), 'Decision must be APPROVE or REWORK')
    for key, limit in (('actor', 200), ('feedback', 12000)):
        require(isinstance(request.get(key), str) and 0 < len(request[key].strip()) <= limit,
                'Actual human actor and feedback text are required')
    target = request.get('repair_stage')
    require((decision == 'APPROVE' and target is None) or
            (decision == 'REWORK' and target in ('PROGRAM', 'TRACE', 'BUILD')), 'Invalid repair stage')
    if decision == 'REWORK':
        target = 'BUILD'           # a session build repairs evidence and world in the same call
    state = build.store.snapshot()
    shown = state.get('visual_preview') or {}
    require(shown and request.get('version') == shown.get('version'), 'Stale or missing presentation')
    presentation = read(build.root / shown['record']['path'])
    require(artifact(build.root / shown['record']['path'], build.root) == shown['record'],
            'Presentation record changed')
    require(binding(build, revision) == presentation['binding'], 'Presented sources changed; present again')
    for key in ('page', 'payload'):
        bound = presentation[key]
        require(sha256_file(build.root / bound['path']) == bound['sha256'], 'Presented artifact changed')
    record = seal({'schema': SCHEMA, 'request': deepcopy(request), 'presentation': shown['record'],
                   'revision': revision, 'decision': decision, 'repair_stage': target,
                   'actor': request['actor'], 'evidence': request['feedback'],
                   'view_basis': request.get('basis', 'interactive'),
                   'at': now()})
    # All decisions remain immutable; one transaction serializes source and stage changes.
    path = build.root / 'previews' / revision / shown['version'] / 'decisions' / (record['sha256'] + '.json')
    with build.store.transaction() as current:
        require(_candidate(build, current) == revision and current.get('visual_preview') == shown,
                'Candidate or presentation changed before decision')
        require(binding(build, revision) == presentation['binding'], 'Presented sources changed before decision')
        write_new(path, record)
        ref = artifact(path, build.root)
        current.setdefault('visual_feedback_history', []).append(ref)
        current['visual_preview']['status'] = decision
        current['visual_preview']['decision'] = ref
        current.pop('preview_decision', None)
        if decision == 'APPROVE':
            current.pop('human_feedback', None)
            current['preview_decision'] = {'revision': revision, 'version': shown['version'], 'record': ref,
                                           'scene_digest': presentation['binding']['scene_digest']}
            current['waiting'] = 'user confirmed this revision; explicit promotion may follow'
        else:
            current['stage'] = target
            current['human_feedback'] = {'source_revision': revision, 'repair_stage': target,
                                          'evidence': request['feedback'], 'actor': request['actor'], 'record': ref}
            current['waiting'] = 'user requested repair; advance uses recorded visual feedback'
        Store.event(current, 'VISUAL_DECISION', revision=revision, decision=decision, repair_stage=target)
    return record


def approved(build):
    """Whether an actual confirmation still applies to the exact current presentation."""
    state = build.store.snapshot()
    if state['stage'] != 'READY':
        return False
    decision = state.get('preview_decision') or {}
    shown = state.get('visual_preview') or {}
    if not (decision.get('revision') == state.get('accepted') == shown.get('revision')
            and decision.get('version') == shown.get('version') and shown.get('status') == 'APPROVE'):
        return False
    presentation = read(build.root / shown['record']['path'])
    if artifact(build.root / shown['record']['path'], build.root) != shown['record']:
        return False
    if binding(build, shown['revision']) != presentation['binding']:
        return False
    return all(sha256_file(build.root / presentation[k]['path']) == presentation[k]['sha256']
               for k in ('page', 'payload'))
