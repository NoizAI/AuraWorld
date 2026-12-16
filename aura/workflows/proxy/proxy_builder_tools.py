"""Harness-owned construction tools; agents submit data, never host-executed code.

The local client can calculate in its sandbox. This broker compiles and renders
immutable candidates outside that writable workspace, using the batch's inputs.
"""
from copy import deepcopy
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
import secrets
import threading
import time

import numpy as np

from ...core import artifact, digest, now, read, require, seal, write_new, write_text
from ...contracts import validate_json
from ...proxy.interactions import validate as validate_interaction
from ...proxy.render import geometry_preflight, page_proxy, proxy_renderer
from ...world.geometry import rotate, state_at
from . import plan as plans
from .compile import compiler_for


def check_intent(plan, slot, world, *, groups=()):
    from ...contracts.proxy_build import INTENT
    validate_json(plan['construction'], INTENT)
    require(all(plan[k] == slot[k] for k in ('id', 'content', 'viewpoint', 'gt_start')),
            'Construction intent changes its assigned slot')
    ids = {e['id'] for e in world['entities']} | {s['id'] for s in plan['subjects']} | set(groups)
    unknown = [t for t in plan['construction']['targets']
               if not any(e == t or e.startswith(t + '/') for e in ids)]
    require(not unknown, f'Unknown construction target IDs: {unknown}; use current scene entity/group IDs '
            'or IDs declared in this plan subjects, not participant IDs from a source example')
    require(not plan.get('interaction_recipe') and not plan.get('action_recipe'),
            'Choose a frozen recipe or request fresh construction, not both')


def candidate_plan(batch, row, candidate, binding, *, compiler=None):
    """Accept only declared controls and separately validated interaction bindings."""
    require(set(candidate) <= {'plan', 'interaction', 'motion'} and 'plan' in candidate,
            'Provide a plan and optional interaction or motion')
    original = row['plan']
    plan = deepcopy(candidate['plan']); plan.pop('construction', None)
    # A copied harness label may be echoed, but it is not part of the model schema.
    if 'difficulty' in plan:
        require(plan.pop('difficulty') == row['slot'].get('difficulty'),
                'Builder changed frozen difficulty')
    # Execution bindings are harness products, never caller-supplied authority.
    for field in ('interaction_execution', 'interaction_binding', 'action_recipe_binding', 'action_time_scale'):
        if field in plan:
            require(plan[field] == original.get(field), 'Builder changed a frozen execution binding')
            plan.pop(field)
    plan.pop('read_only_recipe_context', None)
    validate_json(plan, plans.case_schema([row['slot']['id']]))
    for field in ('id', 'content', 'viewpoint', 'gt_start'):
        require(plan[field] == original[field], 'Builder changed intent field ' + field)
    identities = lambda p: {s['id']: (s['kind'], s['category'], s['size_m']) for s in p['subjects']}
    require(plan.get('shot'), 'Builder must retain executable shot metadata')
    if 'motion' in candidate:
        from ...proxy.authored import bind_motion
        require(not candidate.get('interaction') and not plan.get('interaction_recipe') and not plan.get('action_recipe'),
                'Author motion with a plain plan, without a second interaction or action recipe')
        family = (original.get('construction') or original.get('authored_motion') or {}).get('family', '')
        plan['authored_motion'] = bind_motion(candidate['motion'], plan, binding, family)
    elif candidate.get('interaction'):
        require(identities(plan) == identities(original), 'Builder changed declared subjects or dimensions')
        require(not any(plan.get(k) for k in ('people', 'parts', 'interaction_recipe', 'action_recipe')),
                'Inline interaction competes with other controllers')
        spec = deepcopy(candidate['interaction'])
        require(not spec.get('completion_entities'), 'New scene geometry requires scene_builder')
        require(all(t['mode'] == 'rest' for t in plan.get('things', [])),
                'Inline interaction things declare initial rest poses, not another motion controller')
        variants = {s['id']: batch.variant(row['slot']['id'], s['id']) for s in plan['subjects']
                    if any(t['subject'] == s['id'] for t in plan.get('things', []))}
        resting, _ = (compiler or compiler_for(batch)).resting_things(plan, variants)
        local_ids = {e['id'] for e in resting['additions']}
        validate_interaction(spec, {**batch.scene.world,
            'entities': batch.scene.world['entities'] + resting['additions']})
        native = {e for a in (batch.scene.npcs or {}).get('actors', []) for e in a['entities']}
        require(not native.intersection(spec['sources']), 'Cannot take ownership of persistent actors')
        declared = {s['id']: s for s in plan['subjects']}
        actor = spec['actor']
        require(actor['id'] in declared and declared[actor['id']]['kind'] == 'person',
                'Interaction actor is not a declared person')
        require(abs(actor['height'] - declared[actor['id']]['size_m'][2]) < .01,
                'Interaction actor dimensions differ from declared identity')
        # New bindings may not authorize motion of an existing fixed assembly.
        moving = any(np.linalg.norm(np.asarray(k['position']) - spec['pivot']) > 1e-6
                     or abs(k.get('yaw', 0)) > 1e-6 for k in spec['trajectory'])
        if moving:
            parts = set(batch.movable_parts())
            require(all(e in local_ids or e in parts or any(e.startswith(p + '/') for p in parts) for e in spec['sources']),
                    'Moving these scene members needs a declared scene control; request scene_builder')
        require(abs(spec['duration_s'] - batch.config['proxy']['frames']/batch.config['proxy']['fps']) < .06,
                'Interaction must preserve the clip duration')
        plan.update(interaction_recipe='constructed:' + spec['id'], interaction_binding=binding,
                    interaction_execution={'definition': spec, 'start_s': 0, 'end_s': spec['duration_s'],
                                           'time_scale': 1, 'start_state': 'full authored action'})
    else:
        from . import actions, interaction_recipes
        if plan.get('interaction_recipe') and plan.get('interaction_recipe') == original.get('interaction_recipe'):
            require(original.get('interaction_execution'), 'Missing original execution')
            if plan.get('action_recipe'):
                require(plan['action_recipe']==original.get('action_recipe'), 'Changed action-library selection')
                plan.pop('action_recipe')
            require(not any(plan.get(k) for k in ('people', 'parts', 'scene_events', 'scene_motion', 'action_recipe')),
                    'Frozen interaction competes with another controller')
            require(plan.get('things', []) == original.get('things', []),
                    'Frozen interaction initial geometry changed; submit a new interaction binding')
            plan.update({k: deepcopy(original[k]) for k in ('interaction_execution', 'interaction_binding')})
        elif plan.get('action_recipe') and plan.get('action_recipe') == original.get('action_recipe'):
            # The original recipe is already resolved and timed. Its controls become
            # editable candidate data; the frozen parent is retained in the work order.
            plan.pop('action_recipe')
        else:
            plan = interaction_recipes.apply(batch, actions.apply(batch, plan, row['slot']), row['slot'])
    # A library selection leaves subjects empty until the harness expands its
    # frozen payload. Check the effective identities, not the selection syntax.
    require(identities(plan) == identities(original), 'Builder changed declared subjects or dimensions')
    issues = plans.check_case(plan, row['slot'], duration=batch.duration, environment=batch.config['environment'],
                             groups=set(batch._groups()), parts=batch.movable_parts(),
                             allow_stationary=batch.config.get('planning_task') == 'inference',
                             entities={e['id'] for e in batch.scene.world['entities']},
                             joints=batch.scene.world.get('joints') or {}, exploration=batch.scene.exploration,
                             npcs=batch.scene.npcs, events=batch.scene.events,
                             allow_nature_only=bool((batch.scene.spec.get('proxy_production') or {}).get('nature_only')))
    require(not issues, '\n'.join(issues))
    if row['slot'].get('difficulty'):
        plan['difficulty'] = row['slot']['difficulty']
    return plan


def _render_preview(folder, case, world, proxy, frames):
    """Sparse RGB evidence only; full production rendering retains the normal checks."""
    from fractions import Fraction
    from PIL import Image, ImageDraw
    from ...proxy.media import VideoWriter
    folder.mkdir(parents=True, exist_ok=True)
    count=proxy['frames']; indices=sorted(set(np.linspace(0,count-1,min(count,frames),dtype=int).tolist()))
    outputs={}; sheet=Image.new('RGB',(960,212*((len(indices)+2)//3)),'#eeeeee'); draw=ImageDraw.Draw(sheet)
    video=folder/'preview.mp4'
    with proxy_renderer(world,case,proxy,folder) as renderer, \
            VideoWriter(video,Fraction(len(indices)*proxy['fps'],count),proxy['size']) as writer:
        for j,index in enumerate(indices):
            picture,_=renderer.render(state_at(world,case,index/(count-1)),depth=False)
            path=folder/f'preview-{index:04d}.png';picture.save(path);writer.add(picture)
            outputs[f'frame_{index:04d}']=artifact(path,folder)
            thumb=picture.copy();thumb.thumbnail((320,180));x,y=(j%3)*320,(j//3)*212
            sheet.paste(thumb,(x,y));draw.text((x+4,y+184),f'frame {index} / {index/proxy["fps"]:.2f}s',fill='black')
    timeline=folder/'timeline.jpg';sheet.save(timeline)
    outputs.update(preview_video=artifact(video,folder),proxy_timeline=artifact(timeline,folder))
    return outputs,indices


class Workbench:
    def __init__(self, batch, cid, root, config):
        self.batch, self.cid, self.root, self.config = batch, cid, Path(root), config
        self.root.mkdir(parents=True, exist_ok=True)
        self.row = batch.store.snapshot()['cases'][cid]
        self.lock = threading.Lock()
        self.compiler = compiler_for(batch)

    def inspect(self, request):
        target = request.get('target', '')
        plan = request.get('plan', self.row['plan'])
        variants = {t['subject']: self.batch.variant(self.cid, t['subject'])
                    for t in plan.get('things', []) if t['mode'] == 'rest'}
        resting, _ = self.compiler.resting_things(plan, variants)
        local_ids = {e['id'] for e in resting['additions']}
        inference = self.batch.config.get('planning_task') == 'inference'
        entities = self.batch.scene.world['entities']
        if inference:
            entities = [e for e in self.batch.inspect_entities() if e['id'] not in local_ids]
        world = {**self.batch.scene.world, 'entities': entities + resting['additions']}
        rows = []
        for e in world['entities']:
            if target and not (e['id'] == target or e['id'].startswith(target + '/') or e.get('parent') == target):
                continue
            points = rotate(e.get('quaternion', [0, 0, 0, 1]), e['vertices']) + np.asarray(e['position'])
            rows.append({'id': e['id'], 'parent': e.get('parent'), 'min': points.min(0).tolist(),
                         'max': points.max(0).tolist(), 'motion': e.get('motion'),
                         'collision': e.get('collision', True), 'scope': e.get('scope'),
                         'owner': 'case' if e['id'] in local_ids else 'scene'})
        result = {'entities': rows[:150], 'total': len(rows)}
        if request.get('at'):
            p = request['at']; require(len(p) in (2, 3), 'Support query needs XY or XYZ')
            from ...world.support import Support
            support = Support(world) if local_ids or inference else self.batch.support
            result['ground_z'] = support.ground(*p[:2], near=p[2] if len(p) == 3 else None)
            result['surfaces'] = support.surfaces(*p[:2])
        return result

    def evaluate(self, candidate, *, render=False):
        key = digest(candidate)[:20]; folder = self.root / key
        result_path = folder / ('render-result.json' if render else 'check-result.json')
        if result_path.exists(): return read(result_path)
        if render and (folder / 'render-intent.json').exists():
            raise ValueError('Interrupted draft render; retain its evidence and submit a new candidate')
        if not (folder / 'candidate.json').exists(): write_new(folder / 'candidate.json', candidate)
        issues = []; case = None; plan = None
        try:
            plan = candidate_plan(self.batch, self.row, candidate, artifact(folder / 'candidate.json'), compiler=self.compiler)
            subjects = {s['id']: self.batch.variant(self.cid, s['id']) for s in plan['subjects']}
            case, report = self.compiler.compile_case(plan, subjects, follow=bool(self.row['slot'].get('follow')))
            issues.extend(report['issues'])
            if not issues and self.batch.config.get('planning_task') == 'inference':
                self.batch.check_initial_pose(case)
            if not issues:
                from .diversity import check_shot
                issues.extend(check_shot(plan, case['camera'],
                    native_targets=[k for k,v in case.get('scene_subjects',{}).items() if v.get('motion_source')=='persistent_npc'],
                    event_targets={target for event in case.get('scene_event_records', [])
                        if event['type'] in ('source_release','supported_hops','native_action')
                        for target in (event['id'], (event.get('inspection') or {}).get('tracking_entity')) if target}))
                from ...proxy.render import typed_event_checks
                issues.extend(typed_event_checks(case, last_time_s=(self.batch.config['proxy']['frames']-1)/self.batch.config['proxy']['fps']))
                if self.batch.config.get('person_framing_policy'):
                    from .framing import compiled
                    _, findings = compiled(case, plan, size=self.batch.config['proxy']['size'],
                                           world=self.batch.scene.world, duration=self.batch.duration)
                    issues.extend(findings)
            if not issues:
                geometry = geometry_preflight(self.batch.scene.world, case, self.batch.config['proxy'])
                issues.extend(geometry['issues'])
        except (ValueError, KeyError, TypeError, IndexError) as error:
            issues.append(str(error))
        result = {'draft': key, 'at': now(), 'issues': issues, 'candidate': artifact(folder / 'candidate.json'),
                  'scene': artifact(self.batch.scene.root / 'world.json'), 'rendered': False}
        if plan is not None:
            if not (folder / 'plan.json').exists(): write_new(folder / 'plan.json', plan)
            result['plan'] = artifact(folder / 'plan.json')
        if case is not None:
            if not (folder / 'case.json').exists(): write_new(folder / 'case.json', case)
            result['case'] = artifact(folder / 'case.json')
        if render and not issues:
            completed = list(self.root.glob('*/render-intent.json'))
            require(len(completed) < self.config['max_drafts_per_call'], 'Draft render limit reached')
            write_new(folder / 'render-intent.json', seal({'at': now(), 'candidate': result['candidate']}))
            proxy = deepcopy(self.batch.config['proxy']); scale = self.config['draft_scale']
            proxy['size'] = [max(32, 2 * round(v * scale / 2)) for v in proxy['size']]
            started=time.monotonic()
            try:
                outputs,indices = _render_preview(folder/'media',case,self.batch.scene.world,
                    page_proxy(proxy,self.batch.scene.root),self.config.get('draft_frames',12))
                result.update(rendered=True, outputs=outputs,render_scope='sampled_rgb_preview',
                              full_production_validation=False)
                result['view'] = str(folder/'media/timeline.jpg')
                result['sampled_frames'] = indices
            except Exception as error:
                result['issues'].append('Draft rendering failed: ' + str(error))
                result['technical_failure'] = type(error).__name__
            result['render_seconds']=round(time.monotonic()-started,3)
        write_new(result_path, seal(result))
        return read(result_path)

    def dispatch(self, request):
        with self.lock:
            if request.get('command') == 'inspect': return self.inspect(request)
            require(request.get('command') in ('check', 'render'), 'Unknown construction tool')
            return self.evaluate(request['candidate'], render=request['command'] == 'render')


@contextmanager
def serve(workbench, work):
    """Task-scoped loopback endpoint; frozen client, no arbitrary paths or code execution."""
    token = secrets.token_hex(24)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            try:
                require(self.headers.get('Authorization') == token, 'Invalid task token')
                length = int(self.headers.get('Content-Length', 0)); require(0 < length <= 16*1024*1024, 'Request size limit')
                output = workbench.dispatch(json.loads(self.rfile.read(length)))
                self.send_response(200)
            except Exception as error:
                output = {'error': f'{type(error).__name__}: {error}'}; self.send_response(400)
            self.end_headers(); self.wfile.write(json.dumps(output).encode())
    server = HTTPServer(('127.0.0.1', 0), Handler)
    def run():
        try: server.serve_forever()
        finally:
            from ...proxy.render import close_page_cache
            close_page_cache()
    thread = threading.Thread(target=run, daemon=True); thread.start()
    # This client runs inside the agent sandbox. Only the resulting data crosses the boundary.
    client = '''import argparse,json,runpy,urllib.request,urllib.error
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('command', choices=['inspect','check','render'])
p.add_argument('value', nargs='?')
p.add_argument('--at', type=float, nargs='+')
p.add_argument('--motion', type=Path, help='Sandbox Python file exporting build(task)')
a = p.parse_args()
body = {'command':a.command}
if a.command == 'inspect':
    body.update(target=a.value or '', at=a.at)
else:
    candidate = json.loads(Path(a.value).read_text())
    if a.motion:
        task = json.loads(Path('inputs/task.json').read_text())
        source = a.motion.read_text()
        actors = runpy.run_path(str(a.motion))['build'](task)
        candidate['motion'] = {'source':source, 'actors':actors}
    body['candidate'] = candidate
request=urllib.request.Request(URL,data=json.dumps(body, allow_nan=False).encode(),headers={'Authorization':TOKEN,'Content-Type':'application/json'})
try:
 with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=1800) as response:print(response.read().decode())
except urllib.error.HTTPError as e:print(e.read().decode());raise SystemExit(1)
'''
    write_text(Path(work) / 'tools/proxy.py', 'URL=' + repr(f'http://127.0.0.1:{server.server_port}') + '\nTOKEN=' + repr(token) + '\n' + client)
    try: yield
    finally: server.shutdown(); server.server_close(); thread.join(timeout=5)
