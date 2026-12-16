"""Verified scene capability construction inside the batch state machine.

Candidate work is editable; validation, receipts and frozen revisions are not.
No model-authored verifier is executed. Old inputs and outputs remain immutable.
"""
from copy import deepcopy
from pathlib import Path
import json
import math
import shutil

from ...agents import AgentCall, run_charged
from ...core import artifact, digest, file_lock, identifier, ledger, now, read, require, seal, sealed, verify, write, write_new
from ...contracts import validate_json
from ...contracts.content import SUBJECTS
from ...scene import freeze, load

REQUEST = {'type':'object', 'additionalProperties':False,
    'required':['id','case_ids','kind','scene_change','intent','targets','acceptance'], 'properties':{
        'id':{'type':'string','pattern':'^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$'},
        'kind':{'type':'string','enum':['scene_geometry','scene_control','scene_physics']},
        'scene_change':{'type':'string','minLength':1,'maxLength':1000},
        'remodel_entities':{'type':'array','uniqueItems':True,'items':{'type':'string'}},
        'case_ids':{'type':'array','minItems':1,'uniqueItems':True,'items':{'type':'string'}},
        'intent':{'type':'string','minLength':1,'maxLength':600},
        'targets':{'type':'array','minItems':1,'uniqueItems':True,'items':{'type':'string'}},
        'acceptance':{'type':'string','minLength':1,'maxLength':1000}}}
# Optional only when reading frozen pre-manifest requests. New planner schema requires it.
REQUEST['properties']['introduced_subjects'] = SUBJECTS
DELIVERY = {'type':'object','additionalProperties':False,'required':['summary','proofs'],
    'properties':{'summary':{'type':'string','minLength':1},
        'unsupported':{'type':'array','uniqueItems':True,'items':{'type':'string'}},
        'proofs':{'type':'array','minItems':0,'items':{
        'type':'object','additionalProperties':False,'required':['request','case','start_s','end_s'],
        'properties':{'request':{'type':'string'},'case':{'type':'string'},
                      'start_s':{'type':'number','minimum':0},'end_s':{'type':'number','exclusiveMinimum':0}}}}}}



def inherit(source):
    """Select a verified extension for exactly the same source, never promote scene assets."""
    from ...core.paths import data_root
    from ...core.provenance import scene_digest
    origin = scene_digest(source.root)
    pointer = data_root()/'scene-capabilities'/origin/'current.json'
    if not pointer.exists(): return source, origin, None
    with file_lock(pointer.parent/'.lock'):
        binding = sealed(read(pointer))['acceptance']
        record = sealed(read(verify(binding)))
        require(record['status']=='ACCEPTED', 'Capability registry points to an unaccepted revision')
        root = Path(verify(binding)).parent/ 'verified'
        for asset in record['scene']['files'].values(): verify(asset,root)
        candidate=load(root/'inputs/scene',with_module=False)
        from .interaction_recipes import catalog
        catalog(candidate)
        return candidate,origin,binding


def publish(batch, acceptance):
    from ...core.paths import data_root
    origin = batch.config.get('capability_origin') or batch.config['scene']['digest']
    root = data_root()/'scene-capabilities'/origin
    root.mkdir(parents=True,exist_ok=True)
    record = seal({'origin':origin,'acceptance':artifact(verify(acceptance,batch.root)),
        'batch':artifact(batch.root/'batch.json'),'at':now(),'user_viewed':False,'promotion':False})
    history = root/(record['acceptance']['sha256']+'.json')
    with file_lock(root/'.lock'):
        if not history.exists():write_new(history,record)
        write(root/'current.json',sealed(read(history)))


def revision_root(batch_root, binding):
    if not binding:
        return batch_root/'inputs/scene'
    record = sealed(read(verify(binding, batch_root)))
    root = batch_root/record['root']
    require(root.resolve().is_relative_to(batch_root), 'Scene revision escapes batch')
    for asset in record['scene']['files'].values():
        verify(asset, root)
    return root/'inputs/scene'


def scene_root(batch):
    return revision_root(batch.root, batch.store.snapshot().get('active_scene'))


def planner_summary(batch):
    """Expose verified extensions for discovery without copying any source camera or action track."""
    active=batch.store.snapshot().get('active_scene')
    binding=active or batch.config.get('inherited_capabilities')
    if not binding:return None
    record=sealed(read(verify(binding,batch.root if active else None)))
    require(record['status']=='ACCEPTED','Planner cannot use an unaccepted extension')
    return {'level':'program_verified','user_approved':False,
        'accepted_requests':list(dict.fromkeys(r['request'] for r in record['proofs'])),
        'unsupported_requests':record.get('unsupported_requests',[]),
        'builder_summary':record.get('builder_summary',''),
        'scene_assets':list((batch.scene.spec.get('proxy_production')or{}).get('assets',[])),
        'reuse':'Use accepted modeling methods as references. Adapt targets and parameters, plan a fresh '
                'camera and observation, then recompile and verify. Asset documentation may also describe '
                'unsupported or unverified options; only accepted_requests have execution evidence.'}


def _matches(entity,target):
    return entity['id']==target or entity.get('parent')==target or entity['id'].startswith(target+'/')


def target_catalog(batch,slots):
    """Give repair planners the same exact source IDs used by request validation."""
    selected={s['id'] for s in slots}
    targets={t for row in batch.store.snapshot().get('capability_requests',[])
             if selected.intersection(row['request']['case_ids']) for t in row['request']['targets']}
    return [{'target':t,'remodel_entity_ids':[e['id'] for e in batch.scene.world['entities'] if _matches(e,t)]}
            for t in sorted(targets)]


def queue(batch, state, output, slots, round_no):
    """Structured requests survive chunk aggregation and normal quality replanning."""
    requests = output.get('capability_requests', [])
    ids = {s['id'] for s in slots}
    known = batch.scene.world['entities']
    existing = state.setdefault('capability_requests', [])
    rejected = {}
    for request in requests:
        try:
            validate_json(request, REQUEST)
            previous = next((r for r in existing if r['key'] == f"r{round_no:02d}-{request['id']}"), None)
            require('introduced_subjects' in request or previous is not None,
                    'New capability requests must declare introduced_subjects, including []')
            if 'introduced_subjects' in request:
                declarations = request['introduced_subjects']
                require(len({r['id'] for r in declarations}) == len(declarations),
                        'Duplicate subject declarations')
                require(not {r['id'] for r in declarations} & {e['id'] for e in known},
                        'Introduced subjects must not claim existing identities')
            identifier(request['id'])
            require(set(request['case_ids']) <= ids, 'Capability request refers to another slot')
            unknown = [t for t in request['targets'] if not any(_matches(e,t) for e in known)]
            require(not unknown, 'Capability targets must be existing entity/group IDs, not exploration '
                    'region IDs; unresolved targets: '+str(unknown))
            remodel=set(request.get('remodel_entities',[]))
            scoped=[e for e in known if e['id'] in remodel]
            require(len(scoped)==len(remodel) and all(any(_matches(e,t)
                    for t in request['targets']) for e in scoped),
                    'Remodel scope must name exact existing entities within requested targets')
            budget = output.get('builder_budget')
            require(budget is None or type(budget) is int and budget>0, 'Invalid planner builder budget')
        except ValueError as error:
            affected = [cid for cid in request.get('case_ids', []) if cid in ids] or sorted(ids)
            message = 'Capability request '+str(request.get('id','<missing>'))+': '+str(error)
            for cid in affected:rejected.setdefault(cid,[]).append(message)
            state.setdefault('capability_request_rejections',[]).append({
                'round':round_no,'request':deepcopy(request),'problems':[message],'at':now()})
            continue
        key = f"r{round_no:02d}-{request['id']}"
        prior = next((r for r in existing if r['key']==key), None)
        if prior:
            require(prior['request']==request and prior.get('budget')==output.get('builder_budget'),
                    'Capability request or planner budget changed on recovery')
        else:
            existing.append({'key':key,'round':round_no,'request':deepcopy(request),'status':'PENDING',
                'budget':budget,'budget_group':digest({'round':round_no,'slots':sorted(ids)})})
    return {cid for r in existing if r['status']=='PENDING' for cid in r['request']['case_ids']}, rejected


def _local(root, name):
    path = root/name
    require(not Path(name).is_absolute() and '..' not in Path(name).parts
            and path.resolve().is_relative_to(root.resolve()) and path.is_file(), 'Invalid candidate asset path')
    return path


def _case_inputs(batch, requests, work):
    """Prepare and freeze the existing case ingredients needed to repair its scene support."""
    target = work/'inputs/cases.json'
    if target.exists():
        return artifact(target, batch.root)
    from ...contracts.content import planned_subjects
    state = batch.store.snapshot()
    case_ids = sorted({cid for r in requests for cid in r['case_ids']})
    batch.prepare_subject_geometry([cid for cid in case_ids
        if state['cases'].get(cid, {}).get('proxy_build_waiting_scene')
        and state['cases'][cid].get('plan')])
    contexts = {}
    for cid in case_ids:
        row = state['cases'].get(cid, {})
        if not row.get('proxy_build_waiting_scene') or not row.get('plan'):
            continue
        folder = work/'inputs/cases'/cid
        folder.mkdir(parents=True, exist_ok=True)
        variants = {}
        for subject in row['plan'].get('subjects', []):
            variant = deepcopy(batch.variant(cid, subject['id']))
            if batch.config.get('planning_task') == 'inference' and not variant.get('reference'):
                variants[subject['id']] = variant
                continue
            source = verify(variant['reference'])
            image = folder/(digest(subject['id'])[:16] + source.suffix)
            if not image.exists(): shutil.copyfile(source, image)
            require(artifact(image)['sha256'] == variant['reference']['sha256'],
                    'Case subject reference changed while preparing scene work')
            variant['reference'] = artifact(image.resolve())
            variants[subject['id']] = variant
        declarations, _ = planned_subjects(row['plan'], batch.scene.events)
        context = {'case_id':cid, 'plan':row['plan'], 'variants':variants,
                   'introduced_subjects':declarations, 'findings':row.get('problems', [])}
        source = batch.root/row['folder']/'case.json' if row.get('folder') else None
        if source is not None and source.is_file():
            copied = folder/'compiled.json'
            if not copied.exists(): write_new(copied, read(source))
            context['compiled'] = artifact(copied, work)
        path = folder/'context.json'
        if not path.exists(): write_new(path, seal(context))
        contexts[cid] = artifact(path, work)
    write_new(target, seal({'cases':contexts}))
    return artifact(target, batch.root)


def _read_case_inputs(batch, version):
    record = version/'request.json'
    if not record.exists() and (version/'intent.json').exists():
        binding = sealed(read(version/'intent.json')).get('request')
        if binding: record = verify(binding, batch.root)
    binding = sealed(read(record)).get('case_contexts') if record.exists() else None
    if not binding: return {}
    work = record.parent/'work'
    index = sealed(read(verify(binding, batch.root)))
    contexts = {cid:sealed(read(verify(value, work))) for cid,value in index['cases'].items()}
    for context in contexts.values():
        if context.get('compiled'): verify(context['compiled'], work)
        for variant in context['variants'].values():
            if batch.config.get('planning_task') != 'inference' or variant.get('reference'):
                verify(variant['reference'])
    return contexts


def _proof_subjects(request, contexts, case_id=None):
    """Existing case participants are authorized independently of newly requested subjects."""
    selected = [cid for cid in request['case_ids'] if cid in contexts]
    if case_id is not None and selected:
        require(case_id in selected, 'Repair proof must preserve its source case identity')
        selected = [case_id]
    subjects = {s['id']:s for s in request.get('introduced_subjects', [])}
    for cid in selected:
        for subject in contexts[cid]['introduced_subjects']:
            require(subject['id'] not in subjects or subjects[subject['id']] == subject,
                    'Scene request changes an assigned subject kind')
            subjects[subject['id']] = subject
    return list(subjects.values())


def reopen_requests(batch, keys, *, actor, reason, evidence):
    """Explicitly reconsider rejected work after a verified interface fix, without rewriting calls."""
    require(actor and reason.strip() and keys and len(keys)==len(set(keys)), 'Reopening needs a reason and unique request keys')
    bound = artifact(verify(evidence))
    with batch.store.transaction() as state:
        require(state['stage']=='BLOCKED' and not any(r['status'] in ledger.OPEN+('UNCERTAIN',)
            for r in state['agent_calls'].values()), 'Reopen only at a settled coordinator checkpoint')
        selected = [r for r in state.get('capability_requests',[]) if r['key'] in keys]
        require(len(selected)==len(keys) and all(r['status']=='REJECTED' for r in selected),
                'Only rejected requests may be explicitly reconsidered')
        prior = deepcopy(selected)
        path = batch.root/'capability-reconsiderations'/f'{len(state.get("capability_reconsiderations",[]))+1:03d}.json'
        write_new(path,seal({'at':now(),'actor':actor,'reason':reason,'evidence':bound,'previous_requests':prior,
            'parent':artifact(batch.scene.root/'world.json',batch.root),
            'ledger_changed':False,'new_calls_charged_separately':True}))
        state.setdefault('capability_reconsiderations',[]).append(artifact(path,batch.root))
        for row in selected:
            row.update(status='PENDING',reason=reason)
            for cid in row['request']['case_ids']:
                state['cases'][cid].update(status='CAPABILITY_PENDING',problems=[reason])
        state.update(stage='CAPABILITY_BUILD',waiting=None)
        batch.store.event(state,'CAPABILITIES_RECONSIDERED',record=artifact(path,batch.root))
    return path


def revalidate_delivery(batch, attempt, *, actor, reason):
    """Recheck a settled delivery after a validator fix; never resend or rewrite the old call."""
    require(actor and reason.strip(), 'Revalidation needs an actor and a concrete reason')
    state=batch.store.snapshot()
    require(state['stage']=='BLOCKED' and not state.get('decision') and not any(
        r['status'] in ledger.OPEN+('UNCERTAIN',) for r in state['agent_calls'].values()),
        'Revalidate only at a settled coordinator checkpoint')
    previous=next((a for a in state.get('capability_attempts',[]) if a['key']==attempt),None)
    require(previous and previous['status']!='BUILDING' and
            state['agent_calls'][attempt]['status']=='SUCCEEDED', 'A settled successful delivery is required')
    original=batch.root/'capabilities'/attempt
    request=sealed(read(verify(previous['request'],batch.root)))
    require(request['parent']==artifact(batch.scene.root/'world.json',batch.root),
            'Cannot revalidate against a different active scene')
    output_path=batch.root/'calls'/attempt/'output.json';output=read(output_path)
    validate_json(output,DELIVERY)
    missing=set(output.get('unsupported',[]))
    require(missing<=set(r['id'] for r in request['requests']), 'Unknown unsupported request ID')
    supported=[r for r in request['requests'] if r['id'] not in missing]
    require(supported,'Delivery contains no supported requests to revalidate')
    rows=state.get('capability_revalidations',[])
    active=rows[-1] if rows and rows[-1]['status']=='VALIDATING' else None
    if active:
        require(active['attempt']==attempt,'Another delivery revalidation is pending')
        version=batch.root/active['root']
        intent=sealed(read(verify(active['intent'],batch.root)))
        verify(intent['output'],batch.root)
    else:
        version=batch.root/'capability-revalidations'/f'{len(rows)+1:03d}'
        write_new(version/'intent.json',seal({'at':now(),'actor':actor,'reason':reason,
            'attempt':attempt,'request':previous['request'],'output':artifact(output_path,batch.root),
            'previous_report':previous.get('report'),'model_calls':0}))
        with batch.store.transaction() as st:
            st.setdefault('capability_revalidations',[]).append({'attempt':attempt,
                'root':str(version.relative_to(batch.root)),'status':'VALIDATING',
                'intent':artifact(version/'intent.json',batch.root)})
    for name in ('scene','proofs'):
        if not (version/'work'/name).exists():shutil.copytree(original/'work'/name,version/'work'/name)
    path=version/'acceptance.json'
    if path.exists():report=sealed(read(path))
    else:
        try:
            result=validate_candidate(batch,version,supported,output)
        except (ValueError,OSError,KeyError,TypeError) as error:
            write_new(path,seal({'at':now(),'status':'REJECTED','reason':str(error),
                'revalidation_intent':artifact(version/'intent.json',batch.root)}))
            with batch.store.transaction() as st:
                st['capability_revalidations'][-1].update(status='REJECTED',report=artifact(path,batch.root))
            raise
        report=seal({**{k:v for k,v in result.items() if k!='sha256'},'status':'ACCEPTED',
            'unsupported_requests':sorted(missing),'builder_summary':output['summary'],
            'revalidation_intent':artifact(version/'intent.json',batch.root)})
        write_new(path,report)
    require(report['status']=='ACCEPTED','Previous revalidation did not pass')
    binding=artifact(path,batch.root);publish(batch,binding)
    pending=[r for r in state['capability_requests'] if r['key'] in request['keys']]
    _finish(batch,pending,binding,'',report=binding,unsupported=sorted(missing),
            unsupported_reason=output['summary'],revalidation=True)
    return path


def check_scope(source, candidate, requests):
    """Allow controls and bounded completions, preserve observed geometry and production settings."""
    for key in set(source.spec) | set(candidate.spec):
        if key in ('exploration','events','proxy_production','controls'):
            continue
        require(source.spec.get(key)==candidate.spec.get(key), 'Protected scene configuration changed: '+key)
    original_control_path, control_path = source.spec.get('controls'), candidate.spec.get('controls')
    require(control_path==original_control_path or original_control_path is None and control_path=='controls.json',
            'Protected control inventory path changed')
    before, after = source.spec.get('proxy_production',{}), candidate.spec.get('proxy_production',{})
    require({k:v for k,v in before.items() if k!='assets'}=={k:v for k,v in after.items() if k!='assets'},
            'Production identity, quotas or requirements changed')
    require(set(before.get('assets',[]))<=set(after.get('assets',[])), 'Existing production assets omitted')
    for key in set(source.world) | set(candidate.world):
        if key not in ('entities','joints'):
            require(source.world.get(key)==candidate.world.get(key), 'Protected world metadata changed: '+key)
    require({k:v for k,v in source.semantics.items() if k not in ('controls','joint_names')}==
            {k:v for k,v in candidate.semantics.items() if k not in ('controls','joint_names')},
            'Protected scene semantics changed')
    names, new_names = source.semantics.get('joint_names',{}), candidate.semantics.get('joint_names',{})
    require(isinstance(names,dict) and isinstance(new_names,dict) and
            all(new_names.get(k)==v for k,v in names.items()) and
            set(new_names)-set(names)<=set(candidate.world.get('joints',{}))-set(source.world.get('joints',{})),
            'Existing joint descriptions changed or an undeclared description was added')
    old = {e['id']:e for e in source.world['entities']}; new = {e['id']:e for e in candidate.world['entities']}
    targets = {t for r in requests for t in r['targets']}
    def allowed(e):
        return any(_matches(e,t) for t in targets)
    remodel = {eid for r in requests for eid in r.get('remodel_entities',[])}
    require(remodel<=old.keys() and all(allowed(old[eid]) for eid in remodel),
            'Remodel scope must name exact existing entities within requested targets')
    old_events=(source.events or {}).get('events',[])
    new_events={r['id']:r for r in (candidate.events or {}).get('events',[])}
    require(all(new_events.get(row['id'])==row for row in old_events
                if not set(row['sources']).intersection(remodel)),
            'Existing event changed outside explicitly remodeled source entities')
    for eid,e in old.items():
        if eid in remodel or e.get('scope')=='declared_completion' and allowed(e):
            continue
        require(eid in new and {k:v for k,v in e.items() if k!='motion'}==
                {k:v for k,v in new[eid].items() if k!='motion'}, 'Protected geometry changed: '+eid)
    for eid,e in new.items():
        if eid in old and old[eid].get('motion')!=e.get('motion'):
            require(allowed(old[eid]), 'Motion changed outside requested targets: '+eid)
        if eid in remodel or eid not in old or (old[eid].get('scope')=='declared_completion' and allowed(old[eid])):
            require(e.get('scope')=='declared_completion' and allowed(e),
                    'New geometry must declare completion scope within a requested target group')
    if remodel:
        import numpy as np
        from ...world.geometry import rotate
        def bounds(rows):
            points=np.concatenate([rotate(e.get('quaternion',[0,0,0,1]),e['vertices'])+e['position'] for e in rows])
            return points.min(axis=0),points.max(axis=0)
        for r in requests:
            if not r.get('remodel_entities'):continue
            source_rows=[e for e in old.values() if any(e['id']==t or e.get('parent')==t or e['id'].startswith(t+'/') for t in r['targets'])]
            rows=[e for e in new.values() if any(e['id']==t or e.get('parent')==t or e['id'].startswith(t+'/') for t in r['targets'])]
            require(rows,'Remodeled target vanished')
            lo,hi=bounds(source_rows);a,b=bounds(rows)
            require(np.all(a>=lo-.02) and np.all(b<=hi+.02), 'Remodel geometry exceeds its declared target bounds')
    for name,joint in source.world.get('joints',{}).items():
        changed=candidate.world.get('joints',{}).get(name)
        if set(joint['members'])<=remodel:
            require(changed is not None and {k:v for k,v in changed.items() if k!='members'}==
                    {k:v for k,v in joint.items() if k!='members'}, 'Remodel changed an existing control rule')
        else:require(changed==joint, 'Existing control changed: '+name)
    for path in [source.photograph, source.reference]:
        if path:
            require(artifact(path)['sha256']==artifact(candidate.root/path.relative_to(source.root))['sha256'],
                    'Reference image changed')
    protected = ['review.json','prompts.json']
    profiles = before.get('subject_profiles')
    if profiles:
        protected += [profiles, *[p['reference'] for p in read(source.root/profiles).values()]]
    if source.spec.get('npcs'):
        protected.append(source.spec['npcs'])
    for name in protected:
        require(artifact(source.root/name)['sha256']==artifact(candidate.root/name)['sha256'],
                'Protected asset changed: '+name)
    # Previous operation declarations cannot be silently weakened or removed.
    from ...scene.controls import declared
    old_controls, controls = declared(source), declared(candidate)
    require(controls is not None, 'Candidate must declare real controls')
    if old_controls:
        for op in old_controls['operations']:
            require(any(newop==op or (set(op['members'])<=remodel and
                    {k:v for k,v in newop.items() if k!='members'}=={k:v for k,v in op.items() if k!='members'})
                    for newop in controls['operations']),
                    'Existing control operation changed (including metadata): '+str(op.get('id')))
        # A joint owns its members exclusively, so a grouped part is no longer listed as free.
        preserved = set(controls.get('movable_parts', []))
        for name, joint in candidate.world.get('joints', {}).items():
            if (name not in source.world.get('joints', {}) and
                    joint.get('kind', 'revolute') in ('revolute', 'prismatic') and
                    joint['limits'][0] < joint['limits'][1] and any(joint['axis']) and
                    all(type(x) in (float, int) and math.isfinite(x) for x in (*joint['axis'], *joint['limits']))):
                preserved.update(eid for eid in joint['members'] if eid in old and allowed(old[eid]))
        require(set(old_controls.get('movable_parts', [])) - remodel <= preserved and
                old_controls.get('max_active_operations',1)==controls.get('max_active_operations',1),
                'Existing control inventory changed')



def check_rest_pose(batch, candidate, requests, version):
    """A declared partition must preserve the measured zero-state appearance, not just its box."""
    if not any(r.get('remodel_entities') for r in requests):return None
    import numpy as np
    from ...proxy.render import proxy_renderer, page_proxy, _PageRenderer
    from ...proxy import conditions
    from ...world.geometry import state_at
    frames=[]
    camera=batch.scene.world['source_camera']
    case={'case_id':'rest','camera':{'eye':[[0,camera['eye']],[1,camera['eye']]],
        'target':[[0,camera['target']],[1,camera['target']]],'fov':camera['horizontal_fov']}}
    targets={t for r in requests if r.get('remodel_entities') for t in r['targets']}
    out=version/'rest-pose';out.mkdir(parents=True,exist_ok=True)
    for label,scene in [('source',batch.scene),('candidate',candidate)]:
        proxy=page_proxy(batch.config['proxy'],scene.root)
        with proxy_renderer(scene.world,case,proxy,out/label) as renderer:
            world=renderer.world_payload(scene.world) if isinstance(renderer,_PageRenderer) else scene.world
            picture,depth,masks=renderer.render(state_at(world,case,0),ids=True)
            path=out/(label+'.png');picture.save(path)
            ids=[e['id'] for e in world['entities'] if any(e['id']==t or e.get('parent')==t or e['id'].startswith(t+'/') for t in targets)]
            mask=np.zeros(depth.shape,dtype=bool)
            for eid in ids:
                if eid in masks:mask |= masks[eid].astype(bool)
            metric=conditions.metric_depth(depth,proxy.get('near_clip',.025),proxy.get('far_clip',40))
            frames.append((np.asarray(picture)[...,:3].astype(float),metric,mask,artifact(path,batch.root)))
    a,b=frames
    rgb=np.max(np.abs(a[0]-b[0]),axis=2)>8
    union=a[2]|b[2];both=a[2]&b[2]
    silhouette=float(np.count_nonzero(both)/max(1,np.count_nonzero(union))) if union.any() else None
    changed=float(rgb.mean());local=float(rgb[union].mean()) if union.any() else None
    depth=float(np.quantile(np.abs(a[1][both]-b[1][both]),.95)) if both.any() else None
    require(changed<=.01 and (local is None or local<=.05) and
            (silhouette is None or silhouette>=.98) and (depth is None or depth<=.02),
            'Declared remodel changes the observed zero pose')
    return {'source':a[3],'candidate':b[3],'changed_pixel_fraction':changed,'target_changed_fraction':local,
        'target_silhouette_iou':silhouette,'target_depth_p95_m':depth,
        'scope':'Original proxy camera at zero state only; hidden surfaces and other viewpoints are unassessed.'}


def _proof_target_changes(world,case,targets,*,physical,poses=None):
    import numpy as np
    from ...world.geometry import state_at
    states=iter(poses if poses is not None else
                (state_at(world,case,f)['objects'] for f in (0,.25,.5,.75,1)))
    initial_state=next(states)
    colors={e['id']:e['rgba'] for e in world['entities']+case.get('additions',[])}
    changed=set();targets=set(targets)
    for state in states:
        for eid in targets-changed:
            if eid not in initial_state or eid not in state:continue
            initial=initial_state[eid]
            value=state[eid]
            moved=np.linalg.norm(np.subtract(value['position'],initial['position']))>1e-4 or min(
                np.linalg.norm(np.subtract(value['quaternion'],initial['quaternion'])),
                np.linalg.norm(np.add(value['quaternion'],initial['quaternion'])))>1e-4
            # State records only override a material when it actually has a
            # dynamic color; ordinary geometry keeps its declared base color.
            color_changed=not physical and np.linalg.norm(np.subtract(
                value.get('rgba',colors[eid]),initial.get('rgba',colors[eid])))>1e-4
            if moved or color_changed:
                changed.add(eid)
    return changed


def _target_geometry_changed(source, candidate, targets):
    fields = ('vertices', 'indices', 'position', 'quaternion')
    def geometry(world):
        return sorted(digest({k:e.get(k) for k in fields}) for e in world['entities']
                      if any(_matches(e, target) for target in targets))
    return geometry(source) != geometry(candidate)


def _proof_support_connections(source, candidate, case, request):
    """Identify changed support bindings declared by this execution proof."""
    old = {c['id']:c for c in (source.exploration or {}).get('connections', [])}
    new = {c['id']:c for c in (candidate.exploration or {}).get('connections', [])}
    subjects = {s['id'] for s in case.get('motion_subjects', [])}
    allowed = {e['id'] for e in candidate.world['entities']
               if any(_matches(e,t) for t in request['targets'])}
    used = []
    fields = ('mode', 'path', 'contact_entities', 'body_lean_degrees', 'contact_animation')
    for traversal in case.get('connection_traversals', []):
        cid = traversal['connection']
        require(cid in new, 'Proof uses an unknown support connection: '+cid)
        if cid in old and all(new[cid].get(k) == old[cid].get(k) for k in fields):
            continue
        require(traversal['subject'] in subjects, 'Support proof lacks its declared moving subject')
        require(traversal['mode'] == new[cid]['mode'], 'Support proof connection mode differs from the scene')
        require(set(new[cid]['contact_entities']) <= allowed,
                'Proof support connection has contacts outside requested targets: '+cid)
        if cid not in used:
            used.append(cid)
    return [new[cid] for cid in used]


def _proof_targets(source, world, case, request, *, poses=None, support_connections=()):
    """Observe executed effects within the authorized scope, not unchanged support context."""
    from ...proxy.shot_context import target_entities
    targets=target_entities({**world,'entities':world['entities']+case.get('additions',[])},
                           {'environment':[{'targets':request['targets']}]})
    require(all(targets.values()), 'Proof targets missing from built scene')
    if request['kind']=='scene_geometry':
        visible=[name for name in targets if _target_geometry_changed(source,world,[name])]
        contacts={eid for c in support_connections for eid in c['contact_entities']}
        visible += [name for name,ids in targets.items() if name not in visible and contacts.intersection(ids)]
        require(visible, 'Static scene proof has no requested geometry change or used support binding')
    else:
        changed=_proof_target_changes(world,case,{eid for ids in targets.values() for eid in ids},
                                      physical=request['kind']=='scene_physics',poses=poses)
        require(changed, 'Proof has no actual requested target motion or allowed control-state change')
        visible=[name for name,ids in targets.items() if changed.intersection(ids)]
    return visible


def check_proof_visibility(samples, targets, start_s, end_s, request):
    during=[s for s in samples if start_s<=s['time']<=end_s]
    require(len(during)>=2,'Proof action interval has fewer than two visibility samples: '+
            json.dumps({'request':request,'start_s':start_s,'end_s':end_s,
                        'sample_times_s':[s['time'] for s in samples]}))
    hidden=[{'time_s':s['time'],'target':t,'pixels':s['targets'][t]['pixels']}
            for s in during for t in targets if s['targets'][t]['pixels']<8]
    require(not hidden,'Requested target is hidden during the proof action: '+json.dumps(hidden))


def check_subject_assets(source, candidate, requests):
    """Builder assets may implement identities, never authorize additional ones."""
    if not any(r.get('introduced_subjects') is not None for r in requests):
        return  # Frozen requests created before subject manifests omit these declarations.
    from ...contracts.content import planned_subjects
    old = {e['id']: e for e in (getattr(source, 'events', None) or {}).get('events', [])}
    authorized = {r['id']: r['kind'] for request in requests
                  for r in request.get('introduced_subjects', [])}
    for event in (getattr(candidate, 'events', None) or {}).get('events', []):
        require(event['id'] in old or 'introduced_subjects' in event,
                'New event assets must explicitly declare introduced_subjects, including []')
        if 'introduced_subjects' not in event:
            continue
        inherited, _ = planned_subjects({'scene_events': [event['id']]},
                                        {'events': [old[event['id']]]} if event['id'] in old else None)
        allowed = {**{r['id']: r['kind'] for r in inherited}, **authorized}
        require(all(allowed.get(r['id']) == r['kind'] for r in event['introduced_subjects']),
                'Event asset introduces a subject not authorized by Planner')


def validate_candidate(batch, version, requests, delivery):
    """Freeze first, then render full proofs through the normal trusted checker."""
    def progress(phase, **details):
        # Operational progress is mutable; acceptance and rejection records stay
        # separate and immutable. A stalled or failed phase remains identifiable.
        write(version/'validation-progress.json',seal({'at':now(),'phase':phase,**details}))
    progress('scope')
    validate_json(delivery, DELIVERY)
    work = version/'work'
    proof_rows=delivery['proofs']
    require({p['request'] for p in proof_rows}=={r['id'] for r in requests},
            'Every supported request needs execution proof; unknown requests are forbidden')
    proof_paths=[(p['request'],_local(work,p['case'])) for p in proof_rows]
    require(len(proof_paths)==len(set(proof_paths)), 'Duplicate proof case for the same request')
    proof_counts={r['id']:sum(p['request']==r['id'] for p in proof_rows) for r in requests}
    proof_indices=dict.fromkeys(proof_counts,0)
    candidate = load(work/'scene', with_module=False)
    check_scope(batch.scene, candidate, requests)
    contexts = _read_case_inputs(batch, version)
    check_subject_assets(batch.scene, candidate, [
        {**r, 'introduced_subjects':_proof_subjects(r, contexts)}
        if 'introduced_subjects' in r or contexts else r for r in requests])
    # A usable revision must still load its existing calibrated action bindings.
    # Scene loading alone does not inspect this optional production asset.
    from .interaction_recipes import catalog
    catalog(candidate)
    # Compare the actual emitted module against the declared collision world, outside builder control.
    from ...proxy.render import _PageRenderer, page_proxy, motion_world_consistency
    proxy = page_proxy(batch.config['proxy'], candidate.root)
    if (proxy.get('threejs') or {}).get('world'):
        progress('module_consistency')
        gt = candidate.world['source_camera']
        probe = {'camera':{'eye':[[0,gt['eye']],[1,gt['eye']]],
                           'target':[[0,gt['target']],[1,gt['target']]]}}
        with _PageRenderer(candidate.world,probe,version/'module-check',{**proxy,'reuse_browser':False}) as renderer:
            actual = renderer.world_payload(candidate.world)
            consistency = motion_world_consistency(candidate.world,actual)
            expected={e['id']:e for e in candidate.world['entities']}
            require(all(e['id'] in expected and all(e.get(k,default)==expected[e['id']].get(k,default)
                        for k,default in [('scope','observed'),('motion','fixed')]) for e in actual['entities']),
                    'Emitted candidate scope or motion ownership differs from its declared world')
            require(consistency['status']=='PASS' and actual.get('joints',{})==candidate.world.get('joints',{}),
                    'Emitted candidate module differs from its declared geometry or joints')
    progress('rest_pose')
    rest_pose = check_rest_pose(batch,candidate,requests,version)
    frozen = version/'verified'
    progress('freeze')
    if not (frozen/'scene-binding.json').exists():
        binding = freeze(candidate, frozen)
        write_new(frozen/'scene-binding.json',seal(binding))
    binding = sealed(read(frozen/'scene-binding.json'))
    for asset in binding['files'].values(): verify(asset, frozen)
    scene = load(frozen/'inputs/scene', with_module=False)
    check_scope(batch.scene, scene, requests)
    proof_config = frozen/'batch.json'
    if not proof_config.exists():
        write_new(proof_config, seal({'proxy':batch.config['proxy'],'scene':binding,
            'parent_batch':artifact(batch.root/'batch.json'),'purpose':'capability proofs; no user approval'}))
    from . import _render_job
    prepared = []
    for row in proof_rows:
        progress('proof_motion',request=row['request'])
        request = next(r for r in requests if r['id']==row['request'])
        require(0<=row['start_s']<row['end_s']<=batch.config['proxy']['frames']/batch.config['proxy']['fps'],
                'Invalid action proof interval; use the encoded clip duration as the exclusive end')
        case = read(_local(work, row['case']))
        from ...contracts.content import bind as bind_content, read as read_content, FIELDS
        declarations = (_proof_subjects(request, contexts, case.get('case_id'))
                        if 'introduced_subjects' in request or contexts else None)
        if any(cid in contexts for cid in request['case_ids']):
            require(case.get('case_id') in request['case_ids'], 'Repair proof lacks its source case identity')
        if declarations is not None:
            if any(key in case for key in FIELDS):
                content = read_content(case, scene.world, expected=declarations)
            else:
                bind_content(case, scene.world, declarations)
                content = read_content(case, scene.world, expected=declarations)
        else:
            # Older frozen requests omit explicit subject declarations.
            content = read_content(case, scene.world)
        proof_indices[request['id']]+=1
        cid=request['id'] if proof_counts[request['id']]==1 else request['id']+f'-p{proof_indices[request["id"]]:02d}'
        case['case_id'] = cid
        from ...contracts.video_shot import SCHEMA as SHOT_SCHEMA
        case['video_shot']={'schema':SHOT_SCHEMA,'summary':request['intent'],
            'environment':[{'start':row['start_s'],'end':row['end_s'],'description':request['acceptance'],
                            'targets':request['targets']}]}
        folder = f'cases/{cid}/r00';path = frozen/folder/'case.json'
        if path.exists(): require(read(path)==case, 'Proof changed during recovery')
        else: write_new(path,case)
        prepared.append((row, request, case, cid, folder, content, declarations))
    from contextlib import ExitStack
    from .resources import compilation_environment, render_capacity
    jobs = [(str(frozen), cid, folder, None, batch.config['check_every'], None)
            for _, _, _, cid, folder, _, _ in prepared]
    policy = render_capacity(batch.config['render_workers'], len(jobs))
    progress('proof_render', proof_ids=[job[1] for job in jobs], workers=policy['workers'],
             frames=batch.config['proxy']['frames'])
    evidence = []
    with ExitStack() as stack:
        if policy['workers'] > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            stack.enter_context(compilation_environment())
            pool = stack.enter_context(ProcessPoolExecutor(policy['workers'],
                mp_context=multiprocessing.get_context('spawn')))
            results = pool.map(_render_job, jobs)
        else:
            results = map(_render_job, jobs)
        for proof, (issues, error) in zip(prepared, results):
            row, request, case, cid, folder, content, declarations = proof
            require(not error and not issues, 'Capability execution proof failed: '+cid+': '+str(error or issues))
            media = frozen/folder/'render/cases'/cid
            progress('proof_visibility',request=request['id'],proof_id=cid)
            # Use every rendered pose: brief effects can fall between sparse preview samples.
            support_connections = (_proof_support_connections(batch.scene, scene, case, request)
                                   if request['kind']=='scene_geometry' else [])
            visible_targets = _proof_targets(batch.scene.world, scene.world, case, request,
                poses=(frame['entities'] for frame in read(media/'trace.json')),
                support_connections=support_connections)
            samples = read(media/'shot-context.json')['samples']
            check_proof_visibility(samples,visible_targets,row['start_s'],row['end_s'],cid)
            evidence.append({'request':request['id'],'proof_id':cid,'completion':artifact(frozen/folder/'render/completion.json',batch.root),
                             'visibility':artifact(media/'shot-context.json',batch.root),
                             'proof_targets':visible_targets,
                             'support_connections':[c['id'] for c in support_connections],
                             'content_schema':content['schema'],
                             'legacy_content_compatibility': declarations is None or content['compatibility']})
    progress('checks_complete',requests=list(proof_counts),proof_count=len(proof_rows))
    return seal({'at':now(),'scene':binding,'root':str(frozen.relative_to(batch.root)),
        'proofs':evidence,'rest_pose':rest_pose,'render_execution':policy,
        'remodel_scope':[{'request':r['id'],'entities':r.get('remodel_entities',[])} for r in requests],
        'parent_scene':artifact(batch.scene.root/'world.json',batch.root),
        'user_viewed':False,'independent_visual_review':False,'promotion':False})


def advance(batch, agents, *, publish_revision=True):
    from ...agents.ledgered import settle_receipts
    settle_receipts(batch.store)
    state = batch.store.snapshot()
    pending = [r for r in state.get('capability_requests',[]) if r['status']=='PENDING']
    if not pending:
        batch._set('SUBJECTS');return
    attempts = state.get('capability_attempts',[])
    active = attempts[-1] if attempts and attempts[-1]['status']=='BUILDING' else None
    if active is None:
        runnable = {row['status'] for row in state['cases'].values()}
        if 'PLANNED' in runnable or 'COMPILED' in runnable:
            # A scene revision changes shared input. Finish independent work on
            # the current scene before starting it, including after recovery.
            batch._set('SUBJECTS' if 'PLANNED' in runnable else 'RENDER')
            return
    budgets = batch.config['budgets']
    used = sum(k.startswith('scene-build-') for k in state['agent_calls'])
    groups = {r.get('budget_group',r['key']):r.get('budget') for r in pending}
    work_limit = sum(groups.values()) if all(v is not None for v in groups.values()) else None
    keys = [r['key'] for r in pending]
    parent = artifact(batch.scene.root/'world.json', batch.root)
    work_used = 0
    if work_limit is not None and active is None:
        work_used = sum(not set(sealed(read(verify(a['request'],batch.root)))['keys']).isdisjoint(keys)
                        for a in attempts if a.get('request'))
    call_limit,round_limit = budgets.get('builder_calls',0),budgets.get('max_build_rounds')
    if active is None and ((call_limit is not None and used>=call_limit) or
                           (round_limit is not None and len(attempts)>=round_limit) or
                           (work_limit is not None and work_used>=work_limit)):
        findings = '; '.join(dict.fromkeys(r.get('reason','') for r in pending if r.get('reason')))
        _finish(batch, pending, None, 'Scene construction budget or round limit reached. '+findings);return
    # Session, editable files and diagnostics must describe the same repair.
    prior = next((a for a in reversed(attempts) if a is not active), None)
    if prior:
        record = sealed(read(verify(prior['request'], batch.root)))
        if prior['status'] not in ('REJECTED', 'FAILED') or record['keys'] != keys or record['parent'] != parent:
            prior = None
    settings = deepcopy(agents.get('scene_builder') or agents.get('builder') or {})
    require(settings.get('transport'), 'Scene construction needs explicit builder settings')
    if settings['transport'] == 'codex':
        settings.setdefault('effort', 'xhigh')
    if settings['transport']!='fixture':
        require((settings.get('sandbox') or {}).get('kind')=='bubblewrap',
                'Scene construction requires a bubblewrap builder profile')
        settings['sandbox'].update(write_workspace=False,write_subdirs=['scene','proofs'])
    if active is None:
        key = f'scene-build-{len(attempts)+1:03d}'
        version = batch.root/'capabilities'/key
        work = version/'work';work.mkdir(parents=True,exist_ok=True)
        requests = [r['request'] for r in pending]
        seed = batch.scene.root
        findings = []
        if prior:
            candidate = batch.root/'capabilities'/prior['key']/'work/scene'
            if candidate.is_dir():
                seed = candidate
            if prior.get('report'):
                report = read(verify(prior['report'], batch.root))
                findings.append({'key': prior['key'], 'status': prior['status'], 'reason': report.get('reason', '')})
        if not (work/'source-scene').exists():
            shutil.copytree(batch.scene.root,work/'source-scene')
        if not (work/'scene').exists():
            shutil.copytree(seed,work/'scene')
            if seed!=batch.scene.root and (seed.parent/'proofs').is_dir() and not (work/'proofs').exists():
                shutil.copytree(seed.parent/'proofs',work/'proofs')
        (work/'proofs').mkdir(exist_ok=True)
        case_contexts = _case_inputs(batch, requests, work)
        prompt = batch.template('batch/scene-builder').fill(
            requests=json.dumps(requests, ensure_ascii=False),
            proxy=json.dumps(batch.config['proxy']),
            findings=json.dumps(findings, ensure_ascii=False))
        request_path = version/'request.json'
        if state.get('capability_reconsiderations'):
            reconsidered = sealed(read(verify(state['capability_reconsiderations'][-1],batch.root)))
            if reconsidered.get('parent') == parent and any(r['key'] in keys for r in reconsidered['previous_requests']):
                prompt += '\nExplicit reconsideration with verified evidence: '+reconsidered['reason']+'\n'
        if request_path.exists():
            prepared = sealed(read(request_path))
            require(prepared['requests']==requests and prepared['keys']==keys and prepared['parent']==parent,
                    'Prepared capability intent differs from current requests')
        else:
            write_new(request_path,seal({'requests':requests,'keys':keys,'parent':parent,
                'seed_scene':artifact(seed/'world.json',batch.root),'case_contexts':case_contexts,
                'prompt':prompt,'at':now()}))
        active = {'key':key,'status':'BUILDING','request':artifact(version/'request.json',batch.root)}
        with batch.store.transaction() as st:
            st.setdefault('capability_attempts',[]).append(active)
    key = active['key'];version=batch.root/'capabilities'/key;work=version/'work'
    if settings['transport']!='fixture':
        from ...agents.profiles import python_workspace
        settings=python_workspace(settings,work,local_services=True)
    request_record = sealed(read(verify(active['request'],batch.root)))
    folder=batch.root/'calls'/key
    call_row = batch.store.snapshot()['agent_calls'].get(key)
    if call_row and call_row['status'] in ledger.OPEN+('UNCERTAIN',):
        batch._set('BLOCKED',waiting=key+' requires settlement; it will not be resent');return
    if call_row:
        status=call_row['status'];output=read(folder/'output.json') if status=='SUCCEEDED' else None
    else:
        from ...agents.sessions import previous
        persist = settings.get('session_resume', True)
        require(type(persist) is bool, 'session_resume must be boolean')
        resume = previous(batch.root/'calls'/prior['key'], settings) if persist and prior else None
        call = AgentCall(role='scene_builder',system='Implement scene capabilities in the isolated candidate only.',
            prompt=request_record['prompt'],schema=DELIVERY,workdir=work,
            tools='Bash,Read,Write,Edit,Glob,Grep',images=[],workspace=True,
            persist_session=persist,resume_from=resume)
        result = run_charged(batch.store,key,call,settings,folder,stage='BUILD',
            limit=ledger.budget_used(batch.store.snapshot(),'BUILD',ledger='agent_calls')+1,retries=0)
        status,output=result.status,result.output
        if status=='SUCCEEDED' and not (folder/'output.json').exists():write_new(folder/'output.json',output)
    if status not in ('SUCCEEDED','FAILED'):
        batch._set('BLOCKED',waiting=key+' requires settlement; it will not be resent');return
    report_path=version/'acceptance.json'
    if report_path.exists(): report=sealed(read(report_path))
    else:
        technical = status!='SUCCEEDED' or output is None
        unsupported = False
        try:
            require(not technical, 'Builder technical failure')
            try:
                validate_json(output,DELIVERY)
            except ValueError:
                technical=True
                raise
            missing = set(output.get('unsupported', []))
            require(missing<=set(r['id'] for r in request_record['requests']),
                    'Unknown unsupported request ID')
            supported = [r for r in request_record['requests'] if r['id'] not in missing]
            unsupported = not supported
            require(supported, 'Builder reports unsupported capability: '+str(output['summary']))
            report = validate_candidate(batch,version,supported,output)
            report = seal({**{k:v for k,v in report.items() if k!='sha256'},'status':'ACCEPTED',
                'unsupported_requests':sorted(missing), 'builder_summary':output['summary']})
        except (ValueError,OSError,KeyError,TypeError) as error:
            report=seal({'at':now(),'status':'FAILED' if technical else 'REJECTED',
                'failure_kind':'technical' if technical else 'unsupported' if unsupported else 'candidate_validation',
                'reason':str(error)[:4000],'user_viewed':False})
        write_new(report_path,report)
    if publish_revision and report['status']=='ACCEPTED':publish(batch,artifact(report_path,batch.root))
    _finish(batch,[r for r in pending if r['key'] in request_record['keys']],
            artifact(report_path,batch.root) if report['status']=='ACCEPTED' else None,
            report.get('reason',''),attempt=key,report=artifact(report_path,batch.root),
            retry=report['status']!='ACCEPTED' and report.get('failure_kind')!='unsupported',
            unsupported=report.get('unsupported_requests',[]),
            unsupported_reason=report.get('builder_summary',''))


def _finish(batch, pending, accepted, reason, *, attempt=None, report=None, retry=False,
            unsupported=(), unsupported_reason='', revalidation=False):
    keys = {r['key'] for r in pending};ids={cid for r in pending for cid in r['request']['case_ids']}
    with batch.store.transaction() as st:
        for r in st['capability_requests']:
            if r['key'] in keys:
                missing = r['request']['id'] in unsupported
                r.update(status='REJECTED' if missing else 'PENDING' if retry else 'ACCEPTED' if accepted else 'REJECTED',
                         report=report,reason=unsupported_reason if missing else reason)
        if attempt:
            next(a for a in st['capability_attempts'] if a['key']==attempt).update(
                status='ACCEPTED' if accepted else (read(verify(report,batch.root))['status'] if report else 'REJECTED'),report=report)
        if revalidation:st['capability_revalidations'][-1].update(status='ACCEPTED',report=report)
        if accepted:st['active_scene']=accepted
        for cid in ids:
            row=st['cases'][cid]
            if revalidation and (row['status']=='READY' or
                    row.get('plan') and not row.get('proxy_build_waiting_scene')):
                # Accept historical capability evidence without undoing newer case work.
                continue
            missing=[r['request']['id'] for r in pending if r['request']['id'] in unsupported
                     and cid in r['request']['case_ids']]
            row.update(status='CAPABILITY_PENDING' if retry else 'PLAN_REJECTED',problems=[
                'Unsupported requests '+str(missing)+': '+unsupported_reason if missing else
                'New scene capabilities verified; replan against the updated scene inventory.' if accepted else
                'Requested capability was not built: '+reason])
            if accepted and not missing and row.pop('proxy_build_waiting_scene', False):
                row.update(status='PLANNED', proxy_build_repair=True,
                           problems=['Scene revision accepted; recalibrate the proxy against the new inputs.'])
        # Check unaffected work before spending shared repair rounds on an incomplete failure set.
        unfinished = {row['status'] for row in st['cases'].values()}
        stage = 'SUBJECTS' if 'PLANNED' in unfinished else 'RENDER' if 'COMPILED' in unfinished else 'REPLAN'
        st.update(stage='CAPABILITY_BUILD' if retry else stage,waiting=None)
        batch.store.event(st,'SCENE_CAPABILITIES_ACCEPTED' if accepted else 'SCENE_CAPABILITIES_REJECTED',
                          cases=sorted(ids),report=report,reason=reason)
    if accepted:
        batch.scene=load(scene_root(batch),with_module=False);batch._support=None
        from .pipeline import _render_inputs, _worker_compiler
        _worker_compiler.cache_clear();_render_inputs.cache_clear()
