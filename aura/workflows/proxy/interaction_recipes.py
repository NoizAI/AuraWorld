"""Frozen parameter bindings for reusable controlled-action templates.

The planner selects a calibrated binding/segment and authors a fresh camera. The
motion compiler reconstructs the full prerequisite sequence, then samples the chosen
segment; it never accelerates an action to force it into a short clip.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from ...core import artifact,digest,read,require,seal,sealed,verify
from ...scene.events import local_asset
from ...proxy.interactions import compile_interaction,validate,sample

TEMPLATES={
    'seating':{'stages':['approach','prepare','sit','seated'],
               'parameters':['actor','sources','pivot','trajectory','seat']},
    'transfer':{'stages':['approach','grasp','lift','transport','place','release'],
                'parameters':['actor','sources','pivot','trajectory','grips','pickup_s','placed_s']},
    'drive':{'stages':['approach','board','sit','steer','forward','pause','reverse','stop'],
             'parameters':['actor','sources','pivot','trajectory','seat','wheels']}}


def planner_case(case):
    """Project executable recipe payloads to bounded, read-only planning context.

    The stored plan retains every control and contact key. A planner selects a binding
    and authors a camera; repeating its dense execution payload in every repair slot
    adds no editable choices and can exceed transport input limits.
    """
    if case is None:return None
    projected=deepcopy(case)
    # Adopted plans contain server-owned slot metadata, not editable output fields.
    projected.pop('difficulty', None)
    projected.pop('authored_motion', None)
    execution=projected.pop('interaction_execution',None)
    if execution:
        spec=execution['definition'];actor=spec['actor']
        start,end=execution['start_s'],execution['end_s']
        times=np.linspace(start,end,8)
        projected['read_only_recipe_context']={
            'start_state':execution['start_state'],
            'selected_source_interval_s':[start,end],
            'time_scale':execution['time_scale'],
            'actor':{key:actor[key]for key in ('id','height','proxy_mode')if key in actor},
            'actor_authored_root_samples':[{'source_time_s':float(t),
                'position':sample(actor['keys'],t).tolist()}for t in times],
            'source_root_samples':[{'source_time_s':float(t),
                'position':sample(spec['trajectory'],t).tolist()}for t in times],
            'owned_source_count':len(spec['sources']),
            'phases':[p for p in spec['phases']if p['end']>start and p['start']<end]}
    return projected


def catalog(scene):
    production=scene.spec.get('proxy_production') or {};name=production.get('interaction_recipes')
    if not name:return None,[]
    require(name in production.get('assets',[]),'Interaction recipes must freeze as scene assets')
    path=local_asset(scene.root,name);document=sealed(read(path))
    require(document['schema']=='worldharness-interaction-recipes-v1','Unknown interaction recipe contract')
    require(document.get('world_digest')==digest(scene.world),'Interaction calibration belongs to different source geometry')
    rows=document['bindings'];require(len({r['id']for r in rows})==len(rows),'Duplicate interaction binding')
    managed={eid for actor in (getattr(scene,'npcs',None) or {}).get('actors',[])for eid in actor['entities']}
    for row in rows:
        spec=row['definition'];require(row['template']in TEMPLATES and spec['kind']==row['template'],'Unknown interaction template')
        validate(spec,scene.world)
        require(not managed.intersection(spec['sources']),'Interaction recipe conflicts with native ownership')
        require(row['level']in ('program_verified','independent_pass','user_approved'),'Unknown evidence tier')
        for segment in row['segments']:
            require(0<=segment['start_s']<segment['end_s']<=spec['duration_s'],'Invalid interaction segment')
            require(segment.get('start_state'),'Every segment declares its prerequisite start state')
    return path,rows


def choices(batch,slots):
    _,rows=catalog(batch.scene);nominal=batch.config['proxy']['frames']/batch.config['proxy']['fps'];result=[]
    entities={e['id']:e for e in batch.scene.world['entities']}
    for row in rows:
        for segment in row['segments']:
            mode=row['definition']['actor'].get('proxy_mode','articulated-control-v1')
            production=batch.scene.spec.get('proxy_production')or{}
            requested=production.get('person_proxy_mode')
            allowed=production.get('interaction_proxy_modes',[requested]if requested else [])
            if allowed and mode not in allowed:continue
            scale=nominal/(segment['end_s']-segment['start_s'])
            if not 1-1e-8<=scale<=1.5:continue
            matches=[s['id']for s in slots if s['content']==row['content'] and s['viewpoint']=='external'
                     and not s.get('scene_events') and (not s['gt_start'] or segment['start_s']==0)]
            if matches:result.append({'id':row['id']+'@'+segment['id'],'template':row['template'],
                'proxy_mode':mode,'video_action_prompt':segment.get('video_action_prompt',row.get('video_action_prompt','')),
                'intent':row['definition'].get('story',row['definition']['id']),
                'actor':{'id':row['definition']['actor']['id'],'category':row['category'],'height_m':row['definition']['actor']['height']},
                'source_groups':sorted({entities[e].get('parent')or e for e in row['definition']['sources']if e in entities}),
                'parameters':TEMPLATES[row['template']]['parameters'],'stages':TEMPLATES[row['template']]['stages'],
                'slots':matches,'start_state':segment['start_state'],'level':row['level'],
                'duration_s':segment['end_s']-segment['start_s'],'time_scale':scale,
                'camera_reuse':False,'must_recompile_and_check':True})
    return result


def _constructed(batch, planned, slot, previous):
    """Reuse only this case's immutable construction payload; all checks run again."""
    selected = planned['interaction_recipe']
    require(not planned.get('action_recipe') and not any(planned.get(k) for k in
        ('subjects','people','things','parts','scene_events','scene_motion','construction',
         'interaction_execution','interaction_binding')), 'Select the existing action without competing controls')
    candidates = [previous or {}] + list(reversed((previous or {}).get('history', [])))
    for row in candidates:
        binding = row.get('proxy_build_acceptance')
        if not binding: continue
        path = verify(binding, None if Path(binding['path']).is_absolute() else batch.root)
        require(path.is_relative_to(batch.root / 'proxy-builds'), 'Construction reuse belongs to this batch only')
        accepted = sealed(read(path))
        evidence = sealed(read(verify(accepted['evidence'])))
        source = read(verify(evidence['plan']))
        if source.get('interaction_recipe') != selected: continue
        task = read(verify(accepted['goal']))
        require(task['case'] == slot['id'] and all(source[k] == slot[k]
            for k in ('id','content','viewpoint','gt_start')), 'Construction reuse changes its assigned case')
        bound = source['interaction_binding']
        verify(bound, None if Path(bound['path']).is_absolute() else batch.root)
        # Geometry is resolved from prepared variants and validated by compile_selected.
        # This is a repair input, not a new PASS or admission to the shared library.
        return {**planned, **{k:deepcopy(source[k]) for k in
            ('subjects','things','interaction_binding','interaction_execution')}}
    raise ValueError('No accepted construction binding for this case and recipe')


def apply(batch,planned,slot,*,previous=None):
    if planned.get('action_recipe_binding') and planned.get('interaction_execution'):
        from ...core import verify
        binding=planned['action_recipe_binding']
        record=sealed(read(verify(binding,batch.root)))
        expected=deepcopy(record['actions'].get('interaction_execution'))
        require(expected is not None,'Action library does not contain this interaction')
        expected['time_scale']*=planned['action_time_scale']
        require(planned['interaction_binding']==binding and planned['interaction_execution']==expected,
                'Resolved interaction differs from its frozen action-library evidence')
        return planned
    selected=planned.get('interaction_recipe')
    if not selected:
        require(not planned.get('interaction_execution'),'Only a frozen recipe may supply interaction execution')
        return planned
    if selected.startswith('constructed:'):
        return _constructed(batch, planned, slot, previous)
    require(not planned.get('action_recipe') and not any(planned.get(k)for k in ('subjects','people','things','parts','scene_events','scene_motion')),
            'Select one recipe without competing subject/action controllers')
    choice=next((c for c in choices(batch,[slot])if c['id']==selected),None);require(choice,'Interaction recipe is incompatible with this slot, duration or start state')
    path,rows=catalog(batch.scene);rid,sid=selected.rsplit('@',1);row=next(r for r in rows if r['id']==rid);segment=next(s for s in row['segments']if s['id']==sid)
    definition=deepcopy(row['definition']);definition.pop('camera',None);actor=definition['actor']
    subject={'id':actor['id'],'kind':'person','category':row['category'],'description':row['description'],
             'size_m':[.5,.3,actor['height']]}
    return {**planned,'subjects':[subject],'interaction_binding':artifact(path,batch.root),
            'interaction_execution':{'definition':definition,'start_s':segment['start_s'],'end_s':segment['end_s'],
                'time_scale':choice['time_scale'],'start_state':segment['start_state'],'video_action_prompt':segment.get('video_action_prompt',row.get('video_action_prompt',''))}}


def _scale(spec,factor):
    out=deepcopy(spec);out['duration_s']*=factor
    collections=[out['actor']['keys'],out['trajectory']]+list(out['actor'].get('feet_keys',{}).values())
    collections += list(out.get('joint_controls',{}).values())
    collections += [w['steer_keys']for w in out.get('wheels',[])if w.get('steer_keys')]
    for keys in collections:
        for key in keys:key['t']*=factor
    for p in out['phases']:p['start']*=factor;p['end']*=factor
    for g in out.get('grips',[]):g['start']*=factor;g['end']*=factor
    for k in ('pickup_s','placed_s'):
        if k in out:out[k]*=factor
    for k in ('sit_start','sit_end','drive_start'):
        if k in out.get('seat',{}):out['seat'][k]*=factor
    return out


def compile_selected(compiler,case,planned,subjects,centres):
    execution=planned.get('interaction_execution')
    if not execution:return
    require(planned.get('interaction_binding'),'Unbound interaction execution')
    spec=_scale(execution['definition'],execution['time_scale']);actor=spec['actor']['id']
    require(actor in subjects and abs(subjects[actor]['size_m'][2]-spec['actor']['height'])<.01,
            'Interaction metric actor differs from pinned subject')
    if subjects[actor].get('rgba'):
        spec['actor']['rgba'] = list(subjects[actor]['rgba'])
    temporary={'additions':[],'entity_tracks':{},'motion_subjects':[],'action_events':[]}
    colour = {'rgba': subjects[actor]['rgba']} if subjects[actor].get('rgba') else {}
    local = {e['id']: e for e in case.get('additions', [])}
    resting = {t['subject'] for t in planned.get('things', []) if t['mode'] == 'rest'}
    owned_local = {eid for eid in spec['sources'] if eid in local}
    require(all(local[eid].get('motion_subject') in resting for eid in owned_local),
            'Interaction can take ownership only of resting case subjects')
    # A subject asset is one rigid body, even when its proxy has several meshes.
    for sid in {local[eid]['motion_subject'] for eid in owned_local}:
        require({eid for eid, e in local.items() if e.get('motion_subject') == sid} <= owned_local,
                'Interaction must own every component of a case subject')
    world = {**compiler.world, 'entities': compiler.world['entities'] + case.get('additions', [])}
    compile_interaction(world,temporary,spec,fps=compiler.fps,compile_camera=False,**colour)
    first=round(execution['start_s']*execution['time_scale']*compiler.fps);count=compiler.frames
    total=len(temporary['interaction_records'][0]['actor_frames']);require(first+count<=total,'Segment exceeds reconstructed prerequisite sequence')
    require(not (set(case['entity_tracks']) - owned_local).intersection(temporary['entity_tracks']),
            'Interaction track ownership conflict')
    for eid,track in temporary['entity_tracks'].items():track.update(times=np.linspace(0,1,count).tolist(),poses=track['poses'][first:first+count])
    offset=first/compiler.fps
    from ...world.geometry import interpolate
    for name,track in temporary.get('joints',{}).items():
        require(name not in case.get('joints',{}),'Interaction has competing joint ownership')
        case.setdefault('joints',{})[name]=[[float(t),float(interpolate(track,(offset+i/compiler.fps)/spec['duration_s']))]
            for i,t in enumerate(np.linspace(0,1,count))]
    for name,row in temporary['scene_subjects'].items():
        row['frames']=row['frames'][first:first+count];p=np.array([r['position']for r in row['frames']]);row['displacement_m']=float(np.linalg.norm(p[-1]-p[0]));row['path_length_m']=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum());centres[name]=p.tolist()
    record=temporary['interaction_records'][0];record.pop('sha256',None)
    record.update(frames=count,source_offset_s=offset,start_state=execution['start_state'],actor_frames=record['actor_frames'][first:first+count])
    for field in ('rolling_angles_deg','steering_angles_deg'):
        record[field]={eid:values[first:first+count]for eid,values in record[field].items()}
    temporary['interaction_records']=[seal(record)]
    events=[]
    last_sample=offset+(count-1)/compiler.fps
    for phase in spec['phases']:
        if phase['end']>offset and phase['start']<=last_sample:
            events.append({'kind':'interaction_phase','subject':actor,'action':spec['id'],'phase':phase['state'],'time':max(0,phase['start']-offset)})
    temporary['action_events']=events
    for key in ('additions','motion_subjects','action_events','interaction_records'):case.setdefault(key,[]).extend(temporary[key])
    for key in ('entity_tracks','scene_subjects','held_contacts','collision_proxies'):case.setdefault(key,{}).update(temporary.get(key,{}))
    case.update(motion_spec_digest=temporary['motion_spec_digest'],subject_metadata=temporary['subject_metadata'])
    case['interaction_recipe']={'id':planned['interaction_recipe'],'binding':planned['interaction_binding'],'start_state':execution['start_state'],'time_scale':execution['time_scale'],'source_offset_s':offset}
    # Recipe prose is planning guidance, retained in the selected execution/binding record.
    # The planner's story owns the VIDEO narrative; never append another story as appearance.
    centres[actor]=[p['position']for p in temporary['entity_tracks'][actor+'-body']['poses']]
    for sid in {local[eid]['motion_subject'] for eid in owned_local}:
        centres[sid] = compiler._centre(case, sid)
