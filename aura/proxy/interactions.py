"""Metric articulated manipulation and mounted motion over original world assemblies.

The scene owns identifiers, contact anchors and timing. This module owns interpolation,
fixed-length limbs, rigid ownership and checks against the poses actually rendered.
"""
from copy import deepcopy
import math
import numpy as np

from ..core import digest, require, seal
from ..world.geometry import primitive, rotate, axisquat, multiply
from ..world.support import Support


def sample(keys, t, field='position'):
    require(len(keys)>=2 and all(a['t']<b['t'] for a,b in zip(keys,keys[1:])), 'Interaction keys must increase')
    a,b=next(((a,b)for a,b in zip(keys,keys[1:])if a['t']<=t<=b['t']),
             (keys[0],keys[1])if t<keys[0]['t'] else (keys[-2],keys[-1]))
    u=float(np.clip((t-a['t'])/(b['t']-a['t']),0,1))
    return np.asarray(a.get(field,0),float)*(1-u)+np.asarray(b.get(field,0),float)*u


def ramp(t,a,b):
    require(b>a,'Interaction phase needs positive duration')
    u=float(np.clip((t-a)/(b-a),0,1));return u*u*(3-2*u)


def align_z(delta):
    d=np.asarray(delta,float);d/=np.linalg.norm(d)
    radial=float(np.linalg.norm(d[:2]))
    if radial<1e-12:return [1.,0.,0.,0.] if d[2]<0 else [0.,0.,0.,1.]
    half=.5*math.atan2(radial,float(d[2]));scale=math.sin(half)/radial
    return [-d[1]*scale,d[0]*scale,0.,math.cos(half)]


def joint(a,b,l1,l2,bend):
    a,b=np.asarray(a,float),np.asarray(b,float);v=b-a;d=float(np.linalg.norm(v))
    require(abs(l1-l2)+1e-6<d<=l1+l2+1e-6,'Interaction limb target is unreachable')
    axis=v/d;x=(l1*l1-l2*l2+d*d)/(2*d);h=math.sqrt(max(0,l1*l1-x*x))
    direction=np.asarray(bend,float)-axis*np.dot(axis,bend)
    if np.linalg.norm(direction)<1e-6:direction=np.cross(axis,[1,0,0])
    return a+axis*x+direction/np.linalg.norm(direction)*h


def world_point(point,pivot,position,yaw):
    return np.asarray(position)+rotate(axisquat([0,0,1],float(yaw)),[np.asarray(point)-pivot])[0]


def completion_entities(spec):
    result=[]
    for row in spec.get('completion_entities',[]):
        entity=primitive(row['shape'],row['id'],row['position'],row['size'],row['rgba'],scope='declared_completion')
        if 'quaternion' in row:entity['quaternion']=row['quaternion']
        entity['role']='environment_fixture'
        result.append(entity)
    return result


def validate(spec,world):
    from ..contracts.interaction import schema
    from ..contracts import validate_json
    require(isinstance(spec,dict),'Interaction must be an object')
    validate_json(spec,schema(spec.get('kind')))
    entities={e['id']:e for e in world['entities']};extra=completion_entities(spec)
    require(not entities.keys()&{e['id']for e in extra},'Interaction completion duplicates original geometry')
    entities.update({e['id']:e for e in extra});ids=spec['sources'];actor=spec['actor']
    require(spec.get('execution_enabled',True),'Builder disabled this interaction')
    require(spec['kind'] in ('transfer','drive','seating') and spec['id'] and 2<=spec['duration_s']<=60,'Invalid interaction kind or duration')
    require(ids and len(ids)==len(set(ids)) and set(ids)<=entities.keys(),'Interaction must own exact original members once')
    require(.5<=actor['height']<=2.5 and actor['id'] not in entities,'Invalid introduced interaction actor')
    require(actor.get('proxy_mode')in (None,'articulated-control-v1','coarse-v1','coarse-jointed-v1'),'Unknown interaction person mode')
    if actor.get('proxy_mode')=='coarse-jointed-v1':
        require(all(np.isfinite(k.get('body_lean_deg',0)) and abs(k.get('body_lean_deg',0))<=60 and 'bend_deg'not in k for k in actor['keys']),
                'Jointed coarse torso lean must be finite, within60degrees and unambiguous')
        color=np.asarray(actor.get('rgba',[.435,.482,.533,1]),float)
        require(color.shape==(4,) and np.isfinite(color).all() and ((color>=0)&(color<=1)).all(),'Invalid jointed coarse color')
    if actor.get('proxy_mode')=='coarse-v1':
        require(not actor.get('feet_keys') and not any('pelvis_offset'in k or 'bend_deg'in k for k in actor['keys']),
                'Coarse bindings cannot reuse articulated foot or pelvis controls')
    for keys in [actor['keys'],spec['trajectory']]+([spec['camera']]if spec.get('camera')else []):
        require(len(keys)>=2 and keys[0]['t']==0 and keys[-1]['t']>=spec['duration_s']-1/24,'Interaction keys must span the clip')
        require(all(a['t']<b['t']for a,b in zip(keys,keys[1:])),'Interaction keys must increase')
        for k in keys:
            for name in ('position','eye','look'):
                if name in k:require(np.asarray(k[name]).shape==(3,) and np.isfinite(k[name]).all(),'Invalid interaction coordinates')
    require(np.linalg.norm(np.asarray(spec['trajectory'][0]['position'])-spec['pivot'])<1e-6 and abs(spec['trajectory'][0].get('yaw',0))<1e-6,'Interaction must preserve the original initial pose')
    if spec['kind']=='transfer':
        require(type(spec.get('hold_at_end',False)) is bool,'Invalid transfer end state')
        require(0<spec['pickup_s']<spec['placed_s']<=spec['duration_s'] and
                (spec.get('hold_at_end') or spec['placed_s']<spec['duration_s']),
                'Invalid transfer phase order')
        for grip in spec['grips']:
            require(grip['side'] in ('left','right') and 0<grip['start']<grip['end']<spec['duration_s'],'Invalid grasp interval')
    elif spec['kind']=='seating':
        from .seating import validate as validate_seating
        validate_seating(spec, {**world, 'entities': list(entities.values())})
    else:
        require(all(abs(k.get('yaw',0))<1e-6 for k in spec['trajectory']),'Mounted rolling calibration requires straight rigid heading')
        seat=spec['seat'];require(seat['entity']in ids and 0<=seat['sit_start']<seat['sit_end']<=seat['drive_start']<spec['duration_s'],'Mounted motion requires completed boarding before drive')
        require(set(seat['contacts']+seat['hand_contacts']+seat['foot_contacts'])<=set(ids),'Mounted contacts must belong to controlled assembly')
        require(len(spec['wheels'])>=2,'Mounted rolling motion needs calibrated rolling groups')
        owned=set()
        for w in spec['wheels']:
            require(w['sources'] and set(w['sources'])<=set(ids) and not owned.intersection(w['sources']),'Rolling ownership overlaps')
            require(abs(np.linalg.norm(w['axis'])-1)<1e-4 and w['radius']>0,'Invalid rolling calibration');owned.update(w['sources'])
    from .control_states import validate_joint_tracks
    validate_joint_tracks(spec,world)
    return spec


def compile_interaction(world,case,spec,*,fps=24,rgba=(.72,.73,.7,1),compile_camera=True):
    """Append one controlled original assembly and its introduced articulated operator."""
    validate(spec,world);spec=deepcopy(spec);extra=completion_entities(spec)
    for name,keys in spec.get('joint_controls',{}).items():
        require(name not in case.get('joints',{}),'Interaction has competing joint ownership')
        case.setdefault('joints',{})[name]=[[k['t']/spec['duration_s'],k['value']] for k in keys]
    case.setdefault('additions',[]).extend(extra)
    all_entities=world['entities']+extra
    count=round(spec['duration_s']*fps);times=np.arange(count)/fps
    actor=spec['actor'];name=actor['id'];h=actor['height'];pivot=np.asarray(spec['pivot']);members={e['id']:e for e in all_entities if e['id']in spec['sources']}
    require(not set(members)&set(case.get('entity_tracks',{})),'Interaction conflicts with existing track ownership')
    require(not any(e.get('parent')==name for e in case.get('additions',[])),'Interaction actor already exists')
    terrain=Support({**world,'entities':[e for e in all_entities if spec['kind']=='drive' or e['id']not in members]})
    positions=[sample(spec['trajectory'],t)for t in times];yaws=[float(sample(spec['trajectory'],t,'yaw'))for t in times]
    wheel={eid:w for w in spec.get('wheels',[])for eid in w['sources']}
    case.setdefault('collision_proxies',{}).update({eid:{'shape':'convex'}for eid in wheel})
    wheel_angles={};steering={}
    for w in spec.get('wheels',[]):
        angles=[float(sample(w['steer_keys'],t,'angle')) if w.get('steer_keys') else 0. for t in times]
        distance=[0.]
        for i in range(1,count):
            axle=rotate(axisquat([0,0,1],angles[i]),[w['axis']])[0]
            direction=np.cross(axle,[0,0,1]);direction/=np.linalg.norm(direction)
            delta=positions[i]-positions[i-1]
            require(abs(np.dot(delta,axle))<.002,'Rolling assembly slips sideways')
            require(np.linalg.norm(delta)<1e-7 or abs(angles[i]-angles[i-1])<1e-6,'Steering must settle before rolling')
            distance.append(distance[-1]+float(np.dot(delta,direction)))
        for eid in w['sources']:
            wheel_angles[eid]=np.degrees(np.asarray(distance)/w['radius']);steering[eid]=angles
    for eid,e in members.items():
        poses=[]
        for i,(position,yaw)in enumerate(zip(positions,yaws)):
            q=axisquat([0,0,1],yaw);point=np.asarray(e['position']);local_q=e.get('quaternion',[0,0,0,1])
            if eid in wheel:
                w=wheel[eid];steer=axisquat([0,0,1],steering[eid][i])
                axle=rotate(steer,[w['axis']])[0];turn=multiply(axisquat(axle,float(wheel_angles[eid][i])),steer)
                point=np.asarray(w['pivot'])+rotate(turn,[point-w['pivot']])[0];local_q=multiply(turn,local_q)
            poses.append({'position':world_point(point,pivot,position,yaw).tolist(),'quaternion':multiply(q,local_q),'exists':True})
        case.setdefault('entity_tracks',{})[eid]={'times':np.linspace(0,1,count).tolist(),'poses':poses}
    case.setdefault('scene_subjects',{})[spec['id']]={'kind':'assembly','motion_source':'interaction','entities':list(members),
        'displacement_m':float(np.linalg.norm(positions[-1]-positions[0])),'path_length_m':float(sum(np.linalg.norm(b-a)for a,b in zip(positions,positions[1:]))),
        'frames':[{'position':p.tolist(),'quaternion':axisquat([0,0,1],y),'activity':'controlled','world_time_s':float(t)}for p,y,t in zip(positions,yaws,times)]}
    if actor.get('proxy_mode')=='coarse-v1':
        rows=_coarse_operator(case,spec,times,positions,yaws,actor.get('rgba',rgba),terrain=terrain)
        record=seal({'schema':'worldharness-interaction-record-v1','definition':spec,'source_hashes':{eid:digest(e)for eid,e in members.items()},'actor_frames':rows,'frames':count,'fps':fps,'rolling_angles_deg':{eid:values.tolist()for eid,values in wheel_angles.items()},'steering_angles_deg':steering,'control_mode':'coarse-v1','fine_contact_assessed':False})
        case.setdefault('interaction_records',[]).append(record)
        case['subject_metadata']={'root':name,'height_reference':h,'kind':'person'};case['motion_spec_digest']=digest(spec)
        case.setdefault('motion_subjects',[]).append({'id':name,'group':name,'kind':'articulated_person','height_reference':h})
        if compile_camera:
            keys=spec['camera'];case['camera']={'eye':[[k['t']/spec['duration_s'],k['eye']]for k in keys],'target':[[k['t']/spec['duration_s'],k['look']]for k in keys],'fov':keys[0]['fov'],'fov_track':[[k['t']/spec['duration_s'],k['fov']]for k in keys]}
        case['description']=spec.get('story',case.get('description',''));case.setdefault('action_events',[]).extend({'kind':'interaction_phase','subject':name,'action':spec['id'],'phase':p['state'],'time':p['start']}for p in spec['phases'])
        return record
    jointed=actor.get('proxy_mode')=='coarse-jointed-v1'
    if jointed:rgba=actor.get('rgba',[.435,.482,.533,1])
    definitions={};tracks={};rows=[];held=case.setdefault('held_contacts',{});own_ids=[]
    def part(label,shape,size,color,group=None):
        eid=name+'-'+label;entity=primitive(shape,eid,[0,0,0],size,color,scope='declared_completion');entity.update(parent=name,motion_subject=name)
        if group:entity['collision_group']=group
        definitions[eid]=entity;tracks[eid]=[];own_ids.append(eid);return eid
    part('body','box',[.25*h,.16*h,(.46 if jointed else .36)*h],rgba);part('head','sphere',[.14*h]*3,rgba if jointed else [.62,.55,.48,1])
    if not jointed:part('cap','sphere',[.15*h,.15*h,.055*h],[.8,.81,.78,1])
    for side in ('left','right'):
        for label,length,radius in [('upper-arm',.18,.035),('forearm',.17,.03),('thigh',.245,.04),('shin',.245,.032)]:
            group=name+'-'+side+'-contact' if label=='forearm' else None
            part(side+'-'+label,'cylinder',[2*radius*h,2*radius*h,length*h],rgba if jointed or 'arm'in label else [.25,.34,.44,1],group)
        part(side+'-hand','box',[.055*h,.018*h,.085*h],rgba if jointed else [.62,.55,.48,1],name+'-'+side+'-contact')
        part(side+'-foot','box',[.09*h,.16*h,(.04 if jointed else .045)*h],rgba if jointed else [.25,.28,.3,1],name+'-'+side+'-support')
    def pose(label,p,q=(0,0,0,1)):
        tracks[name+'-'+label].append({'position':np.asarray(p).tolist(),'quaternion':list(q),'exists':True})
    def segment(label,a,b):pose(label,(a+b)/2,align_z(b-a))
    travelled=0.;last_root=None;max_reach=0.;seat_slip=0.
    for i,t in enumerate(times):
        root=sample(actor['keys'],t);yaw=float(sample(actor['keys'],t,'yaw'));seat=spec.get('seat');blend=ramp(t,seat['sit_start'],seat['sit_end'])if seat else 0.
        position,assembly_yaw=positions[i],yaws[i]
        if seat and t>=seat['sit_end']:
            root=world_point([*seat['point'][:2],seat['foot_level_z']],pivot,position,assembly_yaw);yaw=seat['yaw']+assembly_yaw
        q=axisquat([0,0,1],-yaw);forward=rotate(q,[[0,1,0]])[0];lateral=rotate(q,[[1,0,0]])[0]
        hip=root+[0,0,.49*h]+sample(actor['keys'],t,'pelvis_offset')
        if seat:
            seated_hip=world_point(seat['point'],pivot,position,assembly_yaw)+[0,0,.04*h]
            hip=hip*(1-blend)+seated_hip*blend
            if blend==1:seat_slip=max(seat_slip,float(np.linalg.norm(hip-seated_hip)))
        # Alternating planted feet on different support levels require knee flexion.
        # Lower the pelvis within the metric leg reach rather than stretching either leg.
        crouch=0.
        if actor.get('feet_keys'):
            limits=[]
            for j,(side,sign) in enumerate((('left',-1),('right',1))):
                sole=sample(actor['feet_keys'][side],t)+[0,0,.025*h]
                if seat:sole=sole*(1-blend)+(world_point(seat['feet'][j],pivot,position,assembly_yaw)+[0,0,.025*h])*blend
                hip_side=hip+lateral*sign*.075*h;horizontal=float(np.linalg.norm((sole-hip_side)[:2]))
                require(horizontal<.49*h,'Boarding step exceeds metric leg reach')
                limits.append(sole[2]+math.sqrt((.49*h-.001)**2-horizontal**2))
            crouch=max(0.,float(hip[2]-min(limits)));require(crouch<=.35,'Boarding requires an implausible pelvis drop')
            hip[2]-=crouch
        bend=float(sample(actor['keys'],t,'body_lean_deg'if jointed else 'bend_deg'));torso_q=multiply(q,axisquat([1,0,0],-bend))
        up=rotate(torso_q,[[0,0,1]])[0];pose('body',hip+up*(.14 if jointed else .20)*h,torso_q);pose('head',hip+up*.44*h,torso_q)
        if not jointed:pose('cap',hip+up*.505*h,torso_q)
        if last_root is not None:travelled+=float(np.linalg.norm((root-last_root)[:2]))*(1-blend)
        speed=0 if last_root is None else float(np.linalg.norm((root-last_root)[:2]))*fps
        step=min(.18*h,speed*.12)*(1-blend);phase=2*math.pi*travelled/(.8*h)
        hands={};feet={}
        for j,(side,sign)in enumerate([('left',-1),('right',1)]):
            offset=math.sin(phase+j*math.pi)*step
            foot=root+lateral*sign*.075*h+forward*offset;floor=terrain.ground(*foot[:2],near=root[2])
            if floor is None:floor=root[2]
            foot[2]=floor+.025*h+max(0,math.cos(phase+j*math.pi))*step*.22
            if actor.get('feet_keys',{}).get(side):
                foot=sample(actor['feet_keys'][side],t)+[0,0,.025*h]
            if seat:
                target=world_point(seat['feet'][j],pivot,position,assembly_yaw)+[0,0,.025*h];foot=foot*(1-blend)+target*blend
            ankle=foot.copy();hip_side=hip+lateral*sign*.075*h
            knee=joint(hip_side,ankle,.245*h,.245*h,forward+(lateral*sign*.6*(1-blend)if jointed else 0))
            segment(side+'-thigh',hip_side,knee);segment(side+'-shin',knee,ankle);pose(side+'-foot',foot-[0,0,.005*h],q);feet[side]=foot.tolist()
            shoulder=hip+up*.30*h+lateral*sign*.15*h
            hand=(hip+lateral*sign*.15*h+forward*.08*h+up*.10*h if jointed
                  else shoulder+forward*.05*h-[0,0,.31*h])
            for grip in spec.get('grips',[]):
                if grip['side']!=side:continue
                weight=ramp(t,max(0,grip['start']-.9),grip['start'])*(1-ramp(t,grip['end'],min(spec['duration_s'],grip['end']+.9)))
                target=world_point(grip['point'],pivot,position,assembly_yaw);hand=hand*(1-weight)+target*weight
            if seat:
                target=world_point(seat['hands'][j],pivot,position,assembly_yaw);hand=hand*(1-blend)+target*blend
            max_reach=max(max_reach,float(np.linalg.norm(hand-shoulder)));elbow=joint(shoulder,hand,.18*h,.17*h,(-forward if actor.get('elbow_pole')=='away' else forward)-lateral*sign*.2)
            segment(side+'-upper-arm',shoulder,elbow);segment(side+'-forearm',elbow,hand);pose(side+'-hand',hand,q);hands[side]=hand.tolist()
            contact=name+'-'+side+'-contact';support_group=name+'-'+side+'-support'
            anchors=spec.get('grip_entities',{}).get(side)
            anchors=[anchors] if isinstance(anchors,str) else anchors
            held[contact]=own_ids+(seat['hand_contacts']if seat else (anchors or (list(members) if any(g['side']==side for g in spec.get('grips',[])) else [])));held[support_group]=own_ids+(seat['foot_contacts']if seat else [])
        if seat:held[name]=list(seat['contacts'])
        rows.append({'time':float(t),'root':root.tolist(),'hip':hip.tolist(),'yaw':yaw,'seated':blend,'boarding_crouch_m':crouch,'hands':hands,'feet':feet,
                     **({'body_lean_deg':bend,'body_position':(hip+up*.14*h).tolist(),'body_quaternion':torso_q}if jointed else {})})
        last_root=root
    for eid,e in definitions.items():
        e.update(position=tracks[eid][0]['position'],quaternion=tracks[eid][0]['quaternion']);case.setdefault('additions',[]).append(e);case['entity_tracks'][eid]={'times':np.linspace(0,1,count).tolist(),'poses':tracks[eid]}
    # Contact groups belong to one person; self adjacency is not an environment collision.
    for group in (name,*[name+'-'+s+'-'+k for s in ('left','right')for k in ('contact','support')]):held.setdefault(group,[]).extend(own_ids)
    touching=[eid for eid in own_ids if any(word in eid for word in ('-hand','-forearm','-foot')) or (spec['kind']=='drive' and eid.endswith('-body'))]
    held[spec['id']]=touching
    case.setdefault('motion_subjects',[]).append({'id':name,'group':name,'kind':'articulated_control'})
    case['subject_metadata']={'root':name,'height_reference':h,'kind':'person'}
    case['motion_spec_digest']=digest(spec)
    record=seal({'schema':'worldharness-interaction-record-v1','definition':spec,'source_hashes':{eid:digest(e)for eid,e in members.items()},'actor_frames':rows,'frames':count,'fps':fps,'rolling_angles_deg':{eid:values.tolist() for eid,values in wheel_angles.items()},'steering_angles_deg':steering,'maximum_arm_reach_m':max_reach,'seat_slip_m':seat_slip,
                 **({'control_mode':'coarse-jointed-v1','fine_contact_assessed':True}if jointed else {})})
    case.setdefault('interaction_records',[]).append(record)
    if compile_camera:
        require(spec.get('camera'),'Standalone interaction compilation needs a camera')
        keys=spec['camera'];case['camera']={'eye':[[k['t']/spec['duration_s'],k['eye']]for k in keys],'target':[[k['t']/spec['duration_s'],k['look']]for k in keys],'fov':keys[0]['fov'],'fov_track':[[k['t']/spec['duration_s'],k['fov']]for k in keys]}
    case['description']=spec.get('story',case.get('description',''));case.setdefault('action_events',[]).extend({'kind':'interaction_phase','subject':name,'action':spec['id'],'phase':p['state'],'time':p['start']} for p in spec['phases'])
    return record


def _coarse_operator(case,spec,times,positions,yaws,rgba,*,terrain=None):
    """Reuse the standard coarse figure and its static seated preset; no IK solver."""
    if spec['kind']=='seating':
        from .seating import operator
        return operator(case,spec,times,positions,yaws,rgba,terrain=terrain)
    from .motion.compiler import _coarse_person
    actor=spec['actor'];name=actor['id'];h=actor['height'];seat=spec.get('seat');pivot=np.asarray(spec['pivot']);controls=[]
    for t,p,yaw in zip(times,positions,yaws):
        root=sample(actor['keys'],t);heading=float(sample(actor['keys'],t,'yaw'))
        if seat and t>=seat['sit_start']:
            weight=ramp(t,seat['sit_start'],seat['sit_end']);root=root*(1-weight)+world_point([*seat['point'][:2],seat['foot_level_z']],pivot,p,yaw)*weight
            heading=heading*(1-weight)+(seat['yaw']+yaw)*weight
        q=axisquat([0,0,1],-heading);forward=rotate(q,[[0,1,0]])[0];lateral=rotate(q,[[1,0,0]])[0]
        row={'time':float(t),'position':root.tolist(),'yaw':-heading,'body_lean_deg':float(sample(actor['keys'],t,'body_lean_deg'))}
        for side,sign in (('left',-1),('right',1)):
            target=root+lateral*sign*.15*h+forward*.05*h+[0,0,.46*h]
            for g in spec.get('grips',[]):
                if g['side']==side:
                    weight=ramp(t,max(0,g['start']-.8),g['start'])*(1-ramp(t,g['end'],min(spec['duration_s'],g['end']+.8)))
                    target=target*(1-weight)+world_point(g['point'],pivot,p,yaw)*weight
            row[side+'_hand']=target.tolist()
        controls.append(row)
    person={'id':name,'height':h,'width_scale':actor.get('width_scale',1.),
            'position':controls[0]['position'],'controls':controls,'rgba':rgba,'swing':False,
            **({'gait':{'profile':'planted-v1' if any(abs(c.get('body_lean_deg',0))>1e-8 for c in controls) else 'simple-supported-v1'}} if spec['kind']=='transfer' else {})}
    entities,tracks,rig,checks,_=_coarse_person(person,len(times),1/(times[1]-times[0]),terrain=terrain.tris if terrain is not None else None)
    require(all(c['status']=='PASS'for c in checks),'Coarse root motion failed')
    if seat:
        static={**person,'position':[0,0,0],'seat_height_m':seat['point'][2]-seat['foot_level_z'],'controls':[{'time':0,'position':[0,0,0],'yaw':-seat['yaw'],'left_hand':[0,0,.5],'right_hand':[0,0,.5]},{'time':1,'position':[0,0,0],'yaw':-seat['yaw'],'left_hand':[0,0,.5],'right_hand':[0,0,.5]}]}
        sitting,poses,_,_,_=_coarse_person(static,2,1)
        definitions={e['id']:e for e in entities}
        for e in sitting:
            if e['id']not in definitions:entities.append(e);definitions[e['id']]=e;tracks[e['id']]=[deepcopy(poses[e['id']][0])for _ in times]
        for i,(t,p,yaw)in enumerate(zip(times,positions,yaws)):
            weight=ramp(t,seat['sit_start'],seat['sit_end']);floor_root=world_point([*seat['point'][:2],seat['foot_level_z']],pivot,p,yaw)
            for e in entities:
                eid=e['id'];standing=tracks[eid][i]
                if eid not in poses:standing['exists']=weight<.5;continue
                target=deepcopy(poses[eid][0]);target['position']=(np.asarray(target['position'])+floor_root).tolist()
                if eid.endswith('-arm'):
                    side='left'if '-left-'in eid else 'right';j=0 if side=='left'else 1
                    shoulder=floor_root+[0,0,seat['point'][2]-seat['foot_level_z']+.03+.36*h]+rotate(axisquat([0,0,1],-seat['yaw']),[[(-1 if side=='left'else 1)*.15*h,0,0]])[0]
                    delta=world_point(seat['hands'][j],pivot,p,yaw)-shoulder;target.update(position=(shoulder+delta/np.linalg.norm(delta)*.15*h).tolist(),quaternion=align_z(delta))
                if eid.endswith(('-thigh','-shin')):
                    standing['exists']=weight>=.5
                    if weight>=.5:standing.update(target)
                else:
                    standing['position']=(np.asarray(standing['position'])*(1-weight)+np.asarray(target['position'])*weight).tolist()
                    qa=np.asarray(standing['quaternion']);qb=np.asarray(target['quaternion']);qb*=1 if qa@qb>=0 else -1;q=qa*(1-weight)+qb*weight;standing['quaternion']=(q/np.linalg.norm(q)).tolist()
    own=[e['id']for e in entities];held=case.setdefault('held_contacts',{});rows=[]
    for e in entities:
        label=e['id'].removeprefix(name+'-');group=name+'-'+label if label.endswith('arm')or label in ('left-leg','right-leg','left-thigh','right-thigh','left-shin','right-shin')else name
        e.update(collision_group=group,position=tracks[e['id']][0]['position'],quaternion=tracks[e['id']][0]['quaternion']);case.setdefault('additions',[]).append(e);case['entity_tracks'][e['id']]={'times':np.linspace(0,1,len(times)).tolist(),'poses':tracks[e['id']]}
        allowed=seat['hand_contacts']if seat and label.endswith('arm')else (seat['foot_contacts']if seat and group!=name else (seat['contacts']if seat else []))
        if not seat and label.endswith('arm'):allowed=[eid for side,values in spec.get('grip_entities',{}).items()if side in label for eid in ([values]if isinstance(values,str)else values)]
        held[group]=own+list(allowed)
    held[spec['id']]=[e['id']for e in entities if e['id'].endswith('-arm')or seat and e['id'].endswith('-body')]
    for i,t in enumerate(times):rows.append({'time':float(t),'root':list(controls[i]['position']),'body_position':list(tracks[name+'-body'][i]['position']),'coarse':True,**({k:rig['frames'][i][k] for k in ('step_feet','foot_support','step_recipe','hip','knees','leg_lengths')} if rig['frames'][i].get('step_recipe') else {})})
    return rows


def check_rendered(case,world,trace,fps):
    """Verify ownership, attachment and support using emitted original and actor poses."""
    issues=[];reports=[];entities={e['id']:e for e in world['entities']+case.get('additions',[])}
    # Execution contains both scene bodies and case-owned props. Actor geometry is
    # evidence for pose checks, but cannot become its own terrain support.
    actors={r['definition']['actor']['id'] for r in case.get('interaction_records',[])}
    geometry={**world,'entities':list(entities.values())}
    terrain=[e for e in entities.values() if e.get('motion_subject') not in actors and e.get('parent') not in actors]
    for record in case.get('interaction_records',[]):
        if record['definition']['kind']=='seating':
            from .seating import check_rendered as check_seating
            findings, evidence = check_seating(record, geometry, trace, fps)
            issues.extend(findings); reports.append(evidence)
            continue
        spec=record['definition'];sources=spec['sources'];pivot=np.asarray(spec['pivot']);actor=spec['actor']['id'];h=spec['actor']['height'];rigid=grasp=mounted=rolling=orientation=0.
        support=Support({**world,'entities':[e for e in terrain if e['id']not in sources]})
        boarding=Support({**world,'entities':terrain}) if spec['kind']=='drive' else None
        ground_gaps=[];foot_gaps=[];wheel_gaps=[];motion_before_grasp=0.;mounted_grip=0.;coarse=record.get('control_mode')=='coarse-v1';coarse_cues=[]
        jointed=record.get('control_mode')=='coarse-jointed-v1';chain_error=torso_error=0.
        for i,f in enumerate(trace):
            t=i/fps+record.get('source_offset_s',0);position=sample(spec['trajectory'],t);yaw=float(sample(spec['trajectory'],t,'yaw'));actual=f['entities'];wheels={eid for w in spec.get('wheels',[])for eid in w['sources']}
            for eid in sources:
                expected_q=multiply(axisquat([0,0,1],yaw),entities[eid].get('quaternion',[0,0,0,1]))
                require(eid in actual,'Rendered interaction source is missing')
                if eid not in wheels:
                    expected=world_point(entities[eid]['position'],pivot,position,yaw)
                    rigid=max(rigid,float(np.linalg.norm(np.asarray(actual[eid]['position'])-expected)))
                else:
                    w=next(w for w in spec['wheels'] if eid in w['sources'])
                    steer=axisquat([0,0,1],record['steering_angles_deg'][eid][i]);axle=rotate(steer,[w['axis']])[0]
                    turn=multiply(axisquat(axle,record['rolling_angles_deg'][eid][i]),steer)
                    expected_q=multiply(axisquat([0,0,1],yaw),multiply(turn,entities[eid].get('quaternion',[0,0,0,1])))
                    p=np.asarray(w['pivot'])+rotate(turn,[np.asarray(entities[eid]['position'])-w['pivot']])[0]
                    rolling=max(rolling,float(np.linalg.norm(np.asarray(actual[eid]['position'])-world_point(p,pivot,position,yaw))))
                aq=np.asarray(actual[eid]['quaternion']);eq=np.asarray(expected_q)
                orientation=max(orientation,float(min(np.linalg.norm(aq-eq),np.linalg.norm(aq+eq))))
                if spec['kind']=='drive' and t<spec['seat']['drive_start'] and eid not in wheels:
                    motion_before_grasp=max(motion_before_grasp,float(np.linalg.norm(np.asarray(actual[eid]['position'])-entities[eid]['position'])))
                if spec['kind']=='transfer' and t<spec['pickup_s']:
                    motion_before_grasp=max(motion_before_grasp,float(np.linalg.norm(np.asarray(actual[eid]['position'])-entities[eid]['position'])))
            for g in spec.get('grips',[]):
                if g['start']<=t<=g['end']:
                    anchor=world_point(g['point'],pivot,position,yaw)
                    if coarse:
                        arm=actual[actor+'-'+g['side']+'-arm'];tips=rotate(arm['quaternion'],[[0,0,-.15*h],[0,0,.15*h]])+arm['position'];coarse_cues.append(float(np.linalg.norm(tips-anchor,axis=1).min()))
                    else:grasp=max(grasp,float(np.linalg.norm(np.asarray(actual[actor+'-'+g['side']+'-hand']['position'])-anchor)))
            if coarse:
                mounted=max(mounted,float(np.linalg.norm(np.asarray(actual[actor+'-body']['position'])-record['actor_frames'][i]['body_position'])))
                if spec['kind']=='transfer' or t<spec['seat']['sit_start']:
                    root=record['actor_frames'][i]['root'];floor=(boarding or support).ground(*root[:2],near=root[2]);foot_gaps.append(math.inf if floor is None else abs(float(root[2]-floor)))
            if not coarse and spec['kind']=='drive' and t>=spec['seat']['sit_end']:
                for j,side in enumerate(('left','right')):
                    target=world_point(spec['seat']['hands'][j],pivot,position,yaw)
                    mounted_grip=max(mounted_grip,float(np.linalg.norm(np.asarray(actual[actor+'-'+side+'-hand']['position'])-target)))
                    target=world_point(spec['seat']['feet'][j],pivot,position,yaw)
                    sole=np.asarray(actual[actor+'-'+side+'-foot']['position'])-[0,0,.02*h]
                    foot_gaps.append(float(np.linalg.norm(sole-target)))
                hip=world_point(spec['seat']['point'],pivot,position,yaw)+[0,0,.04*h]
                if not jointed:
                    expected=hip+[0,0,.20*h];mounted=max(mounted,float(np.linalg.norm(np.asarray(actual[actor+'-body']['position'])-expected)))
            if jointed:
                row=record['actor_frames'][i];body=actual[actor+'-body']
                mounted=max(mounted,float(np.linalg.norm(np.asarray(body['position'])-row['body_position'])))
                aq=np.asarray(body['quaternion']);eq=np.asarray(row['body_quaternion'])
                torso_error=max(torso_error,float(min(np.linalg.norm(aq-eq),np.linalg.norm(aq+eq))))
                for side in ('left','right'):
                    for first,second,l1,l2,endpoint,offset in (
                        ('upper-arm','forearm',.18,.17,'hand',0),('thigh','shin',.245,.245,'foot',.005)):
                        ends=[]
                        for label,length in ((first,l1),(second,l2)):
                            part=actual[actor+'-'+side+'-'+label]
                            ends.append(rotate(part['quaternion'],[[0,0,-length*h/2],[0,0,length*h/2]])+part['position'])
                        chain_error=max(chain_error,float(np.linalg.norm(ends[0][1]-ends[1][0])),
                            float(np.linalg.norm(ends[1][1]-np.asarray(actual[actor+'-'+side+'-'+endpoint]['position'])-[0,0,offset*h])))
            if not coarse and (spec['kind']=='transfer' or t<spec['seat']['sit_end']):
                gaps=[]
                for side in ('left','right'):
                    foot=np.asarray(actual[actor+'-'+side+'-foot']['position']);sole=foot-[0,0,.0225*h]
                    floor=(boarding or support).ground(*sole[:2],near=sole[2]);gaps.append(math.inf if floor is None else abs(float(sole[2]-floor)))
                foot_gaps.append(min(gaps))
            if spec['kind']=='drive':
                for wheel in spec['wheels']:
                    pts=np.concatenate([rotate(actual[eid]['quaternion'],entities[eid]['vertices'])+actual[eid]['position'] for eid in wheel['sources']])
                    bottom=pts[pts[:,2].argmin()];floor=support.ground(*bottom[:2],near=bottom[2]);wheel_gaps.append(math.inf if floor is None else abs(float(bottom[2]-floor)))
            if spec['kind']=='transfer' and (t<spec['pickup_s'] or t>=spec['placed_s']):
                points=np.concatenate([rotate(actual[eid]['quaternion'],entities[eid]['vertices'])+actual[eid]['position']for eid in sources]);bottom=points[points[:,2].argmin()];floor=support.ground(*bottom[:2],near=bottom[2]);ground_gaps.append(math.inf if floor is None else abs(float(bottom[2]-floor)))
        support_limit=.25 if coarse and spec['kind']=='drive' else .09
        if foot_gaps and max(foot_gaps)>support_limit:issues.append(f"Interaction {spec['id']} operator loses support")
        if wheel_gaps and max(wheel_gaps)>.15:issues.append(f"Interaction {spec['id']} rolling support leaves terrain")
        if mounted_grip>.015:issues.append(f"Interaction {spec['id']} loses mounted control contact")
        if rolling>.005 or orientation>.005:issues.append(f"Interaction {spec['id']} loses rigid orientation or calibrated rolling")
        if rigid>.005:issues.append(f"Interaction {spec['id']} assembly loses rigid ownership")
        if grasp>.015:issues.append(f"Interaction {spec['id']} loses hand contact")
        if mounted>.015:issues.append(f"Interaction {spec['id']} occupant slips from moving support")
        if chain_error>.005:issues.append(f"Interaction {spec['id']} joint continuity is broken")
        if torso_error>.005:issues.append(f"Interaction {spec['id']} torso lean differs from rendered control")
        if motion_before_grasp>.02:issues.append(f"Interaction {spec['id']} moves before grasp or completed boarding")
        if ground_gaps and max(ground_gaps)>.09:issues.append(f"Interaction {spec['id']} resting assembly lacks ground support")
        reports.append({'id':spec['id'],'foot_support_error_m':max(foot_gaps,default=0),'wheel_support_error_m':max(wheel_gaps,default=0),'mounted_grip_error_m':mounted_grip,'rolling_error_m':rolling,'orientation_error':orientation,'rigid_error_m':rigid,'grip_error_m':grasp,'mounted_error_m':mounted,'pre_grasp_motion_m':motion_before_grasp,'rest_ground_error_m':max(ground_gaps,default=0)})
        if coarse:
            reports[-1].update(control_mode='coarse-v1',fine_contact_assessed=False,grip_error_m=None,mounted_grip_error_m=None,foot_support_error_m=None,root_support_distance_scene_units=max(foot_gaps,default=0),root_support_limit_scene_units=support_limit,coarse_arm_cue_distance_scene_units=max(coarse_cues,default=0))
            if coarse_cues and max(coarse_cues)>.2*h:issues.append(f"Interaction {spec['id']} coarse carrying cue is too far from source")
        if jointed:reports[-1].update(control_mode='coarse-jointed-v1',fine_contact_assessed=True,joint_chain_error_m=chain_error,torso_orientation_error=torso_error)
    return issues,reports
