"""Static seated poses and animated seating with measured support contacts."""
import math
import numpy as np
from ..core import require
from ..world.geometry import primitive, rotate, axisquat, multiply
from ..world.support import Support


def seated_pose(additions, tracks, rows, height, seat_height):
    from .interactions import align_z
    require(math.isfinite(seat_height) and .25 <= seat_height <= .85, 'Unsupported seat height')
    require(all(np.linalg.norm(np.subtract(r['root'], rows[0]['root'])) < 1e-6 for r in rows),
            'Seated waiting requires a stationary supported root')
    name = additions[0]['parent']
    shift = seat_height - .4 * height + .03
    legs = {name + '-' + side + '-leg' for side in ('left', 'right')}
    additions[:] = [e for e in additions if e['id'] not in legs]
    for eid in legs: tracks.pop(eid)
    for entity in additions:
        for pose in tracks[entity['id']]: pose['position'][2] += shift
        entity['position'] = list(tracks[entity['id']][0]['position'])
    for side, sign in (('left', -1), ('right', 1)):
        segments = {'thigh': [], 'shin': []}
        for row in rows:
            yaw = math.radians(row['yaw'])
            forward = np.array([-math.sin(yaw), math.cos(yaw), 0.])
            lateral = np.array([math.cos(yaw), math.sin(yaw), 0.])
            hip = np.array(row['root']) + lateral * sign * height * .075 + [0, 0, seat_height + height * .05]
            knee = hip + forward * height * .27
            ankle = knee.copy(); ankle[2] = row['root'][2] + .025
            row['feet'][side] = {'support_candidate': False, 'ankle': ankle.tolist(), 'support_point': ankle.tolist()}
            for label, a, b in (('thigh', hip, knee), ('shin', knee, ankle)):
                delta = b - a; length = float(np.linalg.norm(delta)); direction = delta / length
                q = align_z(direction)
                segments[label].append({'position': ((a + b) / 2).tolist(), 'quaternion': q, 'exists': True})
        for label, poses in segments.items():
            length = height * .27 if label == 'thigh' else seat_height + height * .05 - .025
            eid = name + '-' + side + '-' + label
            entity = primitive('cylinder', eid, poses[0]['position'], [height*.06, height*.06, length],
                               additions[0]['rgba'], scope='declared_completion')
            entity.update(parent=name, motion_subject=name)
            additions.append(entity); tracks[eid] = poses
    for row in rows:
        row['feet'].pop('root_point', None)
        row['posture'] = 'seated'
        row['seat_height_m'] = seat_height
        row['seat_point'] = (np.array(row['root']) + [0,0,seat_height]).tolist()


def validate(spec, world):
    actor=spec['actor'];seat=spec['seat'];known={e['id']:e for e in world['entities']}
    require(actor.get('proxy_mode')=='coarse-v1','Seating uses the simple coarse person')
    require(.5<=actor.get('width_scale',1.)<=2.,'Invalid seating width scale')
    require(seat['entity'] in spec['sources'] and seat['entity'] in seat['contacts'],
            'Seating needs the original complete support assembly')
    require(0<seat['sit_start']<seat['sit_end']<spec['duration_s'] and
            seat['sit_end']-seat['sit_start']>=.75,'Seating needs a continuous descent and supported finish')
    require(set(seat['contacts']+seat['foot_contacts']+seat.get('hand_contacts',[]))<=known.keys(),
            'Seating contact references must exist')
    require(len(seat['feet'])==2 and np.isfinite(seat['feet']).all() and
            np.asarray(seat['feet']).shape==(2,3),'Seating needs two floor contact points')
    point=np.asarray(seat['point'],float);require(point.shape==(3,) and np.isfinite(point).all(),'Invalid seating support point')
    surface=Support({'entities':[known[seat['entity']]]})
    tops=[z for z,_,_,normal in surface.surfaces(*point[:2]) if normal>.8]
    require(tops and min(abs(z-point[2]) for z in tops)<.03,'Seating point must lie on the actual support surface')
    height=point[2]-float(seat['foot_level_z'])
    require(.25<=height<=.85,'Seating support height is out of reach')
    from .interactions import sample
    settled=sample(spec['trajectory'],seat['sit_start'])
    heading=float(sample(spec['trajectory'],seat['sit_start'],'yaw'))
    require(all(np.linalg.norm(sample(spec['trajectory'],t)-settled)<1e-6 and
                abs(float(sample(spec['trajectory'],t,'yaw'))-heading)<1e-6
                for t in [seat['sit_start'],*[k['t'] for k in spec['trajectory'] if k['t']>=seat['sit_start']]]),
            'Seating assembly must settle before descent')


def operator(case,spec,times,positions,yaws,rgba,*,terrain=None):
    from .interactions import sample,ramp,world_point,align_z
    actor=spec['actor'];seat=spec['seat'];name=actor['id'];h=float(actor['height']);width=actor.get('width_scale',1.)
    color=actor.get('rgba',rgba);pivot=np.asarray(spec['pivot']);tracks={};rows=[]
    definitions=[('pelvis','box',[.22*h*width,.14*h,.10*h]),('body','box',[.25*h*width,.16*h,.46*h]),('head','sphere',[.14*h*width,.14*h,.14*h])]
    for side in ('left','right'):
        definitions += [(side+'-arm','cylinder',[.07*h*width,.07*h*width,.30*h]),
                        (side+'-thigh','cylinder',[.06*h*width,.06*h*width,.235*h]),
                        (side+'-shin','cylinder',[.06*h*width,.06*h*width,.24*h]),
                        (side+'-foot','box',[.08*h*width,.14*h,.025*h])]
    for label,_,_ in definitions:tracks[name+'-'+label]=[]
    from .motion.steps import plan as plan_steps,legs,RECIPE
    i=min(len(times)-1,int(np.searchsorted(times,seat['sit_start'])))
    final_feet=[world_point(v,pivot,positions[i],yaws[i]) for v in seat['feet']] if seat['feet'] is not None else None
    steps=plan_steps(times,[sample(actor['keys'],t) for t in times],[float(sample(actor['keys'],t,'yaw')) for t in times],h,width,ground=terrain.ground if terrain is not None else None,stop_time=seat['sit_start'],final_feet=final_feet)
    for index,(t,p,yaw) in enumerate(zip(times,positions,yaws)):
        blend=ramp(t,seat['sit_start'],seat['sit_end']);root=sample(actor['keys'],t)
        heading=float(sample(actor['keys'],t,'yaw'))*(1-blend)+(seat['yaw']+yaw)*blend
        q=axisquat([0,0,1],heading);lateral=rotate(q,[[1,0,0]])[0]
        point=world_point(seat['point'],pivot,p,yaw)
        preparation=.05*h*ramp(t,max(float(times[0]),seat['sit_start']-.35),seat['sit_start'])
        hip=(root+[0,0,.50*h-preparation])*(1-blend)+(point+[0,0,.04*h])*blend
        body=(root+[0,0,.63*h-preparation])*(1-blend)+(point+[0,0,.26*h])*blend
        pelvis=(root+[0,0,.50*h-preparation])*(1-blend)+(point+[0,0,.05*h])*blend
        tracks[name+'-pelvis'].append({'position':pelvis.tolist(),'quaternion':q,'exists':True})
        tracks[name+'-body'].append({'position':body.tolist(),'quaternion':q,'exists':True})
        tracks[name+'-head'].append({'position':(body+[0,0,.30*h]).tolist(),'quaternion':q,'exists':True})
        feet=steps[index]['feet'];leg_poses,hip,knees=legs(name,hip,feet,heading,h,width);hip=np.asarray(hip)
        for eid,pose in leg_poses.items():tracks[eid].append(pose)
        for j,(side,sign) in enumerate((('left',-1),('right',1))):
            shoulder=body+[0,0,.13*h]+lateral*sign*.15*h*width
            target=shoulder+[0,0,-.30*h]
            if seat.get('hands'):
                target=target*(1-blend)+world_point(seat['hands'][j],pivot,p,yaw)*blend
            for grip in spec.get('grips',[]):
                if grip['side']==side and grip['start']<=t<=grip['end']:
                    target=world_point(grip['point'],pivot,p,yaw)
            delta=target-shoulder;require(np.linalg.norm(delta)>1e-6,'Seating hand cue has no direction')
            end=shoulder+delta/np.linalg.norm(delta)*.30*h
            tracks[name+'-'+side+'-arm'].append({'position':((shoulder+end)/2).tolist(),'quaternion':align_z(end-shoulder),'exists':True})
        rows.append({'time':float(t),'root':root.tolist(),'hip':hip.tolist(),'feet':feet,'knees':knees,
                     'yaw':heading,'seated':blend,'body_position':body.tolist(),'pelvis_position':pelvis.tolist(),'foot_support':steps[index]['foot_support'],'step_recipe':RECIPE,'leg_lengths':[.235*h,.24*h],'coarse':True})
    owned=list(tracks);held=case.setdefault('held_contacts',{})
    for label,shape,size in definitions:
        eid=name+'-'+label;poses=tracks[eid];entity=primitive(shape,eid,poses[0]['position'],size,color,scope='declared_completion')
        group=name if label in ('body','head','pelvis') else eid
        entity.update(parent=name,motion_subject=name,collision_group=group,quaternion=poses[0]['quaternion'])
        case.setdefault('additions',[]).append(entity)
        case.setdefault('entity_tracks',{})[eid]={'times':np.linspace(0,1,len(times)).tolist(),'poses':poses}
        contacts=seat.get('hand_contacts',[]) if label.endswith('arm') else seat['foot_contacts'] if label.endswith('shin') else seat['contacts']
        held[group]=owned+list(contacts)
    held[spec['id']]=owned
    return rows


def check_rendered(record,world,trace,fps):
    from .interactions import sample,world_point
    spec=record['definition'];actor=spec['actor'];seat=spec['seat'];name=actor['id'];h=actor['height'];width=actor.get('width_scale',1.)
    known={e['id']:e for e in world['entities']};pivot=np.asarray(spec['pivot'])
    rigid=orientation=chain=body_error=foot_gap=surface_gap=seat_gap=body_penetration=pelvis_gap=0.
    surface_failures={};worst_surface_gaps={}
    contact_model=any('pelvis_position' in row for row in record['actor_frames'])
    # Check the emitted bearing patch, not a point inferred from the hip offset.
    patch=[[x*.11*h*width,y*.07*h,-.05*h] for x,y in ((0,0),(-1,-1),(-1,1),(1,-1),(1,1))]
    shin_vertices=primitive('cylinder','contact',[0,0,0],[.06*h*width,.06*h*width,.28*h],[1,1,1,1])['vertices']
    for i,frame in enumerate(trace):
        actual=frame['entities'];row=record['actor_frames'][i];t=i/fps+record.get('source_offset_s',0)
        p=sample(spec['trajectory'],t);yaw=float(sample(spec['trajectory'],t,'yaw'))
        for eid in spec['sources']:
            expected=world_point(known[eid]['position'],pivot,p,yaw)
            rigid=max(rigid,float(np.linalg.norm(np.asarray(actual[eid]['position'])-expected)))
            eq=np.asarray(multiply(axisquat([0,0,1],yaw),known[eid].get('quaternion',[0,0,0,1])))
            aq=np.asarray(actual[eid]['quaternion']);orientation=max(orientation,float(min(np.linalg.norm(aq-eq),np.linalg.norm(aq+eq))))
        body=actual[name+'-body'];body_error=max(body_error,float(np.linalg.norm(np.asarray(body['position'])-row['body_position'])))
        q=axisquat([0,0,1],row['yaw']);lateral=rotate(q,[[1,0,0]])[0]
        contacts=[{**known[eid],**actual.get(eid,{})} for eid in seat['foot_contacts']]
        support=Support({'entities':contacts});hips=[]
        for side,sign in (('left',-1),('right',1)):
            ends=[]
            for label,length in zip(('thigh','shin'),row.get('leg_lengths',[.27*h,.28*h])):
                part=actual[name+'-'+side+'-'+label]
                ends.append(rotate(part['quaternion'],[[0,0,-length/2],[0,0,length/2]])+part['position'])
            expected=np.asarray(row['hip'])+lateral*sign*.075*h*width
            chain=max(chain,float(np.linalg.norm(ends[0][0]-expected)),float(np.linalg.norm(ends[0][1]-ends[1][0])))
            ankle_offset=.025*h if row.get('step_recipe') else .0125*h
            foot=ends[1][1]-[0,0,ankle_offset];floor=support.ground(*foot[:2],near=foot[2])
            if not row.get('foot_support',[True,True])[0 if side=='left' else 1]:
                hips.append(ends[0][0]-lateral*sign*.075*h*width)
                continue
            foot_gap=max(foot_gap,math.inf if floor is None else abs(float(foot[2]-floor)))
            if row.get('step_recipe'):
                part=actual[name+'-'+side+'-foot'];vertices=primitive('box','sole',[0,0,0],[.08*h*width,.14*h,.025*h],[1,1,1,1])['vertices']
            else:vertices=shin_vertices
            mesh=rotate(part['quaternion'],vertices)+part['position']
            sole=mesh[np.argmin(mesh[:,2])];surface_z=support.ground(*sole[:2],near=sole[2])
            gap=math.inf if surface_z is None else abs(float(sole[2]-surface_z))
            surface_gap=max(surface_gap,gap)
            if gap>.03 and gap>worst_surface_gaps.get(side,0.):
                worst_surface_gaps[side]=gap
                surface_failures[side]={'frame':i,'time_s':t,'side':side,'sole_position':sole.tolist(),
                    'support_z':None if surface_z is None else float(surface_z),
                    'gap_m':None if not math.isfinite(gap) else gap}
            hips.append(ends[0][0]-lateral*sign*.075*h*width)
        if row['seated']>=1-1e-8:
            point=np.mean(hips,axis=0)-[0,0,.04*h]
            surface=Support({'entities':[{**known[seat['entity']],**actual[seat['entity']]}]})
            tops=[z for z,_,_,normal in surface.surfaces(*point[:2]) if normal>.8]
            seat_gap=max(seat_gap,min((abs(z-point[2]) for z in tops),default=math.inf))
            if tops:body_penetration=max(body_penetration,min(tops)-(body['position'][2]-.23*h))
            if contact_model:
                pelvis=actual.get(name+'-pelvis')
                if not pelvis or not pelvis.get('exists',True):
                    pelvis_gap=math.inf
                else:
                    vertices=rotate(pelvis['quaternion'],patch)+pelvis['position']
                    for vertex in vertices:
                        heights=[z for z,_,_,normal in surface.surfaces(*vertex[:2]) if normal>.8]
                        pelvis_gap=max(pelvis_gap,min((abs(z-vertex[2]) for z in heights),default=math.inf))
    metrics={'id':spec['id'],'control_mode':'coarse-v1','fine_contact_assessed':False,
             'fixed_leg_segments':True,'joint_chain_error_m':chain,'foot_support_error_m':foot_gap,
             'rendered_foot_surface_gap_m':surface_gap,
             'rendered_foot_surface_failures':list(surface_failures.values()),
             'rendered_seat_contact_assessed':contact_model,'rendered_seat_contact_gap_m':pelvis_gap if contact_model else None,
             'seated_support_error_m':seat_gap,'torso_support_penetration_m':max(0,body_penetration),
             'rigid_error_m':rigid,'orientation_error':orientation,'body_track_error_m':body_error}
    issues=[]
    for value,limit,message in [(chain,.005,'leg continuity'),(foot_gap,.03,'floor support'),(surface_gap,.03,'rendered floor contact'),(seat_gap,.03,'seated support'),
        (pelvis_gap,.02,'rendered seated contact'),(body_penetration,.02,'torso support penetration'),(rigid,.005,'assembly ownership'),(orientation,.005,'assembly orientation'),(body_error,.01,'body trajectory')]:
        if value>limit:issues.append(f"Interaction {spec['id']} seating {message} failed")
    # Missing support is a quality failure; keep the report serializable for repair.
    metrics={k:(None if isinstance(v,(float,np.floating)) and not math.isfinite(v) else v)
             for k,v in metrics.items()}
    return issues,metrics


def travel(case, actor, times, terrain, *, seat=None, rise=False):
    """Use the same planted rig for walking, sitting and getting up.

    The inverse motion starts from the previous bearing patch and foot contacts.
    Reversing samples after solving the kinematics keeps fixed limb lengths.
    """
    name = actor['id']
    if rise:
        require(seat, 'Rising needs a saved seat contact')
        duration = float(times[-1])
        keys = [{**k, 't': duration-k['t']} for k in reversed(actor['keys'])]
        actor = {**actor, 'keys': keys}
    # A walk with no seat stays in the approach phase for the whole interval.
    if seat is None:
        seat = dict(point=[0., 0., 0.], yaw=0., contacts=[], foot_contacts=[],
                    feet=None, sit_start=float(times[-1])+1, sit_end=float(times[-1])+2)
    spec = dict(actor=actor, id=name+'-travel', pivot=[0., 0., 0.], seat=seat)
    poses = np.zeros((len(times), 3))
    rows = operator(case, spec, times, poses, np.zeros(len(times)), [.38, .5, .73, 1.], terrain=terrain)
    if rise:
        rows.reverse()
        for entity in case['additions']:
            if entity.get('motion_subject') == name:
                track = case['entity_tracks'][entity['id']]['poses']
                track.reverse()
                entity.update(position=track[0]['position'], quaternion=track[0]['quaternion'])
    return rows
