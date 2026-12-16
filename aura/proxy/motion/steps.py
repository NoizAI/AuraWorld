"""Supported steps for people and animals, using shared limb geometry and ground anchors."""
import math
import numpy as np
from ...core import require
from ...world.geometry import axisquat, rotate, primitive
from .locomotion import smooth

RECIPE = 'planted-v4'


def plan(times, roots, yaws, height, width=1., *, ground=None, stop_time=None, final_feet=None):
    times=np.asarray(times);roots=np.asarray(roots);yaws=np.degrees(np.unwrap(np.radians(yaws)))
    lateral=np.array([[math.cos(math.radians(y)),math.sin(math.radians(y)),0] for y in yaws])
    desired=np.array([roots+lateral*s*.075*height*width for s in (-1,1)]).transpose(1,0,2)
    def supported(p):
        p=np.asarray(p,float).copy()
        if ground is not None:
            z=ground(*p[:2],near=p[2]);require(z is not None,'Step anchor has no support')
            raised=ground(*p[:2],near=p[2]+height*.05)
            if raised is not None and z<=raised<=p[2]+height*.1:z=raised
            p[2]=z
        return p
    limit=len(times)-1 if stop_time is None else max(0,int(np.searchsorted(times,stop_time,side='right')-1))
    distance=np.linalg.norm(np.diff(roots[:limit+1,:2],axis=0),axis=1)
    angular=np.linalg.norm(np.diff(desired[:limit+1,:,:2],axis=0),axis=2).max(axis=1)
    active=np.flatnonzero(np.maximum(distance,angular)>1e-7)
    events=[];initial_feet=np.array([supported(p) for p in desired[0]]);anchors=initial_feet.copy()
    def add_event(begin,end,foot,target):
        a=anchors[foot].copy();b=np.asarray(target,float).copy()
        if np.linalg.norm(b-a)<=1e-7:return
        obstacle=0.
        if ground is not None:
            for u in np.linspace(0,1,17):
                p=a+(b-a)*u
                obstacle=max(obstacle,float(supported(p)[2]-p[2]))
        # Low raised support needs clearance before horizontal transfer and
        # lowering only after it. An ordinary flat-ground step retains its arc.
        clearance=obstacle>height*.005
        ordinary_lift=min(height*.035,max(height*.008,float(np.linalg.norm(b[:2]-a[:2]))*.3))
        root_travel=np.asarray([np.interp(end,times,roots[:,axis])-np.interp(begin,times,roots[:,axis]) for axis in range(2)])
        if np.linalg.norm(root_travel)<height*.03:ordinary_lift=min(ordinary_lift,height*.02)
        lift=max(ordinary_lift,obstacle+height*.015) if clearance else ordinary_lift
        require(lift<=height*.15,'Step obstacle needs an authored support transition')
        events.append((begin,end,foot,a,b,clearance,lift))
    if distance.sum()>height*.04 or np.ptp(yaws[:limit+1])>15:
        starts=[i for j,i in enumerate(active) if j==0 or i>active[j-1]+1]
        ends=[i+1 for j,i in enumerate(active) if j==len(active)-1 or active[j+1]>i+1]
        next_foot=0
        for episode,(a,b) in enumerate(zip(starts,ends)):
            # Equal-distance steps include foot travel during turns. Finish each swing
            # by the contact deadline and place the foot for its next stance.
            travel=np.linalg.norm(np.diff(desired[a:b+1,:,:2],axis=0),axis=2).max(axis=1)
            # Turning needs angular subdivisions even when the root travels no
            # distance. A long straight-walk step across a half turn crosses legs.
            travel=np.maximum(travel,np.abs(np.diff(np.radians(yaws[a:b+1])))*height*.30)
            progress=np.r_[0.,np.cumsum(travel)];length=float(progress[-1])
            if length<1e-9:continue
            count=max(2,math.ceil(length/(height*.24))+1)
            stride=length/(count-1)
            # Half steps at start/stop avoid leaving the initial support a full
            # stride behind the pelvis. Regular middle steps can then be longer
            # without forcing a crouch or an unnecessarily rapid short cadence.
            bounds=np.r_[0.,(np.arange(count-1)+.5)*stride,length]
            for j,(begin,end) in enumerate(zip(bounds,bounds[1:])):
                foot=next_foot;next_foot=1-next_foot
                t0=float(np.interp(begin,progress,times[a:b+1]))
                t1=float(np.interp(end,progress,times[a:b+1]))
                landing=min(length,end+stride*.5)
                target=supported([np.interp(landing,progress,desired[a:b+1,foot,axis]) for axis in range(3)])
                # The final two steps close the stance before a hold or descent.
                if j>=count-2:
                    target=supported(final_feet[foot] if final_feet is not None and episode==len(starts)-1 else desired[b,foot])
                if np.linalg.norm(target-anchors[foot])>1e-7:
                    add_event(t0,t1,foot,target)
                anchors[foot]=target
    elif final_feet is not None:
        # A stationary actor may still need explicit sequential final foot placement.
        targets=np.array([supported(p) for p in final_feet])
        if np.max(np.linalg.norm(targets-anchors,axis=1))>1e-5:
            end=times[limit];begin=max(times[0],end-.8)
            for foot in (0,1):add_event(begin+(end-begin)*foot/2,begin+(end-begin)*(foot+1)/2,foot,targets[foot])
    rows=[]
    for t in times:
        feet=initial_feet.copy();support=[True,True]
        for begin,end,foot,a,b,clearance,lift in events:
            if t>=end:feet[foot]=b
            elif t>begin:
                u=float((t-begin)/(end-begin))
                horizontal=smooth((u-.15)/.7) if clearance else smooth(u)
                feet[foot]=a+(b-a)*horizontal
                feet[foot,2]+=lift*(smooth(min(u/.15,(1-u)/.15)) if clearance else math.sin(math.pi*u)**2)
                support[foot]=False
        rows.append({'feet':feet.tolist(),'foot_support':support})
    return rows


def limb_definition(name, subject, length, radius, rgba):
    require(length > 2*radius > 0, 'Simple limb needs a positive shaft')
    shaft=length-2*radius;vertices=[];indices=[]
    for shape,size,z in [('cylinder',[2*radius,2*radius,shaft],0),
                         ('sphere',[2*radius]*3,-shaft/2),
                         ('sphere',[2*radius]*3,shaft/2)]:
        part=primitive(shape,name,[0,0,0],size,rgba,scope='declared_completion')
        indices.extend(i+len(vertices) for i in part['indices'])
        vertices.extend((np.asarray(part['vertices'])+[0,0,z]).tolist())
    return {'id':name,'vertices':vertices,'indices':indices,'position':[0,0,0],
            'quaternion':[0,0,0,1],'rgba':list(rgba),'scope':'declared_completion',
            'motion':'fixed','parent':subject,'motion_subject':subject}


def limb_pose(foot, attachment, length, radius):
    from ..interactions import align_z
    base=np.asarray(foot,float)+[0,0,radius]
    direction=np.asarray(attachment,float)-base;distance=float(np.linalg.norm(direction))
    require(distance>1e-8,'Simple limb has no direction')
    direction/=distance
    shaft=length-2*radius
    require(abs(distance-shaft)<=length*.3,'Simple limb leaves its body attachment')
    return {'position':(base+direction*shaft/2).tolist(),
            'quaternion':align_z(direction),'exists':True}


def legs(name, hip, feet, yaw, height, width):
    from ..interactions import joint,align_z
    q=axisquat([0,0,1],float(yaw));forward=rotate(q,[[0,1,0]])[0];lateral=rotate(q,[[1,0,0]])[0]
    hip=np.asarray(hip,float).copy();ankles=np.asarray(feet)+[0,0,.025*height]
    # Fit the pelvis height to planted feet instead of stretching or moving a support foot.
    for ankle,sign in zip(ankles,(-1,1)):
        origin=hip+lateral*sign*.075*height*width;d2=float(np.sum((origin[:2]-ankle[:2])**2))
        require(d2<(.47495*height)**2,'Step exceeds leg reach')
        hip[2]=min(hip[2],ankle[2]+math.sqrt((.47495*height)**2-d2))
    poses={};knees=[]
    for foot,(side,sign) in enumerate((('left',-1),('right',1))):
        origin=hip+lateral*sign*.075*height*width;knee=joint(origin,ankles[foot],.235*height,.24*height,forward);knees.append(knee.tolist())
        for label,a,b in ((side+'-thigh',origin,knee),(side+'-shin',knee,ankles[foot])):
            poses[name+'-'+label]={'position':((a+b)/2).tolist(),'quaternion':align_z(b-a),'exists':True}
        poses[name+'-'+side+'-foot']={'position':(np.asarray(feet[foot])+[0,0,.0125*height]).tolist(),'quaternion':q,'exists':True}
    return poses,hip.tolist(),knees


def definitions(name,height,width,rgba):
    result=[]
    for side in ('left','right'):
        for label,shape,size in [('thigh','cylinder',[.06*height*width]*2+[.235*height]),('shin','cylinder',[.06*height*width]*2+[.24*height]),('foot','box',[.08*height*width,.14*height,.025*height])]:
            e=primitive(shape,name+'-'+side+'-'+label,[0,0,0],size,rgba,scope='declared_completion');e.update(parent=name,motion_subject=name);result.append(e)
    return result


def apply(additions,tracks,rows,height,width,rgba,*,ground=None,controls=None,simple=False):
    name=next(e['parent'] for e in additions if e['id'].endswith('-body'))
    motion=plan([r['time'] for r in rows],[r['root'] for r in rows],[r['yaw'] for r in rows],height,width,ground=ground)
    obsolete={name+'-'+s+'-'+part for s in ('left','right') for part in ('leg','thigh','shin','foot')};additions[:]=[e for e in additions if e['id'] not in obsolete]
    for eid in obsolete:tracks.pop(eid,None)
    if simple:
        require(all(abs(row.get('body_lean_deg',0))<1e-8 for row in rows),
                'Simple upright movement needs articulated control for a body lean')
        entities=[limb_definition(name+'-'+side+'-leg',name,.55*height,.03*height*width,rgba)
                  for side in ('left','right')]
    else:entities=definitions(name,height,width,rgba)
    additions.extend(entities)
    for e in entities:tracks[e['id']]=[]
    for i,(row,step) in enumerate(zip(rows,motion)):
        root=np.asarray(row['root']);original_hip=root+rotate(row['body_rotation'],[[0,0,.50*height]])[0]
        if simple:
            hip=(root+[0,0,.50*height]).tolist();knees=[]
            lateral=np.asarray([math.cos(math.radians(row['yaw'])),math.sin(math.radians(row['yaw'])),0.])
            poses={name+'-'+side+'-leg':limb_pose(step['feet'][j],np.asarray(hip)+lateral*sign*.075*height*width,.55*height,.03*height*width)
                   for j,(side,sign) in enumerate((('left',-1),('right',1)))}
        else:poses,hip,knees=legs(name,root+[0,0,.50*height],step['feet'],row['yaw'],height,width)
        # Lean about the supported pelvis, rather than swinging the pelvis around the sole.
        delta=np.asarray(hip)-original_hip
        for label in ('body','head','left-arm','right-arm'):
            eid=name+'-'+label
            if eid in tracks:tracks[eid][i]['position']=(np.asarray(tracks[eid][i]['position'])+delta).tolist()
        if controls:
            t=row['time'];a,b=next(((a,b) for a,b in zip(controls,controls[1:]) if a['time']<=t<=b['time']+1e-9),(controls[-2],controls[-1]));u=(t-a['time'])/(b['time']-a['time'])
            lateral=[math.cos(math.radians(row['yaw'])),math.sin(math.radians(row['yaw'])),0.]
            from ..interactions import align_z
            for side,sign in (('left',-1),('right',1)):
                key=side+'_hand';eid=name+'-'+side+'-arm'
                if eid not in tracks:continue
                shoulder=np.asarray(hip)+rotate(row['body_rotation'],[np.asarray(lateral)*sign*height*.15*width+[0,0,.26*height]])[0]
                if key not in a and key not in b:
                    # Match counter-swing to the leg on the same side.
                    forward=rotate(axisquat([0,0,1],row['yaw']),[[0,1,0]])[0]
                    foot=0 if side=='left' else 1
                    reach=float(np.dot(np.asarray(step['feet'][foot])-root,forward))
                    target=shoulder+[0,0,-height*.3]-forward*reach*.55
                else:
                    fallback=shoulder+[0,0,-height*.3]
                    target=np.asarray(a.get(key,fallback))*(1-u)+np.asarray(b.get(key,fallback))*u
                direction=target-shoulder;require(np.linalg.norm(direction)>1e-6,'Step arm has no direction');direction/=np.linalg.norm(direction)
                tracks[eid][i].update(position=(shoulder+direction*height*.15).tolist(),quaternion=align_z(direction))
        for eid,p in poses.items():tracks[eid].append(p)
        row.update(step_feet=step['feet'],foot_support=step['foot_support'],hip=hip,knees=knees,
                   step_recipe='simple-supported-v1' if simple else RECIPE,
                   leg_lengths=[.55*height] if simple else [.235*height,.24*height])
        offset=.03*height*width if simple else .025*height
        row['feet']={side:{'support_candidate':step['foot_support'][j],'ankle':(np.asarray(step['feet'][j])+[0,0,offset]).tolist(),'support_point':step['feet'][j]} for j,side in enumerate(('left','right'))}
    for e in entities:e.update(position=tracks[e['id']][0]['position'],quaternion=tracks[e['id']][0]['quaternion'])


def animal_steps(entities, tracks, subject, poses, fps, ground, *, grounded=None):
    """Keep the body and route; show simple legs without knee or foot parts.

    World stance anchors express support, not detailed anatomy or dynamic balance.
    """
    by_id={e['id']:e for e in entities}
    names=[subject+':leg'+str(i) for i in range(4) if subject+':leg'+str(i) in by_id]
    require(len(names) in (2,4) and names==[subject+':leg'+str(i) for i in range(len(names))],
            'Ground travel needs two or four compatible animal limbs')
    pairs=((0,), (1,)) if len(names)==2 else ((0,3),(1,2))
    grounded=np.ones(len(poses),dtype=bool) if grounded is None else np.asarray(grounded,dtype=bool)
    require(grounded.shape==(len(poses),),'Animal support intervals differ from its root poses')
    anchors=[];hips=[];lengths=[];radii=[];colours=[]
    for name in names:
        e=by_id[name];v=np.asarray(e['vertices']);lo,hi=v.min(0),v.max(0);centre=(lo+hi)/2
        anchors.append([*centre[:2],lo[2]]);hips.append([*centre[:2],hi[2]])
        lengths.append(float(hi[2]-lo[2]));radii.append(float(min(hi[0]-lo[0],hi[1]-lo[1])*.42));colours.append(e['rgba'])
    anchors=np.asarray(anchors);hips=np.asarray(hips);length=min(lengths)
    require(length>1e-4,'Animal limb has no standing height')
    roots=np.asarray([p['position'] for p in poses]);quats=[p['quaternion']for p in poses];times=np.arange(len(poses))/fps
    desired=np.asarray([rotate(q,anchors)+root for q,root in zip(quats,roots)])
    headings=np.unwrap([math.atan2(*rotate(q,[[1,0,0]])[0][1::-1])for q in quats])
    require(np.max(np.abs(np.diff(headings))[grounded[:-1]&grounded[1:]],initial=0)*fps<=math.radians(180)+1e-7,
            'Animal turn duration too short to preserve support')
    def supported(point):
        p=np.asarray(point,float).copy();z=ground(p)
        require(z is not None and abs(z-p[2])<.06,'Animal step has no nearby supporting surface')
        p[2]=z;return p
    initial=desired[0].copy();events=[]
    travel=np.maximum(np.linalg.norm(np.diff(desired,axis=0),axis=2).max(axis=1),
                      np.abs(np.diff(headings))*length*1.5)
    contact=np.flatnonzero(grounded)
    landings=[i for j,i in enumerate(contact) if j==0 or i>contact[j-1]+1]
    departures=[i for j,i in enumerate(contact) if j==len(contact)-1 or contact[j+1]>i+1]
    for landing_frame,departure_frame in zip(landings,departures):
        fixed=np.asarray([supported(p)for p in desired[landing_frame]])
        for foot,target in enumerate(fixed):
            events.append((times[landing_frame],times[landing_frame],foot,target.copy(),target.copy(),0.))
        active=np.flatnonzero(travel[landing_frame:departure_frame]>1e-7)+landing_frame
        starts=[i for j,i in enumerate(active)if j==0 or i>active[j-1]+1]
        ends=[i+1 for j,i in enumerate(active)if j==len(active)-1 or active[j+1]>i+1]
        diagonal=0
        for begin,end in zip(starts,ends):
            arc=np.r_[0,np.cumsum(travel[begin:end])];distance=float(arc[-1])
            if distance<1e-8:continue
            count=max(2,math.ceil(distance/(length*.8))+1);stride=distance/(count-1)
            bounds=np.r_[0.,(np.arange(count-1)+.5)*stride,distance]
            for phase,(a,b)in enumerate(zip(bounds,bounds[1:])):
                t0=float(np.interp(a,arc,times[begin:end+1]));t1=float(np.interp(b,arc,times[begin:end+1]))
                landing=distance if phase>=count-2 else min(distance,b+stride*.5)
                for foot in pairs[diagonal%2]:
                    target=supported([np.interp(landing,arc,desired[begin:end+1,foot,axis])for axis in range(3)])
                    if np.linalg.norm(target-fixed[foot])>1e-7:
                        lift=min(length*.10,float(np.linalg.norm(target[:2]-fixed[foot,:2]))*.18)
                        events.append((t0,t1,foot,fixed[foot].copy(),target,lift))
                    fixed[foot]=target
                diagonal+=1
    remove={eid for eid in by_id if any(eid==n or eid.startswith(n+'-')for n in names)}
    entities[:]=[e for e in entities if e['id']not in remove]
    for name in remove:tracks.pop(name,None)
    parts=[limb_definition(name,subject,lengths[i]*1.2,radii[i],colours[i])for i,name in enumerate(names)]
    for e in parts:e['collision']=False
    entities.extend(parts)
    for name in names:tracks[name]=[]
    rows=[];max_drift=0.
    for frame,(t,root,q) in enumerate(zip(times,roots,quats)):
        feet=initial.copy() if grounded[frame] else desired[frame].copy()
        support=[bool(grounded[frame])]*len(names)
        if grounded[frame]:
            for a,b,foot,start,end,lift in events:
                if t>=b:feet[foot]=end
                elif t>a:
                    u=(t-a)/(b-a);feet[foot]=start+(end-start)*smooth(u)
                    feet[foot,2]+=lift*math.sin(math.pi*u)**2;support[foot]=False
            require(sum(support)>=len(names)//2,'Animal stepping loses its ground support')
        for foot,name in enumerate(names):
            hip=root+rotate(q,[hips[foot]])[0]
            tracks[name].append(limb_pose(feet[foot],hip,lengths[foot]*1.2,radii[foot]))
            if rows and support[foot]and rows[-1]['support'][foot]:
                max_drift=max(max_drift,float(np.linalg.norm(feet[foot]-rows[-1]['feet'][foot])))
        rows.append({'feet':feet.tolist(),'support':support,'grounded':bool(grounded[frame])})
    for e in parts:e.update(position=tracks[e['id']][0]['position'],quaternion=tracks[e['id']][0]['quaternion'])
    require(max_drift<1e-6,'Animal step duration too short to preserve a planted support')
    return {'subject':subject,'profile':'simple-quadruped-v1' if len(names)==4 else 'simple-biped-v1',
            'limb_model':'four-single-segments' if len(names)==4 else 'two-single-segments',
            'frames':rows,'maximum_support_drift_m':max_drift,
            'evidence_level':'program_verified','dynamic_balance_assessed':False}


def settle_wings(entities, tracks, subject, poses, fps, grounded):
    """Coarse spread/settle cue driven by flight and support, without a joint chain."""
    from ...world.geometry import axisquat, multiply
    by_id={e['id']:e for e in entities}
    amount=float(grounded[0]);fold=[]
    for supported in grounded:
        amount+=float(np.clip(float(supported)-amount,-1/(fps*.4),1/(fps*.4)))
        fold.append(amount)
    for suffix,side in (('wing_l',-1),('wing_r',1)):
        name=subject+':'+suffix
        require(name in by_id,'Spread and settle need two compatible wing parts')
        entity=by_id[name];vertices=np.asarray(entity['vertices'])
        lo,hi=vertices.min(0),vertices.max(0)
        pivot=(lo+hi)/2;pivot[0]=hi[0] if side<0 else lo[0]
        entity['vertices']=(vertices-pivot).tolist()
        rows=[]
        for root,amount in zip(poses,fold):
            rows.append({'position':(np.asarray(root['position'])+rotate(root['quaternion'],[pivot])[0]).tolist(),
                         'quaternion':multiply(root['quaternion'],axisquat([0,0,1],-side*65*amount)),
                         'exists':True})
        tracks[name]=rows
        entity.update(position=rows[0]['position'],quaternion=rows[0]['quaternion'])
