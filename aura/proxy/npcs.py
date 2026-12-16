"""Compile a scene's persistent actors into the existing proxy entity-track ABI."""
from __future__ import annotations

import hashlib
import math

import numpy as np

from ..core import require
from ..world.behavior import HZ, Simulation, compile_segment, inside
from ..world.geometry import multiply, rotate


def compile_npcs(world, asset, planned, *, frames, fps, seed, snapshot=None, selection_seed=None, world_binding=None, actions=()):
    request=planned.get('npc_start') or {'policy':'gt' if planned.get('gt_start') else 'sample'}
    policy=request['policy'];require(policy in ('gt','sample','behavior','continue'), 'Unknown NPC time policy')
    require(not planned.get('gt_start') or policy=='gt', 'GT first frame requires NPC initial state')
    require(policy!='gt' or not snapshot, 'GT start cannot inherit a snapshot')
    # A simulation seed describes the world, not the shot. Only start selection uses the case id.
    selection_seed=seed if selection_seed is None else selection_seed
    token=int.from_bytes(hashlib.sha256(f"{selection_seed}:{planned.get('id',planned.get('case_id',''))}".encode()).digest()[:8],'big')/2**64
    if policy=='gt':start=0.
    elif policy=='continue':
        require(snapshot is not None, 'NPC continuation needs a bound predecessor snapshot')
        require(snapshot.get('schema')=='worldharness-npc-snapshot-v1' and snapshot.get('continuation_supported',True),
                'Cannot continue from a native action branch without a validated rejoin')
        start=snapshot['tick']/HZ
    else:
        window=request.get('window_s',[0,30]);require(len(window)==2 and 0<=window[0]<=window[1]<=300, 'Invalid NPC start window')
        start=round((window[0]+token*(window[1]-window[0]))*HZ)/HZ
        if policy=='behavior':
            actor=request.get('actor');activity=request.get('activity');at=request.get('at_s',0)
            require(actor in {a['id'] for a in asset['actors']} and activity in ('walk','observe','turn','yield') and 0<=at<=(frames-1)/fps, 'Invalid NPC behavior selection')
            sim=Simulation(world,asset,seed=seed,world_binding=world_binding);found=None
            for tick in range(math.ceil((window[0]+at)*HZ),math.floor((window[1]+at)*HZ)+1):
                sim.advance(tick/HZ)
                if sim.states[actor]['activity']==activity:
                    found=tick/HZ-at;break
            require(found is not None, 'No NPC time satisfies requested behavior; change the shot/window')
            start=round(found*HZ)/HZ
    result=compile_segment(world,asset,frames=frames,fps=fps,seed=seed,start_s=start,snapshot=snapshot,world_binding=world_binding)
    result['npc_simulation']['start_policy']=policy
    result['npc_simulation']['selection_seed']=selection_seed
    result['npc_simulation']['predecessor']=request.get('previous_case')
    if actions:
        from .native_actions import override
        override(result, world, asset, actions, frames=frames, fps=fps)
    return result


def check_support(asset, support):
    """Check the complete authored routes before selecting a timeline slice."""
    for a in asset['actors']:
        if not a['dynamic']:continue
        for left,right in zip(a['path'],a['path'][1:]):
            for u in np.linspace(0,1,max(2,math.ceil(math.dist(left,right)/.15)+1)):
                p=np.asarray(left)*(1-u)+np.asarray(right)*u
                require(inside(p,a['area']),f"NPC {a['id']} path leaves its activity area")
                floor=support.ground(*p[:2],near=p[2])
                require(floor is not None and abs(floor-p[2])<.12,f"NPC {a['id']} path is unsupported")
                for angle in np.linspace(0,2*math.pi,9)[:-1]:
                    x,y=p[:2]+a['radius_m']*np.asarray([math.cos(angle),math.sin(angle)])
                    require(support.clear(x,y,p[2]+.08,a['height_m']),f"NPC {a['id']} path is obstructed")


def check_rendered(case, world, trace, fps):
    """Check the poses actually rendered, not only the behavior's declared contacts."""
    if not case.get('npc_simulation'):
        return [],{}
    issues=[];summary={};asset=case['npc_asset'];entities={e['id']:e for e in world['entities']}
    from ..world.support import Support
    owned={eid for a in asset['actors'] for eid in a['entities']}
    support=Support({**world,'entities':[e for e in world['entities'] if e['id'] not in owned]})
    def point(eid,rest,row):
        e=entities[eid];q=e.get('quaternion',[0,0,0,1]);inverse=[-q[0],-q[1],-q[2],q[3]]
        local=rotate(inverse,[np.asarray(rest)-e['position']])[0];pose=row['entities'][eid]
        return np.asarray(pose['position'])+rotate(pose['quaternion'],[local])[0]
    for a in asset['actors']:
        name=a['id'];rows=[f['scene_subjects'][name] for f in trace]
        positions=np.asarray([r['position'] for r in rows]);speeds=np.linalg.norm(np.diff(positions,axis=0),axis=1)*fps
        peak=float(speeds.max(initial=0));slide=gap=ground_gap=0.;active=False
        for eid in a['entities']:
            first=trace[0]['entities'][eid]
            active |= any(np.linalg.norm(np.asarray(f['entities'][eid]['position'])-first['position'])>.005 or abs(np.dot(f['entities'][eid]['quaternion'],first['quaternion']))<.9999 for f in trace[1:])
            if case.get('start')=='gt':
                e=entities[eid]
                if np.linalg.norm(np.asarray(first['position'])-e['position'])>1e-6 or abs(np.dot(first['quaternion'],e.get('quaternion',[0,0,0,1])))<1-1e-6:
                    issues.append(f'NPC {name} GT initial pose changed');break
        for li,limb in enumerate(a.get('limbs',[])):
            for i,f in enumerate(trace):
                actual=point(limb['foot'][0],limb['ankle'],f)
                gap=max(gap,float(np.linalg.norm(actual-rows[i]['contacts'][li]['position'])))
                if rows[i]['contacts'][li]['planted']:
                    lowest=min(float((rotate(f['entities'][eid]['quaternion'],entities[eid]['vertices'])+np.asarray(f['entities'][eid]['position']))[:,2].min()) for eid in limb['foot'])
                    floor=support.ground(*actual[:2],near=lowest)
                    ground_gap=max(ground_gap,abs(lowest-floor) if floor is not None else math.inf)
                knee_a=point(limb['upper'][0],limb['knee'],f);knee_b=point(limb['lower'][0],limb['knee'],f)
                ankle=point(limb['lower'][0],limb['ankle'],f)
                gap=max(gap,float(np.linalg.norm(knee_a-knee_b)),float(np.linalg.norm(ankle-actual)))
                if i and rows[i-1]['contacts'][li]['planted'] and rows[i]['contacts'][li]['planted']:
                    slide=max(slide,float(np.linalg.norm(actual-point(limb['foot'][0],limb['ankle'],trace[i-1]))))
        shape_error=0.
        if a.get('motion_mode')=='root':
            for i,f in enumerate(trace):
                row=rows[i];q=row['quaternion']
                for eid in a['entities']:
                    e=entities[eid];pose=f['entities'][eid]
                    expected=np.asarray(row['position'])+rotate(q,[np.asarray(e['position'])-a['pivot']])[0]
                    shape_error=max(shape_error,float(np.linalg.norm(expected-pose['position'])))
                    if abs(np.dot(multiply(q,e.get('quaternion',[0,0,0,1])),pose['quaternion']))<1-1e-5:
                        shape_error=math.inf
            if shape_error>.01:issues.append(f'NPC {name} root assembly deforms')
        if a['dynamic'] and not active:issues.append(f'NPC {name} is static throughout the proxy')
        overrides = [r for r in case['npc_simulation'].get('action_overrides',[]) if r['actor']==name]
        limits = np.full(len(speeds),a.get('speed_m_s',0)+.02)
        for action in overrides:
            expected = math.hypot(action['speed_m_s'], math.sqrt(2*9.81*action['hop_height_m']))+.03
            source_count=action['end_frame']+1
            begin=math.ceil(action['start_frame']/(source_count-1)*(len(trace)-1))
            limits[begin:] = .02
            scale=(source_count-1)/(len(trace)-1)
            for i in range(begin,len(speeds)):
                left,right=i/fps*scale,(i+1)/fps*scale
                if right>action['takeoff_time'] and left<action['landing_time']:
                    limits[i]=expected*scale
            for i in range(begin,len(trace)):
                row=rows[i]
                lowest=min(float((rotate(trace[i]['entities'][eid]['quaternion'],entities[eid]['vertices'])+
                    trace[i]['entities'][eid]['position'])[:,2].min()) for eid in a['entities'])
                floor=support.ground(*row['position'][:2],near=lowest-row['hop_m'])
                ground_gap=max(ground_gap,abs(lowest-row['hop_m']-floor) if floor is not None else math.inf)
                expected_hop=0.
                if action['profile']=='forward_bound':
                    flight=action['landing_time']-action['takeoff_time']
                    elapsed=min(max(i/(len(trace)-1)*(source_count-1)/fps-action['takeoff_time'],0),flight)
                    expected_hop=.5*9.81*elapsed*(flight-elapsed)
                if abs(row['hop_m']-expected_hop)>.01:
                    issues.append(f'NPC {name} action violates ballistic support expectations')
        if (speeds>limits).any():issues.append(f'NPC {name} exceeds its speed limit')
        if slide>.01:issues.append(f'NPC {name} planted foot slides by {slide:.3f} m')
        if gap>.026:issues.append(f'NPC {name} disconnected articulation: {gap:.3f} m')
        if ground_gap>.04:issues.append(f'NPC {name} planted foot lacks ground contact: {ground_gap:.3f} m')
        summary[name]={'motion_mode':a.get('motion_mode','articulated'),'articulation_checked':a.get('motion_mode','articulated')=='articulated','max_root_shape_error_m':shape_error,'active':active,'peak_speed_m_s':peak,'max_planted_slide_m':slide,'max_joint_gap_m':gap,'max_ground_gap_m':ground_gap,
                       'path_length_m':float(speeds.sum()/fps),'start_time_s':rows[0]['world_time_s'],'end_time_s':rows[-1]['world_time_s']}
    return issues,summary


def frame_state(rows, frame, count):
    """Read a baked native timeline at normalized shot time, including longer repair renders."""
    require(rows and count >= 2 and 0 <= frame < count, 'Invalid native timeline sample')
    if len(rows) == count:
        return rows[frame]
    x = frame * (len(rows) - 1) / (count - 1)
    lo, hi = int(math.floor(x)), min(len(rows) - 1, int(math.floor(x)) + 1)
    alpha = x - lo
    a, b = rows[lo], rows[hi]
    from copy import deepcopy
    result = deepcopy(a if alpha < .5 else b)
    for key in ('position', 'quaternion', 'world_time_s', 'speed_m_s', 'hop_m', 'support_z', 'velocity'):
        if key in a and key in b:
            left, right = np.asarray(a[key], dtype=float), np.asarray(b[key], dtype=float)
            if key == 'quaternion' and float(np.dot(left, right)) < 0:
                right = -right
            value = left * (1 - alpha) + right * alpha
            if key == 'quaternion':
                value /= np.linalg.norm(value)
            result[key] = value.tolist()
    if 'gait_phase' in a and 'gait_phase' in b:
        delta = (b['gait_phase'] - a['gait_phase'] + .5) % 1 - .5
        result['gait_phase'] = (a['gait_phase'] + delta * alpha) % 1
    for i, contact in enumerate(result.get('contacts', [])):
        contact['position'] = ((1 - alpha) * np.asarray(a['contacts'][i]['position'])
                               + alpha * np.asarray(b['contacts'][i]['position'])).tolist()
    result['source_sample'] = {'lower': lo, 'upper': hi, 'weight': alpha, 'source_count': len(rows), 'render_count': count}
    return result
