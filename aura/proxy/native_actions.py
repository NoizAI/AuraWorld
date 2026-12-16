"""Opt-in rigid native root branches. Persistent simulation remains the default."""
from copy import deepcopy
import math
import numpy as np
from ..core import digest, require
from ..world.geometry import axisquat, multiply, rotate
from ..world.support import Support


def override(result, world, asset, actions, *, frames, fps):
    entities = {e['id']:e for e in world['entities']}
    actors = {a['id']:a for a in asset['actors']}
    owned = set()
    for row in actions:
        name = row['actor']; require(name in actors and name not in owned, 'Duplicate or unknown native action owner')
        owned.add(name); actor = actors[name]
        require(actor['dynamic'], 'Native action requires a dynamic NPC')
        require(actor.get('motion_mode')=='root' and not actor.get('limbs'), 'Native action needs an existing rigid root assembly')
        require(set(row['sources'])==set(actor['entities']), 'Native action must own the exact complete original assembly')
        start_time = result['npc_simulation']['start_time_s']; lo, hi = row['start_window_s']
        require(lo <= start_time <= hi, 'Native action start time outside supported window; use an authored valid window')
        subject = result['scene_subjects'][name]; native = deepcopy(subject['frames'])
        start = math.ceil(row['start_fraction']*(frames-1)); initial = native[start]
        root0 = np.asarray(initial['position']); q0 = np.asarray(initial['quaternion'])
        direction = np.asarray(row['direction_xy'], float)
        if row['profile']=='approach':
            delta = np.asarray(row['target_point'])[:2]-root0[:2]
            require(np.linalg.norm(delta)>row['clearance_m'], 'Native approach starts inside clearance')
            direction = delta/np.linalg.norm(delta)
        forward = np.asarray(actor['forward'])[:2]
        target_yaw = math.atan2(direction[1],direction[0])-math.atan2(forward[1],forward[0])
        initial_yaw = 2*math.atan2(q0[2],q0[3])
        turn = (target_yaw-initial_yaw+math.pi)%(2*math.pi)-math.pi
        turn_s = max(row.get('turn_s', 1.2), abs(math.degrees(turn))/actor['turn_deg_s'])
        takeoff = start/fps+turn_s
        duration = row['duration_s'] if row['profile']=='approach' else math.sqrt(8*row['hop_height_m']/9.81)
        require(takeoff+duration < (frames-1)/fps-.4, 'Native action leaves no supported recovery')
        support = Support({**world, 'entities':[e for e in world['entities'] if e['id'] not in actor['entities']]})
        lower_z = min((rotate(e.get('quaternion',[0,0,0,1]),e['vertices'])+e['position'])[:,2].min()
                      for e in (entities[eid] for eid in actor['entities']))-actor['pivot'][2]
        floor0 = support.ground(*root0[:2],near=root0[2]+lower_z)
        require(floor0 is not None and abs(root0[2]+lower_z-floor0)<.04, 'Native initial assembly is unsupported')
        action_rows = []
        for n in range(start, frames):
            t = n/fps; elapsed = min(max(t-takeoff,0),duration)
            q = axisquat([0,0,1], math.degrees(initial_yaw+turn*min(max((t-start/fps)/turn_s,0),1)))
            root = root0.copy(); root[:2] += direction*elapsed*row['speed_m_s']
            hit = support.ground(*root[:2],near=floor0)
            require(hit is not None and abs(hit-floor0)<.025, 'Native action needs a level measured support path')
            hop = .5*9.81*elapsed*(duration-elapsed) if row['profile']=='forward_bound' else 0.
            root[2] += hop
            airborne = hop>1e-9
            # Check a real support ring and full standing-height corridor, including landing.
            for angle in np.linspace(0,2*math.pi,9)[:-1]:
                xy = root[:2]+actor['radius_m']*np.asarray([math.cos(angle),math.sin(angle)])
                floor = support.ground(*xy,near=hit)
                require(floor is not None and abs(floor-hit)<.04, 'Native support footprint leaves level ground')
                require(support.clear(*xy, hit+.08, actor['height_m']+row.get('hop_height_m',0)), 'Native action corridor obstructed')
            phase = 'turn' if t<takeoff else 'airborne' if airborne else 'travel' if elapsed<duration else 'recovered'
            velocity = [*(direction*row['speed_m_s'] if 0<t-takeoff<duration else np.zeros(2)),
                        .5*9.81*(duration-2*elapsed) if airborne else 0.]
            state = {**deepcopy(initial), 'position':root.tolist(), 'quaternion':q,
                'world_time_s':start_time+t, 'activity':phase, 'speed_m_s':float(np.linalg.norm(velocity)),
                'controller':'native_action', 'action':row['id'], 'airborne':airborne,
                'support_z':hit, 'hop_m':hop, 'velocity':list(velocity), 'gravity':[0,0,-9.81], 'contacts':[]}
            native[n] = state; action_rows.append({'frame':n, **state})
            for eid in actor['entities']:
                e = entities[eid]
                result['entity_tracks'][eid]['poses'][n] = {
                    'position':(root+rotate(q,np.asarray(e['position'])-actor['pivot'])).tolist(),
                    'quaternion':multiply(q,e.get('quaternion',[0,0,0,1])), 'exists':True}
        clearance = clearance_check(result, entities, actor, row, start, frames)
        # No second track or geometry is created. Ownership transfers in this one compiled timeline.
        subject['frames']=native; subject['action_override']=row['id']
        subject['path_length_m']=sum(math.dist(a['position'],b['position']) for a,b in zip(native,native[1:]))
        subject['displacement_m']=math.dist(native[0]['position'],native[-1]['position'])
        record={'id':row['id'], 'actor':name, 'asset_sha256':digest(row), 'profile':row['profile'],
                'start_frame':start, 'end_frame':frames-1, 'takeoff_time':takeoff, 'landing_time':takeoff+duration,
                'speed_m_s':row['speed_m_s'], 'hop_height_m':row.get('hop_height_m',0),
                'sources':actor['entities'], 'source_hashes':{eid:digest(entities[eid]) for eid in actor['entities']},
                'frames':action_rows, 'gravity':[0,0,-9.81], 'track_owner':'native_action',
                'clearance':clearance, 'continuation':'reject; branch snapshot is descriptive, not a persistent-controller rejoin'}
        result['npc_simulation'].setdefault('action_overrides',[]).append(record)
        result.setdefault('action_events',[]).extend([
            {'kind':'native_action','phase':'begin','subject':name,'action':row['id'],'time':start/fps,'frame':start,'owner':'native_action'},
            {'kind':'native_action','phase':'takeoff' if row['profile']=='forward_bound' else 'travel','subject':name,'action':row['id'],
             'time':takeoff,'gravity':[0,0,-9.81]},
            {'kind':'native_action','phase':'landing' if row['profile']=='forward_bound' else 'stop','subject':name,'action':row['id'],'time':takeoff+duration}])
    if actions:
        end = deepcopy(result['npc_simulation']['end_snapshot'])
        for name in owned:
            final=result['scene_subjects'][name]['frames'][-1]
            end['actors'][name].update(position=final['position'],yaw=math.degrees(2*math.atan2(final['quaternion'][2],final['quaternion'][3])),
                                      speed=0.,activity='branch_recovered',controller='native_action')
        end['schema']='worldharness-npc-action-branch-v1';end['continuation_supported']=False
        end['rendered_entities']={eid:deepcopy(result['entity_tracks'][eid]['poses'][-1]) for name in owned for eid in actors[name]['entities']}
        result['npc_simulation']['end_snapshot']=end
    return result


def clearance_check(result, entities, actor, row, start, frames):
    """Actual original convex part shapes against the named existing triangle surfaces."""
    import pybullet as p
    require(row.get('clearance_entities'), 'Native action needs exact clearance geometry')
    client=p.connect(p.DIRECT); kw={'physicsClientId':client}
    minimum=math.inf
    try:
        triangles=[]
        for eid in row['clearance_entities']:
            e=entities[eid]
            vertices=rotate(e.get('quaternion',[0,0,0,1]),e['vertices'])+e['position']
            triangles.extend(vertices[np.asarray(e['indices']).reshape(-1,3)].reshape(-1,3).tolist())
        require(triangles, 'Native clearance geometry has no triangles')
        # Bullet's in-memory command has a bounded vertex payload. Partition on
        # triangle boundaries without dropping or simplifying any surface.
        obstacles=[]
        for offset in range(0,len(triangles),30000):
            part=triangles[offset:offset+30000]
            shape=p.createCollisionShape(p.GEOM_MESH,vertices=part,indices=list(range(len(part))),
                                         flags=p.GEOM_FORCE_CONCAVE_TRIMESH,**kw)
            obstacles.append(p.createMultiBody(0,shape,**kw))
        lower,upper=np.asarray(row['bounds'])
        for eid in actor['entities']:
            e=entities[eid]
            shape=p.createCollisionShape(p.GEOM_MESH,vertices=e['vertices'],**kw)
            body=p.createMultiBody(0,shape,**kw)
            for n in range(start,frames):
                pose=result['entity_tracks'][eid]['poses'][n]
                points=rotate(pose['quaternion'],e['vertices'])+pose['position']
                require((points>=lower).all() and (points<=upper).all(), 'Native action leaves its locality bounds')
                p.resetBasePositionAndOrientation(body,pose['position'],pose['quaternion'],**kw)
                for obstacle in obstacles:
                    hits=p.getClosestPoints(body,obstacle,row['clearance_m']+.1,**kw)
                    if hits:minimum=min(minimum,min(h[8] for h in hits))
                    require(not any(h[8]<row['clearance_m'] for h in hits), 'Native action violates measured safety clearance')
            p.removeBody(body,**kw)
    finally:p.disconnect(client)
    return {'minimum_distance_m':minimum if math.isfinite(minimum) else None,
            'distance_lower_bound_m':row['clearance_m']+.1 if not math.isfinite(minimum) else minimum,
            'required_distance_m':row['clearance_m'],'sources':row['clearance_entities'],
            'measurement':'original convex part hulls against original named surface triangles; every action frame'}
