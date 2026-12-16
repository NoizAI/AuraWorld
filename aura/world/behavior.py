"""Deterministic fixed-tick actor simulation, independent of camera and renderer."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math

import numpy as np

from ..core import digest, require
from .geometry import axisquat, multiply, rotate

HZ = 120
CONTROLLER_VERSION = 3


def inside(p, polygon):
    x, y = p[:2]
    hit = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        v = np.asarray(b) - a
        u = np.clip(np.dot(np.asarray([x,y]) - a, v) / max(np.dot(v,v), 1e-12), 0, 1)
        if np.linalg.norm(np.asarray(a) + u*v - [x,y]) < 1e-7:
            return True
        if (a[1] > y) != (b[1] > y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:
            hit = not hit
    return hit


def _random(seed, name, n):
    return int.from_bytes(hashlib.sha256(f'{seed}:{name}:{n}'.encode()).digest()[:8], 'big') / 2**64


def _align(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a /= max(np.linalg.norm(a), 1e-12); b /= max(np.linalg.norm(b), 1e-12)
    dot = float(np.clip(np.dot(a,b), -1, 1))
    if dot > 1-1e-10:
        return [0,0,0,1]
    axis = np.cross(a,b)
    if np.linalg.norm(axis) < 1e-8:
        axis = np.cross(a, [1,0,0] if abs(a[0]) < .8 else [0,1,0])
    return axisquat((axis / np.linalg.norm(axis)).tolist(), math.degrees(math.acos(dot)))


class Simulation:
    def __init__(self, world, asset, *, seed=0, snapshot=None, world_binding=None):
        self.world, self.asset, self.seed = world, asset, seed
        self.entities = {e['id']:e for e in world['entities']}
        self.actors = {a['id']:a for a in asset['actors']}
        owned = {eid for a in asset['actors'] for eid in a['entities']}
        self.binding = digest({'controller':CONTROLLER_VERSION,'world':world_binding or digest(world),'asset':asset,
            'rest':[{k:e.get(k) for k in ('id','position','quaternion','vertices','indices')} for eid,e in sorted(self.entities.items()) if eid in owned],
            **({'gait_channels_runtime':'distance_envelope'} if any(a.get('gait_channels') for a in asset['actors']) else {})})
        self.tick = 0
        self.states = {}
        for name,a in sorted(self.actors.items()):
            self.states[name] = {'position':list(a['pivot']), 'yaw':0., 'speed':0., 'target':1,
                'direction':1, 'wait':0., 'decision':0, 'distance':0., 'activity':'rest',
                'feet':[{'position':list(l['ankle']), 'yaw':0., 'phase':l['phase'], 'contact':True} for l in a.get('limbs',[])]}
            if a.get('gait_channels'):
                self.states[name]['gait_weight']=0.
        if snapshot is not None:
            require(snapshot.get('schema') == 'worldharness-npc-snapshot-v1' and snapshot['binding'] == self.binding and snapshot['seed'] == seed, 'NPC snapshot binding/seed mismatch')
            require(type(snapshot['tick']) is int and snapshot['tick'] >= 0 and set(snapshot['actors']) == set(self.actors), 'Invalid NPC snapshot state')
            for name,a in self.actors.items():
                if a.get('gait_channels'):
                    state=snapshot['actors'][name]
                    weight=state.get('gait_weight') if isinstance(state,dict) else None
                    require(type(weight) in (int,float) and math.isfinite(weight) and 0<=weight<=1,
                            'NPC snapshot has missing or invalid gait envelope state')
            self.tick, self.states = snapshot['tick'], deepcopy(snapshot['actors'])

    def snapshot(self):
        return {'schema':'worldharness-npc-snapshot-v1', 'binding':self.binding, 'seed':self.seed,
                'tick':self.tick, 'actors':deepcopy(self.states)}

    def advance(self, time_s):
        target = round(time_s * HZ)
        require(abs(target/HZ-time_s) < 1e-7, 'NPC times must align to simulation ticks')
        require(target >= self.tick, 'Restore a snapshot to seek backwards')
        while self.tick < target:
            self._step()
            self.tick += 1
        return self

    def _step(self):
        dt = 1/HZ
        for name,a in sorted(self.actors.items()):
            if not a['dynamic']:
                continue
            s = self.states[name]; old = np.asarray(s['position']); yaw0 = s['yaw']
            if s['wait'] > 0:
                s['wait'] = max(0, s['wait']-dt); s['speed'] = 0.; s['activity'] = 'observe'
            else:
                delta = np.asarray(a['path'][s['target']])-old
                length = float(np.linalg.norm(delta[:2]))
                if length < .015 and s['speed'] <= a['acceleration_m_s2']*dt:
                    if s['target'] in (0,len(a['path'])-1):
                        s['direction'] *= -1
                    s['target'] += s['direction']; s['decision'] += 1
                    lo,hi = a.get('dwell_s',[.6,1.4]);s['wait']=lo+(hi-lo)*_random(self.seed,name,s['decision'])
                    s['speed']=0.;s['activity']='observe'
                else:
                    forward = np.asarray(a.get('forward',[0,1,0]),float)
                    desired = math.degrees(math.atan2(delta[1],delta[0])-math.atan2(forward[1],forward[0]))
                    turn = (desired-s['yaw']+180)%360-180
                    s['yaw'] += float(np.clip(turn,-a['turn_deg_s']*dt,a['turn_deg_s']*dt))
                    # Reserve the next tick's travel before braking to the endpoint.
                    braking = math.sqrt((a['acceleration_m_s2']*dt)**2 + 2*a['acceleration_m_s2']*length) - a['acceleration_m_s2']*dt
                    speed = min(a['speed_m_s'], braking) if abs(turn)<35 else 0.
                    s['speed'] += float(np.clip(speed-s['speed'],-a['acceleration_m_s2']*dt,a['acceleration_m_s2']*dt))
                    step = min(length,s['speed']*dt)
                    candidate = old + delta * step/max(length,1e-12)
                    require(inside(candidate,a['area']), f'NPC {name} leaves its activity area')
                    blocked = any(other != name and np.linalg.norm(candidate[:2]-np.asarray(state['position'])[:2]) < a['radius_m']+self.actors[other].get('radius_m',.3) and abs(candidate[2]-state['position'][2]) < max(a['height_m'],self.actors[other].get('height_m',1)) for other,state in self.states.items())
                    if blocked:
                        s['speed']=0.;s['activity']='yield'
                    else:
                        s['position']=candidate.tolist();s['activity']='walk' if step>1e-9 else 'turn'
            distance = float(np.linalg.norm(np.asarray(s['position'])-old))
            angular = abs(math.radians(s['yaw']-yaw0))*a['radius_m']*.7
            s['distance'] += distance+angular
            if a.get('motion_mode','articulated')=='articulated':
                stopped=distance+angular<1e-12
                if stopped and any(not f['contact'] for f in s['feet']):
                    s['distance']+=min(.8/HZ,a['stride_m']*.04)
                self._feet(a,s,stopped=stopped)
            if a.get('gait_channels'):
                target=s['speed']/a['speed_m_s'] if s['activity']=='walk' else 0.
                # Fixed-tick envelope: no rest-pose jump, and no ongoing sway while stopped.
                s['gait_weight']+=float(np.clip(target-s['gait_weight'],-dt/.25,dt/.25))

    def _feet(self,a,s,*,stopped=False):
        root = np.asarray(s['position']);pivot=np.asarray(a['pivot']);q=axisquat([0,0,1],s['yaw'])
        forward=rotate(q,[a.get('forward',[0,1,0])])[0]
        for limb,foot in zip(a['limbs'],s['feet']):
            phase=(s['distance']/a['stride_m']+limb['phase'])%1
            previous=foot['phase'];stance=phase<.62
            if stopped and foot['contact']:
                foot['phase']=phase
                continue
            rest=root+rotate(q,[np.asarray(limb['ankle'])-pivot])[0]
            if s['distance']<1e-9:
                foot.update(position=list(limb['ankle']),contact=True,phase=phase);continue
            if not stance:
                u=(phase-.62)/.38;blend=u*u*(3-2*u)
                if previous<.62 or foot['contact']:
                    foot['takeoff']=foot['position'][:]
                start=np.asarray(foot.get('takeoff',foot['position']))
                landing=rest+forward*a['stride_m']*.22
                target=(1-blend)*start+blend*landing
                target[2]+=a.get('step_height_m',.07)*math.sin(math.pi*u)*min(1,s['distance']/.08)
                foot.update(position=target.tolist(),yaw=s['yaw'],contact=False)
            elif previous>=.62:
                foot['position'][2]=float(rest[2]);foot.update(contact=True,yaw=s['yaw'])
            foot['phase']=phase

    def poses(self):
        poses={};metadata={}
        for name,a in sorted(self.actors.items()):
            s=self.states[name];pivot=np.asarray(a['pivot']);root=np.asarray(s['position']);q=axisquat([0,0,1],s['yaw'])
            for eid in a['entities']:
                e=self.entities[eid];poses[eid]={'position':(root+rotate(q,[np.asarray(e['position'])-pivot])[0]).tolist(),'quaternion':multiply(q,e.get('quaternion',[0,0,0,1])),'exists':True}
            if a['dynamic'] and a.get('motion_mode','articulated')=='articulated' and s['distance']>1e-9:
                for limb,foot in zip(a['limbs'],s['feet']):
                    self._limb(a,s,limb,foot,poses)
            weight=s.get('gait_weight',0.)
            if weight:
                envelope=weight*weight*(3-2*weight)
                for channel in a['gait_channels']:
                    angle=channel['amplitude_deg']*envelope*math.sin(2*math.pi*(s['distance']/a['stride_m']+channel['phase']))
                    axis=np.asarray(channel['axis'],float);turn=axisquat(axis/np.linalg.norm(axis),angle)
                    p=np.asarray(channel['pivot'])
                    for eid in channel['entities']:
                        e=self.entities[eid];local=p+rotate(turn,[np.asarray(e['position'])-p])[0]
                        poses[eid]={'position':(root+rotate(q,[local-pivot])[0]).tolist(),
                                    'quaternion':multiply(q,multiply(turn,e.get('quaternion',[0,0,0,1]))),'exists':True}
            attention=a.get('attention')
            if a['dynamic'] and a.get('motion_mode','articulated')=='articulated' and attention and self.tick:
                angle=attention['degrees']*math.sin(self.tick/HZ*1.25)
                turn=axisquat(attention['axis'],angle)
                for eid in attention['entities']:
                    e=self.entities[eid];p=np.asarray(attention['pivot'])
                    local=p+rotate(turn,[np.asarray(e['position'])-p])[0]
                    poses[eid]={'position':(root+rotate(q,[local-pivot])[0]).tolist(),'quaternion':multiply(q,multiply(turn,e.get('quaternion',[0,0,0,1]))),'exists':True}
            metadata[name]={'position':s['position'][:],'quaternion':q,'activity':s['activity'],'speed_m_s':s['speed'],
                'world_time_s':self.tick/HZ,'gait_phase':s['distance']/a.get('stride_m',1)%1 if a.get('motion_mode','articulated')=='articulated' else None,
                'contacts':[{'position':f['position'][:],'planted':f['contact']} for f in s['feet']]}
        return poses,metadata

    def _limb(self,a,s,limb,foot,poses):
        q=axisquat([0,0,1],s['yaw']);pivot=np.asarray(a['pivot']);root=np.asarray(s['position'])
        hip=root+rotate(q,[np.asarray(limb['hip'])-pivot])[0];ankle=np.asarray(foot['position'])
        aa=np.asarray(limb['hip']);bb=np.asarray(limb['knee']);cc=np.asarray(limb['ankle'])
        l1,l2=np.linalg.norm(bb-aa),np.linalg.norm(cc-bb);v=ankle-hip;d=np.linalg.norm(v)
        require(abs(l1-l2)+1e-6<d<l1+l2+.025, 'NPC limb target is unreachable; adjust path/stride/rig')
        direction=v/max(d,1e-12);dist=min(d,l1+l2-1e-7)
        along=(l1*l1-l2*l2+dist*dist)/(2*dist)
        rest_bend=rotate(q,[bb-aa])[0];bend=rest_bend-direction*np.dot(rest_bend,direction)
        if np.linalg.norm(bend)<1e-6:
            bend=rotate(q,[a.get('forward',[0,1,0])])[0];bend-=direction*np.dot(bend,direction)
        bend/=max(np.linalg.norm(bend),1e-12)
        knee=hip+direction*along+bend*math.sqrt(max(0,l1*l1-along*along))
        for ids,start,end,new_start,new_end in ((limb['upper'],aa,bb,hip,knee),(limb['lower'],bb,cc,knee,ankle)):
            turn=_align(end-start,new_end-new_start)
            for eid in ids:
                e=self.entities[eid];poses[eid]={'position':(new_start+rotate(turn,[np.asarray(e['position'])-start])[0]).tolist(),'quaternion':multiply(turn,e.get('quaternion',[0,0,0,1])),'exists':True}
        fq=axisquat([0,0,1],foot['yaw'])
        for eid in limb['foot']:
            e=self.entities[eid];poses[eid]={'position':(ankle+rotate(fq,[np.asarray(e['position'])-cc])[0]).tolist(),'quaternion':multiply(fq,e.get('quaternion',[0,0,0,1])),'exists':True}


def compile_segment(world, asset, *, frames, fps, seed, start_s=0, snapshot=None, world_binding=None):
    require(frames>=2 and HZ%fps==0, 'NPC render fps must divide 120')
    sim=Simulation(world,asset,seed=seed,snapshot=snapshot,world_binding=world_binding)
    sim.advance(start_s);initial=sim.snapshot();tracks={};subjects={}
    for i in range(frames):
        sim.advance(start_s+i/fps);poses,states=sim.poses()
        for eid,pose in poses.items():tracks.setdefault(eid,{'times':[],'poses':[]});tracks[eid]['times'].append(i/(frames-1));tracks[eid]['poses'].append(pose)
        for name,state in states.items():
            a=sim.actors[name];row=subjects.setdefault(name,{'kind':a.get('kind','actor'),'origin':'scene','entities':a['entities'],'motion_source':'persistent_npc','initial_position':state['position'][:],'frames':[]});row['frames'].append(state)
    for row in subjects.values():
        row['displacement_m']=math.dist(row['frames'][0]['position'],row['frames'][-1]['position'])
        row['path_length_m']=sum(math.dist(p['position'],q['position']) for p,q in zip(row['frames'],row['frames'][1:]))
    return {'entity_tracks':tracks,'scene_subjects':subjects,'npc_simulation':{'schema':'worldharness-npc-segment-v1','tick_hz':HZ,'seed':seed,'start_time_s':start_s,'end_time_s':start_s+(frames-1)/fps,'initial_snapshot':initial,'end_snapshot':sim.snapshot()}}
