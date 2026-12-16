"""Seeded free exploration proposals; complex actions remain with the charged planner."""
from __future__ import annotations

import math
import random
from copy import deepcopy
from itertools import product

import numpy as np

from ...proxy.camera_metrics import DEFAULT as CAMERA_DEFAULTS
from ...proxy.testsets import comparison_case, overlapping
from ...world import volume as volumes
from . import plan as plans
from .diversity import assess, check_shot
from .route import Walkways
from .exploration import check_observations


def brisk_enough(segments, duration):
    """Use measured camera speeds for both sampling and final compilation."""
    fast = sum(s['end'] - s['start'] for s in segments if s['measured'] == 'fast')
    return fast >= duration * CAMERA_DEFAULTS['brisk_fraction']


def profile(slot):
    """Only an explicit, measurable objective can bypass semantic planning."""
    request = ((slot.get('objective') or {}).get('context') or {}).get('sampling_profile')
    if (isinstance(request, dict) and set(request) == {'kind', 'min_path_m'}
            and request['kind'] == 'camera_revisit' and slot['content'] == 'camera_exploration'
            and type(request['min_path_m']) in (int, float) and math.isfinite(request['min_path_m'])
            and request['min_path_m'] >= 2):
        return request
    return None


def objective_checks(slot, planned, camera):
    """The sampler and formal compiler enforce the same declared objective."""
    request = profile(slot)
    if request is None:
        return []
    eye = np.asarray([k[1] for k in camera['eye']], float)
    distance = float(np.linalg.norm(np.diff(eye, axis=0), axis=1).sum())
    issues = []
    if distance < request['min_path_m']:
        issues.append(f"Camera revisit needs at least {request['min_path_m']:.3f} m of measured travel")
    if (planned.get('shot', {}).get('motion') != 'revisit'
            or not {'establish', 'reveal', 'return'} <= set(planned.get('shot', {}).get('phases', []))):
        issues.append('Camera revisit must establish, reveal and return with an actual revisit motion')
    if np.linalg.norm(eye[-1] - eye[0]) > max(1., .25 * distance):
        issues.append('Camera revisit must return to the opening area')
    return issues


def eligible(slot):
    if slot.get('objective') and profile(slot) is None:
        return False
    if slot.get('scene_events') or slot.get('person_profile'):
        return False
    if (slot.get('npc_start') or {}).get('policy') in ('behavior','continue'):
        return False
    if slot.get('exploration_route') or slot.get('npc_only') or slot.get('follow'):
        return False
    if slot['content'] in ('camera_exploration', 'animal_nature'):
        return not slot.get('behavior') or slot['behavior'] == 'observe_existing'
    return (slot['content'] == 'human_environment' and slot['viewpoint'] == 'external'
            and slot.get('behavior', 'explore') == 'explore')


def targets(scene):
    actors = (getattr(scene,'npcs',None) or {}).get('actors',[])
    native_ids = {a['id'] for a in actors}
    owned = {eid for a in actors for eid in a['entities']}
    assemblies={}
    for entity in scene.world['entities']:
        group=entity.get('parent') or entity['id'].split('/')[0]
        assemblies.setdefault(group,set()).add(entity['id'])
    native_ids.update(group for group,members in assemblies.items() if members<=owned)
    rows = [(r['id'], r['anchor']) for r in (scene.exploration or {}).get('regions', []) if r['id'] not in native_ids]
    if rows:
        return rows
    groups = {}
    for e in scene.world['entities']:
        if e.get('scope') == 'background' or e['id'] in owned:
            continue
        name = e.get('parent') or e['id'].split('/')[0]
        groups.setdefault(name, []).append(e['position'])
    return [(name, np.mean(points, axis=0).tolist()) for name, points in sorted(groups.items())]


def overview(slots, scene, seed):
    """A cheap batch-wide intent map, available before any detailed model call."""
    observations = targets(scene)
    families = ('advance', 'lateral', 'retreat', 'arc', 'look_back', 'observe')
    return [{'id':s['id'], 'content':s['content'], 'viewpoint':s['viewpoint'],
             'gt_start':s['gt_start'], 'source':'procedural' if eligible(s) else 'model',
             'suggested_target':observations[i % len(observations)][0] if observations else None,
             'suggested_motion':families[i % len(families)], 'seed':seed * 1000003 + i,
             'behavior':s.get('behavior'), 'required_route':s.get('exploration_route'),
             'scene_events':s.get('scene_events', []), 'person_profile':s.get('person_profile')}
            for i,s in enumerate(slots)]


class Sampler:
    def __init__(self, compiler, profiles, *, seed, environment, held=()):
        self.compiler = compiler
        self.profiles = profiles
        self.seed, self.environment = seed, environment
        self.held = tuple(held)
        self.observations = targets(compiler.scene)
        self.walk = Walkways(compiler.support, height=compiler.scene.spec.get('person_height', 1.7))
        self.visibility = None

    def close(self):
        if self.visibility is not None:self.visibility.close()

    def sample(self, slot, *, ordinal, accepted=(), round_no=0, attempts=24):
        if not eligible(slot) or not self.observations:
            return None, {'attempts':0, 'reason':'Needs model planning or scene observation targets'}
        rng = random.Random(self.seed * 1000003 + ordinal * 1009 + round_no * 7919)
        failures = []
        # Allow one local retry budget only when a candidate would otherwise
        # reach compilation and fail between its camera keys.
        retry_volume = False
        for attempt in range(2 * attempts):
            if attempt == attempts and not retry_volume:
                break
            try:
                proposal = self._candidate(slot, ordinal + attempt, rng)
                issues = plans.check_case(proposal, slot, duration=self.compiler.duration,
                    environment=self.environment, groups=set(self.compiler.groups), entities=set(self.compiler.entities),
                    exploration=self.compiler.scene.exploration, npcs=self.compiler.scene.npcs)
                camera, _ = self.compiler._camera(proposal, {})
                if self.held:
                    candidate = comparison_case({'camera': camera})
                    if any(overlapping(candidate, case) for case in self.held):
                        issues.append('Route overlaps an excluded historical observation')
                if slot.get('speed_profile')=='brisk':
                    speeds=self.compiler.camera_speed({'camera':camera},proposal['camera']['segments'])
                    if not brisk_enough(speeds, self.compiler.duration):
                        issues.append('Brisk sampling needs 65% measured fast time')
                if issues:
                    raise ValueError('; '.join(issues[:2]))
                from .framing import opening
                for target in proposal['shot']['targets']:
                    # An environment feature may be cropped or revealed after establishment.
                    # Its useful post-opening view is checked below; a whole-assembly rule
                    # would reject large surroundings and bias all samples toward small actors.
                    if target in self.compiler.groups and slot['content']!='camera_exploration':
                        lo,hi=self.compiler.groups[target]
                        corners=list(product(*zip(lo,hi)))
                        if not opening(camera,corners,size=self.compiler.scene.proxy.get('size',[768,416])):
                            issues.append('Opening crops the primary observation target; establish a wider context')
                issues += self.compiler._camera_clearance(camera)
                issues += check_observations(self.compiler,proposal,{'camera':camera},{})
                if proposal['people'] and slot['viewpoint']=='external':
                    from .framing import assess as assess_framing
                    person=proposal['people'][0];path=person['path']
                    height=proposal['subjects'][0]['size_m'][2]
                    def bounds_at(fraction):
                        xy=[np.interp(fraction*self.compiler.duration,
                            [k['t'] for k in path],[k['at'][axis] for k in path]) for axis in (0,1)]
                        floor=self.walk.ground(*xy)
                        return [[xy[0]+x,xy[1]+y,floor+z]
                                for x in (-.3,.3) for y in (-.22,.22) for z in (0,height)]
                    framing=assess_framing(camera,bounds_at,size=self.compiler.scene.proxy.get('size',[768,416]))
                    if not framing['passed']:issues.append('Third-person body cropped or too small after opening')
                    if not slot['gt_start'] and self.compiler.scene.spec.get('targets'):
                        context=np.mean(self.compiler.scene.spec['targets'],axis=0)
                        points=bounds_at(0)+[(context+[0,0,z]).tolist() for z in (-1.,1.)]
                        if not opening(camera,points,size=self.compiler.scene.proxy.get('size',[768,416])):
                            issues.append('Opening omits the principal person or scene context')
                if issues:
                    raise ValueError('; '.join(issues[:2]))
                if self.visibility is None:
                    from ...proxy.probe import Probe
                    self.visibility=Probe(self.compiler.scene.world,[],probe_radius=.06)
                indices=np.linspace(int(self.compiler.frames*.2),self.compiler.frames-1,5).round().astype(int)
                # Test the intended landmark, not an arbitrary clear ray into empty space.
                goal=proposal['camera']['keys'][1]['look']
                visible=self.visibility.lines_of_sight([camera['eye'][i][1] for i in indices],
                    [goal for _ in indices],allowed=proposal['shot']['targets'])
                if sum(visible)<4:issues.append('Observation rays blocked by foreground geometry')
                from .framing import project,camera_at
                framed=0
                for i in indices:
                    xy,depth=project([goal],camera_at(camera,i/(self.compiler.frames-1)),
                        self.compiler.scene.proxy.get('size',[768,416])[0]/self.compiler.scene.proxy.get('size',[768,416])[1])
                    framed+=bool(depth[0]>.05 and np.all(xy[0]>.05) and np.all(xy[0]<.95))
                if framed<4:issues.append('Intended observation target leaves the useful picture')
                if check_shot(proposal, camera):
                    proposal['shot']['motion'] = 'observe'
                    proposal['title']='Free observation: '+', '.join(proposal['shot']['targets'])
                    proposal['shot']['objective']='Observe from a continuous supported change of viewpoint'
                    proposal['story']='Establish the shared location, then observe the target from a new supported position.'
                issues += objective_checks(slot, proposal, camera)
                if not issues:
                    issues = self.compiler._camera_volume_checks({'camera': camera})
                    retry_volume |= bool(issues)
                if issues:
                    raise ValueError('; '.join(issues[:2]))
                duplicate = any(assess({'previous':p, 'candidate':proposal}, duration=self.compiler.duration,
                                      preferred=['previous'])['near_duplicates'] for p in accepted)
                if duplicate:
                    raise ValueError('Near duplicate proposal')
                return proposal, {'attempts':attempt+1, 'rejections':failures[-4:]}
            except ValueError as error:
                failures.append(str(error)[:300])
        return None, {'attempts':len(failures), 'rejections':failures[-4:], 'reason':'Sampling exhausted; model fallback'}

    def _candidate(self, slot, ordinal, rng):
        c = self.compiler; duration = c.duration
        name, anchor = self.observations[ordinal % len(self.observations)]
        anchor = np.asarray(anchor, float)
        if slot['content'] == 'animal_nature':
            animals = [t for t in (c.scene.exploration or {}).get('motion_targets', []) if t.get('kind')=='animal']
            if not animals:
                raise ValueError('No existing animal target; requires planning')
            animal = animals[ordinal % len(animals)]; name=animal['id']; anchor=np.asarray(animal['pivot'],float)
        focus = anchor + [0,0,.85]
        if slot['content']=='camera_exploration':
            hints=[r['look_at'] for r in (c.scene.exploration or {}).get('routes',[])
                   if name in r.get('regions',[]) and r.get('look_at')]
            if hints:
                focus=np.asarray(rng.choice(hints),float)
                groups=[(g,lo,hi) for g,(lo,hi) in c.groups.items()
                        if (hi-lo)[2]>.2 and max((hi-lo)[:2])<20]
                if groups:
                    name,_,_=min(groups,key=lambda row:np.linalg.norm(np.maximum(row[1]-focus,0)+np.maximum(focus-row[2],0)))
        forward = anchor[:2] - np.asarray(c.gt['eye'][:2])
        forward /= max(float(np.linalg.norm(forward)), 1e-6)
        if np.linalg.norm(forward)<.1:forward=np.array([0.,1.])
        revisit = profile(slot)
        brisk = slot.get('speed_profile') == 'brisk'
        if not slot['gt_start'] or (brisk and revisit):
            angle=rng.uniform(-math.pi,math.pi)
            forward=np.array([math.cos(angle),math.sin(angle)])
        side = np.array([forward[1],-forward[0]])
        scale = min(1., float(np.ptp(np.asarray(c.volume['ground']),axis=0).min()) / 20.)
        local=not brisk and not slot['gt_start'] and rng.random()<.35
        radius=rng.uniform(.5,3.) if local else rng.uniform(5.,13.)
        first = anchor[:2] - forward * radius * scale + side * rng.uniform(-3. if local else -7.,3. if local else 7.) * scale
        motion = ('advance','lateral','retreat','arc','look_back','observe')[ordinal % 6]
        if revisit: motion = ('advance', 'lateral', 'arc')[ordinal % 3]
        if brisk:motion=('advance','lateral','retreat')[ordinal % 3]
        if slot['gt_start'] and motion in ('retreat','arc'):
            motion='advance'
        establish, reveal = duration * .2, duration * .65
        if brisk and revisit:
            reveal = duration * .6
            if slot['gt_start']:
                first = np.asarray(c.gt['eye'][:2])
            distance = max(revisit['min_path_m'] * .51, duration * .4 * rng.uniform(1.8, 2.2))
        else:
            distance = rng.uniform(13.,20.) if brisk else (rng.uniform(.6,2.5) if local else rng.uniform(2.5,7.) * max(.3, scale))
        if motion=='advance': last=first+forward*distance
        elif motion=='retreat':last=first-forward*distance
        elif motion in ('lateral','observe','look_back'):last=first+side*distance
        else:
            angle=rng.choice((-1,1))*rng.uniform(.5,1.)
            rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
            last=anchor[:2]+rotation@(first-anchor[:2])
        if slot['gt_start']:
            start=np.asarray(c.gt['eye'][:2]); delta=last-start
            cap=22. if slot.get('speed_profile')=='brisk' else 11.
            last=start+delta*min(1.,cap/max(float(np.linalg.norm(delta)),1e-6))
            first=start
        if brisk and revisit and not volumes.contains_xy(c.volume, *last):
            # A short room can fit a fast return trip with a longer establishing shot.
            last = np.asarray(volumes.clamp_xy(c.volume, *last))
            distance = float(np.linalg.norm(last - first))
            leg = min(duration * .4, distance / 1.8)
            if leg * 2 < duration * CAMERA_DEFAULTS['brisk_fraction'] or distance * 2 < revisit['min_path_m']:
                raise ValueError('Insufficient room for the requested fast revisit')
            establish, reveal = duration - 2 * leg, duration - leg
        human = slot['content']=='human_environment'
        subjects=[];people=[]
        if human:
            if c.scene.npcs and any(a.get('kind')=='person' for a in c.scene.npcs.get('actors',[])):
                raise ValueError('Native people require planned role selection, not a duplicate introduced actor')
            categories=sorted(self.profiles)
            if not categories:raise ValueError('Random human exploration needs a bound person profile')
            category=categories[ordinal % len(categories)]
            root=anchor[:2]-forward*rng.uniform(1.,5.)+side*rng.uniform(-3.,3.)
            end=root+side*rng.uniform(1.2,3.5)+forward*rng.uniform(-.5,1.5)
            for u in np.linspace(0,1,16):
                if self.walk.ground(*(root*(1-u)+end*u)) is None:
                    raise ValueError('No supported free walking path')
            h=c.scene.spec.get('person_height',1.7)
            subjects=[{'id':'walker','kind':'person','category':category,
                       'description':self.profiles[category]['description'],'size_m':[.5,.32,h]}]
            people=[{'subject':'walker','path':[{'t':0,'at':root.tolist()},{'t':duration,'at':end.tolist()}]}]
            floor=self.walk.ground(*root)
            focus=np.r_[.5*(root+end),floor+h*.55]
            name='walker'
            if not slot['gt_start']:
                delta=last-first
                first=focus[:2]-forward*rng.uniform(12.,22.)*max(.5,scale)+side*rng.uniform(-4.,4.)
                last=first+delta
        keys=[]
        for t,u in ((0.,0.),(min(1.5,duration*.2),0.),(duration*.55,.5),(duration,1.)):
            xy=first*(1-u)+last*u
            if not volumes.contains_xy(c.volume,*xy):raise ValueError('Camera outside completed volume')
            found=c._surface(xy)
            if found is None:raise ValueError('No camera support')
            lo,hi=c.volume['eye_above_ground']
            height=rng.uniform(max(lo,min(2.,hi)),max(lo,min(8.,hi)))
            height=float(np.clip(height,*c.volume['eye_above_ground']))
            if keys:height=keys[0]['z']-c._surface(first)[0]
            look=focus.tolist()
            if human and u==0.:
                context=c.scene.spec.get('targets')
                look=((focus+np.mean(context,axis=0))/2 if context else focus+[0,0,1.]).tolist()
            if motion=='look_back' and u==1.:look=[*(xy-forward*10),found[0]+height]
            keys.append({'t':t,'eye':xy.tolist(),'z':found[0]+height,'look':look,
                         'fov_scale':1.25 if u<.5 else rng.uniform(.9,1.2)})
        case={'id':slot['id'],'title':f'Free {motion}: {name}',
              'story':f'Establish the shared location, then {motion} to observe {name} from continuous supported positions.',
              'content':slot['content'],'viewpoint':slot['viewpoint'],'gt_start':slot['gt_start'],
              'subjects':subjects,'people':people,'things':[],
              'camera':{'keys':keys,'segments':([
                  {'start':0,'end':min(1.5,duration*.2),'speed':'slow','purpose':'Establish location'},
                  {'start':min(1.5,duration*.2),'end':duration,'speed':'fast','purpose':'Useful camera translation'}]
                  if brisk else [{'start':0,'end':duration,'speed':'medium','purpose':'Supported free exploration'}])},
              'shot':{'objective':f'Observe {name} with {motion}', 'motion':motion,
                      'phases':['establish','approach' if motion=='advance' else 'observe'], 'targets':[name]},
              'end_state':f'Continuous observation of {name}; original scene subjects remain present.'}
        if revisit:
            # Reuse the spatial sampler, but compose an outward and returning observation.
            # Formal compilation measures the path; a profile is not a label-only difficulty claim.
            start, finish = deepcopy(keys[0]), deepcopy(keys[-1])
            case['camera']['keys'] = [start, {**deepcopy(start), 't': establish},
                                      {**finish, 't': reveal}, {**deepcopy(start), 't': duration}]
            distance = float(np.linalg.norm(np.asarray(finish['eye']) - start['eye']))
            def band(seconds):
                speed = distance / seconds
                return 'stationary' if speed < .05 else 'slow' if speed < .7 else 'medium' if speed < 1.7 else 'fast'
            case['camera']['segments'] = [
                {'start': 0, 'end': establish, 'speed': 'stationary', 'purpose': 'Establish the observation area'},
                {'start': establish, 'end': reveal, 'speed': band(reveal-establish), 'purpose': 'Reveal through displacement'},
                {'start': reveal, 'end': duration, 'speed': band(duration-reveal), 'purpose': 'Return to inspect the spatial relationship'}]
            case['shot'].update(motion='revisit', phases=['establish', 'traverse', 'reveal', 'return'],
                                objective=f'Establish {name}, reveal it through displacement, then return to the opening area')
            case['title'] = f'Reveal and revisit: {name}'
            case['story'] = f'Establish {name} in its surroundings, reveal its spatial relationship from another supported position, then revisit the opening view.'
        case['shot']['environment'] = [{'start': 0, 'end': duration, 'targets': [name],
            'description': f'Keep the observed surfaces and spatial context of {name} consistent with the proxy as the view changes.'}]
        if slot.get('npc_start'):
            case['npc_start']=deepcopy(slot['npc_start'])
        regions=(c.scene.exploration or {}).get('regions',[])
        if regions and slot.get('allow_free_exploration'):
            region=min(regions,key=lambda r:np.linalg.norm(np.asarray(r['anchor'])-anchor))
            case['exploration']={'mode':'free','stages':[
                {'start':0,'end':duration*.4,'region':region['id'],'purpose':'Establish location'},
                {'start':duration*.4,'end':duration,'region':region['id'],'purpose':'Inspect from a new supported position'}]}
        return case
