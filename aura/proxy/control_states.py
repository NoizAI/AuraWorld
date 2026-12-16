"""Small visual state cues driven by declared controls; collision geometry is unchanged."""
import numpy as np
from ..core import require
from ..world.geometry import interpolate


def bind(case,world,inventory,frames):
    if not inventory:return
    entities={e['id']:e for e in world['entities']}
    records=[]
    for op in inventory['operations']:
        start = case.get('initial_joints', {}).get(op['joint'], 0.)
        track=case.get('joints',{}).get(op['joint'],[[0.,start],[1.,start]])
        for cue in op.get('visibility_states',[]):
            eid=cue['entity'];entity=entities[eid]
            require(eid not in case.get('entity_tracks',{}),'Control visibility has competing ownership')
            poses=[{'position':entity['position'],'quaternion':entity.get('quaternion',[0,0,0,1]),
                    'exists':abs(float(interpolate(track,float(t))))>cue['threshold']}
                   for t in np.linspace(0,1,frames)]
            case.setdefault('entity_tracks',{})[eid]={'times':np.linspace(0,1,frames).tolist(),'poses':poses}
            records.append({'entity':eid,'joint':op['joint'],'threshold':cue['threshold'],
                            'active_frames':sum(p['exists'] for p in poses)})
    if records:case['control_state_records']=records


def check(case,trace):
    issues=[]
    for cue in case.get('control_state_records',[]):
        track=case.get('joints',{}).get(cue['joint'],[[0.,0.],[1.,0.]])
        for i,frame in enumerate(trace):
            value=frame.get('joints',{}).get(cue['joint'],interpolate(track,i/max(1,len(trace)-1)))
            expected=abs(float(value))>cue['threshold']
            actual=frame['entities'].get(cue['entity'])
            if actual is None or bool(actual.get('exists',True))!=expected:
                issues.append(f"Control state {cue['entity']} disagrees with {cue['joint']} in frame {i}")
                break
    return issues


def validate_joint_tracks(spec,world):
    """Bind secondary controlled assemblies without granting ownership twice."""
    for name,keys in spec.get('joint_controls',{}).items():
        require(name in world.get('joints',{}),'Interaction joint control must be declared')
        joint=world['joints'][name]
        require(not set(joint['members']).intersection(spec['sources']),'Interaction joint control overlaps rigid source ownership')
        require(len(keys)>=2 and keys[0]['t']==0 and keys[-1]['t']>=spec['duration_s']-1/24 and
                all(a['t']<b['t'] for a,b in zip(keys,keys[1:])),
                'Interaction joint controls must span the clip in order')
        require(all(0<=k['t']<=spec['duration_s'] and np.isfinite(k['value']) and
                    joint['limits'][0]<=k['value']<=joint['limits'][1] for k in keys),
                'Interaction joint control exceeds declared limits')
