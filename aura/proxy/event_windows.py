"""Extract clip-local tracks from a continuously simulated, declared event clock."""
from copy import copy, deepcopy
from ..core import require


def compile_window(c, case, row, window, compile_event):
    clock = row['timeline']
    requested = window['start_s']
    offset = round(requested*c.fps)
    require(abs(offset/c.fps-requested) <= 1e-5,
            f"Event {row['id']} start_s={requested:g} must align to a {c.fps:g}fps sample")
    start = offset/c.fps
    require(offset+c.frames <= round(clock['duration_s']*c.fps),
            f"Event {row['id']} window exceeds its declared timeline")
    full = copy(c)
    full.frames = max(offset+c.frames, round(clock['schedule_duration_s']*c.fps))
    full.duration = (full.frames-1)/c.fps
    temp = {'additions':[], 'entity_tracks':{}, 'motion_subjects':[],
            'action_events':[], 'description':''}
    positions, checks, evidence = compile_event(full, temp, row)
    end = (c.frames-1)/c.fps

    def local(value):
        if isinstance(value, list):
            return [local(v) for v in value]
        if not isinstance(value, dict):
            return value
        result = {k:local(v) for k,v in value.items()}
        for key in ('frame', 'release_frame', 'measurement_frame', 'settled_from_frame'):
            if isinstance(value.get(key), (int, float)):
                result[key] = value[key]-offset
        for key in ('time', 'release_time', 'physical_time'):
            if isinstance(value.get(key), (int, float)):
                result[key] = value[key]-start
        if 'frame' in value:
            result['event_frame'] = value['frame']
        if 'time' in value:
            result['event_time_s'] = value['time']
        return result

    events = [local(e) for e in temp['action_events'] if start <= e['time'] <= start+end]
    case['additions'].extend(temp['additions'])
    case['motion_subjects'].extend(temp['motion_subjects'])
    case['action_events'].extend(events)
    for name, track in temp['entity_tracks'].items():
        case['entity_tracks'][name] = {**track, 'times':[n/(c.frames-1) for n in range(c.frames)],
                                      'poses':track['poses'][offset:offset+c.frames]}
    # Solver trajectories and substep IDs remain on the original clock. In particular,
    # frame - release_frame still indexes its original velocity samples correctly.
    result = {**evidence, 'release_frame':evidence['release_frame']-offset,
              'release_time':evidence['release_time']-start,
              'stages':{k:v-offset for k,v in evidence['stages'].items()}}
    for key in ('linkage', 'contacts', 'landings', 'fractures'):
        if key in evidence:
            result[key] = local(evidence[key])
    for landing in result.get('landings', []):
        landing['post_contact_frames'] = c.frames-1-landing['measurement_frame']
        landing['settled_frames'] = min(landing['settled_frames'], c.frames)
    # Contact/fragmentation checks of the visible clip must not accept hidden pre-roll.
    result['contacts'] = [e for e in result.get('contacts', []) if 0 <= e['frame'] < c.frames]
    result['landings'] = [e for e in result.get('landings', []) if 0 <= e['measurement_frame'] < c.frames]
    result['fractures'] = [e for e in result.get('fractures', []) if 0 <= e['frame'] < c.frames]
    observed = {
        'release': [e for e in events if e.get('trigger') == 'authored_pre_cut_seam_release'],
        'impact': [e for e in result['contacts'] if e.get('normal_force', 0)>0],
        'fragmentation': result['fractures'],
    }
    for milestone in window.get('required_milestones', []):
        hits = observed[milestone]
        checks.append({'name':row['id']+':window:'+milestone,
                       'status':'PASS' if hits else 'FAIL', 'clip_interval_s':[0,end],
                       'event_interval_s':[start,start+end],
                       'observed_times_s':[e['time'] for e in hits]})
    sample = offset-evidence['release_frame']
    result['window'] = {
        'requested_start_s':requested, 'actual_start_s':start,
        'event_start_frame':offset, 'clip_frames':c.frames,
        'schedule_duration_s':clock['schedule_duration_s'], 'simulated_frames':full.frames,
        'time_scale':1, 'solver_clock':'event time; velocities indexed from original release',
        'required_milestones':window.get('required_milestones', []),
        'opening_state':{name:{'pose':deepcopy(track['poses'][offset]),
            'velocity':deepcopy(evidence['solver']['velocities'].get(name, [])[sample])
                       if 0 <= sample < len(evidence['solver']['velocities'].get(name, [])) else None}
            for name,track in temp['entity_tracks'].items()},
        'pre_roll_events':[e for e in temp['action_events'] if e['time']<start],
        'history_landings':evidence.get('landings', []),
    }
    return positions[offset:offset+c.frames], checks, result
