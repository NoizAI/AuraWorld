"""Event selection and shared source-partition topology; no scene geometry."""
import math

PRISM_FACES = ((0, 2, 1), (3, 4, 5), (0, 1, 4), (0, 4, 3),
               (1, 2, 5), (1, 5, 4), (2, 0, 3), (2, 3, 5))


def check_selection(case, slot, data):
    events = {r['id']: r for r in (data or {}).get('events', [])}
    selected = case.get('scene_events', [])
    out = []
    windows = case.get('event_windows', [])
    seen = set()
    if not isinstance(windows, list):
        return ['event_windows must be an array']
    for window in windows:
        if not isinstance(window, dict) or not {'event', 'start_s'} <= window.keys() or set(window) - {'event', 'start_s', 'required_milestones'}:
            out.append('Invalid event window fields')
            continue
        name, start = window['event'], window['start_s']
        row = events.get(name, {})
        clock = row.get('timeline')
        if name in seen or name not in selected or not clock:
            out.append(f'Event window {name} needs one selected event with a declared timeline')
        seen.add(name)
        if not isinstance(start, (int, float)) or isinstance(start, bool) or not math.isfinite(start) or not clock or not clock['start_range_s'][0] <= start <= clock['start_range_s'][1]:
            out.append(f'Event window {name} start_s={start} outside declared start range')
        if case.get('gt_start') and start != 0:
            out.append(f'Event window {name} cannot advance the exact GT opening state')
        milestones = window.get('required_milestones', [])
        if not isinstance(milestones, list) or any(m not in ('release', 'impact', 'fragmentation') for m in milestones) or len(milestones) != len(set(milestones)):
            out.append(f'Event window {name} has invalid required_milestones')
        elif 'fragmentation' in milestones and not row.get('secondary_fracture'):
            out.append(f'Event window {name} does not declare contact-triggered fragmentation')
    if len(selected) != len(set(selected)) or len(selected) > 3:
        out.append('Duplicate or excessive scene events')
    if slot.get('scene_events') and selected != slot['scene_events']:
        out.append('scene_events must match assigned event coverage exactly')
    sources = set()
    for name in selected:
        if name not in events or events[name]['content'] != case.get('content'):
            out.append('Unknown or incompatible scene event: ' + str(name))
            continue
        row = events[name]
        if sources.intersection(row['sources']):
            out.append('Selected events compete for the same source')
        sources.update(row['sources'])
        if name not in case.get('shot', {}).get('targets', []):
            out.append('Shot must observe the selected event ID')
    if any(r['part'] in sources for r in case.get('parts', [])):
        out.append('Event sources cannot also be controlled by parts')
    profile = slot.get('person_profile')
    persons = [s for s in case.get('subjects', []) if s.get('kind') == 'person']
    if profile and (not persons or any(s.get('category') != profile for s in persons)):
        out.append('Every external case requires the assigned person profile, including exploration')
    try:
        inspection_policy(case, data)
    except ValueError as error:
        out.append(str(error))
    return out


def inspection_policy(case, data):
    """Resolve typed focus only against the selected, frozen capability declaration."""
    from ..core import require
    focus = case.get('shot', {}).get('focus')
    if not focus: return None
    require(set(focus)=={'event','policy'} and focus['policy']=='event_inspection', 'Invalid shot focus')
    name = focus['event']
    rows = {r['id']:r for r in (data or {}).get('events', [])}
    require(name in case.get('scene_events', []) and name in case.get('shot',{}).get('targets',[]),
            'Inspection must target a selected event')
    row = rows.get(name, {})
    require(row.get('type')=='source_release' and row.get('inspection'), 'Event does not authorize inspection')
    policy = {'event':name, **row['inspection']}
    window = next((w for w in case.get('event_windows', []) if isinstance(w,dict) and w.get('event')==name), None)
    if window and row.get('timeline') and isinstance(window.get('start_s'),(int,float)) and window['start_s']>0 and not case.get('gt_start'):
        policy.update(mid_event=True, establish_fraction=0, focus_fraction=0)
    return policy
