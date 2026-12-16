"""Allocate batch slots and validate the planner's response.

Each slot fixes content, viewpoint and starting camera. Speed targets apply
to total time across the batch, measured from compiled camera tracks.
"""
from __future__ import annotations

import random
from fractions import Fraction

from ...core import require
from ...scene.exploration import CONTENTS
from .templates import SHAPES

CONTENT = CONTENTS
VIEWPOINTS = ("first_person", "external")
SPEEDS = ("stationary", "slow", "medium", "fast")
KINDS = ("person", "animal", "object")
SHOT_MOTIONS = ("advance", "retreat", "lateral", "arc", "rise", "lower", "look_back", "tilt", "revisit", "follow", "observe")
SHOT_PHASES = ("establish", "approach", "reveal", "traverse", "observe", "respond", "depart", "look_back", "return")
MODES = ("rest", "path", "carried", "physics")
PART_MOTIONS = ("swing", "turn", "slide", "joint")

#: A zero share excludes that category from the default mix.
DEFAULT_RATIOS = {
    "outdoor": {"content": {"camera_exploration": 35, "human_environment": 30, "human_object": 10,
                            "animal_nature": 10, "new_object": 10, "physics": 0, "scene_control": 5,
                            "transition": 0},
                "viewpoint": {"first_person": 40, "external": 60},
                "gt_start": 0.6, "follow": 0.4,
                "speed": {"stationary": 10, "slow": 30, "medium": 40, "fast": 10}},
    "indoor": {"content": {"camera_exploration": 15, "human_environment": 25, "human_object": 20,
                           "animal_nature": 5, "new_object": 15, "physics": 10, "scene_control": 5,
                           "transition": 5},
               "viewpoint": {"first_person": 40, "external": 60},
               "gt_start": 0.6, "follow": 0.4,
               "speed": {"stationary": 10, "slow": 30, "medium": 40, "fast": 10}},
}
#: `follow`: the fraction of human_environment slots using an external camera following a visible person.

#: Physical behaviour each environment may use. Breakage needs a hard indoor surface to land on.
PHYSICS = {"outdoor": ("fall", "roll", "bounce", "slide"),
           "indoor": ("fall", "roll", "bounce", "slide", "break")}

#: Times a planner rounds (7.96 for a 7.958 s clip) are within this of the clip; the compiler clamps them.
TIME_SLACK = 0.05
#: Most of one case's time that may be a held camera.
MAX_STATIONARY_FRACTION = 0.6


def _exact(count: int, weights: dict, choices) -> dict:
    values = {k: Fraction(str(weights.get(k, 0))) for k in choices}
    total = sum(values.values())
    require(total > 0, "ratios are all zero")
    exact = {k: count * v / total for k, v in values.items()}
    counts = {k: int(v) for k, v in exact.items()}
    for k in sorted(choices, key=lambda k: (-(exact[k] - counts[k]), choices.index(k)))[:count - sum(counts.values())]:
        counts[k] += 1
    return counts


def ratios(environment: str, overrides: dict | None = None) -> dict:
    require(environment in DEFAULT_RATIOS, f"unknown environment {environment!r}")
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_RATIOS[environment].items()}
    for key, value in (overrides or {}).items():
        require(key in out, f"unknown ratio axis {key!r}")
        if isinstance(value, dict):
            known = CONTENT if key == "content" else VIEWPOINTS if key == "viewpoint" else SPEEDS
            require(set(value) <= set(known), f"unknown {key} category in {sorted(value)}")
            out[key] = {k: float(value.get(k, 0)) for k in known}
        else:
            require(0 <= float(value) <= 1, f"{key} is a fraction")
            out[key] = float(value)
    # Viewpoint is derived from case content, not an independent production quota.
    human = sum(out['content'].get(k, 0) for k in ('human_environment', 'human_object'))
    total = sum(out['content'].values())
    out['viewpoint'] = {'first_person': total - human, 'external': human}
    return out


def allocate(count: int, shares: dict, *, seed: int, prefix: str = "c") -> list[dict]:
    """Exact slots: content and viewpoint counts by largest remainder, GT starts by fraction.

    Human actions and follows use external cameras. All other slots explore the scene without
    a person owning the camera. The former independent viewpoint ratio is not applied.
    """
    require(type(count) is int and 1 <= count <= 2000, "batch size must be 1..2000")
    content = _exact(count, shares["content"], CONTENT)
    rng = random.Random(seed)
    rows = [c for c in CONTENT for _ in range(content[c])]
    rng.shuffle(rows)
    human = [i for i in range(count) if rows[i] == "human_environment"]
    follows = set(human[:round(len(human) * float(shares.get("follow", 0)))])
    person_slots = {i for i in range(count) if rows[i] in ('human_environment', 'human_object')}
    first = set(range(count)) - person_slots
    view = {i: "first_person" if i in first else "external" for i in range(count)}
    starts = set(rng.sample(range(count), round(count * shares["gt_start"])))
    return [{"id": f"{prefix}{i + 1:03d}", "content": rows[i], "viewpoint": view[i], "gt_start": i in starts,
             **({"follow": True} if i in follows else {})} for i in range(count)]


def scene_slots(count, shares, *, seed, production):
    rows=allocate(count,shares,seed=seed);views=production.get('content_viewpoints') or {};novel=set(production.get('novel_only_content',[]))
    require(set(views)<=set(CONTENT) and set(views.values())<=set(VIEWPOINTS) and novel<=set(CONTENT),'Invalid scene content view/start requirements')
    target=sum(r['gt_start']for r in rows)
    for row in rows:
        if row['content']in views:row['viewpoint']=views[row['content']]
        if row['content']in novel:row['gt_start']=False
    missing=target-sum(r['gt_start']for r in rows)
    candidates=[r for r in rows if not r['gt_start'] and r['content']not in novel]
    require(missing<=len(candidates),'Scene start requirements cannot preserve the requested GT quota')
    for row in candidates[:missing]:row['gt_start']=True
    if views:shares['viewpoint']={v:100*sum(r['viewpoint']==v for r in rows)/count for v in VIEWPOINTS}
    return rows


# ------------------------------------------------------------------ the planner's answer

NUM = {"type": "number"}
XY = {"type": "array", "items": NUM, "minItems": 2, "maxItems": 2}
XYZ = {"type": "array", "items": NUM, "minItems": 3, "maxItems": 3}
TARGET = {"anyOf": [{"type": "string"}, XYZ]}


def case_schema(slot_ids) -> dict:
    from ...contracts.proxy_build import INTENT
    timed_xy = {"type": "object", "additionalProperties": False, "required": ["t", "at"],
                "properties": {"t": NUM, "at": XY, "height": NUM, "z": NUM}}
    return {"type": "object", "additionalProperties": False,
            "required": ["id", "title", "story", "content", "viewpoint", "gt_start", "subjects", "camera",
                         "people", "things", "end_state"],
            "properties": {
                "id": {"type": "string", "enum": list(slot_ids)},
                "title": {"type": "string"}, "story": {"type": "string", "description":
                    "Single concise VIDEO action narrative: visible action, outcome and necessary local context. Camera movement comes from camera keys/segments; keep construction/execution data in structured fields."},
                "content": {"type": "string", "enum": list(CONTENT)},
                "viewpoint": {"type": "string", "enum": list(VIEWPOINTS)},
                "gt_start": {"type": "boolean"},
                "action_recipe": {"type":"string"},
                "interaction_recipe": {"type":"string"},
                "construction": INTENT,
                "scene_events": {"type": "array", "maxItems": 3, "uniqueItems": True,
                                 "items": {"type": "string"}},
                "event_windows": {"type":"array", "maxItems":3, "items": {
                    "type":"object", "additionalProperties":False, "required":["event","start_s"],
                    "properties": {"event":{"type":"string"}, "start_s":{"type":"number","minimum":0},
                        "required_milestones":{"type":"array","uniqueItems":True,
                            "items":{"type":"string","enum":["release","impact","fragmentation"]}}}}},
                "subjects": {"type": "array", "maxItems": 4, "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["id", "kind", "category", "description", "size_m"],
                    "properties": {"id": {"type": "string"}, "kind": {"type": "string", "enum": list(KINDS)},
                                   "category": {"type": "string"}, "description": {"type": "string"},
                                   "size_m": XYZ, "shape": {"type": "string", "enum": list(SHAPES)}}}},
                "camera": {"type": "object", "additionalProperties": False, "required": ["keys", "segments"],
                           "properties": {
                               "connection": {"type": "string"},
                               "keys": {"type": "array", "minItems": 1, "maxItems": 12, "items": {
                                   "type": "object", "additionalProperties": False, "required": ["t", "eye", "look"],
                                   "properties": {"t": NUM, "eye": XY, "height": NUM, "z": NUM, "look": TARGET,
                                                  "fov_scale": NUM}}},
                               "segments": {"type": "array", "minItems": 1, "maxItems": 8, "items": {
                                   "type": "object", "additionalProperties": False,
                                   "required": ["start", "end", "speed", "purpose"],
                                   "properties": {"start": NUM, "end": NUM,
                                                  "speed": {"type": "string", "enum": list(SPEEDS)},
                                                  "purpose": {"type": "string"}}}}}},
                "people": {"type": "array", "maxItems": 2, "items": {
                    "type": "object", "additionalProperties": False, "required": ["subject", "path"],
                    "properties": {
                        "subject": {"type": "string"},
                        "connection": {"type": "string"},
                        "seat": {"type": "string"},
                        "facing": {"type": "string", "enum": ["travel", "target"], "description":
                            "Default travel follows walking direction. Target keeps facing explicit face targets while sidestepping or backing away."},
                        "path": {"type": "array", "minItems": 1, "maxItems": 16, "items": timed_xy},
                        "face": {"type": "array", "maxItems": 12, "items": {
                            "type": "object", "additionalProperties": False, "required": ["t", "look"],
                            "properties": {"t": NUM, "look": TARGET}}},
                        "hands": {"type": "array", "maxItems": 8, "items": {
                            "type": "object", "additionalProperties": False,
                            "required": ["start", "end", "side", "reach"],
                            "properties": {"start": NUM, "end": NUM,
                                           "side": {"type": "string", "enum": ["left", "right", "both"]},
                                           "reach": TARGET}}}}}},
                "things": {"type": "array", "maxItems": 4, "items": {
                    "type": "object", "additionalProperties": False, "required": ["subject", "mode"],
                    "properties": {
                        "subject": {"type": "string"},
                        "mode": {"type": "string", "enum": list(MODES)},
                        "at": XY, "on": {"type": "string"}, "yaw_deg": NUM,
                        "path": {"type": "array", "maxItems": 16, "items": {
                            **timed_xy, "properties": {k: v for k, v in timed_xy["properties"].items() if k != "z"}}},
                        "carried": {"type": "object", "additionalProperties": False,
                                    "required": ["person", "side", "from", "to"],
                                    "properties": {"person": {"type": "string"},
                                                   "side": {"type": "string", "enum": ["left", "right"]},
                                                   "from": NUM, "to": NUM, "place_at": XY,
                                                   "place_on": {"type": "string"}}},
                        "physics": {"type": "object", "additionalProperties": False,
                                    "required": ["behaviour", "release", "velocity", "restitution", "friction",
                                                 "mass_kg"],
                                    "properties": {"behaviour": {"type": "string",
                                                                 "enum": sorted(set(PHYSICS["indoor"]))},
                                                   "release": NUM, "start": XYZ,
                                                   "held_by": {"type": "string"},
                                                   "side": {"type": "string", "enum": ["left", "right"]},
                                                   "velocity": XYZ, "restitution": NUM, "friction": NUM,
                                                   "mass_kg": NUM}}}}},
                "parts": {"type": "array", "maxItems": 3, "items": {
                    "type": "object", "additionalProperties": False, "required": ["part", "motion", "start", "end", "amount"],
                    "properties": {"part": {"type": "string"}, "motion": {"type": "string", "enum": list(PART_MOTIONS)},
                                   "start": NUM, "end": NUM, "amount": NUM,
                                   "hinge": {"type": "string", "enum": ["left", "right"]},
                                   "direction": XY, "by": {"type": "string"}}}},
                "end_state": {"type": "string"},
                "shot": {"type": "object", "additionalProperties": False,
                    "required": ["objective", "motion", "phases", "targets"], "properties": {
                        "focus": {"type":"object", "additionalProperties":False,
                            "required":["event","policy"], "properties":{
                                "event":{"type":"string"}, "policy":{"const":"event_inspection"}}},
                        "objective": {"type": "string", "minLength": 1},
                        "environment": {"type": "array", "maxItems": 8, "items": {
                            "type": "object", "additionalProperties": False,
                            "required": ["start", "end", "targets", "description"],
                            "properties": {"start": NUM, "end": NUM,
                                "targets": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                                "description": {"type": "string", "minLength": 1, "maxLength": 1000}}}},
                        "motion": {"type": "string", "enum": list(SHOT_MOTIONS)},
                        "phases": {"type": "array", "minItems": 2, "maxItems": 8,
                                   "items": {"type": "string", "enum": list(SHOT_PHASES)}},
                        "targets": {"type": "array", "minItems": 1, "uniqueItems": True,
                                    "items": {"type": "string"}}}},
                "exploration": {"type": "object", "additionalProperties": False,
                    "required": ["stages"], "properties": {
                        "mode": {"type": "string", "enum": ["free", "route"]},
                        "route": {"type": "string"},
                        "stages": {"type": "array", "minItems": 2, "maxItems": 8, "items": {
                            "type": "object", "additionalProperties": False,
                            "required": ["start", "end", "region", "purpose"], "properties": {
                                "start": NUM, "end": NUM, "region": {"type": "string"},
                                "purpose": {"type": "string"}}}}}},
                "scene_motion": {"type": "array", "maxItems": 16, "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["target", "offset", "turn_deg"], "properties": {
                        "target": {"type": "string"}, "offset": XYZ, "turn_deg": NUM}}},
                "npc_start": {"type":"object", "additionalProperties":False, "required":["policy"],
                    "properties":{"policy":{"type":"string","enum":["gt","sample","continue"]},
                        "window_s":{"type":"array","minItems":2,"maxItems":2,"items":NUM},
                        "previous_case":{"type":"string"}}},
                "rationale": {"type": "string"}}}


def schema(slot_ids, *, coordinated=False, npcs=None, deferrable=()) -> dict:
    from .capabilities import REQUEST
    from copy import deepcopy
    request = deepcopy(REQUEST)
    request['required'] = [*request['required'], 'introduced_subjects']
    request['properties']['case_ids']['items']['enum'] = list(deferrable)
    case = case_schema(slot_ids)
    if not (npcs or {}).get('actors'):
        del case['properties']['npc_start']
    if coordinated:
        case["required"].append("shot")
        case['properties']['shot']['required'].append('environment')
    return {"type": "object", "additionalProperties": False, "required": ["cases", "batch_check"],
            "properties": {"cases": {"type": "array", "minItems": len(slot_ids) - len(deferrable), "maxItems": len(slot_ids),
                                     "items": case},
                           "batch_check": {"type": "string"},
                           **({"capability_requests": {"type":"array", "maxItems":len(slot_ids), "items":request},
                               "builder_budget":{"anyOf":[{"type":"integer","minimum":1},{"const":None}]}} if deferrable else {})}}


def responsive_pair(people):
    return len(people) == 2 and all(p.get('face') and p.get('hands') for p in people)


def check_case(case: dict, slot: dict, *, duration: float, environment: str, groups: set,
               parts: set = frozenset(), joints: dict | None = None, exploration: dict | None = None,
               npcs: dict | None = None, events: dict | None = None, allow_nature_only=False,
               entities: set = frozenset(), allow_stationary=False) -> list[str]:
    """What is wrong with one planned case before anything is compiled (empty when it is usable)."""
    out = []
    # Hierarchical entity prefixes identify real assemblies, just as visibility
    # resolution does; they do not introduce any geometry or control capability.
    groups=set(groups)|{name[:i] for name in entities for i,c in enumerate(name) if c=='/'}
    from ...contracts.scene_events import check_selection
    out += check_selection(case, slot, events)
    event_ids = {r['id'] for r in (events or {}).get('events', [])}
    selected_events = set(case.get('scene_events', [])) & event_ids
    for event in (events or {}).get('events', []):
        window = next((w for w in case.get('event_windows', []) if isinstance(w,dict) and w.get('event') == event['id']), None)
        if window and event.get('timeline') and isinstance(window.get('start_s'),(int,float)):
            if window['start_s'] + duration > event['timeline']['duration_s'] + TIME_SLACK:
                out.append(f"Event {event['id']} window ends at {window['start_s'] + duration:g}s; timeline ends at {event['timeline']['duration_s']:g}s")
        if event['id'] in selected_events and not window and duration + TIME_SLACK < event.get('min_duration_s', 0):
            out.append(f"Event {event['id']} needs at least {event['min_duration_s']:g}s; "
                       f"this clip provides {duration:g}s")
    native={a['id']:a for a in (npcs or {}).get('actors',[])}
    request=case.get('npc_start') or {}
    if any(request.get(k)!=v for k,v in slot.get('npc_start',{}).items()):out.append('npc_start must satisfy the assigned time strategy')
    if slot.get('npc_only'):
        out.append('Dedicated NPC observation cases are no longer produced')
    if set(native).intersection(case.get('shot',{}).get('targets',[])):
        out.append('NPCs are ambient scene actors, not dedicated observation targets')
    if request and not native:out.append('npc_start needs a scene NPC asset')
    if slot['gt_start'] and request.get('policy','gt')!='gt':out.append('GT slots require NPC time zero')
    if request.get('policy')=='behavior':
        out.append('NPC behavior-selected observation cases are no longer produced')
    if request.get('policy')=='continue' and (slot.get('npc_start') or {}).get('policy')!='continue':
        out.append('Cross-case NPC continuation must be explicitly assigned; training cases are independent by default')
    if request.get('policy')=='continue' and (not request.get('previous_case') or request['previous_case']>=case['id']):
        out.append('NPC continuation needs an earlier case ID')
    members={eid for a in native.values() for eid in a['entities']}
    if set(native)&{s['id'] for s in case.get('subjects',[])}:out.append('Do not duplicate native NPC identities as introduced subjects')
    if any(m['target'] in native for m in case.get('scene_motion',[])):out.append('Persistent NPCs cannot also use scene_motion')
    for row in case.get('parts',[]):
        if row['part'] in members or members.intersection((joints or {}).get(row['part'],{}).get('members',[])):
            out.append('NPC articulation is owned by its persistent controller')
    if (slot.get("exploration_route") or 'exploration' in case or
            slot.get('exploration_candidates') and not slot.get('allow_free_exploration')):
        planned_exploration = case.get("exploration", {})
        free = planned_exploration.get('mode') == 'free' and slot.get('allow_free_exploration')
        if slot.get('exploration_route') and planned_exploration.get("route") != slot["exploration_route"]:
            out.append("exploration.route must match the slot's exploration_route")
        if free and (slot.get('exploration_route') or planned_exploration.get('route')):
            out.append('Free exploration cannot bypass a pinned route or also declare a route')
        if (not free and not slot.get('exploration_route') and
                planned_exploration.get('route') not in slot.get('exploration_candidates', [])):
            out.append('Select an exploration.route from this slot\'s exploration_candidates')
        stages = planned_exploration.get("stages", [])
        end = 0.0
        for stage in stages:
            if abs(stage["start"] - end) > 0.05 or stage["end"] <= stage["start"] or not stage["purpose"].strip():
                out.append("exploration stages must be ordered, contiguous and motivated")
            end = stage["end"]
        if len(stages) < 2 or abs(end - duration) > 0.1:
            out.append("exploration needs at least two stages spanning the clip")
        route = next((r for r in (exploration or {}).get('routes', [])
                      if r['id'] == planned_exploration.get('route')), None)
        if route and not free:
            declared = {s['region'] for s in stages}
            missing = set(route['regions']) - declared
            incompatible = declared - set(route['regions'])
            if missing:
                out.append(f'Stages omit assigned route regions: {sorted(missing)}')
            if incompatible:
                out.append(f'Stages use regions outside the assigned route: {sorted(incompatible)}')
    for key in ("content", "viewpoint", "gt_start"):
        if case.get(key) != slot[key]:
            out.append(f"{key} is {case.get(key)!r}, the slot asks for {slot[key]!r}")
    controlled=case.get('interaction_execution') or {}
    actor_id=(controlled.get('definition')or{}).get('actor',{}).get('id')
    if controlled and not case.get('interaction_binding'):out.append('Interaction execution needs a frozen binding')
    if controlled and members.intersection(controlled['definition']['sources']):out.append('Interaction recipe cannot control a persistent NPC')
    interaction_ids={controlled['definition']['id']}if controlled else set()
    subjects = {s["id"]: s for s in case.get("subjects", [])}
    if case.get('viewpoint') == 'first_person' and (
            case.get('people') or case.get('follow') or slot.get('follow')
            or any(s.get('kind') == 'person' for s in subjects.values())):
        out.append('first_person is scene camera exploration without people or a camera owner; use external for people')
    authored = set(case.get('authored_motion', {}).get('subjects', []))
    actors = {sid for sid in authored if subjects[sid]['kind'] == 'person'}
    if slot.get('behavior') == 'seated_wait' and not actors and not any(p.get('seat') for p in case.get('people',[])):
        out.append('Assigned seated_wait requires a supported seated person')
    if slot.get('behavior') == 'scene_interaction':
        people = actors | {p['subject'] for p in case.get('people', [])}
        operation=any(p.get('by') in people and abs(p.get('amount',0))>1e-6 and p['end']>p['start']
                      for p in case.get('parts',[]))
        handling=any((t.get('carried') or {}).get('person') in people
                     for t in case.get('things',[]) if t.get('mode')=='carried')
        # The ordinary seat field is a static waiting pose; transitions use a bound recipe.
        if case.get('viewpoint')!='external' or not (controlled or actors or people and (operation or handling)):
            out.append('Assigned scene_interaction requires a visible person and an executed operation, handling or supported posture change')
    if slot.get('behavior') == 'two_person' and len(actors) < 2 and not responsive_pair(case.get('people', [])):
        out.append('Assigned two_person requires two people with responsive face and hand controls')
    if slot.get('behavior') == 'climb' and not actors:
        climbing={c['id'] for c in (exploration or {}).get('connections',[]) if c['mode']=='climb'}
        if not any(p.get('connection') in climbing for p in case.get('people',[])):
            out.append('Assigned climb requires traversal of a declared climb connection')
    motion_targets = {r["id"]: r for r in (exploration or {}).get("motion_targets", [])}
    region_ids = {r["id"] for r in (exploration or {}).get("regions", [])}
    if any(s['region'] not in region_ids for s in case.get('exploration', {}).get('stages', [])):
        out.append('Exploration stages must reference existing regions')
    shot = case.get('shot')
    if shot:
        from ...contracts.video_shot import SCHEMA, validate as validate_shot
        selected_outputs = {name for row in (events or {}).get('events', [])
                            if row['id'] in selected_events for name in row.get('output_entities', [])}
        shot_known = (groups | parts | set(entities) | selected_outputs | region_ids | set(subjects)
                      | set(motion_targets) | set(native) | selected_events | interaction_ids)
        try:
            validate_shot({'schema': SCHEMA, 'summary': shot.get('objective', ''),
                           'environment': shot.get('environment', [])}, duration=duration,
                          known=shot_known)
        except ValueError as error:
            out.append(f'Shot environment: {error}')
        if shot.get('motion') not in SHOT_MOTIONS or any(p not in SHOT_PHASES for p in shot.get('phases', [])):
            out.append('Unknown shot motion or phase')
        if not shot.get('objective', '').strip() or len(shot.get('phases', [])) < 2:
            out.append('Shot needs a concrete objective and at least two ordered phases')
        unknown = set(shot.get('targets', [])) - shot_known
        if not shot.get('targets') or unknown:
            out.append(f'Shot targets must reference existing entities, groups, regions or subjects; unknown IDs: {sorted(unknown)}')
    moving = set()
    for row in case.get("scene_motion", []):
        name = row["target"]
        if name not in motion_targets or name in moving:
            out.append(f"Unknown or duplicate scene motion target {name}")
        moving.add(name)
    if len(subjects) != len(case.get("subjects", [])):
        out.append("two subjects share an id")
    if set(subjects) & groups:
        out.append(f"subject ids collide with scene groups: {sorted(set(subjects) & groups)}")
    for s in subjects.values():
        if min(s["size_m"]) <= 0 or max(s["size_m"]) > 30:
            out.append(f"subject {s['id']} has an impossible size {s['size_m']}")
        if s["kind"] != "person" and s.get("shape") not in SHAPES:
            out.append(f"{s['kind']} {s['id']} needs a shape from {list(SHAPES)}")
        if s["kind"] == "person" and not 1.2 <= s["size_m"][2] <= 2.2:
            out.append(f"person {s['id']} has height {s['size_m'][2]} m")

    def known(target, where):
        event_tracking = {r['inspection']['tracking_entity'] for r in (events or {}).get('events', [])
                          if r['id'] in selected_events and (r.get('inspection') or {}).get('tracking_entity')}
        if isinstance(target, str) and target not in event_tracking and target not in subjects and target not in groups and target not in motion_targets and target not in region_ids and target not in native and target not in selected_events and target not in interaction_ids:
            out.append(f"{where} names {target!r}, which is neither a subject of this case nor a scene group")

    def timed(rows, where, key="t"):
        times = [r[key] for r in rows]
        if any(not 0 <= t <= duration + TIME_SLACK for t in times):
            out.append(f"{where} has a time outside 0..{duration:.2f} s")
        if times != sorted(times) or len(set(times)) != len(times):
            out.append(f"{where} times must increase")

    from ...contracts.scene_events import inspection_policy
    try: inspection = inspection_policy(case, events)
    except ValueError: inspection = None  # selection validation reports the authorization failure
    cam = case.get("camera", {})
    if slot.get("follow"):
        walkers = [s for s in subjects.values() if s["kind"] == "person"]
        looks = {k["look"] for k in cam.get("keys", []) if isinstance(k["look"], str)}
        if not walkers:
            out.append("a follow slot needs the person the camera follows")
        elif not looks & {s["id"] for s in walkers}:
            out.append("a follow slot's camera must look at the person it follows (camera look = the person's id)")
    timed(cam.get("keys", []), "camera.keys")
    for k in cam.get("keys", []):
        known(k["look"], "camera look")
        minimum_scale = (.08 if inspection.get('tracking_entity') else .15) if inspection else .5
        if "fov_scale" in k and not minimum_scale <= k["fov_scale"] <= 1.6:
            out.append(f"camera fov_scale {k['fov_scale']} is far outside the volume")
    segments = cam.get("segments", [])
    end = 0.0
    for s in segments:
        if abs(s["start"] - end) > 0.05 or s["end"] <= s["start"]:
            out.append("camera.segments must be contiguous and ordered from 0")
            break
        end = s["end"]
    if segments and abs(end - duration) > 0.1:
        out.append(f"camera.segments end at {end:.2f} s, the clip is {duration:.2f} s")
    held = sum(s["end"] - s["start"] for s in segments if s["speed"] == "stationary")
    if not allow_stationary and segments and held > MAX_STATIONARY_FRACTION * duration + 1e-6:
        out.append(f"the camera is planned stationary for {held:.1f} of {duration:.1f} s")
    people = {p["subject"] for p in case.get("people", [])} | ({actor_id} if actor_id else set())
    people |= actors
    things = {t["subject"] for t in case.get("things", [])} | (authored - actors)
    for sid, s in subjects.items():
        if s["kind"] == "person" and sid not in people:
            out.append(f"person {sid} has no entry in people")
        if s["kind"] != "person" and sid not in things:
            out.append(f"{s['kind']} {sid} has no entry in things")
    for sid in people | things:
        if sid not in subjects:
            out.append(f"{sid} moves but is not declared in subjects")
    for p in case.get("people", []):
        if subjects.get(p["subject"], {}).get("kind") not in (None, "person"):
            out.append(f"{p['subject']} is in people but is not a person")
        timed(p["path"], f"people[{p['subject']}].path")
        for f in p.get("face", []):
            known(f["look"], f"people[{p['subject']}].face")
        for h in p.get("hands", []):
            known(h["reach"], f"people[{p['subject']}].hands")
            if not 0 <= h["start"] < h["end"] <= duration + TIME_SLACK:
                out.append(f"people[{p['subject']}].hands interval is invalid")
    for t in case.get("things", []):
        where = f"things[{t['subject']}]"
        if subjects.get(t["subject"], {}).get("kind") == "person":
            out.append(f"{where}: people move through people, not things")
        mode = t["mode"]
        if mode in ("rest", "carried") and "at" not in t and not (mode == "carried" and t.get("carried", {}).get("from", 1) <= 0):
            out.append(f"{where}: mode {mode} needs at")
        supports = groups | ({r["subject"] for r in case.get("things", []) if r["mode"] == "rest"} if mode in ("rest", "carried", "physics") else set())
        if "on" in t and t["on"] not in supports:
            out.append(f"{where}: on names {t['on']!r}; use a scene group, or a resting case subject for placement/release")
        if mode == "path":
            if len(t.get("path") or []) < 2:
                out.append(f"{where}: mode path needs at least two path points")
            else:
                timed(t["path"], where + ".path")
        if mode == "carried":
            c = t.get("carried")
            if not c:
                out.append(f"{where}: mode carried needs carried")
            else:
                if c["person"] not in people:
                    out.append(f"{where}: carried by {c['person']!r}, who is not one of this case's people")
                if not 0 <= c["from"] < c["to"] <= duration + TIME_SLACK:
                    out.append(f"{where}: carried interval is invalid")
        if mode == "physics":
            ph = t.get("physics")
            if not ph:
                out.append(f"{where}: mode physics needs physics")
                continue
            if ph["behaviour"] not in PHYSICS[environment]:
                out.append(f"{where}: {ph['behaviour']} is not used in {environment} scenes")
            if not 0 <= ph["release"] < duration - 0.5:
                out.append(f"{where}: release must leave at least half a second of motion")
            if ph.get("held_by"):
                if ph["held_by"] not in people:
                    out.append(f"{where}: held_by {ph['held_by']!r} is not one of this case's people")
            elif "start" not in ph and "at" not in t:
                out.append(f"{where}: physics needs start, at, or held_by")
            if not 0 <= ph["restitution"] <= 0.95 or not 0 <= ph["friction"] <= 2 or not 0.001 <= ph["mass_kg"] <= 200:
                out.append(f"{where}: restitution 0..0.95, friction 0..2, mass 0.001..200 kg")
    if slot["content"] == "camera_exploration" and (len(subjects) > 1 or any(
            s["kind"] != "person" for s in subjects.values())):
        out.append("a camera exploration case has at most one person (walking ahead of the camera)")
    for row in case.get("parts", []):
        where = f"parts[{row['part']}]"
        if row["motion"] == "joint":
            if row["part"] not in (joints or {}):
                out.append(f"{where}: not a joint of this scene ({sorted(joints or {})})")
            elif not joints[row['part']]['limits'][0] <= row['amount'] <= joints[row['part']]['limits'][1]:
                out.append(f"{where}: amount exceeds the declared joint limits")
        elif row["part"] not in parts:
            out.append(f"{where}: not an entity id of this scene's movable parts")
        if not 0 <= row["start"] < row["end"] <= duration + TIME_SLACK:
            out.append(f"{where}: interval is invalid")
        limit = {"swing": 120, "turn": 360, "slide": 1.5}.get(row["motion"])
        if limit and not 0 < abs(row["amount"]) <= limit:
            out.append(f"{where}: {row['motion']} amount must be within (0, {limit}]")
        if row["motion"] == "slide" and not row.get("direction"):
            out.append(f"{where}: a slide needs direction")
        if row.get("by") and row["by"] not in people:
            out.append(f"{where}: by names {row['by']!r}, who is not one of this case's people")
    if slot["content"] == "scene_control" and not case.get("parts") and not selected_events and not controlled:
        out.append("a scene_control case moves a part of the scene (parts)")
    if slot["content"] in ("human_environment", "human_object") and not people:
        out.append(f"a {slot['content']} case needs a person")
    if slot["content"] == "physics" and not selected_events and not any(t["mode"] == "physics" for t in case.get("things", [])):
        out.append("a physics case needs a thing in mode physics")
    if slot["content"] in ("animal_nature",) and not allow_nature_only and not any(a.get('kind')=='animal' for a in native.values()) and not any(motion_targets.get(name, {}).get("kind") == "animal" for name in moving) and not any(s["kind"] == "animal" for s in subjects.values()):
        out.append("an animal_nature case needs an animal")
    if slot["content"] == "new_object" and not any(s["kind"] == "object" for s in subjects.values()):
        out.append("a new_object case needs an object")
    if slot["viewpoint"] == "external" and not native and not subjects and not case.get("scene_motion") and slot["content"] not in ("transition", "camera_exploration"):
        out.append("an external view watches a subject; declare one")
    return out
