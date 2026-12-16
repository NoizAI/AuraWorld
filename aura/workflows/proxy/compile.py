"""Compile planned camera, subject and object motion against the scene geometry.

Replay accepted tracks before resolving camera targets. GT starts preserve the
original camera pose. `compile_case` returns the case and a report of camera
adjustments, support errors, unreachable targets and failed physics checks.
"""
from __future__ import annotations

import math
from copy import copy, deepcopy

import numpy as np

from ...core import artifact, require
from ...proxy.motion import compile_motion
from ...proxy.motion import object_assets
from ...world import volume as volumes
from ...world.geometry import axisquat, multiply, rotate

#: The coarse figure's upper-limb entity suffix (proxy/motion/compiler.py `_coarse_person`).
LIMB_SUFFIX = "-" + "a" + "rm"
LIMB = 0.30       # coarse upper-limb length, in person heights (proxy/motion/compiler.py `_coarse_person`)
SHOULDER = 0.76   # shoulder height
SHOULDER_SIDE = 0.15
#: Fastest ground speed over any half second (m/s): a person walking (a brisk walk is about 1.5),
#: an animal on the ground, an animal in the air. A step up onto a raised surface is not speed.
MAX_SPEED = {"person": 1.7, "animal": 2.0, "flying": 4.0}
#: How fast a person turns the body on the spot (degrees per second): a brisk half turn a second.
#: Above this the coarse figure reads as snapping round, however smooth the interpolation between
#: its control points.
MAX_TURN = 180.0
#: How far (degrees) a planned look may be missed before that is the plan's problem: the figure would
#: have to turn faster than `MAX_TURN` to get there in time.
ARRIVE_TOL = 15.0
#: A look planned for the last moments of a clip needs no room to turn: the clip ends mid-turn, and no
#: later frame can snap. Only looks with at least this much clip left after them are held to the turn.
ARRIVE_BY = 0.5
CAMERA_CLEARANCE = 0.12
#: Geometry handed to the motion compiler: everything within this many metres of the action.
LOCAL_MARGIN = 4.0
#: Speed bands of a camera segment, measured: (metres per second, degrees per second) upper bounds.
from ...proxy.camera_metrics import BANDS


def _yaw_quat(yaw_deg: float) -> list:
    h = math.radians(yaw_deg) / 2
    return [0.0, 0.0, math.sin(h), math.cos(h)]


def _heading(dx: float, dy: float) -> float:
    """Yaw (degrees) facing along (dx, dy): 0 faces +Y, positive turns towards -X."""
    return math.degrees(math.atan2(-dx, dy))


def _first_frame(t: float, fps: float, frames: int) -> int:
    """The frame at or after time `t`: when a planned look first takes effect."""
    return min(frames - 1, max(0, int(math.ceil(t * fps - 1e-9))))


def _unwrap(values):
    out = []
    for v in values:
        if out:
            while v - out[-1] > 180:
                v -= 360
            while v - out[-1] < -180:
                v += 360
        out.append(v)
    return out


def _moving(a, b) -> bool:
    return float(np.linalg.norm(np.subtract(b["at"], a["at"]))) > 0.02 or a.get("height") != b.get("height")


def _rate_limited(yaws, step):
    """Turn towards each current target along the shortest arc, at most `step` degrees per frame.

    A target takes effect at its event time; turns do not anticipate future looks. Measure from the
    actual previous heading, so changing targets mid-turn cannot accumulate an extra revolution.
    """
    out = list(yaws)
    for i in range(1, len(out)):
        delta = (yaws[i] - out[i - 1] + 180.0) % 360.0 - 180.0
        out[i] = out[i - 1] + min(max(delta, -step), step)
    return out


def _travel_headings(path, times, *, rate=120., rest_yaw=0.):
    """Start along travel and use holds for turns; round a continuous corner in time.

    The route remains authoritative. Shortest heading changes are eased across
    an available hold, or around the boundary when two moving intervals meet.
    """
    legs=[(a['t'],b['t'],_heading(*(np.asarray(b['at'])[:2]-np.asarray(a['at'])[:2])))
          for a,b in zip(path,path[1:])if np.linalg.norm(np.asarray(b['at'])[:2]-np.asarray(a['at'])[:2])>.02]
    if not legs:return [float(rest_yaw)]*len(times)
    headings=np.full(len(times),legs[0][2],dtype=float);last=legs[0][2]
    for previous,current in zip(legs,legs[1:]):
        delta=(current[2]-last+180.)%360.-180.
        if abs(delta)<1e-8:continue
        duration=abs(delta)*1.5/rate
        gap=current[0]-previous[1]
        centre=current[0]-duration/2 if gap>=duration else (previous[1]+current[0])/2
        start=max(float(times[0]),centre-duration/2);end=min(float(times[-1]),centre+duration/2)
        u=np.clip((np.asarray(times)-start)/max(end-start,1e-8),0,1)
        headings+=delta*u*u*(3-2*u);last+=delta
    return _rate_limited(headings.tolist(),rate*float(times[1]-times[0]))


def _travel_alignment(poses, yaws):
    """Largest travel/forward disagreement, ignoring numerical motion at holds."""
    delta=np.diff(np.asarray([p['position'][:2]for p in poses]),axis=0)
    moving=np.linalg.norm(delta,axis=1)>1e-5
    if not moving.any():return {'maximum_error_deg':0.,'frame':None}
    directions=np.degrees(np.arctan2(-delta[:,0],delta[:,1]))
    heading=(np.asarray(yaws[:-1])+np.asarray(yaws[1:]))/2
    errors=np.abs((heading-directions+180.)%360.-180.)
    frame=int(np.argmax(np.where(moving,errors,-1)))
    return {'maximum_error_deg':float(errors[frame]),'frame':frame}


def _path_at(path, t):
    """Position along timed XY keys (held before the first and after the last).

    A move that starts from rest speeds up, and one that ends at rest slows down (cubic Hermite with
    zero speed at a resting end; through keys it keeps its pace), as a walker or an animal does."""
    if t <= path[0]["t"]:
        return np.asarray(path[0]["at"], float), path[0].get("height")
    for n, (a, b) in enumerate(zip(path, path[1:])):
        if t <= b["t"]:
            u = (t - a["t"]) / max(b["t"] - a["t"], 1e-9)
            m0 = 1.0 if n > 0 and _moving(path[n - 1], a) else 0.0
            m1 = 1.0 if n + 2 < len(path) and _moving(b, path[n + 2]) else 0.0
            u = (u ** 3 - 2 * u ** 2 + u) * m0 + (-2 * u ** 3 + 3 * u ** 2) + (u ** 3 - u ** 2) * m1
            h = None if a.get("height") is None and b.get("height") is None else \
                (1 - u) * a.get("height", b.get("height", 0)) + u * b.get("height", a.get("height", 0))
            return (1 - u) * np.asarray(a["at"], float) + u * np.asarray(b["at"], float), h
    return np.asarray(path[-1]["at"], float), path[-1].get("height")


def peak_speed(points, fps, window=0.5) -> float:
    """Highest ground speed (m/s) over any `window` seconds of per-frame XY positions."""
    p = np.asarray(points, float)[:, :2]
    k = max(1, round(window * fps))
    if len(p) <= k:
        return 0.0
    return float((np.linalg.norm(p[k:] - p[:-k], axis=1) * fps / k).max())


def compiler_for(batch):
    """Use the same clock, controls and scene state for previews and final renders."""
    return Compiler(batch.scene, batch.support, batch.config['proxy'], seed=batch.config['seed'],
        ambient_scene_motion=batch.config.get('ambient_scene_motion', False),
        npc_seed=batch.config.get('npc_seed'), human_motion_policy=batch.config.get('human_motion_policy'),
        initial_state=getattr(batch, 'initial_state', None))


class Compiler:
    """Compiles cases of one scene. `subjects` maps a subject id to its resolved library variant."""

    def __init__(self, scene, support, proxy: dict, *, seed: int = 0, ambient_scene_motion: bool = False, npc_seed=None,
                 human_motion_policy=None, initial_state=None):
        self.initial_state = initial_state
        self.scene, self.world, self.support = scene, scene.world, support
        self.frames, self.fps = int(proxy["frames"]), float(proxy["fps"])
        self.duration = (self.frames - 1) / self.fps
        self.times = [n / self.fps for n in range(self.frames)]
        self.seed = seed
        require(human_motion_policy in (None, 'contact-phases-v1', 'contact-phases-v2'), 'Unknown human motion policy')
        self.human_motion_policy = human_motion_policy
        self.npc_seed = int(npc_seed if npc_seed is not None else (getattr(scene,'npcs',None) or {}).get('seed',7))
        self.ambient_scene_motion = ambient_scene_motion
        from ...scene.controls import declared
        inventory = declared(scene) if getattr(scene, 'semantics', {}).get('controls') is not None else None
        self.control_inventory = inventory
        self.control_operations = {op['joint']: op for op in (inventory or {}).get('operations', [])}
        self.npc_world_binding = artifact(scene.root / "world.json")["sha256"] if getattr(scene,"npcs",None) else None
        self.npc_snapshots = {}
        self.npc_support_checked = False
        gt = self.world.get("source_camera") or {}
        require(gt.get("eye") is not None and gt.get("target") is not None, "The scene records no GT camera")
        self.gt = {"eye": [float(v) for v in gt["eye"]], "target": [float(v) for v in gt["target"]],
                   "fov": float(gt.get("horizontal_fov", proxy.get("fov", 62)))}
        gt_ground = support.ground(*self.gt["eye"][:2])
        require(gt_ground is not None, "No ground under the GT camera")
        self.gt_height = self.gt["eye"][2] - gt_ground
        self.volume = scene.spec.get("camera_volume") or volumes.from_reach(None, self.gt_height)
        self.entities = {e["id"]: e for e in self.world["entities"]}
        self.groups, self.bounds = {}, []
        for e in self.world["entities"]:
            g = e.get("parent") or e["id"].split("/")[0]
            pts = rotate(e.get("quaternion", [0, 0, 0, 1]), e["vertices"]) + np.asarray(e["position"])
            lo, hi = pts.min(0), pts.max(0)
            self.bounds.append((lo, hi))
            row = self.groups.setdefault(g, [lo, hi])
            row[0], row[1] = np.minimum(row[0], lo), np.maximum(row[1], hi)

    # -------------------------------------------------------------- helpers

    def local_world(self, points, margin: float = LOCAL_MARGIN, *, required_entities=()) -> dict:
        """Keep triangles whose XY bounds intersect the action bounds expanded by `margin`.

        Preserve entity IDs and poses for motion compilation and contact checks.
        """
        pts = np.asarray(points, float)[:, :2]
        lo, hi = pts.min(0) - margin, pts.max(0) + margin
        keep = []
        required = set(required_entities)
        for e, (a, b) in zip(self.world["entities"], self.bounds):
            if e["id"] in required:
                keep.append(e)
                continue
            if a[0] > hi[0] or b[0] < lo[0] or a[1] > hi[1] or b[1] < lo[1]:
                continue
            if a[0] >= lo[0] and b[0] <= hi[0] and a[1] >= lo[1] and b[1] <= hi[1]:
                keep.append(e)
                continue
            vertices = np.asarray(e["vertices"], float)
            world = rotate(e.get("quaternion", [0, 0, 0, 1]), vertices) + np.asarray(e["position"])
            faces = np.asarray(e["indices"]).reshape(-1, 3)
            tri = world[faces][:, :, :2]
            inside = (tri.min(1) <= hi).all(1) & (tri.max(1) >= lo).all(1)
            if not inside.any():
                continue
            used = np.unique(faces[inside])
            remap = -np.ones(len(vertices), int)
            remap[used] = np.arange(len(used))
            keep.append({**e, "vertices": vertices[used].tolist(), "indices": remap[faces[inside]].ravel().tolist()})
        return {**self.world, "entities": keep}

    def group_point(self, group: str, near_xy=None) -> np.ndarray:
        lo, hi = self.groups[group]
        if near_xy is None:
            return (lo + hi) / 2
        x = float(np.clip(near_xy[0], lo[0], hi[0]))
        y = float(np.clip(near_xy[1], lo[1], hi[1]))
        top = self.support.walkable(x, y, on=group)
        return np.array([x, y, top[0] if top else (lo[2] + hi[2]) / 2])

    def _surface(self, xy, *, on=None, near=None):
        return self.support.walkable(float(xy[0]), float(xy[1]), on=on, near=near)

    def part_centre(self, eid) -> np.ndarray:
        e = self.entities[eid]
        pts = rotate(e.get("quaternion", [0, 0, 0, 1]), e["vertices"]) + np.asarray(e["position"])
        return (pts.min(0) + pts.max(0)) / 2

    def _part(self, case, row):
        """Move a part of the scene: swing about an edge, turn about its middle, slide, or drive a joint."""
        f0, f1 = round(row["start"] * self.fps), max(round(row["end"] * self.fps), round(row["start"] * self.fps) + 1)
        progress = []
        for n in range(self.frames):
            u = min(max((n - f0) / (f1 - f0), 0.0), 1.0)
            progress.append(u * u * (3 - 2 * u))
        if row["motion"] == "joint":
            joint = self.world["joints"][row["part"]]
            lo, hi = joint["limits"]
            require(lo <= row["amount"] <= hi, f"joint value {row['amount']} outside {joint['limits']}")
            value = case.get("initial_joints", {}).get(row["part"], 0.)
            previous = case["joints"].get(row["part"], [[0., value], [1., value]])
            times = np.linspace(0., 1., self.frames)
            values = np.interp(times, [v[0] for v in previous], [v[1] for v in previous])
            start_value = values[min(f0, self.frames - 1)]
            require(abs(row['amount'] - start_value) > 1e-6, 'Control operation must change the joint state')
            case["joints"][row["part"]] = [[float(t), float(values[n] if n < f0 else
                start_value + (row["amount"] - start_value) * u)]
                for n, (t, u) in enumerate(zip(times, progress))]
            return
        e = self.entities[row["part"]]
        if self.initial_state:
            e = {**e, **self.initial_state["objects"].get(row["part"], {})}
        q0 = e.get("quaternion", [0, 0, 0, 1])
        p0 = np.asarray(e["position"], float)
        pts = rotate(q0, e["vertices"]) + p0
        if row["motion"] == "slide":
            d = np.asarray([*row["direction"], 0.0], float)
            d /= max(np.linalg.norm(d), 1e-9)
            poses = [{"position": (p0 + d * row["amount"] * u).tolist(), "quaternion": q0, "exists": True}
                     for u in progress]
        else:
            if row["motion"] == "turn":
                pivot = (pts.min(0) + pts.max(0)) / 2
            else:
                flat = pts[:, :2] - pts[:, :2].mean(0)
                axis = np.linalg.svd(flat, full_matrices=False)[2][0]
                proj = flat @ axis
                edge = proj.argmin() if row.get("hinge", "left") == "left" else proj.argmax()
                pivot = np.array([*pts[edge, :2], pts[:, 2].min()])
            poses = []
            for u in progress:
                q = axisquat([0, 0, 1], row["amount"] * u)
                poses.append({"position": (pivot + rotate(q, [p0 - pivot])[0]).tolist(),
                              "quaternion": multiply(q, q0), "exists": True})
        case["entity_tracks"][row["part"]] = {"times": [n / (self.frames - 1) for n in range(self.frames)],
                                              "poses": poses}

    # -------------------------------------------------------------- the case

    def _clamped(self, planned: dict) -> dict:
        """The plan with every time clamped into [0, duration] (a planner rounds the clip's end up)."""
        out = deepcopy(planned)
        d = self.duration

        def clamp(rows, *keys):
            for row in rows or []:
                for key in keys:
                    if key in row:
                        row[key] = min(max(float(row[key]), 0.0), d)
        clamp(out["camera"]["keys"], "t")
        clamp(out["camera"]["segments"], "start", "end")
        for p in out.get("people", []):
            clamp(p["path"], "t")
            clamp(p.get("face"), "t")
            clamp(p.get("hands"), "start", "end")
        for t in out.get("things", []):
            clamp(t.get("path"), "t")
            clamp([t["carried"]] if t.get("carried") else [], "from", "to")
            clamp([t["physics"]] if t.get("physics") else [], "release")
        return out

    def _walkways(self, planned: dict, subjects: dict, issues: list, notes: list):
        """Route every walk round obstacles, and turn and reach a person towards what they pick up or put down."""
        from .route import Walkways, reroute
        from .exploration import connection_for
        for p in planned.get("people", []):
            try:
                if connection_for(self.scene, p):
                    continue
            except ValueError as error:
                issues.append(str(error))
                continue
            h, _ = self._person_dimensions(subjects[p["subject"]])
            p["path"], n, i = reroute(Walkways(self.support, radius=0.25, height=h), p["path"], label=p["subject"])
            notes += n
            issues += i
        for t in planned.get("things", []):
            if t["mode"] == "path" and not any(r.get("height") for r in t["path"]):
                x, y, z = subjects[t["subject"]]["size_m"]
                walk = Walkways(self.support, radius=min(max(x, y) / 2, 0.5), height=max(z, 0.3))
                t["path"], n, i = reroute(walk, t["path"], label=t["subject"])
                notes += n
                issues += i
            if t["mode"] != "carried":
                continue
            c = t["carried"]
            person = next((p for p in planned.get("people", []) if p["subject"] == c["person"]), None)
            if person is None:
                continue
            sx, sy, _ = subjects[t["subject"]]["size_m"]
            standoff = max(sx, sy) / 2 + 0.3          # a hand's reach from the object's edge
            for moment, where in ((c["from"], t.get("at") if c["from"] > 0 else None),
                                  (c["to"], c.get("place_at") if c["to"] < self.duration - 1e-6 else None)):
                if where is None:
                    continue
                # A walker who stops on top of the object steps back along the way they came.
                for index, r in enumerate(person["path"]):
                    if abs(r["t"] - moment) <= 1.2:
                        d = np.subtract(r["at"], where)
                        if np.linalg.norm(d) < standoff:
                            back = d if np.linalg.norm(d) > 1e-6 else np.subtract(person["path"][0]["at"], where)
                            original = list(r["at"])
                            adjusted = (np.asarray(where) + back / max(np.linalg.norm(back), 1e-9) * standoff).tolist()
                            # A hold has multiple equal keys. Move the entire hold, otherwise the
                            # adjustment invents a slow sideways walk during the interaction.
                            first = last = index
                            while first > 0 and person["path"][first - 1]["at"] == original:
                                first -= 1
                            while last + 1 < len(person["path"]) and person["path"][last + 1]["at"] == original:
                                last += 1
                            for held in person["path"][first:last + 1]:
                                held["at"] = list(adjusted)
                            notes.append(f"{c['person']} stops {standoff:.2f} m from {t['subject']} to reach it")
                ground = self.support.ground(*where) or 0.0
                point = [float(where[0]), float(where[1]), ground + 0.15]
                person.setdefault("face", []).append({"t": max(0.0, moment - 1.0), "look": point})
                person.setdefault("hands", []).append({"start": max(0.0, moment - 0.5), "end": moment,
                                                       "side": c["side"], "reach": point})
            person.setdefault("face", []).sort(key=lambda r: r["t"])

    def resting_things(self, planned, subjects):
        """Resolve case-owned initial geometry before any interaction takes motion ownership.

        `on` is an explicit dependency. Input order does not decide support dependencies;
        cycles or missing supports fail before an agent is asked to change the scene.
        The original scene and compiler support index remain read-only.
        """
        case = {'additions': [], 'entity_tracks': {}, 'motion_subjects': []}
        centres, issues = {}, []
        pending = {t['subject']: t for t in planned.get('things', []) if t['mode'] == 'rest'}
        require(len(pending) == sum(t['mode'] == 'rest' for t in planned.get('things', [])),
                'Duplicate resting subject')
        local = copy(self)
        while pending:
            ready = [sid for sid, t in pending.items() if t.get('on') not in pending]
            require(ready, 'Resting subjects have cyclic support dependencies')
            for sid in ready:
                thing = pending.pop(sid)
                if thing.get('on') in centres:
                    from ...world.support import Support
                    local.support = Support({**self.world, 'entities': self.world['entities'] + case['additions']})
                else:
                    local.support = self.support
                local._thing(case, thing, subjects, {}, centres, issues)
        require(not issues, '\n'.join(issues))
        world_ids = {e['id'] for e in self.world['entities']}
        require(not world_ids.intersection(e['id'] for e in case['additions']),
                'Case subject geometry collides with scene entity IDs')
        return case, centres

    def compile_case(self, planned: dict, subjects: dict, *, split="train", follow: bool | None = None) -> tuple[dict, dict]:
        planned = self._clamped(planned)
        # Standalone plans can include the slot assignment that a batch supplies separately.
        follow = bool(planned.get('follow')) if follow is None else follow
        require(type(follow) is bool, 'Follow assignment must be boolean')
        issues, notes = [], []
        case = {"case_id": planned["id"], "kind": planned["content"], "description": planned["story"],
                "title": planned["title"], "split": split,
                **({"difficulty": planned["difficulty"]} if planned.get("difficulty") else {}), "start": "gt" if planned["gt_start"] else "novel",
                "proxy_viewpoint": planned["viewpoint"], "proxy_follow": follow,
                "joints": {}, "objects": {}, "additions": [],
                "entity_tracks": {}, "motion_subjects": [], "action_events": []}
        if planned['viewpoint'] == 'first_person' and (planned.get('people') or follow
                or any(s.get('kind') == 'person' for s in planned.get('subjects', []))):
            return case, {'issues': ['first_person camera exploration cannot own or follow a person; use external'],
                          'notes': [], 'checks': []}
        if self.initial_state:
            from ...inference.state import inherit_controls
            inherit_controls(case, self.initial_state)
            if self.initial_state['npc_snapshot']:
                self.npc_snapshots['parent'] = self.initial_state['npc_snapshot']
                planned = {**planned, 'npc_start': {'policy': 'continue', 'previous_case': 'parent'}}
        self._walkways(planned, subjects, issues, notes)
        if planned.get('action_recipe_binding'):
            case['action_recipe'] = {'binding':planned['action_recipe_binding'],
                                     'time_scale':planned['action_time_scale']}
        checks = []
        production = self.scene.spec.get('proxy_production') or {}
        profile = production.get('external_person_profile') if planned['viewpoint'] == 'external' else None
        if profile:
            from ...contracts.scene_events import check_selection
            issues += check_selection(planned, {'person_profile': profile}, getattr(self.scene, 'events', None))
            from ...core import read
            profiles = read(self.scene.root / production['subject_profiles'])
            case['appearance_video_prompt'] = profiles[profile]['description']
            case['appearance_binding'] = {'category': profile,
                'reference': artifact(self.scene.root / profiles[profile]['reference']),
                'subjects': [s['id'] for s in planned.get('subjects', []) if s.get('kind') == 'person']}
        selected = {sid: v for sid, v in subjects.items() if v.get('identity_pool')}
        if selected:
            # Identity references carry their descriptions and numbered VIDEO roles at handoff.
            # Do not bake the same identity instruction into the action/appearance prose too.
            case.pop('appearance_video_prompt', None)
            case['appearance_binding'] = {'subjects': list(selected),
                'references': {sid: v['reference'] for sid, v in selected.items()}}
        centres = {}            # subject id -> per-frame centre (for looks and reaches)
        from .exploration import scene_motion, check_observations
        try:
            scene_motion(self, case, planned, centres)
            if getattr(self.scene, 'npcs', None):
                from ...proxy.npcs import compile_npcs, check_support
                if not self.npc_support_checked:
                    from ...world.support import Support
                    managed={e for a in self.scene.npcs['actors'] for e in a['entities']}
                    support=Support({**self.world,'entities':[e for e in self.world['entities'] if e['id'] not in managed]})
                    check_support(self.scene.npcs,support)
                    self.npc_support_checked=True
                previous=(planned.get('npc_start') or {}).get('previous_case')
                compiled=compile_npcs(self.world,self.scene.npcs,planned,frames=self.frames,fps=self.fps,seed=self.npc_seed,
                                      snapshot=self.npc_snapshots.get(previous),selection_seed=self.seed,world_binding=self.npc_world_binding,
                                      actions=[r for r in (getattr(self.scene,'events',None) or {}).get('events',[])
                                               if r['type']=='native_action' and r['id'] in planned.get('scene_events',[])])
                case['entity_tracks'].update(compiled['entity_tracks'])
                case.setdefault('scene_subjects',{}).update(compiled['scene_subjects'])
                case['npc_simulation']=compiled['npc_simulation']
                case['npc_asset']=self.scene.npcs
                case['action_events'].extend(compiled.get('action_events',[]))
                for name,row in compiled['scene_subjects'].items():
                    actor=next(a for a in self.scene.npcs['actors'] if a['id']==name)
                    # Static actors without a declared height use their rest pivot as the look target.
                    height = actor['height_m'] if actor['dynamic'] else (actor.get('height_m') or 0.0)
                    centres[name] = [(np.asarray(r['position']) + [0, 0, height * .55]).tolist() for r in row['frames']]
                self.npc_snapshots[planned['id']]=compiled['npc_simulation']['end_snapshot']
        except ValueError as error:
            issues.append(f"scene motion: {error}")
        from ...proxy.scene_events import compile_events, camera_checks
        try:
            checks += compile_events(self, case, planned, centres)
        except ValueError as error:
            issues.append(f'scene event: {error}')
        resting = {'additions': []}
        try:
            resting, resting_centres = self.resting_things(planned, subjects)
            self._merge(case, {'case': resting})
            centres.update(resting_centres)
        except ValueError as error:
            issues.append(f'resting subjects: {error}')
        from .interaction_recipes import compile_selected
        try:
            compile_selected(self,case,planned,subjects,centres)
        except ValueError as error:
            issues.append(f'interaction recipe: {error}')
        if 'authored_motion' in planned:
            from ...proxy.authored import apply_motion
            apply_motion(self, case, planned, subjects, centres)
        hands = {}              # person id -> {side: per-frame (hand endpoint, limb direction)}
        things = planned.get("things", [])
        # Order: what stands on its own, then the people (who may look at it), then what the people
        # carry, then what is simulated (it may start in a hand).
        for thing in [t for t in things if t["mode"] == "path"]:
            self._thing(case, thing, subjects, hands, centres, issues)
        people = planned.get("people", [])
        # The same samples drive the rig and let other subjects look at it before compilation.
        paths = {p["subject"]: self._person_path(p) for p in people}
        for sid, samples in paths.items():
            height, _ = self._person_dimensions(subjects[sid])
            centres[sid] = [[float(x), float(y), (z if z is not None else 0.0) + 0.6 * height]
                            for (x, y), z in samples]
        for thing in things:
            holder = (thing.get("physics") or {}).get("held_by") or (thing.get("carried") or {}).get("person")
            if thing["subject"] not in centres and holder in centres:
                centres[thing["subject"]] = centres[holder]
                continue
            where = thing.get("at") or (thing.get("physics") or {}).get("start")
            if thing["subject"] not in centres and where is not None:
                z = where[2] if len(where) == 3 else (self.support.ground(*where[:2]) or 0.0) + 0.5
                centres[thing["subject"]] = [[float(where[0]), float(where[1]), float(z)]] * self.frames
        if people:
            try:
                persons = [self._person(p, subjects[p["subject"]], planned, centres, issues, paths[p["subject"]])
                           for p in people]
                if not issues:
                    reach = [c["position"] for p in persons for c in p["controls"]]
                    contacts = {eid for person in persons for eid in (person.get("connection") or {}).get("contact_entities", [])}
                    result = compile_motion(self.local_world(reach, required_entities=contacts), {}, {"schema": "worldharness-motion-spec-v1", "units": "m",
                                                             "seed": self.seed, "persons": persons},
                                            frames=self.frames, fps=self.fps)
                    self._merge(case, result)
                    checks += result["motion"]["checks"]["checks"]
                    for person in persons:
                        connection = person.get("connection")
                        if connection:
                            case.setdefault("connection_traversals", []).append({"subject": person["id"],
                                "connection": connection["id"], "mode": connection["mode"]})
                            if connection["mode"] == "climb":
                                # The coarse limbs intentionally touch these declared supports.
                                # Other geometry remains subject to the rendered collision check.
                                case.setdefault("held_contacts", {})[person["id"]] = list(connection["contact_entities"])
                    rigs = {r["id"]: r for r in result["motion"]["rigs"]}
                    for p in persons:
                        centres[p["id"]] = self._centre(case, p["id"])
                        hands[p["id"]] = self._hands(rigs[p["id"]], p)
            except ValueError as error:
                issues.append(f"people: {error}")
        # Placement and physical release use the same prepared resting geometry
        # as inspection and interactions. Moving actors are not support surfaces.
        placement = copy(self)
        if resting['additions']:
            from ...world.support import Support
            placement.support = Support({**self.world, 'entities': self.world['entities'] + resting['additions']})
        for thing in [t for t in things if t["mode"] == "carried"]:
            placement._thing(case, thing, subjects, hands, centres, issues)
        physical = [t for t in things if t["mode"] == "physics"]
        if self.human_motion_policy == 'contact-phases-v2' and len(physical) > 1:
            try:
                checks += placement._physics_many(case, physical, subjects, hands)
                for thing in physical:
                    centres[thing['subject']] = self._centre(case, thing['subject'])
            except ValueError as error:
                issues.append(f'coupled physics: {error}')
        else:
            for thing in physical:
                checks += placement._thing(case, thing, subjects, hands, centres, issues) or []
        for row in sorted(planned.get("parts", []), key=lambda row: row["start"]):
            try:
                self._part(case, row)
            except ValueError as error:
                issues.append(f"parts[{row['part']}]: {error}")
        from ...scene.controls import motion_conflicts
        issues += motion_conflicts(case, self.control_inventory)
        from ...proxy.control_states import bind as bind_control_states
        try:
            bind_control_states(case,self.world,self.control_inventory,self.frames)
        except ValueError as error:
            issues.append(f'control state: {error}')
        for check in checks:
            if check["name"].endswith(":root_speed"):
                continue        # counts a step up onto a raised surface as speed; the horizontal walk is measured below
            if check.get("status") == "FAIL":
                issues.append(f"motion check {check['name']} failed ({ {k: v for k, v in check.items() if k not in ('name', 'status')} })")
        try:
            camera, camera_notes = self._camera(planned, centres)
            case["camera"] = camera
            from ...contracts.scene_events import inspection_policy
            policy = inspection_policy(planned, getattr(self.scene, 'events', None))
            if policy:
                case['event_inspection'] = policy
            notes += camera_notes
        except ValueError as error:
            issues.append(f"camera: {error}")
            return case, {"issues": issues, "notes": notes, "checks": checks}
        from ...proxy.probe import bind_first_person_eye
        if bind_first_person_eye(case, gt_eye=self.gt['eye']):
            camera = case['camera']
            notes.append('Bound the self-view eye to the tracked head to remove interpolation drift')
        issues += self._camera_clearance(camera)
        if all(name in centres for name in planned.get('scene_events', [])):
            issues += camera_checks(self, planned, case, centres)
        issues += self._camera_volume_checks(case)
        try:
            issues += check_observations(self, planned, case, centres)
        except ValueError as error:
            issues.append(f"exploration: {error}")
        from ...contracts.video_shot import compile_context
        case['video_shot'] = compile_context(planned, camera, self.duration)
        from ...contracts.content import bind as bind_content, planned_subjects
        try:
            declarations, compatibility = planned_subjects(planned, getattr(self.scene, 'events', None))
            bind_content(case, self.world, declarations)
            if self.initial_state:
                from ...inference.state import preserve
                preserve(case, self.initial_state, self.scene)
            if compatibility:
                case['content_compatibility'] = compatibility
        except ValueError as error:
            issues.append(f'content manifest: {error}')
        return case, {"issues": issues, "notes": notes, "checks": checks,
                      "camera_speed": self.camera_speed(case, planned["camera"]["segments"])}

    def _thing(self, case, thing, subjects, hands, centres, issues):
        try:
            if thing["mode"] == "physics":
                checks = self._physics(case, thing, subjects[thing["subject"]], hands, issues)
            else:
                self._kinematic(case, thing, subjects[thing["subject"]], hands, issues)
                checks = []
            centres[thing["subject"]] = self._centre(case, thing["subject"])
            return checks
        except ValueError as error:
            issues.append(f"things[{thing['subject']}]: {error}")
            return []

    def _merge(self, case, result):
        compiled = result["case"]
        case["additions"] += compiled.get("additions", [])
        case["entity_tracks"].update(compiled.get("entity_tracks", {}))
        case["motion_subjects"] += compiled.get("motion_subjects", [])
        case["action_events"] += compiled.get("action_events", [])
        if compiled.get('contact_animation_records'):
            case.setdefault('contact_animation_records', []).extend(compiled['contact_animation_records'])

    def _centre(self, case, group) -> list:
        parts = [e for e in case["additions"] if (e.get("parent") or e["id"]) == group]
        require(parts, f"{group} has no geometry")
        out = []
        for n in range(self.frames):
            pts = []
            for e in parts:
                track = case["entity_tracks"].get(e["id"])
                pose = track["poses"][n] if track else {"position": e["position"], "quaternion": e.get("quaternion", [0, 0, 0, 1]), "exists": True}
                if pose.get("exists", True):
                    pts.append(rotate(pose["quaternion"], e["vertices"]) + np.asarray(pose["position"]))
            if pts:
                p = np.concatenate(pts)
                out.append(((p.min(0) + p.max(0)) / 2).tolist())
            else:
                out.append(out[-1] if out else parts[0]["position"])
        return out

    # -------------------------------------------------------------- people

    def _look_point(self, look, t, centres, near_xy=None):
        if isinstance(look, str):
            if look in centres:
                return np.asarray(centres[look][min(self.frames - 1, round(t * self.fps))])
            region = next((r for r in (self.scene.exploration or {}).get("regions", []) if r["id"] == look), None)
            if region:
                return np.asarray(region["anchor"]) + [0, 0, .7]
            if look not in self.groups:
                members=[e for eid,e in self.entities.items() if eid==look or eid.startswith(look+'/')]
                if members:
                    points=np.concatenate([rotate(e.get('quaternion',[0,0,0,1]),e['vertices'])+
                                           np.asarray(e['position']) for e in members])
                    self.groups[look]=[points.min(0),points.max(0)]
            require(look in self.groups, f"unknown look target {look!r}")
            return self.group_point(look, near_xy)
        return np.asarray(look, float)

    def _person_dimensions(self, variant):
        profile = (getattr(self.scene, 'spec', {}).get('proxy_production') or {}).get('person_proxy') or {}
        height = float(profile.get('height_m', variant['size_m'][2]))
        width = float(profile.get('width_scale', 1.))
        require(math.isfinite(height) and .1 <= height <= 10, 'Invalid proxy height')
        require(math.isfinite(width) and .5 <= width <= 2., 'Invalid proxy width scale')
        return height, width

    def _person_path(self, person):
        path = [{**k, "height": k["z"]} if "z" in k else k for k in person["path"]]
        samples, z = [], None
        for t in self.times:
            xy, elevation = _path_at(path, t)
            z = elevation if person.get("connection") else self.support.ground(float(xy[0]), float(xy[1]), near=z)
            samples.append((xy, z))
        return samples

    def _person(self, p, variant, planned, centres, issues, samples=None) -> dict:
        from .exploration import connection_for, distance_to_path, climb_lean
        connection = connection_for(self.scene, p)
        if (self.human_motion_policy in ('contact-phases-v1', 'contact-phases-v2') and connection
                and connection['mode'] in ('climb', 'step') and not p.get('seat')):
            require(connection.get('contact_animation'),
                    'Coordinated supported motion needs calibrated contact_animation; build and test a reusable action first')
            require(connection['contact_animation'].get('support_phases'),
                    'Coordinated supported motion needs explicit support_phases with alternating limb roles')
        h, width_scale = self._person_dimensions(variant)
        path = p["path"]
        times = self.times
        roots = []
        for t, (xy, z) in zip(times, samples if samples is not None else self._person_path(p)):
            if z is None:
                issues.append(f"{p['subject']}'s path has no walkable surface at ({xy[0]:.2f}, {xy[1]:.2f}) at {t:.2f} s")
                return {}
            root = np.array([xy[0], xy[1], z])
            if connection:
                require(distance_to_path(root, connection["path"]) <= .4, "Interpolated root leaves connection")
            roots.append(root)
        yaws = self._headings(p, roots, centres, issues)
        seated = None
        if p.get('seat'):
            require(not any((t.get('carried') or {}).get('person') == p['subject'] or
                            (t.get('physics') or {}).get('held_by') == p['subject'] for t in planned.get('things',[])),
                    'Seated waiting supports observation and gestures, not held-object simulation')
            require(connection is not None and connection['mode'] != 'climb', 'Seated waiting needs a declared seated support connection')
            require(p['seat'] in self.entities, 'Unknown seat support entity')
            require(all(np.linalg.norm(r - roots[0]) < 1e-6 for r in roots), 'Seated waiting cannot translate its root')
            surfaces = [z for z,e,g,n in self.support.surfaces(*roots[0][:2]) if e == p['seat'] and n > .8]
            require(surfaces, 'No horizontal seat surface under the seated root')
            seated = max(surfaces) - roots[0][2]
            require(.25 <= seated <= .85, 'Seat surface is out of supported reach')
        leans = climb_lean(roots, self.fps, connection) if connection and connection["mode"] == "climb" else np.zeros(len(roots))
        vertical_speed = np.abs(np.gradient(np.asarray(roots)[:, 2])) * self.fps
        controls = []
        for t, root, yaw, lean, rise in zip(times, roots, yaws, leans, vertical_speed):
            row = {"time": float(t), "position": root.tolist(), "yaw": float(yaw)}
            if connection and connection["mode"] == "climb":
                row["climbing"] = True
                row["body_lean_deg"] = float(lean)
                yaw_r = math.radians(yaw)
                forward = np.array([-math.sin(yaw_r), math.cos(yaw_r), 0.0])
                lateral = np.array([math.cos(yaw_r), math.sin(yaw_r), 0.0])
                body_rotation = axisquat(lateral, -float(lean))
                phase = (root[2] - roots[0][2]) / .45 * math.pi
                activity = min(1., max(float(lean) / 20., float(rise) / .12))
                row["climb_activity"] = activity
                for side, sign in (("left", -1), ("right", 1)):
                    hand_height = .46 * (1 - activity) + (1.04 + .06 * math.sin(phase + sign * math.pi / 2)) * activity
                    local_hand = forward * .08 + lateral * sign * h * .15 + [0, 0, h * hand_height]
                    row[side + "_hand"] = (root + rotate(body_rotation, [local_hand])[0]).tolist()
            for row_part in planned.get("parts", []):
                if row_part.get("by") == p["subject"] and row_part["start"] - 0.4 <= t <= row_part["start"] + 0.3:
                    operation = self.control_operations.get(row_part['part'])
                    if operation is not None:
                        row['right_hand'] = list(operation['contact'])
                    elif row_part['part'] in self.entities:
                        row["right_hand"] = self.part_centre(row_part["part"]).tolist()
            for hand in p.get("hands", []):
                if hand["start"] - 1e-9 <= t <= hand["end"] + 1e-9:
                    target = self._look_point(hand["reach"], t, centres, root[:2])
                    # A coarse figure's hand target is a direction (proxy/motion README): pointing at a
                    # landmark far away is what it shows. Only pick-ups and placements are held to reach.
                    for side in ("left", "right"):
                        if hand["side"] in (side, "both"):
                            row[side + "_hand"] = target.tolist()
            controls.append(row)
        for side in ("left", "right"):
            carried = [c for c in planned.get("things", []) if c["mode"] == "carried"
                       and c.get("carried", {}).get("person") == p["subject"] and c["carried"]["side"] == side]
            held = [c for c in planned.get("things", []) if c["mode"] == "physics"
                    and c["physics"].get("held_by") == p["subject"] and c["physics"].get("side", "right") == side]
            spans = [(c["carried"]["from"], c["carried"]["to"]) for c in carried] + \
                    [(0.0, c["physics"]["release"]) for c in held]
            for a, b in spans:
                for row in controls:
                    if a - 1e-9 <= row["time"] <= b + 1e-9 and side + "_hand" not in row:
                        r = math.radians(row["yaw"])
                        forward = np.array([-math.sin(r), math.cos(r), 0.0])
                        row[side + "_hand"] = (np.asarray(row["position"]) + forward * 0.45 * h
                                               + np.array([math.cos(r), math.sin(r), 0.0]) * (1 if side == "right" else -1) * 0.12 * h
                                               + [0, 0, 0.55 * h]).tolist()
        # Connection elevation affects easing. Speed limits use the original horizontal keys.
        points = [_path_at(path, t)[0] for t in times] if connection else roots
        speed = peak_speed(points, self.fps)
        if speed > MAX_SPEED["person"]:
            issues.append(f"{p['subject']} walks at up to {speed:.1f} m/s; a person walks at most "
                          f"{MAX_SPEED['person']} m/s (an unhurried walk is about 1.0): give the walk more time "
                          "or a shorter route")
        moved = any(np.linalg.norm(r - roots[0]) > 0.05 for r in roots)
        if connection and connection["mode"] == "climb":
            vertical_speed = peak_speed([[r[2], 0] for r in roots], self.fps)
            require(vertical_speed <= .9, "Climbing root moves too fast; shorten the route fragment")
        return {"id": p["subject"], "position": roots[0].tolist(), "height": h, "width_scale": width_scale, "proxy_mode": "coarse-v1", "swing": True,
                **({'gait': {'profile': 'planted-v1' if np.max(np.abs(leans))>1e-8 else 'simple-supported-v1'}} if self.human_motion_policy == 'contact-phases-v2'
                   and seated is None and not (connection or {}).get('contact_animation') else {}),
                **({"connection": connection} if connection else {}),
                "grounding": None if connection else "surface", "rgba": variant.get("rgba", [0.55, 0.55, 0.55, 1]),
                **({'seat_height_m': seated, 'seat_entity': p['seat']} if seated is not None else {}),
                "controls": controls, "expect": ["motion"] if moved else []}

    def _default_yaw(self, root):
        """Face the GT camera's side of the scene when nothing else decides it."""
        d = np.asarray(self.gt["eye"][:2]) - root[:2]
        return _heading(*d) if np.linalg.norm(d) > 0.1 else 0.0

    def _headings(self, p, roots, centres, issues) -> list:
        """Follow travel or explicit target-facing locomotion with bounded shortest turns.

        The path declares walking intervals, including their eased starts and stops. Instantaneous
        speed cannot reliably distinguish those from standing. With no initial look, start facing
        the first travel direction; use the GT side only when the whole path is stationary.
        Target-facing locomotion keeps the latest explicit look during side/back steps.
        """
        faces = sorted(p.get("face", []), key=lambda r: r["t"])
        target_facing = p.get('facing') == 'target'
        require(not target_facing or faces, 'Target-facing locomotion requires face targets')
        step = MAX_TURN / self.fps
        legs = [(a["t"], b["t"], np.subtract(b["at"], a["at"]))
                for a, b in zip(p["path"], p["path"][1:])
                if np.linalg.norm(np.subtract(b["at"], a["at"])) > 0.02]
        last = _heading(*legs[0][2]) if legs else self._default_yaw(roots[0])
        ideal, walked = [], []
        for i, t in enumerate(self.times):
            direction = next((d for start, end, d in legs if start <= t < end), None)
            walking = direction is not None
            face = [f for f in faces if f["t"] <= t + 1e-9]
            if walking and not (target_facing and face):
                last = _heading(*direction)
            elif face:
                d = self._look_point(face[-1]["look"], t, centres)[:2] - roots[i][:2]
                if np.linalg.norm(d) > 0.05:
                    last = _heading(*d)
            ideal.append(last)
            walked.append(walking and not target_facing)
        yaws = _rate_limited(ideal, step)
        # Allow the body to finish turning before the next requested look.
        # The final look may end mid-turn if there is too little time to arrive.
        edges = [_first_frame(f["t"], self.fps, len(yaws)) for f in faces] + [len(yaws)]
        for f, i, end in zip(faces, edges, edges[1:]):
            if end == len(yaws) and end - i < max(1, round(ARRIVE_BY * self.fps)):
                continue                  # too late in the clip for the look to matter
            errors = []
            for j in range(i, end):
                if walked[j]:
                    continue
                target = self._look_point(f["look"], j / self.fps, centres)[:2] - roots[j][:2]
                if np.linalg.norm(target) > 0.05:
                    errors.append(abs((yaws[j] - _heading(*target) + 180.0) % 360.0 - 180.0))
            if not errors:
                continue                  # walking throughout, or no distinct target to face
            best = min(errors)
            if best > ARRIVE_TOL:
                issues.append(f"{p['subject']} cannot face {f['look'] if isinstance(f['look'], str) else 'that point'} "
                              f"from {f['t']:.2f} s: it needs about {best / MAX_TURN:.2f} s more of standing "
                              "still to turn, so plan that look earlier")
        return yaws

    def _hands(self, rig, person) -> dict:
        """{side: per-frame (hand endpoint, limb direction)} -- `_coarse_person`'s own construction."""
        h, controls = person["height"], person["controls"]
        width_scale = person.get('width_scale', 1.)
        out = {}
        for side, sign in (("left", -1), ("right", 1)):
            key = side + "_hand"
            if not any(key in c for c in controls):
                continue
            rows = []
            for frame in rig["frames"]:
                t, root, yaw = frame["time"], np.asarray(frame["root"]), math.radians(frame["yaw"])
                if frame.get('articulation'):
                    endpoint=np.asarray(frame['hands'][side]['hand'])
                    lateral=np.array([math.cos(yaw),math.sin(yaw),0.])
                    shoulder=root+rotate(frame['body_rotation'],[lateral*sign*SHOULDER_SIDE*h*width_scale+[0,0,SHOULDER*h]])[0]
                    direction=(endpoint-shoulder)/max(np.linalg.norm(endpoint-shoulder),1e-9)
                    rows.append((endpoint,direction));continue
                shoulder = root + np.array([math.cos(yaw), math.sin(yaw), 0.0]) * sign * SHOULDER_SIDE * h * width_scale \
                    + [0, 0, SHOULDER * h]
                a, b = next(((a, b) for a, b in zip(controls, controls[1:]) if a["time"] <= t <= b["time"] + 1e-9),
                            (controls[-2], controls[-1]))
                u = (t - a["time"]) / (b["time"] - a["time"])
                rest = shoulder + [0, 0, -LIMB * h]
                target = np.asarray(a.get(key, rest), float) * (1 - u) + np.asarray(b.get(key, rest), float) * u
                direction = (target - shoulder) / max(np.linalg.norm(target - shoulder), 1e-9)
                rows.append((shoulder + direction * LIMB * h, direction))
            out[side] = rows
        return out

    # -------------------------------------------------------------- things

    def _asset(self, variant):
        """The variant's asset re-centred on its bounding box (a simulated body turns about its middle)."""
        asset = deepcopy(variant["asset_record"])
        asset.pop("sha256", None)
        scale = float(variant.get("scale", 1.0))
        bounds = object_assets.bounds(asset, scale)
        centre = (np.asarray(bounds["min"]) + np.asarray(bounds["max"])) / 2 / scale
        for mesh in asset["meshes"]:
            mesh["offset"] = (np.asarray(mesh.get("offset", [0, 0, 0]), float) - centre).tolist()
        return asset, scale, object_assets.bounds(asset, scale)

    def _rest_pose(self, thing, bounds, *, at=None):
        """Resting on what is under its whole footprint: the highest support under its corners and
        middle (an object on a rounded support sits on its top, not sunk into its side)."""
        xy = np.asarray(at if at is not None else thing["at"], float)
        found = self._surface(xy, on=thing.get("on"))
        require(found is not None, f"no surface to rest on at ({xy[0]:.2f}, {xy[1]:.2f}), on={thing.get('on')!r}")
        top = found[0]
        for dx in (bounds["min"][0], 0.0, bounds["max"][0]):
            for dy in (bounds["min"][1], 0.0, bounds["max"][1]):
                rows = [r[0] for r in self.support.surfaces(xy[0] + dx, xy[1] + dy) if r[0] <= found[0] + 0.5]
                if rows:
                    top = max(top, max(rows))
        return np.array([xy[0], xy[1], top - bounds["min"][2]]), found[1]

    def _held_pose(self, hand, bounds):
        end, direction = hand
        reach = max(abs(bounds["min"][0]), abs(bounds["max"][0]), abs(bounds["min"][1]), abs(bounds["max"][1])) + 0.01
        flat = np.array([direction[0], direction[1], 0.0])
        flat = flat / max(np.linalg.norm(flat), 1e-9)
        centre = end + flat * reach
        return centre - [0, 0, (bounds["min"][2] + bounds["max"][2]) / 2]

    def _kinematic(self, case, thing, variant, hands, issues):
        asset, scale, bounds = self._asset(variant)
        sid, mode = thing["subject"], thing["mode"]
        if self.human_motion_policy == 'contact-phases-v2' and (asset.get('assembled') or {}).get('shape') == 'container':
            require(asset['assembled'].get('topology') == 'open-shell-v1',
                    'Legacy closed container template needs a proxy asset upgrade before current compilation')
        yaw0 = float(thing.get("yaw_deg", 0.0))
        poses = []
        if mode == "rest":
            position, _ = self._rest_pose(thing, bounds)
            poses = [{"position": position.tolist(), "quaternion": _yaw_quat(yaw0), "exists": True}] * self.frames
        elif mode == "path":
            path, z, last_yaw = thing["path"], None, yaw0
            for n, t in enumerate(self.times):
                xy, height = _path_at(path, t)
                found = self._surface(xy, near=z)
                if found is None and height is None:
                    issues.append(f"{sid}'s path has no surface at ({xy[0]:.2f}, {xy[1]:.2f}) at {t:.2f} s")
                    return
                ground = found[0] if found else (z if z is not None else 0.0)
                z = ground
                nxt, _ = _path_at(path, min(t + 0.2, self.duration))
                if np.linalg.norm(nxt - xy) > 0.02:
                    last_yaw = _heading(*(nxt - xy))
                lift = float(height or 0.0)
                poses.append({"position": [float(xy[0]), float(xy[1]), ground + lift - bounds["min"][2]],
                              "quaternion": None, "exists": True, "yaw": last_yaw})
            flying = any(r.get("height") for r in path)
            limit = MAX_SPEED["flying" if flying else ("animal" if variant.get("kind") == "animal" else "person")]
            speed = peak_speed([q["position"] for q in poses], self.fps)
            if speed > limit:
                issues.append(f"{sid} moves at up to {speed:.1f} m/s; at most {limit} m/s reads as natural for it "
                              "in a clip this short: give the move more time or a shorter route")
            yaws = _unwrap([p.pop("yaw") for p in poses])
            if self.human_motion_policy == 'contact-phases-v2' and variant.get('kind') == 'animal':
                yaws=_travel_headings(path,self.times,rate=120.,rest_yaw=yaw0)
                alignment=_travel_alignment(poses,yaws)
                if alignment['maximum_error_deg']>75:
                    issues.append(f"{sid} faces {alignment['maximum_error_deg']:.1f} degrees away from travel "
                                  f"at frame {alignment['frame']}; allow a turn before travel instead of sustained sideways motion")
            for p, y in zip(poses, yaws):
                p["quaternion"] = _yaw_quat(y)
        elif mode == "carried":
            c = thing["carried"]
            hand = hands.get(c["person"], {}).get(c["side"])
            require(hand, f"{c['person']} has no {c['side']} hand planned to carry with")
            start = None if c["from"] <= 0 else self._rest_pose(thing, bounds)[0]
            place = None
            if c.get("place_at") is not None or c["to"] < self.duration - 1e-6:
                where = c.get("place_at") or thing.get("at")
                require(where is not None, "carried.to ends before the clip but no place_at says where it goes")
                place = self._rest_pose({**thing, "on": c.get("place_on", thing.get("on"))}, bounds, at=where)[0]
            f0, f1 = round(c["from"] * self.fps), round(c["to"] * self.fps)
            ease = max(1, round(0.4 * self.fps))
            for n in range(self.frames):
                held = self._held_pose(hand[n], bounds)
                if n < f0:
                    pos = start if start is not None else held
                elif n < f0 + ease and start is not None:
                    u = (n - f0) / ease
                    pos = (1 - u) * start + u * held
                elif n <= f1 or place is None:
                    pos = held
                elif n < f1 + ease:
                    u = (n - f1) / ease
                    pos = (1 - u) * self._held_pose(hand[f1], bounds) + u * place
                else:
                    pos = place
                poses.append({"position": np.asarray(pos, float).tolist(), "quaternion": _yaw_quat(yaw0), "exists": True})
            for label, fixed, frame in (("pick-up", start, f0), ("placement", place, f1)):
                if fixed is not None:
                    d = self._held_pose(hand[min(frame, self.frames - 1)], bounds) - fixed
                    # A coarse figure does not bend: the hand reaches towards a low object and the
                    # object rises into it, so only the distance across the ground is held to reach.
                    across, down = float(np.linalg.norm(d[:2])), float(abs(d[2]))
                    if across > 0.6 or down > 1.3:
                        issues.append(f"{sid}: at {label} the hand is {across:.2f} m across and {down:.2f} m above "
                                      "where the object rests; walk the person to within half a metre of it")
        else:
            require(False, f"unknown mode {mode}")
        self._add_asset(case, sid, asset, scale, variant, poses, kind="kinematic_object")
        if (self.human_motion_policy == 'contact-phases-v2' and variant.get('kind') == 'animal'
                and mode == 'path'):
            grounded = [(_path_at(thing['path'], t)[1] or 0.) <= 1e-6 for t in self.times]
            shape = (asset.get('assembled') or {}).get('shape')
            require(not any(grounded) or shape in ('quadruped', 'bird'),
                    'Ground animal travel needs a compatible segmented stepping asset')
            from ...proxy.motion.steps import animal_steps, settle_wings
            selected = [e for e in case['additions'] if e.get('parent') == sid]
            selected_ids = {e['id'] for e in selected}
            local_tracks = {eid:case['entity_tracks'][eid]['poses'] for eid in selected_ids}
            def foot_ground(point):
                found = self._surface(point[:2], near=point[2])
                if found is None:return None
                # A nearby upper layer is the bearing surface, rather than the lower plane beneath it.
                tops = [r[0] for r in self.support.surfaces(*point[:2])
                        if r[3] >= math.cos(math.radians(35)) and found[0]-1e-6 <= r[0] < point[2]+.06]
                return max(tops, default=found[0])
            if shape not in ('quadruped', 'bird'):
                return  # Other airborne shapes retain their authored root movement.
            record = animal_steps(selected, local_tracks, sid, poses, self.fps, foot_ground, grounded=grounded)
            if shape == 'bird':
                settle_wings(selected, local_tracks, sid, poses, self.fps, grounded)
            record['travel_alignment']=alignment
            case['additions'] = [e for e in case['additions'] if e['id'] not in selected_ids] + selected
            for eid in selected_ids:case['entity_tracks'].pop(eid, None)
            for eid,rows in local_tracks.items():
                case['entity_tracks'][eid] = {'times':[n/(self.frames-1) for n in range(self.frames)],'poses':rows}
            case.setdefault('animal_motion_records', []).append(record)
        if mode == "carried":
            # In the hand it touches the limb that holds it: that contact is the carrying, not a collision.
            holder = thing["carried"]["person"]
            held = case.setdefault("held_contacts", {})
            held.setdefault(sid, []).extend([f"{holder}-{thing['carried']['side']}{LIMB_SUFFIX}", f"{holder}-body"])
            held.setdefault(holder, []).extend(e["id"] for e in case["additions"] if (e.get("parent") or e["id"]) == sid)

    def _add_asset(self, case, sid, asset, scale, variant, poses, *, kind):
        identity = {"reference": variant["reference"]["path"], "condition_id": sid}
        entities, tracks = object_assets.expand(asset, sid, poses, scale=scale, identity=identity)
        case["additions"] += entities
        for name, rows in tracks.items():
            case["entity_tracks"][name] = {"times": [n / (self.frames - 1) for n in range(self.frames)], "poses": rows}
        case["motion_subjects"].append({"id": sid, "group": sid, "kind": kind})

    def _physics(self, case, thing, variant, hands, issues) -> list:
        return self._physics_many(case, [thing], {thing['subject']: variant}, hands)

    def _physics_body(self, thing, variant, hands):
        ph, sid = thing["physics"], thing["subject"]
        asset, scale, bounds = self._asset(variant)
        extent = np.asarray(bounds["extent"])
        release = round(ph["release"] * self.fps)
        if ph.get("held_by"):
            hand = hands.get(ph["held_by"], {}).get(ph.get("side", "right"))
            require(hand, f"{ph['held_by']} has no {ph.get('side', 'right')} hand planned to hold with")
            start = self._held_pose(hand[release], bounds)
        elif ph.get("start") is not None:
            start = np.asarray(ph["start"], float)
            found = self._surface(start[:2], on=thing.get("on"), near=start[2])
            if found is not None and start[2] + bounds["min"][2] < found[0]:
                start[2] = found[0] - bounds["min"][2] + 0.005
        else:
            start, _ = self._rest_pose(thing, bounds)
            start[2] += 0.005
        body = {"id": sid, "position": start.tolist(), "mass": float(ph["mass_kg"]),
                "restitution": float(ph["restitution"]), "friction": float(ph["friction"]),
                "linear_velocity": [float(v) for v in ph["velocity"]],
                "quaternion": _yaw_quat(float(thing.get("yaw_deg", 0.0))),
                "object_asset": asset, "asset_scale": scale,
                "identity": {"reference": variant["reference"]["path"], "condition_id": sid},
                "rgba": variant.get("rgba", [0.6, 0.6, 0.6, 1])}
        round_body = float(np.ptp(extent)) <= 0.04 * float(extent.mean())
        if round_body:
            d = float(extent.mean())
            body.update(shape="sphere", size=[d, d, d])
        else:
            meshes = object_assets.local_geometry(asset, scale)
            vertices, indices = [], []
            for mesh in meshes:
                indices.extend(i + len(vertices) for i in mesh["indices"])
                vertices.extend(mesh["vertices"])
            body.update(shape="convex", size=extent.tolist(), vertices=vertices, indices=indices)
        expect = {"fall": ["motion", "impact"], "bounce": ["motion", "impact", "rebound"],
                  "roll": ["motion", "contact"], "slide": ["motion", "contact"],
                  "break": ["motion", "impact", "fracture"]}[ph["behaviour"]]
        body["expect"] = expect
        if ph["behaviour"] == "break":
            body["fracture"] = self._fragments(body, extent, start, variant)
        require(self.frames - release >= 2, 'release leaves no time to move')
        return body, release, bounds, ph, start

    def _physics_many(self, case, things, variants, hands) -> list:
        prepared = [self._physics_body(t, variants[t['subject']], hands) for t in things]
        release = min(row[1] for row in prepared)
        bodies = [row[0] for row in prepared]
        for body, when, bounds, ph, start in prepared:
            if when != release:
                require(not ph.get('held_by'),
                        'A later held release in coupled physics needs a moving pre-release controller')
                require(not any('fracture' in b for b in bodies),
                        'Coupled fracture requires a common release time')
                body['release_frame'] = when - release
        frames = self.frames - release
        require(frames >= 2, "release leaves no time to move")
        speed = max(float(np.linalg.norm(row[3]['velocity'])) for row in prepared)
        environment = self.local_world([row[4] for row in prepared], margin=LOCAL_MARGIN + speed * frames / self.fps)
        if self.human_motion_policy == 'contact-phases-v2':
            static = {m['id'] for m in case['motion_subjects'] if m.get('kind') == 'kinematic_object'}
            companions = []
            for entity in case['additions']:
                if entity.get('motion_subject') not in static:continue
                track = case['entity_tracks'].get(entity['id'], {}).get('poses', [])
                if not track or not all(p.get('exists',True) and
                        np.allclose(p['position'], track[0]['position'], atol=1e-9, rtol=0) and
                        np.allclose(p['quaternion'], track[0]['quaternion'], atol=1e-9, rtol=0) for p in track):continue
                companions.append({**entity, 'position':track[0]['position'],
                                   'quaternion':track[0]['quaternion'], 'collision':True})
            environment = {**environment, 'entities':environment['entities']+companions}
        result = compile_motion(environment,
                                {}, {"schema": "worldharness-motion-spec-v1", "units": "m",
                                     "seed": self.seed, "bodies": bodies}, frames=frames, fps=self.fps)
        compiled = result["case"]
        prefixes = {}
        fragments = set()
        for body, when, bounds, ph, start in prepared:
            held_rows = []
            for n in range(release):
                pos = self._held_pose(hands[ph["held_by"]][ph.get("side", "right")][n], bounds) if ph.get("held_by") else start
                held_rows.append({"position": np.asarray(pos, float).tolist(), "quaternion": body["quaternion"], "exists": True})
            prefixes[body['id']] = held_rows
            for fragment in body.get('fracture', {}).get('fragments', []):
                fragments.add(fragment['id'])
        times = [n / (self.frames - 1) for n in range(self.frames)]
        owners = {e['id']: e.get('motion_subject', e['id']) for e in compiled['additions']}
        for name, track in compiled["entity_tracks"].items():
            if release:
                if name in fragments:
                    pre = [{**track['poses'][0], 'exists':False} for _ in range(release)]
                else:
                    # Render entities may expand one reference asset into several mesh parts.
                    subject = owners[name]
                    pre = [dict(row) for row in prefixes[subject]]
                rows = pre + track["poses"]
            else:
                rows = track["poses"]
            case["entity_tracks"][name] = {"times": times, "poses": rows}
        case["additions"] += compiled["additions"]
        for e in compiled.get("action_events", []):
            case["action_events"].append({**e, "time": e["time"] + release / self.fps} if "time" in e else e)
        case["motion_subjects"] += [{**m, "kind": "rigid_body"} for m in compiled.get("motion_subjects", [])]
        sid = '+'.join(body['id'] for body in bodies)
        return [{**c, "name": f"{sid}:{c['name']}"} if not c["name"].startswith(sid) else c
                for c in result["motion"]["checks"]["checks"]]

    def _fragments(self, body, extent, start, variant) -> dict:
        dx, dy, dz = (float(v) for v in extent)
        mass = body["mass"] / 6
        pieces = []
        for i, ox in enumerate((-dx / 3, 0.0, dx / 3)):
            for j, oy in enumerate((-dy / 4, dy / 4)):
                pieces.append({"id": f"{body['id']}-piece-{i}{j}", "shape": "box",
                               "position": [ox, oy, 0.0], "size": [dx / 3 * 0.96, dy / 2 * 0.96, dz * 0.96],
                               "mass": mass, "restitution": 0.15, "friction": 0.8,
                               "rgba": variant.get("rgba", body["rgba"])})
        targets = set()
        for ox in (-1.0, 0.0, 1.0):
            for oy in (-1.0, 0.0, 1.0):
                targets |= {row[1] for row in self.support.surfaces(start[0] + ox, start[1] + oy)}
        require(targets, "nothing below to break on")
        drop = max(0.2, float(start[2] - (self.support.ground(start[0], start[1], near=start[2] - 1) or start[2] - 1)))
        energy = body["mass"] * 9.81 * drop
        return {"contact_entities": sorted(targets), "min_impact_energy_j": max(0.005, 0.2 * energy),
                "dispersion_energy_fraction": 0.15, "fragments": pieces}

    # -------------------------------------------------------------- camera

    def _camera(self, planned, centres) -> tuple[dict, list]:
        keys = sorted(deepcopy(planned["camera"]["keys"]), key=lambda k: k["t"])
        cid = planned["camera"].get("connection")
        connection = None
        if cid:
            connection = next((c for c in (self.scene.exploration or {}).get("connections", []) if c["id"] == cid), None)
            require(connection is not None and planned["viewpoint"] == "first_person",
                    "Camera connection must be a declared first-person traversal")
        notes = []
        if planned["gt_start"]:
            # The GT target is a point on the GT ray (often 1 m ahead); look along that ray, far out,
            # so the view does not swing round once the eye walks past the point.
            ray = np.asarray(self.gt["target"]) - np.asarray(self.gt["eye"])
            far = (np.asarray(self.gt["eye"]) + ray / max(np.linalg.norm(ray), 1e-9) * 30.0).tolist()
            for key in keys:
                if (key['t'] <= min(2.,self.duration*.25) and isinstance(key['look'],list)
                        and np.linalg.norm(np.asarray(key['look'])-self.gt['target']) < 1e-4
                        and np.linalg.norm(np.asarray(key['eye'])-self.gt['eye'][:2]) < .2):
                    key['look'] = far
                    notes.append('Normalized a stationary GT hold target to the same far viewing ray')
            gt_key = {"t": 0.0, "eye": self.gt["eye"][:2], "height": self.gt_height, "look": far, "fov_scale": 1.0}
            keys = [gt_key] + [k for k in keys if k["t"] > 0.05]
        if keys[0]["t"] > 0:
            keys.insert(0, {**keys[0], "t": 0.0})
        if keys[-1]["t"] < self.duration:
            keys.append({**keys[-1], "t": self.duration})
        lo_h, hi_h = self.volume["eye_above_ground"]
        lo_f, hi_f = self.volume["fov_scale"]
        from ...contracts.scene_events import inspection_policy
        inspection = inspection_policy(planned, getattr(self.scene, 'events', None))
        if inspection:
            event_lo, event_hi = np.asarray(inspection['horizontal_fov_deg']) / self.gt['fov']
        for k in keys:
            x, y = volumes.clamp_xy(self.volume, *k["eye"])
            if abs(x - k["eye"][0]) + abs(y - k["eye"][1]) > 1e-6:
                notes.append(f"camera key at {k['t']:.2f} s moved into the volume: ({k['eye'][0]:.2f}, {k['eye'][1]:.2f}) -> ({x:.2f}, {y:.2f})")
            k["eye"] = [x, y]
            k["height"] = float(np.clip(k.get("height", self.gt_height), lo_h, hi_h))
            if "z" in k:
                require(math.isfinite(k["z"]), "Camera absolute elevation must be finite")
                surface = self._surface(k["eye"], near=k["z"] - self.gt_height)
                require(surface is not None and lo_h <= k["z"] - surface[0] <= hi_h,
                        "Camera absolute elevation is outside the supported height range")
            allowed = (event_lo, event_hi) if inspection and (inspection.get('mid_event') or k['t']/self.duration > inspection['establish_fraction']) else (lo_f, hi_f)
            k["fov_scale"] = float(np.clip(k.get("fov_scale", 1.0), *allowed))
        from scipy.interpolate import PchipInterpolator
        kt = np.asarray([k["t"] for k in keys])
        if len(keys) == 1:
            series = {name: np.full(self.frames, value) for name, value in
                      (("x", keys[0]["eye"][0]), ("y", keys[0]["eye"][1]), ("h", keys[0]["height"]), ("f", keys[0]["fov_scale"]))}
        else:
            t = np.asarray(self.times)
            series = {"x": PchipInterpolator(kt, [k["eye"][0] for k in keys])(t),
                      "y": PchipInterpolator(kt, [k["eye"][1] for k in keys])(t),
                      "h": PchipInterpolator(kt, [k["height"] for k in keys])(t),
                      "f": PchipInterpolator(kt, [k["fov_scale"] for k in keys])(t)}
        if any("z" in k for k in keys):
            zs = [k.get("z", self._surface(k["eye"])[0] + k["height"]) for k in keys]
            series["z"] = PchipInterpolator(kt, zs)(np.asarray(self.times))
        eyes, targets, fovs, ground = [], [], [], None
        lo_p, hi_p = self.volume["pitch_deg"]
        for n, t in enumerate(self.times):
            x, y = volumes.clamp_xy(self.volume, float(series["x"][n]), float(series["y"][n]))
            found = self._surface((x, y), near=float(series["z"][n]) - self.gt_height if "z" in series else ground)
            ground = found[0] if found else ground
            require(ground is not None, f"no ground under the camera at ({x:.2f}, {y:.2f})")
            eye = np.array([x, y, ground + float(np.clip(series["h"][n], lo_h, hi_h))])
            if "z" in series:
                eye[2] = float(series["z"][n])
                require(lo_h - .05 <= eye[2] - ground <= hi_h + .05, "Camera elevation leaves supported height range")
            if n == 0 and planned["gt_start"]:
                eye = np.asarray(self.gt["eye"], float)
            if connection:
                from .exploration import distance_to_path
                require(distance_to_path(eye - [0, 0, self.gt_height], connection["path"]) <= .4,
                        "Exploration camera leaves its declared connection")
            i = max(0, int(np.searchsorted(kt, t, side="right")) - 1)
            j = min(i + 1, len(keys) - 1)
            a = self._look_point(keys[i]["look"], t, centres) - eye
            b = self._look_point(keys[j]["look"], t, centres) - eye
            u = 0.0 if j == i else (t - kt[i]) / max(kt[j] - kt[i], 1e-9)
            u = u * u * (3 - 2 * u)
            ya, pa = volumes.heading([0, 0, 0], a)
            yb, pb = volumes.heading([0, 0, 0], b)
            yb = ya + ((yb - ya + 180) % 360 - 180)
            yaw, pitch = (1 - u) * ya + u * yb, float(np.clip((1 - u) * pa + u * pb, lo_p, hi_p))
            dist = max(1.0, (1 - u) * np.linalg.norm(a) + u * np.linalg.norm(b))
            r, q = math.radians(yaw), math.radians(pitch)
            target = eye + dist * np.array([-math.sin(r) * math.cos(q), math.cos(r) * math.cos(q), math.sin(q)])
            allowed = (event_lo, event_hi) if inspection and (inspection.get('mid_event') or t/self.duration > inspection['establish_fraction']) else (lo_f, hi_f)
            fov = self.gt["fov"] * float(np.clip(series["f"][n], *allowed))
            if n == 0 and planned["gt_start"]:
                target, fov = np.asarray(self.gt["target"], float), self.gt["fov"]
            eyes.append(eye.tolist())
            targets.append(target.tolist())
            fovs.append(float(fov))
        last = self.frames - 1
        return ({"eye": [[n / last, e] for n, e in enumerate(eyes)],
                 "target": [[n / last, e] for n, e in enumerate(targets)],
                 "fov": fovs[0], "fov_track": [[n / last, f] for n, f in enumerate(fovs)]}, notes)

    def _camera_volume_checks(self, case):
        # The camera track is already resolved. Sampling it needs no entity poses.
        outside = volumes.case_violations(self.volume, {"entities": []}, case, self.gt["fov"], samples=33)
        return ["camera leaves the volume: " + v for v in outside[:3]]

    def _camera_clearance(self, camera) -> list[str]:
        out = []
        for n, (_, eye) in enumerate(camera["eye"]):
            for dx, dy in ((0, 0), (0.15, 0), (-0.15, 0), (0, 0.15), (0, -0.15)):
                near = [r for r in self.support.surfaces(eye[0] + dx, eye[1] + dy)
                        if abs(r[0] - eye[2]) < CAMERA_CLEARANCE]
                if near:
                    out.append(f"camera eye at frame {n} is within {CAMERA_CLEARANCE} m of {near[0][1]}")
                    return out
        return out

    def camera_speed(self, case, segments) -> list[dict]:
        """Each planned segment's measured eye speed (m/s), turn rate (deg/s) and zoom, and its band."""
        eyes = np.asarray([e for _, e in case["camera"]["eye"]])
        targets = np.asarray([e for _, e in case["camera"]["target"]])
        fovs = np.asarray([f for _, f in case["camera"]["fov_track"]])
        d = targets - eyes
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        out = []
        for s in segments:
            a = min(self.frames - 1, max(0, round(s["start"] * self.fps)))
            b = min(self.frames - 1, max(a + 1, round(s["end"] * self.fps)))
            dt = (b - a) / self.fps
            path = float(np.linalg.norm(np.diff(eyes[a:b + 1], axis=0), axis=1).sum())
            turn = float(np.degrees(np.arccos(np.clip((d[a:b] * d[a + 1:b + 1]).sum(1), -1, 1))).sum())
            zoom = float(np.abs(np.diff(fovs[a:b + 1])).sum())
            speed, rate = path / dt, (turn + zoom) / dt
            band = next(name for name, ms, ds in BANDS if speed <= ms and rate <= ds)
            out.append({"start": s["start"], "end": s["end"], "planned": s["speed"], "measured": band,
                        "speed_m_s": round(speed, 3), "turn_deg_s": round(turn / dt, 2), "zoom_deg": round(zoom, 2)})
        return out
