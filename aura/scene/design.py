"""Design seeded train and test cases from scene capabilities.

Redistribute unsupported categories and record their shortfall in the split
composition. Check camera feasibility and separate the splits by case ID,
motion fingerprint and route similarity.
"""
from __future__ import annotations

import math
import random
from copy import deepcopy

import numpy as np

from ..core import digest, require
from ..world.geometry import rotate, state_at

KINDS = ("camera", "joint", "subject", "environment", "boundary", "dynamics", "human")
PATTERNS = ("traverse", "push_pull", "reveal_return", "orbit")
SPEEDS = {"slow": 0.5, "medium": 1.0, "fast": 1.5}
DEFAULT_MIX = {"camera": 24, "joint": 18, "subject": 12, "environment": 6,
               "boundary": 10, "dynamics": 15, "human": 15}
# A GT start uses the photograph's exact camera pose at frame zero.
STARTS = ("gt", "site")
DEFAULT_START_MIX = {"round1": {"gt": 40, "site": 60}, "later": {"gt": 0, "site": 100}}
SAMPLES = 9
NEAR_EYE, NEAR_TARGET = 0.15, 0.15
PLAN_SCHEMA = "worldharness-plan-v1"


# ------------------------------------------------------------------ identity

def motion(case):
    env = case.get("environment") or {}
    return {"camera": case["camera"], "joints": case.get("joints", {}), "objects": case.get("objects", {}),
            "additions": [[e["id"], e["position"]] for e in case.get("additions", [])],
            "choices": env.get("choices", {}),
            **{key: case[key] for key in ("entity_tracks", "articulations") if case.get(key)}}


def fingerprint(world, case):
    return digest({"world": digest(world), "motion": motion(case)})


def _route(case):
    from ..world.geometry import interpolate
    times = [i / (SAMPLES - 1) for i in range(SAMPLES)]
    camera = case["camera"]
    return (np.array([interpolate(camera["eye"], t) for t in times]),
            np.array([interpolate(camera["target"], t) for t in times]))


def route_distance(a, b):
    (ea, ta), (eb, tb) = _route(a), _route(b)
    return float(np.linalg.norm(ea - eb, axis=1).mean()), float(np.linalg.norm(ta - tb, axis=1).mean())


def near_duplicate(a, b):
    """Same kind of motion along nearly the same route (camera within NEAR_* units)."""
    if set(a.get("joints", {})) != set(b.get("joints", {})) or a.get("subject") != b.get("subject"):
        return False
    if (a.get("environment") or {}).get("choices") != (b.get("environment") or {}).get("choices"):
        return False
    # Identical camera paths may intentionally demonstrate different physical or
    # articulated actions. Compare the motion itself, not merely the entity names.
    for key in ("objects", "entity_tracks", "articulations", "joints"):
        if a.get(key, {}) != b.get(key, {}):
            return False
    eye, target = route_distance(a, b)
    return eye < NEAR_EYE and target < NEAR_TARGET


# ------------------------------------------------------------- allocation

def allocate(total, weights):
    """Largest-remainder allocation of `total` cases over positive weights."""
    weights = {k: float(v) for k, v in weights.items() if v > 0}
    require(weights, "Allocation needs a positive weight")
    scale = total / sum(weights.values())
    raw = {k: v * scale for k, v in weights.items()}
    counts = {k: int(math.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (counts[k] - raw[k], k))[:total - sum(counts.values())]:
        counts[k] += 1
    return counts


def available_kinds(scene):
    kinds = ["camera"]
    if scene.world.get("joints"):
        kinds.append("joint")
    if subject_kinds(scene):
        kinds.append("subject")
    if scene.construction:
        kinds.append("environment")
    return kinds


# ---------------------------------------------------------------- subjects

def subject_kinds(scene):
    from . import subject_kinds as kinds
    return kinds(scene)


def _subject(scene, kind, rng):
    from . import subject_builder
    return subject_builder(scene, kind)(scene=scene, rng=rng)


# ------------------------------------------------------------------ camera

def _jitter(point, rng, amount):
    return (np.asarray(point, float) + [rng.uniform(-amount, amount) for _ in range(3)]).tolist()


def _level(point, height):
    return [point[0], point[1], height]


def _yaw(point, center, degrees):
    a = math.radians(degrees)
    d = np.asarray(point, float) - center
    return (center + [d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a), d[2]]).tolist()


def gt_pose(scene):
    """The GT photograph's camera (eye, target, horizontal fov), when the world records it."""
    cam = scene.world.get("source_camera")
    if not cam:
        return None
    return {"eye": list(map(float, cam["eye"])), "target": list(map(float, cam["target"])),
            "fov": float(cam.get("horizontal_fov", scene.proxy.get("fov", 62)))}


def camera_route(scene, rng, pattern, speed, focus=None, start=None):
    """A camera route of `pattern` at `speed`.

    `start="gt"`: frame 0 is exactly the GT photograph's camera (eye, look direction and field
    of view), so the photograph can serve as the case's first frame; the route then moves
    away from it. Otherwise the route starts at a random camera site.
    """
    sites, targets = scene.spec["camera_sites"], scene.spec["targets"]
    k = SPEEDS[speed]
    anchor = gt_pose(scene) if start == "gt" else None
    require(start != "gt" or anchor, f"Scene {scene.id} has no GT camera (world.source_camera)")
    fov = anchor["fov"] if anchor else scene.proxy.get("fov", 62)
    if anchor:
        a = min(range(len(sites)), key=lambda i: float(np.linalg.norm(np.asarray(sites[i]) - anchor["eye"])))
        start_eye = list(anchor["eye"])
        # The GT look direction extended to a point of interest's range keeps frame 0 identical.
        look = np.asarray(anchor["target"], float) - start_eye
        reach = float(np.linalg.norm(np.asarray(rng.choice(targets)) - start_eye)) or 8.0
        first_aim = (np.asarray(start_eye) + look / np.linalg.norm(look) * reach).tolist()
    else:
        a = rng.randrange(len(sites))
        start_eye = _jitter(sites[a], rng, 0.05)
        first_aim = None
    start = start_eye
    aim = list(focus) if focus is not None else _jitter(rng.choice(targets), rng, 0.08)
    if pattern == "traverse":
        b = rng.choice([i for i in range(len(sites)) if i != a])
        end = (np.asarray(start) + min(1.0, 0.45 * k) * (np.asarray(sites[b]) - np.asarray(start))).tolist()
        mid = ((np.asarray(start) + np.asarray(end)) / 2 + [rng.uniform(-.1, .1), rng.uniform(-.1, .1), 0]).tolist()
        mid = _level(mid, (start[2] + end[2]) / 2)
        last = list(focus) if focus is not None else _jitter(rng.choice(targets), rng, 0.08)
        eye = [[0, start], [0.5, mid], [1, end]]
        target = [[0, aim], [0.5, ((np.asarray(aim) + np.asarray(last)) / 2).tolist()], [1, last]]
    elif pattern == "push_pull":
        # Move along the floor plane only: the eye keeps its site height and the view tilts.
        towards = (np.asarray(aim) - np.asarray(start)) * [1, 1, 0]
        near = (np.asarray(start) + 0.28 * k * towards).tolist()
        eye = [[0, start], [0.5, near], [1, (np.asarray(start) + 0.08 * towards).tolist()]]
        target = [[0, aim], [1, aim]]
    elif pattern == "reveal_return":
        away = list(focus) if focus is not None and len(targets) < 2 else rng.choice(
            [t for t in targets if t != aim] or targets)
        away = _yaw(away, np.asarray(start), rng.choice((-1, 1)) * 25 * k)
        drift = _level(_jitter(start, rng, 0.08 * k), start[2])
        eye = [[0, start], [0.5, drift], [1, start]]
        target = [[0, aim], [0.35, away], [0.65, away], [1, aim]]
    else:  # orbit
        center = np.asarray(aim, float)
        sign = rng.choice((-1, 1))
        eye = [[0, start], [0.5, _yaw(start, center, sign * 18 * k)], [1, _yaw(start, center, sign * 36 * k)]]
        target = [[0, aim], [1, aim]]
    volume = scene.spec.get("camera_volume")
    if volume:
        # Keep every eye key over the volume's ground (world/volume.py); the frames between keys stay
        # inside a convex volume, and make_case checks every sampled frame anyway.
        from ..world.volume import clamp_xy
        eye = [[t, [*clamp_xy(volume, p[0], p[1]), p[2]]] for t, p in eye]
    if first_aim is not None:
        eye, target = _hold_start(eye, target, first_aim, rng)
    return {"eye": eye, "target": target, "up": [[0, [0, 0, 1]], [1, [0, 0, 1]]], "fov": fov}


def _hold_start(eye, target, first_aim, rng):
    """Start exactly on the GT pose, hold it briefly, then join the route (both tracks re-timed)."""
    hold = round(rng.uniform(0.06, 0.12), 3)
    blend = round(min(0.3, hold + 0.18), 3)

    def retime(track, first):
        rest = [[round(blend + (1 - blend) * t, 4), v] for t, v in track if t > 0]
        return [[0, first], [hold, first]] + rest
    return retime(eye, eye[0][1]), retime(target, first_aim)


class Feasibility:
    """Camera-only collision check against the shared world (no rendering)."""

    def __init__(self, scene):
        from ..world.renderer import Renderer
        self.world = scene.world
        frames = max(2, int(scene.proxy.get("frames", 192)))
        # Thin surfaces can intersect a frame at either production or preview sampling times.
        self.fractions = sorted({i / (n - 1) for n in {17, frames, min(frames, 96)} for i in range(n)})
        self.renderer = Renderer(scene.world, (), (64, 48), near_clip=scene.proxy.get("near_clip", 0.025),
                                 far_clip=scene.proxy.get("far_clip", 40.0),
                                 probe_radius=scene.proxy.get("camera_probe_radius", 0.06))

    def ok(self, case):
        base = {k: v for k, v in case.items() if k not in ("additions", "objects", "entity_tracks", "articulations")}
        for fraction in self.fractions:
            if self.renderer.collisions(state_at(self.world, base, fraction)):
                return False
        return True

    def close(self):
        self.renderer.close()


# ------------------------------------------------------------------ cases

def _members_center(world, names):
    members = [e for e in world["entities"] if e["id"] in names]
    points = np.concatenate([rotate(e.get("quaternion", [0, 0, 0, 1]), e["vertices"]) + e["position"] for e in members])
    return ((points.min(0) + points.max(0)) / 2).tolist()


def _joint_tracks(world, rng, count):
    names = sorted(world.get("joints", {}))
    chosen = rng.sample(names, min(count, len(names)))
    tracks, events, focus = {}, [], []
    slots = [(0.15, 0.45), (0.5, 0.8)] if len(chosen) > 1 else [(rng.uniform(.15, .35), rng.uniform(.5, .7))]
    for name, (start, end) in zip(chosen, slots):
        joint = world["joints"][name]
        lo, hi = joint["limits"]
        value = (lo if abs(lo) > abs(hi) else hi) * (1.0 if joint.get("kind") == "material" else rng.uniform(.55, .9))
        tracks[name] = [[0, 0], [round(start, 3), 0], [round(end, 3), round(value, 4)], [1, round(value, 4)]]
        events.append({"at": round(start, 3), "event": f"{name} -> {value:.3g}"})
        focus.append(_members_center(world, joint["members"]))
    return tracks, events, np.mean(focus, axis=0).tolist()


def make_case(scene, case_id, kind, rng, *, split, pattern=None, speed=None, feasibility=None, attempts=40,
              start="site"):
    """One feasible case of the requested kind; deterministic for a given rng state.

    `start`: "gt" puts frame 0 exactly at the GT photograph's camera (the GT is the case's first
    frame; `case["start"]` records it), "site" starts at a random camera site.
    """
    require(kind in available_kinds(scene), f"Scene {scene.id} cannot design {kind} cases")
    require(start in STARTS, f"Unknown case start {start!r}")
    for _ in range(attempts):
        p = pattern or rng.choice(PATTERNS)
        s = speed or rng.choice(tuple(SPEEDS))
        case = {"schema": "worldharness-case-v1", "case_id": case_id, "kind": kind, "split": split,
                "scene_id": scene.id, "subject": None, "pattern": p, "speed": s, "start": start,
                "joints": {}, "objects": {}, "additions": [], "action_events": [],
                "constraints": list(scene.spec.get("rules", []))}
        focus = None
        if kind == "joint":
            case["joints"], case["action_events"], focus = _joint_tracks(scene.world, rng, rng.choice((1, 2)))
        case["camera"] = camera_route(scene, rng, p, s, focus, start=start)
        if kind == "subject":
            sub = rng.choice(subject_kinds(scene))
            built = _subject(scene, sub, rng)
            case.update(subject=sub, additions=built["additions"], objects=built.get("objects", {}),
                        subject_metadata=built.get("metadata", {}))
            if start == "gt":
                # Frame 0 stays the GT view; the camera turns to the subject after the hold.
                held = case["camera"]["target"][:2]
                case["camera"]["target"] = held + [[round(min(0.45, held[1][0] + 0.25), 3), built["focus"][0]],
                                                   [1, built["focus"][1]]]
            else:
                case["camera"]["target"] = [[0, built["focus"][0]], [1, built["focus"][1]]]
            case["constraints"].append("Introduced subjects keep realistic structure, count, support and relative scale.")
        if kind == "environment":
            from .construction import choose
            rules = scene.construction
            group = rng.choice(sorted(rules["variable_groups"]))
            spec = rules["variable_groups"][group]
            option = rng.choice([o for o in spec["options"] if o != spec.get("default")])
            case = choose(scene.world, rules, case, {group: option})
            case["environment_choice"] = {group: option}
        if start == "gt":
            case["constraints"].append("The first frame is the GT photograph's view; the scene starts exactly as "
                                       "photographed.")
        case["description"] = describe(case)
        volume = scene.spec.get("camera_volume")
        if volume:
            # The world was built complete for this volume only (world/volume.py): stay inside it.
            from ..world.volume import case_violations
            gt = gt_pose(scene)
            if case_violations(volume, scene.world, case, gt["fov"] if gt else scene.proxy.get("fov", 62)):
                continue
        if feasibility is None or feasibility.ok(case):
            case["fingerprint"] = fingerprint(scene.world, case)
            return case
    raise AssertionError(f"No feasible {kind}/{pattern} camera route after {attempts} draws for {case_id}")


def describe(case):
    parts = [f"{case['speed']} {case['pattern'].replace('_', ' ')} camera route"]
    if case.get("start") == "gt":
        parts[0] += " starting from the GT photograph's view"
    if case["joints"]:
        parts.append("joint events: " + ", ".join(case["joints"]))
    if case.get("subject"):
        parts.append(f"introduced {case['subject']}")
    if case.get("environment_choice"):
        parts.append("construction " + ", ".join(f"{g}={o}" for g, o in case["environment_choice"].items()))
    return "; ".join(parts) + "."


# ----------------------------------------------------------------- plans

def composition(scene, total, mix):
    """Requested vs allocated counts; kinds the scene cannot design yet are reported, not hidden."""
    mix = mix or DEFAULT_MIX
    require(set(mix) <= set(KINDS), f"Unknown case kinds in mix: {sorted(set(mix) - set(KINDS))}")
    kinds = available_kinds(scene)
    requested = allocate(total, mix) if total else {}
    allocated = allocate(total, {k: v for k, v in mix.items() if k in kinds}) if total else {}
    return {"requested": requested, "allocated": allocated,
            "unavailable": {k: n for k, n in requested.items() if k not in kinds and n}}


def _kind_plan(scene, total, mix):
    counts = dict(composition(scene, total, mix)["allocated"])
    order = []
    while any(counts.values()):
        for k in KINDS:
            if counts.get(k):
                order.append(k)
                counts[k] -= 1
    return order


def start_plan(kinds, start_mix):
    """A start ("gt" / "site") per planned case: exact split-level counts (largest remainder), spread over
    the kinds in proportion to their size, and interleaved within each kind across its patterns and speeds."""
    weights = {k: v for k, v in (start_mix or {"site": 1}).items() if v > 0}
    require(weights, "A start mix needs a positive weight")
    require(set(weights) <= set(STARTS), f"Unknown case starts: {sorted(set(weights) - set(STARTS))}")
    by_kind = {}
    for i, kind in enumerate(kinds):
        by_kind.setdefault(kind, []).append(i)
    totals = allocate(len(kinds), weights) if kinds else {}
    per_kind = {kind: {} for kind in by_kind}
    for start in sorted(totals, key=lambda s: (-weights[s], s))[:-1]:
        share = {kind: len(ix) for kind, ix in by_kind.items()}
        room = {kind: len(ix) - sum(per_kind[kind].values()) for kind, ix in by_kind.items()}
        counts = allocate(totals[start], {k: v for k, v in share.items() if room[k] > 0}) if totals[start] else {}
        for kind, n in counts.items():
            per_kind[kind][start] = min(n, room[kind])
    last = sorted(totals, key=lambda s: (-weights[s], s))[-1] if totals else None
    starts = [None] * len(kinds)
    for kind, indices in by_kind.items():
        counts = dict(per_kind[kind])
        counts[last] = len(indices) - sum(counts.values())
        sequence, left = [], dict(counts)
        order = sorted(counts, key=lambda s: (-counts[s], s))
        while len(sequence) < len(indices):
            for s in order:
                if left[s] and len(sequence) < len(indices):
                    sequence.append(s)
                    left[s] -= 1
        for i, s in zip(indices, sequence):
            starts[i] = s
    return starts


def design(scene, *, train, test=20, seed=42, mix=None, prefix=None, existing=(), pilot=None,
           preview=5, check_feasibility=True, start_mix=None, previous_train=()):
    """Design cases while excluding inherited evaluation routes from both splits.

    `previous_train` participates in novelty checks. `start_mix` weights GT and
    site starts. Scenes without a calibrated GT camera default to site starts.
    """
    require(train >= 1 and test >= 0, "Need at least one training case")
    prefix = prefix or default_prefix(scene)
    if start_mix is None:
        start_mix = DEFAULT_START_MIX["round1"] if gt_pose(scene) else {"site": 100}
    require(not start_mix.get("gt") or gt_pose(scene), f"Scene {scene.id} has no GT camera for GT starts")
    feasibility = Feasibility(scene) if check_feasibility else None
    cases = []
    seen = {c["fingerprint"]: c for c in (*existing, *previous_train) if c.get("fingerprint")}
    try:
        # Reserve evaluation routes before a large training split consumes the available views.
        from ..proxy.testsets import overlapping
        holdouts = list(existing)
        for split, total, letter in (("test", test, "E"), ("train", train, "T")):
            kinds = _kind_plan(scene, total, mix) if total else []
            starts = start_plan(kinds, start_mix)
            for index, kind in enumerate(kinds):
                rng = random.Random(f"{seed}:{split}:{index}")
                case_id = f"{prefix}{letter}{index + 1:03d}"
                for draw in range(min(200, max(50, train))):
                    case = make_case(scene, case_id, kind, rng, split=split,
                                     pattern=PATTERNS[(index + draw) % len(PATTERNS)] if draw < len(PATTERNS) else None,
                                     speed=tuple(SPEEDS)[index % len(SPEEDS)] if draw == 0 else None,
                                     feasibility=feasibility, start=starts[index])
                    if case["fingerprint"] in seen:
                        continue
                    if any(overlapping(case, other) for other in holdouts):
                        continue
                    if not any(near_duplicate(case, other) for other in seen.values()):
                        break
                else:
                    raise AssertionError(f"Could not design a novel {kind} case for {case_id}")
                cases.append(case)
                if split == "test":
                    holdouts.append(case)
                seen[case["fingerprint"]] = case
    finally:
        if feasibility:
            feasibility.close()
    cases.sort(key=lambda c: c["split"] == "test")
    splits = {s: [c["case_id"] for c in cases if c["split"] == s] for s in ("train", "test")}
    plan = {"schema": PLAN_SCHEMA, "scene_id": scene.id, "seed": seed,
            "design": {"train": train, "test": test, "mix": mix or DEFAULT_MIX, "prefix": prefix,
                       "start_mix": start_mix},
            "composition": {s: composition(scene, n, mix) for s, n in (("train", train), ("test", test)) if n},
            "cases": cases, "splits": splits,
            "preview_cases": preview_cases(cases, preview),
            "pilot_cases": {s: pilot_cases([c for c in cases if c["split"] == s], pilot) for s in splits if splits[s]}}
    plan["diversity"] = diversity(cases)
    check_disjoint([c for c in cases if c["split"] == "train"] + list(existing),
                   [c for c in cases if c["split"] == "test"])
    return plan


def default_prefix(scene):
    import re
    return re.sub(r"[^A-Z0-9]", "", scene.id.upper())[:4] or "CASE"


def preview_cases(cases, count=5):
    """Dynamic preview: one training case per kind/pattern, round robin, up to `count`."""
    chosen, keys = [], set()
    pool = [c for c in cases if c["split"] == "train"]
    for c in pool:
        key = (c["kind"], c["pattern"])
        if key not in keys and c["kind"] not in {x["kind"] for x in chosen}:
            chosen.append(c)
            keys.add(key)
    for c in pool:
        if len(chosen) >= count:
            break
        if c not in chosen and (c["kind"], c["pattern"]) not in keys:
            chosen.append(c)
            keys.add((c["kind"], c["pattern"]))
    for c in pool:
        if len(chosen) >= count:
            break
        if c not in chosen:
            chosen.append(c)
    return [c["case_id"] for c in chosen[:count]]


def pilot_cases(cases, count=None):
    """5-10 cases covering every kind present (the whole split when it is that small)."""
    if len(cases) <= 10:
        return [c["case_id"] for c in cases] if count is None or count >= len(cases) else \
            [c["case_id"] for c in cases[:max(5, count)]]
    count = count or min(10, max(5, len({c["kind"] for c in cases}) * 2))
    chosen = []
    by_kind = {}
    for c in cases:
        by_kind.setdefault(c["kind"], []).append(c)
    while len(chosen) < count:
        for kind in KINDS:
            if by_kind.get(kind) and len(chosen) < count:
                chosen.append(by_kind[kind].pop(0))
    return [c["case_id"] for c in chosen]


def diversity(cases):
    def count(sub, key):
        values = {}
        for c in sub:
            values[key(c)] = values.get(key(c), 0) + 1
        return dict(sorted(values.items(), key=lambda kv: str(kv[0])))
    return {s: {"cases": len(sub), "kinds": count(sub, lambda c: c["kind"]),
                "starts": count(sub, lambda c: c.get("start", "site")),
                "patterns": count(sub, lambda c: c["pattern"]), "speeds": count(sub, lambda c: c["speed"]),
                "joints": sorted({j for c in sub for j in c["joints"]}),
                "subjects": sorted({c["subject"] for c in sub if c.get("subject")}),
                "constructions": sorted({f"{g}={o}" for c in sub for g, o in (c.get("environment_choice") or {}).items()})}
            for s in ("train", "test") for sub in [[c for c in cases if c["split"] == s]] if sub}


def check_disjoint(train_cases, test_cases):
    """Raise if any test case shares an id or fingerprint with, or nearly copies, a training case."""
    ids = {c["case_id"] for c in train_cases}
    prints = {c.get("fingerprint") for c in train_cases}
    for case in test_cases:
        require(case["case_id"] not in ids, f"Test case id {case['case_id']} is also a training case")
        require(case.get("fingerprint") not in prints, f"Test case {case['case_id']} repeats a training motion")
        for other in train_cases:
            require(not near_duplicate(case, other),
                    f"Test case {case['case_id']} nearly copies training case {other['case_id']}")
    return True


def subset(plan, split, *, pilot=None):
    """Extract one split for a video run."""
    cases = [deepcopy(c) for c in plan["cases"] if c["split"] == split]
    return {"schema": PLAN_SCHEMA, "scene_id": plan["scene_id"], "cases": cases,
            "pilot_cases": pilot or plan["pilot_cases"][split]}
