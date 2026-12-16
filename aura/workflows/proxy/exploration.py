"""Compile scene-owned movement and verify planned observation stages against sampled trajectories."""
from __future__ import annotations

import math

import numpy as np

from ...core import require
from ...world.geometry import axisquat, multiply, rotate


def distance_to_path(point, path):
    p = np.asarray(point, float)
    best = math.inf
    for aa, bb in zip(path, path[1:]):
        a, b = np.asarray(aa), np.asarray(bb)
        d = b - a
        u = float(np.clip(np.dot(p - a, d) / max(np.dot(d, d), 1e-12), 0, 1))
        best = min(best, float(np.linalg.norm(p - a - u * d)))
    return best


def connection_for(scene, person):
    cid = person.get("connection")
    if not cid:
        require(not any("z" in k for k in person["path"]), "Absolute root elevation needs a declared connection")
        return None
    connection = next((c for c in (scene.exploration or {}).get("connections", []) if c["id"] == cid), None)
    require(connection is not None, f"Unknown movement connection {cid!r}")
    require(all("z" in k for k in person["path"]), "Connection paths require absolute z on every key")
    outside = [{'time_s': k['t'], 'position': [*k['at'], k['z']], 'distance_m': round(distance, 4)}
               for k in person['path']
               if (distance := distance_to_path([*k['at'], k['z']], connection['path'])) > .35]
    require(not outside, f"Path leaves declared connection {cid}; maximum distance 0.35m; offending keys: {outside[:4]}")
    return connection


def climb_lean(roots, fps, connection=None):
    """Lean along an inclined ascent, then smoothly stand upright on level support."""
    velocity = np.gradient(np.asarray(roots, float), axis=0) * fps
    horizontal = np.linalg.norm(velocity[:, :2], axis=1)
    vertical = np.abs(velocity[:, 2])
    magnitude = np.linalg.norm(velocity, axis=1)
    fraction = vertical / np.maximum(magnitude, 1e-9)
    weight = np.clip((fraction - .2) / .45, 0, 1)
    weight = weight * weight * (3 - 2 * weight)
    angles = np.minimum(55, np.degrees(np.arctan2(horizontal, vertical))) * weight
    if connection and "body_lean_degrees" in connection:
        path = np.asarray(connection["path"], float)
        a, delta = path[:-1], np.diff(path, axis=0)
        hints = np.asarray(connection["body_lean_degrees"], float)
        angles = []
        for root in roots:
            u = np.clip(((np.asarray(root) - a) * delta).sum(1) / np.maximum((delta * delta).sum(1), 1e-12), 0, 1)
            nearest = np.argmin(((a + u[:, None] * delta - root) ** 2).sum(1))
            angles.append(float(hints[nearest] * (1 - u[nearest]) + hints[nearest + 1] * u[nearest]))
    radius = max(1, round(fps * .15))
    return np.convolve(np.pad(angles, (radius, radius), mode="edge"),
                       np.ones(2 * radius + 1) / (2 * radius + 1), mode="valid")


def scene_motion(compiler, case, planned, centres):
    targets = {r["id"]: r for r in (compiler.scene.exploration or {}).get("motion_targets", [])}
    managed = {e for a in (getattr(compiler.scene, 'npcs', None) or {}).get('actors', []) for e in a['entities']}
    require(not any(managed.intersection(targets.get(m['target'], {}).get('entities', [])) for m in planned.get('scene_motion', [])),
            'Persistent NPCs use npc_start and behavior goals, not competing scene_motion')
    targets = {name: target for name,target in targets.items() if not managed.intersection(target['entities'])}
    for name, target in targets.items():
        points = np.concatenate([rotate(compiler.entities[eid].get("quaternion", [0, 0, 0, 1]),
                                        compiler.entities[eid]["vertices"]) + compiler.entities[eid]["position"]
                                 for eid in target["entities"]])
        centre = (points.min(0) + points.max(0)) / 2
        centres[name] = [centre.tolist() for _ in range(compiler.frames)]
    explicit = planned.get("scene_motion", [])
    explicit_ids = {m["target"] for m in explicit}
    ambient = []
    if compiler.ambient_scene_motion:
        for i, target in enumerate(targets.values()):
            if target.get("kind") == "animal" and target["id"] not in explicit_ids:
                angle = math.radians((i * 137.5 + compiler.seed * 23) % 360)
                distance = min(.45, target.get("max_displacement", 1) * .8)
                ambient.append({"target": target["id"], "offset": [distance * math.cos(angle), distance * math.sin(angle), 0],
                                "turn_deg": 12 if i % 2 else -12})
    seen = set()
    for move in ambient + explicit:
        name = move["target"]
        require(name in targets and name not in seen, f"Unknown or duplicate motion target {name}")
        seen.add(name)
        target = targets[name]
        offset = np.asarray(move["offset"], float)
        require(np.isfinite(offset).all() and np.linalg.norm(offset) <= target.get("max_displacement", 1),
                f"{name} exceeds its allowed displacement")
        require(abs(move["turn_deg"]) <= 60 and abs(offset[2]) <= .05, "Scene motion must stay gently grounded")
        require(np.linalg.norm(offset) > .03 or abs(move["turn_deg"]) > 2, "Scene motion must visibly move")
        pivot = np.asarray(target["pivot"], float)
        base = compiler.support.ground(*pivot[:2], near=pivot[2])
        require(base is not None, f"No support under {name}")
        shifts, rotations = [], []
        for i in range(compiler.frames):
            u = i / (compiler.frames - 1)
            u = u * u * (3 - 2 * u)
            shift = offset * u
            floor = compiler.support.ground(*(pivot[:2] + shift[:2]), near=base)
            require(floor is not None and abs(floor - base) < .4, f"{name} moves off supported ground")
            shift[2] += floor - base
            shifts.append(shift)
            rotations.append(axisquat([0, 0, 1], move["turn_deg"] * u))
        for eid in target["entities"]:
            require(eid not in case["entity_tracks"], f"Two motions write {eid}")
            entity = compiler.entities[eid]
            q0 = entity.get("quaternion", [0, 0, 0, 1])
            relative = np.asarray(entity["position"]) - pivot
            poses = [{"position": (pivot + shift + rotate(q, [relative])[0]).tolist(),
                      "quaternion": multiply(q, q0), "exists": True}
                     for shift, q in zip(shifts, rotations)]
            case["entity_tracks"][eid] = {"times": [i / (compiler.frames - 1) for i in range(compiler.frames)],
                                           "poses": poses}
        centre = np.asarray(centres[name][0])
        centres[name] = [(pivot + shift + rotate(q, [centre - pivot])[0]).tolist() for shift, q in zip(shifts, rotations)]
        case.setdefault("scene_subjects", {})[name] = {
            "kind": target.get("kind", "assembly"), "origin": "scene", "entities": list(target["entities"]),
            "motion_source": "explicit" if name in explicit_ids else "ambient", "initial_position": pivot.tolist(),
            "displacement_m": float(np.linalg.norm(shifts[-1] - shifts[0])),
            "frames": [{"position": (pivot + shift).tolist(), "quaternion": list(q),
                        "activity": "moving" if np.linalg.norm(offset) > .03 else "turning"}
                       for shift, q in zip(shifts, rotations)]}
    case["scene_motion_targets"] = sorted(seen)


def check_observations(compiler, planned, case, centres):
    stages = planned.get("exploration")
    if not stages:
        return []
    asset = compiler.scene.exploration or {}
    free = stages.get('mode') == 'free'
    require(not free or not stages.get('route'), 'Free exploration cannot also bind a route')
    route = (None if free else next((r for r in asset.get("routes", []) if r["id"] == stages.get("route")), None))
    require(free or route is not None, "Unknown exploration route")
    regions = {r["id"]: r for r in asset["regions"]}
    issues = []
    if route:
        missing = set(route['regions']) - {s['region'] for s in stages['stages']}
        if missing:
            issues.append(f'Stages omit assigned route regions: {sorted(missing)}')
    eyes = np.asarray([e for _, e in case["camera"]["eye"]])
    looks = np.asarray([e for _, e in case["camera"]["target"]])
    people = [centres[p["subject"]] for p in planned.get("people", []) if p["subject"] in centres]
    authored = [s['id'] for s in planned.get('subjects', []) if s['kind'] == 'person'
                and s['id'] in planned.get('authored_motion', {}).get('subjects', [])]
    people.extend(centres[sid] for sid in authored)
    for stage in stages["stages"]:
        require(stage["region"] in (route['regions'] if route else regions), "Unknown or incompatible stage region")
        a = max(0, round(stage["start"] * compiler.fps))
        b = min(compiler.frames, round(stage["end"] * compiler.fps) + 1)
        if a >= b:
            issues.append(f"exploration stage {stage['region']} has no compiled samples at {stage['start']:g}–{stage['end']:g}s")
            continue
        region = regions[stage["region"]]
        anchor = np.asarray(region["anchor"])
        candidates = [(p, .5 * compiler.scene.spec.get('person_height', 1.7)) for p in people]
        if free or not people:
            camera_height = (tuple(getattr(compiler, 'volume', {}).get('eye_above_ground',
                              [compiler.gt_height, compiler.gt_height]))
                             if planned['viewpoint'] == 'first_person' else compiler.gt_height)
            candidates.append((eyes, camera_height))
        # External observation can stand away from the destination, but must actually look into it.
        reached = False
        closest = []
        for p, expected_height in candidates:
            sampled = np.asarray(p)[a:b]
            distances = np.linalg.norm(sampled[:, :2] - anchor[:2], axis=1)
            elevation = sampled[:, 2] - anchor[2]
            if isinstance(expected_height, tuple):
                heights = np.maximum(np.maximum(expected_height[0]-elevation, elevation-expected_height[1]), 0)
            else:
                heights = np.abs(elevation - expected_height)
            horizontal = distances <= region.get("radius", 1)
            vertical = heights <= .9
            reached |= bool(np.any(horizontal & vertical))
            near = int(distances.argmin())
            closest.append((float(distances[near]), a + near, sampled[near], float(heights[near])))
        direction = looks[a:b] - eyes[a:b]
        to_region = anchor + [0, 0, .7] - eyes[a:b]
        cos = (direction * to_region).sum(1) / np.maximum(np.linalg.norm(direction, axis=1) * np.linalg.norm(to_region, axis=1), 1e-9)
        track = case['camera'].get('fov_track')
        fovs = np.asarray([f for _,f in track])[a:b] if track else compiler.gt['fov']
        visible_direction = bool(np.any(cos >= np.cos(np.radians(fovs * .45))))
        if not reached and not ((free or planned["viewpoint"] == "external") and visible_direction):
            distance, frame, point, height_error = min(closest, key=lambda r: r[0])
            look_gap = np.degrees(np.arccos(np.clip(cos, -1, 1))) - fovs * .45
            issues.append(f"exploration stage {stage['region']} neither reaches nor observes its destination "
                          f"at {stage['start']:g}–{stage['end']:g}s; anchor={anchor.tolist()}, "
                          f"radius={region.get('radius', 1):g}m; nearest frame={frame}, time={frame/compiler.fps:.3f}s, "
                          f"position={np.round(point, 4).tolist()}, horizontal gap={max(0, distance-region.get('radius', 1)):.3f}m, "
                          f"height error={height_error:.3f}m (allowed 0.9m); "
                          f"minimum look gap={float(look_gap.min()):.2f}deg, "
                          f"observation allowed={free or planned['viewpoint']=='external'}")
    if route and route.get("connections") and planned["content"] == "human_environment":
        connections = {c["id"]: c for c in asset["connections"]}
        from ...proxy.authored import anchor

        def traverses(cid, start, end):
            connection = connections[cid]
            ca, cb = connection["path"][0], connection["path"][-1]
            forward = math.dist(start, ca) <= .6 and math.dist(end, cb) <= .6
            reverse = connection.get("bidirectional", True) and math.dist(start, cb) <= .6 and math.dist(end, ca) <= .6
            return (forward or reverse) and math.dist(start, end) > .5

        paths = []
        for person in planned.get("people", []):
            if person.get("connection") in route["connections"]:
                a, b = person["path"][0], person["path"][-1]
                paths.append((person["connection"], [*a["at"], a.get("z", 0)], [*b["at"], b.get("z", 0)]))
        for sid in authored:
            start, end = anchor(case, sid, 0), anchor(case, sid, -1)
            paths.extend((cid, start, end) for cid in route["connections"])
        if not any(traverses(*path) for path in paths):
            issues.append("exploration action must reach both endpoints of an assigned connection; use a shorter declared fragment if needed")
    return issues
