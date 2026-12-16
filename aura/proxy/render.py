"""Render each case to `cases/<case>/proxy.mp4` and check the geometry and motion.

Save camera and subject traces, derived controls, evidence frames and
`proxy-check.json`. Scenes with semantic annotations can also export visibility,
metric depth and class IDs. GT starts include a first-frame image.
"""
from __future__ import annotations

import math
import shutil
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from ..core import HarnessError, artifact, digest, read, require, sha256_file, write, write_new
from ..world.geometry import rotate, state_at, validate_world, inherit_export_annotations
from ..world.renderer import Renderer
from . import conditions, threejs
from .controls import annotate
from .media import VideoWriter, contact_sheet
from .probe import Probe, first_person_self_entities

# At this downward angle or steeper, the lower frame edge should show ground.
WORLD_DOWN_DEG = 5.0

# Relative tolerances for measured subject height and its ratio to nearby structures.
SUBJECT_HEIGHT_TOLERANCE = 0.20
SUBJECT_RATIO_TOLERANCE = 0.35
NEIGHBOUR_REACH = 3.0            # a neighbour is a structure within this many subject heights
NEIGHBOURS_REPORTED = 3
# Contacts near the lowest point of a subject count as support.
SUBJECT_CONTACT_TOLERANCE = 0.02
# Bounding boxes slightly overestimate the extent of rounded parts.
SUBJECT_PENETRATION_TOLERANCE = 0.05


def render_signature():
    """Prevent reuse across renderer/checker changes within the same frozen batch."""
    base = Path(__file__).resolve().parents[1]
    files = sorted(p for name in ('proxy', 'world') for p in (base/name).rglob('*')
                   if p.is_file() and p.suffix in ('.py', '.js', '.html'))
    return digest({str(p.relative_to(base)):sha256_file(p) for p in files})


def _view_state(state, hidden):
    """Hide the camera owner's head in visual passes only; retain original physical state."""
    if not hidden:
        return state
    return {**state, 'objects':{**state['objects'], **{
        name:{**state['objects'][name], 'exists':False} for name in hidden}}}


def evidence_frames(count):
    return sorted({0, count // 4, count // 2, 3 * count // 4, count - 1})


def _subject_checks(case, world, scene_checks, frames=1):
    """Check subject membership, declared height limits and per-frame grounding rules."""
    issues, scales = [], []
    groups = _subject_groups(case.get("additions", []))
    floor = world.get("floor_z", 0.0)
    meta = case.get("subject_metadata") or {}
    motion_groups = {row["group"]: row for row in case.get("motion_subjects", [])}
    root = meta.get("root") or (f"introduced-{case['subject']}" if case.get("subject") else None)
    for group, entities in groups.items():
        if any(e.get("role") == "environment_fixture" for e in entities):
            # Scene fixtures can also be supplied as additions.
            continue
        if root and group != root and group not in motion_groups:
            issues.append(f"Additions carry a group {group} that is not the case's subject {root}")
            continue
        # Hidden posture variants do not contribute to initial stature.
        active = [e for e in entities if (case.get('entity_tracks', {}).get(e['id'], {}).get('poses') or [e])[0].get('exists', True)]
        if not active:
            continue
        points = []
        for e in active:
            pose=(case.get('entity_tracks',{}).get(e['id'],{}).get('poses') or [e])[0]
            vertices=np.asarray(e['vertices'])*np.asarray(pose.get('scale',1.))
            points.append(rotate(pose.get('quaternion',e['quaternion']),vertices)
                          + np.asarray(pose.get('position',e['position'])))
        points = np.concatenate(points)
        lo, hi = points.min(0), points.max(0)
        height = hi[2] - lo[2]
        declaration = motion_groups.get(group, {})
        height_axis = declaration.get("height_axis")
        if height_axis is not None:
            axis = np.asarray(height_axis, dtype=float)
            require(axis.shape == (3,) and np.isfinite(axis).all() and np.linalg.norm(axis) > 1e-8,
                    "Invalid subject height axis")
            height = float(np.ptp(points @ (axis / np.linalg.norm(axis))))
        rule = ((scene_checks.get("subjects", {}).get(case.get("subject") or "") or {})
                if not declaration else {})
        scales.append({"group": group, "bounds": [lo.tolist(), hi.tolist()], "extent": (hi - lo).tolist(),
                       "height": round(float(height), 4), "fixture": False,
                       **({"height_axis": list(height_axis), "height_measure": "body_axis_extent"} if height_axis is not None else {}),
                       "declared": bool(rule) or bool(meta.get("height_reference"))})
        if "height_range" in rule and not rule["height_range"][0] <= height <= rule["height_range"][1]:
            issues.append(f"Subject height {height:.2f} outside {rule['height_range']}")
        else:
            reference = declaration.get("height_reference") if declaration else meta.get("height_reference")
            if reference and not 1 - SUBJECT_HEIGHT_TOLERANCE <= height / reference <= 1 + SUBJECT_HEIGHT_TOLERANCE:
                issues.append(f"Subject {group} is {height:.2f} tall against the {float(reference):.2f} the case "
                              f"measured for it ({height / float(reference):.2f}x, tolerance "
                              f"{SUBJECT_HEIGHT_TOLERANCE:.0%})")
        if rule.get("feet_on_floor"):
            supported, first, worst = True, None, None
            if abs(lo[2] - floor) > 0.025:
                supported = False
            else:
                for i in range(frames):
                    state = state_at(world, case, i / (frames - 1) if frames > 1 else 0.0)
                    poses = [state["objects"][e["id"]] for e in entities if e["id"] in state["objects"]]
                    if not poses:
                        break
                    lowest = min(float((rotate(p["quaternion"], e["vertices"]) + p["position"])[:, 2].min())
                                 for p, e in zip(poses, entities))
                    if abs(lowest - floor) > 0.025:
                        supported, first, worst = False, i, lowest
                        break
            for row in scales:
                if row["group"] == group:
                    row["supported"] = supported
            if not supported:
                if first is None:
                    issues.append("Subject is not supported by the floor")
                else:
                    issues.append(f"Subject leaves the floor in frame {first} "
                                  f"(lowest point {worst:.3f} against floor {floor:.3f})")
    return issues, scales


def _exempt_contacts(case):
    """{subject group: [entity ids it may touch]}: declared free surfaces (`fluid_interactions`) and
    whatever holds a carried subject (`held_contacts`: the holder's hand and body)."""
    out = {k: list(v) for k, v in (case.get("fluid_interactions") or {}).items()}
    for group, names in (case.get("held_contacts") or {}).items():
        out.setdefault(group, []).extend(names)
    return out


def _subject_groups(additions):
    """{group: [entity]} for the case's introduced subjects (environment fixtures are world geometry)."""
    groups = {}
    for e in additions:
        if e.get("role") != "environment_fixture":
            groups.setdefault(e.get("parent") or e["id"], []).append(e)
    return groups


def _case_subject_groups(world, case):
    groups={}
    for e in case.get('additions',[]):
        if e.get('role')!='environment_fixture':
            groups.setdefault(e.get('collision_group') or e.get('parent') or e['id'],[]).append(e)
    entities={e['id']:e for e in world['entities']+case.get('additions',[])}
    for name,row in case.get('scene_subjects',{}).items():
        if row.get('motion_source') in ('persistent_npc','interaction'):
            require(name not in groups,'Native NPC identity conflicts with an introduced subject')
            groups[name]=[entities[eid] for eid in row['entities']]
    return groups


def _support_bands(groups, state):
    """Return the highest Z contact counted as support for each subject group."""
    bands = {}
    for group, entities in groups.items():
        lowest = min(float((rotate(state["objects"][e["id"]]["quaternion"], e["vertices"])
                            + state["objects"][e["id"]]["position"])[:, 2].min())
                     for e in entities if e["id"] in state["objects"])
        bands[group] = lowest + SUBJECT_CONTACT_TOLERANCE
    return bands


def _subject_through_checks(hits, frame):
    """`hits` is `Probe.subjects`' answer for one frame; one issue per subject, naming the geometry."""
    issues = []
    for group, parts in sorted(hits.items()):
        names = sorted(parts, key=lambda name: -parts[name])
        issues.append(f"Subject {group} passes through geometry in frame {frame}: "
                      f"{', '.join(names[:4])}{', …' if len(names) > 4 else ''} "
                      f"(deepest {parts[names[0]]:.2f} m)")
    return issues


def geometry_preflight(world, case, proxy):
    """The render's exact all-frame collision tests, without starting a browser or encoding RGB.

    The caller must supply the page-exported world when using that backend. A successful report
    can be reused by render_case only for identical geometry, tracks and probe settings.
    """
    from ..contracts.content import FIELDS, read as read_content
    if any(key in case for key in FIELDS):
        read_content(case, world)
    groups = _case_subject_groups(world, case)
    ignored = first_person_self_entities(case)
    collisions, subjects = [], []
    with Probe(world, case.get('additions', []),
               probe_radius=proxy.get('camera_probe_radius', .06), subjects=groups,
               fluid_contacts=_exempt_contacts(case),collision_proxies=case.get('collision_proxies')) as probe:
        for i in range(proxy['frames']):
            state = state_at(world, case, i / (proxy['frames'] - 1))
            hits = [name for name in probe.camera(state) if name not in ignored]
            if hits:
                collisions.append({'frame': i, 'objects': hits})
            through = probe.subjects(state, support_band=_support_bands(groups, state),
                                     penetration=SUBJECT_PENETRATION_TOLERANCE) if groups else {}
            if through:
                subjects.append({'frame': i, 'subjects': through})
    issues = ['Camera intersects geometry'] if collisions else []
    first = {}
    for row in subjects:
        for group, parts in row['subjects'].items():
            first.setdefault(group, (row['frame'], parts))
    for group, (frame, parts) in sorted(first.items()):
        issues.extend(_subject_through_checks({group: parts}, frame))
    return {'schema': 'worldharness-geometry-preflight-v1',
            'input_digest': _geometry_digest(world, case, proxy),
            'frames_checked': proxy['frames'], 'issues': issues,
            'camera_collisions': collisions, 'subject_collisions': subjects}


def _geometry_digest(world, case, proxy):
    return digest({'world': world, 'case': case, 'frames': proxy['frames'],
                   'camera_probe_radius': proxy.get('camera_probe_radius', .06),
                   'support_tolerance': SUBJECT_CONTACT_TOLERANCE,
                   'penetration_tolerance': SUBJECT_PENETRATION_TOLERANCE})


def _subject_size_checks(case, scales, layout):
    """Compare subject height and nearby height ratios with the measured layout.

    A replacement subject of a different kind needs its own height reference.
    Only neighbours present in both the layout and the built world can be compared.
    The ratio tolerance allows for irregular structures measured by their full extent.
    """
    subject, issues = (layout or {}).get("subject") or {}, []
    if not subject or not scales:
        return issues
    kind = case.get("subject") or subject.get("kind")
    if kind and subject.get("kind") and kind != subject["kind"]:
        metadata = case.get("subject_metadata") or {}
        height = metadata.get("height_reference")
        if (metadata.get("root") not in {r["group"] for r in scales} or not isinstance(height, (int, float))
                or not np.isfinite(height) or height <= 0):
            issues.append(f"Case introduces {kind} but the measured subject is {subject['kind']}; "
                          "declare the new subject root and height_reference in subject_metadata")
            return issues
        subject = {**subject, "kind": kind, "height": float(height)}
    measured = subject.get("height")
    built = {row["group"]: row for row in scales}
    root = (case.get("subject_metadata") or {}).get("root") or (
        f"introduced-{case['subject']}" if case.get("subject") else None)
    for row in [r for r in scales if not r.get("fixture") and (root is None or r["group"] == root)]:
        if row["group"] in {r["group"] for r in case.get("motion_subjects", [])}:
            # The motion compiler checks the dimensions of these bodies.
            continue
        group = row["group"]
        height = max(row["extent"][2], 1e-6)
        if measured and not 1 - SUBJECT_HEIGHT_TOLERANCE <= height / measured <= 1 + SUBJECT_HEIGHT_TOLERANCE:
            issues.append(f"Subject {group} is {height:.2f} tall against the measured {measured:.2f} "
                          f"({height / measured:.2f}x, tolerance {SUBJECT_HEIGHT_TOLERANCE:.0%})")
        if not measured:
            continue
        centre = [(row["bounds"][0][0] + row["bounds"][1][0]) / 2,
                  (row["bounds"][0][1] + row["bounds"][1][1]) / 2]
        for name, size in _neighbours(layout, centre, measured * NEIGHBOUR_REACH)[:NEIGHBOURS_REPORTED]:
            if name not in built:
                continue
            other = max(built[name]["extent"][2], 1e-6)
            expected = measured / max(size, 1e-6)
            ratio = height / other
            if not (1 - SUBJECT_RATIO_TOLERANCE) * expected <= ratio <= (1 + SUBJECT_RATIO_TOLERANCE) * expected:
                issues.append(f"Subject {group} is {height:.2f} tall beside {name} at {other:.2f} "
                              f"({ratio:.2f}x; the trace measures the subject at {measured:.2f} and {name} "
                              f"at {size:.2f}, so the expected ratio is {expected:.2f}x, tolerance "
                              f"{SUBJECT_RATIO_TOLERANCE:.0%})")
    return issues


def _neighbours(layout, centre, reach):
    """[(name, height)] of the measured structures within `reach` of `centre` in plan, nearest first."""
    found = []
    for item, body in (layout.get("items") or {}).items():
        for instance in body.get("instances") or []:
            height = instance.get("height") or instance.get("depth")
            if not height:
                continue
            where = instance.get("center") or instance.get("base")
            if not where:
                continue
            distance = math.dist(centre, where[:2])
            if distance <= reach:
                found.append((distance, f"{item}/{instance.get('id', item)}", float(height)))
    return [(name, height) for _, name, height in sorted(found)]


def _inventory(semantics):
    """{item: {label, count, instances: {instance: [entity ids]}}} from a program-built scene's semantics."""
    out = {}
    counts = {i["id"]: i for i in semantics.get("inventory", [])}
    for item, instances in (semantics.get("instances") or {}).items():
        meta = counts.get(item, {"label": item, "count": len(instances)})
        out[item] = {"label": meta["label"], "count": meta["count"], "instances": instances}
    return out


def _inventory_checks(inventory, seen_instances, *, required_visible=None):
    """Check inventory counts and enforce visibility for explicitly required instances."""
    issues = []
    required_visible = required_visible or {}
    for item_id, item in inventory.items():
        bound = len(item["instances"])
        if item["count"] != bound:
            issues.append(f"Layout says {item['count']} {item['label']} but binds {bound} instances")
        missing = sorted(set(required_visible.get(item_id, [])) - seen_instances.get(item_id, set()))
        if missing:
            issues.append(f"{len(missing)} of {item['count']} {item['label']} never visible in any rendered "
                          f"frame ({', '.join(missing[:4])}{', …' if len(missing) > 4 else ''})")
    return issues


def _pitch_down_deg(camera, size):
    """How far below the horizon the frame's bottom-center pixel looks, in degrees.

    A degenerate camera (eye on the target, so no view direction) has no answer; that case
    returns None and the ground test is skipped rather than reporting a NaN, which is not JSON.
    """
    w, h = size
    forward = np.asarray(camera["target"], float) - np.asarray(camera["eye"], float)
    length = np.linalg.norm(forward)
    if length < 1e-12:
        return None
    forward = forward / length
    up = np.asarray(camera.get("up", [0, 0, 1]), float)
    right = np.cross(forward, up)
    right_length = np.linalg.norm(right)
    if right_length < 1e-12:
        return None
    right = right / right_length
    up = np.cross(right, forward)
    tan_half = math.tan(math.radians(camera["horizontal_fov"] / 2) * (h / w))
    at_bottom = forward - up * tan_half
    at_bottom = at_bottom / np.linalg.norm(at_bottom)
    return math.degrees(math.asin(float(np.clip(-at_bottom[2], -1.0, 1.0))))


def _block_pool(mask, block):
    """True where any pixel of the block is True, so a hole survives the pooling."""
    h, w = mask.shape
    hh, ww = h // block * block, w // block * block
    return mask[:hh, :ww].reshape(hh // block, block, ww // block, block).any(axis=(1, 3))


def _border_reachable(mask, limit=400):
    """The part of `mask` 4-connected to the frame border; None when it does not settle."""
    reach = np.zeros_like(mask)
    reach[0], reach[-1], reach[:, 0], reach[:, -1] = mask[0], mask[-1], mask[:, 0], mask[:, -1]
    for _ in range(limit):
        grown = reach.copy()
        grown[1:] |= reach[:-1]
        grown[:-1] |= reach[1:]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown &= mask
        if np.array_equal(grown, reach):
            return reach
        reach = grown
    return None


def open_ground_blocks(unfilled, camera, block):
    """Classify each empty pixel by its own ray before grouping it into a block."""
    holes = np.zeros_like(unfilled)
    forward = np.asarray(camera["target"], float) - np.asarray(camera["eye"], float)
    right = np.cross(forward, camera.get("up", [0, 0, 1]))
    length, right_norm = np.linalg.norm(forward), np.linalg.norm(right)
    if min(length, right_norm) > 1e-12 and unfilled.any():
        forward /= length
        right /= right_norm
        up = np.cross(right, forward)
        h, w = unfilled.shape
        y, x = np.nonzero(unfilled)
        scale = math.tan(math.radians(camera.get("horizontal_fov", camera.get("fov", 60))) / 2) / w
        u, v = (2 * x + 1 - w) * scale, (h - 2 * y - 1) * scale
        # The camera axes form an orthonormal basis, so only the ray's Z component is needed.
        z = forward[2] + u * right[2] + v * up[2]
        holes[y, x] = z < -math.sin(math.radians(WORLD_DOWN_DEG)) * np.sqrt(1 + u * u + v * v)
    return _block_pool(holes, block)


def _world_frame_checks(depth, camera, size, block):
    """Detect holes and missing ground from the OpenGL depth buffer.

    Only downward rays count toward holes, since upper openings can show sky.
    Unfilled pixels on a downward-facing lower edge indicate missing ground.
    """
    unfilled = depth >= 0.99999
    small = _block_pool(unfilled, block)
    reach = _border_reachable(small)
    enclosed_background = None if reach is None else float((small & ~reach).mean())
    enclosed = enclosed_background
    if enclosed_background:
        enclosed = float((open_ground_blocks(unfilled, camera, block) & ~reach).mean())
    lower = float(small[-2:, small.shape[1] // 4: 3 * small.shape[1] // 4].mean()) if small.shape[0] >= 2 else 0.0
    pitch = _pitch_down_deg(camera, size)
    return {"unfilled_fraction": round(float(small.mean()), 4),
            "enclosed_unfilled_fraction": None if enclosed is None else round(enclosed, 4),
            "enclosed_background_fraction": None if enclosed_background is None else round(enclosed_background, 4),
            "bottom_unfilled_fraction": round(lower, 4),
            "pitch_down_deg": None if pitch is None else round(pitch, 2)}


def _printed_precision(event):
    """Allow half a unit of the last printed decimal place plus floating-point roundoff."""
    text = str(event.get("event", "")).rpartition(" -> ")[2]
    if "." not in text:
        return 0.5
    return 0.5 * 10 ** -len(text.split(".", 1)[1]) * (1 + 1e-9)


def typed_event_checks(case, *, last_time_s):
    """Validate bound event identities and clocks before expensive frame production."""
    issues = []
    for index, event in enumerate(case.get('action_events') or []):
        if not event.get('kind'):
            continue
        valid = event["kind"] in ("contact", "impact", "rebound", "settle", "enter", "exit", "fracture", "float", "sway")
        if event['kind'] == 'sway':
            valid = any(r['id'] == event.get('subject') and r['type'] == 'anchored_sway'
                        and r['sources'] == event.get('sources')
                        for r in case.get('scene_event_records', []))
        subjects = {row["id"] for row in case.get("motion_subjects", [])}
        subjects |= {e['id'] for e in case.get('additions', [])
                     if e.get('motion_subject') in subjects and e.get('parent') in subjects
                     and e['id'] in case.get('entity_tracks', {})}
        if event['kind']=='release':
            valid = event.get('gravity')==[0,0,-9.81] and isinstance(event.get('frame'),int)
        if event['kind']=='interaction_phase':
            valid=any(r['definition']['id']==event.get('action') and r['definition']['actor']['id']==event.get('subject')
                      and any(p['state']==event.get('phase') and p['end']>r.get('source_offset_s',0) and max(0,p['start']-r.get('source_offset_s',0))==event.get('time') for p in r['definition']['phases'])
                      for r in case.get('interaction_records',[]))
        if event['kind']=='native_action':
            bindings=[r for r in case.get('npc_simulation',{}).get('action_overrides',[])
                      if r['actor']==event.get('subject') and r['id']==event.get('action')]
            valid=bool(bindings) and event.get('phase') in ('begin','takeoff','landing','travel','stop')
            if valid:subjects.add(event['subject'])
        camera_boundary = (event.get('subject') == '$camera' and event['kind'] in ('enter', 'exit')
                           and event.get('measurement') == 'sampled_camera_eye_geometry'
                           and isinstance(event.get('boundary'), str) and bool(event['boundary']))
        at = event.get("time")
        if not (valid and (event.get("subject") in subjects or camera_boundary) and isinstance(at, (int, float, np.integer, np.floating)) and not isinstance(at, (bool, np.bool_))
                and math.isfinite(at) and 0 <= at <= last_time_s + 1e-6):
            issues.append(f"Invalid typed motion event or subject/time binding: index={index}, "
                          f"kind={event.get('kind')!r}, subject={event.get('subject')!r}, time={at!r}s, "
                          f"allowed_time=[0,{last_time_s:g}]s, known_subject={event.get('subject') in subjects}")
    if len(issues) > 8:
        return issues[:8] + [f'{len(issues)-8} additional invalid typed motion events']
    return issues


def _joint_checks(case, world, trace):
    """Check track targets, joint limits, declared event values and actual joint motion."""
    issues, rows = typed_event_checks(case, last_time_s=trace[-1]["time"] if trace else 0), []
    declared = world.get("joints", {})
    tracks = case.get("joints") or {}
    for name in sorted(set(tracks) - set(declared)):
        issues.append(f"Case animates joint {name} but the world declares no such joint")
    observed = {}
    for entry in trace:
        for name, value in (entry.get("joints") or {}).items():
            observed.setdefault(name, []).append(float(value))
    for name, values in sorted(observed.items()):
        joint = declared.get(name)
        if joint is None:
            continue
        lo, hi = joint["limits"]
        for index, value in enumerate(values):
            if not lo - 1e-9 <= value <= hi + 1e-9:
                issues.append(f"Joint {name} is at {value:.4g} in frame {index}, outside its limits [{lo}, {hi}]")
                break
        members = list(joint["members"])
        span = max(values) - min(values)
        if span <= 1e-9 and len(tracks.get(name, [])) > 1:
            issues.append(f"Joint {name} is animated by the case but never moves "
                          f"({len(members)} declared part(s), encoded states constant at {values[0]:.4g})")
        rows.append({"joint": name, "kind": joint.get("kind", "revolute"), "limits": [lo, hi],
                     "members": len(members), "frames": len(values),
                     "min": round(min(values), 6), "max": round(max(values), 6), "moved": span > 1e-9})
    for event in case.get("action_events") or []:
        if event.get("kind"):
            continue
        name, _, value = str(event.get("event", "")).rpartition(" -> ")
        joint = declared.get(name)
        try:
            value = float(value)
        except ValueError:
            issues.append(f"Declared event {event.get('event')!r} does not state a joint value")
            continue
        if joint is None:
            issues.append(f"Declared event {event.get('event')!r} names a joint the world does not declare")
            continue
        lo, hi = joint["limits"]
        if not lo - 1e-9 <= value <= hi + 1e-9:
            issues.append(f"Declared event {event.get('event')!r} is outside {name}'s limits [{lo}, {hi}]")
        values = [float(v) for _, v in tracks.get(name, [])]
        # Compare at the precision of the event text.
        if values and not any(abs(v - value) <= max(1e-6, 1e-3 * abs(value), _printed_precision(event)) for v in values):
            issues.append(f"Joint {name} never reaches its declared event value {value:.4g} "
                          f"({event.get('event')!r})")
    entity_ids = {e["id"] for e in world["entities"]} | {e["id"] for e in case.get("additions", [])}
    groups = {e.get("parent") or e["id"] for e in list(world["entities"]) + list(case.get("additions", []))}
    for key, label in ((case.get("objects") or {}, "object track"), (case.get("entity_tracks") or {}, "entity track"),
                       (case.get("articulations") or {}, "articulation")):
        for name in sorted(set(key) - entity_ids - groups):
            issues.append(f"Case declares an {label} for {name}, which is neither an entity nor a group of the world")
    from .control_states import check as check_control_states
    issues += check_control_states(case,trace)
    return issues, rows


def gt_first_frame(gt_path, size, out):
    """The GT photograph as frame 0 of a GT-start case: center-cropped to the proxy's aspect ratio (equal
    horizontal field of view; the vertical crop is at most a few pixels) and resized to the proxy size."""
    with Image.open(gt_path) as photo:
        photo = photo.convert("RGB")
        w, h = photo.size
        target = size[0] / size[1]
        if abs(w / h - target) > 1e-6:
            crop_h = min(h, round(w / target))
            crop_w = min(w, round(h * target)) if crop_h == h else w
            left, top = (w - crop_w) // 2, (h - crop_h) // 2
            photo = photo.crop((left, top, left + crop_w, top + crop_h))
        photo.resize(tuple(size), Image.Resampling.LANCZOS).save(out)
    return out


def gt_start_error(case, world):
    """Distance of frame 0 from the GT camera: eye offset (m) and view-direction angle (deg)."""
    from ..world.geometry import interpolate
    cam = world.get("source_camera")
    if not cam:
        return None
    eye = np.asarray(interpolate(case["camera"]["eye"], 0), float)
    look = np.asarray(interpolate(case["camera"]["target"], 0), float) - eye
    want = np.asarray(cam["target"], float) - np.asarray(cam["eye"], float)
    angle = np.degrees(np.arccos(np.clip(np.dot(look, want) / np.linalg.norm(look) / np.linalg.norm(want), -1, 1)))
    return {"eye_m": round(float(np.linalg.norm(eye - cam["eye"])), 4), "direction_deg": round(float(angle), 4),
            "fov": case["camera"].get("fov"), "gt_fov": cam.get("horizontal_fov")}


def page_proxy(proxy: dict, scene_dir) -> dict:
    """Resolve a relative Three.js module path against its scene package."""
    three = dict((proxy or {}).get("threejs") or {})
    if not three:
        return proxy
    world = Path(three["world"])
    if not world.is_absolute() and scene_dir is not None:
        three["world"] = str((Path(scene_dir) / world).resolve())
    return {**proxy, "threejs": three}


def page_workdir(scene_dir, folder: Path) -> dict:
    """Stage scene scripts and JSON modules alongside the verified engine shell."""
    scene_dir = Path(scene_dir)
    workdir = Path(folder) / "page-shell"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    for source in threejs.module_files(scene_dir):
        shutil.copy2(source, workdir / source.name)
    shell = threejs.install(workdir)
    layout_path = scene_dir / "layout.json"
    layout = read(layout_path) if layout_path.is_file() else {}
    return {"workdir": workdir, "shell": shell, "layout": layout}


_PAGE_CACHE = {}
_PAGE_CACHE_FINALIZER = None


def close_page_cache():
    """Close only pages retained by this process's renderer cache."""
    owner = threading.get_ident()
    for key, (_, page) in list(_PAGE_CACHE.items()):
        if key[-1] == owner:
            page.close()
            _PAGE_CACHE.pop(key, None)


class _PageRenderer:
    """Render through Three.js and use PyBullet for collisions against the exported geometry."""

    def __init__(self, world, case, folder, proxy, *, scale=1):
        self._closed = False
        self.additions = list(case.get("additions", []))
        self.case = case
        self.hidden_self = first_person_self_entities(case)
        self.batch_readback = proxy.get('threejs', {}).get('batch_readback', False)
        self.fluid_contacts=_exempt_contacts(case)
        self.size = [v * scale for v in proxy["size"]]
        self.near, self.far = proxy.get("near_clip", 0.025), proxy.get("far_clip", 40.0)
        self.probe_radius = proxy.get("camera_probe_radius", 0.06)
        self.probe = None            # built on the page's export, once init() has run (world_payload)
        self._reuse_key = ((str(Path(proxy['threejs']['world']).resolve()), tuple(self.size), self.near, self.far,
                            proxy['threejs'].get('capture', 'canvas'),proxy['threejs'].get('reuse_passes',True),
                            proxy['threejs'].get('quality','standard'), threading.get_ident()) if proxy.get('reuse_browser') else None)
        cached = _PAGE_CACHE.pop(self._reuse_key, None) if self._reuse_key else None
        self.reused_page = cached is not None
        if cached:
            self.build, self.page = cached
            self.page.reset_runtime()
            self.entities = self.page.entities
            return
        # An idle cached page owns this thread's sync Playwright event loop.
        # Close it before starting a different page; other threads retain their own pages.
        close_page_cache()
        self.build = page_workdir(proxy["threejs"]["world"], folder)
        # Modules without a layout use their own defaults.
        self.page = threejs.Page(self.build["workdir"], width=self.size[0], height=self.size[1],
                                 near=self.near, far=self.far, capture=proxy['threejs'].get('capture', 'canvas'),
                                 reuse_passes=proxy['threejs'].get('reuse_passes',True),
                                 render_quality=proxy['threejs'].get('quality','standard'))
        try:
            self.page.start()
            self.entities = self.page.init(self.build["layout"])
        except Exception:
            self.page.close()
            raise

    def render(self, state, *, ids=False, depth=True):
        """Return the image and optional OpenGL depth buffer, plus masks when requested."""
        state = _view_state(state, self.hidden_self)
        if self.batch_readback:
            return self.page.frame(state, self.additions, size=self.size, depth=depth, ids=ids)
        image = self.page.shot(state, self.additions, size=self.size)
        depth = self.page.depth(state, self.additions) if depth or ids else None
        return (image, depth, self.page.masks(state, self.additions)) if ids else (image, depth)

    def world_payload(self, world: dict, exported: dict | None = None) -> dict:
        """Validate the exported page meshes with scene metadata and build the collision probe."""
        require(self.probe is None, "The page's world is adopted once, before any frame is rendered")
        page = exported if exported is not None else self.page.export()
        page = inherit_export_annotations(world,page)
        exported = {k: v for k, v in world.items() if k not in ("entities", "joints")}
        exported.update({"entities": page["entities"], "joints": page.get("joints") or {}})
        validate_world(exported)
        self.probe = Probe(exported, self.additions, probe_radius=self.probe_radius,
                           subjects=_case_subject_groups(exported,self.case),fluid_contacts=self.fluid_contacts,collision_proxies=self.case.get('collision_proxies'))
        return exported

    def collisions(self, state):
        require(self.probe is not None, "Adopt the page's world before checking collisions")
        return self.probe.camera(state)

    def subject_hits(self, state, *, support_band):
        require(self.probe is not None, "Adopt the page's world before checking collisions")
        return self.probe.subjects(state, support_band=support_band, penetration=SUBJECT_PENETRATION_TOLERANCE)

    def close(self):
        global _PAGE_CACHE_FINALIZER
        if self._closed:
            return
        self._closed = True
        if self.probe is not None:
            self.probe.close()
        if self._reuse_key and self.page._browser and self.page._browser.is_connected():
            close_page_cache()  # bound the cache to one scene per worker
            _PAGE_CACHE[self._reuse_key] = (self.build, self.page)
            import multiprocessing.util
            if _PAGE_CACHE_FINALIZER is None:
                _PAGE_CACHE_FINALIZER = multiprocessing.util.Finalize(None, close_page_cache, exitpriority=10)
            return
        self.page.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def backend_of(case: dict, proxy: dict) -> str:
    """Choose the case override or the scene backend, defaulting to PyBullet."""
    three = proxy.get("threejs") or {}
    choice = case.get("renderer_backend") or three.get("backend")
    if not three.get("world") or choice in (None, "proxy", "pybullet"):
        return "pybullet"
    require(choice in ("threejs", "three"), f"Unknown proxy renderer backend: {choice!r}")
    return "threejs"


class _PybulletRenderer:
    """Render with PyBullet and use a separate probe for subject collisions."""

    def __init__(self, world, case, proxy, *, scale=1):
        additions = list(case.get("additions", []))
        self.hidden_self = first_person_self_entities(case)
        self.hits = _case_subject_groups(world,case)
        self.renderer = Renderer(world, additions, [v * scale for v in proxy["size"]],
                                 near_clip=proxy.get("near_clip", 0.025),
                                 far_clip=proxy.get("far_clip", 40.0),
                                 probe_radius=proxy.get("camera_probe_radius", 0.06),
                                 background=proxy.get("background_rgb"))
        self.probe = (Probe(world, additions, probe_radius=proxy.get("camera_probe_radius", 0.06),
                            subjects=self.hits,fluid_contacts=_exempt_contacts(case),collision_proxies=case.get('collision_proxies')) if self.hits else None)

    def render(self, state, *, ids=False, depth=True):
        return self.renderer.render(_view_state(state, self.hidden_self), ids=ids)

    def collisions(self, state):
        return self.renderer.collisions(state)

    def subject_hits(self, state, *, support_band):
        return (self.probe.subjects(state, support_band=support_band,
                                    penetration=SUBJECT_PENETRATION_TOLERANCE)
                if self.probe is not None else {})

    def close(self):
        self.renderer.close()
        if self.probe is not None:
            self.probe.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def proxy_renderer(world, case, proxy, folder, *, scale=1):
    """Open the requested backend and raise if it is unavailable."""
    if backend_of(case, proxy) == "pybullet":
        return _PybulletRenderer(world, case, proxy, scale=scale)
    if not threejs.Page.available():
        raise HarnessError("The Three.js proxy backend was asked for but cannot start here: "
                           + "; ".join(threejs.missing()))
    return _PageRenderer(world, case, folder, proxy, scale=scale)


def motion_world_consistency(source, rendered):
    """A baked motion must collide with exactly the static geometry the page draws."""
    a = {e["id"]: e for e in source["entities"]}
    b = {e["id"]: e for e in rendered["entities"]}
    differences = sorted(set(a) ^ set(b))
    for key in a.keys() & b.keys():
        left, right = a[key], b[key]
        for name in ("position", "quaternion", "vertices", "indices"):
            x, y = np.asarray(left[name]), np.asarray(right[name])
            if x.shape != y.shape or not np.allclose(x, y, rtol=0, atol=2e-4):
                differences.append(f"{key}:{name}")
        if left.get("collision", True) != right.get("collision", True):
            differences.append(f"{key}:collision")
    return {"status": "REWORK" if differences else "PASS", "tolerance_m": 2e-4,
            "differences": differences[:20], "difference_count": len(differences)}


def _frame_issues(frame_checks, proxy, subject_frames, collision_frames):
    """Report the first collision per subject and distinguish holes from the scene boundary."""
    issues = []
    if collision_frames:
        issues.append("Camera intersects geometry")
    if subject_frames:
        # One issue per subject: the first frame it is inside geometry, naming what it is inside.
        seen_subjects = {}
        for row in subject_frames:
            for group, parts in row["subjects"].items():
                seen_subjects.setdefault(group, (row["frame"], parts))
        for group, (frame, parts) in sorted(seen_subjects.items()):
            issues += _subject_through_checks({group: parts}, frame)
    if any(v["pixel_std"] < 3 or v["visible_fraction"] < proxy.get("min_visible_fraction", 0.03)
           for v in frame_checks):
        issues.append("Empty or nearly uniform proxy view")
    holes = [v["frame"] for v in frame_checks if v["enclosed_unfilled_fraction"]]
    if holes:
        issues.append(f"The world has a hole enclosed by geometry (frames {holes[:4]}"
                      f"{', …' if len(holes) > 4 else ''})")
    endings = [v["frame"] for v in frame_checks
               if v["bottom_unfilled_fraction"] and (v["pitch_down_deg"] or 0.0) >= WORLD_DOWN_DEG]
    if endings:
        issues.append(f"The world ends in view: the lower frame edge sees no ground while the camera looks "
                      f"downhill (frames {endings[:4]}{', …' if len(endings) > 4 else ''})")
    return issues


def _camera_checks(case, world, controls):
    """Check motion limits and the reference pose only when the case requires it."""
    issues = []
    for name, limit in case.get("camera_limits", {}).items():
        if controls["metrics"].get(name, 0) > limit + 1e-6:
            issues.append(f"Camera {name} exceeds {limit}")
    start = None
    if case.get("start") == "gt":
        start = gt_start_error(case, world)
        if start is None:
            issues.append("Case starts at the GT camera but the world records none")
        elif start["eye_m"] > 1e-6 or start["direction_deg"] > 1e-3 or \
                (start["gt_fov"] is not None and abs(start["fov"] - start["gt_fov"]) > 1e-6):
            issues.append(f"Frame 0 is not the GT camera ({start})")
    return issues, start


def render_case(run_root: Path, case: dict, world: dict, proxy: dict, *, scene_checks=None, semantics=None,
                gt=None, layout=None, extra_evidence=(), check_every=1, page_world=None,
                geometry_evidence=None, on_frame=None):
    """Render a case with frozen proxy settings. An existing case.json must match.

    `page_world` may supply a cached export of the same Three.js scene. Geometry
    checks use that export, and relative size checks use the measured `layout`.
    For GT starts, `gt` supplies the photograph for `gt-first-frame.png`.

    `check_every` sets the depth sampling interval. Evidence frames, the last frame
    and frames requiring masks also get depth checks. Collision checks cover all frames.
    """
    from ..contracts.content import FIELDS, read as read_content
    if any(key in case for key in FIELDS):
        read_content(case, world)
    count, fps, size = proxy["frames"], proxy["fps"], list(proxy["size"])
    if case.get('npc_simulation'):
        asset=case.get('npc_asset')
        require(isinstance(asset,dict) and isinstance(asset.get('actors'),list),
                'NPC simulation requires a bound npc_asset with its declared actors before rendering')
    event_issues = typed_event_checks(case, last_time_s=(count-1)/fps)
    require(not event_issues, "; ".join(event_issues))
    scale = proxy.get("supersample", 1)
    require(scale in (1, 2, 4), "Unsupported proxy supersampling")
    folder = run_root / "cases" / case["case_id"]
    folder.mkdir(parents=True, exist_ok=True)
    case_path=folder/'case.json'
    if case_path.exists():require(read(case_path)==case,'Render output directory belongs to a different case input')
    else:write_new(case_path,case)
    collision_frames, subject_frames, frame_checks, trace = [], [], [], []
    from .probe import first_person_self_entities
    camera_self_entities = first_person_self_entities(case)
    evidence = sorted(set(evidence_frames(count)) | {
        int(i) for i in extra_evidence if 0 <= int(i) < count})
    introduced = {e["id"] for e in case.get("additions", [])} | set(case.get("entity_tracks", {}))
    driven = introduced | set(case.get("articulations", {}))
    driven |= {e["id"] for e in world["entities"]
               if (e.get("parent") or e["id"]) in case.get("objects", {})
               or e.get("motion") in case.get("joints", {})}
    driven_names = sorted(driven)
    groups = _case_subject_groups(world,case)
    inventory = _inventory(semantics or {})
    # Structure visibility and inventory counts share the same entity masks.
    structure_rows = conditions.structures_from(semantics) if semantics else None
    seen, seen_instances, classes, table = {}, {}, None, None
    detail = {}
    backend = backend_of(case, proxy)
    motion_binding = None
    source_world = world
    joint_members = {k: j["members"] for k, j in world.get("joints", {}).items()}
    near, far = proxy.get("near_clip", 0.025), proxy.get("far_clip", 40.0)
    block = max(1, min(8, min(size[1], size[0]) // 8))
    with proxy_renderer(world, case, proxy, folder, scale=scale) as renderer, \
            VideoWriter(folder / "proxy.mp4", fps, size, crf=proxy.get("crf", 20)) as writer:
        if isinstance(renderer, _PageRenderer):
            world = renderer.world_payload(world, page_world)
            if case.get("motion_spec_digest") or case.get("npc_simulation") or case.get('scene_event_records'):
                motion_binding = motion_world_consistency(source_world, world)
            if page_world is None:
                # A caller that passed the export keeps it once for all its cases.
                write(folder / "page-world.json", world)
            write(folder / "page-shell.json", dict(renderer.build["shell"]))
            joint_members = {k: j["members"] for k, j in world.get("joints", {}).items()}
            layout = layout if layout is not None else renderer.build["layout"]
        if semantics is not None and proxy.get("conditions", True):
            classes, table = conditions.semantic_classes(world, semantics, case.get("additions", []))
            (folder / "conditions").mkdir(exist_ok=True)
        if geometry_evidence is not None:
            require(geometry_evidence['input_digest'] == _geometry_digest(world, case, proxy)
                    and geometry_evidence['frames_checked'] == count and not geometry_evidence['issues'],
                    'Geometry preflight does not match this render')
        from .shot_context import target_entities, record_sample, with_samples, sample_frames, SubjectObservation
        observation = (SubjectObservation(case, world, frames=count, size=size, hidden=camera_self_entities)
                       if 'subject_observation' in case else None)
        shot = case.get('video_shot')
        shot_targets = target_entities({'entities': [*world['entities'], *case.get('additions', [])]}, shot) if shot else {}
        shot_frames = sample_frames(shot, count, fps) if shot_targets else set()
        shot_samples = []
        extra_id_frames = 0
        previous = None
        # Interpolating equal endpoints can introduce roundoff. Only discard
        # the camera from the cache key when every authored view is identical.
        camera = case['camera']
        fixed_view = proxy.get('reuse_static_frames') and all(
            np.array_equal(value, camera[key][0][1]) for key in ('eye', 'target', 'up', 'fov_track')
            for _, value in camera.get(key, ()))
        sample_npcs = proxy.get('sample_npc_visibility', False)
        for i in range(count):
            state = state_at(world, case, i / (count - 1))
            masks = {}
            npc_sample = case.get('npc_simulation') and (not sample_npcs or i in evidence)
            need_masks = (inventory or classes is not None or (npc_sample and case.get('scene_subjects'))
                          or case.get('scene_event_records') or (observation and observation.targets))
            if i in shot_frames and not need_masks:
                extra_id_frames += 1
            if need_masks or i in shot_frames:
                previous = None
                image, depth, masks = renderer.render(state, ids=True)
                total = depth.size
                if inventory:
                    seen[str(i)] = conditions.visibility(masks, inventory, state["joints"], joint_members,
                                                         total, seen_instances=seen_instances)
                if structure_rows is not None:
                    detail[str(i)] = conditions.visibility_v2(masks, structure_rows, state["joints"],
                                                              joint_members, size)
                if classes is not None:
                    shape = depth.shape[::-1]
                    conditions.save_condition(folder / "conditions", i, conditions.metric_depth(depth, near, far),
                                              conditions.semantic_map(masks, classes, shape))
            else:
                # Held poses on a recorded path often last many seconds. Reuse only
                # identical sampled geometry and view, retaining all collision checks.
                # Empty NPC timelines still receive their usual depth checks.
                need_depth = npc_sample or i % check_every == 0 or i in evidence or i == count - 1
                cache_key = {**state, 'camera': None} if fixed_view else state
                if previous is not None and previous[0] == cache_key and (not need_depth or previous[2] is not None):
                    _, image, depth = previous
                else:
                    image, depth = renderer.render(state, depth=need_depth)
                    if proxy.get('reuse_static_frames'):
                        previous = (cache_key, image, depth)
            if i in shot_frames:
                shot_samples.append(record_sample(i, fps, masks, shot_targets))
            if observation:
                observation.add(i, masks, state, scale=scale)
            if scale > 1:
                image = image.resize(tuple(size), Image.Resampling.LANCZOS)
            writer.add(image)
            if on_frame:
                on_frame(i + 1, count)
            trace.append({"frame": i, "time": i / fps, "camera": state["camera"], "joints": state["joints"],
                          "introduced": {name: state["objects"][name] for name in introduced},
                          "entities": {name: state["objects"][name] for name in driven_names}})
            if case.get('scene_event_records'):
                from .scene_events import visibility_frame
                trace[-1]['scene_events'] = visibility_frame(case['scene_event_records'], masks, i, camera=state['camera'])
            if case.get("scene_subjects"):
                from .npcs import frame_state
                trace[-1]["scene_subjects"] = {name: {**frame_state(row["frames"], i, count),
                    **({'pixel_fraction':sum(float(masks[eid].mean()) for eid in row['entities'] if eid in masks)} if npc_sample else {})}
                    for name, row in case["scene_subjects"].items()}
            hits = ([name for name in renderer.collisions(state) if name not in camera_self_entities]
                    if geometry_evidence is None else [])
            if hits:
                collision_frames.append({"frame": i, "objects": hits})
            if groups and geometry_evidence is None:
                through = renderer.subject_hits(state, support_band=_support_bands(groups, state))
                if through:
                    subject_frames.append({"frame": i, "subjects": through})
            if depth is not None:
                frame_checks.append({"frame": i, "visible_fraction": float(np.mean(depth < 0.99999)),
                                     "pixel_std": float(np.asarray(image).std()),
                                     **_world_frame_checks(depth, state["camera"], size, block)})
            if i in evidence:
                image.save(folder / f"proxy-{i:04d}.png")
            if i == 0 and case.get("start") == "gt":
                image.save(folder / "first-frame.png")
                if gt is not None:
                    gt_first_frame(gt, size, folder / "gt-first-frame.png")
    write(folder / "trace.json", trace)
    if shot:
        context = with_samples(shot, shot_samples)
        context['sampling_cost'] = {'sampled_frames': len(shot_samples), 'additional_render_calls': 0,
            'additional_id_frames': extra_id_frames}
        write(folder / 'shot-context.json', context)
    if case.get('scene_event_records'):
        write(folder / 'scene-events.json', case['scene_event_records'])
    if case.get('npc_simulation'):
        write(folder / 'npc-state.json',case['npc_simulation'])
    if detail:
        # Preserve v1 inventory rows alongside v2 structure visibility.
        write(folder / "visibility.json", {
            "schema": "worldharness-visibility-v2", "size": list(size),
            "frames_detail": detail, "frames": seen,
            "note": "Per-structure projection boxes, parts and states from the proxy's entity masks; "
                    "`frames` is the older inventory list, kept for readers that do not know v2."})
    elif inventory:
        write(folder / "visibility.json", {"schema": conditions.VISIBILITY_SCHEMA, "frames": seen,
                                           "note": "Visible inventory per frame, from the proxy's entity masks."})
    if classes is not None:
        write(folder / "conditions" / "classes.json", {"classes": table, "near_clip": near, "far_clip": far,
                                                       "depth": "float32 meters along the optical axis; inf = sky",
                                                       "semantic_id": "uint8 class id per pixel"})
    controls = annotate(trace, include_entity_state=bool(case.get("motion_spec_digest") or case.get('npc_simulation') or case.get('scene_event_records')),
                        include_camera_intrinsics=bool(case.get('camera', {}).get('fov_track')))
    controls["events"] = case.get("action_events", [])
    if case.get('interaction_records'):
        controls['interactions'] = case['interaction_records']
    if case.get('scene_event_records'):
        controls['scene_events'] = case['scene_event_records']
    write(folder / "controls.json", controls)
    contact_sheet(folder / "proxy.mp4", folder / "proxy-sheet.jpg", evidence)
    issues = []
    observation_report = observation.finish() if observation else None
    if observation_report:
        issues.extend(observation_report['issues'])
    if case.get('scene_event_records'):
        from .scene_events import final_checks
        issues.extend(final_checks(case['scene_event_records'], trace))
    if motion_binding and motion_binding["status"] != "PASS":
        issues.append("Rendered static geometry differs from the compiled motion collision world")
    issues.extend(_frame_issues(frame_checks, proxy, subject_frames, collision_frames))
    subject_issues, scales = _subject_checks(case, world, scene_checks or {}, frames=count)
    from .npcs import check_rendered as check_npcs
    npc_issues,npc_summary=check_npcs(case,world,trace,fps)
    issues+=npc_issues
    from .interactions import check_rendered as check_interactions
    interaction_issues,interaction_summary=check_interactions(case,world,trace,fps)
    issues+=interaction_issues
    issues += subject_issues
    issues += _subject_size_checks(case, scales, layout)
    joint_issues, joint_states = _joint_checks(case, world, trace)
    issues += joint_issues
    issues += _inventory_checks(inventory, seen_instances,
                                required_visible=case.get("required_visible_instances"))
    camera_issues, start = _camera_checks(case, world, controls)
    issues.extend(camera_issues)
    report = {"schema": "worldharness-proxy-check-v1", "status": "REWORK" if issues else "PASS",
              "issues": issues, "camera_collisions": collision_frames, "subject_collisions": subject_frames,
              "camera_self_entities": sorted(camera_self_entities),
              "visual_hidden_self_entities": sorted(camera_self_entities),
              "frame_checks": frame_checks,
              "npcs": npc_summary,
              "interactions": interaction_summary,
              "backend": backend, "motion_world_consistency": motion_binding,
              "joint_states": joint_states, "frames_rendered": count, "relative_scale": scales,
              "camera_metrics": controls["metrics"], "gt_start": start,
              "scope": "Decided here in code, so the PROXY review is not asked again: camera collisions; a "
                       "subject passing through geometry at any frame (contact within "
                       f"{SUBJECT_CONTACT_TOLERANCE} m of the subject's own lowest point is support, higher up is "
                       "a pass-through); empty or uniform frames; holes in the world and a lower frame edge that "
                       "sees no ground; joint limits, encoded states, declared events, track names and inert "
                       "joints; subject height and per-frame grounding, and its size relative to the trace's "
                       "measured subject height and to the measured structures beside it; visible inventory "
                       "counts against the layout; camera limits; the frame-0 GT camera pose. Left to the model "
                       "review (prompts/review/input.json): whether the proxy matches the GT photograph where it "
                       "shows the GT view, whether the structure holds across the moving frames, and "
                       "readability. Not reliably computable here and therefore not claimed: arbitrary floating "
                       "structure (a part above the floor may be a shelf); whether a subject's shape reads as "
                       "the intended animal (the size ratio is checked, the silhouette is not); a structure "
                       "inside another structure when neither moves; the direction or plausibility of a joint's "
                       "motion; and, on the page backend, whether a scene module's mesh differs from the same "
                       "structure in its own world.json (the checks read the page's export, which is what was "
                       "drawn)."}
    if observation_report:
        report['subject_observation'] = observation_report
    write(folder / "proxy-check.json", report)
    names = [("case", "case.json"), ("proxy", "proxy.mp4"), ("trace", "trace.json"),
             ("proxy_check", "proxy-check.json"), ("proxy_sheet", "proxy-sheet.jpg"), ("controls", "controls.json")]
    names += [(k, n) for k, n in (("shot_context", "shot-context.json"), ("visibility", "visibility.json"), ("first_frame", "first-frame.png"),
                                  ("gt_first_frame", "gt-first-frame.png"),
                                  ("npc_state", "npc-state.json"),
                                  ("scene_events", "scene-events.json"),
                                  ("conditions", "conditions/classes.json"),
                                  ("page_world", "page-world.json"), ("page_shell", "page-shell.json"))
              if (folder / n).exists()]
    return {k: artifact(folder / name, run_root) for k, name in names}
