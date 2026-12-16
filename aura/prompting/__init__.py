"""Compose video and image prompts from frozen templates and scene semantics.

The input policy selects a full, short or empty caption. Repairs append to the
verified original so that previous instructions survive changes to templates.
"""

from __future__ import annotations

import math
import re

from ..core import HarnessError, require
from ..core import templates as T
from .policy import BUDGET_FIELDS as BUDGET_FIELDS
from .policy import DEFAULT_BUDGET as DEFAULT_BUDGET
from .policy import FEEDBACK_LIMIT as FEEDBACK_LIMIT
from .policy import FRAME_SELECTION_FIELDS as FRAME_SELECTION_FIELDS
from .policy import INPUT_STRATEGY_FIELDS as INPUT_STRATEGY_FIELDS
from .policy import REFERENCE_SOURCES as REFERENCE_SOURCES
from .policy import SCENE_INPUTS_FILE as SCENE_INPUTS_FILE
from .policy import SHORT_CAPTION_LIMIT as SHORT_CAPTION_LIMIT
from .policy import check_budget as check_budget
from .policy import check_input_text as check_input_text
from .policy import check_model_input as check_model_input
from .policy import classify_content as classify_content
from .policy import frame_selection as frame_selection
from .policy import fresh_sentences as fresh_sentences
from .policy import input_mode as input_mode
from .policy import load_budget as load_budget
from .policy import load_input_strategy as load_input_strategy
from .policy import quote as quote
from .policy import reference_sources as reference_sources
from .policy import run_budget as run_budget
from .policy import scene_inputs as scene_inputs
from .policy import unquote as unquote

# Both standalone prompts and short fragments are frozen by ID for reproducible repairs.
TEMPLATES = (
    "generation/video-opening",
    "generation/video-inputs",
    "generation/video-closing",
    "generation/video-repair",
    "generation/video-reference-opening",
    "generation/video-short",
    "generation/video-short-gt",
    "generation/video-short-subject",
    "generation/video-short-new-objects",
    "generation/video-action",
    "generation/subjects",
    "generation/video-motion-person",
    "generation/video-motion-animal",
    "generation/video-motion-person-short",
    "generation/video-motion-animal-short",
)
# Track image generation and the references attached to a video separately.
IMAGE_REFERENCE_TEMPLATES = (
    "generation/image-reference",
    "generation/image-reference-subject-source",
    "generation/image-repair",
    "generation/subjects",
    "generation/image-reference-subject",
)
VIDEO_REFERENCE_TEMPLATES = ("generation/video-reference-subject", "generation/video-reference-region")


class Templates:
    """The generation templates of one composition: current files, or a run's frozen copies."""

    def __init__(self, loader=T.load):
        self._loader, self._cache = loader, {}

    @classmethod
    def frozen(cls, run_root, bindings):
        return cls(lambda template_id: T.frozen(run_root, bindings, template_id))

    def get(self, template_id) -> T.Template:
        if template_id not in self._cache:
            self._cache[template_id] = self._loader(template_id)
        return self._cache[template_id]

    def fill(self, name, **values) -> str:
        return self.get(f"generation/{name}").fill(**values)

    def optional(self, template_id):
        """A template added after a run was frozen: the run's own copy, or None when it never froze it.

        A run keeps the prompts it froze byte for byte; only a template it lacks is skipped. A frozen
        template whose bytes no longer match its binding still raises.
        """
        try:
            return self.get(template_id)
        except HarnessError as error:
            if "was not frozen with this run" in str(error):
                return None
            raise

    def bindings(self, names=TEMPLATES) -> dict:
        return {n: self.get(n).binding for n in names}


CURRENT = Templates()


class SceneText:
    def __init__(self, scene, templates=None):
        self.spec, self.world = scene.spec, scene.world
        self.sem, self.text = scene.semantics, scene.prompts
        self.templates = templates or CURRENT

    def english(self, name):
        return name.removeprefix("introduced-").replace("_", " ").replace("-", " ")

    def joint_name(self, name):
        if name in self.sem.get("joint_names", {}):
            return self.sem["joint_names"][name]
        for pattern in self.sem.get("joint_name_patterns", []):
            match = re.fullmatch(pattern["regex"], name)
            if match:
                groups = match.groups()
                values = {f"g{i + 1}": g for i, g in enumerate(groups)}
                if len(groups) == 1:
                    values["n1"] = str(int(groups[0]) + 1)
                if len(groups) == 3:
                    values["row"] = "upper" if groups[1] == "0" else "lower"
                    values["column"] = "left" if groups[2] == "0" else "right"
                return pattern["template"].format(**values)
        return self.english(name)

    def subject_name(self, kind):
        return self.sem.get("subject_names", {}).get(kind, self.english(kind))

    def scene_name(self):
        """What the scene is, in plain words: the package's `prompts.scene`, else the scene title.

        Not `scene.style`: a builder writes that field to describe how its proxy is drawn (flat
        masses, no lighting), which is the opposite of what a photographic generator must make.
        """
        name = (self.text.get("scene") or self.spec["title"]).strip().rstrip(".")
        if len(name) > 1 and name[0].isupper() and name[1].islower():
            name = name[0].lower() + name[1:]
        return name if re.match(r"(the|a|an)\b", name, re.I) else ("an " if name[:1] in "aeiou" else "a ") + name


def _series(items):
    items = [i for i in items if i]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else ""


def _the(label):
    return label if re.match(r"(the|a|an|\d)\b", label, re.I) else "the " + label


def _sample(keys, t):
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        if t <= t1:
            u = max(0.0, min(1.0, (t - t0) / (t1 - t0)))
            u = u * u * (3 - 2 * u)
            if isinstance(a, (list, tuple)):
                return [x * (1 - u) + y * u for x, y in zip(a, b)]
            return a * (1 - u) + b * u
    return keys[-1][1]


def _phase(start, end):
    return f"{start * 100:g}-{end * 100:g}%"


def _changes(keys):
    return any(a != b for (_, a), (_, b) in zip(keys, keys[1:]))


def _mesh_center(entity):
    vertices = entity["vertices"]
    local = [sum(v[i] for v in vertices) / len(vertices) for i in range(3)]
    x, y, z, w = entity.get("quaternion", [0, 0, 0, 1])
    uv = [y * local[2] - z * local[1], z * local[0] - x * local[2], x * local[1] - y * local[0]]
    uuv = [y * uv[2] - z * uv[1], z * uv[0] - x * uv[2], x * uv[1] - y * uv[0]]
    return [entity["position"][i] + local[i] + 2 * (w * uv[i] + uuv[i]) for i in range(3)]


def _joint_state(st, name, value, *, numeric=True):
    joint = st.world.get("joints", {}).get(name, {})
    display = st.sem.get("joint_display", {})
    if joint.get("kind") == "prismatic":
        return "fully in" if abs(value) < 1e-7 else f"{value * 100:g} cm out" if numeric else "extended"
    if joint.get("kind") == "material":
        return "on" if value > 0.5 else "off"
    if display.get("angle_substring") and display["angle_substring"] in name:
        return f"at {value:g} degrees" if numeric else "at rest" if abs(value) < 1e-7 else "rotated"
    if abs(value) < 1e-7:
        return "closed"
    direction = " inward" if name in display.get("inward_negative", []) and value < 0 else ""
    return f"open {abs(value):.4g} degrees{direction}" if numeric else f"open{direction}"


def _joint_motion_segments(keys, *, absolute=False):
    """Describe directional phases, retaining holds, reversals and zero crossings.

    Dense samples still determine the proxy's exact easing; repeating one instruction per
    sample adds no event information to the caption.
    """
    points = []
    for point in keys:
        if points and absolute and points[-1][1] * point[1] < 0:
            t, a = points[-1]
            points.append((t + (point[0] - t) * -a / (point[1] - a), 0))
        points.append(point)
    active = None
    for left, right in zip(points, points[1:]):
        a, b = left[1], right[1]
        direction = ((b > a) - (b < a), (abs(b) > abs(a)) - (abs(b) < abs(a)) if absolute else 0)
        if a == b:
            if active:
                yield active[0], active[1]
                active = None
        elif active and direction == active[2]:
            active = (active[0], right, direction)
        else:
            if active:
                yield active[0], active[1]
            active = (left, right, direction)
    if active:
        yield active[0], active[1]


def joint_events(st, case, target=None):
    """Joint states and events of a case; nothing at all for a world without movable parts."""
    tracks = case.get("joints", {})
    fixed = (
        "Other movable parts keep their starting state throughout, whatever the photograph shows."
        if st.world.get("joints")
        else ""
    )
    if not tracks:
        return fixed

    def label(name):
        # The display label is an asset field, not an excerpt of builder engineering notes.
        return (
            (st.world.get("joints", {}).get(name, {}).get("label") or st.english(name))
            if target is None
            else st.joint_name(name)
        )

    states = lambda t: "; ".join(
        f"{label(n)} {_joint_state(st, n, _sample(k, t), numeric=target is not None)}" for n, k in tracks.items()
    )
    if target is not None:
        return " ".join(p for p in ("Depicted joint state: " + states(target) + ".", fixed) if p)
    text = "Joint start: " + states(0) + "."
    events = []
    angle = st.sem.get("joint_display", {}).get("angle_substring")
    for name, keys in tracks.items():
        kind = st.world.get("joints", {}).get(name, {}).get("kind")
        absolute = kind not in ("prismatic", "material") and not (angle and angle in name)
        for (start, a), (end, b) in _joint_motion_segments(keys, absolute=absolute):
            if a == b:
                continue
            if kind == "prismatic":
                verb = "pull out" if b > a else "push in"
            elif kind == "material":
                verb = "turn on" if b > a else "turn off"
            else:
                verb = "turn" if angle and angle in name else "open" if abs(b) > abs(a) else "close"
            events.append((start, end, f"{verb} {label(name)}"))
    for start, end, event in sorted(events):
        text += f" {round(start * 100)}-{round(end * 100)}%: {event}."
    text += (" Final: " + states(1) + ".") if events else " Hold these states for the whole shot."
    return " ".join(
        p
        for p in (
            text + " Preserve holds between events and through occlusion; follow the proxy for motion extents.",
            fixed,
        )
        if p
    )


def _region(st, case, target, fraction=0):
    labels = st.sem.get("region_names", {})

    def label_of(entity_id):
        # Names are keyed by an entity id or by an id prefix ending in "/" (traced items).
        return labels.get(entity_id) or next(
            (v for k, v in labels.items() if k.endswith("/") and entity_id.startswith(k)), None
        )

    candidates = [
        (math.dist(target, _mesh_center(e)), label)
        for e in st.world.get("entities", [])
        if (label := label_of(e["id"]))
    ]
    if case.get("subject") and case.get("additions"):
        parts = [(len(e["vertices"]), _mesh_center(e)) for e in case["additions"]]
        center = [sum(n * p[i] for n, p in parts) / sum(n for n, _ in parts) for i in range(3)]
        root = case.get("subject_metadata", {}).get("root", "introduced-" + case["subject"])
        translation = case.get("objects", {}).get(root, {}).get("translation")
        if translation:
            center = [a + b for a, b in zip(center, _sample(translation, fraction))]
        candidates.append((math.dist(target, center), st.subject_name(case["subject"])))
    return min(candidates)[1] if candidates else None


#: Camera segments shorter than this share of the shot are merged into their neighbour: a dense
#: per-frame route otherwise reads as a list of 0.5% fragments the generator cannot follow.
MIN_CAMERA_SEGMENT = 0.08


def _camera_moves(eye, aim, start, end, scale):
    a, b = _sample(eye, start), _sample(eye, end)
    ta, tb = _sample(aim, start), _sample(aim, end)
    mid_eye, mid_aim = _sample(eye, (start + end) / 2), _sample(aim, (start + end) / 2)
    forward = [mid_aim[i] - mid_eye[i] for i in range(2)]
    length = math.hypot(*forward)
    forward = [v / max(length, 1e-9) for v in forward]
    delta = [b[i] - a[i] for i in range(3)]
    ahead = sum(delta[i] * forward[i] for i in range(2))
    right = delta[0] * forward[1] - delta[1] * forward[0]
    moves = []
    if abs(ahead) > 0.025 * scale:
        moves.append("move forward" if ahead > 0 else "move back")
    if abs(right) > 0.025 * scale:
        moves.append("move right" if right > 0 else "move left")
    if abs(delta[2]) > 0.025 * scale:
        moves.append("rise" if delta[2] > 0 else "lower")
    yaw_a, yaw_b = (math.atan2(t[1] - e[1], t[0] - e[0]) for e, t in ((a, ta), (b, tb)))
    turn = math.atan2(math.sin(yaw_b - yaw_a), math.cos(yaw_b - yaw_a))
    if abs(turn) > math.radians(3) * scale:
        moves.append("turn left" if turn > 0 else "turn right")
    pitch_a, pitch_b = (math.atan2(t[2] - e[2], math.dist(t[:2], e[:2])) for e, t in ((a, ta), (b, tb)))
    if abs(pitch_b - pitch_a) > math.radians(3) * scale:
        moves.append("tilt up" if pitch_b > pitch_a else "tilt down")
    return moves or ["hold position"], tb


def _merge_segments(segments):
    merged = []
    for seg in segments:
        if merged and merged[-1][2] == seg[2]:
            merged[-1] = (merged[-1][0], seg[1], seg[2], seg[3])
        else:
            merged.append(seg)
    return merged


def camera_text(st, case):
    """The camera path in plain movement words, one clause per segment of at least 8% of the shot."""
    camera = case.get("camera")
    if not camera:
        return case.get("description", "")
    eye, aim = camera["eye"], camera["target"]
    times = sorted({t for t, _ in eye} | {t for t, _ in aim})
    start_eye, start_aim = _sample(eye, 0), _sample(aim, 0)
    level_spec = st.sem.get("camera_level", {})
    # The height the start is compared with: the scene's declared reference, else the photograph's
    # camera (origin of a traced world), else the object site.
    if level_spec.get("reference") != "object_site_z" and st.spec.get("gt_camera"):
        height = 0.0
    else:
        height = st.spec.get("object_site", [0, 0, 0])[2]
    low, high = level_spec.get("low_margin", 0.12), level_spec.get("high_margin", 0.4)
    level = (
        "a low height"
        if start_eye[2] < height - low
        else "a raised height"
        if start_eye[2] > height + high
        else level_spec.get("label", "eye-level").replace("-", " ")
    )
    width = 2 * math.dist(start_eye, start_aim) * math.tan(math.radians(camera.get("fov", 62) / 2))
    framing = "close" if width < 1.7 else "wide" if width > 2.7 else "medium"
    facing = _region(st, case, start_aim)
    text = f"Camera: starts at {level}, {framing} framing" + (f", facing {_the(facing)}." if facing else ".")
    if case.get("camera_narrative_en"):
        text += " " + case["camera_narrative_en"].strip()
    # Per-frame control samples describe a continuous route, not separate actions: dense samples
    # use rate thresholds, and short fragments are folded into their neighbours.
    dense = len(times) > 32
    segments = []
    for start, end in zip(times, times[1:]):
        moves, tb = _camera_moves(eye, aim, start, end, min(1.0, 8 * (end - start)) if dense else 1.0)
        segments.append((start, end, moves, tb))
    segments = _merge_segments(segments)
    while len(segments) > 1:
        short = min(range(len(segments)), key=lambda i: segments[i][1] - segments[i][0])
        if segments[short][1] - segments[short][0] >= MIN_CAMERA_SEGMENT:
            break
        keep = short - 1 if short else 1
        lo, hi = sorted((short, keep))
        whole = (segments[lo][0], segments[hi][1], segments[keep][2], segments[hi][3])
        segments = _merge_segments(segments[:lo] + [whole] + segments[hi + 1 :])
    for start, end, moves, tb in segments:
        region = _region(st, case, tb, end)
        text += f" {round(start * 100)}-{round(end * 100)}%: {', '.join(moves)}" + (
            f", toward {_the(region)}." if region else "."
        )
    return text


def subject_wording(st, kind) -> dict:
    """Kind-specific generation wording: the scene's `subjects` block over the generic library.

    Engine code never branches on a subject kind; its traits (verb of motion, still-pose
    and articulation sentences, joint label, counted contents) are data in the
    `generation/subjects` template (subject library) or the scene's prompts.json
    (`"*"` applies to every kind of that scene).
    """
    library = st.templates.get("generation/subjects").data()
    require(library.get("schema") == "worldharness-subject-wording-v1", "Unknown subject wording schema")
    defaults = library["defaults"]
    scene = st.text.get("subjects", {})
    merged = {**defaults, **library["kinds"].get(kind, {}), **scene.get("*", {}), **scene.get(kind, {})}
    unknown = set(merged) - set(defaults)
    require(not unknown, f"Unknown subject wording fields for {kind}: {sorted(unknown)}")
    return merged


def subject_text(st, case, *, still=False, pose_image=2):
    kind = case.get("subject")
    if not kind:
        return ""
    words = subject_wording(st, kind)
    meta = case.get("subject_metadata", {})
    root = meta.get("root", "introduced-" + kind)
    name = st.subject_name(kind)
    parents = {e.get("parent") or e["id"] for e in case.get("additions", [])}
    count = len({p for p in parents if p == root or p.startswith(root + "-")})
    text = f"Subject inventory: {count or 1} {name}."
    contained = meta.get("contained_counts", {})
    for item in words["counted_contents"]:
        actual = {e["id"] for e in case.get("additions", []) if re.search(rf"-{item}-\d+$", e["id"])}
        number = len(actual) if case.get("additions") else contained.get(item, 0)
        if number:
            text += f" Contains exactly {number} {item}{'s' if number != 1 else ''}."
    scale = st.sem.get("scale_reference")
    ratio = meta.get((scale or {}).get("metadata_key", "scale_reference_ratio"))
    if ratio is None and meta.get("dimensions") and scale:
        ratio = meta["dimensions"][2] / scale["height"]
    if ratio is not None and scale:
        text += f" Subject height is about {ratio:.2f} times {scale['label']}; preserve this scale."
    text += " Preserve anatomy, connected parts, support and identity across occlusion."
    if still:
        return text + f" Match the depicted pose and support in image {pose_image}."
    track = case.get("objects", {}).get(root, {})
    translating = _changes(track.get("translation", []))
    rotating = _changes(track.get("rotation", {}).get("degrees", []))
    addition_ids = {e["id"] for e in case.get("additions", [])}
    hinges = {n: d for n, d in case.get("articulations", {}).items() if n in addition_ids and _changes(d["degrees"])}
    if not translating and not rotating:
        text += " The subject stays in place; camera motion must not make it relocate."
        if words["still_unhinged"] and not hinges:
            text += " " + words["still_unhinged"]
    if words["always"]:
        text += " " + words["always"]
    if words["unhinged"] and not hinges:
        text += " " + words["unhinged"]
    events = []
    translation = track.get("translation", [])
    for (start, a), (end, b) in zip(translation, translation[1:]):
        events.append((start, end, f"{words['motion_verb']} along the proxy path" if a != b else "hold position"))
    degrees = track.get("rotation", {}).get("degrees", [])
    for (start, a), (end, b) in zip(degrees, degrees[1:]):
        if a != b:
            events.append((start, end, f"turn {abs(b - a):g} degrees with the proxy"))
    if translating or rotating:
        for start, end, event in sorted(events):
            text += f" {_phase(start, end)}: {name} {event}."
    if hinges:
        if words["hinged"]:
            text += " " + words["hinged"]
        else:
            seen = set()
            joint = words["joint_label"] or name + " joint"
            for data in hinges.values():
                signature = repr((data["pivot"], data["axis"], data["degrees"]))
                if signature in seen:
                    continue
                seen.add(signature)
                for (start, a), (end, b) in zip(data["degrees"], data["degrees"][1:]):
                    if a != b:
                        text += f" {_phase(start, end)}: {joint} rotates from {a:g} to {b:g} degrees."
    if "appears_at" in track:
        text += f" First present at {track['appears_at'] * 100:g}% of the shot, as in the proxy."
    return text


def _constraints(case):
    return " ".join(dict.fromkeys(case.get("constraints", [])))


def _subject_kinds(case) -> list:
    """The names of a batch case's people and objects (`motion_subjects`), for generic wording."""
    return list(
        dict.fromkeys(
            (
                "person"
                if m.get("kind") == "articulated_person"
                else str(m.get("group") or m.get("id")).replace("-", " ").replace("_", " ")
            )
            for m in case.get("motion_subjects") or []
        )
    )


def motion_refinements(case):
    """Use sampled body poses when available, otherwise trust declared motion.

    Changes in camera position or scene time alone do not imply articulation.
    """
    result = set()
    pose_keys = ("position", "root", "quaternion", "yaw", "body_rotation", "joints", "feet", "hands", "contacts")

    def changes(rows):
        poses = [{key: row[key] for key in pose_keys if key in row} for row in rows]
        poses = [pose for pose in poses if pose]
        return bool(poses and any(pose != poses[0] for pose in poses[1:])), bool(poses)

    subjects = [(s.get("id") or s.get("group"), s, True) for s in case.get("motion_subjects", [])]
    subjects += [(name, s, False) for name, s in case.get("scene_subjects", {}).items()]
    for name, subject, declared in subjects:
        kind = subject.get("kind")
        category = (
            "person" if kind in ("articulated_person", "person", "human") else "animal" if kind == "animal" else None
        )
        if category is None:
            continue
        moving, sampled = changes(subject.get("frames", []))
        ids = set(subject.get("entities", [])) | {value for value in (name, subject.get("group")) if value}
        ids.update(
            e["id"] for e in case.get("additions", []) if e.get("motion_subject") == name or e.get("parent") in ids
        )
        for eid in ids:
            track = case.get("entity_tracks", {}).get(eid, {})
            active, evidence = changes(track.get("poses", []))
            moving |= active
            sampled |= evidence
            obj = case.get("objects", {}).get(eid, {})
            for keys in (obj.get("translation", []), obj.get("rotation", {}).get("degrees", [])):
                if keys:
                    sampled = True
                    moving |= _changes(keys)
        if moving or declared and not sampled:
            result.add(category)
    # Older constructed subjects express movement in object/joint keyframes.
    if case.get("subject") in ("person", "animal"):
        root = case.get("subject_metadata", {}).get("root", "introduced-" + case["subject"])
        track = case.get("objects", {}).get(root, {})
        if (
            _changes(track.get("translation", []))
            or _changes(track.get("rotation", {}).get("degrees", []))
            or any(
                _changes(a.get("degrees", []))
                for eid, a in case.get("articulations", {}).items()
                if eid == root or eid.startswith(root + "-")
            )
        ):
            result.add(case["subject"])
    return result


def _motion_text(st, case, *, short=False):
    suffix = "-short" if short else ""
    selected = motion_refinements(case)
    return [st.templates.fill("video-motion-" + kind + suffix) for kind in ("person", "animal") if kind in selected]


def action_text(st, case):
    """What the case's subjects do: the encoded subject track, or a batch case's planned story."""
    if case.get("subject"):
        return subject_text(st, case)
    if (case.get("motion_subjects") or case.get("scene_subjects")) and case.get("description"):
        return st.templates.fill("video-action", action=case["description"].strip())
    return ""


def route_text(scene, case, *, templates=None) -> str:
    """The complete proxy route of a case in caption words (camera, joint events, subjects), uncut."""
    st = SceneText(scene, templates)
    return "\n".join(p for p in (camera_text(st, case), joint_events(st, case), action_text(st, case)) if p)


def reference_lines(references, first_index, templates=None):
    """One VIDEO line per reference image, numbered from `first_index`.

    Each line says which part of the shot the image governs (`covers_text`): the subject, or the
    named region at one moment. An opening view is soft guidance for the opening framing only.
    """
    templates = templates or CURRENT
    lines = []
    for i, ref in enumerate(references, first_index):
        if ref.get("role") == "initial_frame":
            lines.append(templates.fill("video-reference-opening", index=i))
        elif ref.get("purpose") == "subject":
            lines.append(
                templates.fill(
                    "video-reference-subject", index=i, subject=ref.get("covers_text") or "the introduced subject"
                )
            )
        else:
            lines.append(
                templates.fill(
                    "video-reference-region", index=i, region=ref.get("covers_text") or "the depicted region"
                )
            )
    return lines


def append_repair(
    previous: str,
    *,
    input_policy: str,
    budget: dict,
    repair="",
    route_note="",
    previous_images=(),
    references=(),
    gt=None,
    templates=None,
    strategy=None,
    opening="",
    add_gt=False,
):
    """Append new references and corrections without rewriting the previous prompt.

    Keep image indices stable and record which repeated sentences were removed.
    Return the updated prompt, image list and appended blocks.
    """
    templates = templates or CURRENT
    require(
        len(route_note) <= budget["route_note_chars"],
        f"Route note has {len(route_note)} characters; its allowance is {budget['route_note_chars']}",
    )
    require(
        len(repair) <= budget["repair_chars"],
        f"Repair requirement has {len(repair)} characters; its allowance is {budget['repair_chars']}",
    )
    if input_policy == "proxy_only":
        require(not previous, "A proxy-only attempt carries no text")
        return "", [], []
    images, appended = list(previous_images), []
    fresh = [r for r in references if r["path"] not in images]
    if input_policy == "adaptive":
        require(strategy, "An adaptive repair needs the run's frozen input strategy")
        require(
            len(repair) <= strategy["repair_chars"],
            f"Repair requirement has {len(repair)} characters; the adaptive allowance is {strategy['repair_chars']}",
        )
        if (fresh or add_gt) and not images:
            require(opening, "An adaptive repair that adds the first images needs the case's short caption")
            appended.append({"kind": "short_caption", "text": opening})
            images.append(str(gt))
    elif input_policy == "short_caption" and (fresh or add_gt) and not images:
        appended.append({"kind": "gt", "text": templates.fill("video-short-gt")})
        images.append(str(gt))

    appended += [{"kind": "reference", "text": line} for line in reference_lines(fresh, len(images) + 1, templates)]
    images += [r["path"] for r in fresh]
    for kind, text in (("route_note", route_note), ("repair", repair)):
        kept, dropped = fresh_sentences(text, previous) if text else ("", 0)
        if not kept:
            continue
        appended.append(
            {
                "kind": kind,
                "text": templates.fill("video-repair", feedback=kept) if kind == "repair" else kept,
                **({"dropped": dropped} if dropped else {}),
            }
        )
    # A first adaptive repair can introduce the caption for a proxy-only attempt.
    prefix = [] if input_policy == "adaptive" and not previous else [previous]
    prompt = "\n".join(prefix + [a["text"] for a in appended])
    if input_policy == "adaptive":
        check_input_text(prompt, strategy)
    elif input_policy == "short_caption":
        require(len(prompt) <= SHORT_CAPTION_LIMIT, "Short VIDEO caption exceeds its allowance")
    check_budget(prompt, budget)
    return prompt, images, appended


def with_references(body, references, feedback="", *, input_policy, templates=None, strategy=None):
    """A first VIDEO prompt on a frozen body: the body verbatim, one line per image, then the feedback.

    When reference images condition the first VIDEO, the IMAGE request froze `body` (the caption
    composed without references); the VIDEO adds to it instead of recomposing. Images are
    numbered after the original GT (`<Picture 1>`). `adaptive` uses the short-text limits of the
    run's frozen `strategy`.
    """
    templates = templates or CURRENT
    require(input_policy in ("gt_full_caption", "short_caption", "adaptive"), f"No reference text for {input_policy}")
    short = input_policy in ("short_caption", "adaptive")
    text_limit, feedback_limit = (
        (strategy["video_body_chars"], strategy["repair_chars"])
        if input_policy == "adaptive"
        else (SHORT_CAPTION_LIMIT, FEEDBACK_LIMIT)
    )
    parts = [body] + reference_lines(references, 2, templates)
    if feedback:
        if short:
            require(len(feedback) <= feedback_limit, "Repair feedback exceeds the short-caption allowance")
        parts.append(templates.fill("video-repair", feedback=feedback))
    text = "\n".join(p for p in parts if p)
    require(text.startswith(body), "The frozen VIDEO body must stay verbatim")
    if short:
        require(
            len(text) <= text_limit, f"Short VIDEO caption has {len(text)} characters; its allowance is {text_limit}"
        )
    return text


def video_full(scene, case, duration, references=(), feedback="", *, templates=None):
    """Compose the visible narrative, camera path and appearance constraints."""
    st = SceneText(scene, templates)
    # One author for the visible narrative. Proxy execution records and older auxiliary
    # prose remain available for construction/review, but are not extra VIDEO paragraphs.
    story = case.get("description", "").strip() or "\n".join(case.get("event_video_prompts", []))
    narrative = (
        action_text(st, case)
        if case.get("subject")
        else st.templates.fill("video-action", action=story)
        if story
        else joint_events(st, case)
    )
    opening = st.templates.get("generation/video-opening")
    values = {"duration": f"{duration:g}", "scene": st.scene_name()}
    if "shot" in opening.fields():
        values["shot"] = ""
    environment = ""
    if case.get("video_shot"):
        from ..contracts.video_shot import environment_text

        environment = environment_text(case["video_shot"])
    parts = [
        opening.fill(**values),
        st.templates.fill("video-inputs"),
        *_motion_text(st, case),
        narrative,
        camera_text(st, case) if case.get("camera") else "",
        environment,
        _constraints(case),
        st.templates.fill("video-closing"),
        *reference_lines(references, 2, st.templates),
    ]
    if feedback:
        parts.append(st.templates.fill("video-repair", feedback=feedback))
    return "\n".join(p for p in parts if p)


def video_short(
    scene,
    case,
    duration,
    references=(),
    feedback="",
    *,
    with_gt=True,
    construction_video="",
    templates=None,
    limit=SHORT_CAPTION_LIMIT,
    feedback_limit=FEEDBACK_LIMIT,
    brief=False,
):
    """The short VIDEO caption of a scene-adapted renderer: the proxy decides, the text only reminds."""
    st = SceneText(scene, templates)
    parts = [st.templates.fill("video-short", duration=f"{duration:g}")]
    if brief:
        if case.get("video_shot"):
            from ..contracts.video_shot import validate

            intent = validate(case["video_shot"])["summary"]
        else:
            intent = case.get("description", "")
        parts.append("Scene: " + st.scene_name())
        if intent.strip():
            parts.append("Shot objective: " + intent.strip())
    else:
        parts += _motion_text(st, case, short=True)
    if with_gt:
        parts.append(st.templates.fill("video-short-gt"))
    parts += reference_lines(references, 2 if with_gt else 1, st.templates)
    if not brief:
        kinds = _subject_kinds(case)
        if case.get("subject") or kinds:
            name = st.subject_name(case["subject"]) if case.get("subject") else _series(kinds)
            parts.append(st.templates.fill("video-short-subject", subject="the " + name))
        elif new_entities(case, scene.world):
            parts.append(st.templates.fill("video-short-new-objects"))
        if construction_video:
            parts.append(construction_video)
        if case.get("video_shot"):
            from ..contracts.video_shot import environment_text, validate

            context = validate(case["video_shot"])
            parts += ["Shot objective: " + context["summary"], environment_text(context)]
    if feedback:
        require(len(feedback) <= feedback_limit, "Repair feedback exceeds the short-caption allowance")
        parts.append(st.templates.fill("video-repair", feedback=feedback))
    text = "\n".join(parts)
    require(len(text) <= limit, f"Short VIDEO caption has {len(text)} characters; its allowance is {limit}")
    return text


def _joints_in_frame(st, case, shown) -> dict:
    """The case's joint tracks whose moving entities belong to a structure shown in the frame."""
    prefixes = set(shown)
    for structure in st.sem.get("salient_structures", []):
        if structure["id"] in shown:
            prefixes |= set(structure.get("entities", []))
    keep = {}
    for name, track in case.get("joints", {}).items():
        members = st.world.get("joints", {}).get(name, {}).get("members", [])
        if name in shown or any(m.startswith(p) or m.split("/")[0] == p for m in members for p in prefixes):
            keep[name] = track
    return keep


def reference_image_prompt(scene, case, selection, feedback="", *, subject_source=False, templates=None):
    """The prompt of a reference IMAGE: only what the selected frame shows.

    Inputs are ordered [target proxy frame, original GT, (subject-only source)]; the template says
    which image decides composition and which decides appearance. Image 1 itself shows what is in
    view, so no structure is listed; the scene's inventory and the case route are left out, so
    nothing outside the frame is invited into it.
    """
    st = SceneText(scene, templates)
    frames = scene.spec["proxy"]["frames"]
    fraction = selection["frame"] / max(frames - 1, 1)
    labels = (
        list(subject_source)
        if isinstance(subject_source, (list, tuple))
        else (["the subject"] if subject_source else [])
    )
    source = ""
    if labels:
        template = st.templates.get("generation/image-reference-subject-source")
        source = " ".join(template.fill(index=index, subject=label) for index, label in enumerate(labels, 3))
    parts = [st.templates.fill("image-reference", scene=st.scene_name(), subject_source=source)]
    shown = set(selection.get("visible", [])) | set(selection.get("occluded", []))
    joints = _joints_in_frame(st, case, shown)
    if joints:
        parts.append(joint_events(st, {**case, "joints": joints}, fraction))
    subject = case.get("subject")
    if subject and (
        selection["purpose"] == "subject"
        or str(subject) in shown
        or shown & {e["id"] for e in case.get("additions", [])}
    ):
        parts.append(subject_text(st, case, still=True, pose_image=1))
        parts.append(st.templates.fill("image-reference-subject", subject=st.subject_name(subject)))
    elif _subject_kinds(case):
        parts.append(
            st.templates.fill("image-reference-subject", subject=_series(_subject_kinds(case)).replace(" and ", " or "))
        )
    if feedback:
        parts.append(st.templates.fill("image-repair", feedback=feedback))
    return "\n".join(p for p in parts if p)


def scene_image_prompt(environment: str, style: str, subject: str, camera: str, *, templates=None) -> str:
    """Compose the first-frame prompt for a scene described in text."""
    return (templates or CURRENT).fill(
        "scene-image", environment=environment, style=style, subject=subject, camera=camera
    )


def new_entities(case, world):
    """Return geometry owned by explicitly introduced subjects."""
    from ..contracts.content import read as read_content

    content = read_content(case, world)
    members = {eid for subject in content["introduced_subjects"] for eid in subject["entities"]}
    return [e for e in case.get("additions", []) if e["id"] in members]
