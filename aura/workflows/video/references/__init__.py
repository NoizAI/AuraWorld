"""Store approved scene references for reuse across cases.

Only whole-image PASS sources can enter the library. Keep subject images
with their cases. Match the world, GT, image review policy, entity states
and camera view, then require a scoped review for the destination case.
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from ....core import (artifact, digest, file_lock, identifier, now, read, require, seal, sealed, sha256_file, verify,
                    write, write_new)
from ....core.paths import data_root
from ....contracts import image_review_digest

ENTRY_SCHEMA = "worldharness-reference-entry-v1"
CHOICE_SCHEMA = "worldharness-reference-choice-v1"
# Scene content a shared reference may show: fixed structure,
# layout, scene content seen through an opening, scene materials and states.
SCENE_KINDS = ("structure", "layout", "opening_exterior", "material", "state")
# `defect_region` comes from the reviewer's evidence. Subject images remain case-bound.
PURPOSES = ("region", "opening_view", "defect_region")
SUBJECT_KINDS = ("subject", "human", "concept", "subject_revision")
# Default view tolerance; a scene may set `review.json` repair.reference_view {angle_degrees, eye_ratio}.
VIEW_TOLERANCE = {"angle_degrees": 20.0, "eye_ratio": 0.25}


def library_root(root=None) -> Path:
    return Path(root) if root is not None else data_root() / "references"


def _ids(values, label):
    require(isinstance(values, (list, tuple)) and values and all(isinstance(v, str) and v for v in values)
            and len(set(values)) == len(values), f"{label} must be a non-empty list of distinct names")
    return list(values)


def _round(value):
    if isinstance(value, float):
        return round(value, 6) + 0.0
    if isinstance(value, (list, tuple)):
        return [_round(v) for v in value]
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    return value


def _state(world, case, fraction, entities):
    from ....world.geometry import state_at
    state = state_at(world, case, fraction)
    return _round(state["camera"]), {name: _round(state["objects"][name]) for name in entities}


def _crop_pixels(image_path, box):
    from PIL import Image
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        if box is not None:
            left, top, right, bottom = box
            require(all(type(v) is int for v in box) and 0 <= left < right <= rgb.width
                    and 0 <= top < bottom <= rgb.height, f"crop_box {box} is outside the {rgb.size} image")
            rgb = rgb.crop((left, top, right, bottom))
        return rgb.size, hashlib.sha256(rgb.tobytes()).hexdigest()


def _review(run_root, token, *, image_sha256, stage="IMAGE"):
    """A submitted PASS review whose reviewed artifact is exactly `image_sha256` (read from files)."""
    identifier(token)
    folder = run_root / "reviews" / token
    require((folder / "outcome.json").is_file(), f"Review {token} has no outcome")
    outcome = read(folder / "outcome.json")
    require(outcome.get("status") == "SUBMITTED", f"Review {token} is {outcome.get('status')}, not a submitted review")
    assignment = sealed(read(folder / "assignment.json"))
    result = read(folder / "result.json")
    require(assignment["stage"] == stage, f"Review {token} is a {assignment['stage']} review, not {stage}")
    require(result["verdict"] == "PASS" and outcome.get("verdict") == "PASS"
            and all(v == "PASS" for v in result["checks"].values()),
            f"Review {token} is {result['verdict']}; only a PASS image enters the library")
    require(assignment["artifact"]["sha256"] == image_sha256,
            f"Review {token} did not review this image (artifact hash differs)")
    return assignment, {"token": token, "verdict": "PASS", "stage": stage,
                        "assignment": artifact(folder / "assignment.json"), "result": artifact(folder / "result.json"),
                        "outcome": artifact(folder / "outcome.json"), "reviewer": assignment.get("reviewer"),
                        "policy_id": assignment["policy_id"]}


def _known_names(scene_root):
    semantics = read(scene_root / "semantics.json")
    world = read(scene_root / "world.json")
    names = {s["id"] for s in semantics.get("salient_structures", [])}
    names |= set(semantics.get("region_names", {})) | set(world.get("joints", {}))
    names |= {r["id"] if isinstance(r, dict) else r for r in semantics.get("backdrop_regions", [])}
    return names | {e["id"] for e in world["entities"]}


def _structure_aliases(scene_root) -> dict:
    """Map normalized structure names, labels and entity IDs to their canonical IDs."""
    semantics = read(scene_root / "semantics.json")

    def norm(text):
        return " ".join(re.findall(r"[a-z0-9]+", str(text).lower().replace("_", " ")))

    names = {}
    for entry in semantics.get("salient_structures", []):
        for name in (entry.get("id"), entry.get("label")):
            if isinstance(name, str) and name.strip():
                names.setdefault(norm(name), entry["id"])
    for name in _known_names(scene_root):
        names.setdefault(norm(name), name)
    return names


def _match_structure(structure: str, names: dict):
    """The longest scene name whose words appear in `structure` (in order), or None."""
    words = structure.split()
    best = None
    for name, canonical in names.items():
        parts = name.split()
        if not parts or len(name) < 4:
            continue                     # one- or two-letter ids would match any word
        span = len(parts)
        for start in range(len(words) - span + 1):
            if words[start:start + span] == parts:
                if best is None or len(name) > len(best[0]):
                    best = (name, canonical)
                break
    return best[1] if best else None


def defect_signature(scene_root, defect, *, structure_free=()) -> dict:
    """Index defects by error type and structure.

    Prefer the declared structure ID, then the longest matching scene name,
    then the normalized description. Structure-free types use only the error type.
    """
    require(isinstance(defect, dict) and isinstance(defect.get("error_type"), str) and defect["error_type"].strip(),
            "A library defect signature needs the defect's error_type")
    raw = defect.get("structure") or defect.get("check") or ""
    structure = " ".join(re.findall(r"[a-z0-9]+", str(raw).lower().replace("_", " "))) or "unnamed"
    if defect["error_type"] in set(structure_free):
        return {"key": defect["error_type"], "error_type": defect["error_type"], "structure": structure,
                "structure_id": None, "check": defect.get("check")}
    declared = defect.get("structure_id")
    if isinstance(declared, str) and declared.strip():
        resolved = declared
    else:
        resolved = _match_structure(structure, _structure_aliases(scene_root))
    return {"key": f"{defect['error_type']}|{resolved or structure}", "error_type": defect["error_type"],
            "structure": structure, "structure_id": resolved, "check": defect.get("check")}


def _case_subjects(case):
    """Ids of what the case introduces that the GT world does not have (subject, additions)."""
    subject = case.get("subject")
    ids = {e["id"] for e in case.get("additions", [])} | {e.get("parent") for e in case.get("additions", [])
                                                          if e.get("parent")}
    if isinstance(subject, str):
        ids.add(subject)
    elif isinstance(subject, dict):
        ids |= {subject[k] for k in ("id", "kind") if isinstance(subject.get(k), str)}
    return ids


def add(run_root, *, call_id, review, kind, covers, entities, actor, purpose=None, frame=None, view_label=None,
        crop_image=None, crop_box=None, scoped_review=None, defect=None, root=None) -> dict:
    """Admit one whole-image-PASS scene reference from a run's IMAGE call. Returns the sealed entry.

    `defect` (optional): the reviewer defect this image was made for (`error_type`, `structure`,
    `check`). It is stored as the entry's library key (`defect_signature`). Multiple reviewed
    views may share that key; image/review identity still prevents duplicate admission.
    """
    run_root = Path(run_root).resolve(strict=True)
    config = sealed(read(run_root / "run.json"))
    require(actor, "Adding a library reference needs an actor")
    # Subject-type images never enter the shared library.
    require(kind not in SUBJECT_KINDS, f"Subject-type image ({kind}) stays with its case; it is not a library image")
    require(kind in SCENE_KINDS, f"Unknown reference kind {kind!r}; library kinds are {SCENE_KINDS}")
    covers, entities = _ids(covers, "covers"), _ids(entities, "entities")
    hit = sorted(set(covers) & set(SUBJECT_KINDS))
    require(not hit, f"Reference covers subject-type content {hit}; it stays with its case")

    folder = run_root / "calls" / identifier(call_id)
    request = read(folder / "request.json")
    require(request.get("stage") == "IMAGE", f"Call {call_id} is not an IMAGE call")
    purpose = purpose or request.get("purpose")
    require(purpose not in SUBJECT_KINDS, f"Subject-type image ({purpose}) stays with its case")
    require(purpose in PURPOSES, f"Reference purpose must be one of {PURPOSES}, got {purpose!r}")
    receipt = read(folder / "provider-receipt.json")
    require(receipt.get("status", "SUCCEEDED") == "SUCCEEDED", f"Call {call_id} did not succeed")
    source_image = verify(receipt["image"])
    source_binding = artifact(source_image)
    retracted = read(run_root / 'state.json').get('retracted_references', {})
    require(source_binding['sha256'] not in retracted, 'Source image was retracted; it cannot enter the library')
    assignment, review_record = _review(run_root, review, image_sha256=source_binding["sha256"])
    # The review must have been made under the policy this run froze.
    require(assignment["policy_id"] == config["policy"]["id"],
            f"Review {review} used policy {assignment['policy_id']!r}, the run froze {config['policy']['id']!r}")
    review_record["policy_sha256"] = digest(config["policy"])
    # Keep the full policy hash for provenance. Selection compares only the image review fields.
    review_record["image_policy_sha256"] = image_review_digest(config["policy"])

    scene_root = run_root / "inputs" / "scene"
    world = read(scene_root / "world.json")
    scene_id = config["scene"]["scene_id"]
    files = config["scene"]["files"]
    gt_name = read(scene_root / "scene.json").get("reference")
    require(gt_name in files, "The source run has no frozen GT photograph")
    known = _known_names(scene_root)
    unknown = sorted(set(covers) - known)
    require(not unknown, f"covers names {unknown} that are not GT-scene structures or regions")
    world_ids = {e["id"] for e in world["entities"]}
    foreign = sorted(set(entities) - world_ids)
    require(not foreign, f"entities {foreign} are not part of the frozen GT world (case additions stay with the case)")
    case_id = request["case_id"]
    case = read(run_root / "cases" / case_id / "case.json")
    subjects = _case_subjects(case)
    named = sorted((set(covers) | set(entities)) & subjects)
    require(not named, f"Reference names {named}, which case {case_id} introduced; it stays with the case")

    frame = request.get("frame") if frame is None else frame
    frames = config["proxy"]["frames"]
    require(type(frame) is int and 0 <= frame < frames, f"Source proxy frame must be in [0, {frames})")
    fraction = frame / (frames - 1)
    camera, states = _state(world, case, fraction, entities)
    # A case subject present at the source frame may be in the picture. Unless the IMAGE request
    # records what is visible (the `visible` field) and that excludes every subject, it stays with the case.
    from ....world.geometry import state_at
    present = sorted(name for name, o in state_at(world, case, fraction)["objects"].items()
                     if name in subjects and o["exists"])
    visible = request.get("visible")
    require(not present or (isinstance(visible, list) and not set(visible) & subjects),
            f"Case {case_id} has {present} at frame {frame} and the request does not record them as not visible; "
            "a subject image stays with its case")

    image = source_binding
    pixels_box = None
    scoped = None
    if crop_box is not None or crop_image is not None:
        require(crop_box is not None and crop_image is not None and scoped_review,
                "A crop needs the crop image, its crop_box and a scoped review")
        crop_box = [int(v) for v in crop_box]
        crop_path = Path(crop_image).resolve(strict=True)
        require(crop_path.is_relative_to(run_root), "The crop image must be a file of the source run")
        image = artifact(crop_path)
        size, pixels = _crop_pixels(crop_path, None)
        expected_size, expected = _crop_pixels(source_image, crop_box)
        require(size == expected_size and pixels == expected,
                "The crop image's pixels are not exactly the source image inside crop_box")
        _, scoped = _review(run_root, scoped_review, image_sha256=image["sha256"])
        pixels_box = crop_box
    size, pixels = _crop_pixels(source_image, pixels_box)

    signature = None
    if defect is not None:
        signature = defect_signature(scene_root, defect)
    body = {"schema": ENTRY_SCHEMA, "scene_id": scene_id, "kind": kind, "purpose": purpose,
            "covers": covers, "entities": entities,
            "view": {"frame": frame, "fraction": _round(fraction), "camera": camera, "label": view_label},
            "states": states, "world_sha256": files["world.json"]["sha256"], "gt_sha256": files[gt_name]["sha256"],
            "source": {"run": str(run_root), "run_id": config["id"], "mode": config["mode"], "case_id": case_id,
                       "call_id": call_id, "request": artifact(folder / "request.json"),
                       "receipt": artifact(folder / "provider-receipt.json"),
                       "real_model": bool(receipt.get("real_model", False))},
            "review": review_record, "scoped_review": scoped,
            "image": image, "source_image": source_binding, "crop_box": pixels_box,
            "pixels": {"size": list(size), "sha256": pixels}, "defect": signature}
    entry_id = digest({k: body[k] for k in ("scene_id", "image", "crop_box", "review")})[:16]
    entry = seal({**body, "id": entry_id, "actor": actor, "added_at": now(),
                  "approval_granted": False,
                  "note": "Library membership is not approval for another case: each destination needs its "
                          "own scoped review."})
    target = library_root(root) / identifier(scene_id) / "entries" / f"{entry_id}.json"
    with file_lock(library_root(root) / scene_id / ".lock"):
        require(not target.exists(), f"Reference {entry_id} is already in the library")
        write_new(target, entry)
    return entry


def index(scene_id, *, root=None) -> dict:
    """Group scene entries by defect signature and list entries without a signature under unkeyed."""
    rows, unkeyed = [], []
    for entry in entries(scene_id, root=root):
        defect = entry.get("defect")
        item = summary(entry)
        if defect:
            rows.append({**item, "key": defect["key"], "error_type": defect["error_type"],
                         "structure": defect.get("structure"), "structure_id": defect.get("structure_id")})
        else:
            unkeyed.append(item)
    rows.sort(key=lambda r: (r["error_type"], r["key"]))
    return {"schema": "worldharness-reference-index-v1", "scene_id": scene_id,
            "keys": {r["key"]: r for r in rows},
            "views_by_key": {key: [r for r in rows if r["key"] == key] for key in {r["key"] for r in rows}}, "entries": rows, "unkeyed": unkeyed,
            "count": len(rows) + len(unkeyed)}


def entries(scene_id=None, *, root=None) -> list:
    base = library_root(root)
    scenes = [identifier(scene_id)] if scene_id else sorted(p.name for p in base.iterdir() if p.is_dir()) \
        if base.is_dir() else []
    out = []
    for scene in scenes:
        out += [read(p) for p in sorted((base / scene / "entries").glob("*.json"))]
    return out


def get(entry_id, *, scene_id=None, root=None) -> dict:
    found = [e for e in entries(scene_id, root=root) if e.get("id") == entry_id]
    require(len(found) == 1, f"No library reference {entry_id}")
    return found[0]


def check(entry) -> list:
    """Problems that invalidate an entry (empty when it is still valid): seal, bytes, pixels, reviews."""
    problems = []
    try:
        sealed(entry)
    except Exception as error:  # noqa: BLE001 - reported as a problem
        return [str(error)]
    source_state = Path(entry['source']['run']) / 'state.json'
    if source_state.is_file():
        try:
            retracted = read(source_state).get('retracted_references', {})
            if any(entry[k]['sha256'] in retracted for k in ('image', 'source_image')):
                problems.append('source image was retracted; historical PASS is not current eligibility')
        except Exception as error:
            problems.append('source retractions could not be checked: ' + str(error))
    bindings = [entry["image"], entry["source_image"], entry["source"]["request"], entry["source"]["receipt"],
                entry["review"]["assignment"], entry["review"]["result"], entry["review"]["outcome"]]
    if entry.get("scoped_review"):
        bindings += [entry["scoped_review"][k] for k in ("assignment", "result", "outcome")]
    for binding in bindings:
        try:
            verify(binding)
        except Exception as error:  # noqa: BLE001
            problems.append(str(error))
    if not problems:
        size, pixels = _crop_pixels(entry["source_image"]["path"], entry["crop_box"])
        if [*size] != entry["pixels"]["size"] or pixels != entry["pixels"]["sha256"]:
            problems.append("pixels inside crop_box changed")
        if entry["crop_box"] is not None:
            size, pixels = _crop_pixels(entry["image"]["path"], None)
            if pixels != entry["pixels"]["sha256"]:
                problems.append("crop image pixels differ from the bound crop")
    return problems


def summary(entry) -> dict:
    return {"id": entry["id"], "scene_id": entry["scene_id"], "kind": entry["kind"], "purpose": entry["purpose"],
            "covers": entry["covers"], "entities": entry["entities"], "frame": entry["view"]["frame"],
            "view": entry["view"].get("label"), "crop_box": entry["crop_box"],
            "policy_id": entry["review"]["policy_id"], "source": f"{entry['source']['run_id']}/{entry['source']['call_id']}",
            "real_model": entry["source"]["real_model"], "image_sha256": entry["image"]["sha256"]}


def _forward(camera):
    eye, target = camera["eye"], camera["target"]
    vector = [t - e for e, t in zip(eye, target)]
    length = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / length for v in vector], length


def view_distance(a, b) -> dict:
    """Angle between the view directions (degrees) and eye distance relative to `a`'s eye-target distance."""
    fa, la = _forward(a)
    fb, _ = _forward(b)
    cosine = max(-1.0, min(1.0, sum(x * y for x, y in zip(fa, fb))))
    eye = math.sqrt(sum((x - y) ** 2 for x, y in zip(a["eye"], b["eye"])))
    return {"angle_degrees": math.degrees(math.acos(cosine)), "eye_ratio": eye / la}


def _entry_image_policy(entry) -> str | None:
    """Return the image review digest. An absent digest makes an entry ineligible."""
    return (entry.get("review") or {}).get("image_policy_sha256")


def _destination(run):
    files = getattr(run, "scene_files", run.config["scene"]["files"])
    gt = run.scene.spec.get("video_reference") or run.scene.spec.get("reference")   # the GT the run is given
    return {"scene_id": run.config["scene"]["scene_id"], "world_sha256": files["world.json"]["sha256"],
            "gt_sha256": files[gt]["sha256"] if gt in files else None,
            "policy_sha256": digest(run.config["policy"]),
            "image_policy_sha256": image_review_digest(run.config["policy"]),
            "policy_id": run.config["policy"]["id"], "mode": run.config["mode"]}


def select(run, case_id, *, structures=None, exclude_sha256=(), defect=None, defect_structure_free=(),
           root=None) -> dict:
    """Rank compatible views, preferring matches to the defect signature.

    Require coverage of all requested structures and skip excluded image hashes.
    Every candidate still needs destination review.
    """
    dest = _destination(run)
    case = run.case(case_id)
    world = run.scene.world
    frames = run.config["proxy"]["frames"]
    tolerance = {**VIEW_TOLERANCE, **run.scene.review.get("repair", {}).get("reference_view", {})}
    wanted = defect_signature(run.scene.root, defect, structure_free=defect_structure_free)["key"] \
        if defect else None
    candidates, skipped = [], []
    for entry in entries(dest["scene_id"], root=root):
        reason = None
        problems = check(entry)
        if problems:
            reason = "invalid: " + "; ".join(problems)[:300]
        elif entry["world_sha256"] != dest["world_sha256"] or entry["gt_sha256"] != dest["gt_sha256"]:
            reason = "world or GT differs from the destination run"
        elif _entry_image_policy(entry) != dest["image_policy_sha256"]:
            reason = ("reviewed under another policy (its image-review fields differ); needs a new review "
                      "under the destination's frozen policy")
        elif dest["mode"] != "fixture" and (entry["source"]["mode"] == "fixture" or not entry["source"]["real_model"]):
            reason = "fixture image; never used by a production run"
        elif structures and not set(structures) <= set(entry["covers"]):
            reason = "does not cover the requested structures"
        elif entry["image"]["sha256"] in set(exclude_sha256):
            reason = "already used on the attempt that is still REWORK"
        elif not set(entry["entities"]) <= {e["id"] for e in world["entities"]}:
            reason = "includes entities the destination world does not have"
        if reason:
            skipped.append({"entry": entry["id"], "reason": reason})
            continue
        best = None
        for frame in range(frames):
            camera, states = _state(world, case, frame / (frames - 1), entry["entities"])
            if states != entry["states"]:
                continue
            distance = view_distance(entry["view"]["camera"], camera)
            if distance["angle_degrees"] > tolerance["angle_degrees"] or distance["eye_ratio"] > tolerance["eye_ratio"]:
                continue
            score = distance["angle_degrees"] / tolerance["angle_degrees"] + distance["eye_ratio"] / tolerance["eye_ratio"]
            if best is None or score < best["score"]:
                best = {"frame": frame, "score": round(score, 6), "distance": _round(distance)}
        if best is None:
            skipped.append({"entry": entry["id"], "reason": "no destination frame with the same structure state "
                                                            "and a close view"})
            continue
        entry_key = (entry.get("defect") or {}).get("key")
        matched_by = "defect" if wanted and entry_key == wanted else "view"
        candidates.append({"entry": entry["id"], "entry_sha256": entry["sha256"], "image": entry["image"],
                           "crop_box": entry["crop_box"], "covers": entry["covers"], "entities": entry["entities"],
                           "source_frame": entry["view"]["frame"], "destination_frame": best["frame"],
                           "view_distance": best["distance"], "score": best["score"],
                           "matched_by": matched_by, "defect_key": entry_key,
                           "status": "CANDIDATE_REQUIRES_DESTINATION_REVIEW", "approval_granted": False})
    candidates.sort(key=lambda c: (c["matched_by"] != "defect", c["score"], c["entry"]))
    return {"schema": CHOICE_SCHEMA, "case_id": case_id, "destination": dest, "structures": structures,
            "defect_key": wanted, "candidates": candidates, "skipped": skipped,
            "action": "SCOPED_REVIEW_LIBRARY_REFERENCE" if candidates else "GENERATE_REFERENCE",
            "approval_granted": False, "model_sends_added": 0, "at": now()}


def choose_for_repair(run, case_id, attempt, *, defect=None, defect_structure_free=(), root=None) -> dict:
    """Record a candidate for scoped review or propose generating a new reference.

    Exclude images already used in this REWORK attempt. Selection spends no IMAGE budget.
    """
    request = read(run.root / attempt["request"]["path"]) if attempt.get("request") else {}
    used = set()
    for ref in request.get("references", []):
        if not isinstance(ref, dict):
            continue
        sha = ref.get("sha256") or (ref.get("image") or {}).get("sha256")
        if not sha and ref.get("path") and Path(ref["path"]).is_file():
            sha = sha256_file(ref["path"])
        used.add(sha)
    choice = select(run, case_id, exclude_sha256=used - {None}, defect=defect,
                    defect_structure_free=defect_structure_free, root=root)
    folder = run.root / "repairs" / f"{case_id}-{attempt['id']}"
    write(folder / "reference-choice.json", choice)
    record = {"choice": artifact(folder / "reference-choice.json", run.root), "action": choice["action"]}
    if defect:
        record["defect"] = {k: defect.get(k) for k in ("structure", "structure_id", "video_frame", "proxy_frame",
                                                       "error_type", "check", "reason", "region")}
    if choice["candidates"]:
        top = choice["candidates"][0]
        record.update(source="library", entry=top["entry"], entry_sha256=top["entry_sha256"], image=top["image"],
                      crop_box=top["crop_box"], destination_frame=top["destination_frame"],
                      matched_by=top["matched_by"], requires_scoped_review=True)
    else:
        record.update(source="generate", requires_image_budget=True,
                      reason="no compatible library reference" if not used else
                      "library references already used on this REWORK attempt, or none compatible")
    return record
