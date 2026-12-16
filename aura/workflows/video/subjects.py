"""Manage subject concepts, proxy revisions and approval before VIDEO generation.

A concept supplies appearance and scale for modeling only. The case retains
its motion tracks. A REBUILD_PROXY finding also permits a revision without
a concept. An approved revision must still match the case's proxy binding.

A revision package contains case.json, the rendered proxy and its checks,
and subject.json with the world digest, subject root and part roles.
Optional dimensions and a concept_box in image pixels are checked against
the rebuilt geometry. The independent INPUT review precedes operator approval.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np

from ...core import (artifact, digest, identifier, now, read, require, seal, sealed, sha256_file, verify, write,
                    write_new)
from ...core import ledger

SUBJECT_STATUS = "SUBJECT_REVISION"
CONCEPT_TEMPLATE = "generation/subject-concept"
CONCEPT_PURPOSE = "concept"
MAX_CONCEPTS = 3
ROLES = ("body", "head", "neck", "limb", "tail", "appendage", "support", "carried", "other")
UNITS = "scene_units"
SUPPORT_TOLERANCE = 0.02
CONTACT_TOLERANCE = 0.01
# Case fields a revision may change besides the subject's own additions.
DESCRIPTIVE = {"description", "title", "subject_metadata", "review_focus", "fingerprint"}
PACKAGE_FILES = (("case", "case.json"), ("proxy", "proxy.mp4"), ("trace", "trace.json"),
                 ("controls", "controls.json"), ("proxy_check", "proxy-check.json"),
                 ("proxy_sheet", "proxy-sheet.jpg"))
MODELING_SCHEMA = "worldharness-modeling-review-v1"
MODELING_CHECKS = ("identity", "anatomy", "connected_parts", "pose", "appendages", "modeling_scope")
EXCLUDED = ("background", "room_scale", "camera", "material_fields", "spatial_placement", "real_world_units")
EXCLUDED_CLAIMS = dict.fromkeys(EXCLUDED, "EXCLUDED")

MODELING_SCOPE = (
    "Subject concept for modeling only. A whole-image PASS of this image authorizes rebuilding the "
    "subject's proxy; it is not an approved VIDEO reference, not a first frame and not a scale "
    "calibration. The rebuilt subject proxy is reviewed again and shown to the user before any video.")
REVISION_SCOPE = (
    "Revised subject proxy. Only the declared subject changed; world, camera, joints and controls are "
    "unchanged. Dimensions are scene units measured from the proxy geometry, not real-world units. "
    "The concept image (if any) and any anatomy-only evidence are modeling sources, not VIDEO references.")


def _record(state, case_id):
    return state.setdefault("subjects", {}).get(case_id)


def _no_video(row, case_id):
    require(not any(a["stage"] == "VIDEO" for a in row["attempts"]),
            f"{case_id} already has VIDEO attempts; a subject revision applies before the first video "
            "(revise a generated case in a new run)")


def _open(state, case_id, store, reason):
    """Enter the subject flow: the case leaves the generation queue until an approved revision."""
    row = state["cases"][case_id]
    _no_video(row, case_id)
    subjects = state.setdefault("subjects", {})
    record = subjects.setdefault(case_id, {"concepts": [], "revisions": [], "decisions": [], "approved": None,
                                           "opened_at": now(), "opened_by": reason,
                                           "previous_status": row["status"]})
    record.setdefault("original_bindings", deepcopy(row.get("bindings", {})))
    if row["status"] != SUBJECT_STATUS:
        record["previous_status"] = row["status"]
        row["status"] = SUBJECT_STATUS
        record["approved"] = None
        store.event(state, "SUBJECT_REVISION_OPEN", case_id=case_id, reason=reason)
    return record


def rebuild_mark(row):
    """Find the case's REBUILD_PROXY finding in its reference stop, explicit mark or image attempts."""
    stop = row.get("reference_stop") or {}
    if stop.get("reason") == "REBUILD_PROXY":
        return {"attempt": stop.get("attempt"), "review": stop.get("review"),
                "subject_alignment_action": "REBUILD_PROXY"}
    mark = row.get("rebuild_proxy")
    if mark:
        return mark if isinstance(mark, dict) else {"marked": True}
    for attempt in reversed(row.get("images", []) + row.get("attempts", [])):
        if attempt.get("subject_alignment_action") == "REBUILD_PROXY":
            return {"attempt": attempt.get("id"), "review": attempt.get("review"),
                    "subject_alignment_action": "REBUILD_PROXY"}
    return None


def _concept_hashes(state):
    return {c["output"]["sha256"] for record in state.get("subjects", {}).values()
            for c in record["concepts"] if c.get("output")}


def require_ready(run, case_id, references=()):
    """Block pending subject revisions and modeling-only references before VIDEO generation.

    An approved revision must still match the proxy bound to this case.
    """
    state = run.store.snapshot()
    row = state["cases"][case_id]
    record = _record(state, case_id)
    concepts = _concept_hashes(state)
    for ref in references:
        ref = ref if isinstance(ref, dict) else {}
        require(not (ref.get("authorizes") == "modeling" or ref.get("purpose") == CONCEPT_PURPOSE
                     or ref.get("kind") in (CONCEPT_PURPOSE, "subject_revision")
                     or ref.get("video_reference_approved") is False),
                f"Reference {ref.get('path')} is a modeling-only subject concept, not a VIDEO reference")
        path = ref.get("path")
        if path and Path(path).is_file():
            require(sha256_file(path) not in concepts,
                    f"Reference {path} is a subject concept image (modeling only), not a VIDEO reference")
    mark = rebuild_mark(row)
    if record is None:
        require(not mark, f"{case_id} is marked REBUILD_PROXY by its subject reference review; "
                          "run `aw run subject-revision` and the user's subject gate first")
        return True
    approved = record.get("approved")
    require(approved and row["status"] != SUBJECT_STATUS,
            f"{case_id} is under subject revision; VIDEO generation waits for the user's approval of the "
            "reviewed revision (`aw run subject-present` / `subject-decide`)")
    revision = next(r for r in record["revisions"] if r["id"] == approved["revision"])
    require(row["bindings"]["proxy"]["sha256"] == revision["package"]["proxy"]["sha256"],
            f"{case_id}: the case proxy is not the approved subject revision")
    verify(row["bindings"]["proxy"], run.root)
    require(not mark or digest(mark) == approved.get("rebuild_mark"),
            f"{case_id} was marked REBUILD_PROXY after its approved revision; revise it again")
    return True


def current(root, case_id):
    """The approved revision of a case as `{case, proxy, visibility, ...}` bindings, or None.

    Read from `subjects/<case>/current.json`, written when the user approves a revision, so
    `Run.case` and `Run._visibility` can follow it without taking the state lock.
    """
    path = Path(root) / "subjects" / identifier(case_id) / "current.json"
    return read(path) if path.is_file() else None


def _descendants(additions, root):
    ids = [e["id"] for e in additions]
    require(len(ids) == len(set(ids)), "Case additions repeat an entity id")
    chosen = {root}
    while True:
        grown = chosen | {e["id"] for e in additions if e.get("parent") in chosen}
        if grown == chosen:
            return {i for i in ids if i in chosen}
        chosen = grown


def render_background(run, case, frame, folder, *, size=None):
    """Render a single PNG of the case, including its additions, with the run's frozen proxy settings."""
    from ...world.geometry import state_at
    from ...world.renderer import Renderer
    proxy = run.config["proxy"]
    frames = proxy["frames"]
    require(type(frame) is int and 0 <= frame < frames, f"Target frame must be in [0, {frames})")
    size = list(size or [v * proxy.get("supersample", 1) for v in proxy["size"]])
    with Renderer(run.scene.world, case.get("additions", []), size, near_clip=proxy.get("near_clip", 0.025),
                  far_clip=proxy.get("far_clip", 40.0), probe_radius=proxy.get("camera_probe_radius", 0.06),
                  background=proxy.get("background_rgb")) as renderer:
        image, _ = renderer.render(state_at(run.scene.world, case, frame / (frames - 1)))
    path = Path(folder) / "target.png"
    image.save(path)
    return path


def _bounds(entities):
    from ...world.geometry import rotate
    points = np.concatenate([rotate(e.get("quaternion", [0, 0, 0, 1]), e["vertices"]) + e["position"]
                             for e in entities])
    return points.min(0), points.max(0)


def _box(lo, hi, support):
    extent = (hi - lo)
    return {"length": round(float(max(extent[0], extent[1])), 6), "width": round(float(min(extent[0], extent[1])), 6),
            "height": round(float(extent[2]), 6), "top_above_support": round(float(hi[2] - support), 6)}


def measure(case, subject_root, roles, world, *, floating=False):
    """Measured subject dimensions (scene units) from the case geometry at rest.

    Separate fields: `body`, `back_height` (top of the body parts above the support), `head`,
    `overall.max_height` with the role that reaches it, per-part extents, support contacts and
    the connection graph of the parts. Refuses parts without a role and disconnected parts.
    """
    entities = [e for e in case.get("additions", []) if e["id"] in _descendants(case["additions"], subject_root)]
    require(entities, f"Subject root {subject_root!r} has no parts")
    ids = {e["id"] for e in entities}
    require(isinstance(roles, dict) and set(roles) == ids,
            f"subject.json roles must name exactly the subject's parts {sorted(ids)}")
    require(all(r in ROLES for r in roles.values()), f"Unknown part role; roles are {ROLES}")
    require("body" in roles.values(), "A subject needs at least one part with role `body`")
    support = float(world.get("floor_z", 0.0))
    parts, boxes = {}, {}
    for e in entities:
        lo, hi = _bounds([e])
        boxes[e["id"]] = (lo, hi)
        parts[e["id"]] = {"role": roles[e["id"]], "extent": [round(float(v), 6) for v in hi - lo],
                          "bottom_above_support": round(float(lo[2] - support), 6),
                          "top_above_support": round(float(hi[2] - support), 6)}
    def group(role):
        chosen = [e for e in entities if roles[e["id"]] == role]
        return _box(*_bounds(chosen), support) if chosen else None
    lo, hi = _bounds(entities)
    top_part = max(entities, key=lambda e: boxes[e["id"]][1][2])
    pairs = sorted([a, b] for a in ids for b in ids if a < b
                   and np.all(boxes[a][0] - CONTACT_TOLERANCE <= boxes[b][1])
                   and np.all(boxes[b][0] - CONTACT_TOLERANCE <= boxes[a][1]))
    reached, frontier = {next(iter(sorted(ids)))}, [next(iter(sorted(ids)))]
    while frontier:
        current = frontier.pop()
        for a, b in pairs:
            other = b if a == current else a if b == current else None
            if other and other not in reached:
                reached.add(other)
                frontier.append(other)
    require(reached == ids, f"Subject parts are not connected: {sorted(ids - reached)} touch no other part")
    contacts = sorted(i for i in ids if abs(boxes[i][0][2] - support) <= SUPPORT_TOLERANCE)
    require(contacts or floating, "No subject part rests on the support surface (and the subject is not declared floating)")
    body = group("body")
    head = group("head")
    return {"schema": "worldharness-subject-dimensions-v1", "units": UNITS, "subject_root": subject_root,
            "support": {"surface_z": support, "contacts": contacts, "floating": bool(floating),
                        "lowest_above_support": round(float(lo[2] - support), 6)},
            "body": body, "back_height": body["top_above_support"], "head": head,
            "head_top_height": head["top_above_support"] if head else None,
            "overall": {"extent": [round(float(v), 6) for v in hi - lo],
                        "max_height": round(float(hi[2] - support), 6),
                        "max_height_part": top_part["id"], "max_height_role": roles[top_part["id"]]},
            "roles": {role: sorted(i for i in ids if roles[i] == role) for role in sorted(set(roles.values()))},
            "connections": pairs, "parts": parts,
            "note": "Scene units from the proxy geometry at rest; the back height is the top of the body parts, "
                    "not the overall maximum (a raised appendage can be higher)."}


def _check_claims(claimed, measured, tolerance=1e-3):
    """Claimed dimensions from the proxy session must match the measurement, field by field."""
    if not claimed:
        return
    require(isinstance(claimed, dict), "subject.json dimensions must be an object")
    require(claimed.get("units", UNITS) == UNITS, f"Dimensions are recorded in {UNITS}, not {claimed.get('units')}")
    flat = {"back_height": measured["back_height"], "head_top_height": measured["head_top_height"],
            "max_height": measured["overall"]["max_height"]}
    for part in ("body", "head"):
        for key, value in (measured[part] or {}).items():
            flat[f"{part}.{key}"] = value
    for key, value in claimed.items():
        if key == "units":
            continue
        if isinstance(value, dict):
            for sub, number in value.items():
                name = f"{key}.{sub}"
                require(name in flat, f"Unknown claimed dimension {name}")
                require(flat[name] is not None and abs(float(number) - flat[name]) <= tolerance,
                        f"Claimed {name}={number} differs from the measured {flat[name]}")
            continue
        require(key in flat, f"Unknown claimed dimension {key}")
        require(flat[key] is not None and abs(float(value) - flat[key]) <= tolerance,
                f"Claimed {key}={value} differs from the measured {flat[key]} (the back height is the body top, "
                "not the highest part)")


def _trace_digest(trace):
    return digest([[s["frame"], s["time"], s["camera"], s["joints"]] for s in trace])


def check_revision(original, revised, subject_root, world, original_bindings, package, root):
    """Everything but the subject's own parts stays exactly as it was: world, camera, joints, controls."""
    require(revised.get("case_id") == original["case_id"], "The revision belongs to another case")
    keep = lambda case: {k: v for k, v in case.items() if k not in DESCRIPTIVE | {"additions"}}  # noqa: E731
    require(keep(original) == keep(revised),
            "A subject revision keeps the case's camera, joints, tracks, events and every other field unchanged")
    before = _descendants(original.get("additions", []), subject_root)
    after = _descendants(revised.get("additions", []), subject_root)
    require(before and after, f"The revision must keep subject root {subject_root!r}")
    require(subject_root not in {e["id"] for e in world["entities"]}, "The subject root is part of the shared world")
    require([e for e in original["additions"] if e["id"] not in before]
            == [e for e in revised["additions"] if e["id"] not in after], "Only the subject's own parts may change")
    require(original["additions"] != revised["additions"], "The revision does not change the subject")
    old = {e["id"]: e for e in original["additions"]}
    for e in revised["additions"]:
        if e["id"] in old:
            require(all(e.get(k) == old[e["id"]].get(k) for k in ("parent", "motion")),
                    f"{e['id']}: a revision keeps each part's attachment and motion")
        else:
            require(e.get("motion", "fixed") == "fixed" and e.get("parent") in after | {subject_root},
                    f"{e['id']}: a new part is fixed and attached to the subject")
    controlled = set(original.get("objects", {})) | set(original.get("articulations", {})) \
        | set(original.get("entity_tracks", {}))
    require(not (before - after) & controlled, "A controlled subject part cannot be removed")
    old_trace = read(verify(original_bindings["trace"], root))
    new_trace = read(package / "trace.json")
    require(len(old_trace) == len(new_trace) and _trace_digest(old_trace) == _trace_digest(new_trace),
            "The revision changed the camera or joint trace")
    require(sha256_file(package / "controls.json") == original_bindings["controls"]["sha256"],
            "The revision changed the controls")
    check = read(package / "proxy-check.json")
    require(check.get("status") == "PASS", f"The revised proxy fails its CPU checks: {check.get('issues')}")


def _concept_policy(policy, spec):
    out = deepcopy(policy)
    out["id"] = f"{policy['id']}+subject-concept-v1"
    out["extends"] = policy["id"]
    checks = out["image_checks"]
    checks["layout"] = (checks.get("layout", "") + " The concept subject replaces its proxy placeholder "
                        "at the same position and relative size. Preserve all other objects and structures.").strip()
    checks["subjects"] = ("Inspect the entire new subject: the requested count and identity, a plausible connected "
                          "body with natural proportions, the correct number of limbs and appendages attached where "
                          "they belong, a natural pose, and support or contact consistent with the specified state. "
                          "Reject fused, extra, missing or malformed parts. Judge the subject's form against the "
                          "concept specification.")
    checks["concept_spec"] = "Apply this concept specification: " + json.dumps(spec, ensure_ascii=False, sort_keys=True)
    checks["modeling_scope"] = MODELING_SCOPE
    out["round_context"] = MODELING_SCOPE
    return out


def _template(run):
    """The concept template, frozen into the run on first use (later edits never change this run)."""
    from ...core import templates
    target = run.root / "subjects" / "templates" / f"{CONCEPT_TEMPLATE}.md"
    if not target.is_file():
        source = templates.load(CONCEPT_TEMPLATE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source.path, target)
    template = templates.parse(target)
    require(template.id == CONCEPT_TEMPLATE, "Frozen concept template has another id")
    return template, {**template.binding, **artifact(target, run.root)}


def _spec(spec):
    spec = read(spec) if isinstance(spec, (str, Path)) else deepcopy(spec)
    require(isinstance(spec, dict), "A concept specification is a JSON object")
    identifier(spec.get("subject_root"))
    require(isinstance(spec.get("description"), str) and spec["description"].strip(),
            "A concept specification needs the subject `description`")
    require(type(spec.get("frame")) is int, "A concept specification needs the target proxy `frame`")
    expectations = spec.get("expectations", {})
    require(isinstance(expectations, dict) and all(isinstance(v, str) for v in expectations.values()),
            "`expectations` maps names to text")
    return spec


def concept(run, case_id, *, spec, actor, evidence, render=None, max_concepts=MAX_CONCEPTS):
    """Send one authorized concept IMAGE request using the target proxy view and original GT.

    An uncertain send stays charged and blocks another concept until reconciliation.
    """
    from ... import providers
    require(actor and isinstance(evidence, str) and evidence.strip(),
            "A concept IMAGE needs the actor and the user's actual authorization text")
    spec = _spec(spec)
    state = run.store.snapshot()
    require(case_id in state["cases"], f"Unknown case {case_id}")
    row = state["cases"][case_id]
    require(row.get("bindings", {}).get("proxy"), f"{case_id} has no rendered proxy")
    _no_video(row, case_id)
    record = _record(state, case_id) or {"concepts": []}
    open_calls = [c["call_id"] for c in record["concepts"]
                  if state["calls"].get(c["call_id"], {}).get("status") in ("INTENT", "RUNNING", "UNCERTAIN")]
    require(not open_calls, f"Concept calls {open_calls} are unresolved; reconcile them first (no automatic resend)")
    require(len(record["concepts"]) < max_concepts, f"{case_id}: concept limit reached ({max_concepts})")
    case = read(run.root / "cases" / case_id / "case.json")
    # Only a subject introduced by this case can be revised.
    identifier(spec["subject_root"])
    require(spec["subject_root"] not in {e["id"] for e in run.scene.world["entities"]},
            "The subject root is part of the shared world")
    require(_descendants(case.get("additions", []), spec["subject_root"]),
            f"Subject root {spec['subject_root']!r} names no addition of case {case['case_id']}")
    concept_id = f"c{len(record['concepts']) + 1:02d}"
    call_id = f"{case_id}-concept-{concept_id}"
    provider_config = run.provider_config()
    providers.require_image(provider_config)
    folder = run.root / "calls" / call_id
    require(not folder.exists(), f"Call folder exists: {folder}")
    folder.mkdir(parents=True)
    # Keep the placeholder in the target view to convey its position and size.
    write(folder / "concept-case.json", case)
    target = Path((render or render_background)(run, case, spec["frame"], folder))
    template, binding = _template(run)
    expectations = "".join(f"{k.replace('_', ' ').capitalize()}: {v}. " for k, v in sorted(spec.get("expectations",
                                                                                                        {}).items()))
    prompt = template.fill(style=run.scene.spec.get("style", "the scene"), description=spec["description"].strip(),
                           expectations=expectations)
    gt = run.scene.reference
    images = [str(target), str(gt)]
    request = {"schema": "worldharness-image-request-v1", "call_id": call_id, "case_id": case_id, "stage": "IMAGE",
               "attempt": concept_id, "mode": "edit", "purpose": CONCEPT_PURPOSE, "kind": CONCEPT_PURPOSE,
               "authorizes": "modeling", "video_reference_approved": False, "scope": MODELING_SCOPE,
               "frame": spec["frame"], "subject_root": spec["subject_root"],
               "spec": spec, "prompt": prompt, "images": images, "image_bindings": [artifact(p) for p in images],
               "image_roles": ["proxy view with the placeholder subject (geometry, camera, state, position and "
                               "size of the subject)", "original GT (the world's real appearance)"],
               "concept_case": artifact(folder / "concept-case.json", run.root),
               "prompt_template": binding, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
               "authorization": {"actor": actor, "evidence": evidence}}
    write(folder / "request.json", request)
    entry = {"id": concept_id, "call_id": call_id, "status": "PREPARED", "subject_root": spec["subject_root"],
             "request": artifact(folder / "request.json", run.root), "authorizes": None,
             "video_reference_approved": False, "actor": actor, "at": now()}
    with run.store.transaction() as state:
        record = _open(state, case_id, run.store, "concept")
        record["concepts"].append(entry)
        ledger.reserve(state, call_id, case_id=case_id, stage="IMAGE", attempt=concept_id,
                       limit=run.send_limit(state=state, case_id=case_id), folder=folder,
                       request_binding=artifact(folder / "request.json", run.root))
        state["calls"][call_id]["status"] = "RUNNING"
    try:
        receipt = providers.dispatch("IMAGE", request, folder, provider_config)
    except Exception as error:  # noqa: BLE001 - recorded, never retried automatically
        with run.store.transaction() as state:
            ledger.mark(state, call_id, "UNCERTAIN", error=str(error)[:2000])
            _concept(state, case_id, concept_id).update(status="UNCERTAIN")
        raise
    write_new(folder / "provider-receipt.json", receipt)
    succeeded = receipt.get("status", "SUCCEEDED") == "SUCCEEDED" and (folder / "image.png").is_file()
    with run.store.transaction() as state:
        ledger.mark(state, call_id, "SUCCEEDED" if succeeded else "FAILED",
                    receipt=artifact(folder / "provider-receipt.json", run.root))
        current = _concept(state, case_id, concept_id)
        current.update(status="SUCCEEDED" if succeeded else "FAILED",
                       receipt=artifact(folder / "provider-receipt.json", run.root),
                       real_model=bool(receipt.get("real_model")), target=artifact(target, run.root))
        if succeeded:
            current["output"] = artifact(folder / "image.png", run.root)
        run.store.event(state, "SUBJECT_CONCEPT", case_id=case_id, concept=concept_id, status=current["status"])
    return current


def _concept(state, case_id, concept_id):
    record = _record(state, case_id)
    require(record, f"{case_id} has no subject concepts")
    found = [c for c in record["concepts"] if c["id"] == concept_id]
    require(found, f"{case_id} has no concept {concept_id}")
    return found[0]


def _concept_crop(run, case, request, packet, folder, entry_target=None):
    """Enlarge the concept around the placeholder's projected bounds for review.

    Use the rendered target size because the frame can be supersampled.
    Keep the whole image as evidence if the new subject extends beyond the crop.
    """
    from . import proportion
    try:
        request = read(request) if not isinstance(request, dict) else request
        image = run.root / packet["artifact"]["path"]
        target = verify(entry_target, run.root) if entry_target is not None else None
        size = proportion.image_size(target) if target is not None else run.config["proxy"]["size"]
        crop = proportion.concept_crop(run.scene.world, case, request["subject_root"], image,
                                       frame=request["frame"], frames=run.config["proxy"]["frames"],
                                       size=size, folder=folder, prefix=f"concept-crop-{packet['token'][:8]}")
    except Exception as error:  # noqa: BLE001 - a crop that cannot be made must not lose the whole image
        # The full concept remains available when enlargement fails.
        write(folder / "crop.json", {"made": False, "reason": str(error)[:500]})
        return None
    if crop is None:
        write(folder / "crop.json", {"made": False, "reason": "the subject has no projection box"})
        return None
    body = seal({**{k: v for k, v in crop.items() if k != "path"}, "made": True,
                 "image": artifact(crop["path"], run.root)})
    write(folder / "crop.json", body)
    return body


def review_concept(run, case_id, concept_id, agent_settings):
    """Independent whole-image IMAGE review of one concept; PASS authorizes modeling only."""
    from ...review import assign, execute
    state = run.store.snapshot()
    entry = _concept(state, case_id, concept_id)
    require(entry["status"] == "SUCCEEDED" and entry.get("output"),
            f"Concept {concept_id} has no successful image ({entry['status']}); a technical failure is not reviewed")
    require(not entry.get("review_status") or entry["review_status"] != "SUBMITTED",
            f"Concept {concept_id} already has a submitted review")
    request = read(verify(entry["request"], run.root))
    policy = _concept_policy(run.config["policy"], request["spec"])
    # Describe the optional fourth image after the concept, target proxy and GT.
    policy["clarifications"] = [c for c in policy.get("clarifications", []) if c.get("id") != "concept_crop"]
    policy["clarifications"].append({
        "id": "concept_crop", "stages": ["IMAGE"],
        "text": "After the original GT, the last image is the concept cropped to the subject's projected box and "
                "enlarged, so the new subject can be inspected at full resolution. The box is the case's own "
                "placement, not a measurement of the picture: if the crop cuts the subject, judge it on the "
                "whole concept image, which stays the evidence for the whole scene and for coverage."})
    folder = run.root / "subjects" / case_id
    folder.mkdir(parents=True, exist_ok=True)
    policy_path = folder / f"policy-concept-{digest(policy)[:12]}.json"
    if not policy_path.is_file():
        write(policy_path, seal(policy))
    reviewer = f"{agent_settings['transport']}:{agent_settings.get('model', agent_settings['transport'])}"
    producer = "image:" + run.provider_config().get("image", {}).get("kind", "?")
    require(reviewer != producer, "The concept reviewer must be independent of the image producer")
    case = read(run.root / "cases" / case_id / "case.json")
    packet = assign(run.root, case=case, attempt={"id": f"concept-{concept_id}", "prompt": request["prompt"]},
                    policy=policy, stage="IMAGE", reviewer=reviewer, producer=producer,
                    media={"image": verify(entry["output"], run.root), "target_proxy": verify(entry["target"], run.root),
                           "gt": run.scene.reference})
    review_folder = run.root / "reviews" / packet["token"]
    crop = _concept_crop(run, case, request, packet, review_folder, entry.get("target"))
    if crop is not None:
        # Reseal the assignment with the exact crop shown to the reviewer.
        packet["evidence"] = packet["evidence"] + [crop["image"]]
        packet["clarifications"] = packet["clarifications"] + [
            {"id": "concept_crop_box", "stages": ["IMAGE"], "text": crop["caption"]}]
        packet = seal(packet)
        write(review_folder / "assignment.json", packet)
    runner = run.charged_agent(f"review-{packet['token']}", stage="REVIEW",
                               limit=None, case_id=case_id,
                               attempt=f"concept-{concept_id}")
    outcome = execute(run.root, packet, agent_settings, call_agent=runner, templates=run.template)
    passed = outcome["status"] == "SUBMITTED" and outcome.get("verdict") == "PASS"
    with run.store.transaction() as state:
        state["reviews"][packet["token"]] = {**{k: outcome.get(k) for k in
                                                ("status", "verdict", "failing_checks", "reason", "reviewer")},
                                             "case_id": case_id, "attempt": f"concept-{concept_id}", "stage": "IMAGE",
                                             "purpose": CONCEPT_PURPOSE}
        current = _concept(state, case_id, concept_id)
        current.update(review=packet["token"], review_status=outcome["status"], verdict=outcome.get("verdict"),
                       failing_checks=outcome.get("failing_checks"), reviewer=reviewer, producer=producer,
                       policy=artifact(policy_path, run.root), policy_id=policy["id"],
                       authorizes="modeling" if passed else None, video_reference_approved=False)
        run.store.event(state, "SUBJECT_CONCEPT_REVIEW", case_id=case_id, concept=concept_id,
                        status=outcome["status"], verdict=outcome.get("verdict"))
    return outcome


def check_modeling_review(run, state, case_id, value):
    """Validate anatomy-only evidence bound to a successful concept IMAGE and its native reviewer.

    Returns (concept entry, whole-image record). The whole-image verdict (PASS or REWORK, with its
    failing checks and reason) is kept unchanged beside the modeling evidence.
    """
    require(isinstance(value, dict), "A modeling review is a JSON object")
    required = {"schema", "run", "case_id", "concept", "call_id", "image", "review", "reviewer", "scope",
                "verdict", "checks", "observations", "coverage", "excluded_claims", "video_reference_approved"}
    extra = sorted(set(value) - required)
    require(not extra, f"A modeling review carries only anatomy evidence; refused fields {extra}")
    missing = sorted(required - set(value))
    require(not missing, f"A modeling review lacks {missing}")
    require(value["schema"] == MODELING_SCHEMA and value["scope"] == "subject_anatomy_only",
            "Expected a subject_anatomy_only modeling review")
    require(value["run"] == run.config["sha256"] and value["case_id"] == case_id,
            "The modeling review belongs to another run or case")
    require(value["excluded_claims"] == EXCLUDED_CLAIMS,
            f"excluded_claims must mark exactly {list(EXCLUDED)} as EXCLUDED")
    require(value["video_reference_approved"] is False, "Modeling evidence never approves a VIDEO reference")
    entry = _concept(state, case_id, value["concept"])
    call = state["calls"].get(entry["call_id"], {})
    require(value["call_id"] == entry["call_id"] and call.get("status") == "SUCCEEDED"
            and entry["status"] == "SUCCEEDED" and entry.get("output"),
            "The modeling review must name a successful concept IMAGE call (technical failures are refused)")
    receipt = read(verify(entry["receipt"], run.root))
    require(receipt.get("status", "SUCCEEDED") == "SUCCEEDED", "The concept provider receipt is not a success")
    require(run.config["mode"] == "fixture" or receipt.get("real_model") is True,
            "A production modeling source needs a real-model concept image")
    output = verify(entry["output"], run.root)
    require(isinstance(value["image"], dict) and value["image"].get("sha256") == sha256_file(output),
            "The modeling review is not about this concept image")
    require(entry.get("review_status") == "SUBMITTED" and entry.get("verdict") in ("PASS", "REWORK"),
            f"The concept's whole-image review is {entry.get('review_status')}; a technical failure is refused")
    require(value["review"] == entry["review"], "The modeling review is bound to another whole-image review")
    native = read(run.root / "reviews" / entry["review"] / "result.json")
    assignment = sealed(read(run.root / "reviews" / entry["review"] / "assignment.json"))
    require(assignment["artifact"]["sha256"] == entry["output"]["sha256"],
            "The whole-image review did not review this concept image")
    require(value["reviewer"] == native["reviewer"] == entry["reviewer"] and value["reviewer"] != entry["producer"],
            "The modeling review must come from the concept's own independent reviewer")
    require(native["checks"].get("subjects") == "PASS",
            "Anatomy-only modeling needs the whole-image review's subjects check to PASS")
    checks = value["checks"]
    require(isinstance(checks, dict) and set(checks) == set(MODELING_CHECKS),
            f"Modeling review checks are exactly {list(MODELING_CHECKS)}")
    require(value["verdict"] == "PASS" and all(v == "PASS" for v in checks.values()),
            "Only an anatomy PASS can authorize modeling")
    require(isinstance(value["observations"], str) and 15 <= len(value["observations"].strip()) <= 6000,
            "Modeling observations must be 15-6000 characters of actual inspection")
    require(isinstance(value["coverage"], str) and ("whole" in value["coverage"].lower() or "整" in value["coverage"]),
            "Modeling coverage must state that the whole subject was inspected")
    whole = {"verdict": entry["verdict"], "failing_checks": entry.get("failing_checks") or [],
             "review": entry["review"], "observations": native.get("observations")}
    return entry, whole


def _revision_policy(policy, dimensions, concept_entry, proportion_record=None):
    out = deepcopy(policy)
    out["id"] = f"{policy['id']}+subject-revision-v1"
    out["extends"] = policy["id"]
    require(out.get("input_checks"), "No INPUT review checks are defined; the revised proxy cannot be reviewed")
    checks = out["input_checks"]
    checks["subject_metric_support"] = (
        "Check the revised subject's proportions, connected parts and support across the proxy frames against "
        "these measured scene-unit dimensions (not real-world units; the back height is the body top, not the "
        "highest part): " + json.dumps({k: dimensions[k] for k in ("body", "back_height", "head", "head_top_height",
                                                                   "overall", "support", "roles")}, sort_keys=True))
    if (proportion_record or {}).get("status") == "MEASURED":
        # Report the measured size comparison to the reviewer.
        checks["subject_relative_size"] = (
            "The rebuilt subject's projected extent was measured in the concept image's own camera and agrees "
            "with the concept within " + f"{proportion_record['tolerance']:.2f}" + " of its extent: "
            + json.dumps({k: proportion_record[k] for k in ("frame", "concept_box", "projected_box", "height",
                                                           "width")}, sort_keys=True)
            + ". This is measured, not asked: judge the subject's shape and support, and do not fail it for the "
              "size the measurement has already accepted.")
    if concept_entry:
        checks["subject_concept"] = (
            "Compare the revised subject's shape, anatomy, connected parts and pose with the reviewed modeling "
            "concept described in the case. Never copy the concept's background, room scale, camera, placement "
            "or materials into the proxy.")
    checks["subject_scope"] = REVISION_SCOPE
    out["round_context"] = REVISION_SCOPE
    return out


def revise(run, case_id, *, actor, evidence, agent_settings, package=None, builder=None, spec=None,
           concept_id=None, modeling_review=None):
    """Check a revision package and submit its proxy for independent INPUT review.

    Supply a package directory or a builder(run=, case=, spec=, folder=) that creates one.
    An anatomy-only modeling_review may authorize a named concept after whole-image
    REWORK. The original verdict stays on record. Return the revision record.
    """
    from ...review import assign, execute
    require(actor and isinstance(evidence, str) and evidence.strip(),
            "A subject revision needs the actor and the user's actual instruction text")
    require((package is None) != (builder is None), "Give either a revision package or a builder")
    require(case_id in run.store.snapshot()["cases"], f"Unknown case {case_id}")
    _no_video(run.store.snapshot()["cases"][case_id], case_id)
    if builder is not None:
        staging = run.root / "subjects" / case_id / "packages" / now().replace(":", "").replace("+", "_")
        require(not staging.exists(), f"Package folder exists: {staging}")
        staging.mkdir(parents=True)
        package = builder(run=run, case=read(run.root / "cases" / case_id / "case.json"), spec=spec, folder=staging)
    package = Path(package).resolve(strict=True)
    state = run.store.snapshot()
    require(case_id in state["cases"], f"Unknown case {case_id}")
    row = state["cases"][case_id]
    record = _record(state, case_id) or {"concepts": [], "revisions": []}
    mark = rebuild_mark(row)
    entry, whole, modeling = None, None, None
    if modeling_review is not None:
        modeling = read(modeling_review)
        entry, whole = check_modeling_review(run, state, case_id, modeling)
        source = {"kind": "concept", "concept": entry["id"], "basis": "modeling_review"}
    elif concept_id:
        entry = _concept(state, case_id, concept_id)
        require(entry.get("authorizes") == "modeling",
                f"Concept {concept_id} has no whole-image PASS ({entry.get('review_status')}, {entry.get('verdict')}); "
                "give --modeling-review for anatomy-only evidence")
        source = {"kind": "concept", "concept": entry["id"], "basis": "whole_image_pass"}
    else:
        passed = [c for c in record["concepts"] if c.get("authorizes") == "modeling"]
        if passed:
            entry = passed[-1]
            source = {"kind": "concept", "concept": entry["id"], "basis": "whole_image_pass"}
        else:
            require(mark, f"{case_id} needs a concept with a whole-image PASS, --modeling-review evidence or a "
                          "REBUILD_PROXY mark before a subject revision")
            source = {"kind": "rebuild_proxy", "mark": mark}
    if mark:
        source["rebuild_proxy"] = mark
    original = read(run.root / "cases" / case_id / "case.json")
    original_bindings = record.get("original_bindings") or row["bindings"]
    require(row["status"] == SUBJECT_STATUS or (row.get("bindings") or {}).get("proxy"),
            f"{case_id} has no rendered proxy")
    for name, _ in PACKAGE_FILES:
        require(name in original_bindings, f"{case_id}: the original proxy has no {name}")
    subject = read(package / "subject.json")
    revised = read(package / "case.json")
    subject_root = (entry or {}).get("subject_root") or subject.get("subject_root") \
        or (original.get("subject_metadata") or {}).get("root")
    require(subject_root, "Name the subject root (subject.json `subject_root`)")
    if entry:
        require(subject.get("subject_root", subject_root) == subject_root,
                "The revision rebuilds another subject than its concept")
    world_binding = run.config["scene"]["files"]["world.json"]
    verify(world_binding, run.root)
    require(subject.get("world_sha256") == world_binding["sha256"],
            "The revision package was not built against this run's frozen world (subject.json world_sha256)")
    world = run.scene.world
    check_revision(original, revised, subject_root, world, original_bindings, package, run.root)
    floating = bool((revised.get("subject_metadata") or {}).get("floating"))
    dimensions = measure(revised, subject_root, subject.get("roles"), world, floating=floating)
    _check_claims(subject.get("dimensions"), dimensions)
    # Compare projected extents when the package provides a measurement.
    from . import proportion
    if entry and entry.get("output") and subject.get("concept_box"):
        source_picture = verify(entry["output"], run.root)
        spec = read(verify(entry["request"], run.root))["spec"]
        # Use the original target resolution before scaling to concept image pixels.
        target = verify(entry["target"], run.root) if entry.get("target") else None
        frame_size = proportion.image_size(target) if target else run.config["proxy"]["size"]
        check = proportion.check(world, revised, subject_root, frame=spec["frame"],
                                 frames=run.config["proxy"]["frames"],
                                 concept_box=subject["concept_box"],
                                 concept_size=proportion.image_size(source_picture),
                                 size=frame_size)
        check["concept"] = {"id": entry["id"], "image": entry["output"]}
        require(check["ok"], f"Revision {subject_root} does not match the concept's relative size: "
                             + "; ".join(check["issues"]))
    elif entry:
        check = proportion.unmeasured(
            "subject.json carries no `concept_box` (the subject's extent in the concept image), so the "
            "concept's relative size cannot be checked against the rebuilt geometry")
    else:
        check = proportion.unmeasured("The revision has no concept image to compare against (rebuild mark)")
    revision_id = f"r{len(record['revisions']) + 1:02d}"
    folder = run.root / "subjects" / case_id / "revisions" / revision_id
    require(not folder.exists(), f"Revision folder exists: {folder}")
    folder.mkdir(parents=True)
    for _, name in PACKAGE_FILES + (("visibility", "visibility.json"), ("subject", "subject.json")):
        if (package / name).is_file():
            shutil.copy2(package / name, folder / name)
    bindings = {key: artifact(folder / name, run.root) for key, name in PACKAGE_FILES}
    if (folder / "visibility.json").is_file():
        bindings["visibility"] = artifact(folder / "visibility.json", run.root)
    write(folder / "dimensions.json", seal(dimensions))
    proportion_path = folder / "proportion.json"
    write(proportion_path, seal(check))
    evidence_path = folder / "user-instruction.txt"
    evidence_path.write_text(evidence)
    if modeling is not None:
        write(folder / "modeling-review.json", modeling)
    lineage = seal({"schema": "worldharness-subject-revision-v1", "run": run.config["sha256"], "case_id": case_id,
                    "revision": revision_id, "subject_root": subject_root, "source": source,
                    "concept": {k: entry.get(k) for k in ("id", "call_id", "output", "review", "verdict", "reviewer",
                                                         "authorizes")} if entry else None,
                    "whole_image": whole, "modeling_review": artifact(folder / "modeling-review.json", run.root)
                    if modeling is not None else None,
                    "world": world_binding, "original": {k: original_bindings[k] for k, _ in PACKAGE_FILES},
                    "invariants": {"world_sha256": world_binding["sha256"],
                                   "trace_camera_joints": _trace_digest(read(folder / "trace.json")),
                                   "controls_sha256": bindings["controls"]["sha256"]},
                    "package": bindings, "dimensions": artifact(folder / "dimensions.json", run.root),
                    "proportion": artifact(proportion_path, run.root),
                    "instruction": artifact(evidence_path, run.root), "actor": actor,
                    "video_reference_approved": False, "scope": REVISION_SCOPE, "at": now()})
    write(folder / "revision.json", lineage)
    revision = {"id": revision_id, "source": source, "package": bindings, "record": artifact(folder / "revision.json",
                                                                                           run.root),
                "dimensions": artifact(folder / "dimensions.json", run.root),
                "proportion": artifact(proportion_path, run.root), "status": "RECORDED",
                "actor": actor, "at": now()}
    with run.store.transaction() as state:
        current = _open(state, case_id, run.store, "revision")
        current["revisions"].append(revision)
        run.store.event(state, "SUBJECT_REVISION", case_id=case_id, revision=revision_id, source=source["kind"])
    # Independent INPUT review of the revised proxy against the GT.
    policy = _revision_policy(run.config["policy"], dimensions, entry, check)
    write(folder / "policy.json", seal(policy))
    reviewer = f"{agent_settings['transport']}:{agent_settings.get('model', agent_settings['transport'])}"
    require(reviewer != "proxy", "The revision reviewer must be independent of the proxy builder")
    packet = assign(run.root, case=revised, attempt={"id": f"subject-{revision_id}", "prompt": ""}, policy=policy,
                    stage="INPUT", reviewer=reviewer, producer="proxy",
                    media={"proxy": folder / "proxy.mp4", "gt": run.scene.reference},
                    frames=run.config["proxy"]["frames"], fps=run.config["proxy"]["fps"])
    runner = run.charged_agent(f"review-{packet['token']}", stage="REVIEW",
                               limit=None, case_id=case_id,
                               attempt=f"subject-{revision_id}")
    outcome = execute(run.root, packet, agent_settings, call_agent=runner, templates=run.template)
    with run.store.transaction() as state:
        state["reviews"][packet["token"]] = {**{k: outcome.get(k) for k in
                                                ("status", "verdict", "failing_checks", "reason", "reviewer")},
                                             "case_id": case_id, "attempt": f"subject-{revision_id}",
                                             "stage": "INPUT", "purpose": "subject_revision"}
        current = next(r for r in _record(state, case_id)["revisions"] if r["id"] == revision_id)
        current.update(review=packet["token"], review_status=outcome["status"], verdict=outcome.get("verdict"),
                       failing_checks=outcome.get("failing_checks"), reviewer=reviewer,
                       policy=artifact(folder / "policy.json", run.root),
                       status="REVIEWED" if outcome["status"] == "SUBMITTED" else "REVIEW_" + outcome["status"])
        run.store.event(state, "SUBJECT_REVISION_REVIEW", case_id=case_id, revision=revision_id,
                        status=outcome["status"], verdict=outcome.get("verdict"))
        return deepcopy(current)


def _gate_rows(run, state, case_id):
    record = _record(state, case_id)
    require(record and record["revisions"], f"{case_id} has no subject revision")
    revision = record["revisions"][-1]
    require(revision.get("review_status") == "SUBMITTED",
            f"Revision {revision['id']} has no submitted independent review ({revision.get('review_status')}); "
            "a technical failure is not a quality result")
    require(revision["verdict"] == "PASS",
            f"Revision {revision['id']} is REWORK ({revision.get('failing_checks')}); revise it again before showing it")
    original = record.get("original_bindings") or state["cases"][case_id]["bindings"]
    concept = next((c for c in record["concepts"] if c["id"] == revision["source"].get("concept")), None)
    dimensions = read(verify(revision["dimensions"], run.root))
    rows = [{"case_id": case_id, "revision": revision["id"], "label": f"{case_id} · revised subject proxy "
                                                                     f"{revision['id']} · review PASS",
             "proxy": revision["package"]["proxy"], "review": revision["review"], "dimensions": revision["dimensions"],
             "record": revision["record"], "source": revision["source"],
             "media": [{"kind": "video", "path": revision["package"]["proxy"]["path"]}]},
            {"case_id": case_id, "label": f"{case_id} · previous proxy (for comparison)", "proxy": original["proxy"],
             "media": [{"kind": "video", "path": original["proxy"]["path"]}]}]
    if concept and concept.get("output"):
        rows.append({"case_id": case_id, "concept": concept["id"], "image": concept["output"],
                     "label": f"{case_id} · concept {concept['id']} (modeling only, whole-image "
                              f"{concept.get('verdict')}; not a video reference)",
                     "media": [{"kind": "image", "path": concept["output"]["path"]}]})
    return rows, revision, dimensions


def present(run, case_id):
    """Show the reviewed revision to the user: a page and a sealed record of exactly what was shown."""
    import html
    from .gates import page
    state = run.store.snapshot()
    rows, revision, dimensions = _gate_rows(run, state, case_id)
    folder = run.root / "subjects" / case_id / "gate"
    folder.mkdir(parents=True, exist_ok=True)
    version = digest(rows)[:16]
    shown = [{**r, "media": [{**m, "href": str(Path("..") / ".." / ".." / m["path"])} for m in r["media"]]}
             for r in rows]
    table = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(json.dumps(dimensions[k]))}</td></tr>"
                    for k in ("units", "body", "back_height", "head", "head_top_height", "overall", "support"))
    extra = (f"<p>Measured subject dimensions (scene units; back height is the body top, not the highest part)</p>"
             f"<table>{table}</table>")
    if revision.get("proportion"):
        # Show the measured extents and ratio alongside the subject dimensions.
        measured = read(verify(revision["proportion"], run.root))
        if measured.get("status") == "MEASURED":
            extra += ("<p>Size against the concept image (projected into the concept's own camera)</p><table>"
                      + "".join(f"<tr><th>{html.escape(axis)}</th><td>concept {measured[axis]['concept_px']} px, "
                                f"rebuilt {measured[axis]['projected_px']} px, ratio {measured[axis]['ratio']}"
                                f" (accepted {1 - measured['tolerance']:.2f}-{1 + measured['tolerance']:.2f})</td></tr>"
                                for axis in ("height", "width"))
                      + "</table>")
        else:
            extra += f"<p>Size against the concept image: not measured — {html.escape(measured['reason'])}</p>"
    (folder / f"presentation-{version}.html").write_text(
        page(f"subject revision · {run.config['id']} · {case_id} · version {version}", shown, extra=extra))
    record = seal({"gate": "subject", "case_id": case_id, "revision": revision["id"], "version": version,
                   "rows": rows, "at": now(), "page": f"subjects/{case_id}/gate/presentation-{version}.html"})
    write(folder / f"presentation-{version}.json", record)
    with run.store.transaction() as state:
        _record(state, case_id)["gate"] = {"presentation": artifact(folder / f"presentation-{version}.json", run.root),
                                           "version": version, "revision": revision["id"]}
    return record


def decide(run, case_id, *, decision, actor, evidence):
    """Record the user's actual answer to the presented revision; APPROVE releases VIDEO for the case."""
    from .gates import DECISIONS
    require(decision in DECISIONS, f"Decision must be one of {DECISIONS}")
    require(actor and isinstance(evidence, str) and evidence.strip(),
            "A subject gate decision needs the actor and the user's actual answer text")
    state = run.store.snapshot()
    record = _record(state, case_id)
    require(record and record.get("gate"), f"Present the subject revision of {case_id} first")
    shown = read(verify(record["gate"]["presentation"], run.root))
    rows, revision, _ = _gate_rows(run, state, case_id)
    require(shown["rows"] == rows and shown["revision"] == revision["id"],
            "The presented revision changed; present it again")
    body = seal({"gate": "subject", "case_id": case_id, "revision": revision["id"], "decision": decision,
                 "actor": actor, "evidence": evidence,
                 "presentation": record["gate"]["presentation"], "version": shown["version"],
                 "scope": "VIDEO generation of this case", "at": now()})
    path = run.root / "subjects" / case_id / "gate" / f"decision-{shown['version']}-{len(record['decisions']) + 1}.json"
    write_new(path, body)
    with run.store.transaction() as state:
        current = _record(state, case_id)
        row = state["cases"][case_id]
        current["decisions"].append({"decision": decision, "revision": revision["id"], "actor": actor,
                                     "record": artifact(path, run.root)})
        if decision == "APPROVE":
            chosen = next(r for r in current["revisions"] if r["id"] == revision["id"])
            chosen["status"] = "APPROVED"
            row["bindings"] = {**{k: v for k, v in row["bindings"].items() if k != "visibility"},
                               **chosen["package"]}
            mark = rebuild_mark(row)
            current["approved"] = {"revision": revision["id"], "decision": artifact(path, run.root),
                                   "rebuild_mark": digest(mark) if mark else None}
            row["status"] = "PROXY_READY"
            # The pointer `Run.case` follows; the original case.json and every revision stay on disk.
            write(run.root / "subjects" / case_id / "current.json",
                  {"revision": revision["id"], "decision": artifact(path, run.root), **chosen["package"]})
        else:
            next(r for r in current["revisions"] if r["id"] == revision["id"])["status"] = "REJECTED"
        run.store.event(state, "SUBJECT_GATE", case_id=case_id, revision=revision["id"], decision=decision,
                        actor=actor)
    return body


def status(run, case_id=None):
    """The subject flow of one case (or all), read-only."""
    subjects = run.store.snapshot().get("subjects", {})
    return subjects.get(case_id) if case_id else subjects
