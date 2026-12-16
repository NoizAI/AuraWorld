"""Prepare, dispatch and review reference images for VIDEO generation.

IMAGE attempts live in each case's images list and share the run's call ledger.
Retractions block future reuse while preserving the original review records.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from ...core import artifact, digest, identifier, now, read, require, seal, sealed, sha256_file, verified_read, verify, write, \
    write_text, write_new
from ...core import ledger, tasks
from . import live_videos
from . import is_capped, waiting_for

POLICY_SCHEMA = "worldharness-reference-policy-v1"
POLICY_FIELDS = ("max_image_attempts_per_round", "subject_reference_before_video", "crop_fallback", "first_video_gt_only", "indexed_repair_references")
# Automatic crops of a REWORK image require a recorded authorization and a bounded scoped review.
DEFAULT_POLICY = {"schema": POLICY_SCHEMA, "max_image_attempts_per_round": 3, "subject_reference_before_video": False,
                  "crop_fallback": None, "first_video_gt_only": False, "indexed_repair_references": False}
REQUEST_SCHEMA = "worldharness-image-request-v1"
ROLES = {"subject": "subject", "region": "region", "opening_view": "initial_frame", "defect_region": "region"}
INPUT_ROLES = ("target_proxy_frame", "original_gt", "subject_source")
ALIGNMENT = ("ALIGNED", "REPAIR_REFERENCE", "REBUILD_PROXY")
OPEN = ("PREPARED", "RUNNING", "GENERATED", "UNCERTAIN")      # an image whose outcome is not settled yet


def load_policy(overrides=None, path=None) -> dict:
    """The reference policy a new run freezes (the packaged reference config, then overrides)."""
    from ...core.paths import asset_path
    path = Path(path) if path else asset_path("configs", "image-reference.json")
    data = read(path) if path.is_file() else DEFAULT_POLICY
    require(data.get("schema") == POLICY_SCHEMA, f"Unknown reference policy schema in {path}")
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(POLICY_FIELDS)
    require(not unknown, f"Unknown reference policy fields: {sorted(unknown)}")
    policy = {"schema": POLICY_SCHEMA, **{k: data.get(k, DEFAULT_POLICY[k]) for k in POLICY_FIELDS}, **overrides}
    cap = policy["max_image_attempts_per_round"]
    require(type(cap) is int and cap >= 1, "max_image_attempts_per_round must be a positive integer")
    require(isinstance(policy["subject_reference_before_video"], bool), "subject_reference_before_video is a boolean")
    for flag in ("first_video_gt_only", "indexed_repair_references"):
        require(isinstance(policy[flag], bool), flag + " must be boolean")
    require(not policy["first_video_gt_only"] or not policy["subject_reference_before_video"],
            "GT-only first VIDEO cannot require a subject image")
    crop = policy["crop_fallback"]
    if crop is not None:
        crop = {k: v for k, v in crop.items() if not k.startswith("_")}
        require(isinstance(crop.get("enabled"), bool), "crop_fallback.enabled is a boolean")
        require(type(crop.get("max_scoped_attempts")) is int and crop["max_scoped_attempts"] >= 1,
                "crop_fallback.max_scoped_attempts must be a positive integer")
        require(isinstance(crop.get("subject_margin"), (int, float)) and crop["subject_margin"] >= 0.25,
                "crop_fallback.subject_margin is at least 0.25 of the subject's longer side")
        basis = crop.get("basis") or {}
        require(not crop["enabled"] or (basis.get("actor") and str(basis.get("evidence", "")).strip()),
                "An enabled crop_fallback records its basis: the user's actual words and the actor")
        policy["crop_fallback"] = crop
    return policy


def run_policy(config) -> dict:
    """The policy frozen with a run; runs created without a frozen policy use the documented defaults."""
    return config.get("reference_policy") or DEFAULT_POLICY


def adaptive(run) -> bool:
    """Whether the run decides inputs per case (`input_policy: "adaptive"`)."""
    return run.config["input_policy"] == "adaptive"


def content(run, case) -> dict:
    """The case's operations classified by the scene's frozen declaration (`prompting.classify_content`)."""
    from ...prompting import classify_content
    require(adaptive(run), "Content is classified by the scene declaration only in an adaptive run")
    declaration = run.config["input_strategy"]["scene_declaration"]["declaration"]
    return classify_content(case, run.scene.world, declaration)


def introduces(run, case) -> list:
    """Identify additions and replacements using the frozen scene declaration when available."""
    if adaptive(run):
        found = content(run, case)
        legacy_subject = ({str(case['subject'])} if found['legacy_compatibility'] and case.get('subject') else set())
        return sorted(set(found['entities']) | legacy_subject)
    from .references.selection import introduces as new_content
    return new_content(run.scene.world, case)


def _round(row):
    return len(live_videos(row))


def _image(row, image_id):
    image = next((i for i in row.get("images", []) if i["id"] == image_id), None)
    require(image, f"No reference IMAGE attempt {image_id}")
    return image


def open_image(row, call_id):
    """Find the IMAGE attempt for a call ID, or return None."""
    return next((i for i in row.get("images", []) if i["call_id"] == call_id), None)


def _stopped(row):
    return row.get("reference_stop")


def sync(run, case_id):
    """Apply reconciled IMAGE outcomes to pending attempts and return the updated state."""
    state = run.store.snapshot()
    pending = [i for i in state["cases"][case_id].get("images", []) if i["status"] in ("RUNNING", "UNCERTAIN")
               and state["calls"].get(i["call_id"], {}).get("reconciled")]
    if not pending:
        return state
    with run.store.transaction() as state:
        for image in state["cases"][case_id].get("images", []):
            call = state["calls"].get(image["call_id"], {})
            if image["status"] not in ("RUNNING", "UNCERTAIN") or not call.get("reconciled"):
                continue
            output = call.get("reconciliation") or {}
            if call["status"] == "SUCCEEDED" and output.get("path", "").endswith(".png"):
                image.update(status="GENERATED", output=output, real_model=True, reconciled=True)
            else:
                image.update(status="FAILED", reconciled=True)
            task = state["tasks"].get(f"image:{image['call_id']}", {})
            if task.get("status") in ("CLAIMED", "RUNNING", "UNCERTAIN"):
                tasks.finish(state, f"image:{image['call_id']}", "SUCCEEDED" if image["status"] == "GENERATED"
                             else "FAILED", reconciled=True)
    return run.store.snapshot()


def select(run, case_id, purpose, *, projection=None, frame=None, box=None, defect=None):
    """Select a reference frame without writing files. Defects use the reviewer's frame and region."""
    from .references.selection import for_run
    new = introduces(run, run.case(case_id)) if adaptive(run) else None
    return for_run(run, case_id, purpose, projection=projection, frame=frame, introduces=new, box=box,
                   defect=defect)


def _video_body(run, case, row):
    """Freeze the seed and base VIDEO caption with the IMAGE request.

    Use the initial caption without feedback or references, then retain each prior VIDEO prompt verbatim.
    """
    round_index = _round(row)
    videos = live_videos(row)
    if videos:
        body = run._restore(videos[-1])["prompt"]
    else:
        frames, fps = run.config["proxy"]["frames"], run.config["proxy"]["fps"]
        body = run._first_caption(case, (), "", frames, fps, with_gt=True)[0]
    return body, run.config["seed"] + round_index, round_index


def reference_target(selection):
    """Stable view/region identity; two locations at the same frame are separate targets."""
    from ...core import digest
    return digest({k: selection.get(k) for k in ("purpose", "frame", "targets", "region", "repair_target")})


def prepare(run, case_id, *, selection, feedback="", subject_source=None, render_frame=None, feedback_source=None):
    from ...prompting import FRAME_SELECTION_FIELDS, check_model_input, reference_image_prompt, run_budget
    from .references.selection import PURPOSES
    case = run.case(case_id)
    policy = run_policy(run.config)
    require(isinstance(selection, dict) and selection.get("purpose") in PURPOSES,
            "prepare_image needs a frame-selection record (Run.select_reference)")
    purpose = selection["purpose"]
    require(selection.get("status") == "SELECTED",
            f"{case_id}: the {purpose} selection is {selection.get('status')}: {selection.get('reason')}")
    missing = [k for k in FRAME_SELECTION_FIELDS if k not in selection]
    require(not missing, f"{case_id}: the frame selection lacks {missing}")
    require(purpose != "opening_view" or selection["frame"] == 0, "An opening-view reference uses proxy frame 0")
    require(purpose != "subject" or introduces(run, case), f"{case_id} introduces nothing; no subject reference")
    require(run.config["input_policy"] != "proxy_only",
            "A proxy-only run carries no reference images")
    from .imported import identity_evidence
    identities = identity_evidence(run, case_id)
    if subject_source is not None:
        identities.append({"path": str(Path(subject_source).resolve(strict=True)), "role": INPUT_ROLES[2]})
    snapshot = sync(run, case_id)
    row = snapshot["cases"][case_id]
    stop = _stopped(row)
    require(not stop, f"{case_id} stopped at the reference stage ({stop and stop['reason']}); no more IMAGE attempts")
    require(case_id in run.eligible_cases(snapshot),
            f"{case_id} is {row['status']} or not released by the proxy/pilot gate; no IMAGE attempt now")
    images = row.get("images", [])
    unsettled = [i["id"] for i in images if i["status"] in OPEN]
    require(not unsettled, f"{case_id}: IMAGE attempt {unsettled} is not settled yet")
    round_index = _round(row)
    blocked = technical_stop(run, row, purpose, round_index)
    require(not blocked, f"{case_id}: IMAGE preparation blocked by a technical failure: {blocked}")
    require_image_send(run, case_id, purpose, round_index, snapshot)
    used = quality_used(images, round_index)          # technical failures are not in the allowance
    cap = policy["max_image_attempts_per_round"]
    require(len(used) < cap, f"{case_id}: {len(used)} of {cap} IMAGE attempts used in round {round_index}; "
                             "the allowance is frozen with the run")
    serial = max((int(i["id"][1:]) for i in images), default=0) + 1
    while True:
        image_id = f"i{serial:03d}"
        call_id = f"{case_id}-{image_id}"
        folder = run.root / "calls" / call_id
        if not folder.exists():
            break
        require(call_id not in run.store.snapshot().get("calls", {}) and not (folder / "send-intent.json").exists()
                and not any(i.get("call_id") == call_id for i in images),
                f"Call folder already belongs to a recorded or possibly sent IMAGE: {folder}")
        marker = folder / "preparation-abandoned.json"
        if not marker.exists():
            write_new(marker, seal({"at": now(), "reason": "Local IMAGE preparation failed before registration or send",
                                    "call_id": call_id, "model_send": False}))
        serial += 1
    folder.mkdir(parents=True)
    target = folder / "target.png"
    if render_frame is not None:
        render_frame(case, selection["frame"], target)
        target_source = getattr(render_frame, 'target_source', 'single_frame_render')
    else:
        from ...proxy.media import frames_at
        frames_at(verify(row["bindings"]["proxy"], run.root), [selection["frame"]])[selection["frame"]].save(target)
        target_source = "proxy_video_frame_fixture" if run.config['mode'] == 'fixture' else 'proxy_video_frame'
    require(target.is_file(), "The target frame render wrote no image")
    write(folder / "selection.json", selection)
    inputs = [(INPUT_ROLES[0], target), (INPUT_ROLES[1], Path(run.scene.reference))]
    inputs.extend((entry["role"], Path(entry["path"])) for entry in identities)
    templates = run.generation_templates
    subject_labels = [entry["role"].removeprefix("subject identity: ") for entry in identities]
    prompt = reference_image_prompt(run.scene, case, selection, feedback, subject_source=subject_labels,
                                    templates=templates)
    from PIL import Image
    with Image.open(target) as target_image:
        target_size = list(target_image.size)
    proxy_size = run.config["proxy"]["size"]
    require(target_size[0] * proxy_size[1] == target_size[1] * proxy_size[0],
            f"Reference frame aspect {target_size} differs from the production proxy {proxy_size}")
    from ...proxy.media import reference_size
    output_size = reference_size(target_size, min_pixels=655360)
    check_model_input(prompt, budget=run_budget(run.config), what="IMAGE prompt")
    body, seed, _ = _video_body(run, case, row)
    write_text(folder / "video-body.txt", body)
    from ...prompting import IMAGE_REFERENCE_TEMPLATES
    request = {"schema": REQUEST_SCHEMA, "call_id": call_id, "case_id": case_id, "stage": "IMAGE",
               "attempt": image_id, "round": round_index, "purpose": purpose, "mode": "edit",
               "frame": selection["frame"], "time": selection["time"], "visible": list(selection["visible"]),
               "occluded": list(selection["occluded"]), "joint_state": dict(selection["joint_state"]),
               "selection": artifact(folder / "selection.json", run.root), "target_source": target_source,
               "images": [str(p) for _, p in inputs], "input_roles": [r for r, _ in inputs],
               "image_bindings": [artifact(p) for _, p in inputs],
               "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
               "feedback": feedback, "feedback_source": feedback_source,
               "size": "x".join(map(str, output_size)), "target_size": target_size,
               "proxy_size": list(proxy_size),
               "prompt_templates": templates.bindings(IMAGE_REFERENCE_TEMPLATES),
               "video": {"body": artifact(folder / "video-body.txt", run.root),
                         "body_sha256": hashlib.sha256(body.encode()).hexdigest(), "seed": seed,
                         "round": round_index, "input_policy": run.config["input_policy"]},
               "reference_policy": policy}
    corrections = [_size_correction(run, row, image) for image in images
                   if image['purpose'] == purpose and image['round'] == round_index]
    corrections = [binding for binding in corrections if binding]
    if corrections:
        require(all(sealed(read(verify(binding, run.root)))['size'] == request['size'] for binding in corrections),
                'Corrected IMAGE output size differs from its recorded authorization')
        request['size_corrections'] = corrections
    write(folder / "request.json", request)
    write_text(folder / "prompt.txt", prompt)
    attempt = {"id": image_id, "stage": "IMAGE", "call_id": call_id, "purpose": purpose, "round": round_index,
               "frame": selection["frame"], "reference_target": reference_target(selection),
               "status": "PREPARED", "request": artifact(folder / "request.json", run.root)}
    with run.store.transaction() as state:
        row = state["cases"][case_id]
        require(not [i for i in row.get("images", []) if i["status"] in OPEN], f"{case_id}: an IMAGE is in flight")
        require(_round(row) == round_index and not technical_stop(run, row, purpose, round_index),
                f'{case_id}: IMAGE technical state changed during preparation')
        require_image_send(run, case_id, purpose, round_index, state)
        row.setdefault("images", []).append(attempt)
        tasks.enqueue(state, f"image:{call_id}", "IMAGE", payload={"call_id": call_id, "case_id": case_id})
        run.store.event(state, "IMAGE_PREPARE", case_id=case_id, attempt=image_id, purpose=purpose)
    return attempt


def dispatch(run, call_id, provider_config, *, generate=None):
    """Send one prepared IMAGE call: intent first (charged), never resent; a crash leaves it UNCERTAIN."""
    from ... import providers
    provider_config = run.provider_config(provider_config)
    folder = run.root / "calls" / call_id
    request = read(folder / "request.json")
    require(request.get("stage") == "IMAGE", f"{call_id} is not an IMAGE call")
    if generate is None:
        providers.require_image(provider_config)
    for binding in request["image_bindings"]:
        verify(binding)                         # the inputs are exactly what the request recorded, in order
    with run.store.transaction() as state:
        attempt = _image(state["cases"][request["case_id"]], request["attempt"])
        require(attempt["status"] == "PREPARED", f"{call_id} is {attempt['status']}")
        if state['cases'][request['case_id']].get('image_send_grants'):
            require(read(verify(attempt['request'], run.root)) == request, 'IMAGE request changed before send')
        require_image_send(run, request['case_id'], request['purpose'], request['round'], state)
        ledger.reserve(state, call_id, case_id=request["case_id"], stage="IMAGE", attempt=request["attempt"],
                       limit=run.send_limit(state=state, case_id=request["case_id"]), folder=folder,
                       request_binding=artifact(folder / "request.json", run.root))
        token = tasks.claim(state, f"image:{call_id}", "dispatcher", seconds=3600)
        tasks.start(state, f"image:{call_id}", token)
        state["calls"][call_id]["status"] = "RUNNING"
        attempt["status"] = "RUNNING"
    try:
        receipt = (generate(request, folder) if generate
                   else providers.dispatch("IMAGE", request, folder, provider_config))
    except Exception as error:  # noqa: BLE001 - recorded, never retried automatically
        with run.store.transaction() as state:
            ledger.mark(state, call_id, "UNCERTAIN", error=str(error)[:2000])
            tasks.finish(state, f"image:{call_id}", "UNCERTAIN", token, error=str(error)[:500])
            _image(state["cases"][request["case_id"]], request["attempt"])["status"] = "UNCERTAIN"
        raise
    receipt["inputs"] = {"order": request["input_roles"], "images": request["image_bindings"]}
    write(folder / "provider-receipt.json", receipt)
    ok = receipt.get("status", "SUCCEEDED") == "SUCCEEDED" and receipt.get("image")
    with run.store.transaction() as state:
        ledger.mark(state, call_id, "SUCCEEDED" if ok else "FAILED",
                    receipt=artifact(folder / "provider-receipt.json", run.root),
                    possibly_billed=bool(receipt.get("possibly_billed")))
        tasks.finish(state, f"image:{call_id}", "SUCCEEDED" if ok else "FAILED", token)
        attempt = _image(state["cases"][request["case_id"]], request["attempt"])
        if ok:
            attempt.update(status="GENERATED", output=artifact(verify(receipt["image"]), run.root),
                           real_model=bool(receipt.get("real_model", False)),
                           receipt=artifact(folder / "provider-receipt.json", run.root))
        else:
            attempt.update(status="FAILED", error=str(receipt.get("error", ""))[:500],
                           retryable=receipt.get("retryable", True),
                           possibly_billed=bool(receipt.get("possibly_billed")),
                           receipt=artifact(folder / "provider-receipt.json", run.root))
    return receipt


def _submitted(run, token, image_sha256):
    """(verdict, result, record) of a submitted IMAGE review of exactly this image (read from its files)."""
    identifier(token)
    folder = run.root / "reviews" / token
    require((folder / "outcome.json").is_file(), f"Review {token} has no outcome")
    outcome = read(folder / "outcome.json")
    assignment = sealed(read(folder / "assignment.json"))
    require(assignment["stage"] == "IMAGE", f"Review {token} is a {assignment['stage']} review, not IMAGE")
    require(assignment["artifact"]["sha256"] == image_sha256, f"Review {token} did not review this image")
    require(assignment["policy_id"] == run.config["policy"]["id"],
            f"Review {token} used policy {assignment['policy_id']!r}, the run froze {run.config['policy']['id']!r}")
    record = {"token": token, "status": outcome.get("status"), "assignment": artifact(folder / "assignment.json",
                                                                                         run.root),
              "outcome": artifact(folder / "outcome.json", run.root)}
    if outcome.get("status") != "SUBMITTED":
        return None, None, record                     # a technical failure carries no quality label
    result = read(folder / "result.json")
    verdict = result["verdict"]
    record.update(result=artifact(folder / "result.json", run.root), verdict=verdict,
                  failing_checks=sorted(k for k, v in result["checks"].items() if v == "REWORK"))
    action = result.get("subject_alignment_action")
    require(action is None or action in ALIGNMENT, f"Review {token}: unknown subject_alignment_action {action!r}")
    record["subject_alignment_action"] = action
    return verdict, result, record


def record_review(run, case_id, image_id, token):
    """Apply the whole-image verdict and any subject admission limits.

    REBUILD_PROXY requires a subject revision. A capped subject reference blocks
    VIDEO generation until the admission requirement is satisfied.
    """
    row = sync(run, case_id)["cases"][case_id]
    image = _image(row, image_id)
    require(image["status"] == "GENERATED", f"{case_id} {image_id} is {image['status']}; nothing to record")
    verdict, _, record = _submitted(run, token, image["output"]["sha256"])
    policy = run_policy(run.config)
    with run.store.transaction() as state:
        row = state["cases"][case_id]
        image = _image(row, image_id)
        image.setdefault("reviews", []).append(record)
        if verdict is None:
            run.store.event(state, "IMAGE_REVIEW_FAILED", case_id=case_id, attempt=image_id, token=token)
            return record
        image.update(status=verdict, review=token)
        if record.get("subject_alignment_action"):
            image["subject_alignment_action"] = record["subject_alignment_action"]
        if record.get("subject_alignment_action") == "REBUILD_PROXY":
            row["reference_stop"] = {"reason": "REBUILD_PROXY", "purpose": image["purpose"], "attempt": image_id,
                                     "review": token, "handoff": "subject_revision", "reference_retries": "STOPPED",
                                     "note": "The reviewed subject shows the proxy is not plausible; the proxy is "
                                             "revised, the photograph is not bent to fit it and the generation "
                                             "error is not written back into the proxy.", "at": now()}
            row["status"] = "SUBJECT_REVISION"
        elif verdict != "PASS" and image["purpose"] == "subject" and not crop_policy(run):
            # With `crop_fallback` the cap waits for the crops (`cap_subject`); without it, it is here.
            used = quality_used(row["images"], image["round"])
            if len(used) >= policy["max_image_attempts_per_round"]:
                row["reference_stop"] = {"reason": "SUBJECT_IMAGE_CAP", "purpose": "subject", "attempt": image_id,
                                         "review": token, "round": image["round"],
                                         "max_image_attempts_per_round": policy["max_image_attempts_per_round"],
                                         "video_without_subject": "REFUSED", "original_h3": "REFUSED",
                                         "sends_added": 0, "at": now()}
                row["status"] = "REFERENCE_CAPPED"
        run.store.event(state, "IMAGE_REVIEW", case_id=case_id, attempt=image_id, verdict=verdict,
                        stop=(row.get("reference_stop") or {}).get("reason"))
    if verdict == "PASS" and policy.get("indexed_repair_references"):
        from .references.assets import admit_generated
        admit_generated(run, case_id, image_id)
    return record


def crop(run, case_id, image_id, *, crop_box, region, entities, actor, authorization=None):
    """Bind a crop to its source and region. Crops from a REWORK image need authorization.

    Include the targets, their neighbors and the scene margin. A subject crop must
    include its support. Each crop needs a scoped PASS before VIDEO use.
    """
    from PIL import Image
    from .references import _crop_pixels
    from .references.selection import check_crop, required_box, settings
    require(actor, "A crop needs the actor")
    require(isinstance(region, str) and region.strip(), "A crop names the region it shows")
    require(isinstance(entities, list) and entities, "A crop lists the structure entities it contains")
    row = run.store.snapshot()["cases"][case_id]
    image = _image(row, image_id)
    require(image["status"] in ("PASS", "REWORK"), f"{case_id} {image_id} has no whole-image verdict yet")
    authorized = None
    if image["status"] == "REWORK":
        require(isinstance(authorization, dict) and authorization.get("case_id") == case_id
                and authorization.get("actor") and str(authorization.get("evidence", "")).strip(),
                f"{case_id} {image_id} is a whole-image REWORK: a crop of it needs the user's authorization for "
                "this case (actor, the user's actual words, case_id)")
        authorized = seal({"schema": "worldharness-crop-authorization-v1", "case_id": case_id, "image": image_id,
                           "actor": authorization["actor"], "evidence": authorization["evidence"], "at": now()})
    folder = run.root / "calls" / image["call_id"]
    selection = read(folder / "selection.json")
    source = verify(image["output"], run.root)
    with Image.open(source) as opened:
        size = opened.size
    margin_key = "subject_crop_margin" if selection["purpose"] == "subject" else "crop_margin"
    needed = required_box(selection, size, margin=settings(run.scene.review)[margin_key])
    box = check_crop(crop_box, size, needed)
    number = len(image.get("crops", [])) + 1
    path = folder / f"crop-{number:02d}.png"
    with Image.open(source) as opened:
        opened.convert("RGB").crop(tuple(box)).save(path)
    _, pixels = _crop_pixels(source, box)
    states = {i["id"]: i.get("state") for i in selection.get("items", [])}
    record = seal({"schema": "worldharness-reference-crop-v1", "case_id": case_id, "image_id": image_id,
                   "crop": f"c{number:02d}", "crop_box": box, "required_box": needed,
                   "source_image": image["output"], "source_review": image.get("review"),
                   "source_verdict": image["status"], "region": region, "entities": list(entities),
                   "joint_state": selection["joint_state"], "structure_states": states,
                   "purpose": selection["purpose"], "frame": selection["frame"],
                   "image": artifact(path, run.root), "pixels_sha256": pixels, "authorization": authorized,
                   "actor": actor, "at": now()})
    write(folder / f"crop-{number:02d}.json", record)
    with run.store.transaction() as state:
        image = _image(state["cases"][case_id], image_id)
        image.setdefault("crops", []).append({"id": record["crop"], "record": artifact(folder / f"crop-{number:02d}.json",
                                                                                         run.root),
                                              "status": "AWAITING_SCOPED_REVIEW"})
    return record


def record_crop_review(run, case_id, image_id, crop_id, token):
    row = run.store.snapshot()["cases"][case_id]
    image = _image(row, image_id)
    entry = next((c for c in image.get("crops", []) if c["id"] == crop_id), None)
    require(entry, f"{case_id} {image_id} has no crop {crop_id}")
    record = sealed(read(verify(entry["record"], run.root)))
    verdict, _, review = _submitted(run, token, record["image"]["sha256"])
    with run.store.transaction() as state:
        entry = next(c for c in _image(state["cases"][case_id], image_id)["crops"] if c["id"] == crop_id)
        entry.setdefault("reviews", []).append(review)
        if verdict is not None:
            entry.update(status=verdict, scoped_review=token)
    return review


def retract(run, *, sha256, evidence, actor, reason):
    """Stop reusing an image that was recorded PASS but later shown to be wrong; history is unchanged."""
    require(isinstance(sha256, str) and len(sha256) == 64, "Retract an image by its sha256")
    require(actor and str(evidence).strip() and reason, "A retraction needs the evidence, a reason and the actor")
    with run.store.transaction() as state:
        book = state.setdefault("retracted_references", {})
        require(sha256 not in book, f"Image {sha256[:12]} is already retracted")
        book[sha256] = {"evidence": evidence, "reason": reason, "actor": actor, "at": now()}
        run.store.event(state, "RETRACT_REFERENCE", sha256=sha256, actor=actor)
    return book[sha256]


def _region_words(run, selection):
    """Name intended scene surfaces, never the observed erroneous object in a defect."""
    labels = {r['id']: r.get('label') or r['id']
              for r in run.scene.semantics.get('salient_structures', [])}
    names = list(dict.fromkeys(labels[t] for t in selection.get('targets', []) if t in labels))
    return ', '.join(names) or 'the selected surfaces in the target proxy view'


def reference(run, case_id, image_id, *, crop=None):
    """The VIDEO reference entry of a PASS image (or of a scoped-PASS crop of it)."""
    from ...prompting import FRAME_SELECTION_FIELDS
    state = run.store.snapshot()
    row = state["cases"][case_id]
    image = _image(row, image_id)
    folder = run.root / "calls" / image["call_id"]
    selection = read(folder / "selection.json")
    request = read(folder / "request.json")
    case = run.case(case_id)
    if crop is None:
        require(image["status"] == "PASS", f"{case_id} {image_id} has no whole-image PASS ({image['status']})")
        path, sha, crop_record = verify(image["output"], run.root), image["output"]["sha256"], None
    else:
        entry = next((c for c in image.get("crops", []) if c["id"] == crop), None)
        require(entry, f"{case_id} {image_id} has no crop {crop}")
        require(entry["status"] == "PASS", f"Crop {crop} of {case_id} {image_id} has no scoped PASS ({entry['status']})")
        crop_record = sealed(read(verify(entry["record"], run.root)))
        require(crop_record["source_verdict"] == "PASS" or crop_record.get("authorization"),
                "A crop of a whole-image REWORK needs the user's authorization for the case")
        path, sha = verify(crop_record["image"], run.root), crop_record["image"]["sha256"]
    retracted = state.get("retracted_references", {}).get(sha)
    require(not retracted, f"Image {sha[:12]} was retracted ({retracted and retracted['reason']}); not reused")
    purpose = image["purpose"]
    if purpose == "subject":
        from ...prompting import SceneText
        kind = case.get("subject")
        governs = SceneText(run.scene).subject_name(kind) if isinstance(kind, str) else "the new objects"
    elif crop_record:
        governs = crop_record["region"]
    else:
        governs = _region_words(run, selection)
    return {"path": str(path), "sha256": sha, "role": ROLES[purpose], "purpose": purpose, "verdict": "PASS",
            "source": "proxy_frame", "selection": {k: selection[k] for k in FRAME_SELECTION_FIELDS},
            "image_attempt": image_id, "call_id": image["call_id"], "review": image.get("review"),
            "covers_text": governs, "crop": crop_record and {k: crop_record[k] for k in
                                                             ("crop", "crop_box", "region", "entities")},
            "frozen_video": {k: request["video"][k] for k in ("body_sha256", "seed", "round")}}


def input_record(run, case, *, images, references, previous=None) -> dict:
    """Record adaptive VIDEO inputs, image roles, text length and the frozen strategy."""
    from ...prompting import input_mode
    strategy = run.config["input_strategy"]
    known = {r["path"]: r for r in list((previous or {}).get("references", [])) + list(references)}
    gt = str(run.scene.reference)
    order = [{"index": i, "path": p, "role": "original_gt" if p == gt else
              (known.get(p, {}).get("purpose") or known.get(p, {}).get("role") or "reference")}
             for i, p in enumerate(images, 1)]
    return {"input_mode": input_mode(images), "image_order": order,
            "input_strategy": {k: strategy[k] for k in ("id", "version", "video_body_chars", "repair_chars",
                                                        "always_gt")},
            "content": content(run, case)}


def admit(run, case_id, references, *, row, body, seed, round_index):
    """Verify image ownership, approval and integrity before a VIDEO send.

    Enforce the frozen caption, seed and any subject admission requirement.
    """
    case = run.case(case_id)
    first_policy = getattr(getattr(run,'scene',None),'spec',{}).get('proxy_production',{}).get('first_video_references')
    check_first_references(first_policy,run.config['input_policy'],references,round_index)
    state = run.store.snapshot()
    retracted = state.get("retracted_references", {})
    checked = []
    for ref in references:
        sha = sha256_file(ref["path"])
        require(sha not in retracted, f"Reference {ref['path']} was retracted; it is not reused in a new request")
        if ref.get("source") == "indexed_asset":
            from .references.assets import validate_reference
            validate_reference(run, case_id, ref)
        if ref.get("source") == "proxy_workflow":
            from .imported import references as imported_references
            require(ref in imported_references(run, case_id), "Reference does not belong to this frozen proxy")
        if ref.get("image_attempt"):
            fresh = reference(run, case_id, ref["image_attempt"], crop=(ref.get("crop") or {}).get("crop"))
            require(fresh["sha256"] == sha == ref.get("sha256", sha) and fresh["path"] == str(Path(ref["path"])),
                    f"Reference {ref['path']} is not the recorded image of {case_id} {ref['image_attempt']}")
            frozen = fresh["frozen_video"]
            applies = frozen["round"] == round_index
            if applies:
                require(frozen["seed"] == seed, f"Reference {ref['image_attempt']} froze VIDEO seed {frozen['seed']}, "
                                                f"this VIDEO uses {seed}")
                require(frozen["body_sha256"] == hashlib.sha256(body.encode()).hexdigest(),
                        f"Reference {ref['image_attempt']} froze another VIDEO text than this VIDEO is built on")
            ref = {**ref, "frozen_video": {**frozen, "applies": applies}}
        elif ref.get("parent_image"):
            parent_reference(ref)          # an original-H3 child run's image from its parent
        checked.append(ref)
    stop = _stopped(row)
    require(not stop, f"{case_id} stopped at the reference stage ({stop and stop['reason']}); no VIDEO is prepared")
    videos = live_videos(row)
    # an adaptive run treats a case with new content as if the run froze subject_reference_before_video.
    required = run_policy(run.config)["subject_reference_before_video"] or adaptive(run)
    if required and introduces(run, case) and not videos:
        subject = [r for r in checked if (r.get("image_attempt") or r.get("parent_image") or r.get("proxy_handoff"))
                   and r.get("purpose") == "subject"]
        require(subject, f"{case_id} introduces {introduces(run, case)}: its first VIDEO needs a PASS subject "
                         "reference image (an opening view or frame 0 without the subject does not replace it)")
        require(run.config["input_policy"] != "proxy_only",
                f"{case_id}: a proxy-only VIDEO cannot carry the required subject reference")
    return checked


def subset(run, case_id, attempt_id, *, keep, evidence, reason, actor):
    """Supersede an unclaimed VIDEO attempt with a smaller ordered set of references.

    Preserve the original files. Claimed, sent and uncertain calls are ineligible.
    """
    require(actor and str(evidence).strip() and reason, "A subset decision needs evidence, a reason and the actor")
    state = run.store.snapshot()
    row = state["cases"][case_id]
    attempt = next((a for a in row["attempts"] if a["id"] == attempt_id), None)
    require(attempt and attempt["stage"] == "VIDEO", f"{case_id} has no VIDEO attempt {attempt_id}")
    require(attempt["status"] == "PREPARED" and attempt is row["attempts"][-1],
            f"{case_id} {attempt_id} is {attempt['status']}; only the latest prepared VIDEO can change")
    task = state["tasks"].get(f"video:{attempt['call_id']}", {})
    require(task.get("status") == "READY" and attempt["call_id"] not in state["calls"],
            f"{case_id} {attempt_id} is already claimed or sent; its references cannot change")
    request = read(verify(attempt["request"], run.root))
    paths = [r["path"] for r in request.get("references", [])]
    keep = [str(k) for k in keep]
    require(keep and len(keep) < len(paths) and set(keep) <= set(paths) and len(set(keep)) == len(keep),
            f"Keep a non-empty proper subset of {paths}")
    require(keep == [p for p in paths if p in keep], "A subset keeps the original image order")
    kept = [r for r in request["references"] if r["path"] in keep]
    decision = seal({"schema": "worldharness-reference-subset-v1", "case_id": case_id, "attempt": attempt_id,
                     "request": attempt["request"], "references": paths, "keep": keep,
                     "dropped": [p for p in paths if p not in keep], "evidence": evidence, "reason": reason,
                     "actor": actor, "at": now()})
    path = run.root / "calls" / attempt["call_id"] / "reference-subset.json"
    write(path, decision)
    with run.store.transaction() as state:
        row = state["cases"][case_id]
        current = row["attempts"][-1]
        require(current["id"] == attempt_id and current["status"] == "PREPARED"
                and state["tasks"][f"video:{attempt['call_id']}"]["status"] == "READY",
                f"{case_id} {attempt_id} changed meanwhile")
        tasks.finish(state, f"video:{attempt['call_id']}", "CANCELLED", reason="reference subset")
        current.update(status="SUPERSEDED", superseded={"decision": artifact(path, run.root), "at": now()})
        row["status"] = current.get("from_status", "PROXY_READY")
        run.store.event(state, "REFERENCE_SUBSET", case_id=case_id, attempt=attempt_id, actor=actor)
    return run.prepare_attempt(case_id, feedback=request.get("feedback", ""), references=kept,
                               strategy=request.get("strategy", "initial"), route_note=request.get("route_note", ""),
                               long_frames=request["frames"] if request["frames"] != request["target_frames"] else None,
                               _subset_of={"attempt": attempt_id, "decision": artifact(path, run.root),
                                           "sha256": decision["sha256"]})


def reusable(run, case_id, attempt_id):
    """The references an earlier VIDEO actually used, split into reusable and stopped."""
    restored = run.restore_attempt(case_id, attempt_id)
    retracted = run.store.snapshot().get("retracted_references", {})
    keep, stopped = [], []
    for binding in restored["image_bindings"]:
        (stopped if binding["sha256"] in retracted else keep).append(
            {**binding, **({"retracted": retracted[binding["sha256"]]} if binding["sha256"] in retracted else {})})
    return {"attempt": attempt_id, "images": keep, "stopped": stopped, "references": restored["references"],
            "digest": digest([b["sha256"] for b in restored["image_bindings"]])}


H3_INPUTS_SCHEMA = "worldharness-original-h3-inputs-v1"


def _exhausted(parent, row, case_id):
    """The scene renderer used its rounds (capped REWORK), or the case is REWORK with the parent's sends spent."""
    if is_capped(row):
        return True
    return row["status"] == "REWORK" and \
        ledger.budget_used(parent.store.snapshot()) >= parent.send_limit(case_id=case_id)


def _parent_entry(parent, case_id, image, crop=None):
    """A VIDEO reference of a child run: the parent's PASS image entry, naming where it came from.

    An opening view is used as an ordinary corresponding-view (`region`) image in the child:
    it guides appearance and layout only, never the opening framing.
    """
    entry = reference(parent, case_id, image["id"], crop=crop)
    origin = {k: entry.pop(k) for k in ("image_attempt", "call_id", "review", "frozen_video")}
    entry["original_purpose"] = entry["purpose"]
    if entry["purpose"] == "opening_view":
        entry.update(purpose="region", role="region")
    entry["parent_image"] = {"run": parent.config["id"], "case_id": case_id, **origin}
    return entry


def original_h3_inputs(parent, case_id, *, references_only=False) -> dict:
    """Resolve a fallback case's first-round policy and eligible parent references.

    Require an exhausted renderer and completed reference checks. Keep approved
    whole images, scoped crops and library references in order, excluding retractions.
    The child composes a new caption and enforces any remaining subject admission.
    With references_only=True, return only the current references for revalidation.
    """
    state = parent.store.snapshot()
    row = state["cases"][case_id]
    stop = row.get("reference_stop")
    require(not stop, f"{case_id} stopped at the reference stage ({stop and stop['reason']}); the original H3 does "
                      "not bypass the reference admission")
    require(_exhausted(parent, row, case_id), f"{case_id} is {row['status']}: the scene renderer is not exhausted yet")
    retracted = state.get("retracted_references", {})
    found, seen = [], set()

    def keep(entry):
        if entry["sha256"] not in seen and entry["sha256"] not in retracted:
            seen.add(entry["sha256"])
            found.append(entry)

    for image in row.get("images", []):
        if image["status"] == "PASS" and image["output"]["sha256"] not in retracted:
            keep(_parent_entry(parent, case_id, image))
        for item in image.get("crops", []):
            if item.get("status") != "PASS":
                continue
            record = sealed(read(verify(item["record"], parent.root)))
            if (record["source_verdict"] == "PASS" or record.get("authorization")) \
                    and record["image"]["sha256"] not in retracted:
                keep(_parent_entry(parent, case_id, image, crop=item["id"]))
    for attempt in row["attempts"]:
        if attempt["stage"] != "VIDEO" or attempt["status"] in ("SUPERSEDED", "SEND_FAILED"):
            continue
        for ref in read(verify(attempt["request"], parent.root)).get("references", []):
            if ref.get("source") == "library" and ref.get("verdict") == "PASS" and ref.get("scoped_review") == "PASS":
                entry = {k: v for k, v in ref.items() if k != "frozen_video"}
                entry.update(sha256=sha256_file(ref["path"]),
                             parent_image={"run": parent.config["id"], "case_id": case_id,
                                           "library_id": ref["library_id"], "request": attempt["request"]})
                keep(entry)
    if references_only:
        return {"references": found}
    from .fallback import first_round
    from .references.selection import introduces as new_content
    basis = first_round(parent)
    policy = basis["input_policy"]
    require(policy in ("gt_full_caption", "short_caption"),
            f"The first round's input policy is {policy}: the original-H3 child generates with the first round's "
            "caption compiler, the original GT and the parent's PASS images (gt_full_caption or short_caption)")
    frozen = basis.get("reference_policy")
    child_policy = {k: v for k, v in load_policy({k: frozen[k] for k in POLICY_FIELDS if k in frozen}
                                                 if frozen else None).items() if k != "schema"}
    # The subject admission holds in the child at least as it did in the parent (an adaptive parent required it).
    required = child_policy["subject_reference_before_video"] or \
        run_policy(parent.config)["subject_reference_before_video"] or adaptive(parent)
    child_policy["subject_reference_before_video"] = required
    new = new_content(parent.scene.world, parent.case(case_id))
    subject = [r for r in found if r.get("purpose") == "subject"]
    admission = "NOT_NEEDED" if not (required and new) else "PASSED_IN_PARENT" if subject else "REQUIRED_IN_CHILD"
    videos = [a for a in row["attempts"] if a["stage"] == "VIDEO" and a["status"] != "SUPERSEDED"]
    last = videos[-1] if videos else {}
    with_gt = policy == "gt_full_caption" or bool(found)
    return {"schema": H3_INPUTS_SCHEMA, "with_gt": with_gt,
            "round_config": {"input_policy": policy, "reference_policy": child_policy},
            "input_policy_basis": basis, "references": found,
            "order": ["proxy"] + (["original_gt"] if with_gt else []) + [r["purpose"] for r in found],
            "subject_admission": {"status": admission, "introduces": new,
                                  "images": [r["sha256"] for r in subject]},
            "prompt": {"compiler": "video_full" if policy == "gt_full_caption" else "video_short",
                       "composed": "afresh for the child's first VIDEO by the first round's compiler and the "
                                   "frozen templates; repairs append",
                       "parent_prompt": "not used",
                       "parent_last_rework": {"attempt": last.get("id"), "review": last.get("review"),
                                              "use": "provenance only"}},
            "parent": {"run": parent.config["id"], "case_id": case_id, "status": row["status"],
                       "input_policy": parent.config["input_policy"], "renderer": parent.config["renderer"]["name"]}}


def parent_reference(ref):
    """Check a child-run reference against its parent run: still a PASS image of that case, unchanged.

    A carried image is admitted the same way at every child VIDEO that uses it: the parent case must
    still be exhausted and free of a reference stop, and the image unretracted with the same bytes.
    """
    from . import Run
    origin = ref["parent_image"]
    require(sha256_file(ref["path"]) == ref["sha256"], f"Reference {ref['path']} changed since the parent recorded it")
    found = original_h3_inputs(Run(origin["run"]), origin["case_id"], references_only=True)["references"]
    require(ref["sha256"] in {r["sha256"] for r in found},
            f"Reference {ref['path']} is not a current PASS image of {origin['run']} {origin['case_id']}")
    return ref


def _review_target(run, row, case_id, image, request, crop_id):
    """Bind a crop to its source region so a scoped verdict cannot approve the whole image."""
    image_id = image["id"]
    if crop_id is None:
        require(image["status"] == "GENERATED",
                f"{case_id} {image_id} is {image['status']}; only a generated image is reviewed")
        require(review_retry_left(run, image) > 0 or not image.get("review_failures"),
                f"{case_id} {image_id}: its review retries are used up ({image.get('review_failures')} technical failures)")
        folder = run.root / "calls" / image["call_id"]
        receipt = folder / "provider-receipt.json"
        provider = read(receipt).get("provider", "unknown") if receipt.is_file() else "unknown"
        media = {"image": verify(image["output"], run.root), "target_proxy": folder / "target.png"}
        return media, f"image:{provider}", None

    from PIL import Image

    entry = _entry(row, image_id, crop_id)
    require(entry["status"] == "AWAITING_SCOPED_REVIEW", f"{case_id} {image_id} {crop_id} is {entry['status']}")
    record = sealed(verified_read(entry["record"], run.root))
    with Image.open(verify(record["source_image"], run.root)) as source:
        scope = {"kind": "crop", "box": record["crop_box"], "source_size": list(source.size),
                 "region": record["region"], "entities": record["entities"], "record": entry["record"]}
    media = {"image": verify(record["image"], run.root), "target_proxy": verify(request["image_bindings"][0]),
             "crop_scope": scope}
    return media, "image:crop", entry.get("attempt") or 1


def review(run, case_id, image_id, agent_settings, *, crop_id=None):
    """Charge one independent review. Technical failures never imply a quality verdict."""
    from ...review import assign, execute

    state = sync(run, case_id)
    require(not run.pending_agent_calls(case_id, state), "Execution failed; earlier agent results are pending settlement")
    row = state["cases"][case_id]
    image = _image(row, image_id)
    request = verified_read(image["request"], run.root)
    media, producer, crop_number = _review_target(run, row, case_id, image, request, crop_id)
    media.update(gt=run.scene.reference, frame=request["frame"], proxy=run.root / row["bindings"]["proxy"]["path"])
    attempt = image_id if crop_id is None else f"{image_id}-{crop_id}"
    reviewer = f"{agent_settings['transport']}:{agent_settings.get('model', agent_settings['transport'])}"
    identities = [{"path": str(verify(b)), "role": role}
                  for role, b in zip(request["input_roles"][2:], request["image_bindings"][2:])]
    packet = assign(run.root, case=run.case(case_id), attempt={"id": attempt, "prompt": request["prompt"]},
                    policy=run.config["policy"], stage="IMAGE", reviewer=reviewer, producer=producer, media=media,
                    frames=run.config["proxy"]["frames"], fps=run.config["proxy"]["fps"],
                    semantics=run.scene.semantics, extra_evidence=identities)
    token = packet["token"]
    runner = run.charged_agent(f"review-{token}", stage="REVIEW", limit=None, case_id=case_id, attempt=attempt)
    if (agent_settings.get("transport") == "fixture" and not agent_settings.get("fixture_output")
            and run.config.get("mode") == "fixture"):
        agent_settings = {**agent_settings, "fixture_output": _fixture_image_output(
            run, packet, image_id, agent_settings, crop_number=crop_number)}
    outcome = execute(run.root, packet, agent_settings, call_agent=runner, templates=run.template)
    summary = {k: outcome.get(k) for k in ("status", "verdict", "failing_checks", "reason", "reviewer")}
    summary.update(case_id=case_id, attempt=image_id, stage="IMAGE", purpose=image["purpose"])
    if crop_id is not None:
        summary.update(crop=crop_id, scope="crop")
    with run.store.transaction() as state:
        state["reviews"][token] = summary
    if crop_id is None:
        record_review(run, case_id, image_id, token)
    else:
        record_crop_review(run, case_id, image_id, crop_id, token)
    note_review_failure(run, case_id, image_id, outcome, token, crop_id=crop_id)
    return outcome


def _fixture_image_output(run, packet, image_id, settings, *, crop_number=None):
    """Build a fixture verdict with configurable rework, alignment and validation failures."""
    import json
    import time
    from ...agents.transport import fill_schema
    from ...review import _fixture_hints, review_schema
    output = fill_schema(review_schema(packet), {k: v for k, v in _fixture_hints(packet).items()
                                                 if k != "evidence_frames"})
    output.update(coverage="whole image inspected (fixture)", observations="fixture whole-image inspection",
                  independent=True, no_production_involvement=True)
    purpose = read(run.root / "calls" / f"{packet['case_id']}-{image_id}" / "request.json")["purpose"]
    rework = settings.get("fixture_image_rework") or []
    until = settings.get("fixture_image_rework_until")
    if crop_number is not None:
        crop_until = settings.get("fixture_crop_rework_until")
        failing = crop_until is not None and crop_number < int(crop_until)
    else:
        failing = (rework is True or purpose in rework) and (until is None or int(image_id.lstrip("i")) < int(until))
    if failing and output["checks"]:
        output["checks"][sorted(output["checks"])[0]] = "REWORK"
        output["verdict"] = "REWORK"
    if packet.get("image_repair_instruction"):
        output["repair_instruction"] = ("Render the required structures with the target count and state."
                                         if failing else "")
    invalid = int(settings.get("fixture_image_invalid") or 0)
    if invalid:
        seen = [v for v in run.store.snapshot().get("reviews", {}).values()
                if v.get("stage") == "IMAGE" and v.get("case_id") == packet["case_id"]]
        if len(seen) < invalid:
            # Exercise validation with a verdict that contradicts its checks.
            if output.get("checks"):
                output["checks"][sorted(output["checks"])[0]] = "REWORK"
                output["verdict"] = "PASS"
    if settings.get("fixture_image_alignment"):
        output["subject_alignment_action"] = settings["fixture_image_alignment"]
    if settings.get("fixture_delay_seconds"):
        time.sleep(float(settings["fixture_delay_seconds"]))
    path = run.root / "reviews" / packet["token"] / "fixture-output.json"
    path.write_text(json.dumps(output))
    return str(path)


# ------------------------------------------------------------------ technical failures
# Technical retries use fresh call IDs and a separate retry allowance.
# Uncertain sends require reconciliation before another attempt.

TECH_SKIPPED = "REVIEW_SKIPPED"
TECH_SCHEMA = "worldharness-technical-failures-v1"


def review_retry_budget(run) -> int:
    return int(run.config["budgets"].get("review_retry_budget", 2))


def quality_used(images, round_index) -> list:
    """The IMAGE attempts of a round that count in `max_image_attempts_per_round` (a definitely failed
    generation is a technical failure and does not)."""
    return [i for i in images if i["round"] == round_index and i["status"] != "FAILED"]


def crop_policy(run):
    """The run's frozen automatic-crop rule, or None (runs frozen without it never crop automatically)."""
    crop_rule = run_policy(run.config).get("crop_fallback")
    return crop_rule if crop_rule and crop_rule.get("enabled") else None


def review_retry_left(run, entry) -> int:
    return review_retry_budget(run) + 1 - int(entry.get("review_failures", 0))


def _entry(row, image_id, crop_id=None):
    image = _image(row, image_id)
    if crop_id is None:
        return image
    found = next((c for c in image.get("crops", []) if c["id"] == crop_id), None)
    require(found, f"No crop {crop_id} of {image_id}")
    return found


def note_review_failure(run, case_id, image_id, outcome, token, *, crop_id=None):
    """Count one review without a verdict on the image (or crop); used up -> REVIEW_SKIPPED. Returns the entry."""
    if outcome.get("status") == "SUBMITTED":
        return None
    budget = review_retry_budget(run)
    with run.store.transaction() as state:
        entry = _entry(state["cases"][case_id], image_id, crop_id)
        failures = int(entry.get("review_failures", 0)) + 1
        entry.setdefault("failed_reviews", []).append({"review": token, "status": outcome.get("status"),
                                                       "reason": str(outcome.get("reason", ""))[:300],
                                                       "retry": failures > 1})
        entry["review_failures"] = failures
        if failures > budget:
            entry["status"] = TECH_SKIPPED
            entry["technical"] = {"stage": "IMAGE_REVIEW", "failures": failures, "retry_budget": budget,
                                  "verdict": None, "at": now()}
        run.store.event(state, "IMAGE_REVIEW_TECHNICAL_FAILURE", case_id=case_id, attempt=image_id, crop=crop_id,
                        failures=failures, skipped=failures > budget)
        return dict(entry)


def generation_failures(row, purpose, round_index) -> int:
    """Definitely failed IMAGE sends of this need since the user's last `retry` (a reconciled-FAILED
    uncertain send counts too: it is settled and gave no image)."""
    failed = [i for i in row.get("images", []) if i["purpose"] == purpose and i["round"] == round_index
              and i["status"] == "FAILED"]
    return len(failed) - int((row.get("image_generation_reset") or {}).get(f"{purpose}:{round_index}", 0))


def _charged_image_ids(run, case_id, purpose, round_index, state):
    charged = set()
    for image in state['cases'][case_id].get('images', []):
        call_id = image['call_id']
        intent = run.root / 'calls' / call_id / 'send-intent.json'
        call = state['calls'].get(call_id, {})
        if call.get('status') not in ledger.CHARGED and not intent.exists():
            continue
        request = read(verify(image['request'], run.root))
        require(request['call_id'] == call_id and request['case_id'] == case_id
                and request['stage'] == 'IMAGE', 'IMAGE send accounting belongs to another request')
        if intent.exists():
            require(read(intent)['request'] == image['request'], 'IMAGE send intent request changed')
        if request['purpose'] == purpose and request['round'] == round_index:
            charged.add(call_id)
    return charged


def image_send_allowance(run, case_id, purpose, round_index, state=None):
    """An optional retry decision caps new IMAGE intents, including failed or uncertain sends."""
    state = run.store.snapshot() if state is None else state
    binding = state['cases'][case_id].get('image_send_grants', {}).get(f'{purpose}:{round_index}')
    if not binding:
        return None
    grant = sealed(read(verify(binding, run.root)))
    require((grant['schema'], grant['decision']) in (
                ('worldharness-technical-failure-decision-v1', 'retry'),
                ('worldharness-image-send-grant-v1', 'authorize'))
            and grant['configuration'] == artifact(run.root / 'run.json', run.root),
            'IMAGE send grant belongs to another configuration')
    if grant['decision'] == 'authorize':
        verify(grant['previous_grant'], run.root)
    scopes = [s for s in grant['image_send_scopes'] if (s['case_id'], s['purpose'], s['round']) ==
              (case_id, purpose, round_index)]
    require(len(scopes) == 1 and type(grant['image_send_cap']) is int and grant['image_send_cap'] > 0,
            'IMAGE send grant has invalid scope or cap')
    charged = _charged_image_ids(run, case_id, purpose, round_index, state)
    baseline = set(scopes[0]['baseline_calls'])
    require(baseline <= charged, 'IMAGE send grant history changed')
    used = len(charged - baseline)
    return {'limit': grant['image_send_cap'], 'used': used, 'remaining': max(0, grant['image_send_cap'] - used),
            'grant': binding}


def require_image_send(run, case_id, purpose, round_index, state):
    allowance = image_send_allowance(run, case_id, purpose, round_index, state)
    require(allowance is None or allowance['remaining'] > 0,
            f'{case_id}: authorized IMAGE send cap exhausted; no new IMAGE send')


def _image_send_summary(run, state):
    scopes = []
    for cid, row in sorted(state['cases'].items()):
        round_index = _round(row)
        for key in sorted(row.get('image_send_grants', {})):
            purpose, number = key.rsplit(':', 1)
            if int(number) != round_index:
                continue
            allowance = image_send_allowance(run, cid, purpose, round_index, state)
            if allowance['remaining']:
                continue
            images = row.get('images', [])
            open_work = [f'{book}:{call_id}' for book in ('calls', 'agent_calls')
                         for call_id, call in state[book].items() if call.get('case_id') == cid
                         and call['status'] in ('INTENT', 'RUNNING', 'UNCERTAIN')]
            open_work += [i['id'] for i in images if i['status'] in OPEN]
            open_work += [f"{i['id']}/{c['id']}" for i in images for c in i.get('crops', [])
                          if c['status'] == 'AWAITING_SCOPED_REVIEW']
            scopes.append({'case_id': cid, 'purpose': purpose, 'round': round_index,
                'previous_grant': allowance['grant'], 'limit': allowance['limit'], 'used': allowance['used'],
                'baseline_calls': sorted(_charged_image_ids(run, cid, purpose, round_index, state)),
                'quality_used': [i['id'] for i in quality_used(images, round_index)],
                'quality_limit': run_policy(run.config)['max_image_attempts_per_round'],
                'open_work': sorted(open_work), 'technical_stop': technical_stop(run, row, purpose, round_index),
                'status': row['status'], 'capped': is_capped(row), 'waiting': waiting_for(row),
                'case_state_sha256': digest(row)})
    return seal({'schema': 'worldharness-image-send-summary-v1',
        'configuration': artifact(run.root / 'run.json', run.root), 'scopes': scopes,
        'calls_used': ledger.budget_used(state), 'max_sends': run.send_limit(state=state)})


def authorize_image_sends(run, *, grant_id=None, case_id=None, purpose=None, round_index=None,
                          image_send_cap=None, summary_sha256=None, actor=None, evidence=None):
    """Show exhausted send scopes, or append a user grant without resetting any other budget."""
    if grant_id is None:
        require(all(v is None for v in (case_id, purpose, round_index, image_send_cap, summary_sha256, actor, evidence)),
                'An IMAGE send authorization needs a grant_id')
        return _image_send_summary(run, run.store.snapshot())
    identifier(grant_id)
    require(type(image_send_cap) is int and image_send_cap > 0, 'IMAGE send cap must be a positive integer')
    require(isinstance(actor, str) and actor.strip() and isinstance(evidence, str) and evidence.strip(),
            'Actual actor and user authorization evidence required')
    require(isinstance(case_id, str) and isinstance(purpose, str) and purpose in ROLES
            and type(round_index) is int and round_index >= 0
            and isinstance(summary_sha256, str) and summary_sha256, 'Specify the displayed IMAGE send scope and summary')
    request = {'id': grant_id, 'case_id': case_id, 'purpose': purpose, 'round': round_index,
               'image_send_cap': image_send_cap, 'summary_sha256': summary_sha256, 'actor': actor, 'evidence': evidence}
    path = run.root / 'image-send-grants' / (grant_id + '.json')
    with run.store.transaction() as state:
        existing = sealed(read(path)) if path.exists() else None
        if existing:
            require(all(existing.get(k) == v for k, v in request.items()) and
                    existing['configuration'] == artifact(run.root / 'run.json', run.root),
                    'Existing IMAGE send authorization changed')
            binding = artifact(path, run.root)
            if any(e.get('kind') == 'IMAGE_SEND_AUTHORIZED' and e.get('grant') == binding for e in state['events']):
                return existing
        summary = _image_send_summary(run, state)
        require(summary['sha256'] == summary_sha256, 'IMAGE send summary changed; show it again before authorizing')
        found = [s for s in summary['scopes'] if (s['case_id'], s['purpose'], s['round']) ==
                 (case_id, purpose, round_index)]
        require(len(found) == 1, 'Authorize only a current exhausted IMAGE send scope')
        scope = found[0]
        require(not scope['open_work'], 'Settle IMAGE calls, images and crops before authorizing sends')
        require(not scope['technical_stop'], 'Resolve technical failures separately before authorizing IMAGE sends')
        require(scope['status'] not in ('PASS', 'DROPPED') and not scope['capped'] and scope['waiting'] != 'closed',
                'The case is already final; an IMAGE send grant cannot reopen it')
        require(len(scope['quality_used']) < scope['quality_limit'], 'Frozen IMAGE quality allowance is exhausted')
        require(summary['calls_used'] < summary['max_sends'], 'Run send budget is exhausted')
        body = {'schema': 'worldharness-image-send-grant-v1', 'decision': 'authorize', **request,
                'configuration': summary['configuration'], 'summary': summary,
                'previous_grant': scope['previous_grant'], 'image_send_scopes': [{k: scope[k]
                    for k in ('case_id', 'purpose', 'round', 'baseline_calls')}]}
        if existing:
            require({k: v for k, v in existing.items() if k not in ('at', 'sha256')} == body,
                    'Interrupted IMAGE send authorization changed')
            record = existing
        else:
            record = seal({**body, 'at': now()})
            write_new(path, record)
        binding = artifact(path, run.root)
        state['cases'][case_id]['image_send_grants'][f'{purpose}:{round_index}'] = binding
        run.store.event(state, 'IMAGE_SEND_AUTHORIZED', grant=binding, case_id=case_id, actor=actor)
        return record


def note_generation_failure(run, case_id, image_id) -> bool:
    """Record a definite provider failure of an IMAGE send; True when its retries are used up."""
    budget = review_retry_budget(run)
    with run.store.transaction() as state:
        row = state["cases"][case_id]
        image = _image(row, image_id)
        require(image["status"] == "FAILED", f"{case_id} {image_id} is {image['status']}, not a failed generation")
        count = generation_failures(row, image["purpose"], image["round"])
        image["technical"] = {"stage": "IMAGE_GENERATE", "failures": count, "retry": count > 1,
                              "retry_budget": budget, "reason": image.get("error", ""), "at": now()}
        return count > budget


def _size_correction(run, row, image):
    binding = (row.get('image_size_corrections') or {}).get(image['call_id'])
    if not binding:
        return None
    record = sealed(read(verify(binding, run.root)))
    require(record.get('schema') == 'worldharness-image-size-correction-v1'
            and record['call_id'] == image['call_id'] and record['request'] == image['request']
            and record['receipt'] == image.get('receipt'), 'IMAGE size correction names different evidence')
    require(read(verify(record['run'], run.root)) == run.config, 'IMAGE size correction names another run')
    request = read(verify(record['request'], run.root))
    verify(record['receipt'], run.root)
    intent = read(verify(record['intent'], run.root))
    require(intent['request'] == record['request'] and intent['call_id'] == image['call_id'],
            'IMAGE size correction differs from its charged intent')
    require(record['case_id'] == request['case_id'] and record['actor'] and record['evidence'],
            'IMAGE size correction lacks its case or operator evidence')
    from ...proxy.media import reference_size
    expected = 'x'.join(map(str, reference_size(request['target_size'], min_pixels=655360)))
    require(record['size'] == expected and expected != request['size'], 'IMAGE size correction is no longer applicable')
    return binding


def authorize_size_correction(run, case_id, image_id, *, actor, evidence):
    """Authorize a new IMAGE with a corrected canvas; never grant retries or resend the rejected call."""
    import json
    import re
    from ...proxy.media import reference_size
    require(isinstance(actor, str) and actor.strip() and isinstance(evidence, str) and evidence.strip(),
            'A size correction needs the operator and the actual correction reason')
    with run.store.transaction() as state:
        row = state['cases'][case_id]
        image = _image(row, image_id)
        call = state['calls'].get(image['call_id'], {})
        require(image['status'] == call.get('status') == 'FAILED' and call.get('stage') == 'IMAGE'
                and call.get('case_id') == case_id and image.get('retryable') is False,
                'Size correction requires a definitely failed, rejected IMAGE call')
        require(image['round'] == _round(row) and not any(i['status'] in OPEN for i in row.get('images', []))
                and not any(c.get('case_id') == case_id and c['status'] in ('INTENT', 'RUNNING', 'UNCERTAIN')
                            for c in state['calls'].values()), 'Settle this case before correcting an IMAGE size')
        request = read(verify(image['request'], run.root))
        require(call.get('receipt') == image.get('receipt'), 'IMAGE receipt bindings differ')
        receipt = read(verify(image['receipt'], run.root))
        intent_path = run.root / 'calls' / image['call_id'] / 'send-intent.json'
        intent = read(intent_path)
        require(intent['request'] == image['request'] and intent['call_id'] == image['call_id']
                and request['call_id'] == image['call_id'] and request['case_id'] == case_id,
                'Rejected IMAGE request differs from its charged intent')
        require(receipt.get('status') == 'FAILED' and receipt.get('failure') == 'provider_rejected'
                and receipt.get('http_status') == 400 and receipt.get('retryable') is False
                and receipt.get('error_code') in (None, 'invalid_image_size', 'invalid_request_error'),
                'Only an explicit IMAGE size rejection can be corrected')
        try:
            message = json.loads(receipt['error'])['error']['message']
        except (KeyError, TypeError, ValueError):
            message = ''
        match = re.fullmatch(r'invalid image size: total pixels must not be less than ([1-9]\d*) '
                             r'\(got "([1-9]\d*)x([1-9]\d*)"\)', message) if isinstance(message, str) else None
        require(match, 'Provider rejection is not an evidenced minimum-pixel error')
        minimum, width, height = map(int, match.groups())
        require(request['size'] == f'{width}x{height}' and request.get('target_size') == [width, height]
                and width * height < minimum, 'Provider size rejection does not match the frozen request')
        size = reference_size([width, height], min_pixels=655360)
        require(size[0] * size[1] >= minimum, 'Current output canvas does not resolve the provider rejection')
        body = {'schema': 'worldharness-image-size-correction-v1', 'run': artifact(run.root / 'run.json', run.root),
                'case_id': case_id, 'call_id': image['call_id'], 'request': image['request'],
                'receipt': image['receipt'], 'intent': artifact(intent_path, run.root),
                'size': 'x'.join(map(str, size)), 'actor': actor, 'evidence': evidence}
        path = run.root / 'technical-failures' / f"image-size-{image['call_id']}.json"
        if path.exists():
            old = sealed(read(path))
            require({k: v for k, v in old.items() if k not in ('at', 'sha256')} == body,
                    'Existing IMAGE size correction changed')
        else:
            write_new(path, seal({**body, 'at': now()}))
        binding = artifact(path, run.root)
        corrections = row.setdefault('image_size_corrections', {})
        if image['call_id'] in corrections:
            require(corrections[image['call_id']] == binding, 'Recorded IMAGE size correction changed')
            return binding
        corrections[image['call_id']] = binding
        run.store.event(state, 'IMAGE_SIZE_CORRECTION', case_id=case_id, call_id=image['call_id'], correction=binding)
        return binding


def technical_stop(run, row, purpose, round_index):
    """A provider rejection or exhausted retry budget that stops this reference need."""
    for image in reversed(row.get("images", [])):
        if (image["purpose"] == purpose and image["round"] == round_index
                and image["status"] == "FAILED" and image.get("retryable") is False
                and not _size_correction(run, row, image)):
            return {"stage": "IMAGE_GENERATE", "failures": generation_failures(row, purpose, round_index),
                    "retryable": False, "reason": image.get("error", "")}
    if generation_failures(row, purpose, round_index) > review_retry_budget(run):
        return {"stage": "IMAGE_GENERATE", "failures": generation_failures(row, purpose, round_index)}
    for image in row.get("images", []):
        if image["purpose"] != purpose or image["round"] != round_index:
            continue
        for entry in [image] + image.get("crops", []):
            if entry.get("status") == TECH_SKIPPED:
                return {"stage": "IMAGE_REVIEW", "failures": entry.get("review_failures", 0)}
    return None


def _touches(check, targets, purpose, check_targets):
    return bool(set(check_targets.get(check, [])) & set(targets)) or (purpose == "subject" and "subject" in check)


def crop_sources(run, case_id, purpose, round_index):
    """REWORK whole images of this need, best first, each with the reason for its place.

    An image whose failing checks do not touch the target structures (the scene's `check_targets`;
    for a subject, the subject checks) comes first; otherwise the newest first.
    """
    from .references.selection import settings
    row = run.store.snapshot()["cases"][case_id]
    check_targets = settings(run.scene.review)["check_targets"]
    out = []
    for image in reversed(row.get("images", [])):
        if image["purpose"] != purpose or image["round"] != round_index or image["status"] != "REWORK":
            continue
        selection = read(run.root / "calls" / image["call_id"] / "selection.json")
        failing = (image.get("reviews") or [{}])[-1].get("failing_checks") or []
        touching = [c for c in failing if _touches(c, selection.get("targets", []), purpose, check_targets)]
        out.append({"image": image["id"], "failing_checks": failing, "touching_targets": touching})
    clean = [s for s in out if not s["touching_targets"]]
    rest = [s for s in out if s["touching_targets"]]
    for s in clean:
        s["basis"] = "its failing checks do not touch the target structures"
    for s in rest:
        s["basis"] = "every remaining REWORK image's failing checks touch the targets; newest first"
    return clean + rest


def subject_required_box(selection, size, *, margin):
    """The smallest automatic subject crop: the whole subject and its support, plus `margin` x the
    subject box's longer side of background on every side (clipped only by the image edge)."""
    from .references.selection import _union
    frame = selection.get("size")
    subject = selection.get("subject") or {}
    require(frame and subject.get("bbox") and subject.get("support_bbox"),
            "A subject crop needs the projection boxes of the subject and its support")
    sx, sy = size[0] / frame[0], size[1] / frame[1]
    b = _union([subject["bbox"], subject["support_bbox"]])
    s = subject["bbox"]
    pad = margin * max((s[2] - s[0]) * sx, (s[3] - s[1]) * sy)
    box = [b[0] * sx - pad, b[1] * sy - pad, b[2] * sx + pad, b[3] * sy + pad]
    return [max(0, int(box[0])), max(0, int(box[1])), min(size[0], int(round(box[2] + 0.4999))),
            min(size[1], int(round(box[3] + 0.4999)))]


def check_subject_crop(selection, size, crop_box, *, margin):
    """Refuse a subject crop that cuts the subject or its support or leaves too little background."""
    from .references.selection import check_crop
    return check_crop(crop_box, size, subject_required_box(selection, size, margin=margin))


def _subject_margin(run):
    from .references.selection import settings
    return max(crop_policy(run)["subject_margin"], settings(run.scene.review)["subject_crop_margin"])


def _auto_box(run, selection, size, attempt):
    """The box of automatic crop number `attempt` (0, 1, ...): the required box, widened each time."""
    from .references.selection import required_box, settings
    config = settings(run.scene.review)
    if selection["purpose"] == "subject":
        margin = _subject_margin(run)
        boxes = [subject_required_box(selection, size, margin=margin * (1 + attempt)),
                 required_box(selection, size, margin=config["subject_crop_margin"])]
    else:
        boxes = [required_box(selection, size, margin=config["crop_margin"] * (1 + attempt))]
    box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    if selection["purpose"] == "subject":
        check_subject_crop(selection, size, box, margin=_subject_margin(run))
    return box


def auto_crop(run, case_id, purpose, round_index, *, selection=None):
    """Make the next automatic crop of this need (no new IMAGE send). Returns the crop record, or
    {"unavailable": reason} when no REWORK image can be cropped within the rules."""
    from PIL import Image
    from ...core import HarnessError
    policy = crop_policy(run)
    require(policy, f"{case_id}: the run froze no automatic crop fallback")
    row = run.store.snapshot()["cases"][case_id]
    done = automatic_crops(row, purpose, round_index)
    attempt = len(done)
    require(attempt < policy["max_scoped_attempts"], f"{case_id}: {attempt} automatic crops already made")
    sources = crop_sources(run, case_id, purpose, round_index)
    if selection:
        key = reference_target(selection)
        ids = {i["id"] for i in row.get("images", []) if i.get("reference_target") == key}
        sources = [s for s in sources if s["image"] in ids]
    used = [c["source"] for c in done]
    # A later crop changes the source when there is another REWORK image, else widens the box.
    order = [s for s in sources if s["image"] not in used] + [s for s in sources if s["image"] in used]
    reasons = []
    for source in order:
        image = _image(row, source["image"])
        selection = read(run.root / "calls" / image["call_id"] / "selection.json")
        with Image.open(verify(image["output"], run.root)) as opened:
            size = opened.size
        try:
            box = _auto_box(run, selection, size, attempt)
            entities = (list(selection["subject"]["ids"]) if purpose == "subject" else
                        list(selection.get("targets", [])))
            region = ("the new subject with its support and surroundings" if purpose == "subject" else
                      _region_words(run, selection))
            basis = policy["basis"]
            record = crop(run, case_id, source["image"], crop_box=box, region=region,
                          entities=entities or [purpose], actor="controller:auto-crop",
                          authorization={"case_id": case_id, "actor": basis["actor"], "evidence": basis["evidence"]})
        except HarnessError as error:
            reasons.append(f"{source['image']}: {error}")
            continue
        with run.store.transaction() as state:
            entry = _entry(state["cases"][case_id], source["image"], record["crop"])
            entry.update(automatic=True, source=source["image"], attempt=attempt + 1,
                         choice={k: source[k] for k in ("basis", "failing_checks", "touching_targets")},
                         authorization_basis="reference_policy.crop_fallback.basis")
        return record
    reason = "; ".join(reasons) or "no REWORK image of this reference to crop"
    with run.store.transaction() as state:
        suffix = ":" + reference_target(selection) if selection else ""
        state["cases"][case_id].setdefault("reference_fallback", {})[f"{purpose}:{round_index}{suffix}"] = {
            "crop": "UNAVAILABLE", "reason": reason[:500], "at": now()}
    return {"unavailable": reason}


def automatic_crops(row, purpose, round_index) -> list:
    return [{**c, "source": c.get("source", i["id"])} for i in row.get("images", [])
            if i["purpose"] == purpose and i["round"] == round_index for c in i.get("crops", []) if c.get("automatic")]


def cap_subject(run, case_id, round_index):
    """A subject still without a PASS image after the whole-image allowance and the automatic crops."""
    policy = run_policy(run.config)
    with run.store.transaction() as state:
        row = state["cases"][case_id]
        require(not row.get("reference_stop"), f"{case_id} already stopped")
        crops = automatic_crops(row, "subject", round_index)
        row["reference_stop"] = {"reason": "SUBJECT_IMAGE_CAP", "purpose": "subject", "round": round_index,
                                 "max_image_attempts_per_round": policy["max_image_attempts_per_round"],
                                 "automatic_crops": [{"image": c["source"], "crop": c["id"], "status": c["status"]}
                                                     for c in crops],
                                 "crop_fallback": (row.get("reference_fallback") or {}).get(f"subject:{round_index}"),
                                 "video_without_subject": "REFUSED", "original_h3": "REFUSED", "sends_added": 0,
                                 "at": now()}
        row["status"] = "REFERENCE_CAPPED"
        run.store.event(state, "IMAGE_REVIEW", case_id=case_id, verdict="REWORK", stop="SUBJECT_IMAGE_CAP")
        return dict(row["reference_stop"])


def final_fallback(run, case_id, round_index, purpose):
    """Choose repair inputs after all reference images and crops fail.

    An adapted renderer keeps its approved references. The base renderer adds the original GT.
    """
    renderer = run.config["renderer"]
    lora = bool(renderer.get("lora"))
    return {"reason": f"no PASS {purpose} image or crop in round {round_index} (whole-image allowance and "
                      "automatic crops used up)",
            "renderer": renderer["name"], "renderer_lora": lora, "with_gt": not lora,
            "basis": ("the frozen renderer has a LoRA from an earlier round: preserve existing references + text repair, without GT" if lora else
                      "the frozen renderer is the original H3 (no LoRA): proxy + GT + text repair"),
            "crop_fallback": (run.store.snapshot()["cases"][case_id].get("reference_fallback") or {}).get(
                f"{purpose}:{round_index}")}


def _uncertain_generations(run, state):
    rows = []
    for call_id, call in sorted(state.get("calls", {}).items()):
        if call["status"] != "UNCERTAIN" or call.get("stage") not in ("IMAGE", "VIDEO"):
            continue
        evidence = run._call_evidence(Path(call["folder"]))
        outputs = {k: v.get("sha256") for k, v in (evidence.get("outputs") or {}).items()}
        rows.append({"call_id": call_id, "stage": call["stage"], "case_id": call.get("case_id"),
                     "attempt": call.get("attempt"), "error": str(call.get("error", ""))[:300],
                     "outputs": outputs, "output_exists": bool(outputs),
                     "process_alive": (evidence.get("send_intent") or {}).get("process_alive"),
                     "action": "inspect with `aw run recover`, settle with `aw run reconcile` (never retried)"})
    return rows


def technical_failures(run) -> dict:
    """Summarize exhausted retries by stage and case without changing the run.

    Report potentially billed IMAGE sends and list uncertain calls separately
    for reconciliation.
    """
    state = run.store.snapshot()
    rows = []
    for case_id, row in sorted(state["cases"].items()):
        if waiting_for(row) == "closed":
            continue
        if waiting_for(row) == "user":
            failure = row.get("failure") or row.get("skipped") or {}
            attempt = next((a for a in row["attempts"] if a["id"] == failure.get("attempt")), {})
            if failure.get("stage") == "generation" or row["status"] == "GENERATION_SKIPPED":
                rows.append({"stage": "VIDEO_GENERATE", "case_id": case_id, "attempt": failure.get("attempt"),
                             "failures": failure.get("failures", failure.get("send_failures", 0)),
                             "sends": failure.get("sends", []),
                             "reasons": [str(f.get("reason", ""))[:200] for f in attempt.get("failed_sends", [])]
                             or [str(failure.get("reason", ""))[:200]]})
            else:
                rows.append({"stage": "VIDEO_REVIEW", "case_id": case_id, "attempt": failure.get("attempt"),
                             "failures": failure.get("failures", failure.get("review_failures", 0)),
                             "reasons": [str(f.get("reason", ""))[:200] for f in attempt.get("failed_reviews", [])]
                             or [str(failure.get("reason", ""))[:200]]})
        for image in row.get("images", []):
            for entry, crop_id in [(image, None)] + [(c, c["id"]) for c in image.get("crops", [])]:
                if entry.get("status") == TECH_SKIPPED:
                    rows.append({"stage": "IMAGE_REVIEW", "case_id": case_id, "attempt": image["id"], "crop": crop_id,
                                 "purpose": image["purpose"], "failures": entry.get("review_failures", 0),
                                 "reasons": [f["reason"] for f in entry.get("failed_reviews", [])]})
        needs = sorted({(i["purpose"], i["round"]) for i in row.get("images", [])})
        for purpose, round_index in needs:
            count = generation_failures(row, purpose, round_index)
            stop = technical_stop(run, row, purpose, round_index)
            if stop and stop["stage"] == "IMAGE_GENERATE":
                failed = [i for i in row["images"] if i["purpose"] == purpose and i["round"] == round_index
                          and i["status"] == "FAILED"]
                rows.append({"stage": "IMAGE_GENERATE", "case_id": case_id, "attempt": failed[-1]["id"],
                             "purpose": purpose, "failures": count,
                             "retryable": stop.get("retryable", True),
                             "possibly_billed": _possibly_billed(failed, state),
                             "reasons": [str(i.get("error", ""))[:200] for i in failed[-count:]]})
    counts = {}
    for r in rows:
        counts[r["stage"]] = counts.get(r["stage"], 0) + 1
    body = {"schema": TECH_SCHEMA, "run": run.config["id"], "retry_budget": review_retry_budget(run),
            "pending": rows, "counts": counts, "cases": sorted({r["case_id"] for r in rows}),
            "possibly_billed_sends": sum(r.get("possibly_billed", 0) for r in rows
                                         if r["stage"] in ("IMAGE_GENERATE", "IMAGE_REVIEW")),
            "uncertain_generations": _uncertain_generations(run, state)}
    body["sha256"] = digest({k: body[k] for k in ("run", "pending", "counts")})
    return body


def _possibly_billed(images, state) -> int:
    """Count failed IMAGE sends that may have been billed despite a missing response."""
    count = 0
    for image in images:
        call = state.get("calls", {}).get(image.get("call_id"), {})
        if call.get("possibly_billed") or (image.get("possibly_billed")):
            count += 1
    return count



def present_technical_failures(run) -> dict:
    """Write the summary the user is shown; a decision binds to its hash (as a gate binds to its presentation)."""
    summary = technical_failures(run)
    path = run.root / "technical-failures" / f"summary-{summary['sha256'][:12]}.json"
    if not path.exists():
        write(path, {**summary, "presented_at": now()})
    with run.store.transaction() as state:
        state["technical_failure_summary"] = {"sha256": summary["sha256"], "path": str(path.relative_to(run.root))}
    return {**summary, "presentation": str(path)}


def decide_technical_failures(run, *, decision, cases, actor, evidence, image_send_cap=None):
    """Apply the operator's retry or mark decision to the presented failure summary.

    A retry resets the selected counters while retaining the failure history.
    An optional image_send_cap limits new sends per need within the run budget.
    Mark closes the cases without a quality label.
    """
    require(decision in ("retry", "mark"), "Decide retry or mark")
    require(actor and str(evidence or "").strip(), "A decision needs the actor and the user's actual words")
    require(image_send_cap is None or (decision == 'retry' and type(image_send_cap) is int and image_send_cap > 0),
            'An IMAGE send cap is a positive integer on a retry decision')
    shown = run.store.snapshot().get("technical_failure_summary")
    require(shown, "Show the summary first: aw run technical-failures RUN")
    summary = technical_failures(run)
    require(summary["sha256"] == shown["sha256"],
            "The technical failures changed since they were shown; show them again before deciding")
    cases = sorted(set(cases or summary["cases"]))
    require(cases and set(cases) <= set(summary["cases"]), f"Decide only listed cases {summary['cases']}")
    if decision == "retry":
        require(not any(r.get("retryable") is False for r in summary["pending"] if r["case_id"] in cases),
                "Provider rejected the request; a retry grant cannot resolve that rejection. "
                "Correct the request or provider configuration in a new run, or mark this case failed.")
    capped = {}
    if image_send_cap is not None:
        snapshot = run.store.snapshot()
        rows = [r for r in summary['pending'] if r['case_id'] in cases]
        require(all(r['stage'] == 'IMAGE_GENERATE' for r in rows),
                'An IMAGE send cap applies only to IMAGE generation retry decisions')
        scopes = []
        for r in rows:
            row = snapshot['cases'][r['case_id']]
            round_index = _image(row, r['attempt'])['round']
            require(round_index == _round(row), 'An IMAGE send cap requires the current round')
            scopes.append({'case_id': r['case_id'], 'purpose': r['purpose'], 'round': round_index,
                           'baseline_calls': sorted(_charged_image_ids(run, r['case_id'], r['purpose'],
                                                                      round_index, snapshot))})
        capped = {'image_send_cap': image_send_cap, 'image_send_scopes': scopes,
                  'configuration': artifact(run.root / 'run.json', run.root)}
    record = seal({"schema": "worldharness-technical-failure-decision-v1", "decision": decision, "cases": cases,
                   "summary_sha256": summary["sha256"], "summary": shown["path"],
                   "rows": [r for r in summary["pending"] if r["case_id"] in cases],
                   "actor": actor, "evidence": evidence, "at": now(), **capped})
    path = run.root / "technical-failures" / f"decision-{record['sha256'][:12]}.json"
    write(path, record)
    if decision == "retry":
        # VIDEO reviews: the run's own entry makes the case wait for a retry again, with a fresh budget.
        for case_id in cases:
            row = run.store.snapshot()["cases"][case_id]
            if waiting_for(row) == "user" and (row.get("failure") or {}).get("stage", "review") == "review":
                run.unskip_review(case_id, actor=actor,
                                  reason=f"technical-failure decision {record['sha256'][:12]}: {evidence}"[:500])
    with run.store.transaction() as state:
        for scope in record.get('image_send_scopes', []):
            cid, purpose, round_index = scope['case_id'], scope['purpose'], scope['round']
            require(not any(c.get('case_id') == cid and c['status'] in ('INTENT', 'RUNNING', 'UNCERTAIN')
                            for book in ('calls', 'agent_calls') for c in state[book].values())
                    and not any(i['status'] in OPEN for i in state['cases'][cid].get('images', [])),
                    'Settle IMAGE work before authorizing a send cap')
            require(_round(state['cases'][cid]) == round_index and
                    sorted(_charged_image_ids(run, cid, purpose, round_index, state)) == scope['baseline_calls'],
                    'IMAGE sends changed while authorizing the retry')
            previous = image_send_allowance(run, cid, purpose, round_index, state)
            require(previous is None or previous['remaining'] == 0,
                    'An unexhausted IMAGE send cap cannot be replaced')
            state['cases'][cid].setdefault('image_send_grants', {})[f'{purpose}:{round_index}'] = artifact(path, run.root)
        for case_id in cases:
            row = state["cases"][case_id]
            if decision == "mark":
                row["technical_failure"] = {"decision": artifact(path, run.root), "from_status": row["status"]}
                failure = dict(row.get("failure") or {})
                row["status"] = "FAILED"
                row["failure"] = {**failure, "waiting": "closed", "decision": artifact(path, run.root)}
                continue
            for image in row.get("images", []):
                for entry in [image] + image.get("crops", []):
                    if entry.get("status") == TECH_SKIPPED:
                        entry["status"] = "GENERATED" if entry is image else "AWAITING_SCOPED_REVIEW"
                        entry["review_failures"] = 0
                        entry.setdefault("retry_grants", []).append(artifact(path, run.root))
            for r in record["rows"]:
                if r["case_id"] != case_id:
                    continue
                if r["stage"] == "IMAGE_GENERATE":
                    key = f"{r['purpose']}:{_image(row, r['attempt'])['round']}"
                    failed = [i for i in row["images"] if f"{i['purpose']}:{i['round']}" == key
                              and i["status"] == "FAILED"]
                    row.setdefault("image_generation_reset", {})[key] = len(failed)
                if r["stage"] == "VIDEO_GENERATE":
                    # Restart send counters while retaining history and restoring the pre-failure status.
                    row["send_failures"] = 0
                    for attempt in row["attempts"]:
                        if attempt.get("send_failures"):
                            attempt["send_failures"] = 0
                            attempt.setdefault("retry_grants", []).append(artifact(path, run.root))
                    row["status"] = (row.get("failure") or {}).get("from_status") or "PROXY_READY"
                    row.pop("failure", None)
        state.setdefault("technical_failure_decisions", []).append(
            {"decision": decision, "cases": cases, "record": artifact(path, run.root), "actor": actor})
        state.pop("technical_failure_summary", None)
        run.store.event(state, "TECHNICAL_FAILURE_DECISION", decision=decision, cases=cases, actor=actor)
    return record


def check_first_references(policy, input_policy, references, round_index):
    """An optional frozen scene policy gates the first request before any provider work."""
    if policy is None or round_index != 0:return
    require(policy=='gt_and_subject_identities', 'Unknown scene first-reference policy')
    require(input_policy=='gt_full_caption', 'Scene first VIDEO requires GT plus subject identities')
    require(all(r.get('purpose')=='subject' for r in references),
            'Scene first VIDEO forbids supplementary environment references')
