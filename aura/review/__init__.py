"""Freeze review assignments and validate independent PASS or REWORK verdicts.

Technical failures carry no quality label. The INPUT template covers subject
revisions. The production proxy gate evaluates the renderer's report in code.
"""
from __future__ import annotations

import json
import uuid
from copy import deepcopy
from pathlib import Path

from ..agents import AgentCall, run as run_agent
from ..core import HarnessError, artifact, now, read, require, seal, sealed, write
from ..core.templates import load as load_template
from ..proxy.media import contact_sheet, frames_at
from .delivery import rgba_bytes as evidence_rgba
from .policy import OUTCOMES, VERSION, checks_for, error_types_for, escalated_time_alignment, kind_checks

TEMPLATE = "agents/reviewer"          # system prompt, prompts/agents/reviewer.md


def system_prompt(templates=None) -> tuple[str, dict]:
    """The reviewer's system prompt and its template binding (current file or a run's frozen copy)."""
    template = (templates or load_template)(TEMPLATE)
    return template.fill(), template.binding


def evidence_frames(frames):
    """Uniform VIDEO samples: start, 1/8, 1/4, 1/2, 3/5, 3/4, 7/8 and the last frame."""
    return sorted({0, frames // 8, frames // 4, frames // 2, 3 * frames // 5,
                   3 * frames // 4, 7 * frames // 8, frames - 1})


def result_schema(checks, frames, stage, *, supplemental=False, defects=False, error_types=(),
                  total_frames=None, structures=(), image_repair=False):
    check_props = {name: {"type": "string", "enum": list(OUTCOMES)} for name in checks}
    properties = {
        "verdict": {"type": "string", "enum": list(OUTCOMES)},
        "checks": {"type": "object", "properties": check_props, "required": sorted(checks),
                   "additionalProperties": False},
        "observations": {"type": "string", "minLength": 15, "maxLength": 6000},
        "coverage": {"type": "string", "minLength": 8, "maxLength": 2000,
                     "description": "What you inspected, in a sentence or two."},
        "independent": {"type": "boolean"},
        "no_production_involvement": {"type": "boolean"},
    }
    required = ["verdict", "checks", "observations", "coverage", "independent", "no_production_involvement"]
    if stage == "IMAGE" and image_repair:
        properties["repair_instruction"] = {"type": "string", "maxLength": 900,
            "description": "REWORK: positive target requirements covering the failed checks; PASS: empty string."}
        required.append("repair_instruction")
    if stage in ("VIDEO", "INPUT"):
        properties["evidence_frames"] = {"type": "array", "items": {"type": "integer"},
                                         "description": "Exactly the sampled frames you were given."}
        required.append("evidence_frames")
    if stage == "VIDEO" and supplemental:
        properties["supplemental_frames"] = {"type": "array", "items": {"type": "integer", "minimum": 0},
                                             "description": "Further frames you looked at with the look tool."}
        required.append("supplemental_frames")
    if defects:
        from . import defects as defects_mod
        properties["defects"] = defects_mod.schema(checks, error_types, frames, total_frames,
                                                   supplemental=supplemental, checklist=False,
                                                   structures=structures)
        required.append("defects")
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def _bind_media(path, run_root) -> dict:
    """Bind one media file, relative to `run_root` when it lives there and absolute otherwise."""
    resolved = Path(path).resolve(strict=True)
    if resolved.is_relative_to(Path(run_root).resolve()):
        return artifact(resolved, run_root)
    return artifact(resolved)


def _inside(path, run_root, folder, name):
    """`path` itself when it lives under the run, else a copy in the review folder (evaluations
    and ablations review media from another run's folder; the assignment holds its own bytes)."""
    path = Path(path)
    if path.resolve().is_relative_to(Path(run_root).resolve()):
        return path
    copy = folder / (name + path.suffix)
    copy.write_bytes(path.read_bytes())
    return copy


def case_kinds(case: dict) -> list:
    """The case's kinds: `kind`, plus `kinds` for a combined case (e.g. human + boundary)."""
    kinds = [case["kind"]] if case.get("kind") else []
    return kinds + [k for k in case.get("kinds", []) if k not in kinds]


def case_subjects(case: dict) -> list:
    """What the case introduces, in plain words: an encoded subject, or a batch case's subjects."""
    if case.get("subject"):
        return [str(case["subject"]).replace("_", " ")]
    names = [("person" if m.get("kind") == "articulated_person" else "object") + f" ({m.get('group') or m.get('id')})"
             for m in case.get("motion_subjects") or []]
    if names:
        return names
    return ["new objects"] if [e for e in case.get("additions") or []
                               if e.get("role") != "environment_fixture"] else []


def assign(run_root: Path, *, case: dict, attempt: dict, policy: dict, stage: str, reviewer: str,
           producer: str, media: dict, proxy_frames=None, frames=None, fps=None, reopen=None,
           semantics=None, extra_evidence=()) -> dict:
    """Freeze an assignment and its evidence under reviews/<token>/."""
    require(policy.get("review_structure_version") == VERSION,
            f"This policy was frozen under review structure {policy.get('review_structure_version')!r}; "
            f"only {VERSION} is reviewed")
    token = uuid.uuid4().hex
    folder = run_root / "reviews" / token
    folder.mkdir(parents=True)
    checks = checks_for(policy, stage)
    if stage == "INPUT":
        # Use scene checks for subject revisions. The proxy gate evaluates program checks separately.
        from .gate import contract as _contract
        program = set(_contract()["checks"])
        checks = {name: text for name, text in checks.items() if name not in program}
        require(checks, "An INPUT review needs at least one check the scene declares")
    subjects = case_subjects(case)
    if subjects and stage in ("VIDEO", "IMAGE"):
        for name, text in (policy.get("subject_checks") or {}).get(stage, {}).items():
            checks.setdefault(name, text)
    if (case.get("joints") or subjects) and stage in ("VIDEO", "IMAGE"):
        # Only a case with events (moving parts, subject actions) is asked about their order.
        for name, text in (policy.get("event_checks") or {}).get(stage, {}).items():
            checks.setdefault(name, text)
    if case.get("environment") and policy.get("construction_scope"):
        checks["construction_scope"] = policy["construction_scope"]
    kinds = case_kinds(case)
    for name, text in kind_checks(policy, kinds).items():
        checks.setdefault(name, text)

    evidence, selected, sampling, image_scope = [], [], None, None
    if stage == "VIDEO":
        from .sampling import select
        from .workspace import _side_by_side
        controls = read(media["controls"]) if media.get("controls") else None
        sampling = select(frames, fps, case, controls)
        selected = sampling["frames"]
        decoded = {"video": frames_at(media["video"], selected), "proxy": frames_at(media["proxy"], selected)}
        for index in selected:
            path = folder / f"pair-{index:04d}.png"
            _side_by_side(decoded["video"][index], decoded["proxy"][index], path,
                          label_left=f"generated frame {index}", label_right=f"proxy frame {index}")
            evidence.append({**artifact(path, run_root), "role": "pair"})
    elif stage == "INPUT":
        selected = evidence_frames(frames)
        images = contact_sheet(media["proxy"], folder / "proxy-sheet.jpg", selected)
        evidence = [{**artifact(folder / "proxy-sheet.jpg", run_root), "role": "proxy-sheet"}]
        for i, image in images.items():
            image.save(folder / f"proxy-{i:04d}.png")
            evidence.append({**artifact(folder / f"proxy-{i:04d}.png", run_root), "role": "proxy"})
    else:
        # A still has exactly one view: the target proxy frame the IMAGE call was made from.
        selected = [media["frame"]] if media.get("frame") is not None else []
        copies = [_inside(media["image"], run_root, folder, "image"),
                  _inside(media["target_proxy"], run_root, folder, "target")]
        if media.get("crop_scope"):
            require(stage == "IMAGE", "Crop scope is IMAGE-only")
            from .crops import scoped_target
            copies[1], image_scope = scoped_target(copies[0], copies[1], media["crop_scope"], folder)
        evidence = [{**artifact(copies[0], run_root), "role": "candidate"},
                    {**artifact(copies[1], run_root), "role": "target"}]
    if media.get("gt"):
        evidence.append({**artifact(_inside(media["gt"], run_root, folder, "gt"), run_root), "role": "gt"})
    extra_side = 640
    if extra_evidence and policy.get("budget"):
        from math import isqrt
        remaining = policy["budget"]["image_rgba_bytes"] - evidence_rgba(
            [Path(run_root) / entry["path"] for entry in evidence])
        extra_side = min(extra_side, isqrt(max(0, remaining) // (4 * len(extra_evidence))))
        require(extra_side >= 256, "Review budget cannot hold readable identity evidence")
    for index, extra in enumerate(extra_evidence):
        require(stage in ("IMAGE", "VIDEO"), "Identity evidence is for IMAGE or VIDEO")
        require(isinstance(extra, dict) and extra.get("role") and extra.get("path"),
                "Extra IMAGE evidence needs a path and explicit role")
        source = Path(extra["path"])
        require(source.suffix.lower() in (".png", ".jpg", ".jpeg"), "Extra IMAGE evidence must be an image")
        from PIL import Image
        with Image.open(source) as image:
            image.verify()
        target = folder / f"extra-{index:02d}.png"
        with Image.open(source) as image:
            image = image.convert("RGB")
            image.thumbnail((extra_side, extra_side), Image.Resampling.LANCZOS)
            image.save(target)
        evidence.append({**artifact(target, run_root), "role": str(extra["role"]),
                         "source": _bind_media(source, run_root),
                         "transform": f"thumbnail within {extra_side}x{extra_side}"})

    joints = bool(case.get("joints")) or bool((semantics or {}).get("joint_names"))
    packet = {"schema": "worldharness-review-assignment-v2", "token": token, "stage": stage,
              "case_id": case["case_id"], "attempt": attempt["id"], "policy_id": policy["id"],
              "dataset_round": policy["dataset_round"], "reviewer": reviewer, "producer": producer,
              "review_structure_version": VERSION, "visual_protocol": policy.get("visual_protocol"),
              "artifact": artifact(media["video"] if stage == "VIDEO" else media["proxy"] if stage == "INPUT"
                                   else copies[0], run_root),
              "checks": checks, "frames": selected, "fps": fps, "evidence": evidence,
              "description": case.get("description", ""), "scene_constraints": case.get("constraints", []),
              "subjects": subjects, "case_kinds": kinds, "tolerance": policy.get("tolerance", ""),
              "clarifications": [c for c in policy.get("clarifications", []) if stage in c.get("stages", [stage])],
              "budget": deepcopy(policy.get("budget")), "created_at": now()}
    if policy.get("round_context"):
        packet["round_context"] = policy["round_context"]
    if image_scope:
        packet["scope"] = image_scope
    if stage == "IMAGE" and media.get("frame") is not None and policy.get("image_repair_instruction"):
        packet["image_repair_instruction"] = True
    if stage == "VIDEO":
        # What the look tool copies in: the media the assignment froze, bound beside the artifact.
        # A path outside `run_root` (an evaluation reviewing a run's proxy) is bound absolutely.
        packet["media"] = {"video": _bind_media(media["video"], run_root),
                           "proxy": _bind_media(media["proxy"], run_root),
                           "gt": _bind_media(media["gt"], run_root) if media.get("gt") else None}
        packet["error_types"] = error_types_for(policy, stage, joints=joints, subjects=bool(subjects))
        packet["supplemental_evidence"] = policy.get("supplemental_evidence", "")
        packet["time_alignment"] = escalated_time_alignment(policy, case.get("augmentation"))
        packet["sampling"] = sampling
        if media.get("controls"):
            packet["sampling"]["controls"] = _bind_media(media["controls"], run_root)
    if stage in ("VIDEO", "INPUT"):
        packet["media_grid"] = {"frames": frames, "fps": fps,
                                "frame_time_rule": "seconds = frame_index / fps; frame indices start at zero"}
    if reopen:
        require(stage == "VIDEO", "Only VIDEO reviews are reopened")
        packet["reopen"] = {"previous_review": reopen["previous_review"], "reason": reopen["reason"],
                            "evidence_sha256": reopen["evidence"]["sha256"], "request_sha256": reopen["sha256"],
                            "note": reopen["note"]}
        packet["round_context"] = (packet.get("round_context", "") + " Observation to verify: "
                                   + (Path(run_root) / reopen["evidence"]["path"]).read_text()).strip()
    _scene_table(packet, semantics, stage)
    write(folder / "assignment.json", seal(packet))
    # Returned as read back, so a first send and a later recovery render from the same key order.
    return read(folder / "assignment.json")


def _scene_table(packet, semantics, stage):
    """The scene's declarations, as data the brief renders once (the scene package's own words)."""
    if not semantics:
        return
    rows = [dict(row) for row in semantics.get("salient_structures") or []]
    if rows:
        from .structures import Structures
        scene = Structures(rows)                      # validates the rows
        packet["structures"] = rows
        packet["representation"] = {r["id"]: r.get("representation", "individual")
                                    for r in semantics.get("inventory") or []}
        if stage == "VIDEO":
            packet["structure_ids"] = [r["id"] for r in rows]
        if scene.empty_regions():
            packet["open_regions"] = scene.empty_regions()
        if scene.confusables():
            packet["confusables"] = scene.confusables()
    if semantics.get("backdrop_regions") and stage in ("VIDEO", "IMAGE"):
        packet["backdrop"] = list(semantics["backdrop_regions"])


def _fixture_hints(packet: dict, rework=()) -> dict:
    """What the fixture transport cannot infer: the prescribed frames, and one placeholder defect
    per check a fixture REWORK names (a REWORK must name a defect). It never judges anything."""
    hints = {"evidence_frames": list(packet["frames"])}
    checks = [c for c in rework if isinstance(c, str) and c in (packet.get("checks") or {})]
    if checks and packet.get("stage") == "VIDEO":
        frame = packet["frames"][0] if packet.get("frames") else 0
        ids = [i for i in packet.get("structure_ids") or [] if isinstance(i, str)]
        from .defects import STRUCTURE_FREE_ERROR_TYPES
        types = sorted(packet.get("error_types") or {}, key=lambda t: (t in STRUCTURE_FREE_ERROR_TYPES, t))
        hints["defects"] = {"_items": [
            {"structure": "fixture row", "structure_id": ids[0] if ids else None,
             "video_frame": frame, "proxy_frame": frame,
             "error_type": types[0] if types else "layout", "check": check,
             "reason": "Fixture placeholder defect; no model judged this review."}
            for check in checks]}
    return hints


def reviewer_prompt(packet: dict, templates=None) -> str:
    """The assignment as review text (`review/brief.py` over the stage's template)."""
    version = packet.get("review_structure_version")
    if version != VERSION:
        raise HarnessError(f"Assignment {packet.get('token')} was frozen under review structure {version!r}, which "
                           f"is retired; its record stays, but it is not rendered or sent again")
    from .brief import render
    return render(packet, templates=templates)


def validate(packet: dict, result: dict):
    sealed(packet)
    require(result["verdict"] in OUTCOMES, "Verdict must be PASS or REWORK")
    checks = result["checks"]
    require(set(checks) == set(packet["checks"]) and all(v in OUTCOMES for v in checks.values()),
            "Every check must be PASS or REWORK")
    if result["verdict"] == "PASS":
        require(all(v == "PASS" for v in checks.values()), "PASS verdict contains a REWORK check")
    else:
        require("REWORK" in checks.values(), "REWORK needs a failing check")
    require(result["independent"] is True and result["no_production_involvement"] is True,
            "Reviewer independence is not established")
    if packet.get("image_repair_instruction"):
        correction = result.get("repair_instruction")
        require(isinstance(correction, str) and len(correction) <= 900,
                "IMAGE review needs its bounded positive target requirement")
        require(bool(correction.strip()) if result["verdict"] == "REWORK" else correction == "",
                "IMAGE correction must be nonempty for REWORK and empty for PASS")
    if packet["stage"] in ("VIDEO", "INPUT"):
        require(sorted(result["evidence_frames"]) == sorted(packet["frames"]),
                "Video review must cite exactly the prescribed frames")
    if packet["stage"] == "VIDEO":
        extra = result.get("supplemental_frames", [])
        total = packet.get("media_grid", {}).get("frames")
        # Enlargements may repeat a prescribed frame. Verify delivery for every listed index.
        require(all(type(i) is int and 0 <= i < (total or i + 1) for i in extra),
                "Supplemental frames must be frame indices of the video")
        from .workspace import VISUAL_LIMITS
        require(len(set(packet["frames"]) | set(extra)) <= VISUAL_LIMITS["sampled_frames"],
                f"Prescribed and supplemental frames together exceed {VISUAL_LIMITS['sampled_frames']}")
        from . import defects as defects_mod
        defects_mod.validate(result.get("defects"), verdict=result["verdict"], checks=checks,
                             frames=packet["frames"], supplemental=extra,
                             error_types=sorted(packet.get("error_types") or {}),
                             structures=packet.get("structure_ids") or [], total_frames=total)


def review_schema(packet: dict) -> dict:
    video = packet["stage"] == "VIDEO"
    return result_schema(packet["checks"], packet["frames"], packet["stage"], supplemental=video,
                         image_repair=packet.get("image_repair_instruction", False),
                         defects=video, error_types=sorted(packet.get("error_types") or {}),
                         structures=packet.get("structure_ids") or [],
                         total_frames=(packet.get("media_grid") or {}).get("frames"))


def check_budget(packet: dict, system: str, prompt: str, schema: dict, images: list) -> dict:
    """Enforce the frozen call budget on what is sent. Returns a record; raises when over (nothing
    is charged then: the review is a technical failure before any call)."""
    budget = packet.get("budget")
    if not budget:
        return {}
    size = len(system.encode()) + len(prompt.encode()) + len(json.dumps(schema, separators=(",", ":")).encode())
    record = {"limit_bytes": budget["context_bytes"], "sent_bytes": size}
    require(size <= budget["context_bytes"],
            f"Review context is {size} bytes, over the frozen limit {budget['context_bytes']}")
    rgba = evidence_rgba(images)
    record.update(images=len(images), image_rgba_bytes=rgba, image_limit_bytes=budget["image_rgba_bytes"])
    require(len(images) <= budget["images"], f"Review has {len(images)} images; the frozen limit is {budget['images']}")
    require(rgba <= budget["image_rgba_bytes"],
            f"Review images are {rgba} RGBA bytes, over the frozen limit {budget['image_rgba_bytes']}")
    return record


def _review_templates(templates):
    """The run's frozen review templates when it froze them, else the current files."""
    def load(template_id):
        if templates is None:
            return load_template(template_id)
        try:
            return templates(template_id)
        except HarnessError as error:
            if "was not frozen with this run" not in str(error):
                raise
            return load_template(template_id)
    return load


def execute(run_root: Path, packet: dict, settings: dict, *, call_agent=None, templates=None, cached_agent=None) -> dict:
    """Record a SUBMITTED, FAILED or UNCERTAIN outcome for a frozen assignment.

    Production supplies a charged call_agent(call, settings, folder) runner and
    frozen templates. A verified cached_agent reply skips the transport.
    """
    folder = run_root / "reviews" / packet["token"]
    require(settings.get("transport") == "fixture" or call_agent is not None or cached_agent is not None,
            "Real review requires a ledger-charged call_agent runner")
    images = [run_root / e["path"] for e in packet["evidence"] if e["path"].endswith((".png", ".jpg", ".jpeg"))]
    schema = review_schema(packet)
    system, binding = system_prompt(templates)
    loader = _review_templates(templates)
    from .brief import binding as brief_binding
    prompt = reviewer_prompt(packet, templates=loader)
    bindings = [binding, brief_binding(packet["stage"], templates=loader)]
    video = packet["stage"] == "VIDEO"
    budget_schema = schema
    if video:
        from .visual_tool import TOOL
        budget_schema = {"output": schema, "visual_tool": TOOL}
    try:
        budget = check_budget(packet, system, prompt, budget_schema, images)
    except Exception as error:  # noqa: BLE001 - over budget: technical failure before any charge
        record = {"token": packet["token"], "assignment": artifact(folder / "assignment.json", run_root),
                  "reviewer": packet["reviewer"], "status": "FAILED", "reason": f"over budget: {error}",
                  "charged": False, "at": now()}
        write(folder / "outcome.json", record)
        return record
    if budget:
        write(folder / "budget.json", budget)
    work = None
    if video:
        # Attach the prescribed evidence separately so its delivery can be checked.
        from . import workspace as ws
        if not cached_agent:
            settings = ws.visual_settings(settings)
        frozen = packet["media"]
        if cached_agent and (folder / "workspace" / "workspace.json").exists():
            work = ws.load(artifact(folder / "workspace" / "workspace.json", run_root), run_root)
        else:
            allowance = {}
            if budget:
                allowance = {"remaining_pixels": (packet["budget"]["image_rgba_bytes"] - budget["image_rgba_bytes"]) // 4,
                             "remaining_images": packet["budget"]["images"] - len(images)}
            media = {k: (run_root / v["path"] if not Path(v["path"]).is_absolute() else Path(v["path"]))
                     for k, v in frozen.items() if v}
            if frozen.get("gt"):
                from ..core import verify
                media["gt"] = verify(frozen["gt"], None if Path(frozen["gt"]["path"]).is_absolute() else run_root)
            work = ws.workspace(folder / "workspace", media, packet["frames"], packet.get("fps") or 24,
                                (packet.get("media_grid") or {}).get("frames") or 0, **allowance)
        call = ws.workspace_call(prompt, schema, work, images, system=system, templates=bindings)
    else:
        call = AgentCall(role="reviewer", system=system, prompt=prompt, schema=schema, images=images,
                         templates=bindings)
    if settings.get("transport") == "fixture":
        # Supply the fixture transport with the required frame indices and defect schema.
        settings = {**settings, "fixture_hints": _fixture_hints(packet, settings.get("fixture_rework") or ())}
    if cached_agent:
        import hashlib
        from ..agents import AgentResult
        from ..core import verify
        intent = read(verify(cached_agent["intent"], run_root))
        expected = intent["request"]
        require(expected["prompt_sha256"] == hashlib.sha256(call.prompt.encode()).hexdigest()
                and expected["schema_sha256"] == hashlib.sha256(json.dumps(call.schema, sort_keys=True).encode()).hexdigest(),
                "Recovered review request differs from its frozen send intent")
        receipt_binding = cached_agent["receipt"]
        receipt = read(verify(receipt_binding, run_root))
        require(receipt["status"] in ("SUCCEEDED", "FAILED"), "Recovered receipt is still uncertain")
        output = read(verify(receipt["output"])) if receipt["status"] == "SUCCEEDED" else None
        outcome = AgentResult(receipt["status"], output, receipt)
    else:
        outcome = (call_agent or run_agent)(call, settings, folder / "agent")
        actual_folder = folder / "agent"
        if getattr(outcome, "attempts", 1) > 1:
            actual_folder /= f"try-{outcome.attempts}"
        receipt_binding = artifact(actual_folder / "receipt.json", run_root)
    record = {"token": packet["token"], "assignment": artifact(folder / "assignment.json", run_root),
              "reviewer": packet["reviewer"], "agent_receipt": receipt_binding, "at": now()}
    if cached_agent:
        record["recovered_agent"] = cached_agent
    if work is not None:
        record["workspace"] = artifact(folder / "workspace" / "workspace.json", run_root)
    if outcome.status != "SUCCEEDED":
        record.update(status="UNCERTAIN" if outcome.status == "UNCERTAIN" else "FAILED",
                      reason="; ".join(outcome.receipt["problems"]))
        write(folder / "outcome.json", record)
        return record
    from . import delivery
    sent = delivery.check(outcome.receipt, system=system, prompt=prompt, schema=schema, images=images)
    write(folder / "delivery.json", sent)
    record["delivery"] = artifact(folder / "delivery.json", run_root)
    if sent["status"] == "no_images":
        # A verdict on images that never arrived is not a review: no quality label is recorded.
        record.update(status="FAILED", reason="the images were not delivered: " + sent["reason"])
        write(folder / "outcome.json", record)
        return record
    result = {**outcome.output, "reviewer": packet["reviewer"], "assignment": record["assignment"]}
    try:
        validate(packet, result)
        if work is not None:
            observed_images, audit = ws.supplemental(work)
            delivered_frames = {row["frame"] for row in observed_images if row["frame"] is not None}
            require(set(result.get("supplemental_frames") or []) <= delivered_frames,
                    "Supplemental frames were not delivered by the visual tool")
            observed = set(packet["frames"]) | {row["proxy_frame"] for row in observed_images
                                               if row["proxy_frame"] is not None}
            require(all(d.get("proxy_frame") is None or d["proxy_frame"] in observed
                        for d in result.get("defects") or []),
                    "A defect cites a proxy frame that was not delivered")
            if audit:
                record["supplemental_evidence"] = artifact(Path(audit["path"]), run_root)
    except Exception as error:  # noqa: BLE001 - invalid results are technical failures
        record.update(status="FAILED", reason=f"invalid result: {error}")
        write(folder / "outcome.json", record)
        return record
    write(folder / "result.json", result)
    record.update(status="SUBMITTED", verdict=result["verdict"], result=artifact(folder / "result.json", run_root),
                  failing_checks=sorted(k for k, v in result["checks"].items() if v == "REWORK"))
    write(folder / "outcome.json", record)
    return record
