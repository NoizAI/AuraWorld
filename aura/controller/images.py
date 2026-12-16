"""Schedule reference images before preparing a video.

The run records image preparation, generation and independent review. An
uncertain call blocks the case until reconciliation. When the image budget
runs out, subject admission stops and repairs follow the renderer's fallback.

The configured frame extractor reads the approved proxy video at its original
resolution. Subject references also need a per-frame projection.
"""
from __future__ import annotations

import importlib

from ..core import read, require

INTERFACES = ("render_frame", "projection")
WAIT_RENDER = "Frame extraction is disabled in resources.frame_interfaces.render_frame."
WAIT_PROJECTION = "Set resources.frame_interfaces.projection to project subjects into reference frames."
WAIT_REVISION = "Image review requested REBUILD_PROXY. Revise the subject before generating more images."


def check_interfaces(value):
    value = dict(value or {})
    unknown = set(value) - set(INTERFACES)
    require(not unknown, f"Unknown frame_interfaces {sorted(unknown)}")
    for name, spec in value.items():
        require(spec is None or (isinstance(spec, str) and ":" in spec),
                f"frame_interfaces.{name} must be null or 'module:function'")
    return {name: value.get(name) for name in INTERFACES}


def load_interface(spec):
    module, _, attr = spec.partition(":")
    found = getattr(importlib.import_module(module), attr)
    require(callable(found), f"{spec} is not callable")
    return found


def fixture_projection(case, frame):
    """Fixture stand-in for the proxy session's subject projection: whole, with its support, every frame."""
    return {"visible": True, "in_frame": "full", "bbox": [0, 0, 1, 1], "visible_fraction": 0.5,
            "cut_by_frame": False, "support_visible": True, "support_bbox": [0, 0, 1, 1], "occluded_parts": []}


def live_videos(row):
    from ..workflows.video import live_videos as _live
    return _live(row)


def pending_repair(run, case_id, row):
    """The `reference` repair plan of the latest reviewed VIDEO that waits for a new IMAGE, or None."""
    live = live_videos(row)
    if row["status"] != "REWORK" or not live:
        return None
    folder = run.root / "repairs" / f"{case_id}-{live[-1]['id']}"
    if not (folder / "plan.json").is_file() or not (folder / "reference-sources.json").is_file():
        return None
    plan = read(folder / "plan.json")
    sources = read(folder / "reference-sources.json")
    if "reference" not in plan.get("strategy", "").split("+"):
        return None
    targets = sources.get("targets") or [sources]
    targets = [t for t in targets if t.get("chosen") == "proxy_frame"]
    if not targets:
        return None
    retracted = run.store.snapshot().get("retracted_references", {})
    source = targets[-1]
    for target in targets:
        frame = target.get("proxy_frame") or {}
        selection = frame.get("selection")
        if frame.get("status") != "SELECTED" or not selection:
            source = target
            break
        wanted = {"purpose": selection["purpose"], "round": len(live), "selection": selection}
        if not _passed(row, wanted, retracted) and not _passed_crop(run, row, wanted, retracted):
            source = target
            break
    frame = source.get("proxy_frame") or {}
    if frame.get("status") != "SELECTED":
        return {"wait": "Reference repair needs a selected proxy frame: "
                + str(frame.get("reason") or frame.get("status") or "selection missing")}
    return {"plan": plan, "selection": frame["selection"], "targets": targets,
            "image_feedback": source.get("image_feedback")}


def needs_image(plan):
    """Whether a just-proposed repair waits for an IMAGE instead of preparing its VIDEO now."""
    if "reference" not in plan.strategy.split("+") or not plan.reference_request:
        return False
    # A failed selection must wait with its reason, never spend a VIDEO send
    # while silently omitting the reference selected by the repair plan.
    return any(t.get("chosen") == "proxy_frame" for t in
               (plan.reference_request.get("targets") or [plan.reference_request]))


def need(run, case_id, row):
    """Which reference IMAGE the case's next VIDEO waits for: {purpose, round, source, ...} or None."""
    from ..workflows.video import images as I
    from ..contracts.conditioning import POLICY, from_export, images
    live = live_videos(row)
    if run.config['input_policy'] == POLICY and not live:
        images(from_export(run.root, case_id))
        return None  # The first VIDEO already has its frozen subject identities.
    if row["status"] == "PROXY_READY" and not live:
        policy = I.run_policy(run.config)
        if policy.get("first_video_gt_only"):
            return None
        from ..workflows.video.imported import references as imported_references
        if imported_references(run, case_id):
            return None
        if not (policy["subject_reference_before_video"] or I.adaptive(run)):
            return None
        new = I.introduces(run, run.case(case_id))
        if not new:
            return None
        if run.config["input_policy"] == "proxy_only":
            return {"wait": f"{case_id}: subjects {new} need reference images, which proxy-only runs cannot use."}
        return {"purpose": "subject", "round": 0, "source": "subject", "introduces": new}
    repair = pending_repair(run, case_id, row)
    if repair:
        if repair.get("wait"):
            return repair
        return {"purpose": repair["selection"]["purpose"], "round": len(live), "source": "repair", **repair}
    return None


def _passed(row, need_, retracted):
    return [i for i in row.get("images", []) if i["purpose"] == need_["purpose"] and i["round"] == need_["round"]
            and _matches(i, need_) and i["status"] == "PASS" and i["output"]["sha256"] not in retracted]


def _matches(image, need_):
    from ..workflows.video.images import reference_target
    selection = need_.get("selection")
    if not selection:
        return True
    if image.get("reference_target"):
        return image["reference_target"] == reference_target(selection)
    if selection.get("repair_target"):
        return False  # A frame match alone cannot establish the requested repair scope.
    return image.get("frame") == selection["frame"]


def _passed_crop(run, row, need_, retracted):
    """A scoped-PASS automatic crop of this need: (image id, crop id), or None."""
    from ..workflows.video import images as I
    for c in reversed(I.automatic_crops(row, need_["purpose"], need_["round"])):
        source = next(i for i in row.get("images", []) if i["id"] == c["source"])
        if c["status"] == "PASS" and _matches(source, need_):
            record = read(run.root / c["record"]["path"])
            if record["image"]["sha256"] not in retracted:
                return c["source"], c["id"]
    return None


def step(ctl, run, case_id, row, state, *, synced=False):
    """("action", name) | ("wait", reason) | None (no IMAGE involved: the usual VIDEO step applies)."""
    from ..workflows.video import images as I
    found = need(run, case_id, row)
    if not found:
        return None
    if found.get("wait"):
        return ("wait", found["wait"])
    pending = run.pending_agent_calls(case_id, state)
    if pending:
        return ("wait", "Resolve outstanding calls before continuing: " + ", ".join(pending))
    retracted = state.get("retracted_references", {})
    if _passed(row, found, retracted) or _passed_crop(run, row, found, retracted):
        return ("action", "prepare")
    stop = I.technical_stop(run, row, found["purpose"], found["round"])
    if stop:
        if stop.get("retryable") is False:
            return ("wait", f"{case_id}: provider rejected the image request. Automatic retries disabled. {stop['reason']}")
        return ("wait", f"{case_id}: {stop['stage']} exhausted its retries after {stop['failures']} failures. "
                        f"Inspect with `aw run technical-failures {run.config['id']}`.")
    images = row.get("images", [])
    allowance = I.image_send_allowance(run, case_id, found['purpose'], found['round'], state)
    send_capped = allowance is not None and allowance['remaining'] == 0
    cap_wait = ("wait", f"{case_id}: authorized IMAGE send cap exhausted; no new IMAGE send")
    unsettled = [i for i in images if i["status"] in I.OPEN]
    if unsettled:
        image = unsettled[-1]
        if image["status"] == "PREPARED":
            if send_capped:
                return cap_wait
            return ("action", "image_generate")
        if image["status"] == "GENERATED":
            return ("action", "image_review")       # a first review, or a technical retry of it
        if state["calls"].get(image["call_id"], {}).get("reconciled") and not synced:
            fresh = I.sync(run, case_id)            # carry the operator's reconciliation onto the image
            return step(ctl, run, case_id, fresh["cases"][case_id], fresh, synced=True)
        return ("wait", f"Image call {image['call_id']} is {image['status']}. Run `aw run recover {run.config['id']}` "
                        "and reconcile any unresolved calls before releasing the controller hold.")
    used = I.quality_used(images, found["round"])
    if len(used) < I.run_policy(run.config)["max_image_attempts_per_round"] and not send_capped:
        fixture = run.config.get("mode") == "fixture"
        render = ctl.interface("render_frame", run=run)
        if not fixture and not render:
            return ("wait", WAIT_RENDER)
        if not fixture and callable(getattr(render, "unavailable", None)):
            reason = render.unavailable(run.case(case_id))
            if reason:
                return ("wait", reason)
        if found["purpose"] == "subject" and not fixture and not ctl.interface("projection"):
            return ("wait", WAIT_PROJECTION)
        return ("action", "image_prepare")
    # The whole-image allowance is used up without a PASS: the automatic crops (frozen `crop_fallback`).
    crops = I.automatic_crops(row, found["purpose"], found["round"])
    if any(c["status"] == "AWAITING_SCOPED_REVIEW" for c in crops):
        return ("action", "image_crop_review")
    policy = I.crop_policy(run)
    suffix = ":" + I.reference_target(found["selection"]) if found.get("selection") else ""
    unavailable = (row.get("reference_fallback") or {}).get(f"{found['purpose']}:{found['round']}{suffix}")
    if policy and len(crops) < policy["max_scoped_attempts"] and not unavailable:
        return ("action", "image_crop")
    if send_capped and len(used) < I.run_policy(run.config)["max_image_attempts_per_round"]:
        return cap_wait
    # Nothing passed: a subject stops; a repair VIDEO goes out by the frozen renderer's fallback.
    return ("action", "image_cap" if found["purpose"] == "subject" else "prepare")


def wait_reason(row):
    """Why a case outside the eligible statuses waits, when it is an IMAGE-stage reason."""
    if row["status"] == "SUBJECT_REVISION":
        return WAIT_REVISION
    return None


# ------------------------------------------------------------------ execution

def _select_subject(ctl, run, case_id):
    fixture = run.config.get("mode") == "fixture"
    projection = ctl.interface("projection") or (fixture_projection if fixture else None)
    return run.select_reference(case_id, "subject", projection=projection)


def _retry_text(run, row, found, *, original=""):
    """Return bounded corrective text and its source from the latest applicable IMAGE review.

    Prefer the reviewer's explicit correction. Otherwise add REWORK findings to
    the original request and keep review identifiers in the source record.
    """
    from ..core import sealed, verified_read
    from ..prompting import run_budget
    limit = run_budget(run.config)["repair_chars"]
    if run.config.get("input_policy") == "adaptive":
        limit = min(limit, run.config["input_strategy"]["repair_chars"])
    retracted = run.store.snapshot().get("retracted_references", {})
    previous = [i for i in row.get("images", [])
                if i["purpose"] == found["purpose"] and i["round"] == found["round"]
                and i["status"] == "REWORK" and i.get("output", {}).get("sha256") not in retracted
                and _matches(i, found)
                and (not found.get("selection") or i["frame"] == found["selection"]["frame"])]
    source = next(((image, review) for image in reversed(previous)
                   for review in reversed(image.get("reviews", []))
                   if review.get("status") == "SUBMITTED" and review.get("verdict") == "REWORK"), None)
    if source is None:
        require(len(original) <= limit, "Original IMAGE feedback exceeds its frozen repair allowance")
        return original, None
    image, review = source
    assignment = sealed(verified_read(review["assignment"], run.root))
    outcome = verified_read(review["outcome"], run.root)
    result = verified_read(review["result"], run.root)
    request = verified_read(image["request"], run.root)
    require(outcome.get("status") == "SUBMITTED" and outcome.get("verdict") == "REWORK"
            and result.get("verdict") == "REWORK", "IMAGE retry needs a submitted quality REWORK")
    require(assignment["token"] == review["token"] and assignment["stage"] == "IMAGE"
            and assignment["attempt"] == image["id"] and assignment["case_id"] == request["case_id"]
            and assignment["artifact"]["sha256"] == image["output"]["sha256"]
            and assignment["policy_id"] == run.config["policy"]["id"]
            and request["call_id"] == image["call_id"] and request["attempt"] == image["id"]
            and result["assignment"] == review["assignment"] and outcome["result"] == review["result"]
            and outcome["assignment"] == review["assignment"],
            "IMAGE retry review does not bind this image and result")
    require(request["purpose"] == found["purpose"] and request["round"] == found["round"]
            and request["frame"] == image["frame"], "IMAGE retry has a different target or round")
    failing = sorted(name for name, verdict in result["checks"].items() if verdict == "REWORK")
    require(failing, "IMAGE REWORK has no failed checks")
    if assignment.get("image_repair_instruction"):
        text = result.get("repair_instruction", "").strip()
        require(text and len(text) <= limit, "IMAGE retry needs its bounded positive correction")
        return text, {"review": review["token"], "image": image["id"], "purpose": found["purpose"],
                      "round": found["round"], "frame": request["frame"], "failed_checks": failing,
                      "source_field": "repair_instruction"}
    findings = [" ".join(str(d.get("reason") or "").split()) for d in result.get("defects", [])
                if isinstance(d, dict) and str(d.get("reason") or "").strip()]
    if not findings and str(result.get("observations") or "").strip():
        findings = [" ".join(str(result["observations"]).split())]
    lead = (original.strip() + " " if original.strip() else "") + "The previous image was wrong: "
    text = lead
    for finding in findings:
        sentence = finding if finding.endswith(".") else finding + "."
        if len(text) + len(sentence) + 1 <= limit:
            text += ("" if text == lead else " ") + sentence
        elif text == lead:
            room = limit - len(text) - 1
            text += sentence[:room].rsplit(" ", 1)[0].rstrip(",;:") + "."
            break
        else:
            break
    if text == lead:
        text = original
    require(len(text) <= limit, "IMAGE retry feedback exceeds its frozen repair allowance")
    return text, {"review": review["token"], "image": image["id"], "purpose": found["purpose"],
                  "round": found["round"], "frame": request["frame"], "failed_checks": failing,
                  "findings": len(findings)}


def prepare(ctl, run, case_id):
    row = run.store.snapshot()["cases"][case_id]
    found = need(run, case_id, row)
    require(found and not found.get("wait"), f"{case_id} needs no reference IMAGE now")
    if found["source"] == "subject":
        selection = _select_subject(ctl, run, case_id)
        if selection.get("status") != "SELECTED":
            return {"hold": {"status": selection.get("status"), "reason": selection.get("reason", ""),
                             "purpose": "subject"}}
        feedback, source = _retry_text(run, row, {**found, "selection": selection})
    else:
        selection = found["selection"]
        plan = found["plan"]
        # Use the video correction only when the plan lacks image-specific feedback.
        stated = (found.get("image_feedback") or plan.get("image_feedback") or (plan.get("feedback_by_stage") or {}).get("IMAGE")
                  or plan["feedback"])
        feedback, source = _retry_text(run, row, found, original=stated)
    render = ctl.interface("render_frame", run=run)
    attempt = run.prepare_image(case_id, selection=selection, feedback=feedback, render_frame=render,
                                feedback_source=source)
    return {"image": attempt["id"], "call_id": attempt["call_id"], "purpose": attempt["purpose"],
            "frame": attempt["frame"]}


def _unsettled(run, case_id, status):
    row = run.store.snapshot()["cases"][case_id]
    image = next((i for i in reversed(row.get("images", [])) if i["status"] == status), None)
    require(image, f"{case_id} has no {status} IMAGE attempt")
    return image


def generate(run, case_id, providers):
    from ..workflows.video import images as I
    image = _unsettled(run, case_id, "PREPARED")
    receipt = run.dispatch_image(image["call_id"], providers)
    out = {"image": image["id"], "call_id": image["call_id"], "status": receipt.get("status", "SUCCEEDED")}
    if run.store.snapshot()["cases"][case_id]["images"][-1]["status"] == "FAILED":
        if receipt.get("retryable") is False:
            out["provider_rejection"] = {"reason": str(receipt.get("error", ""))[:300]}
            return out
        # Technical retries have a separate budget. An uncertain call blocks automatic retry.
        out["technical_failure"] = {"used_up": I.note_generation_failure(run, case_id, image["id"]),
                                    "reason": str(receipt.get("error", ""))[:300]}
    return out


def review(run, case_id, reviewer):
    image = _unsettled(run, case_id, "GENERATED")
    outcome = run.review_image(case_id, image["id"], reviewer)
    return {"image": image["id"], "review": outcome.get("token"), "status": outcome["status"],
            "verdict": outcome.get("verdict"), "reason": str(outcome.get("reason", ""))[:200]}


def crop(run, case_id):
    from ..workflows.video import images as I
    found = need(run, case_id, run.store.snapshot()["cases"][case_id])
    record = I.auto_crop(run, case_id, found["purpose"], found["round"], selection=found.get("selection"))
    if record.get("unavailable"):
        return {"crop": None, "unavailable": record["unavailable"][:300]}
    return {"image": record["image"], "crop": record["crop"], "crop_box": record["crop_box"]}


def crop_review(run, case_id, reviewer):
    from ..workflows.video import images as I
    row = run.store.snapshot()["cases"][case_id]
    found = need(run, case_id, row)
    entry = next(c for c in I.automatic_crops(row, found["purpose"], found["round"])
                 if c["status"] == "AWAITING_SCOPED_REVIEW")
    outcome = run.review_image(case_id, entry["source"], reviewer, crop_id=entry["id"])
    return {"image": entry["source"], "crop": entry["id"], "review": outcome.get("token"),
            "status": outcome["status"], "verdict": outcome.get("verdict"),
            "reason": str(outcome.get("reason", ""))[:200]}


def cap(run, case_id):
    from ..workflows.video import images as I
    found = need(run, case_id, run.store.snapshot()["cases"][case_id])
    return {"stop": I.cap_subject(run, case_id, found["round"])["reason"]}


def video_kwargs(run, case_id):
    """`prepare_attempt` arguments of the VIDEO that follows the IMAGE stage ({} when none applies)."""
    from ..workflows.video import images as I
    state = run.store.snapshot()
    row = state["cases"][case_id]
    if row['attempts'] and row['attempts'][-1]['status'] == 'SEND_FAILED':
        from ..core import verified_read
        failed = verified_read(row['attempts'][-1]['request'], run.root)
        # Preserve text and timing corrections when retrying a technical failure.
        return {'feedback': failed.get('feedback', ''), 'strategy': failed['strategy'],
                'references': failed.get('references', []), 'route_note': failed.get('route_note', ''),
                'long_frames': failed['frames'] if failed['frames'] > failed['target_frames'] else None,
                'reference_fallback': failed.get('reference_fallback'), '_subset_of': failed.get('subset_of')}
    from ..contracts.conditioning import POLICY
    if run.config['input_policy'] == POLICY and not live_videos(row):
        return {}  # prepare_attempt selects the first VIDEO's frozen identity condition.
    found = need(run, case_id, row)
    if not found or found.get("wait"):
        from ..workflows.video.imported import references as imported_references
        refs = (imported_references(run, case_id) if not live_videos(row)
                and not I.run_policy(run.config).get("first_video_gt_only") else [])
        if live_videos(row):
            from ..workflows.video.references.assets import repair_references
            refs += repair_references(run, case_id, row)
        return {"references": refs} if refs else {}
    retracted = state.get("retracted_references", {})
    passed = _passed(row, found, retracted)
    cropped = None if passed else _passed_crop(run, row, found, retracted)
    refs = ([run.image_reference(case_id, passed[-1]["id"])] if passed else
            [run.image_reference(case_id, cropped[0], crop=cropped[1])] if cropped else [])
    if found["source"] == "subject":
        return {"references": refs}
    plan = found["plan"]
    missing = []
    if found.get("targets"):
        refs = []
        for target in found["targets"]:
            selection = target["proxy_frame"]["selection"]
            wanted = {"purpose": selection["purpose"], "round": found["round"], "selection": selection}
            passed = _passed(row, wanted, retracted)
            cropped = None if passed else _passed_crop(run, row, wanted, retracted)
            if passed:
                refs.append(run.image_reference(case_id, passed[-1]["id"]))
            elif cropped:
                refs.append(run.image_reference(case_id, cropped[0], crop=cropped[1]))
            else:
                missing.append({"frame": selection["frame"], "targets": selection.get("targets", [])})
    from ..workflows.video.references.assets import repair_references
    refs += repair_references(run, case_id, row)
    strategies = plan["strategy"].split("+")
    if not refs:
        strategies = [s for s in strategies if s != "reference"]
    result = {"feedback": plan["feedback"], "strategy": "+".join(strategies) or "prompt",
              "references": refs, "long_frames": plan.get("long_frames")}
    if missing or not refs:
        result["reference_fallback"] = {**I.final_fallback(run, case_id, found["round"], found["purpose"]),
                                        "unresolved_targets": missing}
    return result
