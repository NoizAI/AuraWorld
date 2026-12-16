"""Plan a bounded correction from an independent REWORK verdict.

Each strategy supplies text and may add a longer generation, reference
images, or both. All views share the run's image budget. The run enforces
the round limit when preparing the next attempt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..agents import AgentCall
from ..contracts.conditioning import POLICY as IDENTITY_POLICY
from ..core import read, require, write
from ..core.templates import load as load_template
from ..prompting import FEEDBACK_LIMIT
from ..workflows.video.references import choose_for_repair as choose_reference

TIMING_CHECKS = {"camera_route", "event_order", "actions"}
TEMPORAL_DEFECTS = {"route_coverage", "temporal_discontinuity"}
TEMPLATE = "agents/proposer"
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["feedback"],
          "properties": {"feedback": {"type": "string", "minLength": 20, "maxLength": FEEDBACK_LIMIT}}}


@dataclass
class RepairPlan:
    strategy: str
    feedback: str = ""
    long_frames: int | None = None
    failing_checks: list = field(default_factory=list)
    reference_request: dict | None = None
    # Keep the still-image requirement separate from video instructions.
    image_feedback: str = ""
    # Reviewer order determines priority when several defects qualify.
    defects: list = field(default_factory=list)

    def prepare_kwargs(self):
        result = {"feedback": self.feedback, "strategy": self.strategy, "long_frames": self.long_frames}
        targets = (self.reference_request or {}).get("targets", [])
        refs = [t["indexed_reference"] for t in targets if t.get("chosen") == "indexed_asset"]
        if refs:
            result["references"] = refs
        return result

    def image_kwargs(self):
        """`Run.prepare_image` arguments of a `reference` plan (the selection comes from `reference_request`)."""
        return {"feedback": self.image_feedback}


def _defect_checks(defects):
    return {d["check"] for d in defects if isinstance(d, dict) and d.get("check")}


def _named(defect):
    """Whether a defect names a declared structure (`structure_id`), i.e. can aim a reference image."""
    return isinstance(defect.get("structure_id"), str) and bool(defect["structure_id"].strip())


def choose_strategy(failing, scene, image_available, *, defects=None, case=None):
    """Select timing and visual repairs from structured defects.

    A frame, named structure or structural check can qualify a visual defect
    for a reference. When the review has no defect checks, use the failed checks
    and the scene's reference preferences.
    """
    checks = _defect_checks(defects or [])
    failing = set(failing)
    long_spec = scene.spec["proxy"].get("long_generation")
    prefer = set(scene.review.get("repair", {}).get("prefer_reference_on_checks", []))
    if checks:
        structural = [d for d in defects if isinstance(d, dict)
                      and d.get("error_type") not in TEMPORAL_DEFECTS]
        temporal = bool(checks & TIMING_CHECKS or any(
            d.get("error_type") == "route_coverage" for d in defects)) and bool(long_spec)
        declared = set(scene.review.get("repair", {}).get("structural_checks", []))
        aimable = any(_named(d) or type(d.get("proxy_frame")) is int for d in structural) or bool(
            {d.get("check") for d in structural} & declared)
        reference = image_available and aimable
    else:
        temporal = bool(failing & TIMING_CHECKS and long_spec)
        reference = bool(image_available and failing & prefer)
    # Dense native poses are baked at the approved sample rate. Extending that
    # rate without recompiling articulation can separate connected parts.
    if case and case.get("scene_subjects"):
        temporal = False
    return "+".join(name for name, needed in (("reference", reference),
                    ("long_generation", temporal)) if needed) or "prompt"


def _reference_defect(defects, scene):
    """Prefer a scene-selected check, then the first eligible defect in reviewer order."""
    prefer = set(scene.review.get("repair", {}).get("prefer_reference_on_checks", []))
    def eligible(d):
        if d.get("error_type") in TEMPORAL_DEFECTS:
            return False
        if type(d.get("proxy_frame")) is int:
            return True
        if "structure_id" in d:
            return isinstance(d["structure_id"], str) and bool(d["structure_id"].strip())
        return d.get("check") not in TIMING_CHECKS
    named = [d for d in defects if eligible(d)]
    for group in ([d for d in named if d.get("check") in prefer], named):
        if group:
            return group[0]
    return None


def _span(regions):
    """The box around every region of one view, or the whole frame when any is missing."""
    from ..workflows.video.references.selection import WHOLE_FRAME
    if not regions or any(not r for r in regions):
        return WHOLE_FRAME
    return {"x0": min(r["x0"] for r in regions), "y0": min(r["y0"] for r in regions),
            "x1": max(r["x1"] for r in regions), "y1": max(r["y1"] for r in regions)}


def _image_feedback(defects, limit=FEEDBACK_LIMIT):
    """Describe visible defects within the still-image prompt budget, omitting frame and structure IDs."""
    text = ""
    for defect in defects[:3]:
        reason = " ".join(str(defect.get("reason") or "").split()).rstrip(".")
        if not reason:
            continue
        place = " ".join(str(defect.get("structure") or "").split())
        item = (f"{place}: {reason}." if place else f"{reason}.")
        candidate = (text + " " + item) if text else "Show these places as image 1 draws them. " + item
        if len(candidate) > limit:
            break
        text = candidate
    return text


def system_prompt(templates=None) -> tuple[str, dict]:
    """The proposer's system prompt and its template binding (current file or a run's frozen copy)."""
    template = (templates or load_template)(TEMPLATE)
    return template.fill(), template.binding


def propose(run, case_id, attempt_id, agent_settings, *, image_available=False):
    """Serialize proposals per case and attempt so concurrent workers reuse the same plan."""
    from ..core import file_lock
    folder = run.root / "repairs" / f"{case_id}-{attempt_id}"
    with file_lock(folder / ".propose.lock"):
        return _propose(run.for_case(case_id), case_id, attempt_id, agent_settings, image_available=image_available)


def _propose(run, case_id, attempt_id, agent_settings, *, image_available=False):
    state = run.store.snapshot()
    row = state["cases"][case_id]
    require(row["status"] == "REWORK", f"{case_id} is not awaiting repair ({row['status']})")
    attempt = next(a for a in row["attempts"] if a["id"] == attempt_id)
    folder = run.root / "repairs" / f"{case_id}-{attempt_id}"
    # Reuse a completed plan for this review to avoid charging again after a restart.
    if (folder / "plan.json").is_file():
        recorded = read(folder / "plan.json")
        if recorded.get("source_review") == attempt["review"]:
            from ..core import seal
            sealed = seal(recorded)
            plan = RepairPlan(strategy=sealed["strategy"], feedback=sealed.get("feedback", ""),
                              long_frames=sealed.get("long_frames"),
                              failing_checks=list(sealed.get("failing_checks") or []),
                              image_feedback=(sealed.get("feedback_by_stage") or {}).get(
                                  "IMAGE", sealed.get("image_feedback", "")),
                              defects=list(sealed.get("defects") or []))
            sources = folder / "reference-sources.json"
            plan.reference_request = read(sources) if sources.is_file() else None
            return plan
    require(not run.pending_agent_calls(case_id, state), "Execution failed; earlier agent results are pending settlement")
    result = read(run.root / "reviews" / attempt["review"] / "result.json")
    failing = sorted(k for k, v in result["checks"].items() if v == "REWORK")
    from ..review import defects as defects_mod
    defects = [d for d in (result.get("defects") or []) if isinstance(d, dict)]
    strategy = choose_strategy(failing, run.scene, image_available, defects=defects, case=run.case(case_id))
    plan = RepairPlan(strategy=strategy, failing_checks=failing, defects=defects)
    if "long_generation" in strategy.split("+"):
        plan.long_frames = run.scene.spec["proxy"]["long_generation"]["frames"]
    from ..review.experience import repair_context
    context = repair_context(run, case_id, attempt, result, failing)
    prompt = (context.text + "\n"
              f"Write at most {FEEDBACK_LIMIT} characters of corrective instruction for the next attempt.")
    if run.config['input_policy'] == IDENTITY_POLICY:
        prompt += (
            "\nNext VIDEO input contract: the proxy, frozen subject identity images when present, "
            "and independently approved repair references only; no GT image is supplied to VIDEO. "
            "GT and reviewed frame pairs attached here are diagnostic evidence for you, not VIDEO inputs. "
            "Write self-contained feedback describing the desired visible appearance, support and motion. "
            "Do not tell VIDEO to match GT, the original photograph or these diagnostic attachments. "
            "The harness declares the actual approved pictures and their roles; do not invent picture numbers. "
            "Separate IMAGE instructions may still use their explicitly declared base and appearance inputs.")
    if defects:
        # Use the same defect descriptions as the report.
        prompt += "\nReviewer defects (structured; the observations above say them in prose):\n" + \
                  "\n".join(defects_mod.lines(defects))
    if "long_generation" in strategy.split("+"):
        prompt += ("\nThe next attempt will be generated longer and sampled back in time; focus the "
                   "instruction on following the full route and event order.")
    from ..core import artifact, sealed, verify
    from ..prompting import check_model_input, quote, route_text, run_budget, unquote
    assignment = sealed(read(run.root / "reviews" / attempt["review"] / "assignment.json"))
    # Prefer paired evidence and preserve assignment order for separate frames.
    pairs = [e for e in assignment["evidence"]
             if e["path"].rsplit("/", 1)[-1].startswith("pair-") and e["path"].endswith(".png")]
    frame_bindings = pairs or [e for e in assignment["evidence"]
                              if e["path"].rsplit("/", 1)[-1].startswith(("video-", "proxy-"))
                              and e["path"].endswith(".png")]
    # Verify the original review bindings before attaching evidence to the proposal.
    frames = [verify(e, run.root) for e in frame_bindings]
    require(frames, "Repair proposal has no frozen reviewed frames")
    # Reconstruct supplementary and cross-time comparisons from the bound media.
    defect_pairs = []
    if defects and assignment.get("media"):
        from ..proxy.media import frames_at
        from ..review.workspace import _side_by_side
        media = assignment["media"]
        video = verify(media["video"], run.root)
        proxy = verify(media["proxy"], run.root)
        pairs_needed = sorted({(d["video_frame"], d.get("proxy_frame")
                               if d.get("proxy_frame") is not None else d["video_frame"]) for d in defects})
        decoded_video = frames_at(video, sorted({v for v, _ in pairs_needed}))
        decoded_proxy = frames_at(proxy, sorted({p for _, p in pairs_needed}))
        frames = []
        for v, p in pairs_needed:
            target = folder / f"defect-{v:04d}-{p:04d}.png"
            _side_by_side(decoded_video[v], decoded_proxy[p], target,
                          label_left=f"generated frame {v}", label_right=f"proxy frame {p}")
            frames.append(target)
            defect_pairs.append({"video_frame": v, "proxy_frame": p, "image": artifact(target, run.root)})
        if media.get("gt"):
            frames.append(verify(media["gt"], run.root))
    attachment_layout = (
        "one paired image per reviewed frame: LEFT is the generated video and RIGHT is the proxy "
        "at the same frame index (each file is named by its frame)."
        if pairs else
        "decoded unchanged from the generated video and the proxy, in that order "
        "(each file is named by its frame).")
    used = len([a for a in row["attempts"] if a["stage"] == "VIDEO"])
    route = route_text(run.scene, run.case(case_id), templates=run.generation_templates)
    shown_route, quoting = quote(route, prompt)          # lines already shown above become line references
    require(unquote(shown_route, prompt, quoting) == route, "Route quoting is not lossless")
    attachment_description = (f"Defect pairs {[(p['video_frame'], p['proxy_frame']) for p in defect_pairs]} "
                              "(generated LEFT, proxy RIGHT); GT follows when available."
                              if defect_pairs else f"Reviewed frames {assignment['frames']}: {attachment_layout}")
    prompt += ("\nComplete proxy route (authoritative; not to be rewritten or repeated):\n" + shown_route + "\n"
               f"Attached images at {assignment['fps']} fps: {attachment_description}\n"
               "Address only the failing observations, each at the place it names. The generator never sees frame "
               f"numbers: say when in seconds (frame / {assignment['fps']}) or by the camera's progress "
               "(for example, after the right turn). "
               "The review verdict is final and the round allowance is fixed "
               f"({used} of {run.config['budgets']['max_rounds']} rounds used).")
    check_model_input(system_prompt(run.template)[0], prompt, budget=run_budget(run.config), what="Proposer input")
    # Bind defects independently of the rendered prompt.
    from ..core import digest
    write(run.root / "repairs" / f"{case_id}-{attempt_id}" / "input.json",
          {"prompt": prompt, "review": attempt["review"], "frames": assignment["frames"], "route": route,
           "route_quoting": quoting, "images": [artifact(p, run.root) for p in frames],
           "defect_pairs": defect_pairs,
           "defects": {"rows": defects, "count": len(defects), "sha256": digest(defects)}})
    if "reference" in strategy.split("+"):
        # Source order: a compatible PASS library image, else a frame selected from the proxy.
        from ..prompting import reference_sources
        used_images = [b["sha256"] for b in run.restore_attempt(case_id, attempt_id)["image_bindings"]]
        primary = _reference_defect(defects, run.scene)
        choice = choose_reference(run, case_id, attempt, defect=primary,
                                  defect_structure_free=defects_mod.STRUCTURE_FREE_ERROR_TYPES)   # writes reference-choice.json
        library = [{"id": choice["entry"], "sha256": choice["image"]["sha256"], "verdict": "PASS", **choice}] \
            if choice["source"] == "library" else []
        plan.reference_request = {**reference_sources(failing, library=lambda _checks: library, used=used_images),
                                  "defect": primary, "selected": choice}
        if plan.reference_request["chosen"] == "proxy_frame":
            # A reference needs a location from the reviewer before generation can be charged.
            from ..core import HarnessError
            try:
                require(primary and primary.get("proxy_frame") is not None,
                        "the review located no structural defect at a proxy frame")
                selection = run.select_reference(case_id, "defect_region", frame=primary["proxy_frame"],
                                                 box=primary.get("region"), defect=primary)
                plan.reference_request["proxy_frame"].update(status=selection["status"], selection=selection)
            except HarnessError as error:
                plan.reference_request["proxy_frame"].update(status="UNAVAILABLE", reason=str(error)[:500])
        write(run.root / "repairs" / f"{case_id}-{attempt_id}" / "reference-sources.json", plan.reference_request)
        plan.image_feedback = _image_feedback(defects)
        if defects:
            # Group defects by frame so each view receives one image and one independent review.
            from ..core import HarnessError
            targets, grouped = [], {}
            for defect in defects:
                if _reference_defect([defect], run.scene) is None:
                    continue
                frame = defect.get("proxy_frame") if defect.get("proxy_frame") is not None else defect["video_frame"]
                grouped.setdefault(frame, []).append(defect)
            for frame, group in grouped.items():
                defect = group[0]
                source = {**reference_sources(failing), "defect": defect, "target_frame": frame,
                          "defects": group, "image_feedback": _image_feedback(group),
                          "selected": {"source": "generate", "reason": "review the exact defect view"}}
                try:
                    selection = run.select_reference(case_id, "defect_region", frame=frame,
                                                     box=_span([d.get("region") for d in group]), defect=defect)
                    selection["repair_target"] = {"structure": defect.get("structure_id") or defect.get("structure"),
                                                  "structures": sorted({str(d.get("structure_id") or d.get("structure"))
                                                                        for d in group})}
                    source["proxy_frame"].update(status=selection["status"], selection=selection)
                except HarnessError as error:
                    source["proxy_frame"].update(status="UNAVAILABLE", reason=str(error)[:500])
                if run.config.get("reference_policy", {}).get("indexed_repair_references"):
                    from ..workflows.video.references.assets import select_reference
                    lookup = {}
                    selected = select_reference(run, case_id, group, exclude_sha256=used_images, report=lookup)
                    source["index_lookup"] = lookup
                    if selected:
                        source.update(chosen="indexed_asset", indexed_reference=selected,
                                      selected={"source": "indexed_asset", "reason": "same structures, compatible state and view"})
                targets.append(source)
            if targets:
                # Record the effective source separately from candidate library matches.
                plan.reference_request = {**targets[0], "targets": targets,
                                          "library_candidate": choice}
                write(folder / "reference-sources.json", plan.reference_request)
    folder = run.root / "repairs" / f"{case_id}-{attempt_id}"
    runner = run.charged_agent(f"propose-{case_id}-{attempt_id}", stage="PROPOSE",
                               limit=run.config["budgets"].get("max_proposal_calls", 0),
                               case_id=case_id, attempt=attempt_id)
    system, binding = system_prompt(run.template)
    schema = SCHEMA
    image_targets = (plan.reference_request or {}).get("targets") or []
    if image_targets:
        keys = [str(t["target_frame"]) for t in image_targets]
        # One positive still requirement per view, in the same charged proposer call.
        schema = {**SCHEMA, "required": ["feedback", "image_feedbacks"],
                  "properties": {**SCHEMA["properties"], "image_feedbacks": {
                      "type": "object", "additionalProperties": False, "required": keys,
                      "properties": {k: {"type": "string", "minLength": 20,
                                         "maxLength": FEEDBACK_LIMIT} for k in keys}}}}
        prompt += ("\nWrite image_feedbacks for these proxy frames: " + ", ".join(keys)
                   + ". Combine all visible defects at each specified view into a positive still-image requirement.")
        check_model_input(system, prompt, budget=run_budget(run.config), what="Proposer input")
        inputs = read(folder / "input.json")
        write(folder / "input.json", {**inputs, "prompt": prompt, "image_target_frames": keys})
    context.save(folder, prompt)          # which experience lines this prompt used
    outcome = runner(AgentCall(role="proposer", system=system, prompt=prompt, schema=schema, templates=[binding],
                               images=frames),
                     agent_settings, folder)
    require(outcome.status == "SUCCEEDED", f"Repair proposal {outcome.status}: {outcome.receipt['problems']}")
    plan.feedback = outcome.output["feedback"]
    if "image_feedbacks" in schema["properties"]:
        corrections = outcome.output["image_feedbacks"]
        for target in image_targets:
            target["image_feedback"] = corrections[str(target["target_frame"])]
        plan.image_feedback = image_targets[0]["image_feedback"]
        plan.reference_request.update(image_feedback=plan.image_feedback, targets=image_targets)
        write(folder / "reference-sources.json", plan.reference_request)
    record = {"strategy": plan.strategy, "feedback": plan.feedback, "long_frames": plan.long_frames,
              "failing_checks": failing, "source_review": attempt["review"],
              "image_feedback": plan.image_feedback, "defects": defects}
    if run.config["input_policy"] == "adaptive":
        # Keep still-image requirements separate from video corrections.
        if "reference" in strategy.split("+") and not plan.image_feedback:
            plan.image_feedback = plan.feedback
        record.update(feedback_by_stage={"VIDEO": plan.feedback, "IMAGE": plan.image_feedback},
                      input_policy="adaptive", image_feedback=plan.image_feedback)
    write(folder / "plan.json", record)
    return plan
