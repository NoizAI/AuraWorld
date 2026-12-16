"""Shared attempt limits, failure accounting and evidence for interrupted sends."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from ...core import artifact, ledger, now, require, tasks, verified_read, verify, write, write_text

RUN_SCHEMA = "worldharness-run-v1"

DEFAULT_PROXY_REPAIR_ROUNDS = 3

# Content signatures exclude encoder products because H.264 bytes may vary across identical renders.
ENCODER_PRODUCTS = (("proxy.mp4", "proxy"), ("proxy-sheet.jpg", "proxy_sheet"))


def _alive(pid) -> bool:
    """Whether the process that wrote a send intent is still running (read-only probe)."""
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def _iso(epoch):
    from datetime import datetime, timezone

    return datetime.fromtimestamp(epoch, timezone.utc).isoformat() if epoch else None


def settlement_evidence(kind, *, pid=None, exit_code=None, state=None, reason="", at=None):
    """The evidence dict `ledger.settle` records: our own observation, named and time-stamped."""
    evidence = {"kind": kind, "host": ledger.host(), "at": at or now(), "reason": reason[:500]}
    if pid is not None:
        evidence["pid"] = int(pid)
    if exit_code is not None:
        evidence["exit_code"] = int(exit_code) if isinstance(exit_code, int) else exit_code
    if state is not None:
        evidence["state"] = state
    return evidence


def _interruption_text(evidence) -> str:
    """Prefer a provider diagnosis to a generic process exit when available."""
    if evidence.get("kind") == "provider_receipt" and evidence.get("reason"):
        return str(evidence["reason"])
    if evidence.get("exit_code") is not None:
        return f"exit code {evidence['exit_code']}"
    if evidence.get("state"):
        return f"job state {evidence['state']}"
    return f"process {evidence.get('pid')} is no longer running"


def send_failure_count(row_or_attempt) -> int:
    """The case's (or attempt's) count of definitely failed VIDEO sends since the last grant."""
    return int(row_or_attempt.get("send_failures") or 0)


SUPERSEDED = "SUPERSEDED"


def live_videos(row):
    """Return VIDEO attempts that consume quality rounds, excluding failed sends and superseded attempts."""
    return [a for a in row["attempts"] if a["stage"] == "VIDEO" and a["status"] not in (SUPERSEDED, "SEND_FAILED")]


def note_send_failure(row, attempt, reason, evidence=None, *, budget=None):
    """Record a failed VIDEO send and return the case count since its last retry grant.

    The attempt keeps its own history. Only an operator grant resets the case count.
    """
    count = int(row.get("send_failures") or 0) + 1
    attempt.setdefault("failed_sends", []).append(
        {
            "call_id": attempt.get("call_id"),
            "status": "FAILED",
            "reason": str(reason)[:500],
            "evidence": evidence,
            "retry": count > 1,
        }
    )
    attempt.update(status="SEND_FAILED", send_failures=count, error=str(reason)[:500])
    row["send_failures"] = count
    if budget is not None and count > budget:
        attempt["technical"] = {
            "stage": "VIDEO_GENERATE",
            "failures": count,
            "retry_budget": budget,
            "verdict": None,
            "at": now(),
        }
    return count


def send_retryable(run, case_id, state=None) -> bool:
    """Only the latest failed send can start a new attempt within both budgets."""
    state = state or run.store.snapshot()
    row = state["cases"][case_id]
    if row["status"] == "FAILED":
        return False  # the retries are used up; only the user's decision moves it
    failed = [a for a in row["attempts"] if a["stage"] == "VIDEO" and a["status"] == "SEND_FAILED"]
    if not failed or row["attempts"][-1] is not failed[-1]:
        return False  # only the latest attempt can be retried (as for reviews)
    return send_failure_count(row) <= run.review_retry_budget() and ledger.budget_used(state) < run.send_limit(
        state=state, case_id=case_id
    )


AGENT_TEMPLATES = (
    "agents/reviewer",
    "agents/proposer",
    "agents/clarifier",
    "review/video",
    "review/image",
    "review/input",
)

# What a provider binding may change: the transport only (address, credential reference, proxy
# and timeout). The model, provider kind, inputs, review contract and call budget never move.
TRANSPORT_FIELDS = {
    "IMAGE": ("base_url", "key_env", "key_file", "disable_proxy", "timeout_seconds", "proxy"),
    "VIDEO": ("timeout_seconds", "extra_argv", "host", "port"),
}

INPUT_POLICIES = ("gt_full_caption", "short_caption", "proxy_only", "adaptive", "proxy_subject_identity")
DEFAULT_VIDEO_ATTEMPTS = 3
# Reviews that carry no quality label and are therefore eligible for a bounded retry.
REVIEW_FAILED_STATES = ("REVIEW_FAILED", "REVIEW_UNCERTAIN")
SEND_FAILED_STATES = ("SEND_FAILED",)


def fail_case(row, *, stage, failures, budget, reason, attempt, waiting=None, **details):
    """Mark a case FAILED (a technical failure, no quality label) and say what it waits for."""
    row["status"] = "FAILED"
    row["failure"] = {
        "stage": stage,
        "failures": failures,
        "retry_budget": budget,
        "attempt": attempt,
        "waiting": waiting or ("retry" if failures <= budget else "user"),
        "reason": str(reason)[:500],
        "at": now(),
        **details,
    }


def _checked_reference(ref):
    """A VIDEO reference image must be a reviewed PASS and say where it came from.

    `source` follows the order in `prompting.REFERENCE_SOURCES` (library image, then a frame
    selected from the proxy); a proxy-frame reference carries its complete `selection` record.
    """
    from ...prompting import FRAME_SELECTION_FIELDS, REFERENCE_SOURCES

    require(
        isinstance(ref, dict) and ref.get("path") and Path(ref["path"]).is_file(),
        f"Reference image is missing: {ref!r}",
    )
    require(ref.get("verdict") == "PASS", f"Reference {ref['path']} has no independent PASS ({ref.get('verdict')})")
    if ref.get("source") == "indexed_asset":
        require(ref.get("index_entry") and ref.get("match"), "Indexed reference lacks its provenance")
        return ref
    if ref.get("source") == "proxy_workflow":
        from .imported import validate_reference

        validate_reference(ref)
        return ref
    require(
        ref.get("source") in REFERENCE_SOURCES, f"Reference {ref['path']} has no known source ({ref.get('source')})"
    )
    if ref["source"] == "proxy_frame":
        missing = [k for k in FRAME_SELECTION_FIELDS if k not in (ref.get("selection") or {})]
        require(not missing, f"Reference {ref['path']}: the frame selection lacks {missing}")
    else:
        require(
            ref.get("library_id") and ref.get("scoped_review") == "PASS",
            f"Reference {ref['path']}: a library image needs its id and a scoped PASS for this case",
        )
    return ref


class RunAttempts:
    """Build reproducible requests from frozen inputs before charging any send."""

    def _first_caption(self, case, references, feedback, frames, fps, *, with_gt=None, templates=None):
        """Keep the caption and ordered input images consistent with the frozen run policy."""
        from ...prompting import video_full, video_short, with_references

        policy = self.config["input_policy"]
        if policy not in ("gt_full_caption", "short_caption", "adaptive"):
            return "", []
        templates = templates or self.generation_templates
        duration = frames / fps
        if policy == "gt_full_caption":
            if self.config.get("reference_policy", {}).get("first_video_gt_only"):
                from .imported import subject_descriptions

                descriptions = subject_descriptions(self, case["case_id"])
                if descriptions:
                    case = {**case, "constraints": [*case.get("constraints", []), *descriptions]}
            prompt = video_full(self.scene, case, duration, references, feedback, templates=templates)
            return prompt, [str(self.scene.reference)] + [r["path"] for r in references]

        gt = bool(references) if with_gt is None else with_gt
        limits = {}
        strategy = self.config["input_strategy"] if policy == "adaptive" else None
        if strategy is not None:
            gt = gt or strategy["always_gt"]
            if not gt:
                require(
                    len(feedback) <= strategy["repair_chars"],
                    f"Feedback has {len(feedback)} characters; the adaptive allowance is {strategy['repair_chars']}",
                )
                return feedback, []
            limits = {"limit": strategy["video_body_chars"], "feedback_limit": strategy["repair_chars"]}

        construction = ""
        if case.get("environment") and self.scene.construction:
            from ...scene.construction import instruction

            construction = instruction(self.scene.construction, case, field="video")
        # Adaptive references have a separate budget from the caption body.
        separate = strategy is not None and bool(references)
        prompt = video_short(self.scene, case, duration, () if separate else references,
                             "" if separate else feedback, with_gt=gt, construction_video=construction,
                             templates=templates, **limits)
        if separate:
            prompt = with_references(prompt, references, feedback, input_policy=policy,
                                     templates=templates, strategy=strategy)
        images = ([str(self.scene.reference)] if gt else []) + [r["path"] for r in references]
        return prompt, images

    def content(self, case_id):
        """What a case brings in that the fixed-world GT does not have (`images.content`)."""
        from .images import content

        return content(self.for_case(case_id), self.case(case_id))

    def prepare_attempt(
        self,
        case_id,
        *,
        feedback="",
        references=(),
        strategy="initial",
        long_frames=None,
        route_note="",
        _subset_of=None,
        reference_fallback=None,
    ):
        """Prepare a video request without sending it.

        Repairs preserve the verified prompt and reference order. Reject an oversized
        repair instead of truncating instructions that governed the previous attempt.
        """
        from ...contracts.conditioning import POLICY, from_export
        from ...contracts.conditioning import images as condition_images
        from ...prompting import append_repair, check_budget, run_budget, with_references
        from . import images as reference_images

        self = self.for_case(case_id)
        templates = self.generation_templates
        trained = self.config["input_policy"] == POLICY
        snapshot = self.store.snapshot()["cases"][case_id]
        live = live_videos(snapshot)
        condition = None
        if trained:
            require(
                snapshot.get("proxy_handoff") or self.config.get("round", {}).get("proxy_handoff"),
                "Trained renderer requires a frozen proxy handoff",
            )
            condition = from_export(self.root, case_id)
            paths = condition_images(condition)
            if not live:
                require(
                    not feedback and not route_note and long_frames is None and reference_fallback is None,
                    "The first trained VIDEO uses only its frozen identity condition",
                )
                require(all(r["path"] in paths for r in references), "Extra reference outside the trained condition")
            else:
                require(
                    live[-1]["status"] == "REWORK", "Trained VIDEO repair requires an independently reviewed REWORK"
                )
            from .imported import references as imported_references

            identities = {
                r["subject_id"]: r for r in imported_references(self, case_id) if r.get("reference_kind") == "identity"
            }
            carried = self._restore(live[-1])["references"] if live else []
            extras = {r["path"]: r for r in [*carried, *references] if r["path"] not in paths}
            references = [identities[r["subject_id"]] for r in condition["references"]] + list(extras.values())
        references = self._fallback_references(case_id, references)
        from .subjects import require_ready

        require_ready(self, case_id, references)  # subject revision gate; concepts are never VIDEO references
        case = self.case(case_id)
        budget = run_budget(self.config)
        references = [_checked_reference(r) for r in references]
        if snapshot.get("bindings", {}).get("shot_context"):
            case = {**case, "video_shot": verified_read(snapshot["bindings"]["shot_context"], self.root)}
        if not trained and not live:
            if reference_images.run_policy(self.config).get("first_video_gt_only"):
                require(not references, "First VIDEO accepts only the scene GT image")
                require(self.config["input_policy"] == "gt_full_caption", "GT-only first VIDEO needs gt_full_caption")
            else:
                from .imported import references as imported_references

                known = {r["path"] for r in references}
                references.extend(
                    r
                    for r in imported_references(self, case_id)
                    if r.get("purpose") == "subject" and r["path"] not in known
                )
        retrying = bool(snapshot["attempts"]) and snapshot["attempts"][-1]["status"] in SEND_FAILED_STATES
        if retrying:
            require(
                send_retryable(self, case_id, self.store.snapshot()),
                f"{case_id}: the failed send {snapshot['attempts'][-1]['call_id']} used its retries "
                f"({send_failure_count(snapshot)} of {self.review_retry_budget()}, or no send budget left); "
                "the case waits for the user's technical-failure decision",
            )
        frames, fps = self.config["proxy"]["frames"], self.config["proxy"]["fps"]
        made_here = [r for r in references if r.get("image_attempt") or r.get("parent_image")]
        require(
            not made_here or self.config["input_policy"] != "proxy_only",
            f"{case_id}: a proxy-only VIDEO carries no reference images",
        )
        if live:
            body = self._restore(live[-1])["prompt"]
        elif trained or (self.config["input_policy"] == "adaptive" and not made_here):
            body = ""
        else:
            body = self._first_caption(case, (), "", frames, fps, with_gt=True, templates=templates)[0]
        if not trained or live:
            references = reference_images.admit(
                self,
                case_id,
                references,
                row=snapshot,
                body=body,
                seed=self.config["seed"] + len(live),
                round_index=len(live),
            )
        require(len(live) < self.config["budgets"]["max_rounds"], f"{case_id}: round cap reached")
        proxy_path = verify(snapshot["bindings"]["proxy"], self.root)
        if long_frames:
            from .long_generation import long_proxy

            # Rendering may take minutes. Readers and other cases must remain schedulable;
            # the transaction below rechecks the round before publishing this request.
            proxy_path = long_proxy(self, case, long_frames)
            frames = long_frames
        with self.store.transaction() as state:
            row = state["cases"][case_id]
            videos = live_videos(row)
            round_index = len(videos)
            require(round_index == len(live), f"{case_id} changed while its VIDEO was being prepared")
            require(round_index < self.config["budgets"]["max_rounds"], f"{case_id}: round cap reached")
            policy = self.config["input_policy"]
            images, previous, appended = [], None, []
            if trained and not videos:
                prompt, images = "", condition_images(condition)
            elif videos:
                previous = self._restore(videos[-1])
                repair_body = previous.get("caption_body", previous["prompt"])
                if trained and not previous["prompt"]:
                    from ...prompting import video_short

                    repair_body = video_short(
                        self.scene,
                        case,
                        self.config["proxy"]["frames"] / fps,
                        templates=templates,
                        with_gt=False,
                        brief=True,
                    )
                if long_frames and not route_note and policy != "proxy_only":
                    # The kept prompt states the original duration; say once how this attempt differs.
                    route_note = (
                        f"This attempt is generated as {long_frames} frames ({long_frames / fps:g} s) and "
                        "sampled back to the target length; follow the same full route and event order."
                    )
                prompt, images, appended = append_repair(
                    repair_body,
                    input_policy=policy,
                    budget=budget,
                    repair=feedback,
                    route_note=route_note,
                    previous_images=previous["images"],
                    references=references,
                    gt=self.scene.reference,
                    templates=templates,
                    strategy=self.config.get("input_strategy"),
                    opening=self._first_caption(
                        case, (), "", self.config["proxy"]["frames"], fps, with_gt=True, templates=templates
                    )[0]
                    if policy == "adaptive"
                    and (references or (reference_fallback or {}).get("with_gt"))
                    and not previous["images"]
                    else "",
                    add_gt=bool((reference_fallback or {}).get("with_gt")),
                )
            elif made_here:
                prompt = with_references(
                    body,
                    references,
                    feedback,
                    input_policy=policy,
                    templates=templates,
                    strategy=self.config.get("input_strategy"),
                )
                images = [str(self.scene.reference)] + [r["path"] for r in references]
            else:
                prompt, images = self._first_caption(case, references, feedback, frames, fps, templates=templates)
            check_budget(prompt, budget)
            if policy == "adaptive":
                from ...prompting import check_input_text

                check_input_text(prompt, self.config["input_strategy"])
            attempt_id = f"a{len(row['attempts']) + 1:03d}"
            call_id = f"{case_id}-{attempt_id}"
            folder = self.root / "calls" / call_id
            request = {
                "schema": "worldharness-video-request-v1",
                "call_id": call_id,
                "case_id": case_id,
                "stage": "VIDEO",
                "attempt": attempt_id,
                "round": round_index,
                "strategy": strategy,
                "prompt": prompt,
                "proxy": str(proxy_path),
                "images": images,
                "frames": frames,
                "fps": fps,
                "size": self.config["proxy"]["size"],
                "target_frames": self.config["proxy"]["frames"],
                "seed": self.config["seed"] + round_index,
                "renderer": self.config["renderer"],
                "input_policy": policy,
                "feedback": feedback,
                "references": [dict(r) for r in references],
                "prompt_templates": templates.bindings() if prompt else {},
                "image_bindings": [artifact(p) for p in images],
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt_chars": len(prompt),
                "prompt_bytes": len(prompt.encode()),
                "prompt_budget": budget,
            }
            if trained:
                request["condition"] = condition
            if prompt and any(r.get("covers_text") for r in references):
                from ...prompting import VIDEO_REFERENCE_TEMPLATES

                request["prompt_templates"].update(templates.bindings(VIDEO_REFERENCE_TEMPLATES))
            if _subset_of:
                request["subset_of"] = _subset_of
            if reference_fallback:
                # No PASS image or crop: the repair's inputs follow the frozen renderer (images.final_fallback).
                from ...prompting import input_mode

                request["reference_fallback"] = {**reference_fallback, "input_mode": input_mode(images)}
            if policy == "adaptive":
                request.update(
                    reference_images.input_record(self, case, images=images, references=references, previous=previous)
                )
            if previous:
                request["previous"] = {
                    k: previous[k]
                    for k in ("attempt", "call_id", "request", "prompt_sha256", "receipt", "image_bindings", "status")
                }
                request["appended"] = [
                    {
                        "kind": a["kind"],
                        "chars": len(a["text"]),
                        "sha256": hashlib.sha256(a["text"].encode()).hexdigest(),
                    }
                    for a in appended
                ]
                request["route_note"] = route_note
            if self.config.get("video_input_contract"):
                from .video_inputs import SCHEMA, assemble, describe, validate

                require(self.config["video_input_contract"] == SCHEMA, "Unknown VIDEO input contract")
                request["input_contract"] = SCHEMA
                request["input_conditions"] = describe(
                    images,
                    self.scene.reference,
                    references,
                    previous=previous.get("input_conditions", ()) if previous else (),
                    templates=templates,
                    bindings=request["image_bindings"],
                    input_policy=policy if not trained or not videos else None,
                )
                prompt, caption_body, input_base = assemble(
                    prompt,
                    request["input_conditions"],
                    previous_base=previous.get("input_base", ()) if previous else (),
                    input_policy=policy if not trained or not videos else None,
                )
                check_budget(prompt, budget)
                request.update(
                    prompt=prompt,
                    caption_body=caption_body,
                    input_base=input_base,
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    prompt_chars=len(prompt),
                    prompt_bytes=len(prompt.encode()),
                )
                request["input_roles"] = [row["role"] for row in request["input_conditions"]]
                validate(request, verify_bytes=False)
            folder.mkdir(parents=True)
            write(folder / "request.json", request)
            write_text(folder / "prompt.txt", prompt)
            attempt = {
                "id": attempt_id,
                "stage": "VIDEO",
                "call_id": call_id,
                "round": round_index,
                "strategy": strategy,
                "status": "PREPARED",
                "prompt": prompt,
                "request": artifact(folder / "request.json", self.root),
                "from_status": row["status"],
            }
            row["attempts"].append(attempt)
            row["status"] = "PREPARED"
            tasks.enqueue(state, f"video:{call_id}", "VIDEO", payload={"call_id": call_id, "case_id": case_id})
        return attempt

    def _fallback_references(self, case_id, references):
        """An original-H3 child run's first VIDEO of a case carries the parent's PASS references."""
        if references or not self.config.get("fallback"):
            return references
        row = self.store.snapshot()["cases"][case_id]
        if live_videos(row):
            return references
        from .fallback import first_references

        return first_references(self, case_id)
