"""Open a production run and advance its cases through generation and adoption."""

from __future__ import annotations

import hashlib
import os
from copy import copy, deepcopy
from functools import lru_cache
from pathlib import Path

from ... import scene as scenes
from ...core import (
    Store,
    artifact,
    ledger,
    now,
    read,
    require,
    seal,
    sealed,
    tasks,
    verified_read,
    verify,
    write,
)
from ...core import templates as prompt_templates
from ...core.paths import runs_root
from ...core.provenance import git_manifest
from ...core.results import is_capped, is_final
from . import exports
from .attempts import (
    TRANSPORT_FIELDS,
    RunAttempts,
    fail_case,
    note_send_failure,
)
from .recovery import RunRecovery
from .reviews import RunReviews


def _reference(value, key):
    """Is `value` a name a credential can be read by, rather than the credential itself?"""
    import re

    if key == "key_env":
        return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value))  # an environment variable name
    return not Path(value).is_absolute() and "/" not in value and ".." not in value and value.endswith(".env")


@lru_cache(maxsize=1)
def _proxy_scene(run_root):
    """Load the immutable scene once per spawned worker, outside the per-case task queue."""
    return scenes.load(run_root / "inputs" / "scene", with_module=False)


def _render_proxy_job(run_root, case, proxy, scene=None):
    from ...proxy.render import render_case

    scene = scene or _proxy_scene(run_root)
    checks = {"subjects": scene.semantics.get("subject_checks", {})}
    return render_case(
        run_root, case, scene.world, proxy, scene_checks=checks, semantics=scene.semantics, gt=scene.reference
    )


class Run(RunAttempts, RunRecovery, RunReviews):
    """Operations on one existing run. Every mutation is a Store transaction."""

    def __init__(self, run_id_or_path):
        path = Path(run_id_or_path)
        self.root = path if path.is_absolute() else runs_root() / str(run_id_or_path)
        self.store = Store(self.root)
        self.config = self.store.config
        self._scene = None

    def send_limit(self, *, state=None, case_id=None):
        from .budgets import send_limit

        return send_limit(self, state=state, case_id=case_id)

    def authorize_sends(self, **authorization):
        from .budgets import authorize_sends

        return authorize_sends(self, **authorization)

    @property
    def scene(self):
        if self._scene is None:
            self._scene = scenes.load(self.root / "inputs" / "scene")
        return self._scene

    def for_case(self, case_id):
        """Use an accepted scene revision or a cleaned GT without changing other workers' scene."""
        if self.config.get("release") != "round_preview":
            return self
        path = self.root / "cases" / case_id / "proxy-handoff.json"
        if not path.is_file():
            return self
        link = sealed(read(path))
        if not link.get("scene_override"):
            return self
        source = verify(link["source_handoff"])
        manifest = sealed(read(source))
        require(manifest["case_id"] == case_id, "Scene handoff belongs to another case")
        from .imported import shared_scene

        view = copy(self)
        view._scene = shared_scene(manifest)
        view.scene_files = manifest["scene_files"].copy()
        if manifest.get("clean_reference"):
            view.scene_files[str(view.scene.reference)] = manifest["clean_reference"]
        return view

    def template(self, template_id):
        """A prompt template as frozen with this run (runs created before templates use the current file)."""
        bindings = self.config.get("prompt_templates")
        if bindings is None:
            return prompt_templates.load(template_id)
        return prompt_templates.frozen(self.root, bindings, template_id)

    @property
    def generation_templates(self):
        from ...prompting import Templates

        return Templates(self.template)

    def case(self, case_id):
        from .subjects import current

        revised = current(self.root, case_id)
        return (
            verified_read(revised["case"], self.root) if revised else read(self.root / "cases" / case_id / "case.json")
        )

    def render_proxies(self, case_ids=None, workers=None):
        """Render each case independently and publish its checked bindings as soon as it finishes."""
        from ...scene.construction import validate
        from ...proxy.render import page_proxy

        snapshot = self.store.snapshot()
        rows = snapshot["cases"]
        ids = list(case_ids) if case_ids is not None else [c for c, r in rows.items() if r["status"] == "PLANNED"]
        if not ids:
            return {}
        require(len(ids) == len(set(ids)), "Duplicate proxy case")
        proxy = page_proxy(self.config["proxy"], self.root / "inputs" / "scene")
        jobs = []
        for case_id in ids:
            require(
                rows[case_id]["status"] in ("PLANNED", "PROXY_REWORK"),
                f"{case_id} is not pending proxy generation or repair",
            )
            case = self.case(case_id)
            if case.get("environment"):
                validate(self.scene.world, self.scene.construction, case)
            jobs.append((case_id, case))
        workers = workers if workers is not None else self.config["proxy"].get("render_workers")
        workers = int(workers) if workers else min(8, os.cpu_count() or 1)
        results = {}

        def publish(case_id, bindings):
            check = read(self.root / bindings["proxy_check"]["path"])
            with self.store.transaction() as state:
                row = state["cases"][case_id]
                require(row == rows[case_id], f"{case_id} changed during proxy rendering")
                row.update(status="PROXY_READY" if check["status"] == "PASS" else "PROXY_REWORK", bindings=bindings)
                tasks.finish(state, f"proxy:{case_id}", "SUCCEEDED", check=check["status"])
            results[case_id] = check["status"]

        if workers > 1 and len(jobs) > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            from multiprocessing import get_context

            with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("spawn")) as pool:
                futures = {pool.submit(_render_proxy_job, self.root, case, proxy): cid for cid, case in jobs}
                for future in as_completed(futures):
                    publish(futures[future], future.result())
        else:
            for cid, case in jobs:
                publish(cid, _render_proxy_job(self.root, case, proxy, self.scene))
        return {cid: results[cid] for cid, _ in jobs}

    def present(self, gate: str):
        from .gates import present

        return present(self, gate)

    def decide(self, gate: str, *, decision: str, actor: str, evidence: str):
        from .gates import decide

        return decide(self, gate, decision=decision, actor=actor, evidence=evidence)

    def released(self, gate: str) -> bool:
        """`proxy` is released by this run's proxy gate or, for a round run, by the round's preview gate."""
        gates = self.store.snapshot()["gates"]
        if gate == "proxy" and self.config.get("release") == "round_preview":
            return gates.get("preview", {}).get("decision") == "APPROVE"
        return gates.get(gate, {}).get("decision") == "APPROVE"

    def drop(self, case_ids, *, actor, reason):
        """Remove cases from the scope (e.g. a failed proxy check). Their files stay on disk."""
        require(actor and reason, "Dropping cases needs an actor and a reason")
        with self.store.transaction() as state:
            for case_id in case_ids:
                row = state["cases"][case_id]
                require(not any(a.get("output") for a in row["attempts"]), f"{case_id} already has a video")
                row.update(status="DROPPED", dropped={"actor": actor, "reason": reason, "at": now()})
                self.store.event(state, "DROP", case_id=case_id, actor=actor, reason=reason)

    def bind_release(self, gate: str, record: dict, *, source: str):
        """Record a round-level decision (e.g. the preview gate) in this run, by reference."""
        require(self.config.get("release") == "round_preview", "This run is not released by a round gate")
        with self.store.transaction() as state:
            state["gates"][gate] = {"decision": record["decision"], "source": source, "record_sha256": record["sha256"]}
            self.store.event(state, "GATE", gate=gate, decision=record["decision"], source=source)

    def eligible_cases(self, state):
        if not self.released("proxy"):
            return []
        pilot_only = not self.released("pilot")
        return [
            cid
            for cid, row in state["cases"].items()
            if row["status"] in ("PROXY_READY", "REWORK") and not is_capped(row) and (row["pilot"] or not pilot_only)
        ]

    def renderer_fallback(self, case_ids, **kwargs):
        """Create the linked original-H3 child run of this run for exhausted cases."""
        from .fallback import create as create_fallback

        return create_fallback(self, case_ids, **kwargs)

    def select_reference(self, case_id, purpose, *, projection=None, frame=None, box=None, defect=None):
        """A frame-selection record for a reference (writes nothing).

        Purposes: `subject` / `opening_view` and `defect_region` (the reviewer's own frame and
        region; pass `frame`, `box` and the defect row).
        """
        from .images import select

        return select(
            self.for_case(case_id), case_id, purpose, projection=projection, frame=frame, box=box, defect=defect
        )

    def prepare_image(
        self, case_id, *, selection, feedback="", subject_source=None, render_frame=None, feedback_source=None
    ):
        """Prepare one reference IMAGE call: inputs [target proxy frame, GT, (subject source)], no send."""
        from .images import prepare

        return prepare(
            self.for_case(case_id),
            case_id,
            selection=selection,
            feedback=feedback,
            subject_source=subject_source,
            render_frame=render_frame,
            feedback_source=feedback_source,
        )

    def dispatch_image(self, call_id, provider_config, *, generate=None):
        from .images import dispatch

        return dispatch(self, call_id, provider_config, generate=generate)

    def record_image_review(self, case_id, image_id, token):
        from .images import record_review

        return record_review(self, case_id, image_id, token)

    def review_image(self, case_id, image_id, agent_settings, *, crop_id=None):
        """Review a reference image or one crop against the scene bound to this case."""
        from .images import review

        return review(self.for_case(case_id), case_id, image_id, agent_settings, crop_id=crop_id)

    def technical_failures(self, *, decision=None, cases=None, actor=None, evidence=None, image_send_cap=None):
        """List the reviews and IMAGE sends whose technical retries are used up (and show them to the user),
        or record the user's `retry` / `mark` decision on them (`images.decide_technical_failures`)."""
        from .images import decide_technical_failures, present_technical_failures

        if decision is None:
            require(image_send_cap is None, "An IMAGE send cap requires a retry decision")
            return present_technical_failures(self)
        return decide_technical_failures(
            self, decision=decision, cases=cases, actor=actor, evidence=evidence, image_send_cap=image_send_cap
        )

    def authorize_image_sends(self, **authorization):
        """Show exhausted IMAGE send scopes or append an explicitly authorized finite grant."""
        from .images import authorize_image_sends

        return authorize_image_sends(self, **authorization)

    def crop_reference(self, case_id, image_id, *, crop_box, region, entities, actor, authorization=None):
        from .images import crop

        return crop(
            self.for_case(case_id),
            case_id,
            image_id,
            crop_box=crop_box,
            region=region,
            entities=entities,
            actor=actor,
            authorization=authorization,
        )

    def record_crop_review(self, case_id, image_id, crop_id, token):
        from .images import record_crop_review

        return record_crop_review(self, case_id, image_id, crop_id, token)

    def image_reference(self, case_id, image_id, *, crop=None):
        """The VIDEO `references=` entry of a PASS image (or a scoped-PASS crop)."""
        from .images import reference

        return reference(self.for_case(case_id), case_id, image_id, crop=crop)

    def retract_reference(self, *, sha256, evidence, actor, reason):
        from .images import retract

        return retract(self, sha256=sha256, evidence=evidence, actor=actor, reason=reason)

    def select_reference_subset(self, case_id, attempt_id, *, keep, evidence, reason, actor):
        from .images import subset

        return subset(self, case_id, attempt_id, keep=keep, evidence=evidence, reason=reason, actor=actor)

    def reusable_references(self, case_id, attempt_id):
        from .images import reusable

        return reusable(self, case_id, attempt_id)

    def restore_attempt(self, case_id, attempt_id):
        """Recover the verified request, prompt, images, parameters and receipt from a prior VIDEO."""
        row = self.store.snapshot()["cases"][case_id]
        attempt = next((a for a in row["attempts"] if a["id"] == attempt_id), None)
        require(attempt and attempt["stage"] == "VIDEO", f"{case_id} has no VIDEO attempt {attempt_id}")
        return self._restore(attempt)

    def _restore(self, attempt):
        request = verified_read(attempt["request"], self.root)
        folder = self.root / "calls" / request["call_id"]
        prompt = request["prompt"]
        require(prompt == attempt["prompt"], f"{request['call_id']}: the recorded prompt differs from its request")
        text = folder / "prompt.txt"
        require(
            not text.is_file() or text.read_text() == prompt,
            f"{request['call_id']}: prompt.txt differs from the request",
        )
        require(
            request.get("prompt_sha256") in (None, hashlib.sha256(prompt.encode()).hexdigest()),
            f"{request['call_id']}: the prompt hash differs from the request",
        )
        bindings = request.get("image_bindings")
        if bindings is not None:
            require(
                [str(Path(b["path"])) for b in bindings] == [str(Path(p).resolve()) for p in request["images"]],
                f"{request['call_id']}: image order changed",
            )
            for binding in bindings:
                verify(binding)
        else:  # requests written before image bindings: bind the files as they are now
            bindings = [{**artifact(p), "bound_at_restore": True} for p in request["images"]]
        receipt = folder / "provider-receipt.json"
        return {
            "attempt": attempt["id"],
            "call_id": request["call_id"],
            "status": attempt["status"],
            "request": attempt["request"],
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "images": list(request["images"]),
            "image_bindings": bindings,
            "references": request.get("references", []),
            "input_conditions": request.get("input_conditions", []),
            **(
                {"caption_body": request["caption_body"], "input_base": request["input_base"]}
                if "caption_body" in request
                else {}
            ),
            "parameters": {
                k: request.get(k)
                for k in (
                    "frames",
                    "fps",
                    "size",
                    "target_frames",
                    "seed",
                    "renderer",
                    "input_policy",
                    "strategy",
                    "proxy",
                )
            },
            "receipt": artifact(receipt, self.root) if receipt.is_file() else None,
            "output": attempt.get("output"),
        }

    def execution(self):
        """Where this process runs from, and whether it matches the run's recorded commit.

        A run is reproducible from the commit in `run.json`; code changes afterwards are not
        part of it. `aw run resume` refuses to continue from a different checkout.
        """
        original = self.config.get("git") or {}
        recorded = original.get("commit")
        current = git_manifest()
        matches = (
            recorded == current["commit"]
            if recorded is not None
            else original.get("source_digest") == current["source_digest"]
        )
        return {
            "recorded": recorded,
            "current": current["commit"],
            "dirty": current["dirty"],
            "source_digest": current["source_digest"],
            "matches": matches,
        }

    def check_execution(self):
        """Require the recorded commit or the installed engine's recorded digest."""
        state = self.execution()
        if state["recorded"] is None:
            require(state["matches"], "The installed engine differs from the source digest recorded by this run")
            return state
        require(
            state["matches"],
            f"Run {self.config['id']} was created from commit {state['recorded'][:12]}, but this checkout is "
            f"{str(state['current'])[:12]}. Run it from the recorded commit (`aw workspace create --commit "
            f"{state['recorded'][:12]}`), or create a new run from today's code.",
        )
        return state

    def provider_config(self, base=None):
        """`base` (default: the run's frozen providers) with this run's bindings applied.

        A binding carries the whole transport as it stands after that binding, so a later
        binding composes over the earlier one instead of dropping its fields.
        """
        config = deepcopy(base or self.config["providers"])
        for stage, record in self.store.snapshot().get("provider_bindings", {}).items():
            section = "video" if stage == "VIDEO" else "image"
            config[section] = {**config.get(section, {}), **record["transport"]}
        return config

    def bind_provider(self, stage, *, config, reason, actor):
        """Change the transport of an idle stage and record the binding in run state.

        Only TRANSPORT_FIELDS may change. Future calls read the binding through provider_config.
        """
        require(stage in ("IMAGE", "VIDEO"), "Bind IMAGE or VIDEO")
        require(reason and actor, "A provider binding needs a reason and an actor")
        section = "video" if stage == "VIDEO" else "image"
        state = self.store.snapshot()
        active = [
            c
            for c, v in state["calls"].items()
            if v["stage"] == stage and v["status"] in ("INTENT", "RUNNING", "UNCERTAIN")
        ]
        require(not active, f"{stage} generation is not idle: {active}; finish or reconcile it first")
        new = (config or {}).get(section)
        require(new, f"Provider config has no {section} section")
        current = self.config["providers"].get(section, {})
        require(
            new.get("kind", current.get("kind")) == current.get("kind"),
            f"{stage}: the provider kind cannot change ({current.get('kind')})",
        )
        require(
            new.get("model", current.get("model")) == current.get("model"),
            f"{stage}: the model cannot change in a binding ({current.get('model')} -> {new.get('model')})",
        )
        unknown = set(new) - set(TRANSPORT_FIELDS[stage]) - set(current)
        require(not unknown, f"{stage}: a binding only changes transport fields ({sorted(unknown)})")
        previous = state.get("provider_bindings", {}).get(stage, {}).get("transport", {})
        transport = {**previous, **{k: v for k, v in new.items() if k in TRANSPORT_FIELDS[stage]}}
        require(transport, f"{stage}: the binding changes no transport field")
        for key in ("key_env", "key_file"):
            value = transport.get(key)
            require(
                value is None or (isinstance(value, str) and _reference(value, key)),
                f"{stage}: {key} must be a name, not a literal value ({value!r}); credentials stay as "
                "key_env / key_file references and are read at send time",
            )
        record = seal(
            {
                "schema": "worldharness-provider-binding-v1",
                "run": self.config["id"],
                "stage": stage,
                "transport": transport,
                "previous": {k: current.get(k) for k in transport},
                "model": current.get("model"),
                "reason": reason,
                "actor": actor,
                "git": git_manifest(),
                "at": now(),
            }
        )
        folder = self.root / "bindings"
        folder.mkdir(exist_ok=True)
        path = folder / f"{stage.lower()}-{record['sha256'][:12]}.json"
        write(path, record)
        with self.store.transaction() as state:
            state.setdefault("provider_bindings", {})[stage] = {
                "transport": transport,
                "actor": actor,
                "reason": reason,
                "at": now(),
                "record": artifact(path, self.root),
            }
            self.store.event(state, "BIND_PROVIDER", stage=stage, actor=actor)
        return record

    def dispatch(self, call_id, provider_config, *, generate=None):
        """Send one prepared call. Intent first; a crash leaves it UNCERTAIN.

        `generate(request, folder)` replaces the provider call for a resident GPU worker
        (`controller.worker`); the ledger, receipt and attempt updates are unchanged. Bindings
        (`bind_provider`) are applied to the given config.
        """
        from ... import providers

        provider_config = self.provider_config(provider_config)
        folder = self.root / "calls" / call_id
        request = read(folder / "request.json")
        from ...contracts.conditioning import POLICY, from_export

        if self.config["input_policy"] == POLICY:
            row = self.store.snapshot()["cases"][request["case_id"]]
            attempt = next((a for a in row["attempts"] if a["call_id"] == call_id), None)
            require(
                attempt and verified_read(attempt["request"], self.root) == request,
                "VIDEO request differs from its prepared attempt",
            )
            require(
                request.get("input_policy") == POLICY
                and request.get("condition") == from_export(self.root, request["case_id"]),
                "VIDEO request differs from the trained input contract",
            )
            if request["round"]:
                from .images import admit

                previous = verified_read(request["previous"]["request"], self.root)
                admit(
                    self,
                    request["case_id"],
                    request["references"],
                    row=row,
                    body=previous["prompt"],
                    seed=request["seed"],
                    round_index=request["round"],
                )
        if self.config.get("video_input_contract"):
            from .video_inputs import SCHEMA, validate

            require(request.get("input_contract") == SCHEMA, "Missing VIDEO input contract")
            validate(request)
        with self.store.transaction() as state:
            ledger.reserve(
                state,
                call_id,
                case_id=request["case_id"],
                stage=request["stage"],
                attempt=request["attempt"],
                limit=self.send_limit(state=state, case_id=request["case_id"]),
                folder=folder,
                request_binding=artifact(folder / "request.json", self.root),
            )
            token = tasks.claim(state, f"video:{call_id}", "dispatcher", seconds=4 * 3600)
            tasks.start(state, f"video:{call_id}", token)
            state["calls"][call_id]["status"] = "RUNNING"
        try:
            receipt = (
                generate(request, folder)
                if generate
                else providers.dispatch(request["stage"], request, folder, provider_config)
            )
        except Exception as error:  # noqa: BLE001 - settled from local evidence, never re-sent
            # Verify the output first. A provider can fail after writing a complete video.
            try:
                settled = self.settle_own_failure(call_id, error)
            except Exception:  # noqa: BLE001 - a failed settlement must not hide the send error
                settled = None
            if settled is None:
                with self.store.transaction() as state:
                    ledger.mark(state, call_id, "UNCERTAIN", error=str(error)[:2000])
                    tasks.finish(state, f"video:{call_id}", "UNCERTAIN", token, error=str(error)[:500])
            raise
        if request["frames"] != request["target_frames"]:
            # Keep the long generation; review and export use the sampled video.
            from ...proxy.media import inspect_video, retime

            (folder / "video.mp4").rename(folder / "video-long.mp4")
            mapping = retime(
                folder / "video-long.mp4",
                folder / "video.mp4",
                target_frames=request["target_frames"],
                fps=request["fps"],
            )
            write(folder / "retime.json", mapping)
            receipt.update(
                long_video=artifact(folder / "video-long.mp4"),
                video=artifact(folder / "video.mp4"),
                retime=artifact(folder / "retime.json"),
            )
            # Metadata must describe the artifact alongside it. Preserve the
            # backend's original long-video check under its own explicit key.
            receipt["long_video_check"] = receipt.get("video_check") or inspect_video(
                folder / "video-long.mp4", frames=request["frames"], fps=request["fps"], size=request["size"]
            )
            receipt["video_check"] = inspect_video(
                folder / "video.mp4", frames=request["target_frames"], fps=request["fps"], size=request["size"]
            )
        write(folder / "provider-receipt.json", receipt)
        ok = receipt.get("status", "SUCCEEDED") == "SUCCEEDED" and (folder / "video.mp4").is_file()
        with self.store.transaction() as state:
            ledger.mark(
                state,
                call_id,
                "SUCCEEDED" if ok else "FAILED",
                receipt=artifact(folder / "provider-receipt.json", self.root),
                possibly_billed=bool(receipt.get("possibly_billed")),
            )
            tasks.finish(state, f"video:{call_id}", "SUCCEEDED" if ok else "FAILED", token)
            row = state["cases"][request["case_id"]]
            attempt = next(a for a in row["attempts"] if a["call_id"] == call_id)
            if ok:
                attempt.update(
                    status="GENERATED",
                    output=artifact(folder / "video.mp4", self.root),
                    real_model=receipt.get("real_model", False),
                )
                row["status"] = "GENERATED"
            else:
                # A definite send failure permits a new attempt within the retry budget.
                reason = str(receipt.get("error", "the provider returned no video"))[:500]
                count = note_send_failure(
                    row,
                    attempt,
                    reason,
                    {
                        "kind": "provider_receipt",
                        "host": ledger.host(),
                        "at": now(),
                        "receipt": artifact(folder / "provider-receipt.json", self.root),
                    },
                    budget=self.review_retry_budget(),
                )
                if count > self.review_retry_budget():
                    fail_case(
                        row,
                        stage="generation",
                        failures=count,
                        budget=self.review_retry_budget(),
                        reason=f"the VIDEO send failed {count} times: {reason}",
                        attempt=attempt["id"],
                        from_status=attempt.get("from_status") or "PROXY_READY",
                        sends=[f["call_id"] for a in row["attempts"] for f in a.get("failed_sends", [])],
                    )
                    self.store.event(
                        state, "GENERATION_SKIP", case_id=request["case_id"], attempt=attempt["id"], failures=count
                    )
                else:
                    row["status"] = attempt.get("from_status") or "PROXY_READY"
                self.store.event(state, "SEND_FAILED", case_id=request["case_id"], call_id=call_id, failures=count)
        return receipt

    def charged_agent(self, call_id, *, stage, limit, case_id=None, attempt=None):
        """Charge each call at send intent and enforce the limit for its operation."""
        from ...agents import run_charged

        if stage == "REVIEW":
            limit = None

        def runner(call, settings, folder):
            return run_charged(
                self.store, call_id, call, settings, folder, stage=stage, limit=limit, case_id=case_id, attempt=attempt
            )

        return runner

    def pending_agent_calls(self, case_id, state=None):
        """Unsettled calls block another paid agent call for this case, across IMAGE/VIDEO/PROPOSE."""
        state = state or self.store.snapshot()
        return [
            key
            for key, call in state.get("agent_calls", {}).items()
            if call.get("case_id") == case_id
            and (
                call["status"] in ledger.OPEN + ("UNCERTAIN",)
                or (
                    key.startswith("review-")
                    and call.get("stage") == "REVIEW"
                    and call["status"] == "SUCCEEDED"
                    and key.removeprefix("review-").split("-t", 1)[0] not in state.get("reviews", {})
                )
            )
        ]

    def _adopted_attempts(self, state):
        adopted = set()
        for export in state.get("adopted", {}).values():
            for pair in read(self.root / export["manifest"]["path"]).get("pairs", []):
                adopted.add((pair["case_id"], pair["attempt"]))
        return adopted

    def accept_video(self, case_id, *, gate, actor, evidence):
        """Record the user's acceptance of one presented video as its own label.

        Bound to the presentation of `gate` that showed this exact video (path + sha256).
        It never changes the review verdict and never makes a video training data: export
        still needs an independent PASS. `evidence` is the user's actual words.
        """
        require(actor and evidence, "User acceptance needs the actor and the user's actual words")
        state = self.store.snapshot()
        shown_ref = state["gates"].get(gate, {}).get("presentation")
        require(shown_ref, f"Present the {gate} gate first")
        shown = read(self.root / shown_ref["path"])
        row = next((r for r in shown["rows"] if r.get("case_id") == case_id), None)
        require(row and row.get("video"), f"{case_id} has no video in the {gate} presentation")
        attempt = next(
            a
            for a in state["cases"][case_id]["attempts"]
            if a.get("output") and a["output"]["sha256"] == row["video"]["sha256"]
        )
        verify(attempt["output"], self.root)
        record = seal(
            {
                "schema": "worldharness-user-acceptance-v1",
                "case_id": case_id,
                "attempt": attempt["id"],
                "video": attempt["output"],
                "presentation": shown_ref,
                "presentation_version": shown["version"],
                "actor": actor,
                "evidence": evidence,
                "review_verdict": attempt.get("status"),
                "review": attempt.get("review"),
                "note": "User acceptance, separate from the independent review; not a training PASS.",
                "at": now(),
            }
        )
        path = self.root / "gates" / "acceptance" / f"{case_id}-{attempt['id']}-{record['sha256'][:12]}.json"
        write(path, record)
        with self.store.transaction() as state:
            state.setdefault("acceptances", {}).setdefault(case_id, []).append(
                {"attempt": attempt["id"], "record": artifact(path, self.root), "actor": actor}
            )
            self.store.event(state, "USER_ACCEPTANCE", case_id=case_id, attempt=attempt["id"], actor=actor)
        return record

    def _adopted(self, state):
        return exports.adopted(self, state)

    def export(self, export_id, *, actor):
        return exports.export_pairs(self, export_id, actor=actor)

    def export_testset(self, export_id, *, actor):
        return exports.export_testset(self, export_id, actor=actor)

    def done(self, state=None):
        """Every case in the released scope is final (PASS, capped REWORK, closed FAILED, ...)."""
        state = state or self.store.snapshot()
        released = state["gates"].get("pilot", {}).get("decision") == "APPROVE"
        scope = [r for r in state["cases"].values() if r["pilot"] or released]
        return all(is_final(r) for r in scope)

    def phase(self):
        """proxy | pilot | pilot_gate | bulk | done (for orchestration and status)."""
        state = self.store.snapshot()
        if not self.released("proxy"):
            return "proxy"
        pilot_released = state["gates"].get("pilot", {}).get("decision") == "APPROVE"
        if any(
            r["status"] in ("PLANNED", "PROXY_REWORK")
            and (pilot_released or r["pilot"] or self.config.get("release") != "round_preview")
            for r in state["cases"].values()
        ):
            return "proxy"
        if not pilot_released:
            pilots = [r for r in state["cases"].values() if r["pilot"] and r["status"] != "DROPPED"]
            return "pilot_gate" if all(is_final(r) for r in pilots) else "pilot"
        return "done" if self.done(state) else "bulk"

    def usage(self, state=None):
        """Tokens, GPU seconds and images from this run's receipts, by phase and case (core/usage.py)."""
        from ...core import usage

        return usage.summarize(state or self.store.snapshot(), self.root)

    def status(self):
        state = self.store.snapshot()
        counts = {}
        for row in state["cases"].values():
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        usage = self.usage(state)
        return {
            "run": self.config["id"],
            "scene": self.config["scene"]["scene_id"],
            "cases": counts,
            "calls_used": ledger.budget_used(state),
            "max_sends": self.send_limit(state=state),
            "frozen_max_sends": self.config["budgets"]["max_sends"],
            "agent_calls": {
                stage: ledger.budget_used(state, stage, ledger="agent_calls")
                for stage in ("REVIEW", "PROPOSE", "BUILD")
            },
            "open_calls": [f"{b}:{c}" for b, c, _ in ledger.open_calls(state)],
            "gates": {k: v.get("decision") for k, v in state["gates"].items()},
            # Which INPUT review round each proxy is in, and how many repair rounds the run
            # has spent, so a reader can reconstruct the preview chain from the status alone.
            "proxy_review_rounds": {c: len(row.get("proxy_repairs") or []) + 1 for c, row in state["cases"].items()},
            "proxy_repair_rounds": {
                "spent": max((len(row.get("proxy_repairs") or []) for row in state["cases"].values()), default=0),
                "max": self.proxy_repair_budget(),
            },
            "usage": {
                "total": usage["total"],
                "by_phase": usage["by_phase"],
                "unknown_reasons": usage["unknown_reasons"],
            },
        }
