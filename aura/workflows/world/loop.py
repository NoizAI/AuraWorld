"""Coordinate scene construction, reference generation and review.

Each revision retains its evidence. A successful audit still requires visual
approval before the scene can be promoted.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from ...core import Store, artifact, identifier, initial_state, ledger, now, read, require, seal, write
from . import builds_root, checks as world_checks, promote_build, source_image
from . import threejs_program as js_programs
from .packaging import package

SCHEMA = "worldharness-world-build-v2"
STAGES = ("NPC_SETUP", "SOURCE", "BUILD", "REFERENCE", "AUDIT", "READY", "REWORK_CAPPED", "BLOCKED")
TEMPLATES = ("worldbuild/session-system", "worldbuild/session-task", "worldbuild/session-api",
             "worldbuild/subject-removal", "worldbuild/world-review",
             "worldbuild/reference-view")
#: The one route: a Three.js scene module built in a single builder session.
ROUTE = js_programs.ROUTE
DEFAULT_PROXY = {"frames": 192, "fps": 24, "size": [768, 512], "fov": 70, "near_clip": 0.05, "far_clip": 600.0,
                 "crf": 20, "camera_probe_radius": 0.12,
                 "long_generation": {"frames": 226, "note": "Repair-only longer generation, sampled back to 192."}}
#: Each round is one long call that runs the whole loop; a call that stops early (its context, a
#: timeout) hands its files to the next round.
DEFAULT_BUDGETS = {"max_build_rounds": 6, "max_image_calls": 1, "max_reference_images": 12}
# A revision whose call never produced an answer: the builder timed out or the API returned nothing.
# These buy no design iteration, so they are not spent out of the round cap (see `_agent_revisions`).
# A live, charged FAILED is still capped by the agent-call ledger.
TECHNICAL_FAILURES = {"FAILED", "RECONCILED_FAILED", "SETTLED_FAILED", "UNCERTAIN"}
PROBE_CHECKS = {
    "camera_clear": "The camera never enters geometry or sees through surfaces along any route.",
    "world_continues": "No route shows the end of the world, holes, missing ground or floating parts.",
    "stable_inventory": "Objects keep their count and shape as the view changes.",
    "moving_parts": "Doors, gates and lids hinge correctly and move in a plausible direction.",
    "first_frame": "Cases marked as starting at the GT camera begin exactly on the photograph's view.",
}


def create_program_build(build_id, *, scene_id, image=None, prompt=None, notes="", proxy=None, budgets=None,
                         agents=None, design=None, route=ROUTE, camera_reach=None, references=True, seed=None,
                         review=True, video_reference_without_subject=True, npc_request=None):
    """Freeze the reference, templates and budgets for a new world.

    A seed supplies the initial scene files. An unresolved background-motion
    choice pauses construction before the first model request.
    """
    require(route == ROUTE, f"Unknown world build route {route!r}; the only route is {ROUTE!r}")
    from .npcs import validate_request, questions
    npc_request=validate_request(npc_request or {'mode':'ask'})
    if camera_reach is None:
        from ...world.volume import DEFAULT_REACH
        camera_reach = dict(DEFAULT_REACH)
    camera_reach = None if camera_reach is False else camera_reach     # False: no camera volume
    identifier(build_id)
    identifier(scene_id)
    require(bool(image) != bool(prompt), "A world build needs exactly one of an image or a prompt")
    root = builds_root() / build_id
    require(not root.exists(), f"World build exists: {root}")
    seeded = None
    if seed:
        from .session import seed_record
        seeded = seed_record(seed)
    root.mkdir(parents=True)
    source = {"image": str(Path(image).resolve()), "image_sha256": artifact(image)["sha256"]} if image else \
        {"prompt": prompt}
    from ...core.templates import freeze
    bindings = freeze(TEMPLATES, root)
    config = seal({"schema": SCHEMA, "id": build_id, "scene_id": scene_id, "route": route, "source": source,
                   "notes": notes, "proxy": {**DEFAULT_PROXY, **(proxy or {})},
                   "budgets": {**DEFAULT_BUDGETS, **(budgets or {})},
                   "session": True, "controls_required": True, "camera_reach": camera_reach, "references": bool(references),
                   "review": bool(review),
                   "goal": {"objective": "Deliver an editable world faithful to the source and complete over the configured camera volume.",
                            "completion": "Final saved files pass the harness audit, including visual evidence, required assets and enabled independent review; present the bound revision for user preview.",
                            "handoff": "Keep unfinished files and concrete next_steps when external input or a real budget or technical boundary requires another call.",
                            "authority": "The existing build stages, charged budgets and user preview gate decide progress and acceptance."},
                   "npc_request": npc_request,
                   "video_reference_without_subject": bool(video_reference_without_subject),
                   **({"seed": seeded} if seeded else {}),
                   "agents": agents or {},
                   "design": {"preview": 4, "seed": 7, **(design or {})},
                   "prompt_templates": bindings, "created_at": now()})
    write(root / "build.json", config)
    state = initial_state()
    state.update(schema="worldharness-world-build-state-v2", stage="SOURCE", revisions=[])
    if npc_request['mode']=='ask':
        state.update(stage='NPC_SETUP',waiting='Configure dynamic roles before building',
                     npc_questions=questions(scene_id=scene_id, seed=seeded if seed else None))
    write(root / "state.json", state)
    return root


class ProgramBuild:
    """The build-audit-repair loop of one world (a scene module built in builder sessions)."""

    def __init__(self, build_id_or_path):
        path = Path(build_id_or_path)
        self.root = path if path.is_absolute() else builds_root() / str(build_id_or_path)
        self.store = Store(self.root, config="build.json")
        self.config = self.store.config
        require(self.config.get("route") in ("program", ROUTE), f"Not a world build of this engine: {self.root}")

    def _require_current(self):
        """A build of a removed route has no stages this engine can advance."""
        require(self.route == ROUTE and self.session,
                f"{self.config['id']} was built with a removed route ({self.route}, session="
                f"{bool(self.config.get('session'))}); its records stay readable, but it cannot be advanced: "
                "start a new build")

    # ---------------------------------------------------------------- the route
    @property
    def route(self) -> str:
        return self.config["route"]

    @property
    def session(self) -> bool:
        """Whether this build runs the single-session loop (every build this engine creates does)."""
        return bool(self.config.get("session"))

    @property
    def program_route(self):
        """The module that runs, checks and serves this build's scene module."""
        return js_programs

    def _shell_provenance(self, folder) -> dict:
        """Verify that the saved revision used the expected renderer shell."""
        workdir = Path(folder) / "work" / "program"
        from ...proxy import threejs
        shell = js_programs.verify_shell(workdir, threejs.shell_digest())
        return {"page_shell": {name: {"path": str(workdir / name), "sha256": digest}
                               for name, digest in sorted(shell.items())}}

    # ---------------------------------------------------------------- helpers
    @property
    def reference(self) -> Path:
        return self.root / "source" / "reference.png"

    def template(self, template_id):
        from ...core.templates import frozen
        return frozen(self.root, self.config["prompt_templates"], template_id)

    def fill(self, template_id, **values):
        """Fill the build's frozen template; values for fields an older frozen version lacks are left out."""
        template = self.template(template_id)
        return template.fill(**{k: v for k, v in values.items() if k in template.fields()})

    def binding(self, template_id):
        b = self.config["prompt_templates"][template_id]
        return {"id": b["id"], "version": b["version"], "sha256": b["sha256"]}

    def image_size(self):
        with Image.open(self.reference) as im:
            return im.size

    def revision(self, rev):
        return self.root / "revisions" / rev

    def last(self, key=None):
        revs = [r for r in self.store.snapshot()["revisions"] if key is None or r.get(key)]
        return max(revs, key=lambda r: int(r["id"][1:]), default=None)

    def status(self):
        state = self.store.snapshot()
        return {"build": self.config["id"], "scene_id": self.config["scene_id"], "stage": state["stage"],
                "revisions": [{k: r.get(k) for k in ("id", "stage", "status", "verdict", "problems")}
                              for r in state["revisions"]],
                "accepted": state.get("accepted"), "waiting": state.get("waiting"),
                "goal": {"contract": self.config.get("goal"), "stage": state["stage"],
                         "revision": state.get("accepted"), "waiting": state.get("waiting")},
                "npc_questions": state.get('npc_questions') if state['stage']=='NPC_SETUP' else None,
                "npc_request": state.get('npc_request') or self.config.get('npc_request'),
                "visual_preview": state.get("visual_preview"),
                "diagnostic_preview": state.get("diagnostic_preview"),
                "preview_export_error": state.get("preview_export_error"),
                "agent_calls": {s: ledger.budget_used(state, s, ledger="agent_calls") for s in ("BUILD", "REVIEW")},
                "image_calls": ledger.budget_used(state, "IMAGE")}

    def _set(self, stage, **details):
        require(stage in STAGES, stage)
        with self.store.transaction() as state:
            state.update(stage=stage, **details)
            Store.event(state, "STAGE", stage=stage, **details)

    def _agent_revisions(self, state=None):
        """Count attempts that delivered reviewable work. Technical failures still consume the call budget."""
        state = state or self.store.snapshot()
        return sum(1 for r in state["revisions"] if r["stage"] == "BUILD"
                   and (r.get("status") or "").upper() not in TECHNICAL_FAILURES)

    def authorized_rounds(self, state=None) -> int:
        """Extra BUILD rounds the operator granted by name, beyond `budgets.max_build_rounds`."""
        state = state or self.store.snapshot()
        return sum(int(g.get("rounds", 1)) for g in state.get("round_authorizations") or [])

    def round_cap(self, state=None) -> int:
        """The rounds this build may spend: its sealed budget plus the operator's grants.

        The grant lives in `state.json`, not in the sealed `build.json` (a build's configuration never
        changes after creation); every grant keeps the operator's own words and is an event.
        """
        return int(self.config["budgets"]["max_build_rounds"]) + self.authorized_rounds(state)

    def authorize_round(self, *, actor, evidence, rounds=1, charged_calls=None):
        """Record the operator granting `rounds` more BUILD rounds, and reopen a capped build at BUILD.

        A cap is the harness stopping, not the operator's verdict: when the operator says to go on,
        their actual words are kept with the count, and the build continues from the files the last
        call left (the next BUILD inherits them). Nothing already charged is refunded or resend.
        """
        require(actor and str(evidence or "").strip(), "Extra build rounds need the actor and the operator's "
                                                       "actual words as evidence, never a paraphrase")
        rounds = int(rounds)
        require(rounds > 0, "Extra build rounds must be at least one")
        if charged_calls is not None:
            charged_calls = int(charged_calls)
            require(charged_calls > 0, "Extra charged calls must be at least one")
        state = self.store.snapshot()
        idle = not any(c.get("status") in ledger.OPEN + ("UNCERTAIN",)
                       for c in state.get("agent_calls", {}).values())
        require(state["stage"] in ("REWORK_CAPPED", "BLOCKED", "READY") or
                (state["stage"] == "BUILD" and idle),
                f"this build is at {state['stage']}, not stopped at a cap or the operator's gate")
        with self.store.transaction() as state:
            state.setdefault("round_authorizations", []).append(
                {"rounds": rounds, "actor": actor, "evidence": str(evidence).strip(), "at": now(),
                 "stage_before": state["stage"]})
            if charged_calls is not None:
                state["round_authorizations"][-1]["charged_calls"] = charged_calls
            Store.event(state, "AUTHORIZE", rounds=rounds, actor=actor, stage_before=state["stage"])
        self._set("BUILD", waiting="the operator granted another round")
        return self.status()

    def _build_call_limit(self) -> int:
        """The builder's charged-call allowance in the agent ledger: the rounds and their stall retries."""
        retries = 1 + int(self.config.get("stall_retries", 2))
        grants = self.store.snapshot().get("round_authorizations") or []
        return int(self.config["budgets"]["max_build_rounds"]) * retries + sum(
            int(g.get("charged_calls", int(g.get("rounds", 1)) * retries)) for g in grants)

    def _new_revision(self, stage, *, free=False):
        state = self.store.snapshot()
        index = len(state["revisions"]) + 1
        require(free or self._agent_revisions(state) < self.round_cap(state),
                "Build round cap reached")
        rev = f"r{index:02d}"
        self.revision(rev).mkdir(parents=True, exist_ok=True)
        return rev

    def _record(self, record):
        with self.store.transaction() as state:
            state["revisions"].append(record)

    def _update(self, rev, **fields):
        with self.store.transaction() as state:
            next(r for r in state["revisions"] if r["id"] == rev).update(**fields)

    def accepted_scene(self) -> Path:
        state = self.store.snapshot()
        require(state.get("accepted"), f"World build {self.config['id']} has no accepted revision")
        return self.revision(state["accepted"]) / "scene"

    def present_preview(self):
        from .visual_preview import present
        return present(self)

    def decide_preview(self, request):
        from .visual_preview import decide
        return decide(self, request)

    # ----------------------------------------------------------------- stages
    def source(self, providers):
        """Copy the given image, or generate it once from the prompt (charged image call, never retried)."""
        from .npcs import effective
        request=effective(self)
        require(not request or request['mode']!='ask','Resolve NPC_SETUP before creating the source')
        source_image(self, providers)
        self._set("BUILD")

    def settle_interrupted(self, call_id, *, reason="", operator=None):
        """Settle interrupted calls only when local process and output evidence is conclusive."""
        state = self.store.snapshot()
        call = state["agent_calls"][call_id]
        from ...core import ledger as ledger_module
        require(call["status"] in ledger_module.OPEN,
                f"{call_id} is {call['status']}; reconcile it instead of settling it from evidence")
        require(call.get("host") in (None, ledger_module.host()),
                f"{call_id} was sent from {call.get('host')}; this host cannot settle it")
        require(not ledger_module.process_alive(call.get("pid")),
                f"{call_id}'s process {call.get('pid')} is still running on this host")
        evidence = {"kind": "pid_gone", "pid": call.get("pid"), "host": ledger_module.host(), "at": now(),
                    "reason": reason or "the sending process is gone on this host"}
        output, status = None, "FAILED"
        with self.store.transaction() as state:
            ledger_module.settle(state, call_id, status, evidence=evidence, output=output,
                                 reason="" if output else "Process stopped without a complete output", folder=Path(call["folder"]),
                                 ledger="agent_calls")
            # A call killed before it answered usually has no revision record yet (`_record` writes one
            # when the call returns); the settled revision is recorded either way, so the build's own
            # history still shows the attempt.
            record = next((r for r in state["revisions"] if r["id"] == call["attempt"]), None)
            if record is None:
                record = {"id": call["attempt"], "stage": "BUILD", "at": now(), "route": self.route}
                state["revisions"].append(record)
            record.pop("problems", None)
            record.update(status="SETTLED_" + status, settled_from_evidence=evidence,
                          **({"problems": ["the builder call's process was killed before it answered"]}
                             if not output else {}))
        from .session import keep_workbench
        keep_workbench(self, call["attempt"])
        self._set("BUILD", waiting=None)
        return record

    def reconcile(self, call_id, *, status, evidence, operator):
        """Settle an UNCERTAIN builder call from evidence (no refund, no resend), then continue on BUILD.

        A session call delivers files, not an answer: whatever the operator settles it as, the files its
        workbench holds are kept for the next call, and nothing is audited until a call delivers.
        """
        state = self.store.snapshot()
        call = state["agent_calls"][call_id]
        require(call["status"] == "UNCERTAIN", f"{call_id} is {call['status']}, not UNCERTAIN")
        with self.store.transaction() as state:
            ledger.reconcile(state, call_id, status, evidence=evidence, operator=operator, ledger="agent_calls")
            record = next((r for r in state["revisions"] if r["id"] == call["attempt"]), None)
            if record is not None:
                record.update(status="RECONCILED_" + status,
                              reconciliation={"evidence": evidence, "operator": operator})
        from .session import keep_workbench
        keep_workbench(self, call["attempt"])
        self._set("BUILD", waiting=None)
        return record

    def compile(self, rev, files, record, notes=""):
        """Run the scene module, package the scene and run the static checks (no model calls)."""
        from ...core.provenance import git_manifest
        route = js_programs
        folder = self.revision(rev)
        record["engine"] = git_manifest()
        route.write_files(folder / "program", files)
        write(folder / "program-notes.json", {"notes": notes})
        layout = read(folder / "layout.json")
        trace = read(folder / "trace.json")
        built, problems, log = route.run(files, layout, folder)
        write(folder / "program-run.json", log)
        record["files"] = sorted(f["path"] for f in files)
        if built is None or problems:
            record.update(problems=problems, status="INVALID")
            self._record(record)
            self._set("BUILD")
            return record
        world = route.world_document(built, layout, layout["title"])
        omitted = built.get("omitted", [])
        write(folder / "omitted.json", {"omitted": omitted})
        scene_dir = folder / "scene"
        if scene_dir.exists():
            shutil.rmtree(scene_dir)
        scene_dir.mkdir()
        from .probing import scene_proxy
        proxy = scene_proxy(self.config["proxy"], layout)
        # The page builds the world from the module the agent wrote, not from the compiled
        # `world.json`, so the package carries the module and the layout the module was served.
        module = scene_dir / "module"
        for f in files:
            (module / f["path"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(folder / "program" / f["path"], module / f["path"])
        write(module / "layout.json", js_programs.module_layout(layout))
        scene, semantics, review, prompts = package(layout, world, scene_id=self.config["scene_id"],
                                                    reference="reference.png", proxy=proxy)
        from ...scene.controls import workspace as control_workspace
        controls = control_workspace(folder, world)
        if controls is not None:
            semantics['controls'] = controls
            shutil.copy2(folder / 'controls.json', scene_dir / 'controls.json')
        if (folder / "exploration.json").is_file():
            scene["exploration"] = "exploration.json"
            shutil.copy2(folder / "exploration.json", scene_dir / "exploration.json")
        if (folder / "npcs.json").is_file():
            scene["npcs"] = "npcs.json"
            shutil.copy2(folder / "npcs.json", scene_dir / "npcs.json")
        for name, value in (("scene.json", scene), ("world.json", world), ("semantics.json", semantics),
                            ("review.json", review), ("prompts.json", prompts)):
            write(scene_dir / name, value)
        shutil.copy2(self.reference, scene_dir / "reference.png")
        write(scene_dir / "provenance.json", {"build": self.config["id"], "revision": rev, "route": self.route,
                                              "trace": artifact(folder / "trace.json"),
                                              "program": [artifact(folder / "program" / f["path"]) for f in files],
                                              "reference": artifact(self.reference),
                                              **self._shell_provenance(folder)})
        from ...scene import load
        try:
            scene_obj = load(scene_dir, with_module=False)
        except Exception as error:  # noqa: BLE001 - a package error is builder feedback
            record.update(problems=[f"package does not load: {error}"[:800]], status="INVALID")
            self._record(record)
            self._set("BUILD")
            return record
        try:
            # Drawn by the scene's own page (the module as packaged), the renderer production uses.
            from ...proxy.threejs import Page
            size = world_checks.gt_size(layout, proxy["size"][0])
            with Page(folder / "work" / "program", width=size[0], height=size[1]) as page:
                page.init(js_programs.module_layout(layout))
                report = world_checks.checks(world, layout, trace, folder, proxy, self.reference,
                                             semantics=semantics, scene_like=scene_obj, omitted=omitted, page=page)
        except Exception as error:  # noqa: BLE001 - a world the renderer cannot take is builder feedback
            record.update(problems=[f"the proxy renderer cannot render this world: {error}"[:800]], status="INVALID")
            self._record(record)
            self._set("BUILD")
            return record
        write(folder / "summary.json", route.summary(world, layout))
        record.update(problems=report["problems"], warnings=report["warnings"],
                      checks=artifact(folder / "checks.json", self.root),
                      status="COMPILED" if not report["problems"] else "INVALID")
        self._record(record)
        if report["problems"]:
            self._set("BUILD")
        return record

    #: Where each PROBE check is decided in code, by `proxy/render.render_case` (proxy-check.json):
    #: every one of them is, so the probe asks no model.
    PROBE_DECIDED_BY = {
        "camera_clear": "camera_collisions (pybullet/page ray test per frame)",
        "world_continues": "enclosed_unfilled_fraction and bottom_unfilled_fraction per frame",
        "stable_inventory": "visible inventory per frame against the layout's counts",
        "moving_parts": "joint limits, encoded states, declared events, inert joints",
        "first_frame": "gt_start: frame-0 eye, direction and fov against the GT camera",
    }

    def _mechanical_probe(self, rev, probe_dir, chosen, sheets):
        """The probe verdict, from the programs that already decided every check.

        Reached only when every case's proxy-check.json reported no issue. Writes a result with the
        shape an independent review would have (verdict, failing_cases, repair), marked `decided_by: program`
        so the record never passes it off as an independent review.
        """
        assert set(self.PROBE_DECIDED_BY) == set(PROBE_CHECKS)
        out = probe_dir / "review"
        result = {"verdict": "PASS", "checks": {k: "PASS" for k in PROBE_CHECKS}, "failing_cases": [],
                  "observations": "Every probe check is decided in code by proxy-check.json; no case reported "
                                  "an issue, so no model was asked.",
                  "repair": "", "decided_by": "program", "independent": None, "evidence": self.PROBE_DECIDED_BY,
                  "cases": [c["case_id"] for c in chosen],
                  "sheets": [artifact(p, self.root) for p in sheets], "at": now()}
        write(out / "result.json", result)
        self._update(rev, probe=artifact(out / "result.json", self.root), probe_verdict="PASS",
                     probe_decided_by="program")
        return self._probe_outcome(rev, "PASS", [])

    def _probe_outcome(self, rev, verdict, problems):
        if verdict == "PASS":
            with self.store.transaction() as state:
                if state.get("accepted") != rev:
                    state.pop("preview_decision", None)
                    state.pop("visual_preview", None)
                state["accepted"] = rev
            self._set("READY", waiting="user visual confirmation")
            if self.config.get("video_reference_without_subject") and (self._providers or {}).get("image"):
                try:
                    self.video_reference(self._providers)
                except Exception as error:  # noqa: BLE001 - the world is READY either way; the call is in the ledger
                    with self.store.transaction() as state:
                        state["video_reference_error"] = str(error)[:800]
            try:
                self.present_preview()
                with self.store.transaction() as state:
                    state.pop("preview_export_error", None)
            except Exception as error:  # Export failures do not spend another builder call.
                with self.store.transaction() as state:
                    state["preview_export_error"] = str(error)
                    state["waiting"] = "visual preview export failed; retry world present: " + str(error)
                    Store.event(state, "VISUAL_PREVIEW_FAILED", revision=rev, error=str(error))
            return "PASS"
        if self._agent_revisions() >= self.round_cap():
            self._set("REWORK_CAPPED", waiting="build round cap reached; the operator decides")
        else:
            self._set("BUILD")
        return "REWORK" if verdict else "INVALID"

    def build_session(self, agents):
        """BUILD: one builder call owning trace, measurement, world and alignment (`session`)."""
        from .session import build_call
        return build_call(self, agents)

    def audit(self):
        """AUDIT: the harness re-runs the workbench's checks on the delivered files (`session`)."""
        from .session import audit
        return audit(self)

    _providers = None

    def video_reference(self, providers) -> Path | None:
        """Package a subject-free video reference while preserving the original scene image."""
        from . import people
        scene_dir = self.accepted_scene()
        spec = read(scene_dir / "scene.json")
        if spec.get("video_reference"):
            return scene_dir / spec["video_reference"]
        module_layout = scene_dir / "module" / "layout.json"
        subject = read(module_layout).get("subject") if module_layout.is_file() else None
        if not subject:
            return None
        label = subject.get("label") or subject.get("kind", "person")
        prompt = self.fill("worldbuild/subject-removal", subject=label)
        made, why = people.without_subject(self.reference, people.subject_pixels(subject, spec["gt_camera"]),
                                           lambda request: self._video_reference_call(request, providers), prompt)
        if made is None:
            with self.store.transaction() as state:
                state["video_reference_error"] = why
            return None
        shutil.copyfile(made, scene_dir / "reference-without-subject.png")
        spec["video_reference"] = "reference-without-subject.png"
        write(scene_dir / "scene.json", spec)
        with self.store.transaction() as state:
            state["video_reference"] = {"revision": state["accepted"],
                                        "image": artifact(scene_dir / spec["video_reference"], self.root),
                                        "record": artifact(made.with_name("aligned.json"))
                                        if made.with_name("aligned.json").is_file() else None}
            state.pop("video_reference_error", None)
        return scene_dir / spec["video_reference"]

    def _video_reference_call(self, request, providers) -> Path | None:
        from ... import providers as registry
        folder = self.root / "calls" / "subject-removal"
        if (folder / "image.png").is_file():
            return folder / "image.png"
        registry.require_image(providers)
        folder.mkdir(parents=True, exist_ok=True)
        write(folder / "request.json", request)
        limit = sum(int(self.config["budgets"].get(k, 0)) for k in ("max_image_calls", "max_reference_images")) + 1
        with self.store.transaction() as state:
            ledger.reserve(state, "subject-removal", case_id=None, stage="IMAGE", attempt="video-reference",
                           limit=limit, folder=folder, request_binding=artifact(folder / "request.json", self.root))
        try:
            receipt = registry.dispatch("IMAGE", request, folder, providers)
        except BaseException as error:
            with self.store.transaction() as state:
                ledger.mark(state, "subject-removal", "UNCERTAIN", error=str(error)[:2000])
            raise
        write(folder / "provider-receipt.json", receipt)
        ok = receipt.get("status") == "SUCCEEDED" and (folder / "image.png").is_file()
        with self.store.transaction() as state:
            ledger.mark(state, "subject-removal", "SUCCEEDED" if ok else "FAILED",
                        receipt=artifact(folder / "provider-receipt.json", self.root))
        return folder / "image.png" if ok else None

    def advance(self, *, providers, agents, max_steps=40):
        self._require_current()
        if (self.store.snapshot().get("operator_pause") or {}).get("resume_requires_user"):
            return self.status()
        self._providers = providers
        for _ in range(max_steps):
            state = self.store.snapshot()
            stage = state["stage"]
            if stage == "BUILD" and ledger.budget_used(state, "BUILD", ledger="agent_calls") >= self._build_call_limit():
                self._set("REWORK_CAPPED", waiting="charged build-call allowance reached; existing outputs retained")
                break
            if stage == "BUILD" and self._agent_revisions(state) >= self.round_cap(state):
                self._set("REWORK_CAPPED", waiting="build round cap reached; the operator decides")
                break
            if stage == "SOURCE":
                self.source(providers)
            elif stage == "BUILD":
                record = self.build_session(agents)
                failed = any(r["id"] == record["id"] and r.get("status") in TECHNICAL_FAILURES
                             for r in self.store.snapshot()["revisions"])
                if record["status"] not in ("DELIVERED", "SALVAGED") or failed:
                    break
            elif stage == "AUDIT":
                self.audit()
                source = next((r for r in reversed(self.store.snapshot()["revisions"])
                               if r["stage"] == "BUILD" and r.get("status") == "DELIVERED"), None)
                notes = self.root / source["session"] / "notes.json" if source and source.get("session") else None
                if notes and notes.is_file() and read(notes).get("delivery_requested") is True:
                    self._deliver_diagnostic()
                    break
            elif stage == "REFERENCE":
                from .session import references
                if references(self, providers)["status"] == "INVALID" and \
                        self._agent_revisions() >= self.round_cap():
                    self._set("REWORK_CAPPED", waiting="reference views refused and no build round left")
                    break
            else:
                break
        current = self.store.snapshot()
        if current["stage"] == "BUILD" and ledger.budget_used(current, "BUILD", ledger="agent_calls") >= self._build_call_limit():
            self._set("REWORK_CAPPED", waiting="charged build-call allowance reached; existing outputs retained")
        if self.store.snapshot()["stage"] in ("REWORK_CAPPED", "BLOCKED"):
            self._deliver_diagnostic()
        return self.status()

    def _deliver_diagnostic(self):
        try:
            self.present_preview()
        except Exception as error:
            with self.store.transaction() as state:
                state["preview_export_error"] = str(error)
                Store.event(state, "DIAGNOSTIC_PREVIEW_FAILED", error=str(error))

    def promote(self, *, actor):
        target = promote_build(self, actor=actor)
        from ...reporting.hub import automatic_root
        destination = automatic_root(self.root)
        if destination:
            from ...scene import load
            from .visual_preview import publish_scene
            publish_scene(load(target, with_module=False), root=destination)
        return target


def _prepend_photo(photo, sheet):
    """Put the GT photograph (as frame 0 for the video model) in front of a contact sheet's first row."""
    from PIL import ImageDraw
    with Image.open(sheet) as grid, Image.open(photo) as first:
        first = first.convert("RGB")
        cell_h = 210
        first.thumbnail((320, cell_h))
        out = Image.new("RGB", (grid.width + 330, max(grid.height, cell_h + 22)), "#eeeeee")
        out.paste(first, (0, 0))
        ImageDraw.Draw(out).text((4, cell_h + 2), "GT photograph (first frame)", fill="black")
        out.paste(grid, (330, 0))
    out.save(sheet)


def gt_aspect_size(width, image, multiple=32):
    """Approximate the GT aspect at the requested width, rounding height to the video grid.

    Rounding can change the aspect; reference canvases must scale this returned size, not the GT size.
    """
    w, h = image
    height = max(multiple, int(round(width * h / w / multiple)) * multiple)
    return [int(width), int(height)]
