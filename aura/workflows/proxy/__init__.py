"""Coordinate planning, subject preparation, construction, rendering and repair.

A batch records its state under `<data>/proxy-batches/<batch-id>/`. Accepted
capabilities unblock deferred cases. Calls count against the budget at send
intent, and uncertain outcomes require settlement before retrying.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path

from ...agents import AgentCall, run_charged
from ...contracts import validate_json
from ...core import Store, artifact, file_lock, ledger, now, read, require, seal, sealed, verified_read, write, write_new
from ...core.templates import freeze as freeze_templates
from ...core.templates import frozen
from ...scene import load
from . import library
from .definition import DEFAULT_BUDGETS as DEFAULT_BUDGETS
from .definition import SCHEMA as SCHEMA
from .definition import TEMPLATES, batches_root
from .definition import create as create
from .execution import BatchExecution
from .pipeline import _render_job, compile_render
from .planning import BatchPlanning
from .repairs import BatchRepairs
from .subjects import BatchSubjects, ImageServiceUnavailable

STAGES = (
    "PLAN",
    "CAPABILITY_BUILD",
    "SUBJECTS",
    "PROXY_BUILD",
    "COMPILE",
    "RENDER",
    "REPLAN",
    "PAGE",
    "DONE",
    "BLOCKED",
)


class Batch(BatchPlanning, BatchSubjects, BatchExecution, BatchRepairs):
    """Coordinate a frozen batch and resume from its last recorded stage."""

    def __init__(self, path):
        p = Path(path)
        self.root = (p if p.is_absolute() or p.exists() else batches_root() / str(path)).resolve()
        self.store = Store(self.root, config="batch.json")
        self.config = self.store.config
        from ...contracts.input_rules import batch_rules

        self.input_rules = batch_rules(self.config)
        from .capabilities import scene_root

        self.scene = load(scene_root(self), with_module=False)
        self._support = None
        from ...proxy.testsets import RouteCache

        self._held_routes = RouteCache()
        self._holdout_checks = {}

    @property
    def duration(self) -> float:
        return (self.config["proxy"]["frames"] - 1) / self.config["proxy"]["fps"]

    @property
    def support(self):
        if self._support is None:
            from ...world.support import Support

            self._support = Support(self.scene.world)
        return self._support

    def volume(self):
        from ...world import volume as volumes

        gt = self.scene.world.get("source_camera") or {}
        ground = self.support.ground(*gt["eye"][:2])
        return self.scene.spec.get("camera_volume") or volumes.from_reach(None, gt["eye"][2] - ground)

    def template(self, template_id):
        revisions = self.store.snapshot().get("template_revisions", [])
        bindings = dict(self.config["prompt_templates"])
        for row in revisions:
            bindings.update(sealed(verified_read(row, self.root))["templates"])
        return frozen(self.root, bindings, template_id)

    def refresh_templates(self, template_ids, *, actor, reason):
        """Explicitly freeze new instructions for future calls without rewriting old inputs."""
        require(actor and reason.strip(), "Template refresh needs an actor and reason")
        ids = list(template_ids)
        require(ids and set(ids) <= set(TEMPLATES), "Unknown batch template")
        with self.store.transaction() as state:
            require(
                state["stage"] == "BLOCKED"
                and not state.get("decision")
                and not any(row["status"] in ledger.OPEN + ("UNCERTAIN",) for row in state["agent_calls"].values()),
                "Refresh templates only at a settled coordinator checkpoint",
            )
            rows = state.setdefault("template_revisions", [])
            root = self.root / "template-revisions"
            index = max((int(p.name) for p in root.glob("*") if p.name.isdigit()), default=0) + 1
            folder = root / f"{index:03d}"
            bindings = freeze_templates(ids, folder)
            for binding in bindings.values():
                binding["path"] = str((folder / binding["path"]).relative_to(self.root))
            path = folder / "revision.json"
            write_new(
                path,
                seal(
                    {
                        "at": now(),
                        "actor": actor,
                        "reason": reason,
                        "templates": bindings,
                        "previous_revisions": list(rows),
                        "original_templates": self.config["prompt_templates"],
                    }
                ),
            )
            rows.append(artifact(path, self.root))
            Store.event(state, "TEMPLATES_REFRESHED", templates=ids, revision=rows[-1])
        return path

    def planner_call_limit(self, state=None):
        """Read the frozen send cap or the user's immutable opt-in to uncapped planning."""
        limit = self.config["budgets"]["planner_calls"]
        require(limit is None or type(limit) is int and limit >= 0, "Invalid planner call limit")
        state = self.store.snapshot() if state is None else state
        binding = state.get("planner_call_policy")
        if binding:
            row = sealed(verified_read(binding, self.root))
            require(
                row["actor"] == "user"
                and isinstance(row["evidence"], str)
                and row["evidence"].strip()
                and row["previous_limit"] == limit
                and limit is not None
                and row["planner_calls"] is None,
                "Invalid unlimited planner authorization",
            )
            require(
                row["frozen_config"] == artifact(self.root / "batch.json", self.root),
                "Planner authorization belongs to another frozen batch",
            )
            return None
        return limit

    def authorize_unlimited_planner_calls(self, *, actor, evidence):
        """Remove only the batch-wide planner send cap after an explicit user reply."""
        require(
            actor == "user" and isinstance(evidence, str) and evidence.strip(), "An explicit user reply is required"
        )
        with file_lock(self.root / ".advance.lock", blocking=False), self.store.transaction() as state:
            require(
                not state.get("repair_planning")
                and not any(
                    row["status"] in ledger.OPEN + ("UNCERTAIN",)
                    for book in ledger.BOOKS
                    for row in state[book].values()
                ),
                "Amend planner policy only at a settled coordinator checkpoint",
            )
            previous = self.planner_call_limit(state)
            require(previous is not None, "Planner calls are already unlimited")
            record = seal(
                {
                    "actor": actor,
                    "evidence": evidence,
                    "previous_limit": previous,
                    "planner_calls": None,
                    "frozen_config": artifact(self.root / "batch.json", self.root),
                    "at": now(),
                }
            )
            target = self.root / "authorizations" / f"planner-calls-{record['sha256']}.json"
            write_new(target, record)
            state["planner_call_policy"] = artifact(target, self.root)
            Store.event(state, "PLANNER_CALL_POLICY_AUTHORIZED", policy=state["planner_call_policy"])
        return target

    def _set(self, stage, **fields):
        with self.store.transaction() as state:
            state.update(stage=stage, **fields)
            Store.event(state, "BATCH_STAGE", stage=stage, **{k: v for k, v in fields.items() if k == "waiting"})

    def _charged_agent(self, call_id, role, *, system, prompt, schema, images, agents, stage) -> dict | None:
        """One charged agent call and, on a technical failure, new charged calls up to the allowance.

        Returns the output, or None when every allowed attempt failed (recorded in the ledger)."""
        settings = dict(agents.get(role) or agents.get("builder") or {})
        require(settings.get("transport"), f"No agent settings for the {role} role")
        for attempt in range(1 + int(self.config["budgets"]["technical_retries"])):
            key = call_id if attempt == 0 else f"{call_id}-retry{attempt}"
            folder = self.root / "calls" / key
            state = self.store.snapshot()
            book = state["agent_calls"]
            if stage == "PROPOSE":
                limit = self.planner_call_limit(state)
            if key in book:
                row = book[key]
                if row["status"] == "SUCCEEDED" and (folder / "output.json").is_file():
                    if (folder / "rejected.json").exists():
                        continue
                    return read(folder / "output.json")
                if row["status"] in ledger.OPEN + ("UNCERTAIN",):
                    self._set("BLOCKED", waiting=f"{key} is {row['status']}; settle it before continuing")
                    return None
                continue
            if stage == "BUILD":
                own_limit = int(self.config["budgets"]["mesh_calls"])
                if sum(k.startswith("mesh-") for k in book) >= own_limit:
                    return None
                limit = ledger.budget_used(state, "BUILD", ledger="agent_calls") + 1
            if callable(prompt):
                prompt, images = prompt()
            call = AgentCall(role=role, system=system, prompt=prompt, schema=schema, images=list(images), templates=[])
            result = run_charged(self.store, key, call, settings, folder, stage=stage, limit=limit, retries=0)
            if result.status == "SUCCEEDED" and result.output is not None:
                try:
                    validate_json(result.output, schema)
                except ValueError as error:
                    # A paid answer that does not fit the schema is a technical failure: kept, never
                    # adopted, and the next attempt is a new charged call.
                    write(folder / "rejected.json", {"reason": str(error)[:2000], "output": result.output})
                    continue
                # The transport already wrote output.json and bound it in the receipt.
                return result.output
            if result.status == "UNCERTAIN":
                self._set("BLOCKED", waiting=f"{key} is UNCERTAIN; settle it before continuing")
                return None
        return None

    def _image(self, call_id, request: dict, providers: dict) -> Path | None:
        """Retry only definite, retryable failures, including after a batch restart."""
        from ... import providers as registry

        registry.require_image(providers)
        limit = int(self.config["budgets"]["image_calls"])
        retries = int(self.config["budgets"]["technical_retries"])
        for attempt in range(1 + retries):
            key = call_id if attempt == 0 else f"{call_id}-retry{attempt}"
            folder = self.root / "calls" / key
            snapshot = self.store.snapshot()
            if snapshot["stage"] == "BLOCKED":
                return None
            existing = snapshot["calls"].get(key)
            if existing:
                if existing["status"] == "SUCCEEDED":
                    return folder / "image.png"
                if existing["status"] != "FAILED":
                    self._set("BLOCKED", waiting=f"{key} is {existing['status']}; settle it before continuing")
                    return None
                if existing.get("retryable") is False or existing.get("possibly_billed"):
                    return None
                continue
            folder.mkdir(parents=True, exist_ok=True)
            write(folder / "request.json", request)
            with self.store.transaction() as state:
                if state["stage"] == "BLOCKED":
                    return None
                if ledger.budget_used(state) >= limit:
                    state.update(stage="BLOCKED", waiting=f"{key}: image request limit reached")
                    return None
                ledger.reserve(
                    state,
                    key,
                    case_id=None,
                    stage="IMAGE",
                    attempt=key,
                    limit=limit,
                    folder=folder,
                    request_binding=artifact(folder / "request.json", self.root),
                )
            try:
                receipt = registry.dispatch("IMAGE", request, folder, providers)
                write(folder / "provider-receipt.json", receipt)
                binding = artifact(folder / "provider-receipt.json", self.root)
                ok = receipt.get("status") == "SUCCEEDED" and (folder / "image.png").is_file()
                billed = bool(receipt.get("possibly_billed"))
                retryable = not ok and not billed and receipt.get("retryable", True)
            except BaseException as error:
                with self.store.transaction() as state:
                    ledger.mark(state, key, "UNCERTAIN", error=str(error)[:2000])
                    state.update(stage="BLOCKED", waiting=f"{key} is UNCERTAIN; settle it before continuing")
                raise
            uncertain = billed and receipt.get("failure") in ("timeout", "no_response", "read_failed")
            outage = retryable and receipt.get("http_status")
            with self.store.transaction() as state:
                status = "UNCERTAIN" if uncertain else "SUCCEEDED" if ok else "FAILED"
                ledger.mark(state, key, status, receipt=binding,
                            possibly_billed=billed, retryable=retryable)
                if uncertain:
                    state.update(stage="BLOCKED", waiting=f"{key} is UNCERTAIN; settle it before continuing")
                    return None
                if outage and (attempt == retries or ledger.budget_used(state) >= limit):
                    if state["stage"] != "BLOCKED":
                        state.update(stage="BLOCKED", waiting=f"{key}: HTTP {outage}, image request limit reached")
                    return None
            if ok:
                return folder / "image.png"
            if outage:
                raise ImageServiceUnavailable(
                    f"Image service returned HTTP {outage}. "
                    "Resume with advance when the service recovers. A new request uses the retry budget."
                )
            if not retryable:
                return None
        return None

    def _preserved_repair_baselines(self, state, case_ids):
        """Keep orphaned historical opportunities before a no-model rebuild adds attribution."""
        _, records = self.repair_accounting(state)
        selected = set(case_ids)
        return {
            cid: {
                "count": record["count"],
                "case_round": state["cases"][cid].get("round", 0),
                "source_folder": state["cases"][cid].get("folder"),
                "retained_from": deepcopy(state["cases"][cid].get("retained_from")),
            }
            for record in records
            if record["source"] == "legacy_unattributed"
            for cid in record["cases"]
            if cid in selected
        }

    @staticmethod
    def _start_rebuild(state, case_ids, round_no, *, actor, reason, preserved, **details):
        state["rounds"].append(
            {
                "round": round_no,
                "at": now(),
                "cases": case_ids,
                "rebuild": {
                    "actor": actor,
                    "reason": reason,
                    "model_calls": 0,
                    "preserved_repairs": preserved,
                    **details,
                },
            }
        )
        # Resolve assigned geometry before construction or compilation.
        state.update(round=round_no, stage="SUBJECTS", waiting=None)

    def recompile(self, case_ids, *, actor: str, reason: str):
        """Build and render cases again from their existing plans after a harness fix (no model call).

        Earlier attempts stay in each case's history and folders; the new attempt is a new round."""
        require(actor and reason.strip(), "A rebuild records who asked and why")
        case_ids = list(case_ids)
        with self.store.transaction() as st:
            preserved = self._preserved_repair_baselines(st, case_ids)
            round_no = st["round"] + 1
            for cid in case_ids:
                row = st["cases"][cid]
                previous_bindings = {
                    key: row.pop(key) for key in ("retained_from", "render_receipt", "geometry_preflight") if key in row
                }
                row["history"].append(
                    {
                        "plan": row["plan"],
                        "problems": row.get("problems", []),
                        "status": row["status"],
                        "folder": row.get("folder"),
                        **previous_bindings,
                    }
                )
                row.update(status="PLANNED", problems=[], round=round_no, planning_source="recompile")
            self._start_rebuild(st, case_ids, round_no, actor=actor, reason=reason, preserved=preserved)
            Store.event(st, "CASES_REBUILT", cases=case_ids, actor=actor, reason=reason)

    def rebind_people(self, case_ids, *, actor, reason):
        """Re-render completed plans with catalog identities; preserve paths, timing and other subjects."""
        ids = list(case_ids)
        pool = self.config.get("person_identity_pool", {})
        require(
            actor and reason.strip() and ids and len(ids) == len(set(ids)),
            "Identity replacement needs unique cases and an explicit reason",
        )
        require(pool.get("members"), "Identity replacement needs a frozen person catalog")
        with self.store.transaction() as st:
            require(
                not st.get("decision") and st["stage"] in ("PLAN", "SUBJECTS", "PAGE", "DONE"),
                "Replace identities before compilation or after a completed delivery",
            )
            for cid in ids:
                row = st["cases"].get(cid, {})
                people = [s for s in row.get("plan", {}).get("subjects", []) if s["kind"] == "person"]
                require(row.get("status") == "READY" and people, "Only completed person cases can be rebound")
                require(
                    all(
                        self.config.get("subject_profiles", {})
                        .get(library.category_key(s["category"]), {})
                        .get("identity_selection")
                        != "fixed"
                        for s in people
                    ),
                    "A fixed identity cannot be rebound",
                )
            preserved = self._preserved_repair_baselines(st, ids)
            round_no = st["round"] + 1
            changes = {}
            for cid in ids:
                row = st["cases"][cid]
                before = deepcopy(row["plan"])
                people = [s for s in row["plan"]["subjects"] if s["kind"] == "person"]
                old = {f"{cid}/{s['id']}": st["subjects"].pop(f"{cid}/{s['id']}", None) for s in people}
                retained = row.pop("retained_from", None)
                row["history"].append(
                    {
                        "plan": before,
                        "folder": row.get("folder"),
                        "status": row["status"],
                        "identity_bindings": old,
                        **({"retained_from": retained} if retained else {}),
                    }
                )
                for subject in people:
                    self._assign_person(st, cid, subject)
                changes[cid] = {
                    "previous_plan": before,
                    "previous_identities": old,
                    "replacement_identities": {f"{cid}/{s['id']}": st["subjects"][f"{cid}/{s['id']}"] for s in people},
                    "plan": deepcopy(row["plan"]),
                    "source_folder": row.get("folder"),
                }
                row.update(status="PLANNED", problems=[], round=round_no, planning_source="identity_rebind")
            path = self.root / "identity-rebindings" / f"r{round_no:02d}.json"
            write_new(
                path,
                seal(
                    {
                        "at": now(),
                        "actor": actor,
                        "reason": reason,
                        "cases": changes,
                        "preserved": "camera, paths, timing, NPC requests, non-person subjects and event controls",
                    }
                ),
            )
            self._start_rebuild(
                st, ids, round_no, actor=actor, reason=reason, preserved=preserved, identity_only=True
            )
            Store.event(st, "PERSON_IDENTITIES_REBOUND", record=artifact(path, self.root), cases=ids)
        return path

    def movable_parts(self) -> set:
        """Entities a case may move (`parts`): collidable pieces of the scene between 0.1 m and 4 m across,
        in groups of at most 12 pieces (a door, a sign board, a lid; not a large repeated group or the terrain)."""
        from ...scene.controls import declared

        controls = declared(self.scene)
        if controls is not None:
            return set(controls.get("movable_parts", []))
        import numpy as np

        sizes = Counter(e.get("parent") or e["id"].split("/")[0] for e in self.scene.world["entities"])
        out = set()
        for e in self.scene.world["entities"]:
            group = e.get("parent") or e["id"].split("/")[0]
            if not e.get("collision", True) or e.get("scope") == "background" or sizes[group] > 12:
                continue
            extent = np.ptp(np.asarray(e["vertices"], float), axis=0)
            if 0.1 <= extent.max() <= 4.0:
                out.add(e["id"])
        return out

    def request_visual_rework(self, case_id, *, issues, evidence, actor):
        """Record sampled visual feedback for an existing clip; preserve it for a new planner attempt."""
        require(
            actor and issues and all(isinstance(s, str) and s.strip() for s in issues),
            "Visual rework needs an actor and concrete findings",
        )
        require(evidence, "Visual rework needs bound evidence from the current attempt")
        with self.store.transaction() as state:
            require(
                state["stage"] in ("REPLAN", "PAGE", "DONE") and not state.get("decision"),
                "Finish rendering before visual feedback; an approved batch remains frozen",
            )
            row = state["cases"][case_id]
            require(row["status"] in ("READY", "CHECK_REJECTED"), "Visual feedback needs a rendered case")
            attempt = (self.root / row["folder"]).resolve()
            paths = [Path(p).resolve() for p in evidence]
            require(
                all(p.is_relative_to(attempt) for p in paths), "Visual evidence must belong to the displayed attempt"
            )
            record = seal(
                {
                    "schema": "worldharness-proxy-visual-feedback-v1",
                    "case": case_id,
                    "round": row["round"],
                    "at": now(),
                    "actor": actor,
                    "issues": list(issues),
                    "scope": "sampled_visual_inspection",
                    "independent": False,
                    "user_approval": None,
                    "evidence": [artifact(p, self.root) for p in paths],
                }
            )
            path = (
                self.root
                / "visual-feedback"
                / case_id
                / f"r{row['round']:02d}-{len(row.get('visual_feedback', [])) + 1:02d}.json"
            )
            write_new(path, record)
            bound = artifact(path, self.root)
            row.setdefault("visual_feedback", []).append(bound)
            row["history"].append(
                {
                    "status": row["status"],
                    "plan": row["plan"],
                    "folder": row["folder"],
                    "problems": list(row.get("problems", [])),
                    "visual_feedback": bound,
                }
            )
            row.update(
                status="VISUAL_REWORK",
                problems=list(row.get("problems", [])) + ["Sampled visual inspection: " + s for s in issues],
            )
            state.update(stage="REPLAN", waiting=None)
            Store.event(state, "VISUAL_REWORK_REQUESTED", case=case_id, feedback=bound, actor=actor)
        return path

    def render(self) -> int:
        """Render compiled cases and publish each result as its worker finishes."""
        return self._render(_render_job)

    def compile_render(self, *, builders=None):
        """Overlap independent work while deferring acceptance until batch checks finish."""
        return compile_render(self, _render_job, builders=builders)

    def page(self) -> Path:
        from .page import write_page

        path = write_page(self)
        self.remember_actions()
        self._set("DONE", page=str(path.relative_to(self.root)))
        return path

    def remember_actions(self):
        """Persist completed complex actions without claiming a visual approval."""
        from . import actions

        saved = {}
        state = self.store.snapshot()
        for cid, row in sorted(state["cases"].items()):
            if row["status"] == "READY" and not row.get("retained_from"):
                path = actions.admit(self, cid, state=state)
                if path is not None:
                    saved[cid] = str(path)
        return saved

    def retain(self, source, case_ids, *, actor, evidence):
        """Keep source output bindings while planning only the missing slots in this new batch."""
        from .retention import retain

        return retain(self, source, case_ids, actor=actor, evidence=evidence)

    def decide(self, *, decision: str, actor: str, evidence: str) -> Path:
        """Record the user's answer on the review page, bound to the exact page and cases they saw."""
        require(decision in ("APPROVE", "REJECT"), "decision is APPROVE or REJECT")
        require(actor and evidence.strip(), "A decision records the user's actual answer")
        state = self.store.snapshot()
        if decision == "APPROVE" and self.config.get("production"):
            require(self.status()["complete"], "Automatic production requires a complete proxy pilot")
        require(state["stage"] == "DONE" and (self.root / "review.html").is_file(), "Write the review page first")
        record = seal(
            {
                "schema": "worldharness-proxy-batch-decision-v1",
                "batch": self.config["id"],
                "decision": decision,
                "actor": actor,
                "evidence": evidence,
                "page": artifact(self.root / "review.html", self.root),
                "cases": {cid: row["status"] for cid, row in state["cases"].items()},
                "at": now(),
            }
        )
        path = self.root / "decisions" / f"{record['sha256'][:16]}.json"
        write_new(path, record)
        with self.store.transaction() as st:
            st["decision"] = artifact(path, self.root)
            Store.event(st, "BATCH_DECIDED", decision=decision, actor=actor)
        if decision == "APPROVE" and self.config.get("production"):
            from .production import create as create_production

            create_production(self)
        return path

    def advance(self, *, agents: dict, providers: dict, max_steps: int = 40) -> dict:
        with file_lock(self.root / ".advance.lock", blocking=False):
            self._require_extension_retention()
            try:
                return self._advance(agents=agents, providers=providers, max_steps=max_steps)
            except ImageServiceUnavailable as error:
                with self.store.transaction() as state:
                    if state["stage"] != "BLOCKED":
                        state["waiting"] = str(error)
                return self.status()

    def _require_extension_retention(self):
        extension = self.config.get("extension")
        if extension:
            binding = self.store.snapshot().get("retention")
            require(binding, "Expansion retention is incomplete; retain its frozen source before planning")
            record = sealed(verified_read(binding, self.root))
            require(set(record["cases"]) == set(extension["retained_ids"]), "Expansion retention cases differ")

    def _advance(self, *, agents: dict, providers: dict, max_steps: int) -> dict:
        from .repair_planning import overlap

        for _ in range(max_steps):
            state = self.store.snapshot()
            stage = state["stage"]
            if stage in ("PLAN", "SUBJECTS") and state.get("waiting"):
                self._set(stage, waiting=None)
            if stage == "PLAN":
                if not self.plan(agents, providers):
                    break
            elif stage == "CAPABILITY_BUILD":
                from .capabilities import advance as build_capabilities

                build_capabilities(self, agents)
            elif stage == "SUBJECTS":
                self.subjects(agents, providers)
            elif stage in ("PROXY_BUILD", "COMPILE") and self.config.get("execution_mode") == "pipeline":
                builders = agents if stage == "PROXY_BUILD" else None
                overlap(self, agents, lambda: self.compile_render(builders=builders))
            elif stage == "PROXY_BUILD":
                from .proxy_builder import advance as build_proxies

                overlap(self, agents, lambda: build_proxies(self, agents))
            elif stage == "COMPILE":
                overlap(self, agents, self.compile)
            elif stage == "RENDER":
                overlap(self, agents, self.render)
            elif stage == "REPLAN":
                self.replan(agents)
            elif stage == "PAGE":
                self.page()
            else:
                if (
                    stage == "DONE"
                    and self.config.get("split") == "test"
                    and self.input_rules["testset_owner"] == "batch"
                    and self.status()["complete"]
                ):
                    from .production import export_testset

                    export_testset(self)
                if stage == "DONE" and self.config.get("production") and state.get("decision"):
                    from .production import advance as advance_production

                    if verified_read(state["decision"], self.root)["decision"] == "APPROVE":
                        advance_production(self, agents=agents, providers=providers)
                break
        return self.status()

    def status(self) -> dict:
        state = self.store.snapshot()
        counts = Counter(row["status"] for row in state["cases"].values())
        ready = counts.get("READY", 0)
        target = int(self.config["count"])
        testset = self.root / "exports/testset-asset.json"
        production = self.root / "production"
        publication = None
        if state.get("production_selection"):
            selection = sealed(verified_read(state["production_selection"]))
            publication = sealed(verified_read(selection["result"]))
        elif (production / "result.json").exists():
            publication = read(production / "result.json")
        elif (production / "production.json").exists():
            publication = {"request": str(production / "production.json")}
        return {
            "batch": self.config["id"],
            "stage": state["stage"],
            "waiting": state.get("waiting"),
            "target_count": target,
            "ready_count": ready,
            "remaining_count": max(0, target - ready),
            "complete": state["stage"] == "DONE" and ready == target,
            "round": state["round"],
            "cases": dict(counts),
            "page": state.get("page"),
            "agent_calls": len(state["agent_calls"]),
            "image_calls": len(state["calls"]),
            "testset": read(testset) if testset.exists() else None,
            "production": publication,
        }
