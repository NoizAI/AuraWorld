"""Compile and render independent cases while preserving timeline dependencies."""

from __future__ import annotations

import shutil
from itertools import chain
from pathlib import Path

from ...core import artifact, now, read, require, seal, write, write_new
from .pipeline import _compile_stream, independent


class BatchExecution:
    """Publish worker outputs only after validating their case bindings."""

    def compile(self, *, on_compiled=None, available=None, deferred=None) -> int:
        from .compile import compiler_for
        from .proxy_builder import ready as construction_ready
        from .proxy_builder import requested as needs_builder

        state = self.store.snapshot()
        if available is None:
            require(not construction_ready(self), "Pending proxy construction must finish before compilation")
        else:
            # Only settled independent inputs can run before the final plan check.
            if state.get("waiting"):
                return 0
            rows = {}
            for cid in available:
                row = state["cases"][cid]
                if independent(row) and not needs_builder(row):
                    rows[cid] = row
            state["cases"] = rows
        compiler = compiler_for(self) if any(row["status"] == "PLANNED" for row in state["cases"].values()) else None
        requested = self.config.get("compile_workers", 1)
        jobs = []
        if compiler is not None and requested != 1:
            for cid, row in sorted(state["cases"].items()):
                if not independent(row):
                    continue
                try:
                    variants = {s["id"]: self.variant(cid, s["id"], state=state) for s in row["plan"]["subjects"]}
                except KeyError:
                    continue
                jobs.append((str(self.root), cid, row["plan"], variants, bool(row["slot"].get("follow"))))
        if compiler is None:
            done = 0
        elif len(jobs) > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            from .resources import compilation_environment, compile_capacity

            policy = compile_capacity(requested, len(jobs))
            self._execution_record("compile", policy)
            with (
                compilation_environment(),
                ProcessPoolExecutor(policy["workers"], mp_context=multiprocessing.get_context("spawn")) as pool,
            ):
                parallel = _compile_stream(pool, jobs, 2 * policy["workers"])
                done = self._finish_compilation(
                    compiler, state, parallel, on_compiled, {job[1] for job in jobs}, deferred
                )
        else:
            done = self._finish_compilation(compiler, state, (), on_compiled, deferred=deferred)
        if available is not None:
            return done
        self._check_diversity("compile")
        with self.store.transaction() as st:
            for cid, row in sorted(st["cases"].items()):
                previous = ((row.get("plan") or {}).get("npc_start") or {}).get("previous_case")
                if (
                    previous
                    and row["status"] == "COMPILED"
                    and st["cases"].get(previous, {}).get("status") not in ("COMPILED", "READY")
                ):
                    row.update(
                        status="COMPILE_REJECTED",
                        problems=["NPC continuation predecessor rejected by batch compile checks"],
                    )
        self._set("RENDER")
        return done

    def _finish_compilation(self, compiler, state, parallel, on_compiled, parallel_ids=(), deferred=None):
        def record(cid, **update):
            # Keep failures eligible for the same batch plan checks as their peers.
            if deferred is not None and update["status"] != "COMPILED":
                deferred[cid] = update
            else:
                with self.store.transaction() as st:
                    st["cases"][cid].update(update)

        done = 0
        serial = ((cid, None) for cid in sorted(state["cases"]) if cid not in parallel_ids)
        predecessors = {(row["plan"].get("npc_start") or {}).get("previous_case")
                        for row in state["cases"].values() if row["status"] == "PLANNED"}
        for cid, precompiled in chain(parallel, serial):
            row = state["cases"][cid]
            if (cid in predecessors and row["status"] in ("READY", "COMPILED")
                    and row.get("folder") and (self.root / row["folder"] / "case.json").is_file()):
                prior = read(self.root / row["folder"] / "case.json").get("npc_simulation")
                if prior:
                    compiler.npc_snapshots[cid] = prior["end_snapshot"]
            if row["status"] != "PLANNED":
                continue
            subjects = {}
            try:
                if precompiled is None:
                    subjects = {s["id"]: self.variant(cid, s["id"], state=state) for s in row["plan"]["subjects"]}
            except KeyError:
                record(cid, status="SUBJECT_FAILED", problems=["a subject has no variant"])
                continue
            folder = self.root / "cases" / cid / f"r{row['round']:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            try:
                case, report = (
                    precompiled
                    if precompiled is not None
                    else compiler.compile_case(row["plan"], subjects, follow=bool(row["slot"].get("follow")))
                )
                if case is not None:
                    case["split"] = self.config.get("split", "train")
                    if self.input_rules["motion_exclusion"]:
                        case["motion_exclusion"] = True
                    if self.input_rules["subject_observation"] is not None:
                        from ...proxy.shot_context import observation_policy

                        case["subject_observation"] = observation_policy(self.input_rules["subject_observation"])
            except ValueError as error:
                case, report = None, {"issues": [f"compile: {error}"], "notes": [], "checks": []}
            has_camera = case is not None and bool(case.get("camera"))
            if not has_camera and not report["issues"]:
                report["issues"].append("Compilation produced no camera")
            if has_camera:
                from .sampling import objective_checks

                report["issues"].extend(objective_checks(row["slot"], row["plan"], case["camera"]))
                from ...proxy.render import typed_event_checks

                report["issues"].extend(typed_event_checks(case, last_time_s=self.duration))
            camera_policy = self.config.get("camera_exploration")
            if has_camera and camera_policy and case["kind"] == "camera_exploration":
                from ...proxy.camera_metrics import measure

                metrics = measure(case, frames=self.config["proxy"]["frames"], fps=self.config["proxy"]["fps"])
                report["camera_metrics"] = metrics
                assigned = row["slot"].get("objective", {}).get("context", {}).get("assigned_camera_time_shares")
                if assigned and any(
                    abs(metrics["shares"][k] - v) > camera_policy["tolerance"] for k, v in assigned.items()
                ):
                    report["issues"].append(
                        "Exploration frame-time shares miss the assigned policy: requested="
                        + str(assigned)
                        + " measured="
                        + str(metrics["shares"])
                    )
                if row["slot"].get("speed_profile") == "brisk" and (
                    metrics["shares"]["fast"] < camera_policy["brisk_fraction"]
                    or metrics["longest_fast_s"] < camera_policy["sustained_fast_seconds"]
                ):
                    report["issues"].append(
                        "Assigned brisk exploration lacks sustained measured fast camera time; preserve actor speed and safe visibility"
                    )
            if row["slot"].get("speed_profile") == "brisk" and not camera_policy and not report["issues"]:
                from .sampling import brisk_enough

                if not brisk_enough(report.get("camera_speed", []), self.duration):
                    report["issues"].append(
                        "Assigned brisk camera needs at least 65% measured fast time. Increase camera translation."
                    )
            if has_camera:
                from .diversity import check_shot

                event_targets = {
                    target
                    for event in case.get("scene_event_records", [])
                    if event["type"] in ("source_release", "supported_hops", "native_action")
                    for target in (event["id"], (event.get("inspection") or {}).get("tracking_entity"))
                    if target
                }
                report["issues"].extend(
                    check_shot(
                        row["plan"],
                        case["camera"],
                        native_targets=[
                            k
                            for k, v in case.get("scene_subjects", {}).items()
                            if v.get("motion_source") == "persistent_npc"
                        ],
                        event_targets=event_targets,
                    )
                )
            if has_camera and self.config.get("person_framing_policy"):
                from .framing import compiled as check_framing

                report["person_framing"], issues = check_framing(
                    case,
                    row["plan"],
                    size=self.config["proxy"].get("size", [768, 416]),
                    world=self.scene.world,
                    duration=self.duration,
                )
                report["issues"].extend(issues)
            previous = (row["plan"].get("npc_start") or {}).get("previous_case")
            if has_camera and previous:
                prior = self.store.snapshot()["cases"].get(previous) or {}
                path = self.root / prior.get("folder", "") / "case.json"
                if prior.get("status") not in ("READY", "COMPILED") or not path.is_file():
                    report["issues"].append("NPC continuation predecessor must have a valid compiled case")
                else:
                    camera = read(path)["camera"]
                    current = case["camera"]
                    import numpy as np

                    if any(
                        np.linalg.norm(np.asarray(current[k][0][1]) - camera[k][-1][1]) > 0.002
                        for k in ("eye", "target")
                    ):
                        report["issues"].append("Continuous shot camera must begin at the predecessor endpoint")
            write(folder / "compile.json", report)
            if report["issues"]:
                compiler.npc_snapshots.pop(cid, None)
            elif case is not None and case.get("npc_simulation"):
                compiler.npc_snapshots[cid] = case["npc_simulation"]["end_snapshot"]
            if case is not None:
                revision = state.get("active_scene")
                if revision:
                    case["scene_revision"] = revision
                write(folder / "case.json", case)
            record(
                cid,
                status="COMPILED" if not report["issues"] else "COMPILE_REJECTED",
                problems=report["issues"],
                folder=str(folder.relative_to(self.root)),
                camera_speed=report.get("camera_speed"),
            )
            done += 1
            if on_compiled is not None and not report["issues"]:
                on_compiled(cid)
        return done

    def _render(self, render_job) -> int:
        """Every COMPILED case, in parallel worker processes, with one shared page export."""
        from .page import write_page

        state = self.store.snapshot()
        todo = [cid for cid, row in sorted(state["cases"].items()) if row["status"] == "COMPILED"]
        if todo:
            export = self._page_export()
            gt = self.first_frame()
            gt = str(gt) if gt else None
            jobs = [
                (
                    str(self.root),
                    cid,
                    state["cases"][cid]["folder"],
                    str(export) if export else None,
                    self.config["check_every"],
                    gt,
                )
                for cid in todo
            ]
            from .resources import render_capacity

            policy = render_capacity(self.config["render_workers"], len(jobs))
            self._execution_record("render", policy)
            workers = policy["workers"]
            if workers > 1:
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor, as_completed

                from .resources import compilation_environment

                with (
                    compilation_environment(),
                    ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool,
                ):
                    futures = {pool.submit(render_job, job): job[1] for job in jobs}
                    for future in as_completed(futures):
                        cid = futures[future]
                        try:
                            result = future.result()
                        except Exception as error:
                            result = ([], f"render worker: {type(error).__name__}: {error}"[:1500])
                        self._adopt_render(cid, result, expected_folder=state["cases"][cid]["folder"])
                        write_page(self)
            else:
                for job in jobs:
                    self._adopt_render(job[1], render_job(job), expected_folder=job[2])
        write_page(self)  # what passed is on the page now; repairs only add to it
        self._finish_execution()
        return len(todo)

    def _finish_execution(self):
        pending = any(r["status"] == "CAPABILITY_PENDING" for r in self.store.snapshot()["cases"].values())
        self._set("CAPABILITY_BUILD" if pending else "REPLAN")

    def _execution_record(self, stage, policy):
        from uuid import uuid4

        path = self.root / f"{stage}-executions" / f"{uuid4().hex}.json"
        write_new(path, seal({"schema": f"worldharness-{stage}-execution-v1", "created_at": now(), **policy}))
        with self.store.transaction() as st:
            st.setdefault(f"{stage}_executions", []).append(artifact(path, self.root))

    def _adopt_render(self, cid, result, *, expected_folder=None):
        self._adopt_renders([(cid, result, expected_folder)])

    def _adopt_renders(self, completed):
        """Publish settled results together without reviving stale attempts or duplicate shots."""
        with self.store.transaction() as st:
            for cid, (issues, error), expected in completed:
                row = st["cases"][cid]
                if row["status"] != "COMPILED" or (expected is not None and row["folder"] != expected):
                    continue
                row.update(
                    status="RENDER_FAILED" if error else "CHECK_REJECTED" if issues else "READY",
                    problems=[error] if error else issues,
                )
                folder = self.root / row["folder"]
                for key, path in (("render_receipt", folder / "render/completion.json"),
                                  ("geometry_preflight", folder / "geometry-preflight.json")):
                    if path.is_file():
                        row[key] = artifact(path, self.root)

    def _page_export(self) -> Path | None:
        """The scene module's page export, once per batch (None for a scene without a page)."""
        if not (self.config["proxy"].get("threejs") or {}).get("world"):
            return None
        from ...proxy.render import backend_of

        if backend_of({}, self.config["proxy"]) != "threejs":
            return None
        revision = self.store.snapshot().get("active_scene")
        suffix = "-" + revision["sha256"][:16] if revision else ""
        path = self.root / ("page-world" + suffix + ".json")
        if path.is_file():
            return path
        from ...proxy.render import _PageRenderer, page_proxy

        proxy = page_proxy(self.config["proxy"], self.scene.root)
        gt = self.scene.world["source_camera"]
        probe = {"camera": {"eye": [[0, gt["eye"]], [1, gt["eye"]]], "target": [[0, gt["target"]], [1, gt["target"]]]}}
        renderer = _PageRenderer(
            self.scene.world, probe, self.root / ("page-export" + suffix), {**proxy, "reuse_browser": False}
        )
        try:
            write(path, renderer.page.export(source_world=self.scene.world))
        finally:
            renderer.close()
        shutil.rmtree(self.root / ("page-export" + suffix), ignore_errors=True)
        return path
