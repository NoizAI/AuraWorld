"""A bounded production pilot, owning its inputs, controller and execution source."""
from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys
import uuid

from ...core import (Store, artifact, digest, file_lock, identifier, initial_state,
                     now, read, require, seal, verify, write)
from ...core.paths import data_root, secrets_root
from ...core.provenance import SOURCE_DIR, freeze_source
from ..video import Run
from ..video.imported import create_run
from ...controller import Controller, create as create_controller
from ..handoff import capture

SCHEMA = "worldharness-pilot-session-v1"


def _absolute_credentials(settings):
    settings = deepcopy(settings)
    for credential in settings.get("credentials", {}).values():
        if isinstance(credential, dict) and credential.get("key_file"):
            p = Path(credential["key_file"])
            credential["key_file"] = str(p if p.is_absolute() else secrets_root() / p)
    return settings


def agent_settings(config, *, overrides=None, fixture=False):
    """Use configured role backends; overrides are explicit per-session configuration."""
    result = deepcopy(config)
    for role in ("reviewer", "proposer"):
        require(role in result, "Reviewer and proposer configuration required")
        result[role] = _absolute_credentials({**result[role], **(overrides or {}).get(role, {})})
        settings = result[role]
        require(settings.get("transport") == ("fixture" if fixture else "codex"),
                "Pilot agents require Codex CLI in production or fixture in rehearsal")
        if not fixture:
            require(settings.get("sandbox", {}).get("kind") == "bubblewrap",
                    "Production agents require whole-process confinement")
        if role == "reviewer" and not fixture:
            runtime_roots = [sys.prefix, str(Path(sys.executable).resolve().parent.parent)]
            settings["sandbox"] = {**settings["sandbox"], "write_subdirs": ["work"],
                "read_roots": list(dict.fromkeys([*settings["sandbox"].get("read_roots", []), *runtime_roots]))}
    return {role: result[role] for role in ("reviewer", "proposer")}


def create(session_id, *, selections, providers, agents, actor, evidence, slots=(),
           profile=None, mode="production", round_config=None, resources=None, worker_launch=(), runtime_env=None,
           lanes=None):
    """Freeze selected READY proxies. This operation calls neither models nor GPUs."""
    identifier(session_id)
    require(mode in ("production", "fixture"), "Unsupported pilot mode")
    require(actor and str(evidence).strip(), "Selected proxies need the user's actual approval")
    require(selections and all(s.get("cases") for s in selections), "Select explicit case IDs")
    agents = agent_settings(agents, fixture=mode == "fixture")
    providers = deepcopy(providers)
    for section in ("image",):
        settings = providers.get(section) or {}
        if settings.get("key_file") and not Path(settings["key_file"]).is_absolute():
            settings["key_file"] = str(secrets_root() / settings["key_file"])
    require(mode == "fixture" or providers.get("video", {}).get("kind") == "h3",
            "Real production needs an H3 provider")
    devices = list(slots)
    allowed_env = {"WORLDHARNESS_PLAYWRIGHT_PATH", "PLAYWRIGHT_BROWSERS_PATH", "WORLDHARNESS_PATH_ROOTS"}
    require(not set(runtime_env or {}) - allowed_env, "Only declared runtime dependency paths may be frozen")
    runtime_env = {k: os.environ[k] for k in allowed_env if os.environ.get(k)} | (runtime_env or {})
    # A source snapshot changes repo_root(); bind an installed repo-local browser runtime
    # before copying the engine so the worker never searches inside engine/data/.
    if "WORLDHARNESS_PLAYWRIGHT_PATH" not in runtime_env:
        from ...proxy.threejs import _root as browser_root
        installed = browser_root()
        if installed.is_dir():
            runtime_env["WORLDHARNESS_PLAYWRIGHT_PATH"] = str(installed.resolve())
    require(isinstance(worker_launch, (list, tuple)) and all(isinstance(a, str) for a in worker_launch),
            "Worker launch prefix must be an argv list")
    require(len(devices) == len(set(devices)), "Duplicate slots")
    require(mode == "fixture" or all(s.startswith("gpu:") and s[4:].isdigit() for s in devices),
            "Specify GPU slots explicitly")
    if lanes is not None:
        from .execution import execution_lanes
        require(not devices and not worker_launch, "Use either explicit slots or local lanes")
        lanes = execution_lanes(lanes)
    root = data_root() / "sessions" / session_id
    spec = {"id": session_id, "selections": [{"workflow": str(Path(s["workflow"]).resolve()),
             "cases": list(s["cases"])} for s in selections], "providers": providers,
            "agents": agents, "actor": actor, "evidence": evidence, "slots": devices,
            "profile": profile, "mode": mode, "round_config": round_config or {},
            "resources": resources or {}, "worker_launch": list(worker_launch), "runtime_env": runtime_env}
    if lanes is not None:
        spec["lanes"] = lanes
    root.mkdir(parents=True, exist_ok=True)
    with file_lock(root / ".create.lock"):
        if (root / "session.json").exists():
            session = PilotSession(root)
            require(session.config["spec_digest"] == digest(spec), "Session ID already used by another configuration")
            return root
        intent = root / "creation.json"
        if intent.exists():
            require(read(intent) == spec, "Interrupted creation has another configuration")
        else:
            write(intent, spec)
        captures, seen = [], set()
        for selection in spec["selections"]:
            source = Path(selection["workflow"])
            store = Store(source, config="batch.json")
            state = store.snapshot()
            for case_id in selection["cases"]:
                identifier(case_id)
                key = (str(source), case_id)
                require(key not in seen, "Duplicate selected case")
                seen.add(key)
                require(case_id in state["cases"], "Unknown selected case")
                target = root / "inputs" / f"{len(captures):04d}"
                path = capture(source, state["cases"][case_id], case_id, target, actor=actor, evidence=evidence)
                require(mode == "fixture" or not read(path)["fixture"], "Fixture proxies cannot enter real production")
                captures.append(artifact(path, root))
        engine = freeze_source(root / "engine", relative_to=root)
        config = seal({"schema": SCHEMA, **spec, "spec_digest": digest(spec), "created_at": now(),
                       "handoffs": captures, "engine": engine, "data_root": str(data_root()),
                       "training_enabled": False, "bulk_enabled": False,
                       "launcher_files": [artifact(p) for p in worker_launch if Path(p).is_absolute() and Path(p).is_file()]})
        # State first, sealed configuration last: an interrupted create has no usable session.
        state = initial_state()
        state.update(stage="IMPORTED", waiting=None, blocked=None, runs={}, controller=None)
        write(root / "state.json", state)
        write(root / "session.json", config)
    return root


class PilotSession:
    def __init__(self, path):
        p = Path(path)
        self.root = p.resolve() if p.is_absolute() else data_root() / "sessions" / path
        self.store = Store(self.root, config="session.json")
        self.config = self.store.config
        require(self.config["schema"] == SCHEMA, "Unknown pilot session")

    def verify(self):
        from ..video.imported import validate
        for binding in self.config["handoffs"]:
            p = verify(binding, self.root)
            validate(read(p), p.parent)
        self._verify_runtime()

    def _verify_runtime(self):
        """Check executable inputs without scanning the proxy assets again."""
        for binding in self.config["engine"].values():
            verify(binding, self.root)
        for binding in self.config.get("launcher_files", []):
            verify(binding)
        execution = self.store.snapshot().get("execution")
        if execution:
            from .execution import load
            load(self)

    def _prepare(self):
        self._verify_runtime()
        if self.config["mode"] != "fixture":
            from .preflight import check
            check(self)
        for index, binding in enumerate(self.config["handoffs"]):
            # create_run validates every handoff asset, including for an existing run.
            # Finish all imports before returning a controller that can start GPU work.
            path = verify(binding, self.root)
            manifest = read(path)
            from ...scene import load
            scene = load(path.parent / "scene", with_module=False)
            profile = self.config["profile"] or next(iter(scene.review["profiles"]))
            run = create_run(f"{self.config['id']}-p{index:03d}", path, providers=self.config["providers"],
                agents=self.config["agents"], profile=profile, mode=self.config["mode"],
                round_config=self.config["round_config"])
            with self.store.transaction() as state:
                state["runs"][str(index)] = {"path": str(run.root), "case_id": manifest["case_id"],
                                             "config": artifact(run.root / "run.json")}
        active = self.store.snapshot().get("execution")
        if active:
            from .execution import load
            execution = load(self)
            with self.store.transaction() as state:
                state.update(stage="PRODUCING", waiting=None, blocked=None)
            return Controller(verify(execution["controller"]).parent)
        devices = self.store.snapshot().get("authorized_slots", self.config["slots"])
        if self.config["mode"] != "fixture" and not devices and not self.config.get("lanes"):
            with self.store.transaction() as state:
                state.update(stage="WAITING_RESOURCES", waiting="Authorize explicit GPU slots with aw pilot authorize")
            return None
        controller_id = "pilot-" + self.config["id"]
        controller_path = self.root / "controllers" / controller_id
        if not (controller_path / "controller.json").exists():
            lanes = self.config.get("lanes") or [{"name": "pilot", "kind": "inline" if self.config["mode"] == "fixture" else "local",
                      "slots": devices or ["cpu:0"], "launch": self.config["worker_launch"]}]
            members = [{"run": r["path"], "cases": [r["case_id"]]}
                       for r in self.store.snapshot()["runs"].values()]
            staging = create_controller(controller_id, members=members, lanes=lanes,
                parent=self.root / "controller-creations" / uuid.uuid4().hex,
                resources={"poll_seconds": .1, "review_workers": 2, "proposal_workers": 1,
                           "drain_timeout_seconds": max(float(a.get("timeout_seconds", 600))
                                                        for a in self.config["agents"].values()) + 60,
                           **self.config["resources"]},
                agents=self.config["agents"], providers=self.config["providers"], mode=self.config["mode"])
            Controller(staging).store.snapshot()
            require((staging / "jobs").is_dir(), "Controller initialization is incomplete")
            controller_path.parent.mkdir(parents=True, exist_ok=True)
            os.rename(staging, controller_path)
            directory = os.open(controller_path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        with self.store.transaction() as state:
            state.update(controller=artifact(controller_path / "controller.json"),
                         stage="PRODUCING", waiting=None, blocked=None)
        return Controller(controller_path)

    def authorize(self, *, slots, actor, evidence):
        require(not self.config.get("lanes"), "GPU assignments are frozen in the lane configuration")
        require(actor and evidence and slots, "GPU authorization needs explicit slots, actor and evidence")
        require(len(slots) == len(set(slots)) and all(s.startswith("gpu:") and s[4:].isdigit() for s in slots),
                "Invalid explicit GPU slots")
        with file_lock(self.root / ".driver.lock", blocking=False):
            require(not list((self.root / "controllers").glob("*/controller.json")),
                    "Controller slots are frozen; do not replace active workers")
            with self.store.transaction() as state:
                state.update(authorized_slots=list(slots),
                             gpu_authorization={"actor": actor, "evidence": evidence, "at": now()})
                Store.event(state, "GPU_AUTHORIZED", slots=list(slots), actor=actor, evidence=evidence)

    def advance(self, *, max_seconds=None):
        """Persistent controller owns paid-call scheduling, locks, recovery and bounded repair."""
        from ...controller.serve import serve
        with file_lock(self.root / ".driver.lock", blocking=False):
            try:
                controller = self._prepare()
                if controller:
                    import threading
                    stop = threading.Event()
                    def reports():
                        while not stop.wait(3):
                            try:
                                self.report()
                            except (OSError, ValueError):
                                # Reporting cannot change a production verdict or stop its worker.
                                pass
                    reporter = threading.Thread(target=reports, daemon=True)
                    reporter.start()
                    try:
                        from ..video import is_final
                        rows = [Run(r["path"]).store.snapshot()["cases"][r["case_id"]]
                                for r in self.store.snapshot()["runs"].values()]
                        if not rows or not all(is_final(row) for row in rows):
                            serve(controller, idle_exit=.3, max_seconds=max_seconds)
                        self.refresh()
                    finally:
                        stop.set()
                        # Finish the in-flight report before publishing the final state.
                        reporter.join()
            except Exception as error:
                with self.store.transaction() as state:
                    state.update(stage="BLOCKED", blocked=str(error), waiting="Fix the recorded technical block and resume")
                raise
            finally:
                self.report()
        return self.status()

    def refresh(self):
        rows = [Run(row["path"]).store.snapshot()["cases"][row["case_id"]]
                for row in self.store.snapshot()["runs"].values()]
        states = [row["status"] for row in rows]
        from ..video import is_final, waiting_for
        if states and all(s == "PASS" for s in states):
            stage, reason = "PILOT_REVIEW", "Inspect the pilot videos and refine scene-specific review requirements"
        elif any(row["status"] != "PASS" and (is_final(row) or waiting_for(row) == "user"
                                              or row["status"] == "UNCERTAIN") for row in rows):
            stage, reason = "BLOCKED", "Some pilot cases reached a quality cap or a terminal technical stop"
        else:
            stage, reason = "PAUSED", "Resume the same session; inspect controller holds and outstanding calls"
        with self.store.transaction() as state:
            state.update(stage=stage, waiting=reason)

    def run(self, *, max_seconds=None):
        """Run using this session's source snapshot, independent of concurrent source edits."""
        # The child rechecks runtime under the driver lock and validates assets at import.
        self._verify_runtime()
        env = dict(os.environ)
        env.update(self.config.get("runtime_env", {}))
        engine = self.root / "engine"
        if self.store.snapshot().get("execution"):
            from .execution import load
            execution = load(self)
            engine = Path(execution["engine_root"])
            env.update(execution.get("runtime_env", {}))
        env.update(PYTHONPATH=str(engine), WORLDHARNESS_DATA=self.config["data_root"],
                   WORLDHARNESS_PROMPTS=str(engine / SOURCE_DIR / "assets" / "prompts"))
        argv = [sys.executable, "-m", "aura.workflows.pilot.worker", str(self.root)]
        if max_seconds is not None:
            argv += ["--max-seconds", str(max_seconds)]
        result = subprocess.run(argv, env=env, cwd=self.root)
        require(result.returncode == 0, "Pilot worker failed; preserve records and resume this session")
        return self.status()

    def status(self):
        state = self.store.snapshot()
        return {"session": self.config["id"], "stage": state["stage"], "waiting": state.get("waiting"),
                "training_enabled": False, "bulk_enabled": False,
                "blocked": state.get("blocked"),
                "execution": state.get("execution"),
                "runs": {key: {**row, "status": Run(row["path"]).status()}
                         for key, row in state["runs"].items()}, "report": str(self.root / "report.html")}

    def report(self):
        from .report import render
        from ...reporting.pilot_trace import render as render_trace
        render(self)
        return render_trace(self)

    def handoff(self, execution_id, *, lanes, actor, evidence, resources=None, agents=None, video_runtime=None,
                run_ids=None):
        from .execution import publish
        return publish(self, execution_id, lanes=lanes, actor=actor, evidence=evidence, resources=resources,
                       agents=agents, video_runtime=video_runtime, run_ids=run_ids)
