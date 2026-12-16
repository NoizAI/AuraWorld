"""Explicit, immutable execution revisions for a stopped pilot's existing runs."""
from copy import deepcopy
import os
import socket
import uuid

from ...core import artifact, digest, file_lock, now, read, require, seal, verify, write
from ...core.provenance import freeze_source, source_entries
from ...controller import Controller, create as create_controller, ACTIVE
from ...controller.lanes import build_all
from ...controller.serve import serving_alone
from ..video import Run


def load(session):
    binding = session.store.snapshot()["execution"]
    path = verify(binding)
    record = _validate(session, path)
    require(record["controller"] == session.store.snapshot()["controller"], "Active execution/controller mismatch")
    return record


def _validate(session, path):
    record = read(path)
    require(record["schema"] == "worldharness-pilot-execution-v1", "Unknown pilot execution")
    require(record["session"] == session.config["sha256"], "Execution belongs to another session")
    require(record["sha256"] == seal({k: v for k, v in record.items() if k != "sha256"})["sha256"],
            "Execution record changed")
    controller = Controller(verify(record["controller"]).parent)
    if "run_ids" in record:
        _check_members(controller, _select_members(session, record["run_ids"]))
    for binding in record["engine"].values():
        verify(binding, path.parent)
    return record


def _select_members(session, run_ids):
    require(isinstance(run_ids, (list, tuple)) and run_ids
            and all(isinstance(r, str) for r in run_ids), "run_ids must be a nonempty list of run IDs")
    require(len(run_ids) == len(set(run_ids)), "Duplicate run_ids")
    rows = session.store.snapshot()["runs"]
    require(set(rows) == {str(i) for i in range(len(session.config["handoffs"]))},
            "Prepare all session runs before selecting execution members")
    known = {}
    for index, row in rows.items():
        path = verify(row["config"])
        run = Run(row["path"])
        require(path == run.root / "run.json" and run.config["id"] == f"{session.config['id']}-p{int(index):03d}",
                "Session run binding mismatch")
        known[run.config["id"]] = {"run": run.config["id"], "root": str(run.root),
            "run_sha256": run.config["sha256"], "cases": [row["case_id"]]}
    require(set(run_ids) <= set(known), "Unknown session run_ids")
    return [known[r] for r in sorted(run_ids)]


def _check_members(controller, members):
    actual = [{k: m[k] for k in ("run", "root", "run_sha256", "cases")}
              for m in controller.config["members"]]
    require(sorted(actual, key=lambda m: m["run"]) == members, "Execution controller member scope mismatch")


def _selected_holds(session, old, run_ids):
    # A restored member retains its latest holds, even if the current scope omitted it.
    remaining, holds = set(run_ids), {}
    history = session.store.snapshot().get("execution_history", [])
    controllers = [old.root / "controller.json"]
    controllers.extend(verify(row["from"]) for row in reversed(history))
    for path in controllers:
        controller = Controller(path.parent)
        selected = remaining & {m["run"] for m in controller.config["members"]}
        if selected:
            holds.update({k: v for k, v in controller.store.snapshot().get("holds", {}).items()
                          if k.split("/", 1)[0] in selected})
            remaining -= selected
        if not remaining:
            break
    return holds


def _alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _quiescent(controller, run_roots=None):
    state = controller.store.snapshot()
    require(state["status"] in ("STOPPED", "IDLE", "CREATED", "STOPPED_WITH_ACTIVE_JOBS"),
            "Stop the current controller before a resource handoff")
    require(not state.get("serving"), "Current controller still has a driver")
    require(not any(j["status"] in ACTIVE for j in state["tasks"].values()),
            "Reconcile and settle active tasks before a resource handoff")
    for worker in state.get("workers", {}).values():
        if worker.get("stopped_at"):
            continue
        require(worker.get("host") == socket.gethostname() and not _alive(worker.get("pid")),
                "A previous worker may still be running; resource handoff refused")
    for root in run_roots if run_roots is not None else [m["root"] for m in controller.config["members"]]:
        state = Run(root).store.snapshot()
        for book in ("calls", "agent_calls"):
            require(not any(c["status"] in ("INTENT", "RUNNING", "UNCERTAIN") for c in state.get(book, {}).values()),
                    "Reconcile outstanding calls before changing execution resources")


def execution_lanes(configs):
    """Validate explicit local allocations before freezing an execution revision."""
    require(configs and all(c.get("kind") == "local" for c in configs), "Specify explicit local lanes")
    lanes = build_all(configs)
    devices = [slot.device for lane in lanes for slot in lane.slots()]
    require(all(s.startswith("gpu:") and s[4:].isdigit() for s in devices),
            "Local execution needs explicitly authorized GPU slots")
    require(len(devices) == len(set(devices)), "Duplicate local GPU slots across lanes")
    return [dict(c) for c in configs]


def publish(session, execution_id, *, lanes, actor, evidence, resources=None, agents=None, video_runtime=None,
            run_ids=None):
    from ...core import identifier
    from .session import agent_settings
    identifier(execution_id)
    require(actor and evidence, "Execution handoff needs an actor and actual authorization")
    if video_runtime is not None:
        require(isinstance(video_runtime, dict) and set(video_runtime) <= {"blocks_to_swap"},
                "VIDEO execution settings only support blocks_to_swap")
        if "blocks_to_swap" in video_runtime:
            value = video_runtime["blocks_to_swap"]
            require(isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 48,
                    "blocks_to_swap must be an integer from 0 through 48")
    lanes = execution_lanes(lanes)
    runtime_env = {k: os.environ[k] for k in ("WORLDHARNESS_PLAYWRIGHT_PATH",
                    "PLAYWRIGHT_BROWSERS_PATH", "WORLDHARNESS_PATH_ROOTS") if os.environ.get(k)}
    root = session.root / "executions" / execution_id
    with file_lock(session.root / ".driver.lock", blocking=False):
        session.verify()
        state = session.store.snapshot()
        base_agents = load(session)["agents"] if state.get("execution") else session.config["agents"]
        effective_agents = agent_settings(base_agents, overrides=agents, fixture=session.config["mode"] == "fixture")
        spec = {"id": execution_id, "lanes": lanes, "resources": resources or {},
                "actor": actor, "evidence": evidence, "agents": effective_agents}
        if video_runtime:
            spec["video_runtime"] = dict(video_runtime)
        require(state.get("controller"), "Prepare the pilot's existing runs before a resource handoff")
        record_path = root / "execution.json"
        existing = _validate(session, record_path) if record_path.exists() else None
        previous = existing["previous_controller"] if existing else state["controller"]
        old = Controller(verify(previous).parent)
        selected = run_ids if run_ids is not None else (
            existing.get("run_ids", [m["run"] for m in old.config["members"]]) if existing else
            [m["run"] for m in old.config["members"]])
        members = _select_members(session, selected)
        # Preserve replay of execution records written before explicit scopes existed.
        if not existing or "run_ids" in existing or run_ids is not None:
            spec["run_ids"] = [m["run"] for m in members]
        if record_path.exists():
            record = existing
            require(record["spec_digest"] == digest(spec), "Execution ID already has another configuration")
            previous = record["previous_controller"]
            if state.get("execution") == artifact(record_path):
                load(session)
                if Controller(verify(previous).parent).store.snapshot()["status"] == "HANDED_OFF":
                    return record_path
        else:
            previous = state["controller"]
        with serving_alone(old):
            _quiescent(old, [r["path"] for r in state["runs"].values()])
            providers = deepcopy(old.config["providers"])
            if video_runtime:
                require(providers.get("video", {}).get("kind") == "h3",
                        "blocks_to_swap requires the H3 provider")
                providers["video"].update(video_runtime)
            root.mkdir(parents=True, exist_ok=True)
            intent_path = root / "intent.json"
            if intent_path.exists():
                intent = read(intent_path)
                require(intent["spec_digest"] == digest(spec) and intent["previous_controller"] == previous,
                        "Interrupted handoff has another configuration")
            else:
                intent = {"spec_digest": digest(spec), "previous_controller": previous, "runtime_env": runtime_env,
                          "source": {str(relative): artifact(p)["sha256"]
                                     for relative, p in source_entries()}}
                write(intent_path, intent)
            if not record_path.exists():
                engine = root / "engine"
                if not engine.exists():
                    staging = root / ("engine-creating-" + uuid.uuid4().hex)
                    actual = {name: binding["sha256"] for name, binding in freeze_source(staging).items()}
                    require(actual == intent["source"], "Source changed during handoff; keep partial revision for inspection")
                    os.rename(staging, engine)
                files = {str(p.relative_to(engine)): artifact(p, root)
                         for p in engine.rglob("*") if p.is_file()}
                require({n: b["sha256"] for n, b in files.items()} == intent["source"], "Incomplete execution source")
                controller_id = "pilot-" + session.config["id"] + "-" + execution_id
                target = session.root / "controllers" / controller_id
                if not (target / "controller.json").exists():
                    settings = {**old.config["resources"],
                                "drain_timeout_seconds": max(float(a.get("timeout_seconds", 600))
                                    for a in effective_agents.values()) + 60, **(resources or {})}
                    staging = create_controller(controller_id,
                        members=[{"run": m["root"], "cases": m["cases"]} for m in members], lanes=lanes,
                        resources=settings, agents=effective_agents, agent_overrides=effective_agents,
                        providers=providers,
                        mode=old.config["mode"], parent=root / "controller-creations" / uuid.uuid4().hex)
                    Controller(staging).store.snapshot()
                    require((staging / "jobs").is_dir(), "Controller initialization is incomplete")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.rename(staging, target)
                new = Controller(target)
                _check_members(new, members)
                with new.store.transaction() as updated:
                    updated["holds"] = _selected_holds(session, old, [m["run"] for m in members])
                    updated["handed_from"] = {"controller": previous, "actor": actor, "evidence": evidence}
                record = seal({"schema": "worldharness-pilot-execution-v1", **spec,
                    "spec_digest": digest(spec), "session": session.config["sha256"], "at": now(),
                    "runtime_env": intent.get("runtime_env", {}),
                    "previous_controller": previous, "controller": artifact(target / "controller.json"),
                    "engine_root": str(engine), "engine": files})
                write(record_path, record)
            with session.store.transaction() as updated:
                require(updated["controller"] in (previous, record["controller"]), "Another execution was adopted")
                if updated.get("execution") != artifact(record_path):
                    updated.setdefault("execution_history", []).append({"from": previous, "to": record["controller"],
                        "execution": artifact(record_path), "actor": actor, "evidence": evidence, "at": now()})
                updated.update(controller=record["controller"], execution=artifact(record_path), stage="IMPORTED",
                               waiting=None, blocked=None)
            with old.store.transaction() as updated:
                updated.update(status="HANDED_OFF", handed_off_to=str(record_path),
                               handoff={"actor": actor, "evidence": evidence, "at": now()})
        # Inputs were fully verified before publication. Check the new runtime while
        # still holding the driver lock; run preparation revalidates all input assets.
        session._verify_runtime()
    session.report()
    return record_path
