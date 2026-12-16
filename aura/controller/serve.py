"""Plan and dispatch jobs until a stop request, deadline or idle exit.

Controllers reserve GPU slots across the project. Resident GPU workers
handle generation, while separate thread pools handle CPU tasks, image
requests, proposals and reviews. No global lock spans a model call.

Shutdown stops new claims and gives active jobs time to drain. Unresolved
calls remain on hold until the run can settle them from evidence.
"""
from __future__ import annotations

import fcntl
import os
import socket
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from ..core import HarnessError, file_lock, now, read, require, write
from ..core import tasks as T
from . import ACTIVE, Controller, project_lock
from .lease import renewing


# ------------------------------------------------------------- project lock

def _slot_claims_path():
    return project_lock().with_suffix(".json")


@contextmanager
def hold_slots(controller: Controller):
    """Register this controller's slots project-wide; refuse slots another serving controller holds."""
    # Different lane names can refer to the same host GPU.
    slots = [f"{socket.gethostname()}/{s.device}" if lane.kind == "local" and s.device.startswith("gpu:")
             else s.id for lane in controller.lanes for s in lane.slots()]
    require(len(slots) == len(set(slots)), "A local GPU cannot be assigned to multiple lanes")
    path = _slot_claims_path()
    with file_lock(project_lock()):
        claims = read(path) if path.exists() else {}
        for other, row in list(claims.items()):
            if row.get("host") == socket.gethostname() and not _alive(row.get("pid")):
                continue                    # a dead holder on this host no longer holds anything
            require(other != controller.config["id"], f"Controller {other} already holds slots")
            overlap = sorted(set(row["slots"]) & set(slots))
            require(not overlap, f"Slots {overlap} are held by controller {other} (pid {row.get('pid')})")
        claims[controller.config["id"]] = {"slots": slots, "pid": os.getpid(), "host": socket.gethostname(),
                                           "at": now()}
        write(path, claims)
    try:
        yield
    finally:
        with file_lock(project_lock()):
            claims = read(path) if path.exists() else {}
            if claims.get(controller.config["id"], {}).get("pid") == os.getpid():
                claims.pop(controller.config["id"])
                write(path, claims)


def _alive(pid):
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


# ----------------------------------------------------------------- pools

def _pool_thread(controller: Controller, pool: str, name: str, stop: threading.Event):
    """Serve jobs with renewable leases and back off between idle polls to reduce lock contention."""
    idle = 0
    while not stop.is_set() and not controller.stopping():
        try:
            job = controller.claim(pool, name)
        except Exception:  # noqa: BLE001 - a transient read error; try again next poll
            time.sleep(controller.limits["poll_seconds"])
            continue
        if job is None:
            idle = min(idle * 2, controller.limits["poll_seconds"] * 8) if idle else controller.limits["poll_seconds"]
            time.sleep(idle)
            continue
        idle = 0
        try:
            _run_pool_job(controller, job)
        except Exception:  # noqa: BLE001 - the thread must outlive any one job's bookkeeping
            # A stale token cannot override a decision. Unfinished jobs are recovered when their leases expire.
            continue

    from ..proxy.render import close_page_cache
    close_page_cache()


def _run_pool_job(controller: Controller, job):
    """Execute one claimed pool job while renewing its lease, and record how it ended."""
    try:
        with renewing(controller, job):
            result = controller.execute(job)
    except Exception as error:  # noqa: BLE001 - one case's failure is a hold, not a crash
        controller.finish(job, "FAILED", error=f"{type(error).__name__}: {error}"[:500])
        return
    if job["payload"]["action"] in ("review", "review-retry") and result.get("status") != "SUBMITTED":
        # Attach the technical failure so the run can apply its retry budget.
        controller.finish(job, "FAILED", error=f"review {result.get('status')}", returned=result)
        return
    # Image review failures count against the image retry budget even when this job completes.
    controller.finish(job, "SUCCEEDED", returned=result)


class _GpuRunner:
    """Starts one resident worker per slot through its lane, and knows whether they still run."""

    def __init__(self, controller: Controller, stop: threading.Event):
        self.controller, self.stop = controller, stop
        self.threads, self.processes = [], {}
        self.exit_codes = {}          # slot id -> exit code of a process this controller started
        self._lanes = {}              # slot id -> (lane, slot), so a dead worker's slot can be started again

    def start(self):
        from .worker import serve_worker
        for lane in self.controller.lanes:
            for slot in lane.slots():
                self._lanes[slot.id] = (lane, slot)
                worker_id = f"{slot.id}#{os.getpid()}"
                if not lane.starts_processes:
                    thread = threading.Thread(target=self._guard, args=(serve_worker, worker_id, slot), daemon=True)
                    thread.start()
                    self.threads.append(thread)
                    continue
                log = self.controller.root / "workers" / f"{slot.id.replace('/', '_')}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("ab") as stream:
                    process = subprocess.Popen(lane.worker_command(slot, self.controller.root, worker_id),
                                               env=lane.worker_env(slot), stdout=stream, stderr=subprocess.STDOUT)
                self.processes[slot.id] = process
                with self.controller.store.transaction() as state:
                    state.setdefault("launches", []).append({"slot": slot.id, "pid": process.pid, "at": now(),
                                                             "argv": lane.worker_command(slot, self.controller.root,
                                                                                         worker_id)})

    def respawn_dead(self, *, ready_only=False):
        """Replace dead workers owned by this runner without replaying their calls.

        In the serve loop, reserve work for idle processes first. A replacement is
        useful only if a claimable GPU job would otherwise wait indefinitely.
        """
        if self.stop.is_set() or self.controller.stopping():
            return []
        if ready_only:
            state = self.controller.store.snapshot()
            ready = [j for j in state["tasks"].values()
                     if j["status"] == "READY" and j["payload"]["pool"] == "gpu"]
            busy = {j["payload"].get("slot") for j in state["tasks"].values()
                    if j["status"] in ACTIVE}
            for slot_id, process in self.processes.items():
                if process.poll() is not None or slot_id in busy or slot_id not in self._lanes:
                    continue
                _, slot = self._lanes[slot_id]
                candidates = self.controller._gpu_order(ready, slot, state)
                if candidates:
                    ready = [j for j in ready if j["id"] != candidates[0]["id"]]
        restarted = []
        for slot_id, process in list(self.processes.items()):
            if process.poll() is None:
                continue
            lane, slot = self._lanes.get(slot_id) or (None, None)
            if lane is None or not lane.starts_processes:
                continue
            if ready_only:
                candidates = self.controller._gpu_order(ready, slot, state) if slot_id not in busy else []
                if not candidates:
                    continue
                ready = [j for j in ready if j["id"] != candidates[0]["id"]]
            worker_id = f"{slot.id}#{os.getpid()}"
            log = self.controller.root / "workers" / f"{slot.id.replace('/', '_')}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("ab") as stream:
                fresh = subprocess.Popen(lane.worker_command(slot, self.controller.root, worker_id),
                                         env=lane.worker_env(slot), stdout=stream, stderr=subprocess.STDOUT)
            self.processes[slot_id] = fresh
            with self.controller.store.transaction() as state:
                state.setdefault("launches", []).append({"slot": slot.id, "pid": fresh.pid, "at": now(),
                                                         "argv": lane.worker_command(slot, self.controller.root,
                                                                                     worker_id),
                                                         "respawned_after": process.pid})
            restarted.append(slot_id)
        return restarted

    def _guard(self, serve_worker, worker_id, slot):
        try:
            serve_worker(self.controller, worker_id, slot, stop=self.stop)
        except BaseException:  # noqa: BLE001 - the job is already recorded as failed / held
            return

    def reap(self):
        """Collect exit codes only from processes started by this controller."""
        for slot_id, process in list(self.processes.items()):
            code = process.poll()
            if code is not None:
                self.exit_codes[slot_id] = code
            else:
                # A replacement owns this slot now; its predecessor's exit is no
                # evidence about the new process or any call it is carrying.
                self.exit_codes.pop(slot_id, None)
        return dict(self.exit_codes)

    def terminate(self, slot_id, *, grace):
        """Terminate a worker owned by this runner, escalating to SIGKILL after the grace period."""
        process = self.processes.get(slot_id)
        if process is None or process.poll() is not None:
            return None if process is None else self.exit_codes.get(slot_id)
        process.terminate()
        deadline = time.time() + grace
        while time.time() < deadline and process.poll() is None:
            time.sleep(min(0.05, grace / 10 or 0.05))
        if process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=max(grace, 5))
            except subprocess.TimeoutExpired:      # nothing more we can do; the settle stays UNCERTAIN
                return None
        code = process.poll()
        self.exit_codes[slot_id] = code
        return code

    def alive(self):
        return (any(t.is_alive() for t in self.threads)
                or any(p.poll() is None for p in self.processes.values()))


# --------------------------------------------------- supervision

# The cap scales with the requested frame count and applies only when lease renewals lapse.
DEFAULT_GENERATION_WALL_CLOCK = {"seconds_per_frame": 6.0, "min_seconds": 1800.0,
                                 "heartbeat_multiple": 3.0, "terminate_grace_seconds": 30.0}


def generation_wall_clock(controller) -> dict:
    return {**DEFAULT_GENERATION_WALL_CLOCK,
            **(controller.limits.get("generation_wall_clock") or {})}


def generation_cap(controller, run, case_id, job) -> float:
    """Compute the cap from the active request, falling back to the frozen proxy frame count."""
    rule = generation_wall_clock(controller)
    frames = None
    try:
        for call in run.store.snapshot().get("calls", {}).values():
            if call.get("case_id") != case_id or call["status"] not in ("INTENT", "RUNNING"):
                continue
            request = Path(call["folder"]) / "request.json"
            if request.is_file():
                frames = read(request).get("frames")
                break
    except Exception:              # noqa: BLE001 - never let a read error stop supervision
        frames = None
    frames = frames or run.config["proxy"]["frames"]
    return max(float(rule["min_seconds"]), float(frames or 0) * float(rule["seconds_per_frame"]))


def _carry_settled_verdicts(controller: Controller):
    """Propagate settled outcomes at startup, including cases with no worker left to dispatch."""
    for member in controller.config["members"]:
        try:
            controller.run(member["run"]).settle_calls()
        except HarnessError as error:              # a member that cannot be read never stops the serve
            print(f"[{controller.config['id']}] cannot settle {member['run']}: {error}")


def supervise_workers(controller: Controller, gpus: "_GpuRunner"):
    """Use worker exit codes to settle calls.

    Terminate an owned worker only when its lease is near expiry or expired
    and the job has exceeded its wall-clock cap.
    """
    exits = gpus.reap()
    state = controller.store.snapshot()
    settled, terminated, reported = [], [], []
    running = [j for j in state["tasks"].values()
               if j["status"] in ACTIVE and j["payload"]["pool"] == "gpu"]
    for job in sorted(running, key=lambda j: j["id"]):
        slot_id, case_id = job["payload"].get("slot"), job["payload"]["case_id"]
        run = controller.run(job["payload"]["run"])
        exit_code = exits.get(slot_id)
        if exit_code is None and _worker_stuck(controller, job, state, run, case_id):
            exit_code = gpus.terminate(slot_id, grace=generation_wall_clock(controller)["terminate_grace_seconds"])
            if exit_code is None:
                # Without a confirmed exit the call may still be in flight.
                reported.append({"job": job["id"], "slot": slot_id,
                                 "reason": "worker stuck; its own process did not exit after SIGTERM and SIGKILL"})
                _hold(controller, job, "worker stuck and its own process would not exit; `aw run recover`")
                continue
            terminated.append({"job": job["id"], "slot": slot_id, "exit_code": exit_code})
        if exit_code is None:
            continue
        settled.extend(run.settle_calls(host_exit_codes=_calls_of_case(run, case_id, exit_code)))
        _finish_ended(controller, job, exit_code)
    return {"settled": settled, "terminated": terminated, "reported": reported}


def _worker_stuck(controller, job, state, run, case_id) -> bool:
    """Check both the lease grace window and the elapsed generation time."""
    lease = (state["tasks"].get(job["id"]) or job).get("lease") or {}
    expires = lease.get("expires_at")
    if not expires:
        return False
    rule = generation_wall_clock(controller)
    # Allow several missed heartbeats before treating a lease as stale.
    grace = max(float(controller.limits.get("heartbeat_seconds", 30)) * float(rule["heartbeat_multiple"]),
                float(rule["terminate_grace_seconds"]))
    if float(expires) - time.time() > grace:
        return False
    return time.time() - float(job.get("started") or time.time()) > generation_cap(controller, run, case_id, job)


def _calls_of_case(run, case_id, exit_code):
    """The exit code of the worker this controller started, keyed by the calls it was carrying."""
    return {call_id: exit_code
            for call_id, call in run.store.snapshot().get("calls", {}).items()
            if call.get("case_id") == case_id and call["status"] in ("INTENT", "RUNNING", "UNCERTAIN")}


def _finish_ended(controller, job, exit_code):
    """Close the job of a worker that has ended, so its case is planned again from the run's state."""
    with controller.store.transaction() as state:
        current = state["tasks"].get(job["id"])
        if not current or current["status"] not in ACTIVE:
            return
        T.finish(state, job["id"], "FAILED", worker_exit_code=exit_code,
                 note="the worker process this controller started has exited; its call was settled from evidence")


def _hold(controller, job, reason):
    """The one hold shape supervision may leave, so `claimable()` still sees every other job."""
    with controller.store.transaction() as state:
        current = state["tasks"].get(job["id"])
        if not current or current["status"] not in ACTIVE:
            return
        T.finish(state, job["id"], "FAILED", stuck=True, reason=reason[:500])
        state["holds"][job["payload"]["case_key"]] = {
            "job": job["id"], "status": "STUCK", "reason": reason[:500], "at": now(),
            "automatic_retry": False}


# ------------------------------------------------------------------ serve

def expire_lost_workers(controller: Controller, *, gpus=None):
    """Recover jobs with expired leases using the run's own settlement records.

    A known worker exit or a missing same-host PID can supply evidence. Hold
    cases with unresolved calls and let the planner revisit the others.
    """
    expired = T.expired(controller.store.snapshot())
    if not expired:
        return []
    exits = gpus.reap() if gpus is not None else {}
    settled = []
    decisions = []
    for job in expired:
        run = controller.run(job["payload"]["run"])
        case_id = job["payload"]["case_id"]
        state = run.store.snapshot()
        in_flight = [(c, v) for c, v in state.get("calls", {}).items()
                     if v.get("case_id") == case_id and v["status"] in ("INTENT", "RUNNING", "UNCERTAIN")]
        slot_id = job["payload"].get("slot")
        exit_code = exits.get(slot_id)
        if in_flight:
            settled.extend(run.settle_calls(host_exit_codes=_calls_of_case(run, case_id, exit_code)
                                            if exit_code is not None else {}))
            state = run.store.snapshot()
        open_calls = [f"calls:{c}" for c, v in state.get("calls", {}).items()
                      if v.get("case_id") == case_id and v["status"] in ("INTENT", "RUNNING", "UNCERTAIN")]
        open_calls += [f"agent_calls:{c}" for c, v in state.get("agent_calls", {}).items()
                       if v.get("case_id") == case_id and v["status"] in ("INTENT", "RUNNING", "UNCERTAIN")]
        decisions.append((job, open_calls))
    with controller.store.transaction() as state:
        for job, open_calls in decisions:
            current = state["tasks"][job["id"]]
            if current["status"] not in ACTIVE:
                continue
            key = job["payload"]["case_key"]
            owner = current.get("lease", {}).get("owner")
            if open_calls:
                T.finish(state, job["id"], "UNCERTAIN", lost_worker=owner, open_calls=open_calls)
                state["holds"][key] = {"job": job["id"], "status": "UNCERTAIN", "automatic_retry": False,
                                       "open_calls": open_calls, "at": now(),
                                       "reason": "worker lost with a call in flight and no evidence here to "
                                                 "settle it; inspect with `aw run recover`, then `aw run "
                                                 "reconcile` and `aw controller release`"}
            else:
                T.finish(state, job["id"], "CANCELLED", lost_worker=owner,
                         note="worker lost before anything was charged (<no call in flight); the case is "
                              "planned again")
    return {"decisions": decisions, "settled": settled}


def _serve_lock_path(controller: Controller) -> Path:
    return controller.root / "serve.lock"


@contextmanager
def serving_alone(controller: Controller):
    """Hold an exclusive serve lock and identify its owner in the controller state."""
    path = _serve_lock_path(controller)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = controller.store.snapshot().get("serving") or {}
            raise HarnessError(f"Controller {controller.config['id']} already has a serve running "
                               f"(pid {holder.get('pid', '?')} on {holder.get('host', '?')}, since "
                               f"{holder.get('at', '?')}); stop it first (`aw controller stop`), or watch "
                               f"it with `aw controller status`") from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def serve(controller: Controller, *, idle_exit=2.0, max_seconds=None, feed=None):
    """Serve until stopped, timed out or idle. Each session sends QUIET only to its own workers."""
    require(controller.store.snapshot()["status"] not in ("HANDED_OFF",), "This controller was handed off")
    stop = threading.Event()
    session = uuid.uuid4().hex
    with serving_alone(controller), hold_slots(controller), ThreadPoolExecutor(max_workers=1) as feeder:
        with controller.store.transaction() as state:
            state.update(status="SERVING", serve_started=time.time(), serve_session=session)
            state["serving"] = {"pid": os.getpid(), "host": socket.gethostname(), "session": session, "at": now()}
            state["serves"].append({"pid": os.getpid(), "host": socket.gethostname(), "session": session,
                                    "at": now()})
        pools = []
        for pool, count in (("video_review", "review_workers"),
                            ("image_review", "image_review_workers"),
                            ("propose", "proposal_workers"),
                            ("image", "image_workers"), ("cpu", "cpu_workers")):
            for i in range(controller.limits.get(count, 1)):
                thread = threading.Thread(target=_pool_thread, args=(controller, pool, f"{pool}-{i}", stop),
                                          name=f"pool:{controller.config['id']}:{pool}-{i}", daemon=True)
                thread.start()
                pools.append(thread)
        gpus = _GpuRunner(controller, stop)
        gpus.start()
        started, quiet_since = time.time(), None
        _carry_settled_verdicts(controller)
        try:
            inputs = feeder.submit(feed) if feed else None
            while not controller.stopping():
                if inputs and inputs.done():
                    inputs.result()  # Propagate rendering failures before the final planning pass.
                    inputs = None
                supervise_workers(controller, gpus)
                expire_lost_workers(controller, gpus=gpus)
                queues = controller.plan()
                state = controller.store.snapshot()
                # Refill individual vacancies even while other workers are still serving jobs.
                if queues.get("gpu"):
                    gpus.respawn_dead(ready_only=True)
                active = inputs is not None or any(j["status"] in ACTIVE for j in state["tasks"].values())
                evaluating = _evaluations_pending(controller)
                if not active and not any(queues.values()) and not evaluating:
                    quiet_since = quiet_since or time.time()
                    if time.time() - quiet_since >= idle_exit:
                        break
                elif not active and not any(controller.claimable(state).values()) and not evaluating:
                    # Only throttled work remains. The operator can inspect status()["throttle"].
                    break
                elif not active and queues.get("gpu") and not gpus.alive():
                    # No remaining worker can claim the queued GPU work.
                    break
                else:
                    quiet_since = None
                if max_seconds and time.time() - started > max_seconds:
                    break
                time.sleep(controller.limits["poll_seconds"])
        finally:
            stop.set()
            # Scope the shutdown signal to this session.
            write(controller.quiet_file, {"serve": session, "at": now()})
            final = _drain(controller, gpus, pools, session)
        return final


def _evaluations_pending(controller: Controller) -> bool:
    from pathlib import Path
    from ..training import evaluation
    return any(evaluation.pending(Path(e))[0] for e in controller.config.get("evaluations", []))


def _drain(controller: Controller, gpus, pools, session=None):
    deadline = time.time() + controller.limits["drain_timeout_seconds"]
    while time.time() < deadline:
        state = controller.store.snapshot()
        if not any(j["status"] in ACTIVE for j in state["tasks"].values()) and not gpus.alive():
            break
        time.sleep(controller.limits["poll_seconds"])
    state = controller.store.snapshot()
    active = [j["id"] for j in state["tasks"].values() if j["status"] in ACTIVE]
    status = "STOPPED_WITH_ACTIVE_JOBS" if active or gpus.alive() else (
        "STOPPED" if controller.stop_file.exists() else "IDLE")
    with controller.store.transaction() as state:
        state.update(status=status, stopped_at=now(), active_at_stop=active)
        if session and (state.get("serving") or {}).get("session") == session:
            state["serving"] = None
    return controller.status()


# ------------------------------------------------------------- stop / handoff

def stop(controller: Controller, *, actor, reason):
    require(actor and reason, "Stopping needs an actor and a reason")
    write(controller.stop_file, {"actor": actor, "reason": reason, "at": now()})
    return {"stop_file": str(controller.stop_file)}


def release(controller: Controller, case_key, *, actor, evidence):
    """Lift a hold after the underlying call was reconciled; the case is planned again."""
    require(actor and evidence, "Releasing a hold needs an actor and evidence")
    run_id, case_id = case_key.split("/", 1)
    run = controller.run(run_id)
    open_calls = [c for b in ("calls", "agent_calls") for c, v in run.store.snapshot().get(b, {}).items()
                  if v.get("case_id") == case_id and v["status"] in ("INTENT", "RUNNING", "UNCERTAIN")]
    require(not open_calls, f"{case_key} still has unreconciled calls {open_calls}; use `aw run recover` first")
    with controller.store.transaction() as state:
        hold = state["holds"].pop(case_key, None)
        require(hold, f"{case_key} is not held")
        state.setdefault("released", []).append({**hold, "case": case_key, "actor": actor, "evidence": evidence,
                                                 "released_at": now()})
    return hold


def handoff(old: Controller, new_id, *, actor, reason):
    """Seal a new controller with the same members and lanes; the old one must be stopped and idle."""
    from . import create
    state = old.store.snapshot()
    require(state["status"] in ("STOPPED", "IDLE", "CREATED"), f"Stop {old.config['id']} first ({state['status']})")
    require(not any(j["status"] in ACTIVE for j in state["tasks"].values()), "The old controller has active jobs")
    members = [{"run": m["root"], "cases": m["cases"]} for m in old.config["members"]]
    root = create(new_id, members=members, lanes=old.config["lanes"], resources=old.config["resources"],
                  agents=old.config["agents"], providers=old.config["providers"], mode=old.config["mode"],
                  providers_path=old.config.get("providers_path"))
    with old.store.transaction() as s:
        s.update(status="HANDED_OFF", handed_off_to=new_id, handoff={"actor": actor, "reason": reason, "at": now()})
    from . import Controller as C
    new = C(root)
    with new.store.transaction() as s:
        s["holds"] = dict(state["holds"])          # holds carry over: nothing held is retried by the new one
        s["handed_from"] = {"controller": old.config["id"], "actor": actor, "reason": reason, "at": now()}
    return root
