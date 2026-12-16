"""Schedule case preparation, generation, review and repair across runs.

Each case has at most one active action. Its run owns the state transitions,
charges, gates and retry limits. The controller records claims and leases in
state.json and keeps per-job evidence under jobs/.

GPU slots prioritize pilot work, then repairs, then bulk generation. Review
failures or a configured review backlog limit can pause bulk claims. Reference
images use separate generation and review pools before video preparation.
"""
from __future__ import annotations

import math
import socket
import time
import uuid
from pathlib import Path

from ..core import (HarnessError, Store, identifier, initial_state, now, require, seal,
                    write)
from ..core import tasks as T
from ..core.paths import data_root
from ..core.provenance import git_manifest
from . import lanes as L

SCHEMA = "worldharness-controller-v1"
POOLS = ("gpu", "video_review", "image_review", "propose", "image", "cpu")
# An optional review backlog limit can be fixed or based on measured stage times.
DEFAULTS = {"review_workers": 2, "image_review_workers": 2, "proposal_workers": 1,
            "image_workers": 1, "cpu_workers": 1,
            "frame_interfaces": {"render_frame": "aura.controller.frames:extract_frame", "projection": None},
            "max_pending_reviews": None, "pending_reviews_auto_floor": 2, "pending_reviews_headroom": None,
            "review_failure_window": 8, "review_failure_threshold": 2, "repair_reserved_gpus": 0,
            "lease_seconds": 900, "heartbeat_seconds": 30, "poll_seconds": 0.5, "drain_timeout_seconds": 300,
            "max_runtime_seconds": None}
ACTIVE = ("CLAIMED", "RUNNING")
# Review outcomes that carry no quality label: the review call itself did not work.
REVIEW_FAILED_STATUSES = ("FAILED", "UNCERTAIN")
# Initial reviews and technical retries share the review pool.
REVIEW_ACTIONS = ("review", "review-retry")
# Stage times kept for `status` (mean seconds) and the `"auto"` ceiling.
TIMED = ("generate", "review", "propose", "image_generate", "image_review")


def controllers_root() -> Path:
    return data_root() / "controllers"


def project_lock() -> Path:
    return data_root() / ".controllers.lock"


# ============================================================== creation

def create(controller_id, *, members, lanes, resources=None, agents=None, providers=None, mode="production",
           providers_path=None, parent=None, evaluations=(), agent_overrides=None):
    """Seal a controller. `members`: [{"run": id-or-path, "cases": [...] | None}].

    `parent` puts it elsewhere than `output/controllers/` (a run's own `controllers/` for
    the single-run `aw run produce`, so its job records stay with that run).
    """
    from ..workflows.video import Run
    identifier(controller_id)
    root = (Path(parent) if parent else controllers_root()) / controller_id
    require(not root.exists(), f"Controller exists: {root}")
    require(members or evaluations, "A controller needs explicit members")
    rows, seen = [], set()
    for member in members:
        run = Run(member["run"])
        cases = member.get("cases")
        known = run.store.snapshot()["cases"]
        cases = sorted(cases) if cases else sorted(known)
        require(set(cases) <= set(known), f"{run.config['id']}: unknown cases {sorted(set(cases) - set(known))}")
        for case_id in cases:
            key = (run.config["id"], case_id)
            require(key not in seen, f"Case {key} is listed twice")
            seen.add(key)
        rows.append({"run": run.config["id"], "root": str(run.root), "run_sha256": run.config["sha256"],
                     "cases": cases, "execution_commit": run.config.get("git", {}).get("commit")})
    built = L.build_all(lanes)
    limits = {**DEFAULTS, **(resources or {})}
    cap = limits["max_pending_reviews"]
    require(cap is None or cap == "auto" or (isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1),
            'max_pending_reviews must be "auto", None (no ceiling) or an integer >= 1')
    require(limits["review_failure_threshold"] >= 1, "review_failure_threshold must be at least 1")
    require(limits["review_failure_window"] >= limits["review_failure_threshold"],
            "review_failure_window must be at least review_failure_threshold")
    require(limits["pending_reviews_auto_floor"] >= 1, "pending_reviews_auto_floor must be at least 1")
    require(int(limits["image_workers"]) >= 1, "image_workers must be at least 1")
    from .images import check_interfaces
    configured_frames = limits.get("frame_interfaces")
    if isinstance(configured_frames, dict):
        # A partial new configuration inherits the renderer; an explicit null still disables it.
        configured_frames = {**DEFAULTS["frame_interfaces"], **configured_frames}
    limits["frame_interfaces"] = check_interfaces(configured_frames)
    headroom = limits["pending_reviews_headroom"]
    require(headroom is None or (isinstance(headroom, int) and not isinstance(headroom, bool) and headroom >= 0),
            "pending_reviews_headroom must be null (one generation per slot) or an integer >= 0")
    gpu_slots = [s.id for lane in built for s in lane.slots()]
    require(gpu_slots, "A controller needs at least one GPU (or inline) slot")
    require(0 <= limits["repair_reserved_gpus"] < len(gpu_slots) or limits["repair_reserved_gpus"] == 0,
            "repair_reserved_gpus must leave at least one slot for other work")
    root.mkdir(parents=True)
    for experiment in evaluations:
        require((Path(experiment) / "evaluation" / "evaluation.json").is_file(),
                f"Plan the evaluation first: {experiment}")
    config = seal({"schema": SCHEMA, "id": controller_id, "created_at": now(), "mode": mode,
                   "members": rows, "evaluations": [str(Path(e).resolve()) for e in evaluations],
                   "lanes": lanes, "resources": limits, "agents": agents or {},
                   "providers": providers or {}, "providers_path": str(providers_path) if providers_path else None,
                   "git": git_manifest(), "host": socket.gethostname()})
    if agent_overrides is not None:
        require(isinstance(agent_overrides, dict) and set(agent_overrides) <= {"reviewer", "proposer"}
                and all(isinstance(v, dict) for v in agent_overrides.values()), "Invalid agent role overrides")
        config = seal({**config, "agent_overrides": agent_overrides})
    write(root / "controller.json", config)
    state = initial_state()
    state.update(schema="worldharness-controller-state-v1", status="CREATED", workers={}, holds={},
                 timings={p: [] for p in TIMED}, serves=[],
                 review_outcomes=[])
    write(root / "state.json", state)
    (root / "jobs").mkdir()
    return root


class Controller:
    def __init__(self, controller_id_or_path):
        path = Path(controller_id_or_path)
        self.root = path if path.is_absolute() else controllers_root() / str(controller_id_or_path)
        self.store = Store(self.root, config="controller.json")
        self.config = self.store.config
        self.limits = self.config["resources"]
        self.lanes = L.build_all(self.config["lanes"])
        self._runs = {}
        self._interfaces = {}

    def interface(self, name, *, run=None):
        """Resolve a frozen interface, binding adapters to a run without changing custom callables."""
        if name not in self._interfaces:
            from .images import load_interface
            spec = (self.limits.get("frame_interfaces") or {}).get(name)
            self._interfaces[name] = load_interface(spec) if spec else None
        interface = self._interfaces[name]
        if run is not None and callable(getattr(interface, "bind_run", None)):
            if run.config.get("mode") == "fixture" and getattr(interface, "fixture_passthrough", False):
                return None       # fixture IMAGE preparation keeps its explicit video-frame stand-in
            key = (name, str(run.root))
            if key not in self._interfaces:
                self._interfaces[key] = interface.bind_run(run)
            return self._interfaces[key]
        return interface

    # ------------------------------------------------------------ helpers
    def run(self, run_id):
        from ..workflows.video import Run
        if run_id not in self._runs:
            member = next(m for m in self.config["members"] if m["run"] == run_id)
            run = Run(Path(member["root"]))
            require(run.config["sha256"] == member["run_sha256"], f"Run {run_id} changed since the controller was made")
            self._runs[run_id] = run
        return self._runs[run_id]

    def members(self):
        for member in self.config["members"]:
            for case_id in member["cases"]:
                yield member["run"], case_id

    def slots(self):
        return [s for lane in self.lanes for s in lane.slots()]

    @property
    def stop_file(self) -> Path:
        return self.root / "STOP"

    @property
    def quiet_file(self) -> Path:
        """Written by `serve` when it ends, naming its session: that serve's resident workers exit after their job."""
        return self.root / "workers" / "QUIET"

    def stopping(self) -> bool:
        if self.stop_file.exists():
            return True
        limit = self.limits.get("max_runtime_seconds")
        started = self.store.snapshot().get("serve_started")
        return bool(limit and started and time.time() - started > limit)

    # ------------------------------------------------------- action choice
    def _run_view(self, run_id):
        """One consistent read of a run: its state, gate releases and eligible cases."""
        run = self.run(run_id)
        state = run.store.snapshot()
        gates = state["gates"]
        if run.config.get("release") == "round_preview":
            proxy = gates.get("preview", {}).get("decision") == "APPROVE"
        else:
            proxy = gates.get("proxy", {}).get("decision") == "APPROVE"
        pilot = gates.get("pilot", {}).get("decision") == "APPROVE"
        eligible = set()
        if proxy:
            from ..workflows.video import is_capped
            eligible = {cid for cid, row in state["cases"].items()
                        if row["status"] in ("PROXY_READY", "REWORK") and not is_capped(row)
                        and (row["pilot"] or pilot)}
        # A review retry can proceed before the pilot gate opens.
        retryable = set(run.retryable_reviews(state))
        # A failed send within budget starts a fresh attempt without consuming a quality round.
        sends = set(run.retryable_sends(state))
        return {"state": state, "pilot_released": pilot, "eligible": eligible, "retryable": retryable,
                "send_retries": sends,
                "renderer": run.config["renderer"]["name"], "waits": {}}

    def next_action(self, run_id, case_id, view):
        """The one action this case needs now (or None), from its run's own records."""
        from ..workflows.video import waiting_for
        row = view["state"]["cases"][case_id]
        status = row["status"]
        if status in ("REVIEW_REOPENED", "GENERATED"):
            return "review"
        if status == "PREPARED":
            return "generate"
        waiting = waiting_for(row)
        if waiting == "user":
            stage = (row.get("failure") or {}).get("stage", "review")
            view["waits"][case_id] = (f"{case_id}: {stage} failed after all retries. "
                                      f"Inspect with `aw run technical-failures {run_id}`.")
            return None
        if status in ("PROXY_READY", "REWORK") and case_id in view["eligible"]:
            if case_id in view["send_retries"]:
                # Prepare a new attempt so the original send is never replayed.
                return "prepare"
            image = self._image_step(run_id, case_id, row, view)
            if image is not False:
                return image
            return "prepare" if status == "PROXY_READY" and not row["attempts"] else "propose"
        if waiting == "retry" and case_id in view["retryable"]:
            # The run enforces the retry limit for reviews without a verdict.
            return "review-retry"
        if waiting == "retry" and self.run(run_id).pending_agent_calls(case_id, view["state"]):
            view["waits"][case_id] = "Resolve outstanding calls before requesting another review."
            return None
        from .images import wait_reason
        if reason := wait_reason(row):
            view["waits"][case_id] = reason
        return None

    def _image_step(self, run_id, case_id, row, view):
        """The IMAGE-stage action of an eligible case: an action, None (it waits; the reason goes to
        `view["waits"]`), or False when the case's next VIDEO needs no reference image."""
        from .images import step
        found = step(self, self.run(run_id), case_id, row, view["state"])
        if found is None:
            return False
        kind, value = found
        if kind == "wait":
            view["waits"][case_id] = value
            return None
        return value

    def work_class(self, run_id, case_id, view):
        """pilot | repair | bulk — the priority class of a case's next GPU job."""
        row = view["state"]["cases"][case_id]
        if row["pilot"] and not view["pilot_released"]:
            return "pilot"
        # A reference subset supersedes an unsent VIDEO and prepares it again: not a repair.
        # A retried send likewise occupies no round, so it stays a first generation.
        from ..workflows.video import live_videos
        live = live_videos(row)
        if len(live) > 1 or live and (live[-1].get("strategy") not in (None, "initial")
                                      or row["status"] == "REWORK"):
            return "repair"
        return "bulk"

    # --------------------------------------------------------------- planning
    def _key(self, run_id, case_id):
        return f"{run_id}/{case_id}"

    def plan(self):
        """Enqueue the next action of every idle member case; return per-pool READY counts.

        Read run states without the controller lock. Publish each ready action in a short
        transaction, so workers can start while later cases are checked. Re-check ownership
        before each enqueue: another planner may have finished a job since our snapshot.
        Models are never called here. Active or held cases get nothing new.
        """
        # Observe controller ownership before run state: a worker may finish while
        # run views are read. Such a case must wait for a fresh planning pass.
        peek = self.store.snapshot()
        def task_signatures(state):
            signatures = {}
            for job_id, job in state["tasks"].items():
                signatures.setdefault(job["payload"]["case_key"], set()).add((job_id, job["status"]))
            return signatures
        observed_tasks = task_signatures(peek)
        views = {}
        busy = {j["payload"]["case_key"] for j in peek["tasks"].values() if j["status"] in ("READY",) + ACTIVE}
        proposed, waits = False, {}
        for run_id, case_id in self.members():
            key = self._key(run_id, case_id)
            if run_id not in views:
                views[run_id] = self._run_view(run_id)
            if key in busy or key in peek["holds"]:
                continue
            view = views[run_id]
            action = self.next_action(run_id, case_id, view)
            if case_id in view["waits"]:
                waits[key] = view["waits"][case_id]
            if not action:
                continue
            row = view["state"]["cases"][case_id]
            proposed = True
            payload = {
                "case_key": key, "run": run_id, "case_id": case_id, "action": action,
                "pool": self.POOL_OF[action],
                "attempts": len(row["attempts"]), "work": self.work_class(run_id, case_id, view),
                "long": bool(row["attempts"] and "long_generation" in
                             row["attempts"][-1].get("strategy", "").split("+")),
                "renderer": view["renderer"]}
            with self.store.transaction() as state:
                # Busy alone misses a competing planner's job that already finished.
                current_tasks = task_signatures(state)
                if current_tasks.get(key, set()) != observed_tasks.get(key, set()):
                    continue
                if key in state["holds"]:
                    continue
                job_id = f"{action}-{run_id}-{case_id}-{payload['attempts']}-{uuid.uuid4().hex[:6]}"
                T.enqueue(state, job_id, action, payload=payload)
                (state.get("waiting") or {}).pop(key, None)
        idle = not proposed and not any(j["status"] in ("READY",) + ACTIVE for j in peek["tasks"].values())
        if idle:
            # Nothing else to dispatch: ask the user about the technical failures whose retries are used up.
            from ..workflows.video.images import technical_failures
            for m in self.config["members"]:
                pending = technical_failures(self.run(m["run"]))
                if pending["pending"]:
                    waits[f"{m['run']}/*technical-failures"] = (
                        f"{len(pending['pending'])} technical failures need a decision. "
                        f"Run `aw run technical-failures {m['run']}` before choosing retry or mark.")
        known = {k: v["reason"] for k, v in (peek.get("waiting") or {}).items()}
        if known != waits:
            with self.store.transaction() as state:
                # Recompute external blockers from run records on each planning pass.
                before = state.get("waiting") or {}
                state["waiting"] = {k: before[k] if before.get(k, {}).get("reason") == r else
                                    {"status": "WAITING", "reason": r, "at": now(), "automatic_retry": False}
                                    for k, r in waits.items()}
        return self.queue_lengths()

    def queue_lengths(self):
        state = self.store.snapshot()
        out = {p: 0 for p in POOLS}
        for job in state["tasks"].values():
            if job["status"] == "READY":
                out[job["payload"]["pool"]] += 1
        return out

    def pending_reviews(self, state=None):
        """Videos and reference images waiting for or under review, plus first generations running now
        (each will need a review). Capped and technically blocked cases are not counted."""
        state = state or self.store.snapshot()
        return sum(1 for j in state["tasks"].values()
                   if (j["payload"]["action"] in self.REVIEWS and j["status"] in ("READY",) + ACTIVE)
                   or (j["payload"]["action"] == "generate" and j["payload"]["work"] == "bulk"
                       and j["status"] in ACTIVE))

    def review_backlog(self, state=None):
        """Count pending and active reviews for the backlog limit.

        Including in-flight generations here could block the first batch before
        any reviews are ready.
        """
        state = state or self.store.snapshot()
        return sum(1 for j in state["tasks"].values()
                   if j["payload"]["action"] in self.REVIEWS and j["status"] in ("READY",) + ACTIVE)

    # ---------------------------------------------------------------- claims
    PRIORITY = {"pilot": 0, "repair": 1, "bulk": 2}
    POOL_OF = {"generate": "gpu", "review": "video_review", "review-retry": "video_review",
               "propose": "propose", "prepare": "cpu",
               "image_prepare": "cpu", "image_generate": "image", "image_review": "image_review",
               "image_crop": "cpu", "image_crop_review": "image_review", "image_cap": "cpu"}
    REVIEWS = REVIEW_ACTIONS + ("image_review", "image_crop_review")          # what waits behind the reviewer

    def _mean_seconds(self, state, kind):
        rows = (state.get("timings") or {}).get(kind) or []
        return sum(rows) / len(rows) if rows else None

    def pending_review_advice(self, state=None):
        """The plan's `ceil(GPUs x review / generate) + 1`, or None before both stages are timed."""
        state = state or self.store.snapshot()
        review, generate = self._mean_seconds(state, "review"), self._mean_seconds(state, "generate")
        if not review or not generate:
            return None
        return math.ceil(len(self.slots()) * review / generate) + 1

    def pending_review_cap(self, state=None):
        """Return the fixed or automatic backlog limit, or None if disabled.

        Automatic mode starts at the configured floor or slot count, whichever is
        larger. Once timings are available it also accounts for the review pool,
        estimated throughput and headroom for incoming work.
        """
        mode = self.limits.get("max_pending_reviews", DEFAULTS["max_pending_reviews"])
        if mode is None:
            return None
        if isinstance(mode, int) and not isinstance(mode, bool):
            return mode
        slots = len(self.slots())
        floor = max(int(self.limits.get("pending_reviews_auto_floor",
                                        DEFAULTS["pending_reviews_auto_floor"])), slots)
        advised = self.pending_review_advice(state)
        if advised is None:
            return floor                          # nothing timed yet: start small
        headroom = self.limits.get("pending_reviews_headroom", DEFAULTS["pending_reviews_headroom"])
        headroom = slots if headroom is None else int(headroom)
        review_pool = int(self.limits.get("review_workers", DEFAULTS["review_workers"]))
        return max(floor, max(advised, review_pool) + headroom)

    def pending_reviews_mode(self, state=None):
        return {"configured": self.limits.get("max_pending_reviews", DEFAULTS["max_pending_reviews"]),
                "effective": self.pending_review_cap(state)}

    def throttle(self, state=None) -> dict:
        """The current brake on *first* generations, and why (pilot and repair work ignores it)."""
        state = state or self.store.snapshot()
        failure = self.review_failure_hold(state)
        if failure:
            return failure
        backlog, cap = self.review_backlog(state), self.pending_review_cap(state)
        if cap is not None and backlog >= cap:
            return {"reason": f"{backlog} videos waiting for or under review, at the configured "
                              f"ceiling {cap}",
                    "kind": "pending_reviews", "backlog": backlog, "cap": cap,
                    "at": now(), "automatic_retry": False}
        return None

    def _gpu_order(self, jobs, slot, state):
        reserved = self._reserved_slots()
        allowed = set(slot.accepts)
        if slot.id in reserved:
            allowed &= {"pilot", "repair"}
        brake = self.throttle(state)
        candidates = []
        for job in jobs:
            p = job["payload"]
            if p["work"] not in allowed:
                continue
            if p["work"] == "bulk" and brake:
                continue                       # first generations wait; repairs and pilots do not
            candidates.append(job)
        served = state.setdefault("served_runs", {})
        def rank(job):
            p = job["payload"]
            return (self.PRIORITY[p["work"]], 0 if p["long"] else 1, served.get(p["run"], 0),
                    0 if p["renderer"] == state["workers"].get(slot.id, {}).get("renderer") else 1,
                    job["created_at"])
        return sorted(candidates, key=rank)

    def claimable(self, state=None):
        """Count READY jobs by pool, excluding bulk generation paused by the current throttle."""
        state = state or self.store.snapshot()
        brake = self.throttle(state)
        out = {p: 0 for p in POOLS}
        for job in state["tasks"].values():
            if job["status"] != "READY":
                continue
            if brake and job["payload"]["pool"] == "gpu" and job["payload"]["work"] == "bulk":
                continue
            out[job["payload"]["pool"]] += 1
        return out

    def _reserved_slots(self):
        n = self.limits.get("repair_reserved_gpus", 0)
        return {s.id for s in self.slots()[-n:]} if n else set()

    def claim(self, pool, owner, *, slot=None):
        """Claim the highest-priority READY job of `pool` for `owner` (a worker or pool thread).

        A shared-lock read first: an idle poller that finds nothing never takes the exclusive
        lock, so idle review/CPU threads do not delay a GPU worker's claim.
        """
        if self.stopping():
            return None
        peek = self.store.snapshot()
        if not any(j["status"] == "READY" and j["payload"]["pool"] == pool for j in peek["tasks"].values()):
            return None
        with self.store.transaction() as state:
            ready = [j for j in state["tasks"].values() if j["status"] == "READY" and j["payload"]["pool"] == pool]
            if pool == "gpu":
                ordered = self._gpu_order(ready, slot, state)
            else:
                ordered = sorted(ready, key=lambda j: (self.PRIORITY.get(j["payload"]["work"], 9), j["created_at"]))
            if not ordered:
                return None
            job = ordered[0]
            token = T.claim(state, job["id"], owner, seconds=self.limits["lease_seconds"])
            T.start(state, job["id"], token)
            job["payload"]["slot"] = slot.id if slot else None
            job["started"] = time.time()
            if pool == "gpu":
                state.setdefault("served_runs", {})[job["payload"]["run"]] = \
                    state.get("served_runs", {}).get(job["payload"]["run"], 0) + 1
            Store.event(state, "CLAIM", job=job["id"], owner=owner, slot=job["payload"]["slot"])
            return {**job, "token": token}

    def evaluation_work(self, slot, providers, *, generator=None):
        """One bounded group of pending evaluation tasks on this GPU (lowest priority).

        Evaluation tasks keep their own claim (file lock) and `started.json` / receipt records
        (`training/evaluation.py`), so a task is never generated twice and a started task
        without a receipt stays uncertain for reconciliation.
        """
        if "evaluation" not in slot.accepts or self.stopping():
            return 0
        from ..training import evaluation
        for experiment in self.config.get("evaluations", []):
            fresh, _ = evaluation.pending(Path(experiment))
            count = generator.group_size if generator else 1
            made = evaluation.work(Path(experiment), providers, limit=count, generator=generator) if fresh else 0
            if made:
                with self.store.transaction() as state:
                    state.setdefault("evaluation_runs", []).append({"experiment": experiment, "slot": slot.id,
                                                                    "at": now(), "completed": made})
                return made
        return 0

    def heartbeat(self, job_id, token):
        with self.store.transaction() as state:
            T.heartbeat(state, job_id, token, seconds=self.limits["lease_seconds"])

    def finish(self, job, status, **result):
        """Record a job's end: its terminal status and what the action returned (`result`)."""
        with self.store.transaction() as state:
            T.finish(state, job["id"], status, job["token"], **result)
            state["tasks"][job["id"]]["ended"] = time.time()
            current = state["tasks"][job["id"]]
            elapsed = time.time() - current.get("started", time.time())
            current["elapsed_seconds"] = round(elapsed, 3)
            kind = job["payload"]["action"]
            if kind in TIMED and status == "SUCCEEDED":
                state["timings"][kind] = (state["timings"].get(kind, []) + [round(elapsed, 3)])[-200:]
            if kind in self.REVIEWS:
                self._note_review(state, job, status, result)
                self._pause_on_review_failure(state)
            if status != "SUCCEEDED":
                # The run tracks retries for recorded review failures. Hold jobs with no recorded outcome.
                returned = result.get("returned") or {}
                counted = kind in ("review", "review-retry") and returned.get("status") in REVIEW_FAILED_STATUSES
                if counted:
                    state.setdefault("review_failures", []).append(
                        {"case": job["payload"]["case_key"], "job": job["id"], "status": status,
                         "review": returned.get("review"), "outcome": returned.get("status"),
                         "reason": str(result.get("error", ""))[:500], "at": now(),
                         "automatic_retry": returned.get("status") == "FAILED"})
                else:
                    key = job["payload"]["case_key"]
                    # Let the run retry settled technical failures within its budget. Hold other errors.
                    retry = False
                    if kind == "generate":
                        from ..workflows.video import send_retryable
                        try:
                            retry = send_retryable(self.run(job["payload"]["run"]), job["payload"]["case_id"])
                        except HarnessError:
                            retry = False
                    if not retry:
                        state["holds"][key] = {
                            "job": job["id"], "status": status, "reason": str(result.get("error", ""))[:500],
                            "at": now(), "automatic_retry": False}
            elif (result.get("returned") or {}).get("hold"):
                # The action finished but found the case cannot go on without an operator (e.g. no
                # proxy frame shows the whole new subject: change the camera or the proxy first).
                held = result["returned"]["hold"]
                state["holds"][job["payload"]["case_key"]] = {
                    "job": job["id"], "status": held.get("status") or "HELD",
                    "reason": str(held.get("reason", ""))[:500], "at": now(), "automatic_retry": False}
            Store.event(state, "FINISH", job=job["id"], status=status)

    # ------------------------------------------------- review failure window
    def _note_review(self, state, job, status, result):
        """Record the returned outcome, falling back to job status if the reviewer raised."""
        returned = result.get("returned") or {}
        outcome = returned.get("status") or ("SUBMITTED" if status == "SUCCEEDED" else status)
        state.setdefault("review_outcomes", []).append(
            {"token": returned.get("review"), "case": job["payload"]["case_key"], "outcome": outcome,
             "reason": str(returned.get("reason") or result.get("error", ""))[:200], "at": now()})
        window = int(self.limits.get("review_failure_window", DEFAULTS["review_failure_window"]))
        del state["review_outcomes"][:-max(window, 1)]

    def _review_failures(self, state):
        """Return consecutive technical failures since the last submitted verdict, including a REWORK verdict."""
        window = (state or {}).get("review_outcomes") or []
        failures = []
        for row in reversed(window):
            if row.get("outcome") not in REVIEW_FAILED_STATUSES:
                break
            failures.append(row)
        return list(reversed(failures))

    def review_failure_hold(self, state=None) -> dict | None:
        """Read the stored pause on bulk claims.

        Recomputing it from the outcome window would undo an operator release.
        A submitted review also clears the pause.
        """
        state = state or self.store.snapshot()
        return (state.get("scheduling_holds") or {}).get("first-generations")

    def _pause_on_review_failure(self, state):
        """Set or lift the pause on `bulk` claims, from the window this review just moved."""
        key = "first-generations"
        holds = state.setdefault("scheduling_holds", {})
        failures = self._review_failures(state)
        if len(failures) < int(self.limits.get("review_failure_threshold",
                                               DEFAULTS["review_failure_threshold"])):
            holds.pop(key, None)               # the reviewer answered: stop withholding the send budget
            return
        by_case = {}
        for row in failures:
            entry = by_case.setdefault(row.get("case"), [])
            if row.get("token") and row["token"] not in entry:
                entry.append(row["token"])
        hold = {"reason": (f"{len(failures)} independent reviews in a row failed or were uncertain "
                           f"without a submitted review in between: the reviewer is not returning "
                           f"verdicts, so first (bulk) generations are paused while repairs and pilot "
                           f"work continue. The failing cases are retried and then parked "
                           f"(FAILED, waiting for the user); when the reviewer is fixed, admit new first "
                           f"generations with `aw controller lift-brake`."),
                "kind": "review_failure", "failures": len(failures), "cases": by_case,
                "statuses": [r.get("outcome") for r in failures],
                "tokens": [r["token"] for r in failures if r.get("token")],
                "at": now(), "automatic_retry": False}
        if key in holds:
            hold["first_at"] = holds[key].get("first_at") or holds[key].get("at")
        holds[key] = hold

    def lift_review_failure_brake(self, *, actor, reason):
        """Resume bulk claims and record the operator and reason. Later failures can pause them again."""
        require(actor and reason, "Lifting the brake needs an actor and a reason")
        with self.store.transaction() as state:
            holds = state.setdefault("scheduling_holds", {})
            hold = holds.pop("first-generations", None)
            require(hold, "The review-failure brake is not set")
            state.setdefault("released", []).append({**hold, "case": "first-generations", "actor": actor,
                                                     "evidence": reason, "released_at": now()})
            self.store.event(state, "LIFT_REVIEW_BRAKE", actor=actor, reason=reason)
        return hold

    # ---------------------------------------------------------------- actions
    def execute(self, job, *, worker=None):
        """Run one claimed job through the run's own methods. Returns the result dict."""
        from .repair import propose
        p = job["payload"]
        run = self.run(p["run"])
        agents = self.agents_for(run)
        providers = self.providers_for(run)
        if p["action"] == "prepare":
            from .images import video_kwargs
            attempt = run.prepare_attempt(p["case_id"], **video_kwargs(run, p["case_id"]))
            return {"attempt": attempt["id"], "call_id": attempt["call_id"]}
        if p["action"] == "propose":
            row = run.store.snapshot()["cases"][p["case_id"]]
            last = row["attempts"][-1]
            plan = propose(run, p["case_id"], last["id"], agents["proposer"],
                           image_available=self.image_available(run, providers))
            from .images import needs_image
            if needs_image(plan):
                # The repair VIDEO waits for its reference IMAGE (image_prepare is planned next).
                return {"strategy": plan.strategy, "image_pending": True}
            attempt = run.prepare_attempt(p["case_id"], **plan.prepare_kwargs())
            return {"attempt": attempt["id"], "call_id": attempt["call_id"], "strategy": plan.strategy}
        if p["action"] == "review":
            row = run.store.snapshot()["cases"][p["case_id"]]
            attempt = next(a for a in reversed(row["attempts"]) if a.get("reopen")) \
                if row["status"] == "REVIEW_REOPENED" else row["attempts"][-1]
            outcome = run.review(p["case_id"], attempt["id"], agents["reviewer"])
            return {"attempt": attempt["id"], "review": outcome.get("token"), "status": outcome["status"],
                    "verdict": outcome.get("verdict"), "reason": str(outcome.get("reason", ""))[:200]}
        if p["action"] == "review-retry":
            # The run checks its review budget before charging for another attempt.
            attempt = run.failed_review_attempt(p["case_id"])
            require(attempt, f"{p['case_id']} has no technically failed review to retry")
            outcome = run.retry_review(p["case_id"], agents["reviewer"])
            return {"attempt": attempt["id"], "review": outcome.get("token"),
                    "status": outcome["status"], "verdict": outcome.get("verdict"),
                    "reason": str(outcome.get("reason", ""))[:200], "retry": True}
        if p["action"] in ("image_prepare", "image_generate", "image_review", "image_crop", "image_crop_review",
                           "image_cap"):
            from . import images
            if p["action"] == "image_prepare":
                return images.prepare(self, run, p["case_id"])
            if p["action"] == "image_generate":
                return images.generate(run, p["case_id"], providers)
            if p["action"] == "image_crop":
                return images.crop(run, p["case_id"])
            if p["action"] == "image_crop_review":
                return images.crop_review(run, p["case_id"], agents["reviewer"])
            if p["action"] == "image_cap":
                return images.cap(run, p["case_id"])
            return images.review(run, p["case_id"], agents["reviewer"])
        if p["action"] == "generate":
            row = run.store.snapshot()["cases"][p["case_id"]]
            attempt = row["attempts"][-1]
            receipt = (worker or _InlineGenerator()).generate(run, attempt["call_id"], providers)
            return {"attempt": attempt["id"], "call_id": attempt["call_id"],
                    "worker_session": receipt.get("worker_session")}
        raise HarnessError(f"Unknown action {p['action']}")

    def image_available(self, run, providers):
        """Whether reference IMAGE generation is configured for this run (a fixture run: its fixture provider)."""
        kind = providers.get("image", {}).get("kind")
        return kind == "image_api" or (run.config.get("mode") == "fixture" and kind == "fixture")

    def agents_for(self, run):
        """A fixture run only ever uses fixture agents, whatever the controller was given."""
        agents = run.config.get("agents") or self.config["agents"]
        agents = {role: {**settings, **self.config.get("agent_overrides", {}).get(role, {})}
                  for role, settings in agents.items()}
        if run.config.get("mode") == "fixture":
            require(all(a.get("transport") == "fixture" for a in agents.values()),
                    f"Run {run.config['id']} is a fixture run; it cannot use real agents")
        return agents

    def providers_for(self, run):
        """A fixture run only ever uses its own fixture providers (never a real model or GPU)."""
        if run.config.get("mode") == "fixture":
            return run.config["providers"]
        return self.config.get("providers") or run.config["providers"]

    # ---------------------------------------------------------------- status
    def status(self):
        state = self.store.snapshot()
        running = [{"job": j["id"], "action": j["payload"]["action"], "case": j["payload"]["case_key"],
                    "slot": j["payload"].get("slot"), "owner": j.get("lease", {}).get("owner")}
                   for j in state["tasks"].values() if j["status"] in ACTIVE]
        timings = {k: (round(sum(v) / len(v), 3) if v else None)
                   for k, v in {**{t: [] for t in TIMED}, **state["timings"]}.items()}
        gpus = len(self.slots())
        advice = self.pending_review_advice(state)
        busy = self.gpu_busy(state)
        from ..workflows.video import is_final
        remaining = 0
        for m in self.config["members"]:
            run_state = self.run(m["run"]).store.snapshot()
            for case_id in m["cases"]:
                if not is_final(run_state["cases"][case_id]):   # REFERENCE_CAPPED is final too
                    remaining += 1
        eta = None
        if timings.get("generate") and gpus:
            expected = self.config["resources"].get("expected_attempts", 1.5)
            eta = round(remaining * expected * timings["generate"] / gpus, 1)
        return {"controller": self.config["id"], "status": state["status"], "stopping": self.stopping(),
                "queues": self.queue_lengths(), "running": running,
                "pending_reviews": self.pending_reviews(state),
                "review_backlog": self.review_backlog(state),
                "max_pending_reviews": self.pending_reviews_mode(state),
                "throttle": self.throttle(state), "scheduling_holds": state.get("scheduling_holds", {}),
                "mean_seconds": timings,
                "review_failure_window": self.review_failure_summary(state),
                "review_retries": state.get("review_failures", []),
                "advice": {"review_workers": advice, "configured": self.limits["review_workers"]}
                if advice else None,
                "gpu_busy": busy, "pools": self.pool_load(state),
                "holds": {**(state.get("waiting") or {}), **state["holds"]},
                "waiting": state.get("waiting") or {}, "remaining_cases": remaining,
                "eta_seconds": eta, "lanes": [lane.describe() for lane in self.lanes],
                "workers": state["workers"]}

    def pool_load(self, state=None):
        """Per pool: READY jobs, running jobs, worker count and the busy fraction right now."""
        state = state or self.store.snapshot()
        workers = {"gpu": len(self.slots()),
                   "video_review": self.limits.get("review_workers", DEFAULTS["review_workers"]),
                   "image_review": self.limits.get("image_review_workers",
                                                   DEFAULTS["image_review_workers"]),
                   "propose": self.limits["proposal_workers"],
                   "image": self.limits.get("image_workers", DEFAULTS["image_workers"]),
                   "cpu": self.limits["cpu_workers"]}
        out = {}
        for pool in POOLS:
            jobs = [j for j in state["tasks"].values() if j["payload"]["pool"] == pool]
            running = sum(1 for j in jobs if j["status"] in ACTIVE)
            out[pool] = {"queued": sum(1 for j in jobs if j["status"] == "READY"), "running": running,
                         "workers": workers[pool],
                         "busy": round(running / workers[pool], 3) if workers[pool] else None}
        return out

    def review_failure_summary(self, state=None):
        """The trailing failure run and its threshold: what the `throttle` is reacting to."""
        state = state or self.store.snapshot()
        failures = self._review_failures(state)
        return {"failing": len(failures), "threshold": self.limits.get("review_failure_threshold",
                                                                       DEFAULTS["review_failure_threshold"]),
                "tokens": [r["token"] for r in failures if r.get("token")],
                "statuses": [r.get("outcome") for r in failures]}

    def gpu_busy(self, state=None):
        """Per GPU slot, the fraction of time spent generating.

        `steady` is measured over the window in which every slot had work:
        from the last slot's first claim to the first slot's last finish, less the final
        `tail_jobs` mean generation times (the last repairs, when only a few cases remain and
        there is simply no more work for every slot). `overall` covers each slot's whole span.
        """
        state = state or self.store.snapshot()
        spans = {}
        for job in state["tasks"].values():
            if job["payload"]["pool"] != "gpu" or "started" not in job:
                continue
            spans.setdefault(job["payload"].get("slot"), []).append((job["started"], job.get("ended") or time.time()))
        if not spans:
            return {"steady": {}, "overall": {}}
        mean = sum(e - s for rows in spans.values() for s, e in rows) / sum(len(r) for r in spans.values())
        tail = self.limits.get("tail_jobs", 2.5) * mean
        window = (max(min(r[0] for r in rows) for rows in spans.values()),
                  min(max(r[1] for r in rows) for rows in spans.values()) - tail)
        def busy(rows, lo, hi):
            covered = sum(max(0.0, min(e, hi) - max(s, lo)) for s, e in rows)
            return round(covered / max(hi - lo, 1e-9), 3)
        overall = {slot: busy(rows, min(r[0] for r in rows), max(r[1] for r in rows)) for slot, rows in spans.items()}
        steady = {slot: busy(rows, *window) for slot, rows in spans.items()} if window[1] > window[0] else {}
        return {"steady": steady, "overall": overall, "window_seconds": round(max(0.0, window[1] - window[0]), 3)}


class _InlineGenerator:
    """Generation in the calling thread: one provider call per job (fixture / inline lanes)."""

    session = None

    def generate(self, run, call_id, providers):
        receipt = run.dispatch(call_id, providers)
        return {**receipt, "worker_session": self.session}
