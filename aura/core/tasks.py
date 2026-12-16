"""Persistent task graph with renewable leases and stale-token fencing."""
from __future__ import annotations

import time
import uuid

from .records import now, require

LEASE_SECONDS = 120
TERMINAL = ("SUCCEEDED", "FAILED", "UNCERTAIN", "CANCELLED")


def enqueue(state, task_id, kind, *, dependencies=(), payload=None):
    """Idempotent: re-enqueueing the same id must have identical kind/dependencies."""
    deps = [dict(d) for d in dependencies]
    existing = state["tasks"].get(task_id)
    if existing:
        require(existing["kind"] == kind and existing["dependencies"] == deps,
                f"Task identity reused with different dependencies: {task_id}")
        return existing
    state["tasks"][task_id] = {"id": task_id, "kind": kind, "dependencies": deps,
                               "payload": payload or {}, "status": "READY", "created_at": now()}
    return state["tasks"][task_id]


def dependencies_ready(state, task) -> bool:
    return all(state["tasks"].get(d["task"], {}).get("status") in d["outcomes"]
               for d in task["dependencies"])


def claim(state, task_id, owner, seconds=LEASE_SECONDS) -> str:
    task = state["tasks"][task_id]
    require(task["status"] == "READY" and dependencies_ready(state, task),
            f"Task is not claimable: {task_id}")
    token = uuid.uuid4().hex
    task.update(status="CLAIMED", lease={"owner": owner, "token": token,
                                         "expires_at": time.time() + seconds, "heartbeat_at": now()})
    return token


def validate_lease(state, task_id, token, *, allow_expired=False):
    task = state["tasks"][task_id]
    lease = task.get("lease", {})
    require(lease.get("token") == token, "Stale worker token")
    require(allow_expired or lease.get("expires_at", 0) > time.time(), "Worker lease expired")
    return task


def heartbeat(state, task_id, token, seconds=LEASE_SECONDS):
    task = validate_lease(state, task_id, token, allow_expired=True)
    require(task["status"] in ("CLAIMED", "RUNNING"), "Task is not active")
    task["lease"].update(expires_at=time.time() + seconds, heartbeat_at=now())


def start(state, task_id, token):
    task = validate_lease(state, task_id, token)
    task["status"] = "RUNNING"


def finish(state, task_id, status, token=None, **result):
    require(status in TERMINAL, f"Unknown terminal status: {status}")
    task = state["tasks"][task_id]
    if token:
        validate_lease(state, task_id, token, allow_expired=True)
    task.update(status=status, finished_at=now(), result=result)
    task.pop("lease", None)


def expired(state):
    """Claimed/running tasks whose lease lapsed: candidates for `recover`."""
    t = time.time()
    return [task for task in state["tasks"].values()
            if task["status"] in ("CLAIMED", "RUNNING") and task.get("lease", {}).get("expires_at", 0) < t]
