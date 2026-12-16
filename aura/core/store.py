"""Run state store: one sealed run.json, one state.json, serialized transactions."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from .records import file_lock, now, read, read_lock, require, sealed, write


class Store:
    """All state transitions of a run go through `transaction()`.

    `run.json` is sealed at creation and never changes. `state.json` holds tasks,
    leases, calls, reviews, gates and adoption; every transaction increments
    `revision` and rewrites it atomically under an exclusive flock.
    """

    def __init__(self, root, *, config="run.json"):
        self.root = Path(root).resolve(strict=True)
        self.config_name = config
        self.config = sealed(read(self.root / config))

    @property
    def lock(self) -> Path:
        return self.root / ".state.lock"

    @contextmanager
    def transaction(self, *, blocking=True):
        with file_lock(self.lock, blocking=blocking):
            require(read(self.root / self.config_name) == self.config, "Sealed configuration changed")
            state = read(self.root / "state.json")
            yield state
            state["revision"] += 1
            state["updated_at"] = now()
            write(self.root / "state.json", state)

    def snapshot(self) -> dict:
        with read_lock(self.lock):
            return read(self.root / "state.json")

    @staticmethod
    def event(state, kind, **details):
        state["events"].append({"at": now(), "kind": kind, **details})


def initial_state() -> dict:
    return {"schema": "worldharness-state-v1", "revision": 0, "updated_at": now(),
            "tasks": {}, "cases": {}, "calls": {}, "agent_calls": {}, "reviews": {}, "gates": {},
            "adopted": {}, "events": []}
