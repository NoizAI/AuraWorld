"""Bind each resident worker to a declared device.

Local lanes start one process per slot, for example
{"name": "local", "kind": "local", "slots": ["gpu:0", "gpu:1"]}.
Inline lanes run threads without device binding. An importable module:Class
can supply a custom Lane with the same slot and worker interface.
"""
from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass, field

from ..core import require

WORK = ("pilot", "repair", "bulk", "evaluation")


@dataclass(frozen=True)
class Slot:
    """A device and launch environment reserved for one resident worker."""
    lane: str
    id: str                       # unique within the controller, e.g. "local/gpu:0"
    device: str                   # e.g. "gpu:0", "cpu:0"
    env: dict = field(default_factory=dict)
    launch: tuple = ()
    python: str | None = None
    accepts: tuple = WORK

    @property
    def index(self) -> str:
        return self.device.split(":", 1)[1] if ":" in self.device else self.device


class Lane:
    """Base lane. Subclasses decide how slots come to exist and how a worker is started."""

    kind = "base"
    starts_processes = True

    def __init__(self, config: dict):
        require(config.get("name"), "Every lane needs a name")
        self.config = config
        self.name = config["name"]
        accepts = tuple(config.get("accepts", WORK))
        require(set(accepts) <= set(WORK), f"Lane {self.name}: unknown work {sorted(set(accepts) - set(WORK))}")
        self.accepts = accepts

    # ------------------------------------------------------------- slots
    def slots(self) -> list[Slot]:
        raise NotImplementedError

    def _bind(self, device: str) -> dict:
        bind = self.config.get("bind", "cuda_visible_devices")
        index = device.split(":", 1)[1] if ":" in device else device
        if bind == "none" or device.startswith("cpu:"):
            return {"CUDA_VISIBLE_DEVICES": ""} if bind != "none" else {}
        if bind == "cuda_visible_devices":
            # Use the same GPU ordering as diagnostics when the two stages share devices.
            return {"CUDA_VISIBLE_DEVICES": index, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        require(isinstance(bind, dict), f"Lane {self.name}: bind must be a known name or a template dict")
        return {k: str(v).format(index=index, device=device) for k, v in bind.items()}

    def _slot(self, device: str) -> Slot:
        return Slot(lane=self.name, id=f"{self.name}/{device}", device=device,
                    env={**self.config.get("env", {}), **self._bind(device)},
                    launch=tuple(self.config.get("launch", [])), python=self.config.get("python"),
                    accepts=self.accepts)

    # ----------------------------------------------------------- workers
    def worker_command(self, slot: Slot, controller_root, worker_id: str) -> list[str]:
        """argv of one resident worker process for `slot`."""
        return [*slot.launch, slot.python or sys.executable, "-m", "aura.controller.worker",
                "--controller", str(controller_root), "--worker", worker_id, "--slot", slot.id]

    def worker_env(self, slot: Slot, base=None) -> dict:
        env = dict(base if base is not None else os.environ)
        env.update(slot.env)
        return env

    def describe(self) -> dict:
        return {"name": self.name, "kind": self.kind, "accepts": list(self.accepts),
                "slots": [s.id for s in self.slots()]}


class LocalLane(Lane):
    """Devices of this machine named explicitly by the caller (`slots: ["gpu:0", ...]`)."""

    kind = "local"

    def slots(self):
        devices = self.config.get("slots") or []
        require(devices, f"Lane {self.name}: list the slots it may use")
        for device in devices:
            require(isinstance(device, str) and (device.startswith("gpu:") or device.startswith("cpu:")),
                    f"Lane {self.name}: slot {device!r} must be gpu:<index> or cpu:<n>")
        require(len(set(devices)) == len(devices), f"Lane {self.name}: duplicate slots")
        return [self._slot(d) for d in devices]


class InlineLane(LocalLane):
    """Workers as threads of the controller process (CPU work, fixtures, tests). No device binding."""

    kind = "inline"
    starts_processes = False

    def _bind(self, device):
        return {}


KINDS = {"local": LocalLane, "inline": InlineLane}


def build(config: dict) -> Lane:
    kind = config.get("kind", "local")
    if kind in KINDS:
        return KINDS[kind](config)
    require(":" in kind, f"Unknown lane kind {kind!r} (local, inline or module:Class)")
    module, name = kind.split(":", 1)
    cls = getattr(importlib.import_module(module), name)
    require(isinstance(cls, type) and issubclass(cls, Lane), f"{kind} is not a Lane class")
    return cls(config)


def build_all(configs) -> list[Lane]:
    lanes = [build(c) for c in configs]
    names = [lane.name for lane in lanes]
    require(len(set(names)) == len(names), "Lane names must be unique")
    slot_ids = [s.id for lane in lanes for s in lane.slots()]
    require(len(set(slot_ids)) == len(slot_ids), "Slots must be unique across lanes")
    return lanes
