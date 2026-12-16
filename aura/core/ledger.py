"""Charge provider and agent calls in separate ledgers at durable send intent.

A missing receipt leaves the charge in place. Resolve the outcome only with
verifiable evidence or manual reconciliation. Never replay an uncertain send.
"""
from __future__ import annotations

import os
import socket
from pathlib import Path

from .records import now, require, sha256_file, write, write_new

CHARGED = ("INTENT", "RUNNING", "SUCCEEDED", "FAILED", "UNCERTAIN")


BOOKS = ("calls", "agent_calls")
OPEN = ("INTENT", "RUNNING")
SETTLEMENT_KINDS = ("process_exit", "pid_gone", "provider_receipt")



def book(state, name="calls") -> dict:
    require(name in BOOKS, f"Unknown ledger book {name}")
    return state.setdefault(name, {})


def budget_used(state, stage=None, *, ledger="calls") -> int:
    return sum(1 for c in book(state, ledger).values()
               if c["status"] in CHARGED and (stage is None or c["stage"] == stage))


def reserve(state, call_id, *, case_id, stage, attempt, limit, folder: Path, request_binding,
            ledger="calls", count_stage=False):
    """Charge the call at durable send intent.

    Use count_stage for separate agent budgets. A limit of None leaves the
    cumulative budget uncapped. Round and retry limits still apply.
    """
    calls = book(state, ledger)
    require(call_id not in calls, f"Call already exists: {call_id}")
    used = budget_used(state, stage if count_stage else None, ledger=ledger)
    if limit is not None:
        require(used < limit, f"{ledger} budget for {stage if count_stage else 'sends'} exhausted ({limit})")
    folder.mkdir(parents=True, exist_ok=True)
    # A PID can establish process liveness only on the host that recorded it.
    write_new(folder / "send-intent.json", {"call_id": call_id, "case_id": case_id, "stage": stage,
                                            "attempt": attempt, "request": request_binding, "at": now(),
                                            "ledger": ledger, "pid": os.getpid(), "host": host(),
                                            "automatic_retry": False})
    calls[call_id] = {"case_id": case_id, "stage": stage, "attempt": attempt,
                      "status": "INTENT", "folder": str(folder), "intent_at": now(), "pid": os.getpid(),
                      "host": host()}
    return calls[call_id]


def mark(state, call_id, status, *, ledger="calls", **details):
    require(status in CHARGED and status != "INTENT", f"Invalid call transition: {status}")
    call = book(state, ledger)[call_id]
    require(call["status"] in OPEN, f"Call already settled: {call_id}")
    call.update(status=status, settled_at=now(), **details)


def open_calls(state):
    """Calls with an intent but no definite outcome (candidates for `recover`)."""
    return [(name, call_id, call) for name in BOOKS for call_id, call in book(state, name).items()
            if call["status"] in OPEN]


def process_alive(pid) -> bool:
    """Check whether a process exists on this host."""
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def host() -> str:
    return socket.gethostname()


def reconcile(state, call_id, status, *, evidence, operator, ledger="calls", output=None):
    """Settle an UNCERTAIN call from explicit evidence; never refunds the budget.

    `output` is the artifact binding of the call's output file, required (and hash-checked
    by the caller) when reconciling to SUCCEEDED so the accepted bytes are recorded.
    """
    call = book(state, ledger)[call_id]
    require(call["status"] == "UNCERTAIN", "Only uncertain calls are reconciled")
    require(status in ("SUCCEEDED", "FAILED"), "Reconcile to SUCCEEDED or FAILED")
    require(evidence and operator, "Reconciliation needs evidence and an operator")
    if status == "SUCCEEDED":
        require(output and output.get("sha256"), "Reconciling to SUCCEEDED needs the output file and its hash")
    folder = Path(call["folder"])
    write(folder / "reconciliation.json", {"schema": "worldharness-reconciliation-v1", "call_id": call_id,
                                           "status": status, "evidence": evidence, "operator": operator,
                                           "output": output, "at": now()})
    call.update(status=status, reconciled=True, settled_at=now(), reconciliation=output)


def settle(state, call_id, status, *, evidence, ledger="calls", output=None, reason="", folder=None, root=None):
    """Settle an interrupted call from local process evidence or a provider receipt.

    Success requires a verified output binding. Settlement preserves the original
    charge and records the evidence beside the send intent.
    """
    call = book(state, ledger)[call_id]
    require(call["status"] in OPEN + ("UNCERTAIN",),
            f"Call {call_id} is already settled ({call['status']})")
    require(status in ("SUCCEEDED", "FAILED"), "Settle a call to SUCCEEDED or FAILED")
    kind = (evidence or {}).get("kind")
    require(kind in SETTLEMENT_KINDS, f"Settlement evidence must be one of {SETTLEMENT_KINDS}, not {kind!r}")
    require(evidence.get("host") and evidence.get("at"), "Settlement evidence records the host and the time")
    if kind == "process_exit":
        require(evidence.get("exit_code") is not None, "A process exit settlement needs its exit code")
    if kind in ("process_exit", "pid_gone"):
        require(evidence.get("pid") is not None, f"A {kind} settlement names the pid it observed")
    if status == "SUCCEEDED":
        require(output and output.get("sha256"),
                "Settling to SUCCEEDED needs the verified output file and its hash")
    folder = Path(folder or call["folder"])
    record = {"schema": "worldharness-call-settlement-v1", "call_id": call_id, "status": status,
              "evidence": evidence, "output": output, "reason": reason, "automatic_retry": True,
              "operator": None, "at": now()}
    write(folder / "settlement.json", record)
    written = folder / "settlement.json"
    call.update(status=status, settled_at=now(), settlement=output, settlement_reason=reason,
                settlement_evidence=evidence,
                settled_from_evidence={"path": str(written), "sha256": sha256_file(written),
                                       "size_bytes": written.stat().st_size})
    return record
