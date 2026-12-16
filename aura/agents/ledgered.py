"""Charge each agent invocation before starting the CLI and settle it from the receipt.

Only a definite FAILED result permits a retry. An UNCERTAIN result blocks
further calls for this attempt until its outcome can be verified.
"""
from __future__ import annotations

from pathlib import Path

from ..core import artifact, ledger
from .transport import AgentCall, AgentResult, request_binding, run

STAGES = ("REVIEW", "PROPOSE", "BUILD")
STALL_RETRIES = 2


def retryable_failure(result: AgentResult) -> bool:
    """Only definite transport failures or unusable structured replies get another send."""
    return result.status == "FAILED" and (
        (result.receipt.get("ending") or {}).get("kind") in ("stalled", "api_retry_storm")
        or "last message is not JSON" in result.receipt.get("problems", [])
        or any(p.startswith("Invalid Codex task output:") for p in result.receipt.get("problems", [])))


def run_charged(store, call_id: str, call: AgentCall, settings: dict, folder: Path, *, stage: str, limit: int | None,
                case_id=None, attempt=None, runner=run, retries: int | None = None) -> AgentResult:
    """Retry eligible failures within the stage budget.

    Each invocation gets a separate call ID, charge and receipt, even if it
    contains multiple model turns or tool calls.
    """
    assert stage in STAGES, stage
    attempts = STALL_RETRIES if retries is None else int(retries)
    result, last_call_id = None, call_id
    for index in range(attempts + 1):
        last_call_id = call_id if index == 0 else f"{call_id}-t{index + 1}"
        send_folder = folder if index == 0 else folder / f"try-{index + 1}"
        previous = store.snapshot().get("agent_calls", {}).get(last_call_id)
        if previous and previous["status"] == "FAILED":
            from ..core import read, require, verify
            require((previous.get("stage"), previous.get("case_id"), previous.get("attempt"),
                     Path(previous["folder"]).resolve()) == (stage, case_id, attempt, send_folder.resolve()),
                    "Retry must name the same recorded agent operation")
            receipt = read(verify(previous["receipt"], store.root))
            require(receipt.get("status") == "FAILED", "Retry needs a verified FAILED receipt")
            result = AgentResult("FAILED", None, receipt)
        else:
            result = _one_attempt(store, last_call_id, call, settings, send_folder,
                                  stage=stage, limit=limit, case_id=case_id, attempt=attempt, runner=runner)
        if not retryable_failure(result):
            break
    # The ledger binds the receipt hash, so retry counts belong on the returned result.
    result.attempt, result.attempts = last_call_id, index + 1
    return result


def _one_attempt(store, call_id: str, call: AgentCall, settings: dict, folder: Path, *, stage: str, limit: int | None,
                 case_id, attempt, runner) -> AgentResult:
    binding = request_binding(call, settings)
    with store.transaction() as state:
        if call.resume_from:
            from ..core import require
            prior = [row for row in state.get('agent_calls', {}).values()
                     if row.get('receipt') and row['receipt']['sha256'] == call.resume_from['sha256']]
            require(len(prior) == 1 and prior[0]['status'] in ('SUCCEEDED', 'FAILED'),
                    'Resume requires a settled preceding call in this ledger')
        if case_id is not None:
            from ..core import require
            pending = [key for key, existing in state.get("agent_calls", {}).items()
                       if existing.get("case_id") == case_id and existing.get("attempt") == attempt
                       and existing["status"] in ledger.OPEN + ("UNCERTAIN",)]
            require(not pending, f"Execution failed; earlier agent results are still pending settlement: {pending}")
        ledger.reserve(state, call_id, case_id=case_id, stage=stage, attempt=attempt, limit=limit, folder=folder,
                       request_binding=binding, ledger="agent_calls", count_stage=True)
        ledger.book(state, "agent_calls")[call_id]["status"] = "RUNNING"
    try:
        result = runner(call, settings, folder)
    except BaseException as error:  # noqa: BLE001 - incl. Ctrl-C; recorded, re-raised, never retried
        started = (folder / "invocation.json").exists()
        with store.transaction() as state:
            ledger.mark(state, call_id, "UNCERTAIN" if started else "FAILED", ledger="agent_calls",
                        error=str(error)[:2000])
        raise
    with store.transaction() as state:
        receipt = artifact(folder / "receipt.json", store.root) if (folder / "receipt.json").exists() else None
        if result.receipt.get("settled_terminal_reply") and result.receipt.get("output"):
            from ..core import now, verify
            output = artifact(verify(result.receipt["output"]), store.root)
            ledger.settle(state, call_id, result.status, ledger="agent_calls", output=output,
                          evidence={"kind": "provider_receipt", "host": ledger.host(), "at": now(),
                                    "receipt": receipt, "reason": "complete terminal reply after watchdog"},
                          folder=folder, root=store.root)
            state["agent_calls"][call_id]["receipt"] = receipt
            store.event(state, "SETTLE_FROM_EVIDENCE", call_id=call_id, ledger="agent_calls", status=result.status)
        else:
            ledger.mark(state, call_id, result.status, ledger="agent_calls", receipt=receipt)
    return result


def settle_receipts(store):
    """Recover a definite receipt lost before ledger settlement; a dead PID alone proves no remote result."""
    from ..core import now, read, verify
    settled = []
    for key, call in store.snapshot().get("agent_calls", {}).items():
        if call["status"] not in ledger.OPEN + ("UNCERTAIN",):
            continue
        if call["status"] in ledger.OPEN and (call.get("host") != ledger.host()
                or call.get("pid") is None or ledger.process_alive(call["pid"])):
            continue
        folder = Path(call["folder"])
        try:
            receipt_path = verify(call["receipt"], store.root) if call.get("receipt") else folder / "receipt.json"
            receipt = read(receipt_path)
            intent = read(folder / "send-intent.json")
            request = intent["request"]
            if request.get("binding_version") == 1 and receipt.get("request") != request:
                continue
            if request.get("binding_version") == 1:
                invocation = read(verify(receipt["invocation"]))
                if invocation.get("request") != request:
                    continue
            if (receipt.get("status") not in ("SUCCEEDED", "FAILED")
                    or receipt.get("schema_sha256") != request.get("schema_sha256")
                    or receipt.get("role") != request.get("role")
                    or receipt.get("transport") != request.get("transport")
                    or (request.get("model") is not None and receipt.get("requested_model") != request["model"])):
                continue
            output = artifact(verify(receipt["output"]), store.root) if receipt["status"] == "SUCCEEDED" else None
            evidence = {"kind": "provider_receipt", "host": ledger.host(), "at": now(),
                        "receipt": artifact(receipt_path, store.root), "reason": "verified terminal agent receipt"}
        except (ValueError, OSError, KeyError):
            continue
        with store.transaction() as state:
            if state["agent_calls"][key]["status"] not in ledger.OPEN + ("UNCERTAIN",):
                continue
            record = ledger.settle(state, key, receipt["status"], ledger="agent_calls", evidence=evidence,
                                   output=output, folder=folder, root=store.root)
            state["agent_calls"][key]["receipt"] = evidence["receipt"]
            store.event(state, "SETTLE_FROM_EVIDENCE", call_id=key, ledger="agent_calls", status=receipt["status"])
            settled.append(record)
    return settled
