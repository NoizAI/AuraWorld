"""Summarize reported usage by case and phase from verified call receipts.

Missing metrics and fixture calls count as unknown. Each aggregate keeps
the known sum and both counts. Cached tokens are part of the input total,
GPU seconds follow the H3 receipt's timing scope, and costs are included
only when the provider reports them.
"""
from __future__ import annotations

import math
from pathlib import Path

from .records import HarnessError, verified_read

SCHEMA = "worldharness-usage-v1"
METRICS = ("input_tokens", "cached_input_tokens", "output_tokens", "cost_usd", "gpu_seconds", "images")
APPLIES = {"agent": ("input_tokens", "cached_input_tokens", "output_tokens", "cost_usd"),
           "video": ("gpu_seconds",),
           "image": ("images", "input_tokens", "output_tokens", "cost_usd")}
PHASES = ("VIDEO", "IMAGE", "INPUT", "REVIEW", "PROPOSE", "BUILD")
NO_CASE = "-"


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return value


def _receipt(entry: dict, root: Path):
    """(receipt, None) or (None, reason). Only the receipt the ledger bound counts (hash-checked)."""
    binding = entry.get("receipt")
    if binding:
        try:
            return verified_read(binding, root), None
        except (HarnessError, OSError):
            return None, "receipt changed or missing"
    return None, "in flight" if entry.get("status") in ("INTENT", "RUNNING") else "no receipt"


def _agent(receipt: dict):
    if receipt.get("real_model") is False or receipt.get("transport") == "fixture":
        return {}, "fixture (no model)"
    usage = receipt.get("usage") if isinstance(receipt.get("usage"), dict) else {}
    values = {}
    if receipt.get("transport") == "codex":
        values["input_tokens"] = _number(usage.get("input_tokens"))
        values["cached_input_tokens"] = _number(usage.get("cached_input_tokens"))
    else:
        base = _number(usage.get("input_tokens"))
        read_, created = _number(usage.get("cache_read_input_tokens")), _number(usage.get("cache_creation_input_tokens"))
        values["input_tokens"] = None if base is None else base + (read_ or 0) + (created or 0)
        values["cached_input_tokens"] = read_
    values["output_tokens"] = _number(usage.get("output_tokens"))
    values["cost_usd"] = _number(receipt.get("total_cost_usd"))
    return values, None


def _video(receipt: dict):
    if not receipt.get("real_model") or receipt.get("provider") != "h3":
        return {}, "fixture (no model)"
    seconds = _number(receipt.get("gpu_seconds", receipt.get("elapsed_seconds")))
    return {"gpu_seconds": seconds}, None


def _image(receipt: dict):
    if not receipt.get("real_model"):
        return {}, "fixture (no model)"
    billing = receipt.get("billing") if isinstance(receipt.get("billing"), dict) else {}
    images = _number(billing.get("output_images"))
    if images is None and receipt.get("status") == "SUCCEEDED" and receipt.get("image"):
        images = 1  # A bound output establishes one image even without a billing count.
    usage = receipt.get("usage") if isinstance(receipt.get("usage"), dict) else {}
    tokens = {k: _number(billing.get(k, usage.get(k))) for k in ("input_tokens", "output_tokens")}
    return {"images": images, **tokens, "cost_usd": _number(billing.get("cost_usd", receipt.get("cost_usd")))}, None


def _phase(book: str, call_id: str, entry: dict, state: dict) -> str:
    stage = entry.get("stage") or "?"
    if book == "agent_calls" and stage == "REVIEW":
        token = call_id.removeprefix("review-")
        if state.get("reviews", {}).get(token, {}).get("stage") == "INPUT" or entry.get("attempt") == "input":
            return "INPUT"
    return stage


def calls(state: dict, root) -> list[dict]:
    """One row per ledger entry: identity, ledger status and the metrics its receipt reports."""
    root = Path(root)
    rows = []
    for book in ("calls", "agent_calls"):
        for call_id, entry in sorted(state.get(book, {}).items()):
            kind = "agent" if book == "agent_calls" else ("video" if entry.get("stage") == "VIDEO" else "image")
            receipt, reason = _receipt(entry, root)
            values = {}
            if receipt is not None:
                values, reason = {"agent": _agent, "video": _video, "image": _image}[kind](receipt)
            metrics = {m: _number(values.get(m)) for m in APPLIES[kind]}
            if reason is None and any(v is None for v in metrics.values()):
                reason = "not reported" if all(v is None for v in metrics.values()) else "partly reported"
            if reason and (entry.get("status") == "UNCERTAIN" or entry.get("reconciled")):
                # a timed-out call's receipt has no usage; a reconciled one carries the operator's evidence only
                reason = "uncertain (no definite receipt)"
            rows.append({"book": book, "call_id": call_id, "case_id": entry.get("case_id") or NO_CASE,
                         "phase": _phase(book, call_id, entry, state), "kind": kind, "attempt": entry.get("attempt"),
                         "status": entry.get("status"), "metrics": metrics,
                         "unknown_reason": reason if any(v is None for v in metrics.values()) else None})
    return rows


def _empty():
    return {"calls": 0, "metrics": {}}


def _add(group: dict, row: dict):
    group["calls"] += 1
    for metric, value in row["metrics"].items():
        slot = group["metrics"].setdefault(metric, {"sum": 0, "known": 0, "unknown": 0})
        if value is None:
            slot["unknown"] += 1
        else:
            slot["sum"] += value
            slot["known"] += 1


def _rounded(group: dict):
    for slot in group["metrics"].values():
        if isinstance(slot["sum"], float):
            slot["sum"] = round(slot["sum"], 6)
    group["metrics"] = dict(sorted(group["metrics"].items(), key=lambda kv: METRICS.index(kv[0])))
    return group


def summarize(state: dict, root, rows=None) -> dict:
    """Run / case / phase aggregates of `calls()`; known sums and known / unknown counts kept apart."""
    rows = calls(state, root) if rows is None else rows
    total, by_phase, by_case, reasons, statuses = _empty(), {}, {}, {}, {}
    for row in rows:
        _add(total, row)
        _add(by_phase.setdefault(row["phase"], _empty()), row)
        _add(by_case.setdefault(row["case_id"], _empty()), row)
        if row["unknown_reason"]:
            reasons[row["unknown_reason"]] = reasons.get(row["unknown_reason"], 0) + 1
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    order = {p: i for i, p in enumerate(PHASES)}
    return {"schema": SCHEMA, "total": _rounded(total),
            "by_phase": {p: _rounded(g) for p, g in sorted(by_phase.items(), key=lambda kv: (order.get(kv[0], 99), kv[0]))},
            "by_case": {c: _rounded(g) for c, g in sorted(by_case.items())},
            "statuses": dict(sorted(statuses.items())), "unknown_reasons": dict(sorted(reasons.items())),
            "note": "Read from receipts only; unknown is never counted as 0. Budgets are charged at intent "
                    "(ledger), independent of these numbers. cost_usd is the CLI's own figure, not an invoice."}
