"""Dispatch eligible cases through the production controller, with one worker per GPU slot."""
from __future__ import annotations

import math
import uuid

from ...core import require
from ..video import Run


def proxy_workers(slots, resources):
    """Scale CPU rendering with the assigned video devices, within the host allocation."""
    from ..proxy.resources import render_capacity
    count = len(slots.split(",")) if isinstance(slots, str) else len(slots or ())
    limit = resources.get("proxy_workers", min(8, 2 * count) if count else 8)
    return render_capacity("auto", limit)["workers"]


def controller_workers(slots, resources):
    """Size the review and repair queues for the active slots, with explicit overrides."""
    return {"review_workers": math.ceil(1.7 * slots) + 1,
            "proposal_workers": max(1, math.ceil(slots / 2)),
            "max_pending_reviews": "auto",
            **resources.get("production_workers", {})}


def produce(run: Run, providers: dict, agents: dict, *, cases=None, slots=None, providers_path=None,
            idle_exit=0.3, resources=None):
    """Advance every eligible case. Returns whether anything happened."""
    from ...controller import Controller, create
    from ...controller.serve import serve
    require(agents and agents.get("reviewer") and agents.get("proposer"),
            "Production needs reviewer and proposer agent settings")
    state = run.store.snapshot()
    require(all(c in state["cases"] for c in (cases or [])), "Unknown case id")
    eligible = set(run.eligible_cases(state)) | {c for c, r in state["cases"].items()
                                                 if r["status"] in ("REVIEW_REOPENED", "GENERATED", "PREPARED")}
    eligible.update(run.retryable_reviews(state))
    members = sorted(eligible & set(cases)) if cases else sorted(eligible)
    if not members:
        return False
    before = {c: len(state["cases"][c]["attempts"]) for c in members}
    statuses = {c: state["cases"][c]["status"] for c in members}
    if slots:
        devices = [s.strip() for s in (slots.split(",") if isinstance(slots, str) else slots) if s.strip()]
        lanes = [{"name": "slots", "kind": "local", "slots": devices[:len(members)]}]
    else:
        lanes = [{"name": "inline", "kind": "inline", "slots": ["cpu:0"]}]
    controller_id = f"produce-{uuid.uuid4().hex[:8]}"
    root = create(controller_id, members=[{"run": str(run.root), "cases": members}], lanes=lanes,
                  resources={"poll_seconds": 0.05, **controller_workers(len(lanes[0]["slots"]), resources or {})},
                  agents=agents, providers=providers, providers_path=providers_path,
                  parent=run.root / "controllers")
    serve(Controller(root), idle_exit=idle_exit)
    after = run.store.snapshot()["cases"]
    return any(len(after[c]["attempts"]) != before[c] or after[c]["status"] != statuses[c] for c in members)


def rereview(run: Run, reviewer: dict, *, cases=None):
    """Run the pending re-reviews (`Run.reopen_review`); each is one charged review call."""
    state = run.store.snapshot()
    done = []
    for case_id, row in state["cases"].items():
        if row["status"] != "REVIEW_REOPENED" or (cases and case_id not in cases):
            continue
        attempt = next(a for a in reversed(row["attempts"]) if a.get("reopen"))
        run.review(case_id, attempt["id"], reviewer)
        done.append(case_id)
    return done


def retry_reviews(run: Run, reviewer: dict, *, cases=None, budget=None):
    """One further charged review for every case whose review call failed technically.

    The retry budget (default 2 per attempt) is the run's; a case that exhausts it is skipped
    (FAILED, waiting for the user) by the run itself. `aw run produce` and `aw controller serve` also do
    this automatically; this entry point exists for a run produced before the retry path, or
    for driving a retry by hand.
    """
    state = run.store.snapshot()
    todo = run.retryable_reviews(state)
    if cases:
        todo = [c for c in todo if c in set(cases)]
    done = {}
    for case_id in todo:
        attempt = run.failed_review_attempt(case_id)
        if budget is not None and int(attempt.get("review_failures") or 0) >= budget:
            done[case_id] = "SKIPPED_BUDGET"
            continue
        outcome = run.retry_review(case_id, reviewer)
        done[case_id] = outcome.get("verdict") or outcome["status"]
    return done
