"""Normalize video outcomes across production, scheduling and reporting.

PASS and REWORK record quality verdicts. A capped REWORK is final.
FAILED records a technical failure awaiting a retry, a user decision
or closure. Pipeline stages have no video outcome.
"""
from __future__ import annotations

RESULTS = ("PASS", "REWORK", "FAILED")
LEGACY_RESULTS = {"REWORK_CAPPED": "REWORK", "REVIEW_BLOCKED": "FAILED", "REVIEW_SKIPPED": "FAILED",
                  "GENERATION_SKIPPED": "FAILED", "TECHNICAL_FAILURE": "FAILED"}


def result_of(row) -> str | None:
    """PASS / REWORK / FAILED for a case with a result; None while it is still in progress."""
    status = LEGACY_RESULTS.get(row["status"], row["status"])
    return status if status in RESULTS else None


def waiting_for(row) -> str | None:
    """What a FAILED case waits for: "retry", "user" or "closed" (None for any other case)."""
    if row["status"] == "FAILED":
        return (row.get("failure") or {}).get("waiting")
    return {"REVIEW_BLOCKED": "retry", "REVIEW_SKIPPED": "user", "GENERATION_SKIPPED": "user",
            "TECHNICAL_FAILURE": "closed"}.get(row["status"])


def is_capped(row) -> bool:
    return row["status"] == "REWORK_CAPPED" or (row["status"] == "REWORK" and bool(row.get("capped")))


def is_final(row) -> bool:
    """Nothing more happens to this case without a user decision that reopens it."""
    return (row["status"] in ("PASS", "DROPPED", "REFERENCE_CAPPED") or is_capped(row)
            or waiting_for(row) == "closed")
