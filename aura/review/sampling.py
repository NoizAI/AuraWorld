"""Deterministic evidence selection from the frozen proxy's events and controls."""
from __future__ import annotations

import math

PROTOCOL = "event-visual-v1"
MAX_FRAMES = 12
MAX_PRESCRIBED = 12  # Eight baseline frames plus up to four event/state samples.


def select(total, fps, case, controls=None):
    from . import evidence_frames
    selected = set(evidence_frames(total))
    reasons = {i: ["uniform"] for i in selected}
    candidates = {}

    def add(index, reason, priority):
        if not isinstance(index, (int, float)) or not math.isfinite(index):
            return
        index = min(total - 1, max(0, round(index)))
        if index in selected:
            reasons[index].append(reason)
        else:
            candidates.setdefault(index, []).append((priority, reason))

    for event in [*(case.get("action_events") or []), *((controls or {}).get("events") or [])]:
        if isinstance(event.get("time"), (int, float)):
            at = event["time"] * fps
            add(at, "declared event", 3)
            add(at - 1, "before declared event", 2)
            add(at + 1, "after declared event", 2)
    for track in (case.get("joints") or {}).values():
        for at, _ in track:
            add(at * (total - 1), "joint keyframe", 2)
    rows = (controls or {}).get("frames") or []
    for index, (previous, row) in enumerate(zip(rows, rows[1:]), 1):
        if row.get("joint_state") != previous.get("joint_state"):
            # Prefer the beginning/end of an encoded change over every interpolated sample.
            before = rows[max(0, index - 2)]
            if before.get("joint_state") == previous.get("joint_state"):
                add(row.get("frame", index), "state change begins", 3)
        elif index >= 2 and rows[index - 2].get("joint_state") != previous.get("joint_state"):
            add(previous.get("frame", index - 1), "state change ends", 3)
        if row.get("look") != previous.get("look"):
            add(row["frame"], "camera turn boundary", 1)
    if rows:
        peak = max(rows, key=lambda r: abs(r.get("yaw_deg_s", 0)) + abs(r.get("pitch_deg_s", 0)))
        if abs(peak.get("yaw_deg_s", 0)) + abs(peak.get("pitch_deg_s", 0)) > 0:
            add(peak["frame"], "camera turn peak", 1)
    while candidates and len(selected) < MAX_PRESCRIBED:
        # Importance first, then temporal spread, then stable index. No model judgement here.
        index = max(candidates, key=lambda i: (max(p for p, _ in candidates[i]),
                    min(abs(i - s) for s in selected), -i))
        selected.add(index)
        reasons[index] = sorted({r for _, r in candidates.pop(index)})
    return {"protocol": PROTOCOL, "max_frames": MAX_FRAMES, "max_prescribed": MAX_PRESCRIBED,
            "frames": sorted(selected),
            "reasons": {str(i): reasons[i] for i in sorted(selected)}}
