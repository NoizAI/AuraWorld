"""Decide the production proxy gate from the renderer's proxy-check.json report.

The run contract records this stage as INPUT. Any issue or contradictory
status requires REWORK. An unreadable report yields a technical failure.
"""
from __future__ import annotations

import uuid
from pathlib import Path

from ..core import artifact, now, read, require, seal, verify, write
from .policy import input_gate

SCHEMA = "worldharness-proxy-gate-v1"
# Unknown issues still fail the gate.
UNATTRIBUTED = "proxy_check"


def contract() -> dict:
    """The stage contract, validated: every attributed check is one the contract describes."""
    source = input_gate()
    checks = source["checks"]
    require(isinstance(checks, dict) and checks and all(isinstance(text, str) and text for text in checks.values()),
            "prompts/review/input.json must describe every program check of the PROXY stage")
    for prefix, name in source["issue_checks"].items():
        require(isinstance(prefix, str) and prefix, f"An issue prefix must be non-empty text: {prefix!r}")
        require(name in checks, f"prompts/review/input.json attributes an issue to unknown check {name!r}")
    require(source["unattributed_check"] in checks,
            "The unattributed check must be one the contract describes")
    require([row["id"] for row in source["not_decided"]],
            "prompts/review/input.json must name what the stage does not decide")
    return source


def check_for_issue(issue: str, mapping: dict) -> str:
    """Prefer the longest leading match, then the longest substring for issues with numeric prefixes."""
    for match in (str.startswith, lambda text, prefix: prefix in text):
        best = ""
        for prefix in mapping:
            if match(issue, prefix) and len(prefix) > len(best):
                best = prefix
        if best:
            return mapping[best]
    return UNATTRIBUTED


def decide(run_root, case_id: str, *, binding: dict | None = None, source: dict | None = None) -> dict:
    """Verify the supplied report binding and record the case verdict under reviews/<token>/."""
    source = source or contract()
    root = Path(run_root)
    path = verify(binding, root) if binding else root / "cases" / case_id / "proxy-check.json"
    token = uuid.uuid4().hex
    target = root / "reviews" / token
    target.mkdir(parents=True)
    if not Path(path).is_file():
        return _failed(root, token, target, case_id, path, "there is no proxy-check.json for this case")
    try:
        report = read(Path(path))
        require(isinstance(report, dict) and isinstance(report.get("issues"), list),
                "it is not a proxy report")
        require(report.get("status") in ("PASS", "REWORK"), f"its status is {report.get('status')!r}")
    except Exception as error:  # noqa: BLE001 - an unusable report is a technical failure
        return _failed(root, token, target, case_id, path, f"proxy-check.json is unusable: {error}")

    issues = [str(issue) for issue in report["issues"]]
    failing: dict[str, list] = {}
    for issue in issues:
        failing.setdefault(check_for_issue(issue, source["issue_checks"]), []).append(issue)
    # A contradictory status and issue list fail the gate.
    if report["status"] != ("REWORK" if issues else "PASS"):
        failing.setdefault(UNATTRIBUTED, []).append(
            f"proxy-check.json says {report['status']} but lists {len(issues)} issue(s): the file "
            "contradicts itself, so the stage is not passed")
    checks = {name: ("REWORK" if name in failing else "PASS") for name in source["checks"]}
    checks.update({name: "REWORK" for name in failing})
    verdict = "REWORK" if failing else "PASS"
    record = seal({
        "schema": SCHEMA, "token": token, "stage": "INPUT", "case_id": case_id,
        "decided_in_code": True, "reads": source["reads"],
        "verdict": verdict, "status": "SUBMITTED",
        "checks": checks,
        "failing_checks": sorted(failing),
        "failing": {name: rows for name, rows in sorted(failing.items())},
        "issues": issues,
        "summary": _summary(case_id, source, failing, report),
        "not_decided": [row["id"] for row in source["not_decided"]],
        "report": artifact(Path(path), root),
        "at": now()})
    write(target / "gate.json", record)
    write(target / "result.json", {"schema": SCHEMA, "case_id": case_id, "verdict": verdict,
                                   "checks": checks, "issues": issues, "decided_in_code": True,
                                   "reads": source["reads"], "report": record["report"],
                                   "gate": artifact(target / "gate.json", root)})
    record["folder"] = target
    return record


def _summary(case_id, source, failing, report) -> str:
    """The verdict in one sentence a person reads: which checks failed and on what, or that none did."""
    if not failing:
        return (f"{case_id}: every program check of the proxy passed "
                f"({report.get('frames_rendered')} frames rendered, {source['reads']} lists no issues).")
    parts = [f"{name}: " + "; ".join(rows[:3]) + (", …" if len(rows) > 3 else "")
             for name, rows in sorted(failing.items())]
    return f"{case_id}: {len(failing)} check(s) failed. " + " | ".join(parts)


def _failed(root, token, target, case_id, path, reason) -> dict:
    record = {"schema": SCHEMA, "token": token, "stage": "INPUT", "case_id": case_id,
              "decided_in_code": True, "status": "FAILED", "verdict": None,
              "reason": reason, "reads": str(path), "at": now()}
    write(target / "gate.json", seal(record))
    record["folder"] = target
    return record
