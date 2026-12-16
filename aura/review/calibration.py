"""Compare a composed policy with the bundled verdicts or supplied cases.

Calibration checks the classification rules offline. No reviewer is invoked.
"""
from __future__ import annotations

from pathlib import Path

from ..core import require, read
from ..core.paths import asset_path

SCHEMA = "worldharness-review-calibration-v1"
KINDS = ("type",)


def load(folder=None) -> list:
    """Use the independent reference table unless a custom case folder is supplied."""
    if folder is None:
        reference = read(asset_path("configs", "review-calibration.json"))
        require(reference, "Empty review calibration table")
        return [{"id": name, "schema": SCHEMA, "kind": "type", "error_type": name,
                 "expected": row["expected"], "human": row["observation"],
                 "source": "Bundled review calibration"} for name, row in reference.items()]

    folder = Path(folder)
    require(folder.is_dir(), f"Calibration folder {folder} does not exist")
    cases = []
    for path in sorted(folder.glob("*.json")):
        case = read(path)
        require(case.get("schema") == SCHEMA, f"{path.name}: not a {SCHEMA} case")
        require(case.get("kind") in KINDS, f"{path.name}: kind must be one of {KINDS}")
        for key in ("id", "source", "human", "expected"):
            require(case.get(key), f"{path.name}: a calibration case needs {key}")
        require(case["id"] == path.stem, f"{path.name}: file name must be its id {case['id']!r}")
        cases.append(case)
    require(cases, f"No calibration cases in {folder}")
    return cases


def decide(case, policy) -> str:
    """The verdict the frozen policy reaches for one case, by running the engine's rules."""
    if case["kind"] == "type":
        types = policy["error_types"]
        name = case["error_type"]
        require(name in types, f"Case {case['id']} names error type {name!r}, which policy "
                               f"{policy['id']!r} does not define")
        return types[name]["decision"]
    require(False, f"Unknown calibration kind {case['kind']!r}")


def run(folder, policy) -> dict:
    """Compare every calibration case with its expected verdict and report disagreements."""
    failed = []
    cases = load(folder)
    for case in cases:
        try:
            got = decide(case, policy)
        except Exception as error:  # noqa: BLE001 - a case the policy cannot decide is a failure
            got = f"error: {error}"
        if got != case["expected"]:
            failed.append({"id": case["id"], "expected": case["expected"], "got": got,
                           "human": case["human"], "source": case["source"],
                           "why": _why(case, policy, got)})
    return {"policy": policy["id"], "total": len(cases), "agreed": len(cases) - len(failed), "failed": failed}


def _why(case, policy, got) -> str:
    """Explain the policy decision, including any error type absent from the policy."""
    if str(got).startswith("error:"):
        return str(got)[len("error: "):]
    if case["kind"] == "type":
        row = policy.get("error_types", {}).get(case["error_type"])
        if row is None:
            return f"policy {policy['id']} does not define error type {case['error_type']}"
        return (f"error type {case['error_type']} is {got} under policy {policy['id']}: {row['text']}")
    return f"{case['id']} decided {got} (expected {case['expected']})"


def report(result: dict) -> str:
    """One printable block, for a CLI or a test failure."""
    lines = [f"Calibration under policy {result['policy']}: {result['agreed']}/{result['total']} cases agree"]
    for row in result["failed"]:
        lines.append(f"- {row['id']}: expected {row['expected']}, got {row['got']}")
        lines.append(f"    correction: {row['human']}")
        lines.append(f"    source: {row['source']}")
        lines.append(f"    why: {row['why']}")
    return "\n".join(lines)
