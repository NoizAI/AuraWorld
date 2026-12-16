"""Record completed repairs in a hash chain and retrieve examples for the proposer.

Match scene, mode, stage, kind and failing checks, then rank by success and recency.
Bind the log position for replay. Independent reviewers never receive this context.
"""
from __future__ import annotations

import difflib
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from ...core import artifact, now, read, seal, write
from ...core.chain import GENESIS, append_chained, read_chain
from ...core.paths import data_root
from .summary import SUMMARY_LIMIT, clip, summarize_previous

SCHEMA = "worldharness-experience-v1"
DIFF_LIMIT = 4000          # characters of prompt diff kept in a record
FEEDBACK_LIMIT = 1200      # characters of correction kept in a record
PROMPT_LIMIT = 1800        # characters of the experience block in a repair prompt
DEFAULT_K = 3
HEADER = "Experience from earlier repairs"


def log_path(path=None) -> Path:
    return Path(path) if path else data_root() / "experience" / "experience.jsonl"


def head(path=None) -> dict:
    """The log state a retrieval saw: number of lines and the last line's hash."""
    rows = read_chain(log_path(path))
    return {"lines": len(rows), "sha256": rows[-1]["sha256"] if rows else GENESIS}


def _failing(result) -> list:
    return sorted(k for k, v in result.get("checks", {}).items() if v == "REWORK")


def _error_types(result) -> list:
    """Error-type ids named by the review result."""
    value = result.get("error_types") or []
    if isinstance(value, dict):
        value = [k for k, v in value.items() if v not in (False, None, "PASS")]
    return sorted({v if isinstance(v, str) else v.get("type", "") for v in value} - {""})


def _diff(before: str, after: str) -> str:
    lines = difflib.unified_diff(before.splitlines(), after.splitlines(), "previous", "next", lineterm="", n=1)
    return clip("\n".join(lines), DIFF_LIMIT)


def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode()).hexdigest()


def observed(run, case_id, before, after) -> dict | None:
    """The experience of one REWORK `before` -> repaired `after` -> reviewed pair, or None if incomplete."""
    if before.get("status") != "REWORK" or not before.get("review") or not after.get("review") \
            or after.get("status") not in ("PASS", "REWORK") or after.get("strategy", "initial") == "initial":
        return None
    root = run.root
    first = read(root / "reviews" / before["review"] / "result.json")
    second = read(root / "reviews" / after["review"] / "result.json")
    request = read(root / after["request"]["path"])
    case = run.case(case_id)
    failing, still = _failing(first), _failing(second)
    repair = root / "repairs" / f"{case_id}-{before['id']}"
    used = read(repair / "experience.json")["used"] if (repair / "experience.json").is_file() else []
    sources = {"run": run.config["id"], "case_id": case_id, "attempt": before["id"], "repair_attempt": after["id"],
               "review": before["review"], "repair_review": after["review"],
               "review_result": artifact(root / "reviews" / before["review"] / "result.json", root),
               "repair_review_result": artifact(root / "reviews" / after["review"] / "result.json", root),
               "repair_plan": artifact(repair / "plan.json", root) if (repair / "plan.json").is_file() else None}
    key = {k: sources[k] for k in ("run", "case_id", "attempt", "repair_attempt", "repair_review")}
    return {"schema": SCHEMA, "id": "exp-" + hashlib.sha256(repr(sorted(key.items())).encode()).hexdigest()[:16],
            "scene": run.config["scene"]["scene_id"], "mode": run.config.get("mode", "production"),
            "kind": case.get("kind"), "kinds": sorted({case.get("kind"), *case.get("kinds", [])} - {None}),
            "stage": before.get("stage", "VIDEO"), "policy": run.config.get("policy", {}).get("id"),
            "failing_checks": failing, "error_types": _error_types(first),
            "strategy": after["strategy"], "feedback": clip(request.get("feedback", ""), FEEDBACK_LIMIT),
            "prompt_diff": _diff(before.get("prompt", ""), after.get("prompt", "")),
            "prompt_sha256": {"before": _sha(before.get("prompt", "")), "after": _sha(after.get("prompt", ""))},
            "outcome": after["status"], "fixed_checks": sorted(set(failing) - set(still)),
            "still_failing": still, "experience_used": used, "sources": sources, "recorded_at": now()}


def record_run(run, path=None) -> list:
    """Record every completed REWORK -> repair -> review of `run` not yet in the log. Returns the new lines."""
    path = log_path(path)
    known = {row["id"] for row in read_chain(path)}
    added = []
    for case_id, row in sorted(run.store.snapshot()["cases"].items()):
        videos = [a for a in row["attempts"] if a.get("stage") == "VIDEO"]
        for before, after in zip(videos, videos[1:]):
            entry = observed(run, case_id, before, after)
            if entry and entry["id"] not in known:
                added.append(append_chained(path, entry, key="id"))
                known.add(entry["id"])
    return added


def score(row, checks) -> float:
    """Share of the asked failing checks that this repair fixed."""
    asked = set(row["failing_checks"]) & set(checks)
    return len(asked & set(row["fixed_checks"])) / len(asked) if asked else 0.0


def retrieve(scene, kind, stage, checks, k=DEFAULT_K, *, mode="production", path=None, upto=None) -> list:
    """The top `k` experiences for these keys, best first. `upto` replays the log as it was at that many lines."""
    rows = read_chain(log_path(path))
    if upto is not None:
        rows = rows[:upto]
    checks = set(checks)
    hits = [r for r in rows if r["scene"] == scene and r["stage"] == stage and r.get("mode") == mode
            and (kind is None or kind in r["kinds"] or r["kind"] == kind)
            and checks & set(r["failing_checks"])]
    hits.sort(key=lambda r: (-score(r, checks), -r["seq"]))
    return [{**r, "score": round(score(r, checks), 4)} for r in hits[:k]]


def prompt_block(rows, limit=PROMPT_LIMIT) -> str:
    """Retrieved experience as producer context (empty when nothing matched)."""
    if not rows:
        return ""
    lines = [f"{HEADER} (same scene and stage, overlapping failing checks; observed results, not rules):"]
    per = max((limit - len(lines[0])) // len(rows) - 1, 80)
    for r in rows:
        result = r["outcome"] if r["outcome"] == "PASS" else "still REWORK"
        text = (f"- [{r['id']}] kind {r['kind']}; failed {', '.join(r['failing_checks'])}; strategy {r['strategy']}; "
                f"result {result}, fixed {', '.join(r['fixed_checks']) or 'none'}; correction: ")
        lines.append(text + clip(r["feedback"] or "(none)", max(per - len(text), 40)))
    return "\n".join(lines)


@dataclass
class RepairContext:
    text: str
    used: list = field(default_factory=list)
    query: dict = field(default_factory=dict)
    log_head: dict = field(default_factory=dict)

    def save(self, folder: Path, prompt: str):
        """Record which experience lines went into the proposer's prompt (replayable with `log_head`)."""
        write(Path(folder) / "experience.json",
              seal({"schema": SCHEMA + "-use", "used": self.used, "query": self.query, "log": self.log_head,
                    "prompt_sha256": _sha(prompt), "at": now()}))


def repair_context(run, case_id, attempt, result, failing, *, k=DEFAULT_K, path=None) -> RepairContext:
    """Summary of the reviewed attempt plus retrieved experience, for the repair proposer."""
    record_run(run, path)
    request = read(run.root / attempt["request"]["path"]) if attempt.get("request") else {}
    summary = summarize_previous(failing, result.get("observations", ""), attempt.get("prompt", ""),
                                 feedback=request.get("feedback", ""), strategy=attempt.get("strategy", ""),
                                 limit=SUMMARY_LIMIT)
    case = run.case(case_id)
    query = {"scene": run.config["scene"]["scene_id"], "kind": case.get("kind"),
             "stage": attempt.get("stage", "VIDEO"), "checks": list(failing), "k": k,
             "mode": run.config.get("mode", "production")}
    log_head = head(path)
    rows = retrieve(query["scene"], query["kind"], query["stage"], failing, k, mode=query["mode"], path=path,
                    upto=log_head["lines"])
    block = prompt_block(rows)
    return RepairContext(text=summary + ("\n" + block if block else ""), used=[r["id"] for r in rows],
                         query=query, log_head=log_head)
