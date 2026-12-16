"""Draft prompt changes from recurring successful repairs.

Count distinct cases and regressions per scene, kind, stage, check and strategy.
A shared generation change also needs evidence across scenes. Reject proposals
targeting review standards. Approval records a decision without applying the diff.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from ...core import HarnessError, artifact, digest, identifier, now, read, require, seal, sealed, sha256_file, \
    write, write_new, write_text
from ...core.chain import read_chain
from ...core.paths import asset_path, data_root, prompts_root, scenes_root
from . import head, log_path
from .summary import clip

SCHEMA = "worldharness-experience-proposal-v1"
DECISIONS = ("APPROVE", "REJECT")

# Only scene prompts and non-review templates can be proposed.
FORBIDDEN_FIELD = re.compile(r"budget|max_|gate|polic|review|check|criteri|standard|threshold", re.I)


def guard(path: str, field: str | None = None) -> str:
    """Return the normalised repo-relative target, or raise when it is not a prompt or scene asset."""
    require(isinstance(path, str) and path and not path.startswith("/") and "\\" not in path,
            f"Proposal target must be a repository-relative path: {path!r}")
    parts = path.split("/")
    require(all(p not in ("", ".", "..") for p in parts), f"Proposal target is not normalised: {path!r}")
    require(path != "prompts/agents/reviewer.md" and not path.startswith("prompts/review/"),
            f"Experience may not change {path}: review standard, red line, budget or engine file")
    if parts[0] == "scenes":
        require(len(parts) == 3, f"Experience may not change {path}: not a scene package file")
        identifier(parts[1])
        require(parts[2] != "review.json",
                f"Experience may not change {path} ({field or 'any field'}): checks, criteria and clarifications "
                "are the review standard")
        require(parts[2] == "prompts.json", f"Experience may only change a scene's prompts.json, not {path}")
    else:
        require(parts[0] == "prompts" and path.endswith(".md"),
                f"Experience may only change prompt templates and scene assets, not {path}")
    require(field is None or not FORBIDDEN_FIELD.search(field),
            f"Experience may not change field {field!r} of {path}: review, budget or gate field")
    return path


def _file(path: str) -> Path:
    parts = path.split("/")
    if parts[0] == "prompts":
        return prompts_root().joinpath(*parts[1:])
    return scenes_root().joinpath(*parts[1:])


def config_path() -> Path:
    return asset_path("configs", "experience-promotion.json")


def load_config(path=None, **overrides) -> dict:
    path = Path(path) if path else config_path()
    config = read(path)
    require(config.get("schema") == "worldharness-experience-promotion-v1", f"Not a promotion config: {path}")
    config = {**config, **overrides}
    require(isinstance(config["min_cases"], int) and config["min_cases"] >= 1, "min_cases must be >= 1")
    require(isinstance(config["regression"]["max_regressions"], int) and config["regression"]["max_regressions"] >= 0,
            "max_regressions must be >= 0")
    return config


def regression(row, check, rules) -> list:
    """Why this line counts as a regression under `check` (empty: it does not)."""
    why = []
    if rules.get("check_still_failing", True) and check in row.get("still_failing", []):
        why.append("check_still_failing")
    if rules.get("introduced_failures", True) and set(row.get("still_failing", [])) - set(row["failing_checks"]):
        why.append("introduced_failures")
    if rules.get("outcome_rework", False) and row.get("outcome") == "REWORK":
        why.append("outcome_rework")
    return why


def groups(rows, config) -> list:
    """Every key seen in the log with its successes, regressions and eligibility."""
    found = {}
    for row in rows:
        if row.get("mode", "production") not in config["modes"]:
            continue
        for check in row["failing_checks"]:
            key = {"scene": row["scene"], "kind": row["kind"], "stage": row["stage"], "check": check,
                   "strategy": row["strategy"]}
            g = found.setdefault(tuple(key.values()), {"key": key, "successes": [], "regressions": []})
            why = regression(row, check, config["regression"])
            if why:
                g["regressions"].append({"id": row["id"], "why": why})
            elif check in row.get("fixed_checks", []):
                g["successes"].append(row)
    result = []
    for g in found.values():
        cases = sorted({(r["sources"]["run"], r["sources"]["case_id"]) for r in g["successes"]})
        g["cases"] = [{"run": run, "case_id": case} for run, case in cases]
        g["eligible"] = len(cases) >= config["min_cases"] \
            and len(g["regressions"]) <= config["regression"]["max_regressions"]
        result.append(g)
    return sorted(result, key=lambda g: tuple(str(v) for v in g["key"].values()))


def _evidence(row) -> dict:
    s = row["sources"]
    return {"experience": row["id"], "seq": row["seq"], "sha256": row["sha256"], "run": s["run"],
            "case_id": s["case_id"], "attempt": s["attempt"], "repair_attempt": s["repair_attempt"],
            "review": s["review"], "repair_review": s["repair_review"],
            "review_result": s.get("review_result"), "repair_review_result": s.get("repair_review_result"),
            "repair_plan": s.get("repair_plan"), "outcome": row["outcome"], "fixed_checks": row["fixed_checks"],
            "feedback": row.get("feedback", "")}


def _sentence(rows, limit) -> str:
    """The proposed wording: the earliest successful correction, as one line (a draft for a person to edit)."""
    first = min(rows, key=lambda r: r["seq"])
    text = " ".join((first.get("feedback") or "").split())
    return clip(text, limit) if text else ""


def _diff(path, before: str, after: str) -> str:
    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                        f"a/{path}", f"b/{path}", n=2))


def draft(path: str, field: str | None, text: str) -> dict:
    """The change of one target as before/after text (in memory only). Raises when the target is forbidden."""
    guard(path, field)
    file = _file(path)
    require(file.is_file(), f"Proposal target does not exist: {path}")
    before = file.read_text()
    if path.endswith(".json"):
        require(field, f"A JSON target needs a field: {path}")
        value = json.loads(before)
        current = value.get(field, "")
        require(isinstance(current, str), f"Field {field} of {path} is not text")
        value[field] = (current.rstrip() + " " + text).strip()
        after = json.dumps(value, indent=1, ensure_ascii=False) + "\n"
    else:
        text = text.replace("{", "{{").replace("}", "}}")      # a template line, not a placeholder
        after = before.rstrip("\n") + "\n" + text + "\n"
    return {"path": path, "field": field, "before_sha256": sha256_file(file), "diff": _diff(path, before, after),
            "append": text}


def _base_checks() -> set:
    base = read(prompts_root() / "review" / "base.json")
    return {*base.get("video_checks", {}), *base.get("image_checks", {})}


def proposals_root(root=None) -> Path:
    return Path(root) if root else data_root() / "proposals"


def _write(folder: Path, record: dict):
    folder.mkdir(parents=True, exist_ok=True)
    write_text(folder / "change.diff", record["target"]["diff"])
    write(folder / "proposal.json", record)


def _record(scope, key, target, evidence, cases, regressions, config, config_sha, log, scenes=None) -> dict:
    pid = "prop-" + digest({"scope": scope, "key": key, "target": {k: target[k] for k in ("path", "field", "append")},
                            "before": target["before_sha256"]})[:16]
    body = {"schema": SCHEMA, "id": pid, "scope": scope, "key": key, "target": target,
            "affected_checks": [key["check"]], "evidence": evidence, "cases": cases, "regressions": regressions,
            "threshold": {"min_cases": config["min_cases"], "regression": config["regression"],
                          "config_sha256": config_sha},
            "log": log, "applied": False, "created_at": now(),
            "note": "Proposal only: not applied. After approval a person commits the change as a new version; "
                    "frozen runs keep their copies."}
    if scenes:
        body["scenes"] = scenes
        body["needs_generalization"] = True
    return seal(body)


def propose(config=None, *, path=None, root=None) -> dict:
    """Write a proposal for every eligible key not proposed yet. Returns created / existing / skipped.

    `config` is a loaded config dict or a path (default `aura/assets/configs/experience-promotion.json`)."""
    cfg = config if isinstance(config, dict) else load_config(config)
    config_sha = digest(cfg)
    rows = read_chain(log_path(path))
    log = head(path)
    root = proposals_root(root)
    out = {"created": [], "existing": [], "skipped": []}
    eligible = []
    for g in groups(rows, cfg):
        if not g["eligible"]:
            out["skipped"].append({"key": g["key"], "cases": len(g["cases"]), "regressions": g["regressions"],
                                   "reason": "regressions" if len(g["regressions"]) >
                                   cfg["regression"]["max_regressions"] else "below min_cases"})
            continue
        eligible.append(g)
    drafts = []
    for g in eligible:
        text = _sentence(g["successes"], cfg["text_limit"])
        target_path = f"scenes/{g['key']['scene']}/prompts.json"
        if not text or not _file(target_path).is_file():
            out["skipped"].append({"key": g["key"], "reason": "no correction text" if not text
                                   else "scene package not found"})
            continue
        target = draft(target_path, cfg["scene_field"], text)
        drafts.append(_record("scene", g["key"], target, [_evidence(r) for r in g["successes"]], g["cases"],
                              g["regressions"], cfg, config_sha, log))
    # Generic: the same (kind, stage, base check, strategy) eligible in enough scenes.
    generic = cfg.get("generic") or {}
    base = _base_checks() if generic else set()
    across = {}
    for g in eligible:
        k = g["key"]
        if k["check"] in base and k["stage"] in generic.get("templates", {}):
            across.setdefault((k["kind"], k["stage"], k["check"], k["strategy"]), []).append(g)
    for (kind, stage, check, strategy), members in sorted(across.items(), key=lambda i: tuple(map(str, i[0]))):
        if len({m["key"]["scene"] for m in members}) < generic.get("min_scenes", 2):
            continue
        successes = [r for m in members for r in m["successes"]]
        text = _sentence(successes, cfg["text_limit"])
        if not text:
            continue
        target = draft(f"prompts/{generic['templates'][stage]}.md", None, text)
        key = {"scene": None, "kind": kind, "stage": stage, "check": check, "strategy": strategy}
        drafts.append(_record("generic", key, target, [_evidence(r) for r in successes],
                              [c for m in members for c in m["cases"]], [r for m in members for r in m["regressions"]],
                              cfg, config_sha, log, scenes=sorted(m["key"]["scene"] for m in members)))
    for record in drafts:
        folder = root / record["id"]
        if (folder / "proposal.json").is_file():
            out["existing"].append(record["id"])
            continue
        _write(folder, record)
        out["created"].append(record["id"])
    return out


def _folder(pid, root=None) -> Path:
    require(isinstance(pid, str) and pid.startswith("prop-"), f"Not a proposal id: {pid!r}")
    return proposals_root(root) / identifier(pid)


def get(pid, root=None) -> dict:
    folder = _folder(pid, root)
    require((folder / "proposal.json").is_file(), f"No proposal {pid}")
    record = sealed(read(folder / "proposal.json"))
    decision = read(folder / "decision.json") if (folder / "decision.json").is_file() else None
    file = _file(record["target"]["path"])
    current = sha256_file(file) if file.is_file() else None
    return {**record, "decision": decision,
            "target_changed_since_proposal": current != record["target"]["before_sha256"]}


def entries(root=None) -> list:
    root = proposals_root(root)
    if not root.is_dir():
        return []
    return [get(p.name, root) for p in sorted(root.iterdir()) if p.name.startswith("prop-")
            and (p / "proposal.json").is_file()]


def summary(record) -> dict:
    d = record.get("decision")
    return {"id": record["id"], "scope": record["scope"], "key": record["key"], "target": record["target"]["path"],
            "field": record["target"]["field"], "cases": len(record["cases"]), "sha256": record["sha256"],
            "status": d["decision"] if d else "PENDING"}


def decide(pid, decision, *, actor, evidence, shown_sha256, root=None) -> dict:
    """Record the actual answer to a proposal. Changes no rule file; one decision per proposal."""
    require(decision in DECISIONS, f"Decision must be one of {DECISIONS}")
    require(isinstance(actor, str) and actor.strip() and isinstance(evidence, str) and evidence.strip(),
            "A proposal decision needs the actual answer text and actor")
    folder = _folder(pid, root)
    require((folder / "proposal.json").is_file(), f"No proposal {pid}")
    record = sealed(read(folder / "proposal.json"))
    require(shown_sha256 == record["sha256"], "The proposal shown is not this version; show it again")
    guard(record["target"]["path"], record["target"]["field"])
    require(not (folder / "decision.json").exists(), f"Proposal {pid} is already decided")
    body = seal({"schema": SCHEMA + "-decision", "proposal": pid, "decision": decision, "actor": actor,
                 "evidence": evidence, "at": now(), "proposal_binding": artifact(folder / "proposal.json", folder),
                 "proposal_sha256": record["sha256"], "applied": False,
                 "note": "Records the answer only; the change is committed by a person as a new version."})
    try:
        write_new(folder / "decision.json", body)
    except FileExistsError as error:
        raise HarnessError(f"Proposal {pid} is already decided") from error
    return body


def playbook(scene_id, root=None) -> dict:
    """Draft a scene playbook from approved proposals, under output/proposals/playbooks/ (never scenes/)."""
    identifier(scene_id)
    approved = [r for r in entries(root) if r["decision"] and r["decision"]["decision"] == "APPROVE"
                and (r["key"]["scene"] == scene_id or scene_id in r.get("scenes", []))]
    require(approved, f"No approved proposals for scene {scene_id}")
    lines = [f"# Playbook draft: {scene_id}", "",
             "Draft from approved experience proposals. Not committed: a person reviews it and commits it to the "
             "scene package. Observed repairs, not review criteria.", ""]
    for r in sorted(approved, key=lambda r: r["id"]):
        k, d = r["key"], r["decision"]
        lines += [f"## {k['stage']} · {k['check']} · {k['kind']} · strategy {k['strategy']}", "",
                  r["target"]["append"], "",
                  f"- proposal `{r['id']}` ({r['scope']}, target `{r['target']['path']}`), "
                  f"{len(r['cases'])} cases, experience {', '.join(e['experience'] for e in r['evidence'])}",
                  f"- approved by {d['actor']} at {d['at']}: \"{d['evidence']}\"", ""]
    text = "\n".join(lines)
    version = digest({"scene": scene_id, "proposals": [[r["id"], r["decision"]["sha256"]] for r in approved]})[:16]
    folder = proposals_root(root) / "playbooks" / scene_id
    write_text(folder / f"playbook-{version}.md", text)
    record = seal({"schema": SCHEMA + "-playbook", "scene": scene_id, "version": version,
                   "proposals": [{"id": r["id"], "sha256": r["sha256"], "decision": r["decision"]["sha256"]}
                                 for r in approved],
                   "markdown": artifact(folder / f"playbook-{version}.md", folder), "at": now()})
    write(folder / f"playbook-{version}.json", record)
    return record
