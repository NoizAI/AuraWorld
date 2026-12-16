"""Prune reproducible media from unused, superseded build revisions.

Record digests before removal so verification can distinguish intentionally
pruned files from missing evidence. Keep scene sources, reviews and call records.
"""
from __future__ import annotations

import json
import re
import shutil
from contextlib import nullcontext
from pathlib import Path

from ...core import append_line, now, read, read_lines, require, seal, sealed, sha256_file
from ...core.paths import data_root

BASIS = "Retain accepted world revisions and prune only regenerable media from superseded failed revisions."
MEDIA = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm", ".npy", ".npz")
CACHES = ("cache", "__pycache__")
HISTORY_SCHEMA = "worldharness-world-history-v1"
PRUNED = "pruned by exception, hash in history"


def history_path(build) -> Path:
    return build.root / "history.jsonl"


def history(build) -> list:
    """The build's history, each line seal-checked and chained to the previous one."""
    lines = read_lines(history_path(build))
    previous = None
    for line in lines:
        sealed(line)
        require(line.get("previous") == previous, f"history.jsonl chain broken at {line.get('at')}")
        previous = line["sha256"]
    return lines


def _append(build, record):
    lines = history(build)
    line = seal({"schema": HISTORY_SCHEMA, "world": build.config["id"], "at": now(),
                 "previous": lines[-1]["sha256"] if lines else None, **record})
    append_line(history_path(build), line)
    return line


# ------------------------------------------------------------- checks

def references(build, rev) -> list:
    """Every run, round or dataset file under the data root that mentions this revision."""
    mention = re.compile(re.escape(f"worlds/{build.config['id']}/revisions/{rev}") + r"(?![A-Za-z0-9_.-])")
    root = data_root()
    candidates = []
    for pattern in ("runs/*/run.json", "runs/*/state.json", "runs/*/inputs/scene/provenance.json",
                    "rounds/*/round.json", "rounds/*/state.json", "rounds/*/plan.json",
                    "datasets/*/manifest.json", "datasets/*/spec.json"):
        candidates += sorted(root.glob(pattern))
    found = []
    for path in candidates:
        text = path.read_text(errors="replace")
        hit = bool(mention.search(text))
        if not hit and path.name == "provenance.json":
            value = json.loads(text)
            hit = value.get("build") == build.config["id"] and value.get("revision") == rev
        if hit:
            found.append(str(path.relative_to(root)))
    return found


def checks(build, rev, state=None) -> dict:
    """The five preconditions for one revision, each with its evidence."""
    state = state or build.store.snapshot()
    ids = [r["id"] for r in state["revisions"]]
    require(rev in ids, f"Unknown revision {rev} of world {build.config['id']}")
    record = state["revisions"][ids.index(rev)]
    accepted = state.get("accepted")
    audited = {r.get("audit_of") for r in state["revisions"] if r["id"] == accepted} - {None}
    calls = {k: c for name in ("calls", "agent_calls") for k, c in state.get(name, {}).items()
             if c.get("attempt") == rev}
    open_calls = sorted(k for k, c in calls.items() if c["status"] in ("INTENT", "RUNNING", "UNCERTAIN"))
    refs = references(build, rev)
    return {
        "newer": {"ok": ids.index(rev) < len(ids) - 1, "latest": ids[-1]},
        "preview": {"ok": not state.get("preview_decision") and not state.get("published")
                    and not state.get("promoted"),
                    "decision": state.get("preview_decision"), "promoted": state.get("promoted")
                    or state.get("published")},
        "failed": {"ok": rev != accepted and rev not in audited and record.get("stage") != "REFERENCE",
                   "status": record.get("status"), "stage": record.get("stage"), "accepted": accepted},
        "settled": {"ok": not open_calls, "open_calls": open_calls},
        "unused": {"ok": not refs, "references": refs},
    }


def _regenerable(folder: Path) -> list:
    return sorted(p for p in folder.rglob("*") if p.is_file() and not p.is_symlink()
                  and (p.suffix.lower() in MEDIA or any(part in CACHES for part in p.relative_to(folder).parts)))


def candidates(build) -> dict:
    """{revision: checks} for every revision of the build (nothing is changed)."""
    state = build.store.snapshot()
    return {r["id"]: checks(build, r["id"], state) for r in state["revisions"]}


# -------------------------------------------------------------- prune

def prune(build, *, actor, revisions=None, dry_run=False) -> dict:
    """Remove the regenerable media of failed, unused revisions; record everything first.

    Refuses as a whole once the build has a preview decision. With `revisions`, every
    named revision must pass every check (no partial runs on a refused request).
    """
    require(actor, "Pruning needs the actor who asked for it")
    require(build.root.parent.resolve() == (data_root() / "worlds").resolve(),
            "Prune only builds under the data root's worlds/ (references are checked there)")
    report = {"world": build.config["id"], "pruned": {}, "kept": {}, "dry_run": dry_run}
    with (nullcontext(build.store.snapshot()) if dry_run else build.store.transaction()) as state:
        require(not state.get("preview_decision") and not state.get("promoted") and not state.get("published"),
                "This world passed the preview gate; its revisions are provenance and are never pruned")
        named = revisions or [r["id"] for r in state["revisions"]]
        for rev in named:
            result = checks(build, rev, state)
            failing = sorted(k for k, v in result.items() if not v["ok"])
            if failing:
                require(not revisions, f"{rev} cannot be pruned: {failing} ({result})")
                report["kept"][rev] = failing
                continue
            folder = build.root / "revisions" / rev
            files = _regenerable(folder)
            deleted = [{"path": str(p.relative_to(build.root)), "size_bytes": p.stat().st_size,
                        "sha256": sha256_file(p)} for p in files]
            if not deleted:
                report["kept"][rev] = ["nothing regenerable left"]
                continue
            report["pruned"][rev] = {"files": len(deleted), "bytes": sum(d["size_bytes"] for d in deleted)}
            if dry_run:
                continue
            record = state["revisions"][[r["id"] for r in state["revisions"]].index(rev)]
            review = None
            if record.get("audit"):
                result_file = read(build.root / record["audit"]["path"])
                review = {k: result_file.get(k) for k in ("status", "problems", "warnings", "align", "verdict")}
            calls = {k: {f: c.get(f) for f in ("stage", "status", "receipt", "intent_at", "settled_at")}
                     for name in ("calls", "agent_calls") for k, c in state.get(name, {}).items()
                     if c.get("attempt") == rev}
            line = _append(build, {"kind": "prune", "revision": rev, "actor": actor, "basis": BASIS,
                                   "checks": result, "revision_record": record, "review": review, "calls": calls,
                                   "deleted": deleted})
            for path in files:
                path.unlink()
            for directory in sorted((p for p in folder.rglob("*") if p.is_dir()), reverse=True):
                if directory.name in CACHES and not any(directory.iterdir()):
                    shutil.rmtree(directory)
            record["pruned"] = {"at": line["at"], "history_sha256": line["sha256"], "files": len(deleted)}
            build.store.event(state, "PRUNE", revision=rev, actor=actor, files=len(deleted),
                              history_sha256=line["sha256"])
    return report


# ------------------------------------------------------------- verify

def _bindings(value, where):
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str) and len(value["sha256"]) == 64:
            yield where, value
        for key, item in value.items():
            yield from _bindings(item, f"{where}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _bindings(item, f"{where}[{i}]")


def _binding_path(root, record_name, record, binding):
    """Resolve older handoff inputs in their declared workspace, without rewriting records."""
    path = Path(binding["path"])
    if record_name.endswith("/handoff.json") and not path.is_absolute() and record.get("workspace"):
        inputs = {**record.get("inherited_files", {}), **record.get("references", {})}
        if inputs.get(str(path)) == binding:
            require(".." not in path.parts, "Handoff input escapes the workspace")
            # A previous delivery can retain the original input after the new workspace is edited.
            prior = record.get("inherited_from")
            if prior:
                saved = (root / "revisions" / prior / "session" / path).resolve()
                require(saved.is_relative_to(root), "Handoff inherited source escapes the build")
                if saved.is_file() and sha256_file(saved) == binding["sha256"]:
                    return saved, True
            workspace = Path(record["workspace"])
            require(workspace.is_absolute(), "Handoff workspace must be absolute")
            return (workspace / path).resolve(), True
    return (path if path.is_absolute() else root / path).resolve(), False


def verify(build) -> dict:
    """Check every file binding of the build (state, ledger, records) against bytes or history.

    A binding whose file was pruned is reported as PRUNED when history.jsonl holds the same
    path and SHA-256; a missing or changed file without such a record is an error.
    """
    root = build.root.resolve()
    pruned = {}
    for line in history(build):
        for d in line.get("deleted", []):
            pruned[(str((root / d["path"]).resolve()), d["sha256"])] = line["sha256"]
    sources = []
    for path in sorted(root.rglob("*.json")):
        try:
            sources.append((str(path.relative_to(root)), read(path)))
        except Exception:  # noqa: BLE001 - agent stdout dumps etc. are not records
            continue
    report = {"world": build.config["id"], "ok": True, "verified": 0, "pruned": [], "errors": [],
              "history_lines": len(read_lines(history_path(build)))}
    seen = set()
    for name, value in sources:
        for where, binding in _bindings(value, name):
            path, required = _binding_path(root, name, value, binding)
            key = (str(path), binding["sha256"])
            if key in seen:
                continue
            seen.add(key)
            if path.is_file():
                if sha256_file(path) == binding["sha256"]:
                    report["verified"] += 1
                elif key in pruned:
                    report["errors"].append(f"{where}: {path} pruned but reappeared with other bytes")
                else:
                    report["errors"].append(f"{where}: {path} changed")
            elif key in pruned:
                report["pruned"].append({"path": str(path), "sha256": binding["sha256"], "status": PRUNED,
                                         "history": pruned[key]})
            elif required or path.is_relative_to(root):
                report["errors"].append(f"{where}: {path} is missing and not recorded in history")
    state = build.store.snapshot()
    for name in ("calls", "agent_calls"):
        for call_id, call in state.get(name, {}).items():
            if call["status"] in ("SUCCEEDED", "FAILED") and not call.get("reconciled") \
                    and Path(call["folder"]).is_dir() and not (Path(call["folder"]) / "send-intent.json").is_file():
                report["errors"].append(f"{name}.{call_id}: send intent is missing")
    report["ok"] = not report["errors"]
    return report
