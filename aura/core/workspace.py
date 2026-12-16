"""Manage detached worktrees for runs pinned to a Git commit.

The workspace ledger stays outside the checkout so local edits remain
visible to inventory and reclamation checks.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import append_line, now, read_lines, require
from .paths import SOURCE_ROOT, data_root

LEDGER = "workspace.jsonl"


def _checkout(root):
    root = root or SOURCE_ROOT
    require(root is not None and (root / ".git").exists(), "Workspace commands require a source checkout")
    return root


def worktrees_root(root: Path | None = None) -> Path:
    return _checkout(root) / ".worktrees" / "runtime"


def ledger_path() -> Path:
    return data_root() / "workspaces" / LEDGER


def head(root: Path | None = None) -> str:
    root = _checkout(root)
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def _git(root: Path, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def create(commit=None, *, path=None, root=None):
    """Create or reuse `.worktrees/runtime/<commit>` (a detached checkout of `commit`)."""
    root = _checkout(root)
    require(path or commit, "Give a commit, or a path with --path")
    if path:
        target = Path(path).expanduser().resolve()
        require(not target.exists(), f"Path exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        result = _git(root, "worktree", "add", "--detach", str(target), commit or "HEAD")
        require(result.returncode == 0, f"git worktree add failed: {result.stderr.strip()}")
        return target
    commit = commit or head(root)
    target = worktrees_root(root) / commit
    if (target / ".git").exists():
        return target                       # same commit: one shared checkout, reused
    require(not target.exists(), f"Checkout exists but is not a worktree: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    result = _git(root, "worktree", "add", "--detach", str(target), commit)
    require(result.returncode == 0, f"git worktree add failed for {commit}: {result.stderr.strip()}")
    append_line(ledger_path(), {"at": now(), "commit": commit, "path": str(target), "action": "create"})
    return target


def _checked_out(root=None):
    root = _checkout(root)
    result = _git(root, "worktree", "list", "--porcelain")
    require(result.returncode == 0, f"git worktree list failed: {result.stderr.strip()}")
    rows, current = [], {}
    for line in result.stdout.splitlines():
        if line.startswith("worktree "):
            current = {"path": line.split(" ", 1)[1]}
        elif line.startswith("HEAD "):
            current["commit"] = line.split(" ", 1)[1]
        elif line == "detached":
            current["detached"] = True
        elif line == "" and current:
            rows.append(current)
            current = {}
    if current:
        rows.append(current)
    return rows


def _managed_paths(root):
    """Only recorded runtime checkouts qualify for implicit selection."""
    runtime = worktrees_root(root.resolve())
    paths = set()
    for entry in read_lines(ledger_path()):
        # A symlink replacing a recorded checkout must never transfer ownership.
        path = Path(entry["path"]).absolute()
        if entry["action"] == "create" and path.is_relative_to(runtime) and path == path.resolve():
            paths.add(path)
        elif entry["action"] == "reclaim":
            paths.discard(path)
    return paths


def _references():
    """Execution commits recorded by runs, rounds, controllers and datasets, with their path."""
    root = data_root()
    refs = {}
    patterns = ("runs/*/run.json", "rounds/*/round.json", "controllers/*/controller.json",
                "training/minimax-h3/*/experiment.json")
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            try:
                value = json.loads(path.read_text())
            except Exception:  # noqa: BLE001 - a partial file is not a reference
                continue
            git = value.get("git") or {}
            commit = git.get("commit") or value.get("execution_commit")
            if commit:
                refs.setdefault(commit, []).append(str(path.relative_to(root)))
    return refs


def inventory(root=None, *, referenced=None) -> dict:
    """List managed runtime checkouts and their references."""
    root = _checkout(root)
    refs = _references() if referenced is None else referenced
    managed = _managed_paths(root)
    rows = []
    for row in _checked_out(root):
        path = Path(row["path"])
        if not row.get("detached") or path not in managed or path == root.resolve():
            continue
        dirty = _git(path, "status", "--porcelain").stdout.strip()
        commit = row.get("commit", "")
        rows.append({"path": str(path), "commit": commit, "used_by": refs.get(commit, []),
                     "uncommitted": bool(dirty), "exists": path.is_dir()})
    known = {r["commit"] for r in rows}
    return {"root": str(worktrees_root(root)), "checkouts": rows,
            "referenced_commits": sorted(set(refs) - known),
            "note": "inventory lists only; nothing is deleted here"}


def reclaim(commit=None, *, path=None, all_free=False, force=False, root=None, referenced=None):
    """Remove managed worktrees or one explicitly named checkout through Git."""
    root = _checkout(root).resolve()
    require(path or commit or all_free, "Reclaim one checkout (commit or --path) or all free ones (--all-free)")
    refs = _references() if referenced is None else referenced
    requested = Path(path).expanduser().resolve() if path else None
    managed = _managed_paths(root) if not requested else set()
    removed, kept = [], []
    # Git lists the primary worktree first, even when invoked from a linked checkout.
    for row in _checked_out(root)[1:]:
        target = Path(row["path"])
        if root.is_relative_to(target) or Path.cwd().is_relative_to(target):
            continue
        if requested:
            if target != requested:
                continue
        elif not row.get("detached") or target not in managed:
            continue
        elif commit and commit not in (row["commit"], target.name):
            continue
        users = refs.get(row["commit"], [])
        if users and not force:
            kept.append({"path": str(target), "reason": "in use", "used_by": users})
            continue
        status = _git(target, "status", "--porcelain")
        if status.returncode:
            kept.append({"path": str(target), "reason": f"git status failed: {status.stderr.strip()}"})
            continue
        dirty = status.stdout.strip()
        if dirty and not force:
            kept.append({"path": str(target), "reason": "uncommitted or untracked files",
                         "files": dirty.splitlines()[:20]})
            continue
        flags = ["--force"] if force else []
        result = _git(root, "worktree", "remove", *flags, str(target))
        if result.returncode:
            kept.append({"path": str(target), "reason": f"git worktree remove failed: {result.stderr.strip()}"})
            continue
        removed.append({"path": str(target), "commit": row["commit"]})
        append_line(ledger_path(), {"at": now(), "commit": row["commit"], "path": str(target),
                                    "action": "reclaim", "used_by": users})
    return {"removed": removed, "kept": kept}
