"""Record the engine source digest and the Git identity of a source checkout."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .paths import PACKAGE_ROOT, SOURCE_ROOT
from .records import artifact, digest, sha256_file

SOURCE_DIR = Path("aura")
PRIVATE_FILES = {"auth.json", "credentials.json", "secrets.json"}
SOURCE_SUFFIXES = {".py", ".json", ".md", ".html", ".css", ".js", ".patch", ".txt", ".threejs"}


def private_file(path: Path) -> bool:
    """Keep credentials and machine-local overrides out of portable snapshots."""
    name = path.name.lower()
    return name.startswith(".") or name.endswith((".local.json", ".env", ".key", ".pem", ".p12")) or name in PRIVATE_FILES


def source_entries(root: Path | None = None):
    """Freeze engine code and bundled assets without copying local secrets or caches."""
    package = root / SOURCE_DIR if root is not None else PACKAGE_ROOT
    for path in sorted(package.rglob("*")):
        relative = path.relative_to(package)
        if path.suffix not in SOURCE_SUFFIXES or private_file(path):
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
            continue
        if not path.is_symlink() and path.is_file():
            yield SOURCE_DIR / relative, path


def freeze_source(target: Path, *, relative_to: Path | None = None) -> dict:
    """Copy the same engine files covered by the source digest and bind each frozen copy."""
    root = (relative_to or target).resolve()
    files = {}
    for relative, source in source_entries():
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        binding = artifact(dest)
        binding["path"] = str(Path(binding["path"]).relative_to(root))
        files[str(relative)] = binding
    return files


def source_digest(root: Path | None = None) -> str:
    return digest({str(relative): sha256_file(path) for relative, path in source_entries(root)})


def scene_digest(scene_dir: Path) -> str:
    return digest(
        {
            str(p.relative_to(scene_dir)): sha256_file(p)
            for p in sorted(scene_dir.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and "examples" not in p.parts
        }
    )


def git_manifest(root: Path | None = None) -> dict:
    checkout = root or SOURCE_ROOT
    commit, dirty = None, None
    if checkout is not None and (checkout / ".git").exists():
        try:
            git = ["git", "-C", str(checkout)]
            commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
            dirty = bool(
                subprocess.check_output(
                    [*git, "status", "--porcelain", "--", str(SOURCE_DIR)], text=True, stderr=subprocess.DEVNULL
                ).strip()
            )
        except (OSError, subprocess.CalledProcessError):
            commit, dirty = None, None
    return {"commit": commit, "dirty": dirty, "source_digest": source_digest(root)}
