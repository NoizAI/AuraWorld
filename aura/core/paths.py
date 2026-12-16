"""Resolve project paths and installed assets.

WORLDHARNESS_DATA overrides data_root in configs/paths.json. The default
data directory is output/ under the project root.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Remove parent-directory segments that may be absent in a sandbox. Preserve the virtualenv symlink.
PYTHON_EXECUTABLE = os.path.abspath(sys.executable)
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PACKAGE_ROOT.parent if (PACKAGE_ROOT.parent / "pyproject.toml").is_file() else None
REPO = SOURCE_ROOT or Path.cwd()


def asset_path(*parts: str) -> Path:
    return PACKAGE_ROOT.joinpath("assets", *parts)


def repo_root() -> Path:
    return REPO


def config_path(name: str) -> Path:
    """Use the working project's config, falling back to the installed wheel defaults."""
    path = REPO / "configs" / name
    if path.exists() or SOURCE_ROOT:
        return path
    for prefix in (PACKAGE_ROOT.parent, Path(sys.prefix)):
        installed = prefix / "share" / "auraworld" / name
        if installed.is_file():
            return installed
    return path


def data_root() -> Path:
    value = os.environ.get("WORLDHARNESS_DATA")
    if not value:
        config = config_path("paths.json")
        if config.is_file():
            value = json.loads(config.read_text()).get("data_root")
    path = Path(value) if value else REPO / "output"
    if not path.is_absolute():
        path = REPO / path
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def runs_root() -> Path:
    return data_root() / "runs"


def rounds_root() -> Path:
    return data_root() / "rounds"


def scratch_root() -> Path:
    """Probes, experiments and evidence, subject to the same data-retention rules."""
    return data_root() / "scratch"


def scenes_root() -> Path:
    """Local scene packages, ignored by default except explicit fixtures. WORLDHARNESS_SCENES overrides the root."""
    value = os.environ.get("WORLDHARNESS_SCENES")
    return Path(value).resolve() if value else data_root() / "scenes"


def prompts_root() -> Path:
    """Prompt templates and review base (git-tracked). `WORLDHARNESS_PROMPTS` redirects it for tests."""
    value = os.environ.get("WORLDHARNESS_PROMPTS")
    return Path(value).resolve() if value else asset_path("prompts")


def secrets_root() -> Path:
    return Path(os.environ.get("WORLDHARNESS_SECRETS", REPO / ".secrets"))


def path_roots() -> dict:
    """Resolve named model paths without embedding machine-specific paths in scenes.

    WORLDHARNESS_PATH_ROOTS overrides the path_roots object in configs/paths.json.
    """
    value = os.environ.get("WORLDHARNESS_PATH_ROOTS")
    if value:
        return {name: str(Path(target)) for name, target in json.loads(value).items()}
    config = config_path("paths.json")
    roots = json.loads(config.read_text()).get("path_roots") if config.is_file() else None
    return {name: str(Path(target)) for name, target in (roots or {}).items()}


def resolve_path_root(root: str, path) -> Path:
    """A `path_root`-qualified path: the named root, then the package's relative part."""
    from .records import HarnessError            # imported here: records reads paths at import time
    roots = path_roots()
    if root not in roots:
        raise HarnessError(f"Unknown path_root {root!r}; the machine's configs/paths.json must define it "
                           f"under `path_roots` (currently: {sorted(roots) or 'none'})")
    return Path(roots[root]) / path
