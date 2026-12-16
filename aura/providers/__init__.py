"""Load provider settings and dispatch video and image requests.

Agent roles inherit the configured Codex defaults. Relative video model
paths resolve from the project root. Fixture outputs are non-exportable.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..core import require
from ..core.paths import config_path, repo_root

KINDS = {"VIDEO": ("h3", "fixture"), "IMAGE": ("image_api", "fixture")}


def load(path=None, *, require_models=True) -> dict:
    path = Path(path) if path else config_path("providers.json")
    require(path.is_file(), f"Provider configuration not found: {path}")
    config = json.loads(path.read_text())
    if defaults := config.pop("codex", None):
        for role, overrides in config["agents"].items():
            settings = {**defaults, **overrides}
            settings["sandbox"] = {**defaults.get("sandbox", {}), **overrides.get("sandbox", {})}
            if require_models:
                require(str(settings.get("model") or "").strip(), f"Set codex.model or agents.{role}.model in {path}")
            config["agents"][role] = settings
    video = config.get("video", {})
    for key in ("model_dir", "processor"):
        if video.get(key) and not Path(video[key]).is_absolute():
            video[key] = str((repo_root() / video[key]).resolve())
    return config


def require_image(config: dict) -> None:
    """Reject missing image settings before reserving a paid call."""
    section = config.get("image") or {}
    if section.get("kind") == "fixture":
        return
    require(section.get("kind") == "image_api", "Configure an image_api provider for this operation")
    from .gpt_image import environment_ok
    problems = environment_ok(section)["problems"]
    require(not problems, "; ".join(problems))


def dispatch(stage: str, request: dict, folder: Path, config: dict) -> dict:
    section = config["video" if stage == "VIDEO" else "image"]
    kind = section.get("kind")
    require(kind in KINDS[stage], f"Unsupported {stage} provider kind: {kind}")
    if stage == "VIDEO":
        from . import h3
        return h3.fixture(request, folder, section) if kind == "fixture" else h3.generate(request, folder, section)
    from . import gpt_image
    return gpt_image.fixture(request, folder, section) if kind == "fixture" else gpt_image.generate(request, folder, section)
