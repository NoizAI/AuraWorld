"""Build a scene from an image and promote the accepted revision after visual approval."""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from ...core import Store, artifact, now, read, require, write
from ...core import ledger
from ...core.paths import data_root


def builds_root() -> Path:
    return data_root() / "worlds"


def open_build(build_id_or_path):
    """Open the stored build by ID or absolute path."""
    path = Path(build_id_or_path)
    root = path if path.is_absolute() else builds_root() / str(build_id_or_path)
    route = read(root / "build.json").get("route")
    require(route in ("program", "program-js"),
            f"{root.name} uses an unsupported scene build route")
    from .loop import ProgramBuild
    return ProgramBuild(root)


def source_image(build, providers):
    """SOURCE of a world build: copy the given image, or generate it once from the prompt.

    The image call is charged at intent in the build's own ledger and never retried; a lost
    response leaves it UNCERTAIN.
    """
    src = build.config["source"]
    (build.root / "source").mkdir(exist_ok=True)
    if src.get("image"):
        with Image.open(src["image"]) as image:
            image.convert("RGB").save(build.reference)
    else:
        from ... import providers as registry
        from ...prompting import scene_image_prompt
        registry.require_image(providers)
        prompt = src["prompt"] if isinstance(src["prompt"], str) else scene_image_prompt(**src["prompt"])
        folder = build.root / "calls" / "image-source"
        folder.mkdir(parents=True, exist_ok=True)
        request = {"schema": "worldharness-image-request-v1", "mode": "generate", "prompt": prompt,
                   "size": src.get("size", "1536x1024")}
        write(folder / "request.json", request)
        with build.store.transaction() as state:
            ledger.reserve(state, "image-source", case_id=None, stage="IMAGE", attempt="source",
                           limit=build.config["budgets"]["max_image_calls"], folder=folder,
                           request_binding=artifact(folder / "request.json", build.root))
        try:
            receipt = registry.dispatch("IMAGE", request, folder, providers)
        except BaseException as error:
            with build.store.transaction() as state:
                ledger.mark(state, "image-source", "UNCERTAIN", error=str(error)[:2000])
            raise
        write(folder / "provider-receipt.json", receipt)
        ok = receipt.get("status") == "SUCCEEDED" and (folder / "image.png").is_file()
        with build.store.transaction() as state:
            ledger.mark(state, "image-source", "SUCCEEDED" if ok else "FAILED",
                        possibly_billed=bool(receipt.get("possibly_billed")),
                        receipt=artifact(folder / "provider-receipt.json", build.root))
        require(ok, f"Source image generation failed: {receipt.get('error', '')[:300]}")
        with Image.open(folder / "image.png") as image:
            image.convert("RGB").save(build.reference)
    with build.store.transaction() as state:
        state["source"] = artifact(build.reference, build.root)


def promote_build(build, *, actor: str):
    """Copy the approved scene without changing its digest or replacing an existing scene."""
    from ...core.paths import scenes_root
    from ...core.provenance import scene_digest
    from .prune import _append
    state = build.store.snapshot()
    require(state.get("preview_decision"), "Promotion needs an approved preview decision")
    source = build.accepted_scene()
    visual_decision = state["preview_decision"]
    if visual_decision.get("revision"):
        require(state["stage"] == "READY" and visual_decision["revision"] == state.get("accepted"),
                "Visual approval is for a stale revision")
        require(visual_decision["scene_digest"] == scene_digest(source),
                "Approved scene changed; present and confirm again")
    target = scenes_root() / build.config["scene_id"]
    digest = scene_digest(source)
    if state.get("promoted"):          # return the recorded destination without overwriting it
        require(Path(state["promoted"]["path"]).is_dir(), f"Promoted scene is gone: {state['promoted']['path']}")
        return Path(state["promoted"]["path"])
    if target.exists():
        require(scene_digest(target) == digest, f"A different scene already exists: {target}")
    else:
        staging = target.with_name(f".{target.name}.promoting")
        require(not staging.exists(), f"Interrupted promotion left {staging}; inspect it first")
        shutil.copytree(source, staging)
        require(scene_digest(staging) == digest, "Promoted copy differs from the accepted package")
        staging.rename(target)
    record = {"path": str(target), "scene_id": build.config["scene_id"], "revision": state["accepted"],
              "scene_digest": digest, "preview_decision": state["preview_decision"], "actor": actor,
              "at": now()}
    _append(build, {"kind": "promote", **record})
    with build.store.transaction() as state:
        state["promoted"] = record
        Store.event(state, "PROMOTE", **record)
    return target
