"""Render a longer proxy from the same normalized keyframes for timing repairs.

The provider output is sampled back to the run's frame count for review and export.
"""
from __future__ import annotations

from ...core import artifact, digest, file_lock, read, require, seal, sealed, verify, write_new
from ...proxy.render import render_case


def long_proxy(run, case, frames: int):
    import uuid
    from ...proxy.render import page_proxy
    require(not case.get("scene_subjects"),
            "Long generation needs native articulation recompiled at its new sample rate; use the approved proxy for prompt/reference repair")
    target = run.config["proxy"]["frames"]
    require(frames > target, "Long generation must use more frames than the default")
    fps = run.config["proxy"]["fps"]
    require(frames / fps <= 10, "Long generation must stay within 10 seconds")
    proxy = {**page_proxy(run.config["proxy"], run.scene.root), "frames": frames}
    key = f"{case['case_id']}-long{frames}"
    spec = digest({"case": case, "proxy": proxy, "scene": run.config["scene"]["digest"]})
    cache = run.root / "long-proxies" / f"{key}.json"
    with file_lock(cache.with_suffix(".lock")):
        if cache.exists():
            record = sealed(read(cache))
            require(record["spec_digest"] == spec, "Long proxy inputs differ from its immutable record")
            verify(record["case"], run.root)
            for binding in record["products"].values():
                verify(binding, run.root)
            return verify(record["products"]["proxy"], run.root)
        # An existing directory may contain a partial render or a proxy in use by another attempt.
        name = key if not (run.root / "cases" / key).exists() else key[:70] + "-" + uuid.uuid4().hex[:12]
        long_case = {**case, "case_id": name}
        folder = run.root / "cases" / name
        folder.mkdir(parents=True, exist_ok=False)
        write_new(folder / "case.json", long_case)
        bindings = render_case(run.root, long_case, run.scene.world, proxy)
        write_new(cache, seal({"schema": "worldharness-long-proxy-v1", "spec_digest": spec,
                              "case": artifact(folder / "case.json", run.root), "products": bindings}))
        return run.root / bindings["proxy"]["path"]
