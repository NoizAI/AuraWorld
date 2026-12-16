"""Load and freeze scene packages from `output/scenes/<scene-id>/`.

A run reads the hashed copy under `inputs/scene/`. The package includes the
scene specification, geometry, semantics, review rules and generation prompts,
with optional references, construction policies and renderer modules.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ..core import artifact, digest, read, require, sealed, verify
from ..core.paths import scenes_root
from ..core.provenance import private_file, scene_digest
from ..world.geometry import validate_world

REQUIRED = ("scene.json", "world.json", "semantics.json", "review.json", "prompts.json")
FROZEN = REQUIRED + ("reference.jpg", "provenance.json", "reference-index.json")
SCENE_SCHEMA = "worldharness-scene-v1"


@dataclass
class Scene:
    root: Path
    spec: dict
    world: dict
    semantics: dict
    review: dict
    prompts: dict
    construction: dict | None = None
    module: object | None = field(default=None, repr=False)
    exploration: dict | None = None
    npcs: dict | None = None
    events: dict | None = None

    @property
    def id(self) -> str:
        return self.spec["id"]

    @property
    def reference(self) -> Path | None:
        """Use the packaged video reference when available, otherwise the original photograph."""
        ref = self.spec.get("video_reference") or self.spec.get("reference")
        return self.root / ref if ref else None

    @property
    def photograph(self) -> Path | None:
        """Return the original photograph used to construct the scene."""
        ref = self.spec.get("reference")
        return self.root / ref if ref else None

    @property
    def proxy(self) -> dict:
        return self.spec["proxy"]

    @property
    def testsets(self):
        """Registered proxy evaluation assets; large media remain outside the scene definition."""
        from .testsets import discover
        return discover(self.id)

    def profile(self, name: str) -> dict:
        profiles = self.review.get("profiles", {})
        require(name in profiles, f"Scene {self.id} has no review profile {name!r}")
        return profiles[name]


def scene_dir(scene_id: str) -> Path:
    path = scenes_root() / scene_id
    require(path.is_dir(), f"Unknown scene: {scene_id}")
    return path


def list_scenes():
    root = scenes_root()
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "scene.json").is_file())


def _load_module(root: Path, scene_id: str):
    path = root / "builders.py"
    if not path.exists():
        return None
    name = f"worldharness_scene_{scene_id.replace('-', '_')}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_spec(spec: dict):
    require(spec.get("schema") == SCENE_SCHEMA, "Unknown scene schema")
    proxy = spec["proxy"]
    require(type(proxy["frames"]) is int and proxy["frames"] >= 2, "Invalid proxy frames")
    require(type(proxy["fps"]) is int and 1 <= proxy["fps"] <= 60, "Invalid proxy fps")
    require(proxy["frames"] / proxy["fps"] <= 10, "Proxy must be at most 10 seconds")
    require(all(type(v) is int and v % 2 == 0 and 64 <= v <= 4096 for v in proxy["size"]),
            "Proxy size must be even and in [64, 4096]")
    require(0 < proxy.get("near_clip", 0.025) < proxy.get("far_clip", 40.0), "Invalid clip planes")
    require(len(spec.get("camera_sites", [])) >= 2, "Scene needs at least two camera sites")


def load(scene: str | Path, *, with_module=True) -> Scene:
    root = Path(scene) if isinstance(scene, Path) or "/" in str(scene) else scene_dir(str(scene))
    root = root.resolve()
    for name in REQUIRED:
        require((root / name).is_file(), f"Scene package is missing {name}: {root}")
    spec = read(root / "scene.json")
    validate_spec(spec)
    world = read(root / "world.json")
    validate_world(world)
    semantics, review, prompts = (read(root / n) for n in ("semantics.json", "review.json", "prompts.json"))
    for value, schema in ((semantics, "worldharness-scene-semantics-v1"),
                          (review, "worldharness-scene-review-v1"),
                          (prompts, "worldharness-scene-prompts-v1")):
        require(value.get("schema") == schema and value.get("scene_id") == spec["id"],
                f"{schema} must belong to scene {spec['id']}")
    if semantics.get('controls') is not None:
        from .controls import validate as validate_controls
        validate_controls(semantics['controls'], world)
        if (root / 'controls.json').is_file():
            require(validate_controls(read(root / 'controls.json'), world) == semantics['controls'],
                    'Scene control inventory differs from packaged semantics')
    module = _load_module(root, spec["id"]) if with_module else None
    construction = None
    if (root / "construction" / "registry.json").exists():
        from .construction import load_policy
        construction = load_policy(root)
        require(construction["scene_id"] == spec["id"], "Construction policy belongs to another scene")
    from .exploration import load as load_exploration
    from .npcs import load as load_npcs
    from .events import load as load_events
    return Scene(root=root, spec=spec, world=world, semantics=semantics, review=review,
                 prompts=prompts, construction=construction, module=module,
                 exploration=load_exploration(root, spec, world), npcs=load_npcs(root, spec, world),
                 events=load_events(root, spec, world))


def subject_kinds(scene: Scene):
    """Subject kinds this scene can introduce (its library plus scene-registered builders)."""
    from .subjects import available
    return available(scene)


def subject_builder(scene: Scene, kind: str):
    from .subjects import builder
    return builder(scene, kind)


def inspect(scene_id: str) -> dict:
    s = load(scene_id)
    return {"id": s.id, "directory": str(s.root), "geometry": validate_world(s.world),
            "reference": artifact(s.reference) if s.reference else None, "proxy": s.proxy,
            "testsets": [artifact(p) for p in s.testsets],
            "salient_structures": [x["id"] for x in s.semantics.get("salient_structures", [])],
            "review_profiles": sorted(s.review.get("profiles", {})),
            "construction": s.construction["id"] if s.construction else None,
            "events": [{"id": r['id'], "capability": r['type'], "sources": r['sources'],
                        "output_entities": r.get('output_entities', [])} for r in (s.events or {}).get('events', [])],
            "exploration": {k: len(s.exploration.get(k, [])) for k in
                            ("regions", "connections", "routes", "motion_targets")} if s.exploration else None,
            "digest": scene_digest(s.root)}


def freeze(scene: Scene, run_root: Path, *, inference_only=False) -> dict:
    """Copy the package into the run and return bindings (relative to the run)."""
    target = run_root / "inputs" / "scene"
    require(not target.exists(), "Scene inputs already frozen for this run")
    target.mkdir(parents=True)
    bindings = {}
    # Training evidence can refer to other machines. A portable world only needs
    # executable assets, declared references and subject identities.
    from .events import local_asset
    names = list(REQUIRED if inference_only else FROZEN)
    if scene.semantics.get("controls") is not None:
        names.append("controls.json")
    for key in ("reference", "video_reference", "exploration", "npcs", "events"):
        if scene.spec.get(key):
            names.append(scene.spec[key])
    production = scene.spec.get("proxy_production") or {}
    assets = list(production.get("assets", []))
    if profile := production.get("subject_profiles"):
        profiles = read(local_asset(scene.root, profile))
        assets.append(profile)
        assets.extend(p["reference"] for p in profiles.values())
    if inference_only and scene.proxy.get("threejs"):
        from ..proxy.threejs import module_files

        module = Path(scene.proxy["threejs"]["world"])
        require(module.parts and not module.is_absolute() and ".." not in module.parts,
                "A portable Three.js module must be relative to the scene")
        assets.extend(str(module / path.name) for path in module_files(scene.root / module))
    for name in dict.fromkeys(names + assets):
        source = scene.root / name
        if not source.exists() and name not in assets:
            continue
        checked = local_asset(scene.root, name)
        if inference_only:
            require(checked == source and not private_file(source), "Expected a local, public scene asset")
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target / name)
        bindings[name] = artifact(target / name, run_root)
    if inference_only:
        # Excluded files must not be read or influence the exported scene identity.
        return {"scene_id": scene.id, "digest": digest({k: v["sha256"] for k, v in bindings.items()}),
                "files": bindings}
    if (scene.root / "builders.py").exists():
        shutil.copy2(scene.root / "builders.py", target / "builders.py")
        bindings["builders.py"] = artifact(target / "builders.py", run_root)
    if (scene.root / "construction").exists():
        shutil.copytree(scene.root / "construction", target / "construction")
        for path in sorted((target / "construction").glob("*.json")):
            bindings[f"construction/{path.name}"] = artifact(path, run_root)
    if (scene.root / "references").exists():
        shutil.copytree(scene.root / "references", target / "references")
    # Freeze the renderer module together with its measured layout.
    if (scene.root / "module").is_dir():
        shutil.copytree(scene.root / "module", target / "module")
        # Single-frame reference renders must prove the same module bytes as the proxy, even
        # when unrelated source-package documents are not copied into the frozen scene.
        for path in sorted((target / "module").rglob("*")):
            if path.is_file():
                bindings[f"module/{path.relative_to(target / 'module')}"] = artifact(path, run_root)
    index = scene.root / "reference-index.json"
    if index.is_file():
        for entry in sealed(read(index))["entries"]:
            for binding in [entry["image"], *entry["proofs"]]:
                name = Path(binding["path"])
                source = verify(binding, None if name.is_absolute() else scene.root)
                if name.is_absolute():
                    continue
                local_asset(scene.root, str(name))
                destination = target / name
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
                require(artifact(destination)["sha256"] == binding["sha256"],
                        "Frozen reference evidence differs from its index")
                bindings[str(name)] = artifact(destination, run_root)
    return {"scene_id": scene.id, "digest": scene_digest(scene.root), "files": bindings}
