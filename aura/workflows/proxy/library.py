"""Store reusable identities under `<data>/subject-library/<category>/<variant>/`.

Each sealed variant binds its reference image and optional mesh. Selection
counts pending variants toward `min_variants`. Changes to proxy size or topology
create a derived variant with a link to the original.
"""
from __future__ import annotations

import random
import re
import shutil
from pathlib import Path

from ...core import artifact, file_lock, now, read, require, seal, sealed, verify, write_new
from ...core.paths import data_root

DEFAULT_RULE = {"min_variants": 3, "reuse": 0.6}
PERSON_PROXY_PALETTE = [[0.12, 0.35, 0.9, 1.0], [0.95, 0.28, 0.08, 1.0],
    [0.8, 0.08, 0.65, 1.0], [0.05, 0.8, 0.85, 1.0], [0.1, 0.75, 0.2, 1.0],
    [0.95, 0.8, 0.05, 1.0], [0.65, 0.15, 0.95, 1.0], [0.9, 0.08, 0.2, 1.0]]


def root() -> Path:
    return data_root() / "subject-library"


def freeze_person_pool(destination: Path, source: dict | None = None) -> dict:
    """Snapshot the selected identity catalog; existing batches never reread the registry."""
    if source is None:
        catalog = root() / "person-identities" / "current.json"
        source = sealed(read(catalog)) if catalog.is_file() else {}
    members, seen = [], set()
    for index, member in enumerate(source.get("members", [])):
        path = verify(member["variant"])
        row = sealed(read(path))
        reference = verify(row["reference"])
        require(row["kind"] == "person", "Person identity pool accepts only people")
        require(row["reference"]["sha256"] not in seen, "Duplicate person identity image")
        seen.add(row["reference"]["sha256"])
        folder = destination / "inputs" / "person-identities" / f"{index:03d}"
        folder.mkdir(parents=True)
        shutil.copy2(reference, folder / "reference.png")
        write_new(folder / "variant.json", seal({**row, "reference": artifact(folder / "reference.png"),
            "source_variant": artifact(path), "source_reference": row["reference"]}))
        members.append({"id": row["id"], "variant": artifact(folder / "variant.json"),
                        "folder": str(folder), "description": row["description"]})
    return {"members": members, "replace_profiles": list(source.get("replace_profiles", []))}


def assign_people(slots: list, pool: dict, *, seed: int) -> None:
    """Bind candidate identities before detailed case design, balanced across person slots."""
    ids = [m["id"] for m in pool.get("members", [])]
    random.Random(f"{seed}-person-identities").shuffle(ids)
    if not ids:
        return
    for index, slot in enumerate(s for s in slots if s["viewpoint"] == "external"):
        offset = index % len(ids)
        slot["person_identity_ids"] = ids[offset:] + ids[:offset]


def choose_person(pool: dict, assigned: dict, *, seed: int, key: str, order=()) -> dict:
    """Balance identities, avoiding a repeated identity within one case when possible."""
    case = key.split("/", 1)[0]
    same_case = {r["variant"] for k, r in assigned.items() if k.split("/", 1)[0] == case}
    members = [m for m in pool["members"] if m["id"] not in same_case] or pool["members"]
    for identity in order:
        match = next((m for m in members if m["id"] == identity), None)
        if match:
            return match
    counts = {m["id"]: sum(r.get("variant") == m["id"] for r in assigned.values()) for m in members}
    least = min(counts.values())
    return random.Random(f"{seed}-{key}-identity").choice([m for m in members if counts[m["id"]] == least])


def colour_bounds(world):
    """Static world-space footprints for contrast checks across a scene revision."""
    import numpy as np
    from ...world.geometry import rotate
    bounds = []
    for entity in world.get("entities", []):
        if not entity.get("rgba") or not entity.get("vertices"):
            continue
        vertices = rotate(entity.get("quaternion", [0, 0, 0, 1]), entity["vertices"])
        xy = vertices[:, :2] + np.asarray(entity["position"][:2])
        bounds.append([*xy.min(0) - 3, *xy.max(0) + 3, *entity["rgba"][:3]])
    return np.asarray(bounds).reshape(-1, 7)


def person_proxy_rgba(bounds, positions: list, *, seed: int, key: str) -> list:
    """Choose a reproducible colour separated from surfaces near the person's route."""
    import numpy as np
    nearby = np.zeros(len(bounds), dtype=bool)
    for point in positions or [[0, 0]]:
        nearby |= np.all((point[:2] >= bounds[:, :2]) & (point[:2] <= bounds[:, 2:4]), axis=1)
    colours = bounds[nearby, 4:]
    palette = np.asarray(PERSON_PROXY_PALETTE)
    if len(colours):
        distance = np.linalg.norm(palette[:, None, :3] - colours[None, :, :], axis=2).min(axis=1)
        indices = np.flatnonzero(distance >= .32).tolist() or np.flatnonzero(distance == distance.max()).tolist()
    else:
        indices = list(range(len(palette)))
    return list(PERSON_PROXY_PALETTE[random.Random(f"{seed}-{key}-colour").choice(indices)])


def category_key(text: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    require(key, f"empty subject category {text!r}")
    return key[:60]


def variants(category: str, kind: str | None = None) -> list[dict]:
    folder = root() / category_key(category)
    out = []
    for path in sorted(folder.glob("*/variant.json")):
        row = sealed(read(path))
        if kind is None or row["kind"] == kind:
            out.append({**row, "folder": str(path.parent)})
    return out


def choose(category: str, kind: str, rng: random.Random, *, pending: int = 0, rule: dict | None = None, shape: str | None = None) -> dict:
    """{"reuse": variant} or {"new": True}; `pending` counts variants this batch is already making."""
    rule = {**DEFAULT_RULE, **(rule or {})}
    have = variants(category, kind)
    if shape == 'container':
        have = [v for v in have if v.get('asset') and
                sealed(read(verify(v['asset']))).get('assembled', {}).get('topology') == 'open-shell-v1']
    if len(have) + pending < rule["min_variants"] or not have or rng.random() >= rule["reuse"]:
        return {"new": True, "existing": len(have)}
    return {"reuse": rng.choice(have), "existing": len(have)}


def prepare_variant(variant: dict, shape: str | None, size_m=None) -> dict | None:
    """Bind reusable appearance to the requested proxy topology and metric size."""
    import numpy as np
    from .templates import build, fit, TOPOLOGY, SHAPES, COLLISION_GEOMETRY
    from ...proxy.motion.object_assets import bounds
    if not variant.get('asset'):return None
    asset = sealed(read(verify(variant['asset'])))
    assembled = asset.get('assembled') or {}
    size = list(size_m if size_m is not None else variant['size_m'])
    topology = TOPOLOGY.get(shape)
    collision_geometry = COLLISION_GEOMETRY.get(shape)
    rebuild = shape in SHAPES and (assembled.get('shape') or topology) and (
        assembled.get('shape') != shape or topology and assembled.get('topology') != topology
        or collision_geometry and asset.get('collision_geometry') != collision_geometry)
    resize = not np.allclose(bounds(asset)['extent'], size, rtol=1e-6, atol=1e-6)
    if not rebuild and not resize and np.allclose(variant['size_m'], size):return None
    reference = verify(variant['reference'])
    revised = build(shape, size, reference, variant['reference']) if rebuild else fit(asset, size)
    return add(category=variant['category'], kind=variant['kind'], description=variant['description'],
        size_m=size, reference=reference, rgba=variant['rgba'], asset=revised,
        provenance={'kind':'subject_preparation', 'parent_variant':artifact(Path(variant['folder'])/'variant.json'),
                    'parent_asset':variant['asset'], 'topology':topology or assembled.get('shape') or shape,
                    'model_calls':0})


def add(*, category: str, kind: str, description: str, size_m, reference: Path, rgba, asset: dict | None,
        provenance: dict) -> dict:
    """Store a finished variant; returns its sealed record (with `folder`)."""
    key = category_key(category)
    folder_root = root() / key
    folder_root.mkdir(parents=True, exist_ok=True)
    with file_lock(folder_root / ".lock"):
        existing = sorted(p.name for p in folder_root.iterdir() if p.is_dir())
        variant = f"v{len(existing) + 1:03d}"
        folder = folder_root / variant
        folder.mkdir()
        shutil.copyfile(reference, folder / "reference.png")
        record = {"schema": "worldharness-subject-variant-v1", "id": f"{key}/{variant}", "category": key,
                  "kind": kind, "description": description, "size_m": [float(v) for v in size_m],
                  "reference": artifact(folder / "reference.png"), "rgba": [float(v) for v in rgba],
                  "created_at": now(), "provenance": provenance}
        if asset is not None:
            write_new(folder / "asset.json", seal({**asset, "reference": record["reference"]}))
            record["asset"] = artifact(folder / "asset.json")
        write_new(folder / "variant.json", seal(record))
    return {**sealed(read(folder / "variant.json")), "folder": str(folder)}


def dominant_rgba(image: Path) -> list[float]:
    """The median colour of the image's central region, away from a plain background."""
    import numpy as np
    from PIL import Image
    with Image.open(image) as im:
        a = np.asarray(im.convert("RGB").resize((96, 96)), float) / 255
    centre = a[24:72, 30:66].reshape(-1, 3)
    corners = np.concatenate([a[:8, :8].reshape(-1, 3), a[:8, -8:].reshape(-1, 3)])
    background = np.median(corners, axis=0)
    keep = centre[np.linalg.norm(centre - background, axis=1) > 0.12]
    colour = np.median(keep if len(keep) > 20 else centre, axis=0)
    return [round(float(v), 3) for v in colour] + [1.0]
