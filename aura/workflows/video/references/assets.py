"""Version-bound scene references, selected at the reviewer's exact target view."""
from pathlib import Path
import shutil

from ....core import artifact, read, require, sealed, verify, write
from ....core.paths import scenes_root
from . import (_state, check, defect_signature, entries, view_distance, VIEW_TOLERANCE, ENTRY_SCHEMA)
from ....contracts import image_review_digest

INDEX = "reference-index.json"


def capture_index(config, target):
    """Supplement a historical proxy with an index for the identical world and GT."""
    scene_id = config.get("scene", {}).get("scene_id")
    if not scene_id:
        return
    source = scenes_root() / scene_id
    if not (source / INDEX).is_file() or (target / INDEX).is_file():
        return
    index = sealed(read(source / INDEX))
    spec = read(target / "scene.json")
    require(index["world_sha256"] == artifact(target / spec.get("world", "world.json"))["sha256"]
            and index["gt_sha256"] == artifact(target / spec["reference"])["sha256"],
            "Reference index belongs to another world or GT")
    for entry in index["entries"]:
        for binding in [entry["image"], *entry["proofs"]]:
            origin = verify(binding, None if Path(binding["path"]).is_absolute() else source)
            if not Path(binding["path"]).is_absolute():
                dest = target / binding["path"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(origin, dest)
    shutil.copy2(source / INDEX, target / INDEX)


def _catalog(run):
    world = getattr(run, "scene_files", run.config["scene"]["files"])["world.json"]["sha256"]
    path = run.scene.root / INDEX
    if path.is_file():
        index = sealed(read(path))
        require(index["world_sha256"] == world
                and index["gt_sha256"] == artifact(run.scene.reference)["sha256"],
                "Frozen reference index version differs")
        for row in index["entries"]:
            require(row["verdict"] == "PASS" and row["proofs"], "Reference lacks acceptance evidence")
            proofs = [verify(proof, None if Path(proof["path"]).is_absolute() else run.scene.root)
                      for proof in row["proofs"]]
            sources = [read(path) for path in proofs if path.suffix == ".json"]
            if any(isinstance(source, dict) and source.get("schema") == ENTRY_SCHEMA
                   and check(source) for source in sources):
                continue
            image = artifact(verify(row["image"], run.scene.root))
            yield {**row, "image": image, "index_entry": artifact(path),
                   "entry_kind": "scene_asset"}
    for entry in entries(run.config["scene"]["scene_id"]):
        if (entry["world_sha256"] == world
                and entry["gt_sha256"] == artifact(run.scene.reference)["sha256"]
                and entry["review"].get("image_policy_sha256") == image_review_digest(run.config["policy"])
                and (run.config["mode"] == "fixture" or entry["source"].get("real_model") is True)
                and not check(entry)):
            # Whole-image review provenance remains on the immutable entry.
            yield {**entry, "camera": entry["view"]["camera"], "verdict": "PASS",
                   "index_entry": entry, "entry_kind": "production_library"}


def _match(run, case_id, entry, defects):
    frames = run.config["proxy"]["frames"]
    target = defects[0].get("proxy_frame")
    if type(target) is not int or not 0 <= target < frames:
        return None
    structures = {defect_signature(run.scene.root, d).get("structure_id") for d in defects}
    if None in structures or not structures <= set(entry["covers"]) | set(entry["entities"]):
        return None
    camera, states = _state(run.scene.world, run.case(case_id), target / (frames - 1), entry["entities"])
    if states != entry["states"]:
        return None
    distance = view_distance(entry["camera"], camera)
    limit = {**VIEW_TOLERANCE, **run.scene.review.get("repair", {}).get("reference_view", {})}
    if any(distance[k] > limit[k] for k in ("angle_degrees", "eye_ratio")):
        return None
    if abs(float(entry["camera"].get("horizontal_fov", entry["camera"].get("fov", 50))) - float(camera.get("horizontal_fov", camera.get("fov", 50)))) > 20:
        return None
    return {"target_frame": target, "structures": sorted(structures), "distance": distance,
            "score": sum(distance[k] / limit[k] for k in distance)}


def select_reference(run, case_id, defects, *, exclude_sha256=(), report=None):
    """No model call: same declared structures, states and similar view, otherwise no image."""
    candidates = []
    if report is not None:
        report.update(target_frame=defects[0].get("proxy_frame"), considered=[])
    for entry in _catalog(run):
        if entry["image"]["sha256"] in exclude_sha256:
            continue
        match = _match(run, case_id, entry, defects)
        if report is not None:
            report["considered"].append({"entry_id": entry["id"], "covers": entry["covers"],
                                         "compatible": match is not None, "match": match})
        if match:
            candidates.append((match["score"], entry["id"], entry, match))
    if not candidates:
        return None
    _, _, entry, match = min(candidates, key=lambda x: x[:2])
    return {"path": entry["image"]["path"], "sha256": entry["image"]["sha256"],
            "verdict": "PASS", "source": "indexed_asset", "purpose": "region", "role": "region",
            "covers_text": ", ".join(match["structures"]), "index_entry": entry["index_entry"],
            "entry_id": entry["id"], "entry_kind": entry["entry_kind"], "match": match,
            "defects": defects, "case_id": case_id,
            "acceptance": "prior_image_acceptance_and_deterministic_compatibility"}


def validate_reference(run, case_id, ref):
    require(ref["case_id"] == case_id, "Indexed reference belongs to another case")
    candidates = [e for e in _catalog(run) if e["id"] == ref["entry_id"]
                  and e["entry_kind"] == ref["entry_kind"]]
    require(len(candidates) == 1, "Indexed reference no longer exists")
    entry = candidates[0]
    require(entry["index_entry"] == ref["index_entry"] and entry["image"]["sha256"] == ref["sha256"]
            == artifact(ref["path"])["sha256"] and _match(run, case_id, entry, ref["defects"]) == ref["match"],
            "Indexed reference bytes or target compatibility changed")


def repair_references(run, case_id, row):
    reviewed = [a for a in row["attempts"] if a.get("review")]
    if not reviewed:
        return []
    path = run.root / "repairs" / f"{case_id}-{reviewed[-1]['id']}" / "reference-sources.json"
    if not path.is_file():
        return []
    sources = read(path)
    return [t["indexed_reference"] for t in sources.get("targets", [sources])
            if t.get("chosen") == "indexed_asset"]


def admit_generated(run, case_id, image_id):
    """Admit only eligible, whole-image-PASS world content; retain a refusal record otherwise."""
    from . import add
    from ....core import HarnessError
    row = run.store.snapshot()["cases"][case_id]
    image = next(i for i in row["images"] if i["id"] == image_id)
    selection = read(run.root / "calls" / image["call_id"] / "selection.json")
    defect = selection.get("defect")
    structure = (defect or {}).get("structure_id")
    record = {"status": "NOT_ELIGIBLE", "image_id": image_id}
    if structure and image["purpose"] != "subject":
        from . import _known_names
        world_ids = {e["id"] for e in run.scene.world["entities"]}
        entities = (run.scene.semantics.get("instances", {}).get(structure) or {}).get("main", [])
        entities = [e for e in entities if e in world_ids] or ([structure] if structure in world_ids else [])
        if entities and structure in _known_names(run.scene.root):
            try:
                entry = add(run.root, call_id=image["call_id"], review=image["review"], kind="structure",
                            covers=[structure], entities=entities, actor="harness", defect=defect)
                record.update(status="ADMITTED", entry=entry["id"])
            except HarnessError as error:
                record["reason"] = str(error)
    write(run.root / "reference-admissions" / f"{case_id}-{image_id}.json", record)
