"""Read-only source capture of a selected batch proxy; the batch may continue changing independently."""
from pathlib import Path
import shutil

from ..core import artifact, digest, read, require, seal, sealed, verify, write
from .video.imported import BATCH_SCHEMA, validate

PRODUCTS = {"case": "case.json", "proxy": "proxy.mp4", "controls": "controls.json", "trace": "trace.json",
            "proxy_check": "proxy-check.json", "proxy_sheet": "proxy-sheet.jpg"}
EXTRAS = {"native_state": "npc-state.json", "first_frame": "first-frame.png", "gt_first_frame": "gt-first-frame.png",
          "shot_context": "shot-context.json", "visibility": "visibility.json",
          "scene_events": "scene-events.json",
          "page_shell": "page-shell.json", "page_world": "page-world.json"}


def _copy(src, target, root):
    src = Path(src)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    copied = artifact(target, root)
    require(copied["sha256"] == artifact(src)["sha256"], "Source changed during handoff")
    return copied


def _fixture(source, config) -> bool:
    """Whether any of the batch's model answers came from a fixture rather than a real model."""
    if config.get("fixture"):
        return True
    for receipt in sorted((source / "calls").glob("*/receipt.json")):
        if read(receipt).get("real_model") is False:
            return True
    for receipt in sorted((source / "calls").glob("*/provider-receipt.json")):
        if read(receipt).get("real_model") is False:
            return True
    return False


def capture(source, row, case_id, target, *, actor, evidence, scope="selected_proxy_pilot", batch=None):
    """Capture one READY batch case (workflows/proxy): products, scene, subject reference images.

    The scene's GT is the photograph without its own subject when the batch made one: that is what
    the case started from and what the video stage is to match."""
    source, target = Path(source).resolve(strict=True), Path(target)
    require(batch is None or batch.root == source, "Capture source differs from the supplied batch")
    config = batch.config if batch else sealed(read(source / "batch.json"))
    source_state = read(source / 'state.json')
    if source_state.get('decision'):
        decision = sealed(read(verify(source_state['decision'], source)))
        require(decision['decision'] != 'REJECT', 'Rejected proxy batches cannot enter video production')
    require(config["schema"] == "worldharness-proxy-batch-v1", "Unknown source batch")
    approval = {"actor": actor, "evidence": evidence, "scope": scope}
    shared = scope in ("round", "continuation")
    if shared:
        require(actor == "round" and source_state["cases"].get(case_id) == row,
                "Round capture requires the batch's recorded case")
    manifest_path = target / "handoff.json"
    if manifest_path.exists():
        existing = sealed(read(manifest_path))
        if shared:
            require(existing["approval"] == approval, "Handoff authorization changed")
        else:
            validate(existing, target)
        require(existing["source_workflow"] == str(source) and existing["case_id"] == case_id,
                "Handoff identity reused")
        return manifest_path
    target.mkdir(parents=True, exist_ok=True)
    intent = target / "capture-intent.json"
    if intent.exists():
        frozen = sealed(read(intent))
        require(frozen["workflow"] == str(source) and frozen["case_id"] == case_id,
                "Interrupted handoff belongs to another source")
        row = frozen["item"]
    else:
        write(intent, seal({"workflow": str(source), "case_id": case_id, "item": row}))
    require(row["status"] == "READY", "Selected proxy did not pass the batch's checks")
    rendered = source / row["folder"] / "render" / "cases" / case_id
    products = {name: _copy(rendered / filename, target / "products" / (name + Path(filename).suffix), target)
                for name, filename in PRODUCTS.items()}
    for name, filename in EXTRAS.items():
        if (rendered / filename).is_file():
            products[name] = _copy(rendered / filename, target / "products" / (name + Path(filename).suffix), target)
    if shared and row.get("render_receipt"):
        receipt = sealed(read(verify(row["render_receipt"], source)))
        require(not receipt["issues"] and all(products[name]["sha256"] == receipt["outputs"][name]["sha256"]
                for name in PRODUCTS), "Captured products differ from the accepted render")
    # A retained case must use the scene revision that produced its original proxy.
    origin = source
    retained = (row.get("retained_from") or {}).get("source_batch")
    if retained:
        origin = Path(verify(retained)).parent
        require((origin / "batch.json").is_file(), "Retained case names a batch that is not on disk")
    frozen = origin
    compiled = read(verify(products["case"], target))
    revision = compiled.get("scene_revision")
    if revision:
        accepted = sealed(read(verify(revision, origin)))
        frozen = origin / accepted["root"]
        require(accepted.get("status") == "ACCEPTED" and frozen.resolve().is_relative_to(origin),
                "Selected case scene revision is not an accepted scene within its source batch")
        if not shared:
            for bound in accepted["scene"]["files"].values():
                verify(bound, frozen)
    scene = frozen / "inputs" / "scene"
    from . import proxy as batches
    if batch is None or batch.root != origin:
        batch = batches.Batch(origin)
    if batch.scene.root != scene:
        from copy import copy
        from ..scene import load
        batch = copy(batch)
        batch.scene = load(scene, with_module=False)
    from ..contracts.content import FIELDS, read as read_content, planned_subjects
    content_fields = {}
    if any(key in compiled for key in FIELDS):
        declarations, _ = planned_subjects(row['plan'], getattr(batch.scene, 'events', None))
        content_fields['case_content'] = read_content(compiled, batch.scene.world, expected=declarations)
    clean = batch.first_frame()
    require(clean is not None or batch.gt_subject() is None,
            "Selected batch has a GT subject but no clean environment photograph; prepare clean_gt before handoff")
    if shared:
        # Round batches are already frozen. Keep one scene per accepted revision, even when
        # hundreds of cases refer to the same world and the same clean photograph.
        scene_files = (accepted["scene"] if revision else batch.config["scene"])["files"]
        content_fields["scene_root"] = str(frozen)
        if clean and clean != batch.scene.reference:
            content_fields["clean_reference"] = artifact(clean)
        original = {}
    else:
        if "case_content" in content_fields:
            products["content_world"] = _copy(scene / "world.json", target / "products/content-world.json", target)
        original = {str(p.relative_to(scene)): _copy(p, target / "source-scene" / p.relative_to(scene), target)
                    for p in sorted(scene.rglob("*")) if p.is_file()}
        shutil.copytree(target / "source-scene", target / "scene", dirs_exist_ok=True)
        from .video.imported import prepare_video_scene
        spec = prepare_video_scene(target / "scene", config, clean if clean != batch.scene.photograph else None)
        scene_files = {str(p.relative_to(target / "scene")): artifact(p, target)
                       for p in sorted((target / "scene").rglob("*")) if p.is_file()}
        if "page_world" not in products and (source / "page-world.json").is_file():
            # Batch rendering shares a raw page export. Adopt it exactly as render_case did,
            # preserving its bytes as evidence and binding the full world used by the checks.
            exported = _copy(source / "page-world.json", target / "products/page-export.json", target)
            page = read(verify(exported, target))
            world = read(target / "scene" / spec.get("world", "world.json"))
            payload = {k: v for k, v in world.items() if k not in ("entities", "joints")}
            payload.update(entities=page["entities"], joints=page.get("joints") or {})
            write(target / "products/page-world.json", payload)
            products.update(page_export=exported, page_world=artifact(target / "products/page-world.json", target))
    references = {}
    for s in row["plan"]["subjects"]:
        record = source_state["subjects"][f"{case_id}/{s['id']}"]
        variant = sealed(read(Path(record["folder"]) / "variant.json"))
        references[s["id"]] = {"identity": _copy(Path(record["folder"]) / "reference.png",
                                                 target / "subject-images" / s["id"] / "identity.png", target),
                               "kind": s["kind"], "category": s["category"], "description": variant["description"],
                               "library_variant": variant["id"], "reused": record["reused"]}
    manifest = seal({"schema": BATCH_SCHEMA, "source_workflow": str(source),
                     "source_config": artifact(source / "batch.json"), "case_id": case_id,
                     "source_item_sha256": digest(row), "fixture": _fixture(source, config), "intent": row["plan"],
                     "inspection": {"assessment_type": "program_checks", "independent": False, "verdict": "PASS",
                                    "issues": [], "observations": "Batch program checks passed."},
                     "program_pass": True, "products": products, "evidence": {}, "scene_files": scene_files,
                     "original_scene_files": original, "proxy_settings": config["proxy"],
                     "subject_references": references, **content_fields,
                     "approval": approval})
    # Round adoption verifies the frozen products once, before exposing the case to workers.
    if not shared:
        validate(manifest, target)
    write(manifest_path, manifest)
    return manifest_path
