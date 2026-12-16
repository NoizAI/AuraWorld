"""Adopt frozen, reviewed proxy products without rendering or changing their source."""
from functools import lru_cache
from pathlib import Path
import shutil
import os
import uuid

from ...contracts.conditioning import handoff_binding
from ...core import Store, artifact, file_lock, identifier, read, require, seal, sealed, verify, write
from ...core import tasks
from ...proxy.media import inspect_video

SCHEMA = "worldharness-proxy-handoff-v1"
PRODUCER_SCHEMA = 'worldharness-proxy-handoff-v2'
# Batch cases carry program checks, one identity image per introduced subject and a clean GT.
BATCH_SCHEMA = 'worldharness-proxy-handoff-v3'
REQUIRED = {"case", "proxy", "controls", "trace", "proxy_check", "proxy_sheet"}


@lru_cache(maxsize=1)
def _load_scene(root, files):
    from ...scene import load
    for path, sha256, _ in files:
        verify({"path": path, "sha256": sha256}, root)
    return load(root / "inputs" / "scene", with_module=False)


def shared_scene(manifest):
    """Check frozen batch assets once per revision, invalidating on any file change."""
    from dataclasses import replace
    root = Path(manifest["scene_root"])
    files = tuple((b["path"], b["sha256"], (root / b["path"]).stat().st_ctime_ns)
                  for b in manifest["scene_files"].values())
    scene = _load_scene(root, files)
    if manifest.get("clean_reference"):
        clean = verify(manifest["clean_reference"])
        scene = replace(scene, spec={**scene.spec, "video_reference": str(clean)})
    return scene


def validate(manifest, root):
    sealed(manifest)
    require(manifest["schema"] in (SCHEMA, PRODUCER_SCHEMA, BATCH_SCHEMA), "Unsupported proxy handoff")
    require(REQUIRED <= manifest["products"].keys(), "Incomplete proxy products")
    approval = manifest["approval"]
    shared = approval["scope"] in ("round", "continuation")
    require(approval["actor"] and str(approval["evidence"]).strip()
            and (approval["scope"] == "selected_proxy_pilot"
                 or shared and manifest["schema"] == BATCH_SCHEMA and approval["actor"] == "round"),
            "Missing scoped authorization")
    scene = shared_scene(manifest) if shared else None
    if not shared:
        for binding in manifest["scene_files"].values():
            verify(binding, root)
    for binding in [*manifest.get("original_scene_files", {}).values(), *manifest.get("evidence", {}).values()]:
        verify(binding, root)
    products = {name: verify(binding, root) for name, binding in manifest["products"].items()}
    case = read(products["case"])
    require(case["case_id"] == manifest["case_id"], "Handoff case identity differs")
    from ...contracts.content import FIELDS, read as read_content
    if any(key in case for key in FIELDS):
        require((shared or 'content_world' in manifest['products']) and 'case_content' in manifest,
                'Explicit content handoff lacks its frozen world and validated manifest')
        content_world = scene.world if shared else read(products['content_world'])
        require(read_content(case, content_world) == manifest['case_content'],
                'Handoff subject ownership or geometry origins differ')
    inspection = manifest["inspection"]
    producer = manifest['schema'] == PRODUCER_SCHEMA
    if manifest['schema'] == BATCH_SCHEMA:
        require(read(products["proxy_check"])["status"] == "PASS",
                "Batch proxy check did not pass")
        require(manifest["program_pass"] is True and inspection.get('assessment_type') == 'program_checks'
                and inspection.get('independent') is False and inspection['verdict'] == 'PASS'
                and not inspection['issues'], "Batch proxy lacks its program acceptance")
        expected = {s['id'] for s in manifest['intent'].get('subjects', [])}
        require(set(manifest.get('subject_references', {})) == expected,
                'Every introduced subject travels with its reference image')
        for row in manifest.get('subject_references', {}).values():
            verify(row['identity'], root)
        # Batch gt_start is encoded in the proxy camera; the GT remains a soft appearance input.
    else:
        require(manifest["program_pass"] is True and
                ((inspection.get('independent') is False and inspection.get('assessment_type') == 'producer_self_check')
                 if producer else inspection['independent'] is True)
                and inspection["verdict"] == "PASS" and not inspection["issues"],
                "Proxy lacks its declared assessment and program acceptance")
    if producer:
        expected = {e['id'] for e in manifest['intent']['execution_plan']['entities'] if e.get('introduced')}
        require(set(manifest.get('video_references', {})) == expected,
                'New subjects need both identity and interaction images')
        for row in manifest.get('video_references', {}).values():
            for key in ('identity', 'interaction', 'proxy_frame'):
                verify(row[key], root)
        if manifest['intent'].get('gt_start'):
            require(manifest['products'].get('gt_first_frame'), 'GT-start handoff lacks the original image')
    settings = manifest["proxy_settings"]
    if 'subject_observation' in case:
        from ...proxy.shot_context import OBSERVATION_SCHEMA, observation_policy
        observed = read(products['proxy_check']).get('subject_observation', {})
        from ...contracts.input_rules import schema_name
        require(schema_name(observed.get('schema')) == OBSERVATION_SCHEMA and observed.get('status') == 'PASS'
                and not observed.get('issues') and observed.get('frames_measured') == settings['frames']
                and observed.get('policy') == observation_policy(case['subject_observation']),
                'Proxy lacks complete passing subject observation evidence')
    inspect_video(products["proxy"], frames=settings["frames"], fps=settings["fps"], size=settings["size"])
    controls = read(products["controls"])
    # Both the original render contract and motion-enabled render contract use frame rows.
    rows = controls if isinstance(controls, list) else controls.get("frames", controls.get("controls", []))
    require(isinstance(rows, list) and len(rows) == settings["frames"], "Controls do not cover the proxy timeline")
    require(all(abs(row["time"] - index / settings["fps"]) <= 1e-4 for index, row in enumerate(rows)),
            "Controls use a different clock from the proxy")
    return case


def prepare_video_scene(folder, config, clean):
    """Apply the rendered clock and appearance reference to a private video scene."""
    from .references.assets import capture_index
    spec = read(folder / "scene.json")
    spec["proxy"] = config["proxy"]
    if clean and spec.get("reference") and clean != folder / spec["reference"]:
        dest = folder / "reference-without-subject.png"
        if clean != dest:
            shutil.copy2(clean, dest)
        spec["reference"] = dest.name
    write(folder / "scene.json", spec)
    capture_index(config, folder)
    return spec


def freeze_video_scene(scene, root, manifest):
    """Keep a single private video snapshot of the batch's verified scene revision."""
    from ...core import digest
    from ...scene import validate_spec
    folder = root / "inputs/scene"
    shutil.copytree(scene.root, folder)
    config = sealed(read(verify(manifest["source_config"])))
    verify(manifest["scene_files"]["scene.json"], root)
    clean = scene.reference if scene.reference != scene.photograph else None
    spec = prepare_video_scene(folder, config, clean)
    validate_spec(spec)
    files = {str(p.relative_to(folder)): artifact(p, root)
             for p in sorted(folder.rglob("*")) if p.is_file()}
    for name, source in manifest["scene_files"].items():
        if name != "scene.json":
            require(files[name]["sha256"] == source["sha256"], f"Frozen scene changed: {name}")
    if manifest.get("clean_reference"):
        require(files[spec["reference"]]["sha256"] == manifest["clean_reference"]["sha256"],
                "Clean reference changed during import")
    return {"scene_id": scene.id, "digest": digest({k: v["sha256"] for k, v in files.items()}), "files": files}


def create_run(run_id, manifest_path, *, providers, agents, profile, mode, round_config=None):
    """Import one exact proxy/asset pair into a normal production Run, idempotently."""
    from . import Run, create
    from ...core.paths import runs_root
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    manifest = read(manifest_path)
    case = validate(manifest, root)
    shared = manifest["approval"]["scope"] == "continuation"
    if shared:
        continuation = (round_config or {}).get("continuation")
        require(continuation and root.parent == verify(continuation).parent / "proxy-production/handoffs",
                "Continuation handoff belongs to another round")
    else:
        require(manifest["approval"]["scope"] == "selected_proxy_pilot", "Round handoffs require round gates")
    require(case.get('split') != 'test', 'Test proxies cannot create training production runs')
    require(mode == "fixture" or not manifest["fixture"], "Fixture proxies cannot enter real production")
    target = runs_root() / run_id
    binding = artifact(manifest_path)
    if (target / "run.json").exists():
        run = Run(target)
        require(run.config["round"].get("proxy_handoff") == binding,
                "Run already belongs to another handoff")
        existing = run.store.snapshot()["cases"][case["case_id"]]
        if existing.get("proxy_handoff"):
            for product in existing["bindings"].values():
                verify(product, run.root)
            if run.released("proxy"):
                return run
    else:
        cfg = {**(round_config or {}), "agents": agents, "review_structure_version": "v5",
               "proxy_handoff": binding}
        # A directory is not a committed Run. Preserve partial creation attempts and make
        # the normal run visible only after configuration, state and cases all exist.
        attempts = runs_root() / ".creating" / run_id
        staging = attempts / uuid.uuid4().hex
        scene = Path(manifest["scene_root"]) / "inputs/scene" if shared else root / "scene"
        create(run_id, scene_id=str(scene), video_handoff=manifest if shared else None,
               plan={"cases": [case], "pilot_cases": [case["case_id"]]},
               profile=profile, round_config=cfg, mode=mode, providers=providers, root=staging)
        staged = Run(staging)
        require(staged.store.snapshot()["cases"][case["case_id"]]["status"] == "PLANNED",
                "Incomplete staged production run")
        require(read(staging / "cases" / case["case_id"] / "case.json") == case, "Incomplete staged case")
        target.parent.mkdir(parents=True, exist_ok=True)
        require(not target.exists(), "Conflicting production run directory; preserve and inspect it")
        os.rename(staging, target)
        directory = os.open(target.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        run = Run(target)
    require(run.config["policy"]["review_structure_version"] == "v5", "Pilot requires the current (v5) review")
    if not run.store.snapshot()["cases"][case["case_id"]].get("proxy_handoff"):
        _publish(run, manifest, binding, manifest)
    # This releases only the selected small pilot; it is never approval of the source workflow.
    if not run.released("proxy"):
        run.present("proxy")
        run.decide("proxy", decision="APPROVE", actor=manifest["approval"]["actor"],
                   evidence=manifest["approval"]["evidence"])
    return run


def adopt(run, manifest_path):
    """Publish a round's checked proxy without rendering it or deciding a gate."""
    path = Path(manifest_path).resolve()
    manifest = sealed(read(path))
    cid = identifier(manifest["case_id"])
    require(run.config["release"] == "round_preview" and manifest["approval"]["scope"] == "round",
            "A round handoff requires a round-controlled run")
    binding = artifact(path)
    with file_lock(run.root / "cases" / cid / ".import.lock"):
        row = run.store.snapshot()["cases"].get(cid)
        if row and row.get("proxy_handoff"):
            saved = sealed(read(verify(row["proxy_handoff"], run.root)))
            require(saved["source_handoff"] == binding, "Case already belongs to a different handoff")
            return run
        require(not row or row["status"] == "PLANNED", "Cannot replace an active proxy")
        case = validate(manifest, path.parent)
        require((case.get("split") or "train") == run.config["split"], "Proxy split differs from run")
        require(run.config["mode"] == "fixture" or not manifest["fixture"], "Fixture proxy in production")
        require(row is not None or run.config["split"] == "train", "Unknown test case")
        source = sealed(read(verify(manifest["source_config"])))
        require(source["scene"]["scene_id"] == run.config["scene"]["scene_id"]
                and source.get("capability_origin", source["scene"]["digest"]) == run.config["scene"]["digest"],
                "Proxy belongs to a different scene")
        scene = manifest["scene_files"]
        # A batch can accept a scene revision or clean its GT after the run's world was frozen.
        override = (any(scene[name]["sha256"] != run.config["scene"]["files"][name]["sha256"]
                        for name in ("world.json", "semantics.json", "scene.json"))
                    or manifest.get("clean_reference"))
        link = seal({"source_handoff": binding, "intent": manifest["intent"], "scene_override": bool(override)})
        _publish(run, manifest, binding, link)
    return run


def _publish(run, manifest, binding, record):
    """Copy products before a single state transition makes them eligible for VIDEO."""
    for name in ("frames", "fps", "size"):
        require(run.config["proxy"][name] == manifest["proxy_settings"][name], "Proxy settings differ")
    cid = identifier(manifest["case_id"])
    folder = run.root / "cases" / cid
    root = Path(binding["path"]).parent
    products = {}
    for name, source in manifest["products"].items():
        src = root / source["path"]
        dest = folder / (identifier(name).replace("_", "-") + src.suffix)
        if not dest.exists():
            shutil.copy2(src, dest)
        products[name] = artifact(dest, run.root)
        require(products[name]["sha256"] == source["sha256"], "Imported product changed")
    write(folder / "proxy-handoff.json", record)
    with run.store.transaction() as state:
        if cid not in state["cases"]:
            require(not state["adopted"], "Cannot add cases to a frozen run")
            state["cases"][cid] = {"status": "PLANNED", "attempts": [], "pilot": False}
            tasks.enqueue(state, "proxy:" + cid, "PROXY", payload={"case_id": cid})
        row = state["cases"][cid]
        require(row["status"] == "PLANNED" and not row["attempts"], "Cannot replace an active proxy")
        row.update(status="PROXY_READY", bindings=products,
                   proxy_handoff=artifact(folder / "proxy-handoff.json", run.root))
        tasks.finish(state, "proxy:" + cid, "SUCCEEDED", source="imported")
        Store.event(state, "PROXY_IMPORTED", case_id=cid, handoff=binding)


def _subject_words(row):
    """How a VIDEO line names a batch subject: its category and the library description."""
    name = str(row.get("category") or row.get("kind") or "subject").replace("_", " ")
    description = str(row.get("description") or "").strip().rstrip(".")
    return f"the {name} ({description})" if description else f"the {name}"


def subject_descriptions(run, case_id):
    """Frozen appearance text for a GT-only first VIDEO; no image is attached."""
    binding = handoff_binding(run.root, case_id, run.config)
    if not binding:
        return []
    manifest = sealed(read(verify(binding)))
    require(manifest["case_id"] == case_id, "Subject descriptions belong to another case")
    return ["Introduced subject appearance: " + _subject_words(row) + "."
            for _, row in sorted(manifest.get("subject_references", {}).items())]


def identity_evidence(run, case_id):
    """The same hash-bound subject identities used by generation, with explicit labels."""
    return [{"path": ref["path"], "role": "subject identity: " + ref["covers_text"]}
            for ref in references(run, case_id) if ref.get("reference_kind") == "identity"]


def _acceptance(manifest):
    return "program_checks" if manifest.get("approval", {}).get("scope") in ("round", "continuation") else "scoped_user_approval"


def references(run, case_id):
    """Resolve verified subject or scene references from the case's proxy handoff."""
    binding = handoff_binding(run.root, case_id, run.config)
    if not binding:
        return []
    path = verify(binding)
    manifest = sealed(read(path))
    require(manifest["case_id"] == case_id, "Reference handoff names another case")
    if manifest.get('schema') == BATCH_SCHEMA:
        return [{'path': str(verify(row['identity'], path.parent)), 'sha256': row['identity']['sha256'],
                 'role': 'subject', 'purpose': 'subject', 'verdict': 'PASS', 'source': 'proxy_workflow',
                 'acceptance': _acceptance(manifest), 'independent': False, 'proxy_handoff': binding,
                 'case_id': case_id, 'subject_id': sid, 'reference_kind': 'identity',
                 'covers_text': _subject_words(row),
                 'time_seconds': 0.0}
                for sid, row in sorted(manifest.get('subject_references', {}).items())]
    if manifest.get('schema') == PRODUCER_SCHEMA:
        validate(manifest, path.parent)
        result = []
        for sid, row in manifest.get('video_references', {}).items():
            for kind in ('identity', 'interaction'):
                image = verify(row[kind], path.parent)
                result.append({'path': str(image), 'sha256': row[kind]['sha256'], 'role': 'subject',
                    'purpose': 'subject', 'verdict': 'PASS', 'source': 'proxy_workflow',
                    'acceptance': 'scoped_user_approval', 'independent': False,
                    'proxy_handoff': binding, 'case_id': case_id, 'subject_id': sid,
                    'reference_kind': kind, 'covers_text': 'introduced subject identity and actual interaction state',
                    'time_seconds': row['frame'] / manifest['proxy_settings']['fps']})
        return result
    if not manifest.get("scene_reference"):
        return []
    evidence = manifest["evidence"]
    image = verify(evidence["subject_output"], path.parent)
    ref = {"path": str(image), "sha256": evidence["subject_output"]["sha256"],
           "role": "subject", "purpose": "subject", "verdict": "PASS", "source": "proxy_workflow",
           "proxy_handoff": binding, "case_id": case_id,
           "covers_text": "the introduced subject's fixed identity, appearance and placement",
           "time_seconds": manifest["scene_reference"]["time_seconds"]}
    validate_reference(ref)
    return [ref]


def validate_reference(ref):
    path = verify(ref["proxy_handoff"])
    manifest = sealed(read(path))
    require(manifest["case_id"] == ref["case_id"], "Reference case mismatch")
    if manifest.get('schema') == BATCH_SCHEMA:
        require(ref.get('acceptance') == _acceptance(manifest) and ref.get('independent') is False,
                'Batch references cannot claim independent acceptance')
        binding = manifest['subject_references'][ref['subject_id']]['identity']
        require(str(verify(binding, path.parent)) == ref['path'] and binding['sha256'] == ref['sha256'],
                'Batch reference differs from the frozen reference image')
        return
    if manifest.get('schema') == PRODUCER_SCHEMA:
        validate(manifest, path.parent)
        require(ref.get('acceptance') == 'scoped_user_approval' and ref.get('independent') is False,
                'Producer references cannot claim independent acceptance')
        row = manifest['video_references'][ref['subject_id']]
        require(ref['reference_kind'] in ('identity', 'interaction'), 'Unknown producer reference role')
        binding = row[ref['reference_kind']]
        require(str(verify(binding, path.parent)) == ref['path'] and binding['sha256'] == ref['sha256'],
                'Producer reference differs from the frozen user-selected image')
        return
    evidence = manifest["evidence"]
    output = verify(evidence["subject_output"], path.parent)
    require(str(output) == ref["path"] and evidence["subject_output"]["sha256"] == ref["sha256"],
            "Reference differs from the frozen reviewed image")
    packet = read(verify(evidence["subject_assignment"], path.parent))
    result = read(verify(evidence["subject_review"], path.parent))
    require(packet.get("stage") == "IMAGE" and packet.get("review_structure_version") == "v4",
            "Imported scene reference requires IMAGE v4")
    require(result.get("status") == "SUBMITTED" and result.get("verdict") == "PASS",
            "Imported scene reference lacks independent PASS")
    details = read(verify(evidence["subject_result"], path.parent))
    require(details.get("independent") is True and details.get("no_production_involvement") is True
            and details.get("verdict") == "PASS", "Imported scene reference review is not independent")
    reference = manifest["scene_reference"]
    require(result["assignment"] == details["assignment"] == reference["assignment"],
            "Imported reference review names another assignment")
    require(result["token"] == packet["token"]
            and result["result"]["sha256"] == evidence["subject_result"]["sha256"],
            "Imported reference result binding differs")
    require(packet["artifact"] == reference["output"], "Imported reference assignment judges another image")
    selection = sealed(read(verify(evidence["subject_frame_selection"], path.parent)))
    request = sealed(read(verify(evidence["subject_request"], path.parent)))
    require(selection["case_id"] == manifest["case_id"] == ref["case_id"],
            "Imported reference selection belongs to another case")
    require(request["case_id"] == packet["case_id"] == reference["key"].rsplit("-r", 1)[0],
            "Imported reference request/assignment case mismatch")
    require(request["frame_selection"] == reference["frame_selection"]
            and request["image_bindings"][0]["sha256"] == selection["proxy"]["sha256"]
            == evidence["subject_proxy_image"]["sha256"], "Imported reference proxy selection differs")
    require(request["image_bindings"][2]["sha256"] == evidence["subject_identity"]["sha256"],
            "Imported reference fixed identity differs")
    frame = reference["frame_index"]
    require(frame == selection["frame_index"] and 0 <= frame < manifest["proxy_settings"]["frames"]
            and abs(reference["time_seconds"] - frame / manifest["proxy_settings"]["fps"]) < 1e-6,
            "Imported reference time differs from the proxy")
