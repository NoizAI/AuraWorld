"""Freeze reviewed training pairs and accepted held-out proxies."""
from ...contracts.conditioning import from_export
from ...core import artifact, identifier, now, read, require, seal, verify, write


def adopted(run, state):
    fixture = run.config["mode"] == "fixture"
    rows = []
    for case_id, row in sorted(state["cases"].items()):
        if row["status"] != "PASS":
            continue
        attempt = next(a for a in reversed(row["attempts"]) if a["status"] == "PASS")
        require(fixture or attempt.get("real_model"), f"{case_id}: adopted attempt is not a real model output")
        case = run.case(case_id)
        rows.append({"case_id": case_id, "case": row["bindings"]["case"], "proxy": row["bindings"]["proxy"],
                     "video": attempt["output"], "controls": row["bindings"]["controls"],
                     "attempt": attempt["id"], "review": attempt["review"],
                     "renderer": run.config["renderer"]["name"], "kind": case.get("kind"),
                     "fingerprint": case.get("fingerprint"), "route": case.get("route"),
                     "scene_id": run.config["scene"]["scene_id"], "dataset_round": run.config["policy"]["dataset_round"],
                     "frames": run.config["proxy"]["frames"], "fps": run.config["proxy"]["fps"],
                     "size": run.config["proxy"]["size"]})
    return rows


def export_pairs(run, export_id, *, actor):
    """Adopt independently passed attempts into an immutable snapshot (training data).

    A fixture run may export only a manifest marked `fixture: true`; dataset
    assembly and real training refuse such manifests.
    """
    state = run.store.snapshot()
    require(run.config.get("split") != "test", "A test run exports a test set (`export_testset`)")
    rows = run._adopted(state)
    for row in rows:
        handoff = state["cases"][row["case_id"]].get("proxy_handoff")
        if handoff:
            verify(handoff, run.root)
            row["condition"] = from_export(run.root, row["case_id"])
    folder = run.root / "exports" / identifier(export_id)
    require(not folder.exists(), "Export snapshot exists")
    manifest = seal({"schema": "worldharness-export-v1", "run": run.config["id"], "run_sha256": run.config["sha256"],
                     "export_id": export_id, "actor": actor, "at": now(), "pairs": rows,
                     "fixture": run.config["mode"] == "fixture", "count": len(rows)})
    write(folder / "manifest.json", manifest)
    with run.store.transaction() as state:
        state["adopted"][export_id] = {"count": len(rows), "manifest": artifact(folder / "manifest.json", run.root)}
        run.store.event(state, "EXPORT", export_id=export_id, count=len(rows), actor=actor)
    return manifest


def export_testset(run, export_id, *, actor):
    """Freeze checked proxy inputs; test cases never need generated target videos."""
    from ...proxy.testsets import difficulty_slots
    state = run.store.snapshot()
    require(run.config.get("split") == "test", "Only a test run exports a test set")
    rows = []
    reference = None
    contract = "proxy_only"
    for cid, row in sorted(state['cases'].items()):
        if row['status'] == 'DROPPED':
            continue
        bindings = row.get('bindings', {})
        require(bindings.get('proxy') and bindings.get('proxy_check'), f"Test proxy not rendered: {cid}")
        check = verify(bindings['proxy_check'], run.root)
        require(read(check)['status'] == 'PASS',
                f"Test proxy has unresolved checks: {cid}")
        case_path = verify(bindings['case'], run.root)
        case = run.case(cid)
        inputs = {}
        if row.get("proxy_handoff"):
            verify(row["proxy_handoff"], run.root)
            inputs["condition"] = from_export(run.root, cid)
            for name in ("trace", "controls"):
                inputs[name] = artifact(verify(bindings[name], run.root))
            contract = "proxy_and_required_subject_references"
        gt = run.for_case(cid).scene.reference
        if gt:
            image = artifact(gt)
            require(not reference or reference["sha256"] == image["sha256"], "Test cases need a common scene GT")
            reference = image
        rows.append({'case_id': cid, 'kind': case.get('kind'), 'fingerprint': case.get('fingerprint'),
                     'case': artifact(case_path), 'proxy': artifact(verify(bindings['proxy'], run.root)),
                     'proxy_check': artifact(check), **inputs})
    require(rows, "No checked test proxies to export")
    for row, tier in zip(rows, difficulty_slots(len(rows))):
        row['difficulty'] = run.case(row['case_id']).get('difficulty', tier)
    folder = run.root / "exports" / identifier(export_id)
    require(not folder.exists(), "Export snapshot exists")
    manifest = seal({'schema': 'worldharness-testset-v2', 'id': f"{run.config['id']}-{export_id}",
                     'run': run.config['id'], 'scene_id': run.config['scene']['scene_id'],
                     'scene_digest': run.config['scene']['digest'], 'actor': actor, 'at': now(),
                     'frames': run.config['proxy']['frames'], 'fps': run.config['proxy']['fps'],
                     'size': run.config['proxy']['size'], 'fixture': run.config['mode'] == 'fixture',
                     'reference': reference,
                     'policy': run.config['policy'], 'input_contract': contract,
                     'cases': rows, 'count': len(rows)})
    write(folder / 'testset.json', manifest)
    with run.store.transaction() as state:
        state['adopted'][export_id] = {'count': len(rows), 'manifest': artifact(folder / 'testset.json', run.root)}
        run.store.event(state, 'EXPORT_TESTSET', export_id=export_id, count=len(rows), actor=actor)
    return manifest
