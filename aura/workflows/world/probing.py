"""Check camera routes and visibility in motion before accepting a scene."""
from __future__ import annotations

import inspect
import re
import shutil
from pathlib import Path

from ...core import artifact, read, write

#: Probe findings a builder may accept with a reason instead of fixing: the world's continuity at
#: the edges of what a moving camera sees. Everything else is a defect of the world.
ACCEPTABLE = ("The world has a hole enclosed by geometry", "A downward-looking frame edge sees no ground")


def witness_frames(report):
    """Up to four frames around where a case's probe failed (a hole, or no ground under a downward look)."""
    count = int(report.get("frames_rendered") or 0)
    if count < 1:
        return []
    failed = []
    for row in report.get("frame_checks", []):
        if (row.get("enclosed_unfilled_fraction") or
                (row.get("bottom_unfilled_fraction") and (row.get("pitch_down_deg") or 0) >= 5)):
            failed.append(int(row["frame"]))
    for text in report.get("issues", []):
        for match in re.finditer(r"frames?\s*\[?([\d, ]+)", str(text)):
            failed.extend(int(v) for v in re.findall(r"\d+", match[1]))
    failed = sorted({v for v in failed if 0 <= v < count})[:2] or [0]
    return sorted({v + d for v in failed for d in (-1, 0, 1) if 0 <= v + d < count})[:4]


def acceptable(issue: str) -> bool:
    return any(str(issue).startswith(prefix) for prefix in ACCEPTABLE)


def run_cases(scene_dir: Path, layout: dict, design_cfg: dict, probe_dir: Path) -> dict:
    """Design the preview cases on `scene_dir`, render them into `probe_dir`, collect their findings."""
    from ...scene.design import design
    from ...proxy.render import page_proxy
    from ...scene import load
    scene = load(scene_dir, with_module=False)
    count = int(design_cfg["preview"])
    # Native actors already supply the moving subjects for these diagnostic cases.
    # Adding an unrequested figure can collide with their sampled timeline even
    # though the authored world and its supported routes are valid.
    native_motion = bool(scene.npcs and any(a['dynamic'] for a in scene.npcs['actors']))
    mix = {"camera": 1, **({} if native_motion else {"subject": 1}),
           **({"joint": 1} if scene.world.get("joints") else {})}
    try:
        # An unused route can be infeasible even when every requested preview is valid.
        plan = design(scene, train=count, test=0, seed=int(design_cfg["seed"]), preview=count, mix=mix,
                      start_mix={"gt": 1, "site": 1})
    except Exception as error:  # noqa: BLE001 - no feasible route is world feedback (sites, clearance)
        return {"problems": [f"preview cases cannot be designed on this world: {error}"[:800]], "chosen": [],
                "issues": {}, "sheets": [], "labels": []}
    chosen = [c for c in plan["cases"] if c["case_id"] in plan["preview_cases"]]
    probe_dir = Path(probe_dir)
    if probe_dir.exists():
        shutil.rmtree(probe_dir)
    proxy = {**page_proxy(scene.proxy, scene_dir), "frames": min(scene.proxy["frames"], 96)}
    if scene.npcs and scene.npcs["actors"]:
        from ...proxy.npcs import compile_npcs,check_support
        from ...world.support import Support
        owned={eid for a in scene.npcs['actors'] for eid in a['entities']}
        check_support(scene.npcs,Support({**scene.world,'entities':[e for e in scene.world['entities'] if e['id'] not in owned]}))
        world_binding=artifact(Path(scene_dir)/"world.json")["sha256"]
        for case in chosen:
            result=compile_npcs(scene.world,scene.npcs,{'id':case['case_id'],'gt_start':case.get('start')=='gt'},
                                 frames=proxy['frames'],fps=proxy['fps'],seed=int(scene.npcs.get('seed',7)),world_binding=world_binding)
            case.setdefault('entity_tracks',{}).update(result['entity_tracks'])
            case['scene_subjects']=result['scene_subjects'];case['npc_simulation']=result['npc_simulation']
            case['npc_asset']=scene.npcs
            case['joints']={k:v for k,v in case.get('joints',{}).items() if not owned.intersection(scene.world['joints'].get(k,{}).get('members',[]))}
    jobs = [(str(scene_dir), case, proxy, layout, str(probe_dir)) for case in chosen]
    workers = min(len(jobs), probe_workers())
    if workers > 1:
        # Each case renders in its own process with its own page (spawned, not forked: a browser
        # does not survive a fork). Cases are independent and write only their own folder.
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            done = list(pool.map(_render_one, jobs))
    else:
        done = [_render_one(job) for job in jobs]
    sheets, labels, issues = [], [], {}
    for case, (sheet, found) in zip(chosen, done):
        sheets.append(Path(sheet))
        issues[case["case_id"]] = found
        labels.append(f"{case['case_id']}: {case['description']}" +
                      (" (starts at the GT camera; the first cell is the GT photograph at the proxy's size)"
                       if case.get("start") == "gt" else ""))
    write(probe_dir / "cases.json", {"cases": chosen, "issues": issues})
    return {"problems": [], "chosen": chosen, "issues": issues, "sheets": sheets, "labels": labels}


#: Cases rendered at once (each its own process and browser page). Bounded by the machine, which is
#: shared: WORLDHARNESS_PROBE_WORKERS overrides it.
def probe_workers() -> int:
    import os
    configured = os.environ.get("WORLDHARNESS_PROBE_WORKERS")
    if configured:
        return max(1, int(configured))
    return max(1, min(4, (os.cpu_count() or 2) // 8))


def _render_one(job):
    """Render one preview case into its folder; (contact sheet path, findings). Runs in a worker process."""
    from ...proxy.media import contact_sheet
    from ...proxy.render import render_case
    from ...scene import load
    scene_dir, case, proxy, layout, probe_dir = job
    scene = load(Path(scene_dir), with_module=False)
    probe_dir = Path(probe_dir)
    path = probe_dir / "cases" / case["case_id"]
    write(path / "case.json", case)
    extra = {"layout": layout} if "layout" in inspect.signature(render_case).parameters else {}
    render_case(probe_dir, case, scene.world, {**proxy, "conditions": False}, semantics=scene.semantics,
                gt=scene.reference, **extra)
    frames = sorted({0, proxy["frames"] // 5, 2 * proxy["frames"] // 5, 3 * proxy["frames"] // 5,
                     4 * proxy["frames"] // 5, proxy["frames"] - 1})
    contact_sheet(path / "proxy.mp4", path / "probe-sheet.jpg", frames)
    if case.get("start") == "gt":
        from .loop import _prepend_photo
        _prepend_photo(path / "gt-first-frame.png", path / "probe-sheet.jpg")
    check = read(path / "proxy-check.json")
    found = list(check["issues"])
    for group, parts in sorted((check.get("subject_through") or {}).items()):
        for name, depth in sorted(parts.items(), key=lambda kv: -kv[1]):
            found.append(f"Subject {group} passes through {name} ({depth:.2f} m)")
    return str(path / "probe-sheet.jpg"), found


def judge(issues: dict, accepted: dict | None) -> tuple[list[str], dict]:
    """(unresolved problems, accepted findings) given the builder's `notes.json` `probe` acceptances.

    `accepted` is {case_id: {"status": "accepted", "reason": ...}}; it covers only that case's
    world-continuity findings. Any other finding stays a problem.
    """
    accepted = accepted or {}
    problems, kept = [], {}
    for case_id, found in sorted(issues.items()):
        entry = accepted.get(case_id) or {}
        ok = entry.get("status") == "accepted" and len(str(entry.get("reason") or "").strip()) >= 15
        for issue in found:
            if ok and acceptable(issue):
                kept.setdefault(case_id, {"reason": entry["reason"], "findings": []})["findings"].append(issue)
            else:
                problems.append(f"{case_id}: {issue}")
    return problems, kept


def scene_proxy(base: dict, layout: dict, *, js=True) -> dict:
    """The package's proxy section: the build's proxy at the GT camera's fov and the photograph's aspect."""
    from copy import deepcopy
    from .loop import gt_aspect_size
    proxy = deepcopy(base)
    proxy["fov"] = float(layout["camera"]["horizontal_fov"])
    if base.get("match_gt_aspect", True):
        proxy["size"] = gt_aspect_size(proxy["size"][0], layout["camera"]["image"])
    if js:
        proxy["threejs"] = {"world": "module", "backend": "threejs"}
    return proxy


def package_module(scene_dir: Path, *, world: dict, layout: dict, program: Path, files, reference: Path,
                   scene_id: str, proxy: dict) -> Path:
    """A loadable scene package of a scene module (what compile writes, without the record)."""
    from .packaging import package
    from .threejs_program import module_layout
    scene_dir = Path(scene_dir)
    if scene_dir.exists():
        shutil.rmtree(scene_dir)
    module = scene_dir / "module"
    module.mkdir(parents=True)
    for name in files:
        shutil.copy2(Path(program) / name, module / name)
    write(module / "layout.json", module_layout(layout))
    scene, semantics, review, prompts = package(layout, world, scene_id=scene_id, reference="reference.png",
                                                proxy=proxy)
    from ...scene.controls import workspace as control_workspace
    controls = control_workspace(Path(program).parent, world)
    if controls is not None:
        semantics['controls'] = controls
        write(scene_dir / 'controls.json', controls)
    exploration_path = Path(program).parent / "exploration.json"
    if exploration_path.is_file():
        from ...scene.exploration import validate
        exploration = validate(read(exploration_path), world)
        write(scene_dir / "exploration.json", exploration)
        scene["exploration"] = "exploration.json"
    npc_path = Path(program).parent / 'npcs.json'
    if npc_path.is_file():
        from ...scene.npcs import validate as validate_npcs
        write(scene_dir / 'npcs.json', validate_npcs(read(npc_path), world))
        scene['npcs'] = 'npcs.json'
    for name, value in (("scene.json", scene), ("world.json", world), ("semantics.json", semantics),
                        ("review.json", review), ("prompts.json", prompts)):
        write(scene_dir / name, value)
    shutil.copy2(reference, scene_dir / "reference.png")
    return scene_dir
