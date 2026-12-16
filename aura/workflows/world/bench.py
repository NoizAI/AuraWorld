"""Run scene measurements and rendering checks in the builder workspace.

The delivery audit repeats the checks on a separate copy to keep builder
changes to local tools from affecting acceptance.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ...core import file_lock, read, require, sha256_file, write
from ...core.paths import PACKAGE_ROOT, PYTHON_EXECUTABLE
from . import align as aligner
from . import trace as traces
from .pictures import (
    IMAGE_MAX_SIDE,
    compare,
    detect,
    gridded,
    gt_size,
    plan,
    preview_sheet,
    reference_inventory,
    reference_problems,
    reference_report,
    reference_size as reference_size,
    render_view as render_view,
    save_picture,
    still_pose,
    view_problems,
    views,
)

SRC = PACKAGE_ROOT.parent

#: Files the agent writes and a later call (or the audit) carries forward.
AGENT_FILES = ("trace.json", "measure.py", "notes.json", "exploration.json", "npcs.json", "controls.json")
#: The agent's own analysis that is kept with a revision: scripts, tables and notes, not pictures.
KEPT_ANALYSIS = ("*.py", "*.json", "*.md", "*.txt", "*.csv")
KEPT_BYTES = 512 << 10

MEASURE_TIMEOUT = 600

#: Optional surface painters, copied into program/ once (the agent's file from then on).
PATTERNS = Path(__file__).resolve().parent / "assets" / "patterns.js"

#: Written by every ./wb measure from the layout; never the agent's file.
TERRAIN = "measured-terrain.js"

MEASURE_TEMPLATE = '''"""This scene's measurement: trace.json (GT pixels) -> layout.json (metres in the GT camera frame).

Run it with ./wb measure (never directly): the harness runs this same file, sandboxed, on delivery.
The default hands the trace to the engine's measurement, which puts every traced point on its own
camera ray over the measured ground. Extend `refine` for what this scene needs (derived placements,
seeded completion outside the photograph, extra data for world.js under layout["scene"]). Do not
change the camera or move an observed instance off the pixels it was traced at: ./wb align measures
the built world against the trace, not against this file.
"""
import json
from pathlib import Path

from PIL import Image

from aura.workflows.world.trace import measure_trace

here = Path(__file__).resolve().parent


def refine(layout, report, trace):
    """Scene-specific additions. Keep it deterministic (fixed seeds)."""
    layout.setdefault("scene", {})
    return layout, report


trace = json.loads((here / "trace.json").read_text())
photo = Image.open(here / "source" / "gt.bin").convert("RGB")
layout, report = measure_trace(trace, photo.size, photo, seed=1)
layout, report = refine(layout, report, trace)
(here / "layout.json").write_text(json.dumps(layout))
(here / "measure.json").write_text(json.dumps(report, indent=1))
'''

LAUNCHER = """#!/bin/sh
# The workbench instruments. ./wb help lists them. Engine-owned; edits are not used by the audit.
export WB_ROOT="$(cd "$(dirname "$0")" && pwd)"
@ENV@
exec "@PYTHON@" -c 'import sys; sys.path.insert(0, sys.argv[1]); from aura.workflows.world.bench import main; sys.exit(main(sys.argv[2:]))' "@SRC@" "$@"
"""

HELP = """./wb <command> ...   (all pixel coordinates are GT pixels of the full photograph, WxH in TASK.md)

reading the photograph
  zoom U0 V0 U1 V1 [--step N] [--name NAME]   crop of the full-resolution photograph with a labelled pixel
                                               grid -> analysis/zoom-NAME.jpg
  detect stripes|edges U0 V0 U1 V1 [--sat S] [--frac F] [--coherence C]
                                               vertical low-saturation stripes / coherent vertical edges in a
                                               band: prints columns, writes analysis/detect-*.jpg
  sample U0 V0 U1 V1                           the photograph's colour there: median, and low / mid / high luminance tiers
  trace-overlay [U0 V0 U1 V1]                  trace.json drawn on the photograph -> analysis/trace-overlay.jpg

measuring
  measure                                      check trace.json, run measure.py (sandboxed, as on delivery),
                                               print problems / scale checks; writes analysis/plan.jpg (top view)
  project X Y Z                                world point (m) -> GT pixel
  unproject U V [--level Z]                    GT pixel -> where its ray meets the measured ground (or plane z=Z)

building and checking
  preview                                      render program/ from the GT camera + three away views + top view
                                               -> analysis/preview.jpg, mechanical checks
  align [--all] [--item ID] [--box U0 V0 U1 V1]
                                               THE RULER: every traced instance against the built world
                                               -> table, analysis/align.jpg, .wb/align.json
  colour                                       each visible group's colour in the photograph vs the render, and
                                               every neighbouring pair the photograph separates but the render
                                               does not (INDISTINCT)
  compare U0 V0 U1 V1 [--name NAME]            GT | render | 50 % blend of one region, same grid
                                               -> analysis/compare-NAME.jpg
  review [--wait]                              when YOU judge the world ready: freeze it and send it to a
                                               separately configured reviewer (returns at once; keep
                                               working). --wait: wait up to 9 min and print its findings
  check                                        check the saved scene and review answers before handoff
  audit                                        optional full diagnostic including delivery probes
  views                                        render every anchor view of references/views.json (each must be
                                               inside the camera volume); with a generated reference: the
                                               comparison sheet analysis/ref-<id>.jpg, colours, GT overlap
  ref ID [ID ...]                              the same for some views
  probe --failed                               replay blocked camera positions and open views from the last audit
  probe --volume                               the camera volume: eyes over its ground at its lowest and highest
                                               height, eight headings, widest fov; every view that looks below
                                               the horizon at nothing, every eye inside geometry
  probe --full                                 the harness's moving-camera probe on the current files (minutes):
                                               designs the preview cases, renders them, prints each finding
  probe                                        replay the frames the last probe failed on against the current
                                               world, mark each hole -> analysis/probe.jpg (seconds)

your own scripts
  python FILE [ARGS]                           run FILE with the harness python (numpy, PIL, worldharness)
"""


# ------------------------------------------------------------------ the workspace

def create(root: Path, *, photo: Path, task: str, api: str, inherited: dict | None = None,
           settings: dict | None = None) -> dict:
    """Lay out a workbench (fresh, or carrying an earlier revision's agent files)."""
    from . import threejs_program as js
    root = Path(root).resolve()
    require(not root.exists() or not any(root.iterdir()), f"Workbench directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("analysis", ".wb", "source", "program"):
        (root / name).mkdir(exist_ok=True)
    shutil.copyfile(photo, root / "source" / "gt.bin")
    js.shrink(photo, root / "reference.jpg")
    js.detail_sheet(photo, root / "reference_detail.jpg")
    inherited = inherited or {}
    for name, content in (inherited.get("files") or {}).items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    if not (root / "measure.py").is_file():
        (root / "measure.py").write_text(MEASURE_TEMPLATE)
    shell = js.install_shell(root / "program")
    if not (root / "program" / PATTERNS.name).is_file():
        shutil.copyfile(PATTERNS, root / "program" / PATTERNS.name)
    write(root / "trace.schema.json", traces.SCHEMA)
    write(root / "notes.schema.json", NOTES_SCHEMA)
    if settings:
        write(root / "settings.json", settings)
    (root / "TASK.md").write_text(task)
    (root / "API.md").write_text(api)
    env = [f'export {k}="{v}"' for k, v in js._browser_env().items()]
    (root / "wb").write_text(LAUNCHER.replace("@ENV@", "\n".join(env)).replace("@PYTHON@", PYTHON_EXECUTABLE)
                             .replace("@SRC@", str(SRC)))
    (root / "wb").chmod(0o755)
    return {"root": root, "shell": {name: entry["sha256"] for name, entry in shell.items()}}


def collect(root: Path) -> dict:
    """{relative path: text} of everything the agent wrote that a revision keeps."""
    from . import threejs_program as js
    root = Path(root)
    files = {}
    for name in AGENT_FILES:
        if (root / name).is_file():
            files[name] = (root / name).read_text()
    for f in js.workspace_files(root):
        if f["path"] != TERRAIN:
            files["program/" + f["path"]] = f["content"]
    if (root / "references" / "views.json").is_file():
        files["references/views.json"] = (root / "references" / "views.json").read_text()
    for pattern in KEPT_ANALYSIS:
        for path in sorted((root / "analysis").glob(pattern)):
            if path.is_file() and path.stat().st_size <= KEPT_BYTES:
                files["analysis/" + path.name] = path.read_text(errors="replace")
    return files


# ------------------------------------------------------------------ measurement (sandboxed)

def _measurement_helpers(root: Path) -> list[Path]:
    """The optional inputs copied into the measurement sandbox."""
    return sorted(path for pattern in ("*.py", "*.json")
                  for path in (root / "analysis").glob(pattern)
                  if path.is_file() and path.stat().st_size <= 8 << 20)


def _measurement_inputs(root: Path) -> dict:
    paths = [root / name for name in ("trace.json", "measure.py", "source/gt.bin", "settings.json")]
    paths += _measurement_helpers(root)
    inputs = {str(path.relative_to(root)): sha256_file(path) if path.is_file() else None for path in paths}
    # The engine validates the camera and generates terrain as part of measurement.
    engine = Path(__file__).parent
    inputs["engine"] = {name: sha256_file(engine / name) for name in
                        ("bench.py", "trace.py", "measure.py", "align.py", "calibrate.py", "threejs_program.py",
                         "../../world/volume.py", "../../world/geometry.py")}
    return inputs


def _measurement_outputs(root: Path) -> dict:
    return {name: sha256_file(root / name) if (root / name).is_file() else None
            for name in (".wb/layout.json", ".wb/measure.json", "program/" + TERRAIN)}


def run_measure(root: Path, out: Path) -> tuple[dict | None, dict | None, list[str]]:
    """Run `root/measure.py` on `root/trace.json` in a fresh sandboxed directory; (layout, report, problems).

    The same call serves `./wb measure` and the delivery audit, so the agent's number is the harness's.
    """
    from .threejs_program import _sandbox_prefix, child_env
    root, out = Path(root), Path(out)
    for name in ("trace.json", "measure.py"):
        if not (root / name).is_file():
            return None, None, [f"{name} is missing"]
    work = Path(tempfile.mkdtemp(prefix="wb-measure-"))
    try:
        (work / "source").mkdir()
        shutil.copyfile(root / "source" / "gt.bin", work / "source" / "gt.bin")
        for name in ("trace.json", "measure.py"):
            shutil.copyfile(root / name, work / name)
        if (root / "analysis").is_dir():
            (work / "analysis").mkdir()
            for path in _measurement_helpers(root):
                shutil.copyfile(path, work / "analysis" / path.name)
        # Saved measurement scripts can still import the trace module under its original name.
        runner = ("import runpy, sys, os; sys.path.insert(0, sys.argv[2]); sys.path.insert(0, sys.argv[1]); "
                  "from aura.workflows.world import trace; sys.modules['aura.worldbuild.trace'] = trace; "
                  "os.chdir(sys.argv[1]); runpy.run_path(sys.argv[1] + '/measure.py', run_name='__main__')")
        prefix, _ = _sandbox_prefix()
        try:
            done = subprocess.run(prefix + [PYTHON_EXECUTABLE, "-I", "-c", runner, str(work), str(SRC)],
                                  cwd=work, env=child_env(work), capture_output=True, timeout=MEASURE_TIMEOUT)
        except subprocess.TimeoutExpired:
            return None, None, [f"measure.py did not finish within {MEASURE_TIMEOUT} s"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "measure.log").write_bytes(done.stdout[-20000:] + b"\n--- stderr ---\n" + done.stderr[-20000:])
        if done.returncode != 0:
            tail = done.stderr.decode(errors="replace").strip().splitlines()[-10:]
            return None, None, ["measure.py failed:\n" + "\n".join(tail)]
        if not (work / "layout.json").is_file():
            return None, None, ["measure.py wrote no layout.json"]
        layout = json.loads((work / "layout.json").read_text())
        report = json.loads((work / "measure.json").read_text()) if (work / "measure.json").is_file() else \
            {"problems": [], "warnings": []}
        return layout, report, list(report.get("problems") or [])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def check_layout(layout: dict, trace: dict, image_size) -> list[str]:
    """A layout the rest of the engine can use, measured with the camera the trace states."""
    problems = []
    for key in ("camera", "ground", "items", "sites", "title"):
        if key not in layout:
            problems.append(f"layout.json has no {key!r}")
    if problems:
        return problems
    camera = aligner.camera_of(trace, image_size)
    cam = layout["camera"]
    stated = trace["camera"]
    if list(cam.get("image") or []) != list(image_size):
        problems.append(f"layout camera image {cam.get('image')} is not the photograph's {list(image_size)}")
    for key, want in (("horizontal_fov", stated["horizontal_fov"]), ("horizon_row", stated["horizon_row"]),
                      ("eye_height", stated["eye_height"]), ("pitch_deg", camera.pitch)):
        if abs(float(cam.get(key, float("nan"))) - float(want)) > 1e-3 or not math.isfinite(float(cam.get(key, 0))):
            problems.append(f"layout camera {key} {cam.get(key)} differs from the trace's camera ({want:.4f}); "
                            "measure.py must not move the camera")
    g = layout["ground"]
    if not all(k in g for k in ("xs", "ys", "z", "floor_z")):
        problems.append("layout ground must carry the measured grid (xs, ys, z, floor_z)")
    for item in trace["items"]:
        built = layout["items"].get(item["id"])
        if built is None:
            problems.append(f"layout has no item {item['id']!r} although the trace has it")
            continue
        missing = {i["id"] for i in item["instances"]} - {str(i.get("id")) for i in built.get("instances", [])}
        if missing and item["salient"]:
            problems.append(f"{item['id']}: instances {sorted(missing)[:6]} were traced but not measured")
    if not layout["sites"] or list(layout["sites"][0][:2]) != [0.0, 0.0]:
        problems.append("layout sites must start with the GT camera at (0, 0)")
    return problems


def volume_ground_problems(layout) -> list[str]:
    """The measured ground must reach under every eye of the camera volume."""
    from ...world.volume import grid
    g = layout["ground"]
    x0, x1, y0, y1 = min(g["xs"]), max(g["xs"]), min(g["ys"]), max(g["ys"])
    outside = [(round(x, 1), round(y, 1)) for x, y in grid(layout["camera_volume"]) if not (x0 <= x <= x1 and y0 <= y <= y1)]
    return [f"the camera volume reaches beyond the measured ground at {outside[:6]}: extend terrain.extent "
            "in trace.json (with room to look further)"] if outside else []


def measure_step(root: Path, *, history=True, reuse=False) -> dict:
    """Serialize local measurements and repeat once if their inputs changed during execution."""
    root = Path(root)
    binding = root / ".wb" / "measurement.json"
    with file_lock(root / ".wb" / "measurement.lock"):
        for attempt in range(2):
            inputs = _measurement_inputs(root)
            if reuse and not attempt and binding.is_file():
                try:
                    cached = read(binding)
                    if (isinstance(cached, dict) and cached.get("status") == "PASS"
                            and cached.get("inputs") == inputs and cached.get("outputs") == _measurement_outputs(root)):
                        report = read(root / ".wb" / "measure.json")
                        return {"problems": [], "warnings": report.get("warnings") or [], "report": report}
                except (ValueError, OSError):
                    pass  # An unreadable cache is a miss.
            write(binding, {"inputs": inputs, "status": "INVALID"})
            state = _measure_once(root, history)
            if inputs == _measurement_inputs(root):
                if "report" in state:
                    write(binding, {"inputs": inputs, "outputs": _measurement_outputs(root),
                                    "status": "FAIL" if state["problems"] else "PASS"})
                if attempt:
                    state["warnings"].append("Repeated local measurement after an input change")
                return state
        state["problems"].append("Measurement inputs kept changing. Finish editing before measuring again.")
        return state


def _measure_once(root, history):
    state = {"problems": [], "warnings": []}
    try:
        trace = read(root / "trace.json")
    except Exception as error:  # noqa: BLE001 - the agent's file
        return {**state, "problems": [f"trace.json cannot be read: {error}"]}
    image_size = Image.open(root / "source" / "gt.bin").size
    state["problems"] += traces.conforms(trace, traces.SCHEMA)
    if not state["problems"]:
        state["problems"] += traces.check(trace, image_size)
    if history:
        _snapshot(root, trace)
    if state["problems"]:
        return state
    layout, report, problems = run_measure(root, root / ".wb")
    state["problems"] += problems
    if layout is None:
        return state
    state["problems"] += check_layout(layout, trace, image_size)
    settings = read(root / "settings.json") if (root / "settings.json").is_file() else {}
    if settings.get("camera_reach") is not None:
        # The volume is the build's, not the agent's: set from the build's reach and the trace's eye.
        from ...world.volume import from_reach
        layout["camera_volume"] = from_reach(settings["camera_reach"], float(trace["camera"]["eye_height"]))
        state["problems"] += volume_ground_problems(layout)
    state["warnings"] += list((report or {}).get("warnings") or [])
    state["report"] = report
    write(root / ".wb" / "layout.json", layout)
    write(root / ".wb" / "measure.json", report or {})
    (root / "program" / TERRAIN).write_text(_terrain(layout))
    return state


def _terrain(layout):
    from .threejs_program import terrain_helper
    return terrain_helper(layout)


def _snapshot(root: Path, trace: dict):
    """Every measured trace is kept, so the evidence's history survives the agent's edits."""
    text = json.dumps(trace, sort_keys=True)
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    folder = root / ".wb" / "history"
    folder.mkdir(parents=True, exist_ok=True)
    if not any(p.name.endswith(digest + ".json") for p in folder.glob("*.json")):
        index = len(list(folder.glob("*.json"))) + 1
        (folder / f"{index:03d}-{digest}.json").write_text(text)


# ------------------------------------------------------------------ rendering (cached)

def _program_digest(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted((root / "program").glob("*")):
        if path.is_file() and path.suffix in (".js", ".json"):
            h.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    layout = root / ".wb" / "layout.json"
    h.update(layout.read_bytes() if layout.is_file() else b"")
    return h.hexdigest()


def render(root: Path, *, force=False, image_only=False) -> dict:
    """Build program/ on the engine page and render the GT camera with an identity pass (cached).

    Returns {"world", "problems", "image", "masks", "mask_size"}; reuses `.wb/render/` while neither
    program/ nor the measured layout changed. Image comparisons need only the cached RGB frame.
    """
    from ...proxy import threejs
    from ...world.geometry import state_at
    from .checks import assembly_checks, measured_height_checks, visibility_checks
    from .threejs_program import check_world
    from .threejs_program import module_layout, tag_instances
    root = Path(root)
    cache = root / ".wb" / "render"
    digest = _program_digest(root)
    if not force and (cache / "key").is_file() and (cache / "key").read_text() == digest:
        image = Image.open(cache / "gt.png").convert("RGB")
        if image_only:
            return {"image": image}
        with np.load(cache / "labels.npz") as archive:
            labels = archive["labels"]
        ids = read(cache / "ids.json")
        masks = threejs.entity_masks(labels, {name: i for i, name in enumerate(ids, 1)})
        return {"world": read(cache / "world.json"), "problems": read(cache / "problems.json"),
                "image": image, "masks": masks,
                "mask_size": tuple(read(cache / "size.json")), "cached": True}
    layout = read(root / ".wb" / "layout.json")
    size = gt_size(layout["camera"]["image"])
    cam = layout["camera"]
    shutil.rmtree(cache, ignore_errors=True)
    cache.mkdir(parents=True)
    with threejs.Page(root / "program", width=size[0], height=size[1]) as page:
        try:
            page.init(module_layout(layout))
            world = tag_instances(page.export(), layout)
        except Exception as error:  # noqa: BLE001 - the module's own failure is the answer
            return {"world": None, "problems": [f"the page could not build program/world.js: {error}"[:1500]]}
        state = state_at(world, still_pose([0, 0, 0], cam["target"], cam["horizontal_fov"]), 0)
        image = page.shot(state, [], size=size)
        masks = page.masks(state, [])
    problems = check_world(world) + measured_height_checks(world, layout) + \
        assembly_checks(world, layout)["problems"] + visibility_checks(world, layout, masks, size)["problems"]
    ids = sorted(masks)
    labels = np.zeros((size[1], size[0]), dtype=np.uint32)
    for i, name in enumerate(ids):
        labels[masks[name]] = i + 1
    np.savez_compressed(cache / "labels.npz", labels=labels)
    write(cache / "ids.json", ids)
    write(cache / "size.json", list(size))
    write(cache / "world.json", world)
    write(cache / "problems.json", problems)
    image.save(cache / "gt.png")
    (cache / "key").write_text(digest)
    return {"world": world, "problems": problems, "image": image, "masks": masks, "mask_size": tuple(size)}


def _alignment_inputs(root):
    return [_program_digest(root), sha256_file(root / "trace.json"), sha256_file(root / "source/gt.bin")]


def _cached_alignment(root):
    """Only interactive workbench commands may reuse this report."""
    path = root / ".wb" / "align.json"
    binding = path.with_suffix(".inputs.json")
    try:
        if read(binding) == [*_alignment_inputs(root), sha256_file(path)]:
            return read(path)
    except (OSError, ValueError):
        return None


def align_step(root: Path, rendered: dict) -> dict:
    """Compute fresh alignment and colour evidence for the current render."""
    path = root / ".wb" / "align.json"
    key = _alignment_inputs(root)
    report = aligner.align(rendered["world"], read(root / ".wb" / "layout.json"), read(root / "trace.json"),
                           masks=rendered["masks"], mask_size=rendered["mask_size"])
    if rendered.get("image") is not None and rendered["masks"]:
        report["colour"] = aligner.colour(rendered["masks"], rendered["image"],
                                          Image.open(root / "source" / "gt.bin"))
    write(path, report)
    write(path.with_suffix(".inputs.json"), [*key, sha256_file(path)])
    return report


# ------------------------------------------------------------------ notes and the audit

NOTES_SCHEMA = {
    "type": "object", "additionalProperties": True, "required": ["verdict", "summary"],
    "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "REWORK"],
                    "description": "PASS when the saved scene matches the photograph and is ready for delivery checks"},
        "summary": {"type": "string", "minLength": 20, "description": "what the world is now, honestly"},
        "next_steps": {"type": "string", "description": "required with REWORK: what the next call does first"},
        "delivery_requested": {"type": "boolean", "description": "ask harness to export this delivery and pause advancement"},
        "alignment": {"type": "object", "additionalProperties": {
            "type": "object", "required": ["status", "reason"], "additionalProperties": False,
            "properties": {"status": {"type": "string", "enum": ["accepted"]},
                           "reason": {"type": "string", "minLength": 15}}},
            "description": "every instance/region ./wb align still marks OFF, keyed by its id, with why the "
                           "deviation is right (evidence you checked in a zoom)"},
        "colour": {"type": "object", "additionalProperties": {
            "type": "object", "required": ["status", "reason"], "additionalProperties": False,
            "properties": {"status": {"type": "string", "enum": ["accepted"]},
                           "reason": {"type": "string", "minLength": 15}}},
            "description": "INDISTINCT colour pairs of ./wb colour you accept, keyed 'a|b', with why"},
        "references": {"type": "object", "additionalProperties": {
            "type": "object", "required": ["verdict", "reason"], "additionalProperties": False,
            "properties": {"verdict": {"type": "string", "enum": ["consistent", "accepted", "discarded"]},
                           "reason": {"type": "string", "minLength": 15}}},
            "description": "every generated reference view, keyed by view id: consistent with the world and with "
                           "the photograph where both show the same place, accepted with why, or discarded "
                           "with why (also set generate=false; excluded from the deliverable)"},
        "review": {"type": "object", "required": ["request", "digest", "findings"],
                   "description": "your answer to the newest ./wb review: its request number and snapshot digest, and "
                                  "for every finding id {status: fixed, how} or {status: not_fixed, why}"},
        "volume": {"type": "object", "required": ["status", "reason"], "additionalProperties": False,
                   "properties": {"status": {"type": "string", "enum": ["accepted"]},
                                  "reason": {"type": "string", "minLength": 15}},
                   "description": "accept the remaining open camera-volume views (never an eye inside geometry)"},
        "probe": {"type": "object", "additionalProperties": {
            "type": "object", "required": ["status", "reason"], "additionalProperties": False,
            "properties": {"status": {"type": "string", "enum": ["accepted"]},
                           "reason": {"type": "string", "minLength": 15}}},
            "description": "probe cases whose world-continuity findings (a hole, no ground under a downward look) "
                           "you accept, keyed by case id, with why; every other probe finding must be fixed"},
        "evidence_changes": {"type": "array", "items": {"type": "object"},
                             "description": "trace.json changes made after building, each with the zoom that "
                                            "showed the earlier evidence was wrong"},
    },
}


def check_notes(notes, align_report=None) -> list[str]:
    problems = traces.conforms(notes, NOTES_SCHEMA, where="notes.json")
    if problems or not isinstance(notes, dict):
        return problems or ["notes.json must be an object"]
    if notes["verdict"] == "REWORK" and not str(notes.get("next_steps") or "").strip():
        problems.append("notes.json: a REWORK needs next_steps")
    if notes["verdict"] == "PASS" and align_report is not None:
        accepted = notes.get("alignment") or {}
        open_ = [k for k in align_report["summary"]["off"] if k not in accepted]
        if open_:
            problems.append(f"{len(open_)} instances/regions are still OFF in ./wb align and carry no accepted "
                            f"reason in notes.alignment: {open_[:12]}")
        colours = notes.get("colour") or {}
        flat = [k for k in (align_report.get("colour") or {}).get("indistinct", []) if k not in colours]
        if flat:
            problems.append(f"{len(flat)} neighbouring colour pairs the photograph separates are indistinct in the "
                            f"render (./wb colour) and carry no accepted reason in notes.colour: {flat[:12]}")
    return problems


def audit(root: Path, *, proxy: dict | None = None, caches=(), peer_review=True, static_only=False) -> dict:
    """Check saved files. Only the delivery audit can certify volume and moving-camera probes."""
    from .checks import checks as world_checks
    root = Path(root)
    result = {"problems": [], "warnings": []}
    if static_only:
        result["scope"] = "static"
    # The trusted delivery audit always measures its own copy from scratch.
    measured = measure_step(root, reuse=static_only)
    result["problems"] += measured["problems"]
    result["warnings"] += measured["warnings"]
    if measured["problems"]:
        return _finish(root, result)
    # The same refusal the package compile applies to the module's files (names, sizes, imports).
    from .threejs_program import check_files, workspace_files
    result["problems"] += [f"program/: {p}" for p in check_files(workspace_files(root))]
    rendered = render(root)
    if rendered["world"] is None:
        result["problems"] += rendered["problems"]
        return _finish(root, result)
    result["problems"] += rendered["problems"]
    layout, trace = read(root / ".wb" / "layout.json"), read(root / "trace.json")
    proxy = {"size": gt_size(layout["camera"]["image"], 768), "near_clip": 0.05, "far_clip": 600.0,
             "camera_probe_radius": 0.12, **(proxy or {})}
    from .threejs_program import world_document
    document = world_document(rendered["world"], layout, layout["title"])
    settings = read(root / 'settings.json') if (root / 'settings.json').is_file() else {}
    from ...scene.npcs import validate as validate_npcs
    from .npcs import check_roster
    npc_file = root / "npcs.json"
    try:
        actors = validate_npcs(read(npc_file), document)["actors"] if npc_file.is_file() else []
        check_roster(settings.get("npc_request") or {}, actors)
    except (ValueError, KeyError, TypeError) as error:
        result["problems"].append(f"npcs.json: {error}")
        return _finish(root, result)
    from ...scene.controls import workspace as control_workspace
    try:
        result['controls'] = control_workspace(root, document, required=bool(settings.get('controls_required')))
    except (ValueError, KeyError, TypeError) as error:
        result['problems'].append(f'controls.json: {error}')
        return _finish(root, result)
    if (root / "exploration.json").is_file():
        from ...scene.exploration import validate
        try:
            validate(read(root / "exploration.json"), document)
        except (ValueError, KeyError, TypeError) as error:
            result["problems"].append(f"exploration.json: {error}")
            return _finish(root, result)
    # Check the same material and transparency handling used by proxy rendering.
    from ...proxy import threejs
    from .threejs_program import module_layout
    with threejs.Page(root / "program", width=proxy["size"][0], height=proxy["size"][1]) as page:
        page.init(module_layout(layout))
        report = world_checks(document, layout, trace, root / ".wb" / "checks", proxy,
                              root / "source" / "gt.bin", omitted=rendered["world"].get("omitted", []), page=page)
    result["problems"] += [p for p in report["problems"] if p not in result["problems"]]
    result["warnings"] += [w for w in report["warnings"] if "3 % of the image width" not in w]
    report_align = align_step(root, rendered)
    result["align"] = report_align["summary"]
    settings = read(root / "settings.json") if (root / "settings.json").is_file() else {}
    if not result["problems"]:
        result["problems"] += view_problems(root, read(root / ".wb" / "layout.json"))
        result["problems"] += reference_problems(root, required=settings.get("references_required"))
    if not static_only and not result["problems"]:
        fingerprint = geometry_fingerprint(root, rendered)
        result["fingerprint"] = fingerprint
        reused = _reuse(root, fingerprint, list(caches) + [root / ".wb" / "cache"])
        if reused:
            result["reused"] = reused
        volume = read(root / ".wb" / "volume.json") if reused else volume_probe(root, rendered)
        result["volume"] = {k: volume.get(k) for k in ("views", "eyes", "fov", "collision_eyes", "sampling")}
        try:
            accepted_volume = (read(root / "notes.json").get("volume") or {})
        except Exception:  # noqa: BLE001
            accepted_volume = {}
        for problem in volume["problems"]:
            # Open views may be accepted as a whole with a reason; an eye inside geometry may not.
            if problem.startswith("camera eye") or not (accepted_volume.get("status") == "accepted"
                                                         and len(str(accepted_volume.get("reason") or "")) >= 15):
                result["problems"].append(problem)
    if not static_only and not result["problems"]:
        probed = full_probe(root, rendered, read(root / "settings.json") if (root / "settings.json").is_file()
                            else {}, reuse=bool(reused))
        # A design failure returns before writing probe artifacts; old files may still exist.
        if "cases" in probed:
            _store(root, fingerprint, list(caches)[:1] + [root / ".wb" / "cache"])
        result["problems"] += probed["problems"]
        result["probe"] = {"cases": probed.get("cases"), "accepted": probed["accepted"]}
    try:
        notes = read(root / "notes.json")
    except Exception as error:  # noqa: BLE001
        notes = None
        result["problems"].append(f"notes.json: {error}")
    if notes is not None:
        result["problems"] += check_notes(notes, report_align)
        if peer_review and settings.get("review") and isinstance(notes, dict) and notes.get("verdict") == "PASS":
            from . import review
            if not review.answered_in(root, settings.get("revision")):
                result["problems"].append("no answered ./wb review in this call: every call is reviewed at least "
                                          "once; ask for a review when you judge the world ready, answer its "
                                          "findings in notes.json review, then deliver")
            result["problems"] += review.check_answers(root, notes)
        result["verdict"] = notes.get("verdict") if isinstance(notes, dict) else None
    return _finish(root, result)


def geometry_fingerprint(root: Path, rendered: dict) -> str:
    """Bind the camera-volume and moving-camera inputs (world material-only changes excluded):
    the world's geometry, joints and collision flags, measured layout and assets, proxy and design settings,
    and the implementation that places diagnostic subjects on support surfaces."""
    root = Path(root)
    layout = read(root / ".wb" / "layout.json")
    settings = read(root / "settings.json") if (root / "settings.json").is_file() else {}
    assets = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in ("source/gt.bin", "controls.json", "exploration.json") if (root / name).is_file()}
    h = hashlib.sha256()
    for e in sorted(rendered["world"]["entities"], key=lambda e: e["id"]):
        h.update(json.dumps({k: e.get(k) for k in ("id", "vertices", "indices", "position", "quaternion",
                                                    "collision", "motion", "parent", "scope")},
                            sort_keys=True, separators=(",", ":")).encode())
    h.update(json.dumps({"joints": rendered["world"].get("joints"), "layout": layout, "assets": assets,
                         "probe_contract": 4,
                         "volume_render_limit": VOLUME_RENDER_POSITIONS,
                         "volume_render_anchors": _volume_render_anchors(root),
                         "proxy": settings.get("proxy"), "design": settings.get("design"),
                         "scene": settings.get("scene_id")}, sort_keys=True, default=str).encode())
    for implementation in ('proxy/render.py', 'proxy/threejs.py', 'proxy/page/shell.js',
                           'scene/subjects.py', 'world/support.py', 'workflows/world/probing.py',
                           'workflows/world/packaging.py', 'workflows/world/bench.py', 'workflows/world/pictures.py'):
        h.update((PACKAGE_ROOT / implementation).read_bytes())
    if (root / 'npcs.json').is_file():
        h.update(json.dumps(read(root / 'npcs.json'),sort_keys=True,separators=(',',':')).encode())
        for implementation in ('world/behavior.py','proxy/npcs.py'):
            h.update((PACKAGE_ROOT / implementation).read_bytes())
    return h.hexdigest()


CACHED = ("volume.json", "probe-full.json", "probe-run")


def _reuse(root, fingerprint, caches) -> str | None:
    """Copy an earlier camera-volume and probe result for exactly this geometry into .wb/; its source."""
    for cache in caches:
        entry = Path(cache) / fingerprint
        if all((entry / name).exists() for name in CACHED):
            for name in CACHED:
                target = Path(root) / ".wb" / name
                if target.is_dir():
                    shutil.rmtree(target)
                (shutil.copytree if (entry / name).is_dir() else shutil.copyfile)(entry / name, target)
            return str(entry)
    return None


def _store(root, fingerprint, caches):
    for cache in caches:
        entry = Path(cache) / fingerprint
        if entry.exists() or not all((Path(root) / ".wb" / name).exists() for name in CACHED):
            continue
        entry.mkdir(parents=True)
        for name in CACHED:
            source = Path(root) / ".wb" / name
            (shutil.copytree if source.is_dir() else shutil.copyfile)(source, entry / name)


def _finish(root, result):
    result["status"] = "PASS" if not result["problems"] else "FAIL"
    name = "check.json" if result.get("scope") == "static" else "audit.json"
    write(Path(root) / ".wb" / name, result)
    return result


# ------------------------------------------------------------------ the command line

def _floats(args, n):
    require(len(args) >= n, f"expected {n} numbers")
    return [float(a) for a in args[:n]]


def _option(args, name, default=None, cast=str):
    if name in args:
        i = args.index(name)
        require(i + 1 < len(args), f"{name} needs a value")
        value = cast(args[i + 1])
        del args[i:i + 2]
        return value
    return default


def _flag(args, name):
    if name in args:
        args.remove(name)
        return True
    return False


def _measured(root):
    root = Path(root)
    state = measure_step(root, reuse=True)
    require(not state["problems"], "measurement failed: " + "; ".join(state["problems"]))
    return read(root / ".wb" / "layout.json")


def _print_measure(state):
    report = state.get("report") or {}
    for p in state["problems"]:
        print("PROBLEM: " + p)
    for w in state["warnings"][:20]:
        print("warning: " + w)
    for s in report.get("scale_checks", []):
        print(f"scale check {s['label']}: measured {s['measured']} m, expected {s['expected']} m")
    for key, value in list((report.get("residuals") or {}).items())[:20]:
        print(f"corner fit {key}: {value} px rms")


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(os.environ.get("WB_ROOT") or ".").resolve()
    if not args or args[0] in ("help", "-h", "--help"):
        print(HELP)
        return 0
    command, args = args[0], args[1:]
    photo = lambda: Image.open(root / "source" / "gt.bin").convert("RGB")  # noqa: E731
    out = root / "analysis"
    if command == "zoom":
        step = _option(args, "--step", None, int)
        name = _option(args, "--name", None)
        box = _floats(args, 4)
        name = name or "-".join(str(int(c)) for c in box)
        path = save_picture(gridded(photo(), box, step=step), out / f"zoom-{name}.jpg")
        print(f"wrote {path.relative_to(root)} (GT pixels {box}; grid labels are GT coordinates)")
    elif command == "detect":
        require(args and args[0] in ("stripes", "edges"), "detect stripes|edges U0 V0 U1 V1")
        mode = args.pop(0)
        sat, frac = _option(args, "--sat", 70, float), _option(args, "--frac", 0.55, float)
        coherence = _option(args, "--coherence", 0.33, float)
        box = _floats(args, 4)
        found, view = detect(photo(), box, mode, sat=sat, frac=frac, coherence=coherence)
        path = save_picture(view, out / f"detect-{mode}-{'-'.join(str(int(c)) for c in box)}.jpg")
        print(json.dumps(found))
        print(f"{len(found)} {mode} in {box}; drawn in {path.relative_to(root)} (candidates, not facts: confirm "
              "with ./wb zoom)")
    elif command == "sample":
        box = _floats(args, 4)
        pixels = traces._pixels(photo(), box)
        pal = traces.palette(pixels)
        require(pal, f"no pixels in {box}")
        print(f"GT {box}: median {traces._hex(np.median(pixels, axis=0))}  low {pal['low']}  mid {pal['mid']}  "
              f"high {pal['high']}  ({len(pixels)} px)")
    elif command == "trace-overlay":
        drawn = traces.draw(read(root / "trace.json"), photo())
        box = _floats(args, 4) if len(args) >= 4 else (0, 0, drawn.width, drawn.height)
        path = save_picture(gridded(drawn, box), out / "trace-overlay.jpg")
        print(f"wrote {path.relative_to(root)}")
    elif command == "measure":
        state = measure_step(root, reuse=True)
        _print_measure(state)
        if not state["problems"]:
            layout = read(root / ".wb" / "layout.json")
            save_picture(plan(layout), out / "plan.jpg")
            counts = {k: len(v["instances"]) for k, v in layout["items"].items()}
            print(f"measured {sum(counts.values())} instances in {len(counts)} items; top view analysis/plan.jpg")
        print("measure: " + ("FAIL" if state["problems"] else "OK"))
        return 2 if state["problems"] else 0
    elif command == "project":
        layout = _measured(root)
        camera = aligner.camera_of(read(root / "trace.json"), layout["camera"]["image"])
        px, front = aligner.project(camera, np.asarray([_floats(args, 3)]))
        print("behind the camera" if not front[0] else f"u {px[0][0]:.1f}  v {px[0][1]:.1f}")
    elif command == "unproject":
        from .measure import Ground, Measure
        layout = _measured(root)
        level = _option(args, "--level", None, float)
        u, v = _floats(args, 2)
        cam = layout["camera"]
        m = Measure(cam["image"], cam["horizontal_fov"], cam["horizon_row"], Ground.from_json(layout["ground"]))
        p = m.hit(u, v, level)
        print(f"x {p[0]:.3f}  y {p[1]:.3f}  z {p[2]:.3f}  (range {math.hypot(p[0], p[1]):.2f} m)")
    elif command == "review":
        from . import review
        if _flag(args, "--wait"):
            return review.wait(root)
        record = review.request(root)
        print(f"review {record['request']} requested on snapshot {record['digest'][:12]} "
              f"({len(record['pictures'])} pictures in review/{record['request']}/pictures). Keep working; "
              "./wb review --wait prints the findings when they arrive.")
    elif command in ("preview", "align", "compare", "colour"):
        _measured(root)
        report = _cached_alignment(root) if command != "compare" else None
        if command in ("preview", "compare") or report is None:
            rendered = render(root, image_only=command == "compare")
            if "image" not in rendered:
                for p in rendered["problems"]:
                    print("PROBLEM: " + p)
                return 2
            if command != "compare" and report is None:
                report = align_step(root, rendered)
        if command == "preview":
            for p in rendered["problems"]:
                print("PROBLEM: " + p)
            path = save_picture(preview_sheet(root, rendered), out / "preview.jpg")
            tris = sum(len(e["indices"]) // 3 for e in rendered["world"]["entities"])
            print(f"{len(rendered['world']['entities'])} entities, {tris} triangles; wrote {path.relative_to(root)}")
            print(f"alignment: {len(report['summary']['off'])} OFF (./wb align for the table)")
        elif command == "align":
            show_all = _flag(args, "--all")
            item = _option(args, "--item", None)
            box = _floats(args[args.index("--box") + 1:], 4) if "--box" in args else None
            shown = report
            if item:
                shown = {**report, "instances": [r for r in report["instances"] if r["item"] == item],
                         "regions": [r for r in report["regions"] if r["region"] == item]}
            print(aligner.table(shown, limit=200 if show_all or item else 60, only_off=not (show_all or item)))
            path = save_picture(aligner.overlay(shown, photo(), box=box, max_side=IMAGE_MAX_SIDE), out / "align.jpg")
            print(f"overlay {path.relative_to(root)}: green traced, red built, yellow OFF")
            if report.get("colour"):
                print(f"colour: {len(report['colour']['indistinct'])} INDISTINCT neighbouring pairs (./wb colour)")
        elif command == "colour":
            print(aligner.colour_table(report, limit=40))
        else:
            name = _option(args, "--name", None)
            box = _floats(args, 4)
            name = name or "-".join(str(int(c)) for c in box)
            path = save_picture(compare(root, rendered, box), out / f"compare-{name}.jpg")
            print(f"wrote {path.relative_to(root)}")
    elif command in ("check", "audit"):
        settings = read(root / "settings.json") if (root / "settings.json").is_file() else {}
        result = audit(root, proxy=settings.get("proxy"), static_only=command == "check")
        for entry in reference_inventory(root):
            print(f"REFERENCE MASTER: {entry['path']} {entry['size'][0]}x{entry['size'][1]}; "
                  "generated.jpg is only a display thumbnail, not the generation delivery")
        for p in result["problems"]:
            print("PROBLEM: " + p)
        for w in result["warnings"][:15]:
            print("warning: " + w)
        print(f"{command}: {result['status']}" + (f" (notes verdict {result.get('verdict')})" if "verdict" in result
                                              else ""))
        return 0 if result["status"] == "PASS" else 2
    elif command in ("views", "ref"):
        layout = _measured(root)
        problems = view_problems(root, layout)
        for p in problems:
            print("PROBLEM: " + p)
        if problems:
            return 2
        rendered = render(root)
        if rendered["world"] is None:
            print("\n".join("PROBLEM: " + p for p in rendered["problems"]))
            return 2
        wanted = [v for v in views(root) if command == "views" or v["id"] in args]
        require(wanted, "no such view in references/views.json")
        for view in wanted:
            report = reference_report(root, rendered, view)
            if not report["generated"]:
                print(f"{view['id']}: rendered references/{view['id']}/render.jpg; no generated reference yet"
                      + (" (requested: generate)" if view.get("generate") else ""))
                continue
            print(f"REFERENCE MASTER: {report['source_file']} "
                  f"{report['source_size'][0]}x{report['source_size'][1]}; "
                  "generated.jpg is only a display thumbnail, not the generation delivery")
            gt = report["gt_overlap"]
            c = report["colour"]
            print(f"{view['id']}: analysis/ref-{view['id']}.jpg | shared with GT {gt['shared_fraction']:.0%}, "
                  f"median dE to the photograph {gt['median_delta']} (p90 {gt.get('p90_delta')}) | "
                  f"{len(c['indistinct'])} INDISTINCT pairs against the reference")
            for g in c["groups"][:8]:
                print(f"    {g['group']:24} reference {g['gt_hex']}  render {g['render_hex']}  dE {g['delta']}")
        return 0
    elif command == "probe" and _flag(args, "--failed"):
        source = root / "source/failed-views.json"
        if not source.is_file():
            print("No saved camera failures to replay. Check the audit message for other issues.")
            return 2
        layout = _measured(root)
        previous = read(source)
        poses = previous["failing"]
        rendered = render(root)
        require(rendered.get("world") is not None, "; ".join(rendered["problems"]))
        world = rendered["world"]
        eyes = [row["eye"] for row in previous["blocked"]]
        blocked = _blocked_eyes(layout, world, eyes) if eyes else []
        failed = _depth_views(root, world, poses, previous["fov"]) if poses else []
        write(root / ".wb/failed-views.json", {"blocked": blocked, "failing": failed})
        print(f"{len(blocked)}/{len(eyes)} positions still blocked, {len(failed)}/{len(poses)} views still open.")
        print("See .wb/failed-views.json. The delivery audit checks the full camera volume.")
        return 2 if blocked or failed else 0
    elif command == "probe" and _flag(args, "--volume"):
        _measured(root)
        rendered = render(root)
        if rendered["world"] is None:
            print("\n".join("PROBLEM: " + p for p in rendered["problems"]))
            return 2
        report = volume_probe(root, rendered)
        print(f"camera volume: {report['views']} views from {report['eyes']} eyes at fov {report.get('fov')}")
        for p in report["problems"]:
            print("PROBLEM: " + p)
        for r in report.get("failing", [])[:20]:
            print(f"  open: eye {r['eye']} yaw {r['yaw']} pitch {r['pitch']} ({r['open_cells']} cells)")
        if report.get("failing"):
            print("worst views drawn in analysis/volume.jpg (red = looking below the horizon at nothing)")
        return 2 if report["problems"] else 0
    elif command == "probe" and _flag(args, "--full"):
        _measured(root)
        rendered = render(root)
        if rendered["world"] is None:
            print("\n".join("PROBLEM: " + p for p in rendered["problems"]))
            return 2
        settings = read(root / "settings.json") if (root / "settings.json").is_file() else {}
        report = full_probe(root, rendered, settings)
        for case_id, found in sorted(report["issues"].items()):
            print(f"{case_id}: " + ("; ".join(found) if found else "ok"))
        for case_id, entry in report["accepted"].items():
            print(f"{case_id}: accepted in notes.json probe ({entry['reason'][:80]})")
        print(f"probe: {len(report['problems'])} unresolved; analysis/probe-<case>.jpg; ./wb probe replays the "
              "failing frames")
        return 2 if report["problems"] else 0
    elif command == "probe":
        _measured(root)
        report = replay_probe(root)
        if not report["cases"]:
            print(report.get("note"))
            return 0
        for r in report["cases"]:
            print(f"{r['case']} frame {r['frame']}: hole {r['hole_fraction']} at px {r['hole_cells_px'][:6]} "
                  f"(camera eye {r['camera_eye']})")
        print(f"{report['holes']} of {len(report['cases'])} replayed frames still see a hole; analysis/probe.jpg")
        return 2 if report["holes"] else 0
    elif command == "python":
        require(args, "python FILE [ARGS]")
        env = {**os.environ, "PYTHONPATH": str(SRC)}
        return subprocess.run([PYTHON_EXECUTABLE, *args], cwd=root, env=env).returncode
    else:
        print(f"unknown command {command!r}\n\n{HELP}")
        return 2
    return 0


# ------------------------------------------------------------------ dynamic replay

def replay_probe(root: Path, *, frames_per_case=4) -> dict:
    """Re-render the harness probe's failing frames (`.wb/probe/<case>/`) against the CURRENT program.

    The delivery audit flies preview cases through the packaged world; the cases that failed are
    copied here by the next BUILD (`session.build_call`). This replays their retained camera poses
    with the same depth checks (`proxy.render._world_frame_checks`) and marks where the world is open.
    Diagnostic only: the audit runs the full probe again on delivery.
    """
    from ...proxy import threejs
    from ...proxy.render import _world_frame_checks
    from ...world.geometry import state_at
    from .probing import witness_frames
    from .threejs_program import module_layout
    root = Path(root)
    folder = root / ".wb" / "probe"
    cases = sorted(p for p in folder.iterdir() if (p / "case.json").is_file()) if folder.is_dir() else []
    if not cases:
        return {"cases": [], "note": "no failing probe cases were handed to this call"}
    layout = read(root / ".wb" / "layout.json")
    rows, pictures = [], []
    for case_dir in cases:
        case, check = read(case_dir / "case.json"), read(case_dir / "proxy-check.json")
        poses = {int(p["frame"]): p for p in read(case_dir / "trace.json")}
        count = int(check.get("frames_rendered") or len(poses))
        frames = [f for f in witness_frames(check) if f in poses][:frames_per_case]
        meta = read(case_dir / "page-world.json")
        meta.pop("entities", None)
        first = case_dir / "first-frame.png" if (case_dir / "first-frame.png").is_file() else case_dir / "proxy-0000.png"
        size = Image.open(first).size
        with threejs.Page(root / "program", width=size[0], height=size[1]) as page:
            page.init(module_layout(layout))
            world = {**meta, **page.export()}
            for frame in frames:
                state = state_at(world, case, frame / max(1, count - 1))
                state["camera"] = poses[frame]["camera"]
                state["joints"] = poses[frame].get("joints", state["joints"])
                additions = case.get("additions", [])
                shot = page.shot(state, additions)
                depth = page.depth(state, additions)
                stats = _world_frame_checks(depth, state["camera"], size, 8)
                open_ = _open_cells(depth, state["camera"], 8)
                draw = ImageDraw.Draw(shot)
                for y0, x0 in open_:
                    draw.rectangle([x0 - 2, y0 - 2, x0 + 10, y0 + 10], outline=(255, 0, 0), width=2)
                rows.append({"case": case["case_id"], "frame": frame, "hole_fraction": stats["enclosed_unfilled_fraction"],
                             "hole_cells_px": [[int(x), int(y)] for y, x in open_[:12]],
                             "camera_eye": poses[frame]["camera"].get("eye")})
                pictures.append((f"{case['case_id']} frame {frame}: red = hole", shot))
    tw, th = 400, 250
    sheet = Image.new("RGB", (2 * tw, ((len(pictures) + 1) // 2) * th), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, pic) in enumerate(pictures):
        pic.thumbnail((tw, th - 20))
        x, y = (i % 2) * tw, (i // 2) * th
        sheet.paste(pic, (x, y + 18))
        d.text((x + 3, y + 3), label, fill="black")
    save_picture(sheet, root / "analysis" / "probe.jpg")
    report = {"cases": rows, "holes": sum(1 for r in rows if r["hole_fraction"])}
    write(root / ".wb" / "probe-replay.json", report)
    return report


def _open_cells(depth, camera, block, *, enclosed=True):
    """Top-left pixels of blocks containing empty, downward-looking pixels."""
    from ...proxy.render import _block_pool, _border_reachable, open_ground_blocks
    unfilled = depth >= 0.99999
    holes = open_ground_blocks(unfilled, camera, block)
    if enclosed:
        reach = _border_reachable(_block_pool(unfilled, block))
        if reach is None:
            return []
        holes &= ~reach
    return [(int(y) * block, int(x) * block) for y, x in np.argwhere(holes)]


def full_probe(root: Path, rendered: dict, settings: dict, *, reuse=False) -> dict:
    """The harness's moving-camera probe on a package of the current files (what PROBE runs on delivery)."""
    from .probing import judge, package_module, run_cases, scene_proxy
    from .threejs_program import world_document
    root = Path(root)
    layout = read(root / ".wb" / "layout.json")
    proxy = scene_proxy({"frames": 96, "fps": 24, "size": [768, 432], "near_clip": 0.05, "far_clip": 600.0,
                         "crf": 20, "camera_probe_radius": 0.12, **(settings.get("proxy") or {})}, layout)
    files = [p.name for p in sorted((root / "program").glob("*")) if p.is_file() and p.suffix in (".js", ".json")]
    world = world_document(rendered["world"], layout, layout["title"])
    scene = package_module(root / ".wb" / "scene", world=world, layout=layout, program=root / "program",
                           files=files, reference=root / "source" / "gt.bin",
                           scene_id=settings.get("scene_id") or "workbench", proxy=proxy)
    if reuse and (root / ".wb" / "probe-run" / "cases.json").is_file():
        # Same geometry as an earlier run (geometry_fingerprint): its rendered cases are the answer.
        done = read(root / ".wb" / "probe-run" / "cases.json")
        ran = {"problems": [], "chosen": done["cases"], "issues": done["issues"],
               "sheets": [root / ".wb" / "probe-run" / "cases" / c["case_id"] / "probe-sheet.jpg"
                          for c in done["cases"]]}
    else:
        ran = run_cases(scene, layout, settings.get("design") or {"preview": 4, "seed": 7}, root / ".wb" / "probe-run")
    if ran["problems"]:
        return {"problems": ran["problems"], "accepted": {}, "issues": {}}
    try:
        accepted = (read(root / "notes.json").get("probe") or {})
    except Exception:  # noqa: BLE001
        accepted = {}
    problems, kept = judge(ran["issues"], accepted)
    for sheet in ran["sheets"]:
        save_picture(Image.open(sheet), root / "analysis" / f"probe-{sheet.parent.name}.jpg")
    # The failing cases become replayable by ./wb probe, exactly as after a refused delivery.
    target = root / ".wb" / "probe"
    shutil.rmtree(target, ignore_errors=True)
    for case_id, found in ran["issues"].items():
        if not found:
            continue
        source = root / ".wb" / "probe-run" / "cases" / case_id
        (target / case_id).mkdir(parents=True, exist_ok=True)
        for name in ("case.json", "trace.json", "page-world.json", "proxy-check.json", "first-frame.png",
                     "proxy-0000.png"):
            if (source / name).is_file():
                shutil.copy2(source / name, target / case_id / name)
    report = {"problems": problems, "accepted": kept, "issues": ran["issues"],
              "cases": [c["case_id"] for c in ran["chosen"]]}
    write(root / ".wb" / "probe-full.json", report)
    return report


# ------------------------------------------------------------------ the camera volume

VOLUME_SIZE = (320, 180)
VOLUME_YAWS = 8
VOLUME_RENDER_POSITIONS = 64


def _volume_render_anchors(root):
    """Optional destinations inform sampling without requiring a route catalogue."""
    path = Path(root) / "exploration.json"
    asset = read(path) if path.is_file() else {}
    return sorted({tuple(row["anchor"][:2]) for row in asset.get("regions", [])})


def _blocked_eyes(layout, world, eyes):
    """Use the same camera clearance for the full audit and a targeted replay."""
    from ...world.geometry import state_at
    from ...world.renderer import Renderer
    from .threejs_program import world_document

    blocked = []
    world = world_document(world, layout, layout["title"])
    probe = Renderer(world, [], (64, 48), probe_radius=0.12)
    try:
        for eye in eyes:
            x, y, z = eye
            hits = probe.collisions(state_at(world, still_pose(eye, [x, y + 1, z], 60), 0))
            if hits:
                blocked.append({"eye": eye, "inside": hits[:4]})
    finally:
        probe.close()
    return blocked


def volume_probe(root: Path, rendered: dict) -> dict:
    """Dense geometric collision checks plus bounded representative depth views.

    Check all geometric grid eyes, including boundary vertices. Render at most 64 representative
    ground positions at both eye heights, eight headings and two pitches at the widest fov. A view
    fails when part of it that looks below the horizon sees nothing (the world ends or has a hole
    there); an eye fails when it is inside geometry or under the ground. Writes
    `.wb/volume.json` and `analysis/volume.jpg` (the worst views, open cells in red).
    """
    from ...proxy import threejs
    from ...world.geometry import state_at
    from ...world.volume import grid, render_grid
    from .measure import Ground
    from .threejs_program import module_layout
    root = Path(root)
    layout = read(root / ".wb" / "layout.json")
    volume = layout.get("camera_volume")
    if not volume:
        return {"problems": [], "views": 0, "note": "this build has no camera volume"}
    ground = Ground.from_json(layout["ground"])
    cam = layout["camera"]
    fov = float(cam["horizontal_fov"]) * float(volume["fov_scale"][1])
    lo, hi = volume["eye_above_ground"]
    yaws = [volume["yaw_deg"][0] + (volume["yaw_deg"][1] - volume["yaw_deg"][0]) * k / VOLUME_YAWS
            for k in range(VOLUME_YAWS)] if volume["yaw_deg"][1] - volume["yaw_deg"][0] < 360 else \
        [k * 360.0 / VOLUME_YAWS for k in range(VOLUME_YAWS)]
    pitches = sorted({float(volume["pitch_deg"][0]), 0.0})
    positions = render_grid(volume, anchors=_volume_render_anchors(root), limit=VOLUME_RENDER_POSITIONS)
    collision_positions = list(dict.fromkeys(grid(volume) + positions))
    eyes = [[x, y, ground(x, y) + h] for x, y in positions for h in (lo, hi)]
    collision_eyes = ([x, y, ground(x, y) + h] for x, y in collision_positions for h in (lo, hi))
    blocked = _blocked_eyes(layout, rendered["world"], collision_eyes)
    from .probing import probe_workers
    workers = max(1, min(probe_workers(), len(eyes)))
    chunks = [eyes[i::workers] for i in range(workers)]
    jobs = [(str(root), chunk, yaws, pitches, fov) for chunk in chunks if chunk]
    if len(jobs) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
            parts = list(pool.map(_volume_views, jobs))
    else:
        parts = [_volume_views(job) for job in jobs]
    views = sum(n for n, _ in parts)
    failing = [row for _, rows in parts for row in rows]
    failing.sort(key=lambda r: -r["open_cells"])
    sheet = []
    if failing:
        with threejs.Page(root / "program", width=VOLUME_SIZE[0], height=VOLUME_SIZE[1]) as page:
            page.init(module_layout(layout))
            for row in failing[:8]:
                shot = page.shot(state_at(rendered["world"], still_pose(row["eye"], row["target"], fov), 0), [])
                d = ImageDraw.Draw(shot)
                for v, u in row["cells_px"]:
                    d.rectangle([u, v, u + 8, v + 8], outline=(255, 0, 0), width=2)
                sheet.append((f"eye {row['eye']} yaw {row['yaw']} pitch {row['pitch']}", shot))
        tw, th = VOLUME_SIZE[0], VOLUME_SIZE[1] + 16
        image = Image.new("RGB", (2 * tw, ((len(sheet) + 1) // 2) * th), "white")
        draw = ImageDraw.Draw(image)
        for i, (label, shot) in enumerate(sheet):
            x, y = (i % 2) * tw, (i // 2) * th
            image.paste(shot, (x, y + 16))
            draw.text((x + 2, y + 2), label, fill="black")
        save_picture(image, root / "analysis" / "volume.jpg")
    problems = [f"camera eye {[round(v, 2) for v in b['eye']]} is inside {b['inside']}" for b in blocked]
    if failing:
        problems.append(f"{len(failing)} of {views} camera-volume views look below the horizon at nothing "
                        f"(the world ends or is open there); worst: " +
                        "; ".join(f"eye {r['eye']} yaw {r['yaw']} pitch {r['pitch']} ({r['open_cells']} cells)"
                                  for r in failing[:4]))
    report = {"views": views, "eyes": len(eyes), "fov": fov, "blocked": blocked,
              "collision_eyes": len(collision_positions) * 2,
              "sampling": {"mode": "representative", "ground_positions": len(positions),
                           "max_ground_positions": VOLUME_RENDER_POSITIONS,
                           "scope": "Sampled depth views; dense geometric collision checks retained."},
              "failing": [{k: v for k, v in r.items() if k != "cells_px"} for r in failing],
              "problems": problems}
    write(root / ".wb" / "volume.json", report)
    return report


def _volume_views(job):
    """(views rendered, failing rows) for some eyes of the volume; one page per worker process."""
    root, eyes, yaws, pitches, fov = job
    root = Path(root)
    poses = []
    for eye in eyes:
        for yaw in yaws:
            for pitch in pitches:
                a, p = math.radians(yaw), math.radians(pitch)
                target = [eye[0] - math.sin(a) * math.cos(p), eye[1] + math.cos(a) * math.cos(p),
                          eye[2] + math.sin(p)]
                poses.append({"eye": eye, "target": target, "yaw": yaw, "pitch": pitch})
    return len(poses), _depth_views(root, read(root / ".wb/render/world.json"), poses, fov)


def _depth_views(root, world, poses, fov):
    """Use identical camera rays for a full sweep and a replay of its failed views."""
    from ...proxy import threejs
    from ...world.geometry import state_at
    from .threejs_program import module_layout
    failing = []
    with threejs.Page(root / "program", width=VOLUME_SIZE[0], height=VOLUME_SIZE[1]) as page:
        page.init(module_layout(read(root / ".wb/layout.json")))
        page.seek(state_at(world, still_pose([0, 0, 0], [0, 1, 0], fov), 0))
        for pose in poses:
            camera = {"eye": pose["eye"], "target": pose["target"], "horizontal_fov": fov, "up": [0, 0, 1]}
            cells = _open_cells(page.camera_depth(camera), camera, 8, enclosed=False)
            if cells:
                failing.append({**pose, "open_cells": len(cells), "cells_px": cells[:8]})
    return failing
