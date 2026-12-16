"""Build a subject revision package from a concept with a whole-image PASS.

Use the case's placement and dimensions to model the subject in Three.js.
Export the mesh through the proxy renderer, then render the revised case
under the frozen settings. The package is checked by subjects.revise.

Select this modeler with --modeler aura.workflows.video.subject_builder:modeler.
"""
from __future__ import annotations

import re
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np

from ...core import HarnessError, artifact, read, require, sha256_file, verify, write
from . import subjects as S

TEMPLATE = "generation/subject-model"
MODELING_STAGE = "BUILD"
ROOT_KIND = "concept"
PLACEHOLDER_ROOT = f"introduced-{ROOT_KIND}"
TOLERANCE = 0.12                 # relative height error the measured subject may have
PART_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,39}(/[a-z0-9_-]{1,40})?$")
ENGINE_FILES = ("index.html", "shell.js")
ENGINE_PREFIX = "vendor/"
SUFFIXES = (".js", ".json")
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["files", "parts"],
    "properties": {
        "files": {"type": "array", "minItems": 1, "maxItems": 8,
                  "items": {"type": "object", "additionalProperties": False, "required": ["path", "content"],
                            "properties": {"path": {"type": "string",
                                                    "pattern": r"^[a-z][a-z0-9_]{0,40}\.(?:js|json)$"},
                                           "content": {"type": "string", "maxLength": 120000}}},
                  "description": "The subject module: subject.js exports buildSubject(layout) and returns a "
                                 "THREE.Object3D whose meshes are the subject's parts, each named."},
        "parts": {"type": "array", "minItems": 1, "maxItems": 24,
                  "items": {"type": "object", "additionalProperties": False,
                            "required": ["name", "role", "judged_from"],
                            "properties": {"name": {"type": "string", "maxLength": 40},
                                           "role": {"type": "string",
                                                    "enum": list(S.ROLES)},
                                           "judged_from": {"type": "string", "maxLength": 400,
                                                           "description": "What in the concept image (or the "
                                                                          "measured target) this part and its "
                                                                          "size were taken from"}}},
                  "description": "Every part the module builds, with its role and what it was judged from."},
        "notes": {"type": "string", "maxLength": 2000,
                  "description": "What the concept could not settle, and any proportion you chose."},
    },
}

SYSTEM = ("You model one subject as flat-coloured Three.js geometry for a proxy renderer. You reply through "
          "the JSON schema. Deterministic, no external assets, no scene around the subject.")

#: The engine's page wrapper: the agent ships `subject.js`, the engine builds the page around it.
WRAPPER = """import * as THREE from './vendor/three.module.js';
import { buildSubject } from './subject.js';

// Engine wrapper (workflows/video/subject_builder.py): the page's contract is buildWorld(layout), the
// subject module's is buildSubject(layout). Every mesh is renamed to `<root>/<part>` so the export's
// parent is the subject root, and each part is declared fixed and declared-completion.
export function buildWorld(layout) {
  const built = buildSubject(layout);
  if (!built || !built.isObject3D) throw new Error('subject.js buildSubject(layout) must return a THREE.Object3D');
  const root = layout.subject.root;
  const group = new THREE.Group();
  group.name = root;
  group.add(built);
  const meta = {};
  built.traverse((node) => {
    if (!node.isMesh) return;
    const name = String(node.name || '');
    if (!name) throw new Error('every subject mesh needs a name (its part name)');
    node.name = name.includes('/') ? name : root + '/' + name;
    meta[node.name] = { scope: 'declared_completion', collision: true, motion: 'fixed' };
  });
  if (!Object.keys(meta).length) throw new Error('subject.js built no meshes');
  group.userData.meta = meta;
  group.userData.view = { lights: false };
  return group;
}
"""


def _passed(state, entry):
    return (entry.get("status") == "SUCCEEDED" and entry.get("output")
            and entry.get("review_status") == "SUBMITTED" and entry.get("verdict") == "PASS"
            and entry.get("authorizes") == "modeling")


def concept_record(run, case_id, concept_id=None):
    """Return the approved concept entry and its verified image path before spending a call."""
    state = run.store.snapshot()
    record = S._record(state, case_id) or {"concepts": []}
    if concept_id:
        entry = S._concept(state, case_id, concept_id)
    else:
        passed = [c for c in record["concepts"] if _passed(state, c)]
        require(passed, f"{case_id} has no concept with a whole-image PASS; "
                        "run `aw run subject-concept` (or `aw run subject-chain`) first, or give --concept")
        entry = passed[-1]
    if entry.get("status") != "SUCCEEDED" or not entry.get("output"):
        raise HarnessError(f"Concept {entry['id']} of {case_id} has no successful image "
                           f"({entry.get('status')}); a technical failure is not a concept. Send another "
                           "concept (the failed send stays charged) before modelling.")
    if not _passed(state, entry):
        raise HarnessError(f"Concept {entry['id']} of {case_id} is {entry.get('review_status')} "
                           f"{entry.get('verdict') or ''} ({entry.get('failing_checks') or 'no verdict'}); only a "
                           "whole-image PASS authorizes modelling. Rework the concept first.")
    path = verify(entry["output"], run.root)
    return entry, path


def target(run, case, spec=None, layout=None):
    """Read the subject's identity, size and pose from the layout or measure the case at rest."""
    spec = dict(spec or {})
    root = spec.get("subject_root") or (case.get("subject_metadata") or {}).get("root") \
        or (f"introduced-{case['subject']}" if case.get("subject") else None)
    require(root, "Name the subject root (spec.subject_root or subject_metadata.root)")
    identifiers = S._descendants(case.get("additions", []), root)
    require(identifiers, f"Subject root {root!r} names no addition of case {case['case_id']}")
    parts = [e for e in case["additions"] if e["id"] in identifiers]
    kind = spec.get("kind") or case.get("subject") or ROOT_KIND
    declared = layout.get("subject") if layout else None
    if declared:
        return {"root": root, "kind": declared.get("kind", kind), "label": declared.get("label", kind),
                "height": float(declared["height"]), "position": [float(v) for v in declared["position"]],
                "yaw": float(declared.get("yaw", 0.0)), "source": "layout.subject"}
    from ...world.geometry import rotate
    points = np.concatenate([rotate(e.get("quaternion", [0, 0, 0, 1]), e["vertices"]) + e["position"]
                             for e in parts])
    lo, hi = points.min(0), points.max(0)
    # A rebuilt subject keeps the case's own support point and footprint: the concept puts it here.
    height = float(spec["height"]) if spec.get("height") else float(hi[2] - lo[2])
    source = "spec.height" if spec.get("height") else "case geometry at rest"
    position = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
    if spec.get("position"):
        position = [float(v) for v in spec["position"]]
    metadata = case.get("subject_metadata") or {}
    yaw = spec.get("yaw", metadata.get("yaw", 0.0))
    label = spec.get("label") or (run.scene.semantics.get("subject_names") or {}).get(kind) or kind
    return {"root": root, "kind": kind, "label": label, "height": float(height),
            "position": [float(v) for v in position], "yaw": float(yaw), "source": source,
            "extent": [round(float(v), 6) for v in hi - lo]}


def _template(run):
    """The modeling prompt, frozen into the run on first use (later edits never change this run)."""
    from ...core import templates
    target_path = run.root / "subjects" / "templates" / f"{TEMPLATE}.md"
    if not target_path.is_file():
        source = templates.load(TEMPLATE)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source.path, target_path)
    template = templates.parse(target_path)
    require(template.id == TEMPLATE, "Frozen modeling template has another id")
    return template, {**template.binding, **artifact(target_path, run.root)}


def prompt_text(run, case, aim, *, template=None):
    """Render the subject's geometry and appearance instructions from the frozen template."""
    if template is None:
        template, _ = _template(run)
    expectations = "".join(f"{k.replace('_', ' ').capitalize()}: {v}. "
                           for k, v in sorted(((case.get("subject_metadata") or {}).get("expectations") or {}).items()))
    return template.fill(style=run.scene.spec.get("style", "the scene"), kind=aim["kind"],
                         label=aim["label"], description=str(case.get("description") or aim["label"]),
                         height=f"{aim['height']:.3f}", support=f"{aim['position'][2]:.3f}",
                         expectations=expectations)


def ask_modeler(run, case_id, *, case, aim, concept, agent_settings):
    """One charged modeling call; returns the answer (files, parts, notes) or raises, nothing resent."""
    from ...agents.transport import AgentCall
    images = [concept["path"], run.scene.reference]
    entry = concept["entry"]
    target_image = entry.get("target")
    if isinstance(target_image, dict):
        target = verify(target_image, run.root)
    else:
        target = run.root / "calls" / entry["call_id"] / "target.png"
    if target.is_file():
        images.append(target)
    template, binding = _template(run)
    prompt = prompt_text(run, case, aim, template=template) + f"\n\nThe subject root is `{aim['root']}`."
    call = AgentCall(role="builder", system=SYSTEM, prompt=prompt, schema=SCHEMA, images=images,
                     templates=[binding])
    folder = run.root / "subjects" / case_id / "modeling" / concept["entry"]["id"]
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    budgets = run.config["budgets"]
    limit = budgets.get("max_modeling_calls", budgets.get("max_proposal_calls", 3))
    runner = run.charged_agent(f"subject-model-{case_id}-{concept['entry']['id']}", stage=MODELING_STAGE,
                               limit=limit, case_id=case_id, attempt=concept["entry"]["id"])
    result = runner(call, agent_settings, folder)
    if result.status != "SUCCEEDED" or not result.output:
        raise HarnessError(f"The modeling agent did not answer ({result.status}): "
                          f"{(result.receipt or {}).get('problems')}. Nothing was modelled and no package was "
                          f"written; the call is recorded in {folder}.")
    write(folder / "answer.json", result.output)
    files = result.output.get("files") or []
    require(files, "The modeling agent returned no subject module")
    return result.output


def check_files(files, world):
    """Names, sizes and scene independence of the module, before a browser is started."""
    problems, seen, total = [], set(), 0
    names = {e["id"] for e in world.get("entities", [])}
    for f in files:
        path, content = f.get("path", ""), f.get("content", "")
        if path in seen:
            problems.append(f"duplicate module file {path}")
        seen.add(path)
        if path in ENGINE_FILES or path.startswith(ENGINE_PREFIX) or path == "world.js":
            problems.append(f"{path}: the engine owns the page entry and the page shell; a subject module ships "
                            "only its own files (its entry is subject.js)")
        if "subject.js" == path and "buildSubject" not in content:
            problems.append("subject.js does not define buildSubject(layout)")
        total += len(content.encode())
        if path in names:
            problems.append(f"{path}: a subject module may not replace a scene file")
    if "subject.js" not in seen:
        problems.append("the subject module needs subject.js exporting buildSubject(layout)")
    if total > 400_000:
        problems.append(f"subject module source is {total} bytes; the limit is 400000")
    require(not problems, "The modeling agent's subject module was refused:\n- " + "\n- ".join(problems))
    return True


def threejs_export(workdir, layout):
    """Default export: render the module through the engine's page and take its entity ABI."""
    from ...proxy import threejs
    with threejs.Page(Path(workdir)) as page:
        page.init(layout)
        return page.export()


def export(files, folder, layout, *, export_fn=None):
    """Write the module into a page workdir, export it, and refuse an export that breaks the ABI."""
    from ...proxy import threejs
    from ...world.geometry import validate_world
    workdir = Path(folder) / "page"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    for f in files:
        require("/" not in f["path"] and not f["path"].startswith("."), f"Bad module path {f['path']!r}")
        (workdir / f["path"]).write_text(f["content"])
    (workdir / "world.js").write_text(WRAPPER)
    threejs.install(workdir)
    write(workdir / "layout.json", layout)
    payload = (export_fn or threejs_export)(workdir, layout)
    entities = payload.get("entities") or []
    require(entities, "The subject module exported no meshes")
    require(not payload.get("joints"), "A subject module declares no joints; joints belong to the scene's world")
    world = {"schema": "worldharness-world-v1", "entities": entities, "joints": {}}
    try:
        validate_world(world)
    except HarnessError as error:
        raise HarnessError(f"The subject module's export violates the world schema: {error}") from error
    return workdir, entities


def to_additions(entities, root, site, yaw, world):
    """Exported entities as the case's additions under `root`, transforming local pose to the site."""
    from ...world.geometry import axisquat, rotate
    from ...world.geometry import multiply
    require(entities, f"Subject root {root!r} has no parts")
    names = {e["id"] for e in world.get("entities", [])}
    q = axisquat([0, 0, 1], float(yaw))
    site = np.asarray(site, dtype=float)
    additions, seen = [], set()
    for e in entities:
        name = str(e["id"])
        require(PART_NAME.match(name), f"Subject part name {name!r} must be a lowercase name, optionally 'root/part'")
        part = name.split("/", 1)[1] if "/" in name else name
        require(part not in names and name not in names,
                f"The subject module names a part {part!r}, which is a scene entity: a subject may only add "
                "parts of its own, never claim or move the world's geometry")
        entity_id = name if name.startswith(root + "/") else f"{root}/{part}"
        require(entity_id not in seen, f"Subject module repeats the part name {entity_id!r}")
        seen.add(entity_id)
        require(entity_id not in names, f"{entity_id} is a scene entity; the subject cannot claim it")
        quaternion = list(q) if e.get("quaternion") in (None, [0, 0, 0, 1]) else multiply(q, e["quaternion"])
        additions.append({
            "id": entity_id,
            "vertices": deepcopy(e["vertices"]),
            "indices": list(e["indices"]),
            "position": np.round(site + rotate(q, e["position"]), 6).tolist(),
            "quaternion": list(quaternion),
            "rgba": list(e["rgba"]),
            "motion": "fixed",
            "parent": root,
            "collision": bool(e.get("collision", True)),
            "scope": "declared_completion",
        })
    return additions


def roles_from(parts, additions, world):
    """{entity id: role} for every part, from the agent's part list, then by name, then by size."""
    by_name = {str(p["name"]): p["role"] for p in parts}
    out = {}
    for e in additions:
        part = e["id"].split("/", 1)[-1]
        out[e["id"]] = by_name.get(part, by_name.get(e["id"])) or _guess_role(part)
    require(all(r in S.ROLES for r in out.values()), f"Unknown part role; roles are {S.ROLES}")
    if "body" not in out.values():
        largest = max(additions, key=lambda e: float(np.prod(np.ptp(np.asarray(e["vertices"], float), 0))))
        out[largest["id"]] = "body"
    return out


_WORDS = (("body", "body"), ("torso", "body"), ("trunk", "body"), ("head", "head"), ("neck", "neck"),
          ("leg", "limb"), ("arm", "limb"), ("wing", "limb"), ("paw", "limb"), ("foot", "limb"),
          ("tail", "tail"), ("wheel", "support"), ("base", "support"))


def _guess_role(name):
    return next((role for key, role in _WORDS if name.startswith(key)), "other")


def _folder(run, case_id, concept_id):
    base = run.root / "subjects" / case_id / "packages" / f"modeled-{concept_id}"
    path, n = base, 1
    while path.exists():
        n += 1
        path = base.with_name(f"{base.name}-{n}")
    path.mkdir(parents=True)
    return path


def build_package(run, case_id, *, concept_id=None, agent_settings=None, folder=None, spec=None,
                  layout=None, files=None, export_fn=None, tolerance=TOLERANCE):
    """Build and render a revision package for an approved concept. Return its directory.

    Supply files to skip the modeling call or export_fn to replace browser export.
    """
    from ...proxy.render import page_proxy, render_case
    require(agent_settings or files, "Name the modeling agent (`agent_settings`), or give the module's `files`")
    case = read(run.root / "cases" / case_id / "case.json")
    S._no_video(run.store.snapshot()["cases"][case_id], case_id)
    spec = dict(spec or {})
    if not spec.get("height") and (spec.get("dimensions") or {}).get("height"):
        spec["height"] = spec["dimensions"]["height"]      # subject_chain's scale_to_declared spec
    entry, path = concept_record(run, case_id, concept_id)
    concept = {"entry": entry, "path": path}
    bound = spec.get("concept")
    if bound:                               # subject_chain's modeler binds the image it was shown to
        want = bound.get("sha256") if isinstance(bound, dict) else sha256_file(Path(bound))
        require(want == entry["output"]["sha256"],
                f"The concept image in the spec is not concept {entry['id']}'s; model the reviewed one")
    aim = target(run, case, spec, layout)
    require(aim["root"] == (concept["entry"].get("subject_root") or aim["root"]),
            "The revision rebuilds another subject than its concept")
    # Validate the answer before creating a package that could be mistaken for a usable revision.
    answer = {"files": list(files or []), "parts": [], "notes": "module supplied directly"}
    if files is None:
        answer = ask_modeler(run, case_id, case=case, aim=aim, concept=concept,
                             agent_settings=agent_settings)
    check_files(answer["files"], run.scene.world)
    folder = Path(folder) if folder else _folder(run, case_id, concept["entry"]["id"])
    folder.mkdir(parents=True, exist_ok=True)
    layout_page = {"subject": {k: aim[k] for k in ("root", "kind", "label", "height", "position", "yaw")},
                   "units": "scene units; origin at the subject's support point, Z up, +Y = the subject's front"}
    workdir, entities = export(answer["files"], folder, layout_page, export_fn=export_fn)
    additions = to_additions(entities, aim["root"], aim["position"], aim["yaw"], run.scene.world)
    roles = roles_from(answer.get("parts") or [], additions, run.scene.world)
    ids = S._descendants(case["additions"], aim["root"])
    controlled = set(case.get("objects", {})) | set(case.get("articulations", {})) \
        | set(case.get("entity_tracks", {}))
    require(not ((ids - {aim["root"]}) & controlled),
            f"The case moves or articulates individual subject parts ({sorted((ids - {aim['root']}) & controlled)}); "
            "a rebuilt subject keeps one root track and no per-part control")
    revised = deepcopy(case)
    revised["additions"] = [e for e in case["additions"] if e["id"] not in ids] + additions
    if revised["additions"] == case["additions"]:
        raise HarnessError("The modeled subject is identical to the case's subject; nothing was rebuilt")
    from ...world.geometry import rotate
    points = np.concatenate([rotate(e["quaternion"], e["vertices"]) + e["position"] for e in additions])
    lo, hi = points.min(0), points.max(0)
    measured_height = float(hi[2] - lo[2])
    require(abs(measured_height - aim["height"]) <= max(tolerance * aim["height"], 1e-4),
            f"The modeled subject is {measured_height:.3f} scene units tall; the target is {aim['height']:.3f} "
            f"(±{tolerance:.0%}). Scale the module and send it again, or pass a wider tolerance deliberately.")
    metadata = dict(revised.get("subject_metadata") or {})
    metadata.update(root=aim["root"], dimensions=[round(float(v), 4) for v in hi - lo],
                    height_reference=aim["height"], concept=concept["entry"]["id"],
                    target=aim, modeled=True)
    revised["subject_metadata"] = metadata
    revised["description"] = f"{case.get('description') or aim['label']} (modeled from concept " \
                             f"{concept['entry']['id']})"
    target_dir = folder / "cases" / case_id
    write(target_dir / "case.json", revised)
    write(target_dir / "modeling.json", {"concept": concept["entry"]["id"], "parts": answer.get("parts") or [],
                                         "notes": answer.get("notes") or "", "module": sorted(
                                             f["path"] for f in answer["files"]), "target": aim})
    dimensions = S.measure(revised, aim["root"], roles, run.scene.world,
                           floating=bool(case.get("subject_metadata", {}).get("floating")))
    subject = {"subject_root": aim["root"], "roles": roles,
               "world_sha256": run.config["scene"]["files"]["world.json"]["sha256"],
               "dimensions": {"units": S.UNITS, "max_height": dimensions["overall"]["max_height"]}}
    write(target_dir / "subject.json", subject)
    render_case(Path(folder), revised, run.scene.world,
                page_proxy(run.config["proxy"], run.root / "inputs" / "scene"),
                scene_checks={"subjects": run.scene.semantics.get("subject_checks", {})},
                semantics=run.scene.semantics, gt=run.scene.reference,
                # `proxy/render.py`'s subject_size check reads the measured subject from the layout;
                # the package's own measured target is what the rebuilt subject has to match.
                layout={"subject": {k: aim[k] for k in ("kind", "label", "height", "position")}, "items": {}})
    check = read(target_dir / "proxy-check.json")
    if check.get("status") != "PASS":
        raise HarnessError(f"The modeled subject proxy fails its CPU checks ({check.get('issues')}); the package "
                           f"is at {target_dir} but is not offered to revise(). Fix the subject and send the "
                           "module again.")
    return target_dir


def modeler(*, run, case, spec, folder):
    """Build a revision for subject_chain using the specified agent or the run's builder."""
    spec = dict(spec or {})
    settings = spec.get("agent_settings") or (run.config.get("agents") or {}).get("builder")
    require(settings, "The concept-driven modeler needs the run's builder agent (`agents.builder`) or "
                      "`spec.agent_settings`")
    return build_package(run, case["case_id"], concept_id=spec.get("concept_id"), spec=spec, folder=folder,
                         agent_settings=settings)


def register(scene_id):
    """Register a placeholder for the scene's concept subjects."""
    from ...scene.subjects import register_subject
    register_subject(scene_id, ROOT_KIND)(placeholder)


def register_scene(scene):
    """Register when the scene's semantics opt in (`subject_library.kinds` names `concept`)."""
    library = scene.semantics.get("subject_library") or {}
    if ROOT_KIND in (library.get("kinds") or []):
        register(scene.id)
        return True
    return False


def placeholder(*, scene, rng):
    """Create a flat block at the subject's site until the modeler builds its geometry."""
    from ...world.geometry import primitive
    library = scene.semantics.get("subject_library") or {}
    h = float(scene.spec.get(library.get("height_reference", "person_height"), 1.7))
    floor = float(scene.world.get("floor_z", 0.0))
    site = np.asarray(scene.spec[library.get("site", "actor_site")], float)
    site = site + [rng.uniform(-.15, .15), rng.uniform(-.15, .15), 0]
    site[2] = floor
    yaw = rng.uniform(0, 360)
    size = .3 * h
    body = primitive("box", f"{PLACEHOLDER_ROOT}/body", [site[0], site[1], floor + size / 2],
                     [size, .8 * size, size], [.55, .55, .55, 1], parent=PLACEHOLDER_ROOT,
                     scope="declared_completion", yaw=yaw)
    return {"additions": [body], "objects": {},
            "focus": [[site[0], site[1], floor + .6 * size]] * 2,
            "metadata": {"root": PLACEHOLDER_ROOT, "dimensions": [size, .8 * size, size],
                         "height_reference": h, "placeholder": True}}
