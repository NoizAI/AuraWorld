"""Generate or reuse a concept, build and review its revision, then present it for approval.

Concept generation keeps the subject placeholder in the target proxy frame.
Only a whole-image PASS allows modeling. The default modeler scales existing
geometry to the declared height. A custom modeler(run=, case=, spec=, folder=)
returns a revision package directory. Approval is a separate subject-decide step.
"""
from __future__ import annotations

import importlib
from copy import deepcopy
from pathlib import Path

import numpy as np

from ...core import HarnessError, ledger, read, require, write
from . import subjects as S

STEPS = ("concept", "concept_review", "build", "revise", "present")
EXPECTATION_KEYS = ("placement", "state_at_this_frame", "size")
ROLE_WORDS = (("body", "body"), ("torso", "body"), ("bed", "body"), ("head", "head"), ("neck", "neck"),
              ("leg", "limb"), ("arm", "limb"), ("wing", "limb"), ("tail", "tail"), ("wheel", "support"))


def _world_box(entity, state=None):
    from ...world.geometry import rotate
    pose = (state or {}).get(entity["id"]) or {}
    q = pose.get("quaternion", entity.get("quaternion", [0, 0, 0, 1]))
    p = pose.get("position", entity["position"])
    v = rotate(q, entity["vertices"]) + np.asarray(p, float)
    return v.min(0), v.max(0)


def subject_at(run, case, subject_root, frame):
    """Where the case has the subject at `frame`: bounds, the surface under it, and whether it moves."""
    from ...world.geometry import state_at
    world = run.scene.world
    frames = run.config["proxy"]["frames"]
    require(type(frame) is int and 0 <= frame < frames, f"Target frame must be in [0, {frames})")
    parts = [e for e in case.get("additions", []) if e["id"] in S._descendants(case["additions"], subject_root)]
    require(parts, f"Subject root {subject_root!r} names no addition of case {case['case_id']}")

    def bounds(f):
        objects = state_at(world, case, f / (frames - 1))["objects"]
        boxes = [_world_box(e, objects) for e in parts if objects.get(e["id"], {}).get("exists", True)]
        if not boxes:
            return None
        return np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)

    here = bounds(frame)
    require(here is not None, f"The subject does not exist at frame {frame} of {case['case_id']}")
    lo, hi = here
    centre = (lo + hi) / 2
    floor = float(world.get("floor_z", 0.0))
    under, top = "the floor", floor
    for e in world["entities"]:
        if e["id"] == "ground" or e.get("scope") == "background":
            continue
        elo, ehi = _world_box(e)
        if elo[0] <= centre[0] <= ehi[0] and elo[1] <= centre[1] <= ehi[1] and top < ehi[2] <= lo[2] + 0.03:
            under, top = e["id"], float(ehi[2])
    moved = 0.0
    for other in (frame - 1, frame + 1):
        if 0 <= other < frames and (b := bounds(other)) is not None:
            moved = max(moved, float(np.linalg.norm((b[0] + b[1]) / 2 - centre)))
    step = 1.0 / max(1, run.config["proxy"]["fps"])
    return {"frame": frame, "bottom": float(lo[2]), "extent": [float(v) for v in hi - lo],
            "support": under, "support_top": top, "gap": float(lo[2] - top), "moving": moved > 1e-4,
            "speed": moved / step}


def case_expectations(run, case, subject_root, frame):
    """Placement, state and size of the subject at `frame`, in words, from the case geometry."""
    at = subject_at(run, case, subject_root, frame)
    named = at["support"].replace("_", " ").replace("-", " ")
    surface = "the floor" if at["support"] == "the floor" else f"the {named}"
    if at["gap"] <= 0.03:
        placement = f"resting on {surface}, at the spot image 1 leaves free for it"
    else:
        placement = (f"in the air, its lowest point {at['gap']:.2f} scene units above {surface} "
                     "(not yet landed at this frame)")
    state = ("in motion at this frame (caught mid-movement; draw it as it is at this instant, no motion blur trail)"
             if at["moving"] else "at rest at this frame")
    person = float(run.scene.spec.get("person_height", 1.7))
    height, width = at["extent"][2], max(at["extent"][0], at["extent"][1])
    size = (f"about {height / person:.2f} of a standing adult's height tall and {width / person:.2f} wide "
            f"({height:.3f} x {width:.3f} scene units), to scale with the objects around it in image 1")
    return {"placement": placement, "state_at_this_frame": state, "size": size}, at


def concept_spec(run, case_id, spec):
    """The spec with the case's own placement / state / size added (explicit spec values win)."""
    spec = S._spec(spec)
    case = read(run.root / "cases" / case_id / "case.json")
    facts, at = case_expectations(run, case, spec["subject_root"], spec["frame"])
    spec["expectations"] = {**facts, **spec.get("expectations", {})}
    spec.setdefault("case_facts", {k: at[k] for k in ("support", "gap", "moving", "extent")})
    return spec


def _role(name, root):
    word = name[len(root) + 1:] if name.startswith(root + "-") else name
    return next((role for key, role in ROLE_WORDS if word.startswith(key)), "other")


def scale_to_declared(*, run, case, spec, folder):
    """Rebuild the subject's primitives at the declared height (scene units), about its support point.

    `spec`: {"subject_root", "dimensions": {"height": h}, "roles": {...optional}}. Everything but the
    subject's own geometry stays: ids, parents, motion, tracks, the camera and the world.
    """
    from ...proxy.render import page_proxy, render_case
    root = spec["subject_root"]
    height = float((spec.get("dimensions") or {}).get("height") or 0)
    require(height > 0, "The modeling step needs the subject's declared height (spec.dimensions.height, scene units)")
    revised = deepcopy(case)
    ids = S._descendants(revised["additions"], root)
    parts = [e for e in revised["additions"] if e["id"] in ids]
    boxes = [_world_box(e) for e in parts]
    lo, hi = np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)
    require(hi[2] - lo[2] > 1e-9, "The subject has no height to scale")
    factor = height / float(hi[2] - lo[2])
    require(abs(factor - 1) > 1e-6, "The subject already has the declared height; nothing to rebuild")
    pivot = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    for e in parts:
        e["vertices"] = (np.asarray(e["vertices"], float) * factor).round(6).tolist()
        e["position"] = (pivot + (np.asarray(e["position"], float) - pivot) * factor).round(6).tolist()
    meta = dict(revised.get("subject_metadata") or {})
    meta.update(dimensions=[round(float(v) * factor, 4) for v in hi - lo], rebuilt_from="concept",
                declared_height=height)
    # The proxy size check expects the rebuilt subject's measured height in scene units.
    meta["height_reference"] = round(height, 6)
    revised["subject_metadata"] = meta
    target = Path(folder) / "cases" / case["case_id"]
    write(target / "case.json", revised)
    render_case(Path(folder), revised, run.scene.world, page_proxy(run.config["proxy"], run.root / "inputs" / "scene"),
                scene_checks={"subjects": run.scene.semantics.get("subject_checks", {})},
                semantics=run.scene.semantics, gt=run.scene.reference)
    roles = spec.get("roles") or {e["id"]: _role(e["id"], root) for e in parts}
    if "body" not in roles.values():
        largest = max(parts, key=lambda e: float(np.prod(np.ptp(np.asarray(e["vertices"], float), 0))))
        roles[largest["id"]] = "body"
    write(target / "subject.json", {"subject_root": root, "roles": roles,
                                    "world_sha256": run.config["scene"]["files"]["world.json"]["sha256"]})
    return target


def load_modeler(spec):
    """Resolve a callable or module:function specification, defaulting to scale_to_declared."""
    if callable(spec) or spec is None:
        return spec or scale_to_declared
    module, _, attr = str(spec).partition(":")
    if module == "aura.production.subject_builder":
        module = "aura.workflows.video.subject_builder"
    found = getattr(importlib.import_module(module), attr)
    require(callable(found), f"{spec} is not callable")
    return found


def _spent(run):
    state = run.store.snapshot()
    return {"sends": ledger.budget_used(state), "agent_calls": ledger.budget_used(state, ledger="agent_calls")}


def chain(run, case_id, *, spec, actor, evidence, concept_reviewer, revision_reviewer=None, modeler=None,
          concept_id=None, echo=print):
    """Run through presentation or stop at the first refusal. Return step results and costs.

    A concept_id resumes from a whole-image PASS, skipping generation and concept review.
    """
    state = run.store.snapshot()
    require(case_id in state["cases"], f"Unknown case {case_id}")
    row = state["cases"][case_id]
    require((row.get("bindings") or {}).get("proxy"), f"{case_id} has no rendered proxy; run `aw run proxies` first")
    S._no_video(row, case_id)
    spec = concept_spec(run, case_id, spec)
    build = load_modeler(modeler)
    steps, start = [], _spent(run)

    def step(name, status, **detail):
        cost = _spent(run)
        entry = {"step": name, "status": status, **detail,
                 "cost": {k: cost[k] - before[k] for k in cost}}
        steps.append(entry)
        echo(f"[{len(steps)}/{len(STEPS)}] {name}: {status} — " + ", ".join(f"{k}={v}" for k, v in detail.items()
                                                                       if not isinstance(v, (dict, list)))
             + f" (cost: {entry['cost']['sends']} send(s), {entry['cost']['agent_calls']} agent call(s))")
        return entry

    def done(stopped):
        end = _spent(run)
        return {"case_id": case_id, "steps": steps, "stopped": stopped,
                "spent": {k: end[k] - start[k] for k in end}, "spec": spec}

    if concept_id:
        entry = S._concept(state, case_id, concept_id)
        require(entry.get("authorizes") == "modeling",
                f"Concept {concept_id} has no whole-image PASS; it does not authorize modeling")
        before = _spent(run)
        step("concept", "REUSED", concept=concept_id)
        step("concept_review", "PASS", concept=concept_id, reused=True)
    else:
        before = _spent(run)
        entry = S.concept(run, case_id, spec=spec, actor=actor, evidence=evidence)
        step("concept", entry["status"], concept=entry["id"], call=entry["call_id"])
        if entry["status"] != "SUCCEEDED":
            return done("concept")
        concept_id = entry["id"]
        before = _spent(run)
        outcome = S.review_concept(run, case_id, concept_id, concept_reviewer)
        verdict = outcome.get("verdict") if outcome["status"] == "SUBMITTED" else outcome["status"]
        step("concept_review", verdict, concept=concept_id, failing=outcome.get("failing_checks") or [],
             reason=(outcome.get("reason") or "")[:300])
        if verdict != "PASS":
            return done("concept_review")
    before = _spent(run)
    packages = run.root / "subjects" / case_id / "packages"
    n = 1
    while (packages / f"chain-{concept_id}-{n}").exists():
        n += 1
    staging = packages / f"chain-{concept_id}-{n}"
    staging.mkdir(parents=True)
    concept_image = S._concept(run.store.snapshot(), case_id, concept_id).get("output")
    # Bind the modeler input to the reviewed image and its concept entry.
    try:
        package = build(run=run, case=read(run.root / "cases" / case_id / "case.json"),
                        spec={**spec, "concept": concept_image, "concept_id": concept_id}, folder=staging)
    except Exception as error:  # noqa: BLE001 - the modeler is pluggable; its refusal stops the chain
        step("build", "REFUSED", reason=str(error)[:500])
        return done("build")
    step("build", "BUILT", package=str(Path(package).relative_to(run.root)))
    before = _spent(run)
    try:
        revision = S.revise(run, case_id, package=package, actor=actor, evidence=evidence,
                            agent_settings=revision_reviewer or concept_reviewer, concept_id=concept_id)
    except HarnessError as error:  # a binding check refuses before the review is charged
        step("revise", "REFUSED", reason=str(error)[:500])
        return done("revise")
    verdict = revision.get("verdict") if revision.get("review_status") == "SUBMITTED" else revision.get("review_status")
    step("revise", verdict, revision=revision["id"], failing=revision.get("failing_checks") or [])
    if verdict != "PASS":
        return done("revise")
    before = _spent(run)
    shown = S.present(run, case_id)
    step("present", "PRESENTED", revision=shown["revision"], version=shown["version"], page=shown["page"],
         next=f"aw run subject-decide {run.root} --case {case_id} --decision APPROVE|REJECT --actor NAME "
              "--evidence \"user's exact words\"")
    return done(None)
