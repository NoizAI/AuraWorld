"""Assemble the measured scene, camera limits and review metadata for downstream runs."""
from __future__ import annotations

from copy import deepcopy

LIBRARY = ("person", "dog", "cat", "deer", "fox", "bird", "box", "barrel", "cart", "lantern", "bicycle")


def package(layout, world, *, scene_id, reference, proxy):
    items = layout["items"]
    salient = {k: v for k, v in items.items() if v["salient"]}
    subject = layout.get("subject")
    sites = layout["sites"]
    targets = _targets(layout)
    instances = {}
    for e in world["entities"]:
        item = e["id"].split("/")[0]
        if item in items and e.get("instance") is not None:
            instances.setdefault(item, {}).setdefault(e["instance"], []).append(e["id"])
    scene = {"schema": "worldharness-scene-v1", "id": scene_id, "title": layout["title"], "style": layout["style"],
             "reference": reference, "world": "world.json", "proxy": deepcopy(proxy),
             "camera_sites": sites, "targets": targets, "object_site": targets[0],
             "actor_site": _actor_site(layout, subject, world),
             # the library's person figure is 0.975 of its reference height (scene/subjects.py)
             "person_height": round(float(subject["height"]) / 0.975, 3) if subject and subject["kind"] == "person"
             else 1.7,
             "gt_camera": {k: layout["camera"][k] for k in ("horizontal_fov", "horizon_row", "eye_height",
                                                            "pitch_deg", "target", "image")},
             "rules": list(layout["rules"]), "renderers": {"base": {"kind": "h3", "lora": None}}, "notes": ""}
    if layout.get("camera_volume"):
        # Where every case's camera must stay (world/volume.py): the world was built complete for it.
        scene["camera_volume"] = deepcopy(layout["camera_volume"])
    semantics = {"schema": "worldharness-scene-semantics-v1", "scene_id": scene_id,
                 "nouns": {"scene": layout["title"], "materials_label": "scene materials"},
                 "salient_structures": [{"id": k, "label": v["label"], "entities": [k + "/"], "count": v["count"],
                                         "count_rules": [], "evidence": v["evidence"]} for k, v in salient.items()],
                 "inventory": [{"id": k, "label": v["label"], "count": v["count"], "scope": v["scope"],
                                "salient": v["salient"], "representation": v.get("representation", "individual")}
                               for k, v in items.items()],
                 "instances": instances,
                 "joint_names": {k: j.get("label") or k.replace("_", " ").replace("-", " ")
                                 for k, j in world.get("joints", {}).items()},
                 "region_names": {k + "/": v["label"] for k, v in items.items()},
                 "support_planes": {"ground": "ground"},
                 # The photograph's own subject is not part of the scene: every case brings its own, so
                 # its description must not name the people a case introduces.
                 "subject_names": {},
                 "camera_level": {"label": "eye-level"},
                 "subject_library": {"kinds": sorted({"person"} | ({subject["kind"]} if subject and
                                                                   subject["kind"] in LIBRARY else set())),
                                     "site": "actor_site", "height_reference": "person_height"},
                 "subject_checks": {"person": {"height_range": [1.2, 2.0], "feet_on_floor": False}},
                 "backdrop_regions": list(layout["backdrop"])}
    # The review and the captions read the scene from `semantics` (its structures, inventory and
    # backdrop) and lay it out themselves; scene knowledge is added later as clarifications, from
    # what reviews and the user actually see (review/lessons.py). Nothing here restates it.
    review = {"schema": "worldharness-scene-review-v1", "scene_id": scene_id,
              "note": "Packaged from the accepted world build. Clarifications are added from reviews and the user.",
              "checks": {}, "clarifications": [],
              "profiles": {"round1": {"id": f"{scene_id}-round1-v1", "dataset_round": 1, "checks": []},
                           "round2": {"id": f"{scene_id}-round2-v1", "dataset_round": 2, "checks": []}},
              "repair": {"structural_checks": ["fixed_structure", "layout", "continuity"]}}
    prompts = {"schema": "worldharness-scene-prompts-v1", "scene_id": scene_id, "append_case_description": False}
    return scene, semantics, review, prompts


def _actor_site(layout, subject, world=None):
    """Where an introduced subject stands when the photograph has none: the freest camera site.

    The traced subject's own position when there is one. Otherwise it used to be `targets[0]` --
    the first point of interest, i.e. a salient object's centre -- which put every introduced
    person inside that object: the probe then failed the whole case as "subject passes through
    geometry". The camera sites are the one set of spots the world is already built to keep clear
    (0.4 m of clearance, no collision, checked in `checks`), so the farthest of them from the GT
    camera is used, where the actor is not standing in the camera's own place either.
    """
    if subject:
        return subject["position"]
    floor = layout["camera"]["floor_z"]
    # The measured layout writes sites as [x, y, z]; a spec document may write {x, y}.
    sites = [[float(s["x"]), float(s["y"])] for s in layout.get("sites") or [] if isinstance(s, dict)] or \
            [[float(s[0]), float(s[1])] for s in layout.get("sites") or [] if len(s) >= 2]
    if not sites:
        targets = _targets(layout)
        return [targets[0][0], targets[0][1], floor]
    if world and world.get("entities"):
        from ...world.support import Support
        support = Support(world)
        elevated = {tuple(s[:2]): float(s[2]) - float(layout["camera"]["eye_height"])
                    for s in layout.get("sites", []) if isinstance(s, list) and len(s) >= 3}
        for spot in sorted(sites, key=lambda s: -(s[0] ** 2 + s[1] ** 2)):
            found = support.walkable(*spot, near=elevated.get(tuple(spot), floor))
            if found is not None and support.clear(*spot, found[0] + .15, 1.7):
                return [round(spot[0], 3), round(spot[1], 3), round(found[0], 3)]
    spot = max(sites, key=lambda s: s[0] ** 2 + s[1] ** 2)
    return [round(spot[0], 3), round(spot[1], 3), floor]


def _targets(layout):
    """Points of interest for camera routes: the subject, salient instances, then other instances."""
    floor = layout["camera"]["floor_z"]
    out = []
    if layout.get("subject"):
        p = layout["subject"]["position"]
        out.append([p[0], p[1], p[2] + 0.55 * layout["subject"]["height"]])
    ranked = sorted(layout["items"].values(), key=lambda v: (not v["salient"], v["scope"] == "background"))
    for item in ranked:
        if item["scope"] == "background":
            continue
        for inst in item["instances"][:2]:
            p = _instance_point(inst, floor)
            if p is not None and len(out) < 8:
                out.append(p)
    return [[round(float(c), 3) for c in p] for p in out] or [[0.0, 5.0, floor + 0.8]]


def _instance_point(inst, floor):
    if "center" in inst:
        c = inst["center"]
        h = inst.get("height", 1.0)
        return [c[0], c[1], (c[2] if len(c) > 2 else floor) + 0.5 * h]
    if "base" in inst:
        b = inst["base"]
        return [b[0], b[1], b[2] + 0.5 * min(inst.get("height") or 2.0, 4.0)]
    if "position" in inst:
        p = inst["position"]
        return [p[0], p[1], (p[2] if len(p) > 2 else floor) + 0.5]
    if "a" in inst:
        a, b = inst["a"], inst["b"]
        return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2 + 0.4]
    return None
