"""Optional scene-owned exploration graph, carried unchanged into production inputs."""
from __future__ import annotations

import math
from pathlib import Path

from ..core import read, require

SCHEMA = "worldharness-exploration-v1"
MODES = ("walk", "climb", "step")
CONTENTS = ("camera_exploration", "human_environment", "human_object", "animal_nature",
            "new_object", "physics", "scene_control", "transition")


def point(value):
    return (isinstance(value, list) and len(value) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value))


def validate(value: dict, world: dict) -> dict:
    require(value.get("schema") == SCHEMA, "Unknown exploration schema")
    entities = {e["id"] for e in world["entities"]}
    indexed = {}
    for key in ("regions", "connections", "routes", "motion_targets"):
        rows = value.get(key, [])
        require(isinstance(rows, list), f"exploration.{key} must be a list")
        ids = [r["id"] for r in rows]
        require(all(isinstance(i, str) and i for i in ids) and len(ids) == len(set(ids)),
                f"exploration.{key} needs unique nonempty ids")
        indexed[key] = {r["id"]: r for r in rows}
    regions = indexed["regions"]
    for row in regions.values():
        require(point(row.get("anchor")), f"region {row['id']} needs a finite XYZ anchor")
        require(math.isfinite(row.get("radius", 1)) and row.get("radius", 1) > 0, "Invalid region radius")
    for row in indexed["connections"].values():
        require(row.get("from") in regions and row.get("to") in regions, "Connection has unknown region")
        require(row.get("mode") in MODES, "Unknown connection mode")
        path = row.get("path", [])
        require(len(path) >= 2 and all(point(p) for p in path), "Connection needs finite XYZ path")
        if "body_lean_degrees" in row:
            leans = row["body_lean_degrees"]
            require(row["mode"] == "climb" and isinstance(leans, list) and len(leans) == len(path)
                    and all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 55 for v in leans),
                    "Body lean needs one finite angle within 0..55 degrees per climb path point")
        require(row.get("contact_entities") and set(row["contact_entities"]) <= entities,
                "Connection needs existing contact entities")
        for end, p in (("from", path[0]), ("to", path[-1])):
            region = regions[row[end]]
            require(math.dist(p, region["anchor"]) <= region.get("radius", 1),
                    f"Connection {row['id']} does not reach its {end} region")
    for row in indexed["routes"].values():
        require(set(row.get("contents", CONTENTS)) <= set(CONTENTS), f"Route contents must use production category ids: {CONTENTS}")
        require(set(row.get("viewpoints", ("first_person", "external"))) <= {"first_person", "external"},
                "Route viewpoints must use first_person or external")
        constraints = row.get('viewpoint_constraints', {})
        require(isinstance(constraints, dict) and set(constraints) <= {'first_person', 'external'},
                'Unknown viewpoint constraint')
        for viewpoint, constraint in constraints.items():
            require(viewpoint not in row.get('viewpoints', ('first_person', 'external'))
                    and isinstance(constraint, dict) and constraint.get('reason') and constraint.get('evidence'),
                    'Excluded viewpoint needs a concrete reason and evidence')
        require(row.get("regions") and set(row["regions"]) <= set(regions), "Route has unknown regions")
        require(set(row.get("connections", [])) <= set(indexed["connections"]), "Route has unknown connections")
        require(point(row.get("look_at")), "Route needs finite XYZ observation target")
        require(all(point(p) for p in row.get("camera_eyes", [])), "Route camera_eyes need finite XYZ positions")
        hints = row.get('camera_eyes_by_viewpoint', {})
        require(isinstance(hints, dict) and set(hints) <= {'first_person', 'external'}
                and all(isinstance(ps, list) and all(point(p) for p in ps) for ps in hints.values()),
                'Viewpoint camera hints need finite XYZ positions')
        require(row.get("weight", 1) > 0 and math.isfinite(row.get("weight", 1)), "Invalid route weight")
        require(math.isfinite(row.get("min_duration", 0)) and row.get("min_duration", 0) >= 0, "Invalid route duration")
        for cid in row.get("connections", []):
            c = indexed["connections"][cid]
            require(c["from"] in row["regions"] and c["to"] in row["regions"], "Route omits connection region")
    used = set()
    for row in indexed["motion_targets"].values():
        ids = row.get("entities", [])
        require(ids and len(ids) == len(set(ids)) and set(ids) <= entities, "Motion target has invalid entities")
        require(not used.intersection(ids), "Motion targets overlap")
        used.update(ids)
        require(point(row.get("pivot")), "Motion target needs finite XYZ pivot")
        limit = row.get("max_displacement", 1)
        require(math.isfinite(limit) and 0 < limit <= 5, "Invalid motion target displacement limit")
    return value


def load(root: Path, spec: dict, world: dict) -> dict | None:
    name = spec.get("exploration")
    if name is None:
        return None
    require(isinstance(name, str) and not Path(name).is_absolute() and ".." not in Path(name).parts,
            "Invalid exploration asset path")
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(), "Invalid exploration asset path")
    return validate(read(path), world)


def assign(slots: list[dict], asset: dict | None, *, duration: float, required_routes=(), flexible=False,
           honor_scene_required=True) -> list[dict]:
    """Distribute compatible routes across slots without changing their content/viewpoint quotas.

    Least-used routes win first; weights distribute subsequent uses. Impossible coverage is explicit.
    """
    if not asset:
        require(not required_routes, "Required exploration routes need an exploration asset")
        return slots
    routes = asset.get("routes", [])
    require(set(required_routes) <= {r["id"] for r in routes}, "Unknown required exploration route")
    counts = {r["id"]: 0 for r in routes}
    compatible = []
    for slot in slots:
        compatible.append([r for r in routes if slot["content"] in r.get("contents", ["camera_exploration", "human_environment"])
                    and slot["viewpoint"] in r.get("viewpoints", ["first_person", "external"])
                    and (not slot["gt_start"] or r.get("gt_start", False))
                    and r.get("min_duration", 0) <= duration])
    reserved = {}

    def match(route, seen):
        for i, choices in enumerate(compatible):
            if i in seen or route not in choices:
                continue
            seen.add(i)
            if i not in reserved or match(reserved[i], seen):
                reserved[i] = route
                return True
        return False

    for route in routes:
        if (honor_scene_required and route.get("required")) or route["id"] in required_routes:
            require(match(route, set()), f"Batch cannot cover required exploration route {route['id']}; change slots or batch size")
    for route in reserved.values():
        counts[route["id"]] += 1
    result = []
    for i, slot in enumerate(slots):
        row = dict(slot)
        eligible = compatible[i]
        if flexible:
            row['exploration_candidates'] = [r['id'] for r in eligible]
            row['allow_free_exploration'] = True
            if i in reserved:
                row['exploration_route'] = reserved[i]['id']
            result.append(row)
            continue
        if i in reserved or eligible:
            route = reserved[i] if i in reserved else min(eligible, key=lambda r: (counts[r["id"]] / r.get("weight", 1), routes.index(r)))
            row["exploration_route"] = route["id"]
            if i not in reserved:
                counts[route["id"]] += 1
        result.append(row)
    missing = [r["id"] for r in routes if honor_scene_required and r.get("required") and not counts[r["id"]]]
    require(not missing, f"Batch cannot cover required exploration routes: {missing}; change slots or batch size")
    return result
