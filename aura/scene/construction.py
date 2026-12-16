"""Apply case-specific replacements to declared completion regions.

Policies must match the scene registry digest. Builders are keyed by scene and
builder ID, and observed geometry stays fixed.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Callable

from ..core import digest, read, require, seal, sealed, sha256_file

ROLE = "environment_fixture"
_BUILDERS: dict[tuple[str, str], Callable] = {}


def register_builder(scene_id: str, builder_id: str):
    """Decorator used by `output/scenes/<id>/builders.py`."""
    def wrap(function):
        key = (scene_id, builder_id)
        require(key not in _BUILDERS or _BUILDERS[key] is function, f"Builder already registered: {key}")
        _BUILDERS[key] = function
        return function
    return wrap


def builder(scene_id: str, builder_id: str):
    require((scene_id, builder_id) in _BUILDERS, f"No construction builder {builder_id!r} for scene {scene_id!r}")
    return _BUILDERS[(scene_id, builder_id)]


def load_policy(scene_dir: Path, version: str | None = None):
    """Load a registered policy from one scene package (current version by default)."""
    registry_path = scene_dir / "construction" / "registry.json"
    if not registry_path.exists():
        return None
    registry = read(registry_path)
    version = version or registry["current"]
    entry = next((e for e in registry["versions"] if e["version"] == version), None)
    require(entry, f"Construction version {version} is not registered")
    path = scene_dir / "construction" / entry["file"]
    require(sha256_file(path) == entry["sha256"], f"Registered construction policy changed: {path}")
    return read(path)


def _group(rules, group):
    require(group in rules["variable_groups"], f"Unknown variable group: {group}")
    return rules["variable_groups"][group]


def option(rules, group, choice):
    spec = _group(rules, group)
    require(choice in spec["options"], f"Unapproved {group} variation: {choice}")
    return spec["options"][choice]


def _parts(world, rules, group):
    spec = _group(rules, group)
    parts = [e for e in world["entities"] if e["id"].startswith(spec["entity_prefix"])]
    require(parts and all(e.get("scope") == "declared_completion" for e in parts),
            f"Group {group} must cover only declared_completion entities")
    if "expected_parts" in spec:
        require(len(parts) == spec["expected_parts"], f"Group {group} part count changed")
    ids = {e["id"] for e in parts}
    require(not any(ids.intersection(j["members"]) for j in world.get("joints", {}).values()),
            "A variable completion cannot contain GT fixture joints")
    return parts


def expected(world, rules, choices: dict, scales=None):
    """Return the sealed environment record and the replacement entities."""
    hidden, replacements = [], []
    for group, choice in sorted(choices.items()):
        selected = option(rules, group, choice)
        parts = _parts(world, rules, group)
        geometry = selected.get("geometry")
        if choice != _group(rules, group).get("default"):
            hidden += [e["id"] for e in parts]
        if geometry:
            build = builder(rules["scene_id"], geometry["builder"])
            replacements += build(world=world, parts=parts, group=group, choice=choice,
                                  params=geometry.get("params", {}), bounds=_group(rules, group).get("bounds", {}),
                                  scales=(scales or {}).get(group))
    record = {"schema": "worldharness-case-environment-v1", "policy_id": rules["id"],
              "policy_sha256": digest(rules), "world_sha256": digest(world), "choices": dict(choices),
              "hidden_entities": hidden, "replacement_ids": [e["id"] for e in replacements],
              "replacement_sha256": digest(replacements)}
    if scales:
        record["geometry_scales"] = scales
    return seal(record), replacements


def choose(world, rules, case, choices: dict, *, scales=None):
    """A new case dict with the given choices; the shared world is unchanged."""
    result = deepcopy(case)
    old = set(result.get("environment", {}).get("replacement_ids", []))
    result["additions"] = [e for e in result.get("additions", []) if e["id"] not in old]
    env, additions = expected(world, rules, choices, scales)
    result["environment"] = env
    result["additions"] += additions
    return result


def validate(world, rules, case):
    env = sealed(case["environment"])
    require(env["policy_id"] == rules["id"] and env["policy_sha256"] == digest(rules),
            "Case environment policy differs from the frozen scene policy")
    expected_env, additions = expected(world, rules, env["choices"], env.get("geometry_scales"))
    require(env == expected_env, "Case variation may alter only its declared groups")
    actual = [e for e in case.get("additions", []) if e.get("role") == ROLE]
    require(actual == additions, "Completion replacement geometry changed")
    animated = set(case.get("objects", {})) | set(case.get("entity_tracks", {})) | set(case.get("articulations", {}))
    require(not set(env["replacement_ids"]).intersection(animated),
            "Selected context is constant within a case, not an animated subject")
    return env


def instruction(rules, case, *, field="instruction"):
    """Generation/review text for the case's choices, from the policy template."""
    env = case.get("environment")
    if not env:
        return ""
    texts = [option(rules, group, choice)[field] for group, choice in sorted(env["choices"].items())]
    template = rules.get(f"{field}_template", "{text}")
    return template.format(text="; ".join(texts))


def golden(world, rules):
    """Replacement digests for every single-group choice (stored per scene)."""
    rows = {}
    for group, spec in rules["variable_groups"].items():
        for choice in spec["options"]:
            env, additions = expected(world, rules, {group: choice})
            rows[f"{group}:{choice}"] = {"replacement_sha256": env["replacement_sha256"],
                                         "entities": len(additions)}
    return rows
