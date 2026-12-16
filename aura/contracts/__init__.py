"""Shared record validation and review policy fingerprints."""
from __future__ import annotations

import math
import re

from ..core import canonical, digest, require

_KINDS = {
    "object": lambda x: isinstance(x, dict),
    "array": lambda x: isinstance(x, list),
    "string": lambda x: isinstance(x, str),
    "boolean": lambda x: type(x) is bool,
    "integer": lambda x: type(x) is int,
    "null": lambda x: x is None,
    "number": lambda x: type(x) in (int, float) and math.isfinite(x),
}


def validate_json(value, schema):
    """Fail at the offending field before an invalid response becomes a durable record."""
    canonical(value)  # Reject nonfinite numbers even in unconstrained fields.

    def walk(item, rule, path):
        for key in ("oneOf", "anyOf"):
            if key in rule:
                matches = 0
                for branch in rule[key]:
                    try:
                        walk(item, branch, path)
                        matches += 1
                    except ValueError:
                        pass
                require(matches == 1 if key == "oneOf" else matches >= 1,
                        f"{path}: no unambiguous schema alternative")
        if "const" in rule:
            require(canonical(item) == canonical(rule["const"]), f"{path}: wrong constant")
        if rule.get("type"):
            types = rule["type"] if isinstance(rule["type"], list) else [rule["type"]]
            require(any(kind in _KINDS and _KINDS[kind](item) for kind in types),
                    f"{path}: expected {rule['type']}")
        if "enum" in rule:
            require(item in rule["enum"], f"{path}: unknown value")
        if isinstance(item, dict):
            require(set(rule.get("required", [])) <= item.keys(), f"{path}: missing required fields")
            properties = rule.get("properties", {})
            if rule.get("additionalProperties") is False:
                require(item.keys() <= properties.keys(), f"{path}: unexpected fields")
            for key, child in item.items():
                if key in properties:
                    walk(child, properties[key], f"{path}.{key}")
                elif isinstance(rule.get("additionalProperties"), dict):
                    walk(child, rule["additionalProperties"], f"{path}.{key}")
        elif isinstance(item, list):
            require(len(item) >= rule.get("minItems", 0), f"{path}: too few items")
            require(len(item) <= rule.get("maxItems", 100000), f"{path}: too many items")
            if rule.get("uniqueItems"):
                require(len({canonical(v) for v in item}) == len(item), f"{path}: duplicate items")
            for index, child in enumerate(item):
                walk(child, rule.get("items", {}), f"{path}[{index}]")
        if isinstance(item, str):
            require(len(item) >= rule.get("minLength", 0), f"{path}: string too short")
            require(len(item) <= rule.get("maxLength", math.inf), f"{path}: string too long")
            if "pattern" in rule:
                require(re.search(rule["pattern"], item) is not None, f"{path}: string pattern mismatch")
        if type(item) in (int, float):
            require(item >= rule.get("minimum", -math.inf), f"{path}: below minimum")
            require(item <= rule.get("maximum", math.inf), f"{path}: above maximum")
    walk(value, schema, "output")
    return value


# Shared by assignments and reference reuse. Only include fields visible to IMAGE reviewers.
IMAGE_POLICY_FIELDS = ("id", "dataset_round", "image_checks", "subject_checks", "event_checks", "kind_checks", "tolerance",
                       "round_context", "review_structure_version", "clarifications", "construction_scope",
                       "budget")


def image_review_digest(policy: dict) -> str:
    """Invalidate shared images only when the applicable review policy changes."""
    subset = {key: policy[key] for key in IMAGE_POLICY_FIELDS if key in policy}
    return digest({"schema": "worldharness-image-review-policy-v1", **subset})
