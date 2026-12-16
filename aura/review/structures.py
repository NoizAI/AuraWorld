"""Validate the scene's salient structures for independent review.

Count rules default to approximate. Exact counts require entity prefixes so
the proxy can report visible parts per frame. Normalize open regions and
look-alike pairs for the review brief.
"""
from __future__ import annotations

from ..core import require

REQUIREMENTS = ("exact", "approximate", "none")
DEFAULT_REQUIREMENT = "approximate"


def _strings(value, where):
    """Normalize a string or list into a list of nonempty, stripped strings."""
    if value is None:
        return []
    if isinstance(value, str):
        require(value.strip(), f"{where} must not be empty")
        return [value.strip()]
    require(isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value),
            f"{where} must be a list of non-empty strings")
    return [v.strip() for v in value]


def _prefixes(value, where):
    return _strings(value, where)


def _part(rule, where):
    require(isinstance(rule, dict), f"{where} count rule must be an object")
    require(rule.get("part"), f"{where} count rule needs a part name")
    requirement = rule.get("requirement", DEFAULT_REQUIREMENT)
    require(requirement in REQUIREMENTS, f"{where} part {rule['part']!r} has requirement {requirement!r}; "
                                         f"choose one of {REQUIREMENTS}")
    count = rule.get("count")
    require(count is None or (isinstance(count, int) and count >= 0),
            f"{where} part {rule['part']!r} needs a whole-number count")
    entities = _prefixes(rule.get("entities"), f"{where} part {rule['part']!r}")
    if requirement == "exact" and not entities:
        require(False, f"{where} part {rule['part']!r} is declared exact but binds no entities, so the proxy "
                       "cannot report how many are visible per frame")
    return {"part": rule["part"], "count": count, "requirement": requirement, "entities": entities,
            "tolerance": rule.get("tolerance")}


def normalize(row):
    """One `salient_structures` entry as the review side reads it."""
    require(isinstance(row, dict) and row.get("id"), "A salient structure needs an id")
    where = f"Structure {row['id']!r}"
    structures_entities = _prefixes(row.get("entities"), where)
    require(structures_entities, f"{where} binds no entities, so the proxy cannot report its visibility")
    fraction = row.get("min_screen_fraction")
    require(fraction is None or (isinstance(fraction, (int, float)) and 0 <= fraction <= 1),
            f"{where} min_screen_fraction must be between 0 and 1")
    parts = [_part(rule, where) for rule in row.get("count_rules", [])]
    require(len({p["part"] for p in parts}) == len(parts), f"{where} repeats a part name")
    return {"id": row["id"], "label": row.get("label") or row["id"], "entities": structures_entities,
            "parts": parts, "min_screen_fraction": fraction,
            "open_regions": _strings(row.get("open_regions"), f"{where} open_regions"),
            "distinguish_from": _strings(row.get("distinguish_from"), f"{where} distinguish_from"),
            "rules": _strings(row.get("rules"), f"{where} rules"), "notes": row.get("notes", "")}


class Structures:
    """The scene's countable structures, normalized once and read everywhere."""

    def __init__(self, rows):
        self.rows = [normalize(row) for row in rows]
        require(len({r["id"] for r in self.rows}) == len(self.rows), "Two salient structures share an id")

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def get(self, structure_id):
        return next((r for r in self.rows if r["id"] == structure_id), None)

    def empty_regions(self) -> list:
        """Regions the scene declares must stay empty, named with the structure that owns them."""
        return [f"{row['label']}: {region}."
                for row in self.rows for region in row["open_regions"]]

    def confusables(self) -> list:
        """Pairs the reviewer must not swap (one structure's `distinguish_from`)."""
        return [f"{row['label']} is not {other}."
                for row in self.rows for other in row["distinguish_from"]]
