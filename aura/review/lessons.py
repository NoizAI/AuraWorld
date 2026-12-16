"""Record scene clarifications from operator instructions and recurring review defects.

Count each defect once per case. Clarifications apply to future runs because
existing runs already hold frozen copies of the scene.
"""
from __future__ import annotations

import json

from ..core import file_lock, now, read, require, write, write_text
from ..core.paths import asset_path, data_root, scenes_root

CONFIG = "configs/review-lessons.json"
DEFAULTS = {"min_cases": 3, "quote_chars": 220}
STAGES = ("IMAGE", "VIDEO")


def config() -> dict:
    path = asset_path(CONFIG)
    return {**DEFAULTS, **(read(path) if path.is_file() else {})}


def _scene_file(scene_id):
    path = scenes_root() / scene_id / "review.json"
    return path if path.is_file() else None


def _log(scene_id):
    return data_root() / "lessons" / f"{scene_id}.json"


def add(scene_id, *, text, source, stages=STAGES, profiles=None, key=None) -> dict:
    """Append one clarification to the scene package. Returns it (or the one already there for `key`)."""
    text = " ".join(str(text).split())
    require(text, "A clarification needs its text")
    require(isinstance(source, dict) and source.get("kind"), "A clarification records where it came from")
    require(set(stages) <= set(STAGES) and stages, f"Clarification stages are {STAGES}")
    path = _scene_file(scene_id)
    require(path, f"Scene {scene_id} has no scenes/{scene_id}/review.json")
    with file_lock(data_root() / "lessons" / f".{scene_id}.scene.lock"):
        review = read(path)
        rows = review.setdefault("clarifications", [])
        ident = key or f"user-{len([r for r in rows if str(r.get('id', '')).startswith('user-')]) + 1}"
        found = next((r for r in rows if r.get("id") == ident), None)
        if found:
            return found
        row = {"id": ident, "stages": list(stages), "text": text,
               "source": {**source, "added_at": now()}}
        if profiles:
            row["profiles"] = list(profiles)
        rows.append(row)
        # The scene package is read by people as well: keep it indented, written atomically.
        write_text(path, json.dumps(review, ensure_ascii=False, indent=1) + "\n")
    return row


TEMPLATE = "agents/clarifier"
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["add", "text"],
          "properties": {"add": {"type": "boolean"}, "text": {"type": "string", "maxLength": 600}}}


def clarifier_request(scene, structure, error_type, reasons, existing):
    """The prompt of the call that writes a recurring defect up as a clarification."""
    label = next((r.get("label") for r in scene.semantics.get("salient_structures") or []
                  if r["id"] == structure), structure)
    lines = [f"Scene: {scene.spec.get('title', '')}",
             f"Structure: {label} (id {structure})",
             f"Defect type: {error_type}",
             "What the independent reviews saw (one line per case):", *[f"- {r}" for r in reasons],
             "Existing clarifications of this scene:", *([f"- {c['text']}" for c in existing] or ["- none"])]
    return "\n".join(lines)


def note_review(run, case_id, result, *, wording=None) -> list:
    """Log production VIDEO defects and return any new scene clarifications.

    The wording callback receives the structure, error type, reasons and existing
    clarifications. Returning None declines an addition. Exceptions allow a retry
    when the defect recurs.
    """
    if run.config.get("mode") != "production" or result.get("verdict") != "REWORK":
        return []
    scene_id = run.config["scene"]["scene_id"]
    path_review = _scene_file(scene_id)
    if not path_review:
        return []
    settings = config()
    labels = {r["id"] for r in (run.scene.semantics or {}).get("salient_structures") or []}
    added = []
    path = _log(scene_id)
    with file_lock(path.with_name(f".{scene_id}.lock")):
        log = read(path) if path.is_file() else {"scene_id": scene_id, "defects": {}, "added": []}
        log.setdefault("declined", [])
        for defect in result.get("defects") or []:
            structure = defect.get("structure_id")
            if not isinstance(structure, str) or structure not in labels:
                continue          # a recurring problem must be one the scene can name
            key = f"recurring-{defect['error_type']}-{structure}"
            seen = log["defects"].setdefault(key, [])
            case_key = f"{run.config['id']}/{case_id}"
            if not any(s["case"] == case_key for s in seen):
                seen.append({"case": case_key, "review": result.get("assignment", {}).get("path"),
                             "reason": str(defect.get("reason", ""))[:settings["quote_chars"]], "at": now()})
            if (len(seen) < settings["min_cases"] or key in log["added"] or key in log["declined"]
                    or wording is None):
                continue
            existing = read(path_review).get("clarifications", [])
            try:
                text = wording(structure, defect["error_type"], [s["reason"] for s in seen], existing)
            except Exception as error:  # noqa: BLE001 - the wording is retried at the next occurrence
                log.setdefault("errors", []).append({"key": key, "error": str(error)[:300], "at": now()})
                continue
            if not text:
                log["declined"].append(key)
                continue
            added.append(add(scene_id, text=text, key=key,
                             source={"kind": "recurring_defect", "error_type": defect["error_type"],
                                     "structure_id": structure, "cases": [s["case"] for s in seen]}))
            log["added"].append(key)
        write(path, log)
    return added
