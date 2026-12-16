"""Combine the base review rules with a scene profile for a new run.

The profile selects checks, clarifications and the round's timing policy.
Reviews use the structure version frozen with their assignments.
"""
from __future__ import annotations

from copy import deepcopy
import json

from ..core import require
from ..core.paths import prompts_root

OUTCOMES = ("PASS", "REWORK")
VERSION = "v5"
VERSIONS = (VERSION,)
DEFAULT_VERSION = VERSION
# Use event-aware sampling and bounded visual inspection.
VISUAL_PROTOCOL = "event-visual-v1"


def base() -> dict:
    return json.loads((prompts_root() / "review" / "base.json").read_text())


def review_structure_version(scene_review: dict) -> str:
    """Return the current structure for new runs, regardless of the scene's version pin."""
    return VERSION


def compose(scene_review: dict, profile_name: str, *, version: str | None = None) -> dict:
    """The frozen policy of one profile."""
    profile = scene_review["profiles"].get(profile_name)
    require(profile is not None, f"Unknown review profile {profile_name!r}")
    require(version in (None, VERSION), f"Unknown review structure version {version!r}; only {VERSION} is current")
    b = base()
    require(b.get("version") == VERSION, "prompts/review/base.json is not the current review structure")
    policy = {
        "id": profile["id"], "profile": profile_name, "scene_id": scene_review["scene_id"],
        "dataset_round": profile["dataset_round"], "review_structure_version": VERSION,
        "visual_protocol": VISUAL_PROTOCOL,
        "image_repair_instruction": b.get("image_repair_instruction", False),
        "video_checks": deepcopy(b["video_checks"]), "image_checks": deepcopy(b["image_checks"]),
        "subject_checks": deepcopy(b["subject_checks"]), "event_checks": deepcopy(b.get("event_checks", {})),
        "kind_checks": deepcopy(b["kind_checks"]),
        "tolerance": b["tolerance"], "error_types": deepcopy(b["error_types"]),
        "budget": deepcopy(b["budget"]), "supplemental_evidence": b["supplemental_evidence"],
        "renderer_strategy": deepcopy(b["renderer_strategy"]),
    }
    if profile.get("round_context"):
        policy["round_context"] = profile["round_context"]
    for name in profile.get("checks", []):
        check = scene_review["checks"][name]
        for stage in check["stages"]:
            if stage in ("IMAGE", "VIDEO"):
                policy[f"{stage.lower()}_checks"][name] = check["text"]
    # Apply profile filters and exclude clarifications superseded by the base policy.
    superseded = set(b.get("superseded_clarifications", []))
    policy["clarifications"] = [deepcopy(c) for c in scene_review.get("clarifications", [])
                                if c.get("id") not in superseded and profile_name in c.get("profiles", [profile_name])]
    policy["structural_checks"] = list(scene_review.get("repair", {}).get("structural_checks", []))
    # Scene wording takes precedence over program check names shared with subject reviews.
    input_checks = {**input_gate()["checks"], **scene_review.get("input_checks", {})}
    if input_checks:
        policy["input_checks"] = input_checks
    policy["time_alignment"] = _time_alignment(b.get("time_alignment"), profile["dataset_round"])
    return policy


# Checks for temporal consistency.
TEMPORAL_CHECKS = ("camera_route", "route_timing", "event_order", "actions", "transitions")


def _time_alignment(rule: dict, dataset_round) -> dict:
    """Use the round's timing level or the policy default for an unlisted round."""
    require(isinstance(rule, dict), "prompts/review/base.json must define time_alignment")
    levels = list(rule["levels"])
    level = rule["rounds"].get(str(dataset_round), rule["default"])
    require(level in levels, f"Unknown time alignment level {level!r}; choose one of {levels}")
    return {"level": level, "levels": levels, "round": dataset_round, "text": rule["text"][level],
            "temporal_checks": list(TEMPORAL_CHECKS)}


def escalated_time_alignment(policy: dict, augmentation: dict | None) -> dict:
    """Tighten timing by one level for augmentations targeting temporal checks."""
    plan = policy.get("time_alignment")
    if not plan or not augmentation:
        return plan
    lever = augmentation.get("lever")
    checks = set(augmentation.get("checks") or []) | ({augmentation["check"]} if augmentation.get("check") else set())
    if lever not in ("route", "events", "revisit") and not (checks & set(plan["temporal_checks"])):
        return plan
    levels = plan["levels"]
    index = min(len(levels) - 1, levels.index(plan["level"]) + 1)
    if levels[index] == plan["level"]:
        return plan
    return {**plan, "level": levels[index], "text": base()["time_alignment"]["text"][levels[index]],
            "escalated_for": sorted(checks) or [lever],
            "note": "This case was designed against the temporal checks, so it is judged one level "
                    "stricter than the round alone implies."}


def kind_checks(policy: dict, kinds) -> dict:
    """Checks that apply only to cases of the given kinds (e.g. boundary, dynamics, human)."""
    out = {}
    for kind in kinds:
        out.update(policy.get("kind_checks", {}).get(kind, {}))
    return out


def checks_for(policy: dict, stage: str) -> dict:
    require(stage in ("IMAGE", "VIDEO", "INPUT"), f"No review checks for stage {stage}")
    if stage == "INPUT":
        require(policy.get("input_checks"), "No INPUT review checks are defined for this scene")
    return dict(policy[f"{stage.lower()}_checks"])


def error_types_for(policy: dict, stage: str, *, joints: bool, subjects: bool) -> dict:
    """Select REWORK types applicable to this stage, joint configuration and subject inventory."""
    met = {"joints": joints, "subjects": subjects}
    return {name: {"text": row["text"], "decision": row["decision"]}
            for name, row in (policy.get("error_types") or {}).items()
            if row["decision"] == "REWORK" and stage in row.get("stages", (stage,))
            and met.get(row.get("needs"), True)}


def input_gate() -> dict:
    """Load and validate the program checks and issue mapping for the proxy gate."""
    source = json.loads((prompts_root() / "review" / "input.json").read_text())
    require(source.get("decided_in_code") is True,
            "prompts/review/input.json must state that the PROXY stage is decided in code")
    require(source.get("reads") and source.get("writer") and source.get("decision"),
            "prompts/review/input.json must name the file it reads, its writer and the decision rule")
    return source


input_base = input_gate
