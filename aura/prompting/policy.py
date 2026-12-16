"""Prompt budgets, input classification and lossless repair text handling."""

from __future__ import annotations

import hashlib

from ..core import digest, read, require
from ..core.paths import asset_path

SHORT_CAPTION_LIMIT = 2200
FEEDBACK_LIMIT = 900

# Each run freezes the limits from aura/assets/configs/prompt-budget.json.
BUDGET_SCHEMA = "worldharness-prompt-budget-v1"
BUDGET_FIELDS = ("video_prompt_chars", "model_input_bytes", "route_note_chars", "repair_chars")
DEFAULT_BUDGET = {
    "schema": BUDGET_SCHEMA,
    "video_prompt_chars": 6000,
    "model_input_bytes": 18000,
    "route_note_chars": 600,
    "repair_chars": FEEDBACK_LIMIT,
}


def load_budget(overrides=None, path=None) -> dict:
    """The prompt budget a new run freezes: the config file, then single-field overrides."""
    path = path or asset_path("configs", "prompt-budget.json")
    data = read(path) if path.is_file() else DEFAULT_BUDGET
    require(data.get("schema") == BUDGET_SCHEMA, f"Unknown prompt budget schema in {path}")
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(BUDGET_FIELDS)
    require(not unknown, f"Unknown prompt budget fields: {sorted(unknown)}")
    budget = {"schema": BUDGET_SCHEMA, **{k: data[k] for k in BUDGET_FIELDS}, **overrides}
    for key in BUDGET_FIELDS:
        require(isinstance(budget[key], int) and budget[key] > 0, f"Prompt budget {key} must be a positive integer")
    require(
        budget["route_note_chars"] + budget["repair_chars"] < budget["video_prompt_chars"],
        "The repair allowances must fit inside the VIDEO prompt allowance",
    )
    return budget


def run_budget(config: dict) -> dict:
    """The budget frozen with a run; runs created without a frozen budget use the documented defaults."""
    return config.get("prompt_budget") or DEFAULT_BUDGET


def check_budget(prompt: str, budget: dict, what="VIDEO prompt"):
    """Refuse a prompt over its character or byte allowance (it is never shortened)."""
    require(
        len(prompt) <= budget["video_prompt_chars"],
        f"{what} has {len(prompt)} characters; the frozen limit is {budget['video_prompt_chars']}",
    )
    check_model_input(prompt, budget=budget, what=what)


def check_model_input(*parts: str, budget: dict, what="Model input"):
    size = sum(len(p.encode()) for p in parts)
    require(
        size <= budget["model_input_bytes"],
        f"{what} is {size} UTF-8 bytes; the frozen limit is {budget['model_input_bytes']}",
    )
    return size


# Adaptive inputs use only the proxy until an image passes review. Conditioned
# cases receive the proxy, original reference, approved images and a short caption.
# The scene declares which operations add content in inputs.json.
INPUT_STRATEGY_SCHEMA = "worldharness-input-strategy-v1"
# The unadapted H3 renderer requires the original photograph for every video.
INPUT_STRATEGY_FIELDS = ("video_body_chars", "repair_chars", "always_gt")
DEFAULT_INPUT_STRATEGY = {
    "schema": INPUT_STRATEGY_SCHEMA,
    "id": "round2-adaptive-inputs",
    "version": 1,
    "video_body_chars": SHORT_CAPTION_LIMIT,
    "repair_chars": FEEDBACK_LIMIT,
    "always_gt": False,
}
SCENE_INPUTS_FILE = "inputs.json"
SCENE_INPUTS_SCHEMA = "worldharness-scene-inputs-v1"
# Whether an operation of each declared kind brings in content the fixed-world GT does not show.
CONTENT_KINDS = {"existing": False, "removal": False, "replacement": True, "addition": True}


def scene_inputs(scene) -> dict:
    """The scene package's content declaration (`inputs.json`), checked against its construction policy.

    `joints`: the kind of an action of a world joint (only `existing`). `construction`: for every
    variable group of the scene's construction policy, the kind of each option (`existing`,
    `removal`, `replacement`, `addition`). Every option must be declared, so no choice is guessed.
    """
    path = scene.root / SCENE_INPUTS_FILE
    require(
        path.is_file(),
        f"Scene {scene.spec['id']} declares no {SCENE_INPUTS_FILE}: the adaptive input "
        "policy needs the scene's declaration of which operations add content",
    )
    data = read(path)
    require(
        data.get("schema") == SCENE_INPUTS_SCHEMA and data.get("scene_id") == scene.spec["id"],
        f"{path}: needs schema {SCENE_INPUTS_SCHEMA} and scene_id {scene.spec['id']!r}",
    )
    require(data.get("joints", "existing") == "existing", f"{path}: an action of a world joint is `existing`")
    declared = data.get("construction", {})
    groups = (scene.construction or {}).get("variable_groups", {})
    require(set(declared) <= set(groups), f"{path}: unknown construction groups {sorted(set(declared) - set(groups))}")
    for group, spec in groups.items():
        kinds = declared.get(group, {})
        missing = sorted(set(spec.get("options", {})) - set(kinds))
        require(not missing, f"{path}: construction group {group} leaves options {missing} undeclared")
        unknown = {o: k for o, k in kinds.items() if k not in CONTENT_KINDS or o not in spec.get("options", {})}
        require(not unknown, f"{path}: construction group {group} has unknown options or kinds {unknown}")
    return {
        "schema": SCENE_INPUTS_SCHEMA,
        "scene_id": data["scene_id"],
        "joints": "existing",
        "construction": {g: dict(sorted(k.items())) for g, k in sorted(declared.items())},
    }


def load_input_strategy(scene, overrides=None, path=None) -> dict:
    """The adaptive input strategy a new run freezes: config file, single-field overrides, scene declaration."""
    path = path or asset_path("configs", "prompt-adaptive.json")
    data = read(path) if path.is_file() else DEFAULT_INPUT_STRATEGY
    require(data.get("schema") == INPUT_STRATEGY_SCHEMA, f"Unknown input strategy schema in {path}")
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(INPUT_STRATEGY_FIELDS)
    require(not unknown, f"Unknown input strategy fields: {sorted(unknown)}")
    strategy = {
        "schema": INPUT_STRATEGY_SCHEMA,
        "id": data["id"],
        "version": data["version"],
        **{k: data.get(k, DEFAULT_INPUT_STRATEGY[k]) for k in INPUT_STRATEGY_FIELDS},
        **overrides,
    }
    for key in ("video_body_chars", "repair_chars"):
        require(type(strategy[key]) is int and strategy[key] > 0, f"Input strategy {key} must be a positive integer")
    require(strategy["repair_chars"] < strategy["video_body_chars"], "The repair allowance must fit in the VIDEO text")
    require(isinstance(strategy["always_gt"], bool), "Input strategy always_gt is a boolean")
    declaration = scene_inputs(scene)
    strategy["scene_declaration"] = {
        "file": SCENE_INPUTS_FILE,
        "declaration": declaration,
        "sha256": digest(declaration),
    }
    return strategy


def classify_content(case, world, declaration) -> dict:
    """Which of a case's operations bring in content the fixed-world GT does not have.

    From the explicit content manifest: declared subjects introduce identities;
    checked source-derived outputs retain their original identity. Each construction choice has the kind
    the scene declared; actions of world joints, camera
    motion and moves of world entities are `existing`. Returns `introduces` (ids, sorted) and
    every classified operation with its kind; `entities` are the geometry IDs needing
    new-content references, including declared replacement/addition choices.
    """
    known = {e["id"] for e in world["entities"]}
    from ..contracts.content import read as read_content

    content = read_content(case, world)
    owners = {eid: subject["id"] for subject in content["introduced_subjects"] for eid in subject["entities"]}
    origins = content["geometry_origins"]
    items, new, entities = [], set(), set()
    env = case.get("environment") or {}
    covered = set(env.get("replacement_ids", []))
    for group, choice in sorted((env.get("choices") or {}).items()):
        kind = declaration.get("construction", {}).get(group, {}).get(choice)
        require(
            kind in CONTENT_KINDS,
            f"{case.get('case_id')}: construction choice {group}={choice} is not declared in the scene's inputs.json",
        )
        items.append(
            {
                "operation": "construction",
                "group": group,
                "choice": choice,
                "kind": kind,
                "hidden": len(env.get("hidden_entities", [])),
                "replacements": len(covered),
            }
        )
        if CONTENT_KINDS[kind]:
            new.add(f"{group}={choice}")
            entities |= covered
    for entity in case.get("additions", []):
        if entity["id"] in known or entity["id"] in covered or entity.get("role") == "environment_fixture":
            continue
        if entity["id"] not in owners:
            items.append(
                {
                    "operation": "derivation",
                    "id": entity["id"],
                    "kind": "existing",
                    "source": origins[entity["id"]]["source"],
                }
            )
            continue
        items.append({"operation": "addition", "id": entity["id"], "kind": "addition"})
        new.add(owners[entity["id"]])
        entities.add(entity["id"])
    if content["compatibility"] and case.get("subject"):
        items.append({"operation": "subject", "id": str(case["subject"]), "kind": "addition"})
        new.add(str(case["subject"]))
    joints = world.get("joints", {})
    for name in sorted(case.get("joints", {})):
        require(name in joints, f"{case.get('case_id')}: joint {name} is not a joint of the fixed world")
        items.append({"operation": "joint", "id": name, "kind": declaration.get("joints", "existing")})
    for name in sorted(case.get("entity_tracks", {})):
        if name in known:
            items.append({"operation": "entity_track", "id": name, "kind": "existing"})
    if case.get("camera"):
        items.append({"operation": "camera", "kind": "existing"})
    return {
        "introduces": sorted(new),
        "entities": sorted(entities),
        "operations": items,
        "content_schema": content["schema"],
        "legacy_compatibility": content["compatibility"],
    }


def input_mode(images) -> str:
    """The visual conditions of a VIDEO request: the proxy alone, or proxy + GT + reviewed images."""
    return "with_references" if images else "proxy_only"


def check_input_text(prompt: str, strategy: dict):
    """Refuse an adaptive VIDEO text over the frozen allowance (it is never shortened)."""
    require(
        len(prompt) <= strategy["video_body_chars"],
        f"Adaptive VIDEO text has {len(prompt)} characters; the frozen limit is {strategy['video_body_chars']}",
    )


def fresh_sentences(text: str, earlier: str) -> tuple[str, int]:
    """Remove repeated instructions while preserving short standalone constraints."""
    import re as _re

    def norm(sentence):
        return " ".join(_re.findall(r"[a-z0-9]+", sentence.lower()))

    kept, dropped = [], 0
    prior = norm(earlier) if earlier else ""
    for sentence in _re.split(r"(?<=[.!?])\s+", text.strip()):
        body = norm(sentence)
        if len(body) >= 12 and body in prior:
            dropped += 1
            continue
        kept.append(sentence)
    if not dropped:
        return text, 0  # nothing repeated: the text is appended byte for byte
    return " ".join(kept).strip(), dropped


# A model input may show the same text twice (the route inside the previous prompt, then the
# route section). The later copy is replaced by a marker naming the earlier line, which the
# model sees in the same input; the full text is kept and restored with its hash before sending.
QUOTE_MARK = "⟦same text as line {line} above⟧"
QUOTE_MIN_CHARS = 80


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def quote(text: str, earlier: str) -> tuple[str, dict]:
    """Replace each line of `text` that is an exact full line of `earlier` by a line marker.

    Lossless: `unquote(quoted, earlier, record)` restores `text` byte for byte and checks the
    SHA-256 in `record`. Lines shorter than `QUOTE_MIN_CHARS` and blank lines stay as they are.
    """
    require(
        "⟦same text as line" not in text and "⟦same text as line" not in earlier,
        "Quote markers already occur in the input",
    )
    seen = {}
    for number, line in enumerate(earlier.split("\n"), 1):
        seen.setdefault(line, number)
    lines, quoted = [], {}
    for index, line in enumerate(text.split("\n")):
        number = seen.get(line) if len(line) >= QUOTE_MIN_CHARS else None
        if number:
            lines.append(QUOTE_MARK.format(line=number))
            quoted[str(index)] = {"line": number, "sha256": _sha(line), "chars": len(line)}
        else:
            lines.append(line)
    result = "\n".join(lines)
    record = {"sha256": _sha(text), "size_bytes": len(text.encode()), "earlier_sha256": _sha(earlier), "quoted": quoted}
    require(unquote(result, earlier, record) == text, "Quoting is not lossless")
    return result, record


def unquote(quoted: str, earlier: str, record: dict) -> str:
    """Restore a quoted text exactly; refuse if `earlier` or the restored text differs from `record`."""
    require(_sha(earlier) == record["earlier_sha256"], "The quoted-from text changed")
    source = earlier.split("\n")
    lines = quoted.split("\n")
    for index, entry in record["quoted"].items():
        line = source[entry["line"] - 1]
        require(
            lines[int(index)] == QUOTE_MARK.format(line=entry["line"]) and _sha(line) == entry["sha256"],
            f"Quoted line {index} does not match its record",
        )
        lines[int(index)] = line
    text = "\n".join(lines)
    require(_sha(text) == record["sha256"], "Restored text differs from the original")
    return text


# Reference repair checks the library before falling back to a proxy frame.
REFERENCE_SOURCES = ("library", "proxy_frame")
FRAME_SELECTION_FIELDS = ("frame", "time", "reason", "visible", "occluded", "joint_state", "candidates")


def reference_sources(checks, *, library=None, used=()) -> dict:
    """The ordered reference-source record of one repair.

    `library(checks)` returns indexed images ({id, sha256, verdict, ...}); without a
    library the record says so and falls through to selecting a proxy frame. A library image
    must be a whole-image PASS, must not be one the still-REWORK video already used, and still
    needs a scoped review for the destination case.
    """
    record = {"schema": "worldharness-reference-sources-v1", "order": list(REFERENCE_SOURCES), "checks": sorted(checks)}
    if library is None:
        record["library"] = {"status": "UNAVAILABLE", "reason": "no reference library is configured", "candidates": []}
    else:
        used = set(used)
        candidates = [
            {**c, "scoped_review": "REQUIRED"}
            for c in library(sorted(checks))
            if c.get("verdict") == "PASS" and c.get("sha256") not in used
        ]
        record["library"] = {"status": "FOUND" if candidates else "NONE", "candidates": candidates}
    found = record["library"]["status"] == "FOUND"
    record["proxy_frame"] = {
        "status": "NOT_NEEDED" if found else "SELECT",
        "selection": None,
        "fields": list(FRAME_SELECTION_FIELDS),
    }
    record["chosen"] = "library" if found else "proxy_frame"
    return record


def frame_selection(*, frame: int, fps: int, reason: str, visible, occluded, joint_state: dict, candidates) -> dict:
    """One proxy-frame choice with every field the record needs."""
    candidates = sorted(set(candidates))
    require(isinstance(frame, int) and frame in candidates, "The selected frame must be one of the candidates")
    require(isinstance(reason, str) and reason.strip(), "A frame selection needs its reason")
    require(isinstance(visible, list) and visible, "A frame selection lists the visible parts")
    require(isinstance(occluded, list), "A frame selection lists the occluded parts (possibly none)")
    require(isinstance(joint_state, dict), "A frame selection records the open/closed state")
    return {
        "frame": frame,
        "time": frame / fps,
        "reason": reason,
        "visible": list(visible),
        "occluded": list(occluded),
        "joint_state": dict(joint_state),
        "candidates": candidates,
    }
