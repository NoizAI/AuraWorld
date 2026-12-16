"""Create production runs and freeze their inputs, policies and budgets.

Each run keeps its sealed configuration in run.json and its mutable ledger in
state.json. Calls count against the budget from the moment of send intent.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ... import scene as scenes
from ...core import artifact, identifier, initial_state, now, read, require, resolve_path_root, seal, tasks, write
from ...core import templates as prompt_templates
from ...core.paths import data_root, runs_root
from ...core.provenance import git_manifest
from ...core.results import LEGACY_RESULTS as LEGACY_RESULTS
from ...core.results import RESULTS as RESULTS
from ...core.results import is_capped as is_capped
from ...core.results import is_final as is_final
from ...core.results import result_of as result_of
from ...core.results import waiting_for as waiting_for
from ...review.policy import compose
from .attempts import AGENT_TEMPLATES as AGENT_TEMPLATES
from .attempts import DEFAULT_PROXY_REPAIR_ROUNDS as DEFAULT_PROXY_REPAIR_ROUNDS
from .attempts import DEFAULT_VIDEO_ATTEMPTS as DEFAULT_VIDEO_ATTEMPTS
from .attempts import ENCODER_PRODUCTS as ENCODER_PRODUCTS
from .attempts import INPUT_POLICIES as INPUT_POLICIES
from .attempts import REVIEW_FAILED_STATES as REVIEW_FAILED_STATES
from .attempts import RUN_SCHEMA as RUN_SCHEMA
from .attempts import SUPERSEDED as SUPERSEDED
from .attempts import TRANSPORT_FIELDS as TRANSPORT_FIELDS
from .attempts import fail_case as fail_case
from .attempts import live_videos as live_videos
from .attempts import note_send_failure as note_send_failure
from .attempts import send_retryable as send_retryable
from .attempts import settlement_evidence as settlement_evidence
from .run import Run as Run


def _renderer(scene, round_config):
    name = round_config.get("renderer", "base")
    spec = deepcopy(round_config.get("renderers", {}).get(name) or scene.spec.get("renderers", {}).get(name))
    require(spec is not None, f"Unknown renderer {name!r}")
    spec["name"] = name
    if spec.get("lora") and round_config.get("renderer_lora"):
        spec["lora"] = {**spec["lora"], **round_config["renderer_lora"]}
    lora = spec.get("lora")
    if lora and lora.get("path_root"):
        # Resolve the machine-specific adapter path once and freeze it with the run.
        spec["lora"] = {**lora, "path": str(resolve_path_root(lora["path_root"], lora["path"]))}
    return spec


def _refuse_promoted_build(scene):
    """Once a world is promoted, runs freeze from output/scenes/<id>/, not from its build directory."""
    worlds = (data_root() / "worlds").resolve()
    if not scene.root.resolve().is_relative_to(worlds):
        return
    build = scene.root.resolve().relative_to(worlds).parts[0]
    state = worlds / build / "state.json"
    promoted = read(state).get("promoted") if state.is_file() else None
    require(
        not promoted,
        f"World {build} was promoted to {promoted and promoted['path']}; "
        f"freeze the run from scenes/ (scene id {promoted and promoted['scene_id']!r})",
    )


def create(
    run_id: str,
    *,
    scene_id: str,
    plan: dict,
    profile: str,
    round_config: dict,
    mode="production",
    providers: dict | None = None,
    root: Path | None = None,
    video_handoff=None,
):
    """Create and seal a run. `plan` = {"cases": [case, ...], "pilot_cases": [...]}."""
    identifier(run_id)
    from .imported import freeze_video_scene, shared_scene

    scene = shared_scene(video_handoff) if video_handoff else scenes.load(scene_id)
    _refuse_promoted_build(scene)
    root = Path(root).resolve() if root is not None else runs_root() / run_id
    require(not root.exists(), f"Run exists: {root}")
    cases = plan["cases"]
    require(cases and len({c["case_id"] for c in cases}) == len(cases), "Plan needs distinct case ids")
    pilot = plan.get("pilot_cases") or [c["case_id"] for c in cases[: min(10, len(cases))]]
    require(set(pilot) <= {c["case_id"] for c in cases}, "Pilot cases must be in the plan")
    release = round_config.get("release")
    require(release in (None, "round_preview"), f"Unknown release mode {release!r}")
    require(
        mode == "fixture" or 5 <= len(pilot) <= 10 or len(pilot) == len(cases),
        "Production needs a 5-10 case pilot (or a pilot equal to the whole small run)",
    )
    input_policy = round_config.get("input_policy", "gt_full_caption")
    require(input_policy in INPUT_POLICIES, f"Unknown input policy {input_policy}")
    root.mkdir(parents=True)
    from ...prompting import load_budget

    prompt_budget = load_budget(round_config.get("prompt_budget"))
    from .images import load_policy as load_reference_policy

    reference_policy = load_reference_policy(round_config.get("reference_policy"))
    require(
        not reference_policy.get("first_video_gt_only"),
        "first_video_gt_only is a legacy frozen-run policy; new runs must retain subject references",
    )
    video_attempts = round_config.get("budgets", {}).get("max_rounds", DEFAULT_VIDEO_ATTEMPTS)
    planned = max(len(cases), round_config.get("train_target", 0))
    default_calls = planned * video_attempts * (1 + reference_policy["max_image_attempts_per_round"])
    require(
        input_policy == "adaptive" or "input_strategy" not in round_config,
        "input_strategy belongs to the adaptive input policy",
    )
    if input_policy == "adaptive":
        from ...prompting import load_input_strategy

        input_strategy = load_input_strategy(scene, round_config.get("input_strategy"))
    frozen_scene = freeze_video_scene(scene, root, video_handoff) if video_handoff else scenes.freeze(scene, root)
    from ...prompting import IMAGE_REFERENCE_TEMPLATES, VIDEO_REFERENCE_TEMPLATES
    from ...prompting import TEMPLATES as GENERATION_TEMPLATES

    frozen_prompts = prompt_templates.freeze(
        GENERATION_TEMPLATES + IMAGE_REFERENCE_TEMPLATES + VIDEO_REFERENCE_TEMPLATES + AGENT_TEMPLATES, root
    )
    write(root / "inputs" / "plan.json", plan)
    # Select the review structure before composing its checks and error types.
    review_version = round_config.get("review_structure_version")
    if review_version is not None:
        from ...review.policy import VERSIONS

        require(review_version in VERSIONS, f"Unknown review structure version {review_version!r}")
    policy = compose(scene.review, profile, version=review_version)
    if "dataset_round" in round_config:
        require(
            type(round_config["dataset_round"]) is int and round_config["dataset_round"] > 0,
            "Dataset round must be a positive integer",
        )
        policy["dataset_round"] = round_config["dataset_round"]
    if scene.construction:
        policy["construction_scope"] = (
            "GT-visible anchors and empty areas stay unchanged. Only explicitly allowlisted "
            "off-GT context may vary between cases. Read case.environment. Match its actual "
            "proxy choice and keep that inventory/geometry constant within the clip. " + scene.construction["review"]
        )
    proxy = deepcopy(video_handoff["proxy_settings"] if video_handoff else scene.proxy)
    config = {
        "schema": RUN_SCHEMA,
        "id": run_id,
        "mode": mode,
        "created_at": now(),
        "git": git_manifest(),
        "scene": frozen_scene,
        "prompt_templates": frozen_prompts,
        "plan": artifact(root / "inputs" / "plan.json", root),
        "profile": profile,
        "policy": policy,
        "proxy": proxy,
        "round": {k: v for k, v in round_config.items() if k not in ("budgets",)},
        "renderer": _renderer(scene, round_config),
        "input_policy": input_policy,
        "video_input_contract": "worldharness-video-inputs-v1",
        "prompt_budget": prompt_budget,
        "reference_policy": reference_policy,
        "budgets": {
            "max_sends": round_config.get("budgets", {}).get("max_sends", default_calls),
            "max_rounds": video_attempts,
            "max_proposal_calls": round_config.get("budgets", {}).get("max_proposal_calls", planned * 3),
            "review_retry_budget": round_config.get("budgets", {}).get("review_retry_budget", 1),
            "max_proxy_repair_rounds": round_config.get("budgets", {}).get(
                "max_proxy_repair_rounds", DEFAULT_PROXY_REPAIR_ROUNDS
            ),
        },
        "pilot_cases": pilot,
        "seed": round_config.get("seed", 42),
        "split": plan.get("split") or round_config.get("split"),
        "release": release,
        "preview_cases": plan.get("preview_cases", []),
        "agents": round_config.get("agents") or {},
        "providers": providers or {"video": {"kind": "fixture"}, "image": {"kind": "fixture"}},
    }
    if input_policy == "adaptive":
        config["input_strategy"] = input_strategy
    require(
        mode == "fixture" or config["providers"]["video"]["kind"] != "fixture",
        "Fixture providers cannot produce training data",
    )
    write(root / "run.json", seal(config))
    state = initial_state()
    for case in cases:
        state["cases"][case["case_id"]] = {"status": "PLANNED", "attempts": [], "pilot": case["case_id"] in pilot}
        tasks.enqueue(state, f"proxy:{case['case_id']}", "PROXY", payload={"case_id": case["case_id"]})
    write(root / "state.json", state)
    (root / "cases").mkdir()
    for case in cases:
        write(root / "cases" / case["case_id"] / "case.json", case)
    return root


def run_exists(run_id: str) -> bool:
    """Use run.json as the run marker. A directory alone can survive an interrupted creation."""
    return (runs_root() / str(run_id) / "run.json").is_file()
