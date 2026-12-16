"""Retry exhausted cases in a bounded child run using the verified base MiniMax-H3.

The child uses first-round generation settings and retains the parent's review
policy and release gates. Reusing a proxy requires matching all frozen inputs
and artifacts. Rerendered proxies need a new release. A fallback cannot recurse.
"""
from __future__ import annotations

import math
import shutil
from copy import deepcopy
from pathlib import Path

from ...core import artifact, identifier, initial_state, now, read, require, seal, sha256_file, sealed, verify, write
from ...core import ledger, tasks
from ...core.paths import asset_path, rounds_root, runs_root
from ...core.provenance import git_manifest
from .images import original_h3_inputs
from . import live_videos

FALLBACK_SCHEMA = "worldharness-renderer-fallback-v1"
WEIGHTS_LOCK_SCHEMA = "worldharness-weights-lock-v1"
STRATEGY = "verified_unadapted_minimax_h3"
RENDERER_NAME = "original-h3"
BUDGET_KEYS = ("max_sends", "max_proposal_calls")
ENGINE_FIRST_ROUND_POLICY = "gt_full_caption"


def default_lock() -> Path:
    return asset_path("configs", "h3-lock.json")


def verify_original(model_dir, *, lock=None) -> dict:
    """Hash the configured H3 base checkpoint and compare it with the weights lock.

    `lock` defaults to the packaged H3 weights lock (the file `aw doctor --verify-weights` checks);
    tests pass a lock of a small stand-in file. Reads the whole checkpoint once (CPU, no GPU).
    """
    from ...providers.h3 import BASE_CHECKPOINT
    lock = Path(lock) if lock else default_lock()
    require(lock.is_file(), f"Weights lock not found: {lock}")
    data = read(lock)
    require(data.get("schema") == WEIGHTS_LOCK_SCHEMA, f"{lock}: not a {WEIGHTS_LOCK_SCHEMA} file")
    entry = next((e for e in data.get("model_dir", {}).get("files", []) if e["filename"] == BASE_CHECKPOINT), None)
    require(entry and entry.get("sha256"), f"{lock} does not pin {BASE_CHECKPOINT}")
    require(model_dir, "The original H3 needs the video provider's model_dir (the base checkpoint to verify)")
    path = Path(model_dir) / BASE_CHECKPOINT
    require(path.is_file(), f"H3 base checkpoint missing: {path}")
    size = path.stat().st_size
    require(entry.get("size_bytes") in (None, size),
            f"H3 base checkpoint is {size} bytes; the lock pins {entry.get('size_bytes')}")
    actual = sha256_file(path)
    require(actual == entry["sha256"], f"H3 base checkpoint SHA-256 {actual[:12]} differs from the lock "
                                       f"({entry['sha256'][:12]}): it is not the original MiniMax-H3")
    return {"file": BASE_CHECKPOINT, "path": str(path), "size_bytes": size, "sha256": actual,
            "lock": artifact(lock), "repo_id": data["model_dir"].get("repo_id"),
            "revision": data["model_dir"].get("revision"), "verified_at": now(),
            "method": "sha256 of the checkpoint bytes at child creation; renderer_identity re-checks each call"}


def _refuse_lora(renderer: dict, video: dict):
    require(renderer.get("kind", "h3") == "h3", f"The original renderer is MiniMax-H3, not {renderer.get('kind')}")
    require(not renderer.get("lora"), "The original-H3 renderer carries a LoRA; the fallback loads no LoRA")
    keys = sorted(k for k in video if "lora" in k.lower())
    require(not keys, f"The video provider config sets {keys}; the fallback loads no LoRA")
    argv = [str(a) for a in (video.get("extra_argv") or [])]
    require(not any("lora" in a.lower() for a in argv),
            "The video provider's extra_argv loads a LoRA; the fallback loads no LoRA")


def original_renderer(weights: dict, renderer=None) -> dict:
    """The frozen renderer spec of a child run: H3, no LoRA, the verified base checkpoint hash."""
    spec = {"kind": "h3", "lora": None, **deepcopy(renderer or {})}
    _refuse_lora(spec, {})
    spec.update(name=RENDERER_NAME, lora=None, base_sha256=weights["sha256"], base_checkpoint=weights["file"])
    return spec


def children(parent_id, *, roots=()) -> list:
    """Fallback child runs of `parent_id` (read from each run's sealed run.json)."""
    found, seen = [], set()
    for base in [runs_root(), *[Path(r) for r in roots]]:
        base = base.resolve() if base.exists() else base
        if base in seen or not base.is_dir():
            continue
        seen.add(base)
        for path in sorted(base.glob("*/run.json")):
            config = read(path)
            record = config.get("fallback") or {}
            if (record.get("parent") or {}).get("run") == parent_id:
                found.append({"run": config["id"], "root": str(path.parent), "cases": sorted(record["cases"])})
    return found


def _round_holding(run_id):
    """The round whose state lists `run_id` among its runs, or None (a run made outside a round)."""
    base = rounds_root()
    for path in (sorted(base.glob("*/state.json")) if base.is_dir() else ()):
        if run_id in (read(path).get("runs") or {}).values() and (path.parent / "round.json").is_file():
            return path.parent
    return None


def _engine_default(reason, chain=None) -> dict:
    found = {"source": "engine_default", "input_policy": ENGINE_FIRST_ROUND_POLICY, "reference_policy": None,
             "reason": reason}
    return {**found, "chain": chain} if chain else found


def first_round(parent) -> dict:
    """Resolve input and reference policies from the first round of the parent's split.

    Prefer that round's run over its configuration. If the chain is incomplete,
    record why the engine default was used.
    """
    binding = parent.config.get('round', {}).get('fallback_input_source')
    if binding:
        seen = set()
        while True:
            path = verify(binding)
            require(str(path.resolve()) not in seen, 'Fallback input source contains a cycle')
            seen.add(str(path.resolve()))
            frozen = sealed(read(path))
            upstream = frozen.get('round', {}).get('fallback_input_source')
            if not upstream:
                break
            binding = upstream
        return {'source': 'bound_first_round_run', 'run': frozen['id'], 'binding': binding,
                'input_policy': frozen['input_policy'], 'reference_policy': frozen.get('reference_policy')}
    found = _round_holding(parent.config["id"])
    if found is None:
        return _engine_default(f"{parent.config['id']} is not a run of any round: the engine's first-round default")
    chain, root = [found.name], found
    while True:
        previous = (read(root / "round.json").get("previous_round") or {}).get("id")
        if not previous:
            break
        require(previous not in chain, f"Round chain {chain} loops at {previous}")
        if not (rounds_root() / previous / "round.json").is_file():
            return _engine_default(f"round {previous} of the chain is missing: the engine's first-round default",
                                   chain)
        chain.append(previous)
        root = rounds_root() / previous
    runs = read(root / "state.json").get("runs") or {}
    run_id = runs.get(parent.config.get("split")) or next(iter(sorted(runs.values())), None)
    if run_id and (runs_root() / run_id / "run.json").is_file():
        frozen = read(runs_root() / run_id / "run.json")
        return {"source": "first_round_run", "round": root.name, "chain": chain, "run": run_id,
                "run_sha256": frozen.get("sha256"), "input_policy": frozen["input_policy"],
                "reference_policy": frozen.get("reference_policy")}
    config = read(root / "round.json")
    return {"source": "first_round_config", "round": root.name, "chain": chain, "round_sha256": config.get("sha256"),
            "input_policy": config.get("input_policy", ENGINE_FIRST_ROUND_POLICY),
            "reference_policy": config.get("reference_policy")}


def _exhaustion(parent, state, case_id) -> dict:
    """Which recorded limit the scene renderer used up for this case, citing the parent's records."""
    row = state["cases"][case_id]
    videos = live_videos(row)
    require(videos, f"{case_id} has no VIDEO attempt in {parent.config['id']}")
    last = videos[-1]
    token = last.get("review")
    review = state["reviews"].get(token or "", {})
    require(last["status"] == "REWORK" and token and review.get("status") == "SUBMITTED"
            and review.get("verdict") == "REWORK",
            f"{case_id}: the latest VIDEO {last['id']} has no submitted independent REWORK ({last['status']})")
    result_path = parent.root / "reviews" / token / "result.json"
    require(read(result_path).get("verdict") == "REWORK", f"{case_id}: review {token} does not record REWORK")
    budgets = parent.config["budgets"]
    from . import is_capped
    if is_capped(row):
        require(len(videos) >= budgets["max_rounds"], f"{case_id} is capped below its round limit")
        basis = {"kind": "case_rounds", "rounds": len(videos), "max_rounds": budgets["max_rounds"]}
    else:
        used = ledger.budget_used(state)
        limit = parent.send_limit(state=state, case_id=case_id)
        require(used >= limit, f"{case_id}: {used} of {limit} sends used")
        basis = {"kind": "max_sends", "sends_used": used, "max_sends": limit,
                 "rounds": len(videos), "max_rounds": budgets["max_rounds"]}
    basis["video_attempts"] = [{k: a.get(k) for k in ("id", "call_id", "round", "strategy", "status", "review",
                                                       "request", "output")} for a in videos]
    basis["last_review"] = {"token": token, "verdict": "REWORK", "attempt": last["id"],
                            "result": artifact(result_path, parent.root),
                            "failing_checks": review.get("failing_checks")}
    return basis


def _inherited_gate(parent, state, gate):
    """A parent gate record, by reference (the child shows the same decision, it does not re-decide)."""
    source = "preview" if gate == "proxy" and parent.config.get("release") == "round_preview" else gate
    record = state["gates"].get(source, {})
    return {"decision": record["decision"],
            "source": f"run:{parent.config['id']}:{source}", "record": record.get("record"),
            "record_sha256": record.get("record_sha256") or (record.get("record") or {}).get("sha256")}


def _copy_tree(source: Path, target: Path, bindings: dict, root_from: Path, root_to: Path, what: str):
    """Reproduce a frozen input directory and check every recorded binding byte for byte."""
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    for name, binding in bindings.items():
        copied = artifact(root_to / binding["path"], root_to)
        require(copied["sha256"] == binding["sha256"], f"{what} {name} differs after the copy")


def _check_bindings(parent, bindings: dict, what: str, hint=""):
    for name, binding in bindings.items():
        path = parent.root / binding["path"]
        require(path.is_file() and sha256_file(path) == binding["sha256"],
                f"{what}: the parent's {name} ({binding['path']}) no longer matches its recorded hash{hint}")


def _proxy_files(parent, row, case_id, child_root: Path) -> tuple:
    """Copy a case's proxy files (checked beforehand by `_check_bindings`) into the child."""
    bindings = row["bindings"]
    copied = {}
    for name, binding in bindings.items():
        target = child_root / binding["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parent.root / binding["path"], target)
        copied[name] = artifact(target, child_root)
        require(copied[name]["sha256"] == binding["sha256"], f"{case_id}: {name} differs after the copy")
    extra = {}
    folder = parent.root / "cases" / case_id
    bound = {Path(b["path"]).as_posix() for b in bindings.values()}
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(parent.root).as_posix()
        if path.is_file() and rel not in bound:
            target = child_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            extra[rel] = sha256_file(target)
    return copied, extra


def _budgets(parent, n, overrides, max_rounds):
    """Per-case allowances of the parent, scaled to the child's case count and round cap."""
    pb = parent.config["budgets"]
    total = len(parent.store.snapshot()["cases"])
    scale = n * max_rounds / (total * pb["max_rounds"])
    budgets = {"max_rounds": max_rounds,
               **{k: max(n * max_rounds, math.ceil(pb[k] * scale)) for k in BUDGET_KEYS}}
    overrides = dict(overrides or {})
    overrides.pop("max_review_calls", None)  # Legacy input; reviews have per-operation limits.
    unknown = set(overrides) - set(BUDGET_KEYS) - {"max_rounds"}
    require(not unknown, f"Unknown budget fields: {sorted(unknown)}")
    require(overrides.get("max_rounds", max_rounds) <= max_rounds,
            f"The original H3 gets at most {max_rounds} rounds per case")
    for key, value in overrides.items():
        require(type(value) is int and value >= 1, f"Budget {key} must be a positive integer")
    return {**budgets, **overrides}


def create(parent, case_ids, *, run_id=None, actor, reason, evidence="", providers=None, model_dir=None, lock=None,
           renderer=None, budgets=None, rerender_proxies=False):
    """Create the original-H3 child run of `parent` for `case_ids`. Returns the child's root.

    `providers`: the child's provider config (default: the parent's, with its bindings); its
    `video.model_dir` (or `model_dir`) is where the base checkpoint is verified against `lock`.
    """
    from . import RUN_SCHEMA
    require(actor and reason, "A renderer fallback needs the actor and the reason")
    cases = list(dict.fromkeys(case_ids or []))
    require(cases, "Name the cases to retry with the original H3 (--cases)")
    config = parent.config
    require(not config.get("fallback"), f"{config['id']} is itself an original-H3 fallback run; a child run "
                                        "cannot fall back again (its budget is not reset)")
    strategy = (config.get("policy") or {}).get("renderer_strategy") or {}
    require(strategy.get("fallback") == STRATEGY,
            f"{config['id']}'s frozen review policy does not authorize the original-H3 fallback")
    max_rounds = int(strategy.get("fallback_max_repairs", 3))
    require(config["renderer"].get("lora"),
            f"{config['id']} already renders with the unadapted H3 ({config['renderer']['name']}); nothing to fall back to")
    run_id = identifier(run_id or f"{config['id']}-h3")
    root = parent.root.parent / run_id
    require(not root.exists() and not (runs_root() / run_id).exists(), f"Run exists: {run_id}")
    state = parent.store.snapshot()
    unknown = sorted(set(cases) - set(state["cases"]))
    require(not unknown, f"{config['id']} has no cases {unknown}")
    already = {c: child["run"] for child in children(config["id"], roots=[parent.root.parent])
               for c in child["cases"]}
    taken = sorted(c for c in cases if c in already)
    require(not taken, f"Cases {taken} already fell back to the original H3 ({sorted({already[c] for c in taken})})")
    require(parent.released("proxy"), f"{config['id']}'s proxies are not released")
    pilot_released = parent.released("pilot")
    bulk = sorted(c for c in cases if not state["cases"][c]["pilot"])
    require(pilot_released or not bulk,
            f"{config['id']}'s pilot gate is not approved: bulk cases {bulk} still need it before any fallback")
    open_calls = [c for c, v in state["calls"].items() if v.get("case_id") in cases and v["status"] in
                  ledger.OPEN + ("UNCERTAIN",)]
    require(not open_calls, f"Calls {open_calls} of these cases are not settled; reconcile them first")

    rows, rules = {}, {}
    for case_id in cases:
        rule = original_h3_inputs(parent, case_id)          # refuses reference stops and unexhausted cases
        rows[case_id] = {"exhaustion": _exhaustion(parent, state, case_id), "parent_status":
                         state["cases"][case_id]["status"], "references": rule["references"], "order": rule["order"],
                         "subject_admission": rule["subject_admission"], "prompt": rule["prompt"],
                         "input_reviews": state["cases"][case_id].get("input_reviews", [])}
        rules[case_id] = (rule["round_config"], rule["input_policy_basis"])
    first, input_basis = next(iter(rules.values()))
    require(all(r == (first, input_basis) for r in rules.values()), "The cases' input rules differ")
    first, admission = deepcopy(first), {c: r["subject_admission"]["status"] for c, r in rows.items()}
    carried = sorted(c for c, s in admission.items() if s == "PASSED_IN_PARENT")
    if carried:
        # Cases that still need subject admission require a separate child policy.
        needed = sorted(c for c, s in admission.items() if s == "REQUIRED_IN_CHILD")
        require(not needed, f"Cases {carried} carry the parent's PASS subject image, cases {needed} still need the "
                            "subject admission: fall them back in separate child runs")
        first["reference_policy"]["subject_reference_before_video"] = False

    providers = deepcopy(providers or parent.provider_config())
    video = providers.get("video", {})
    require(config["mode"] == "fixture" or video.get("kind") == "h3",
            f"A production fallback renders with MiniMax-H3, not {video.get('kind')}")
    _refuse_lora(renderer or {}, video)
    weights = verify_original(model_dir or video.get("model_dir"), lock=lock)
    spec = original_renderer(weights, renderer)
    execution = git_manifest()
    # Every binding is checked before anything is written: a refusal leaves no partial child run.
    _check_bindings(parent, config["scene"]["files"], "Frozen scene")
    _check_bindings(parent, config.get("prompt_templates") or {}, "Frozen templates")
    if not rerender_proxies:
        for case_id in cases:
            bindings = state["cases"][case_id].get("bindings") or {}
            require(bindings.get("proxy"), f"{case_id} has no rendered proxy in {config['id']}")
            _check_bindings(parent, bindings, case_id,
                            "; the proxy scope is not inherited (re-render with rerender_proxies=True)")

    root.mkdir(parents=True)
    _copy_tree(parent.root / "inputs" / "scene", root / "inputs" / "scene", config["scene"]["files"],
               parent.root, root, "Frozen scene file")
    if config.get("prompt_templates"):
        _copy_tree(parent.root / "inputs" / "prompts", root / "inputs" / "prompts", config["prompt_templates"],
                   parent.root, root, "Frozen template")
    pilot = [c for c in cases if state["cases"][c]["pilot"]]
    plan = {"cases": [parent.case(c) for c in cases], "pilot_cases": pilot,
            "fallback_of": {"run": config["id"], "cases": cases}}
    write(root / "inputs" / "plan.json", plan)
    child_state = initial_state()
    proxy_record = {"mode": "rerender" if rerender_proxies else "inherited", "settings_equal": True, "cases": {}}
    for case_id in cases:
        row = state["cases"][case_id]
        if rerender_proxies:
            write(root / "cases" / case_id / "case.json", parent.case(case_id))
            child_state["cases"][case_id] = {"status": "PLANNED", "attempts": [], "pilot": row["pilot"]}
            tasks.enqueue(child_state, f"proxy:{case_id}", "PROXY", payload={"case_id": case_id})
            continue
        bindings, extra = _proxy_files(parent, row, case_id, root)
        proxy_record["cases"][case_id] = {"bindings": row["bindings"], "unbound_files": extra}
        child_state["cases"][case_id] = {"status": "PROXY_READY", "attempts": [], "pilot": row["pilot"],
                                         "bindings": bindings,
                                         "inherited": {"run": config["id"], "case_id": case_id,
                                                       "proxy_sha256": row["bindings"]["proxy"]["sha256"],
                                                       "input_reviews": row.get("input_reviews", [])}}
    if not rerender_proxies:
        child_state["gates"]["proxy"] = _inherited_gate(parent, state, "proxy")
    if pilot_released:
        child_state["gates"]["pilot"] = _inherited_gate(parent, state, "pilot")

    record = {"schema": FALLBACK_SCHEMA, "rule": deepcopy(strategy), "max_rounds": max_rounds,
              "recursive_fallback": "REFUSED", "actor": actor, "reason": reason, "evidence": evidence,
              "at": now(), "execution": execution,
              "parent": {"run": config["id"], "root": str(parent.root), "run_sha256": config["sha256"],
                         "state_revision": state["revision"], "commit": (config.get("git") or {}).get("commit"),
                         "renderer": config["renderer"], "budgets": config["budgets"],
                         "sends_used": ledger.budget_used(state), "input_policy": config["input_policy"],
                         "pilot_released": pilot_released},
              # Generated as in the first round, reviewed by this round's standard.
              "input_policy_basis": {**input_basis, "rule": "generation inputs follow the first round; the review "
                                                            "policy, profile and frames stay the parent's",
                                     "subject_admission": {"cases": admission,
                                                           "carried_from_parent": carried}},
              "weights": weights, "proxy": proxy_record, "cases": rows}
    child = {k: deepcopy(v) for k, v in config.items() if k != "sha256"}
    from .images import load_policy as load_reference_policy
    child.update(schema=RUN_SCHEMA, id=run_id, created_at=now(), git=execution,
                 plan=artifact(root / "inputs" / "plan.json", root),
                 round={**{k: deepcopy(v) for k, v in (config.get("round") or {}).items()
                           if k not in ("renderers", "renderer_lora", "input_strategy")},
                        "renderer": RENDERER_NAME, **deepcopy(first)},
                 renderer=spec, input_policy=first["input_policy"],
                 reference_policy=load_reference_policy(first["reference_policy"]),
                 budgets=_budgets(parent, len(cases), budgets, max_rounds), pilot_cases=pilot,
                 release=None, preview_cases=[], providers=providers, fallback=record)
    child.pop("input_strategy", None)          # the first round's policy is run-wide: no adaptive strategy
    write(root / "run.json", seal(child))
    from ...core import Store
    Store.event(child_state, "RENDERER_FALLBACK", parent=config["id"], cases=cases, actor=actor)
    write(root / "state.json", child_state)
    return root


def first_references(run, case_id) -> list:
    """The parent's PASS references a child case's first VIDEO carries (sealed in run.json)."""
    return deepcopy(((run.config.get("fallback") or {}).get("cases", {}).get(case_id) or {}).get("references", []))
