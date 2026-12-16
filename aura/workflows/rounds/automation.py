"""Frozen round options and bounded transitions to diagnostic A/B production."""

from pathlib import Path

from ...core import artifact, digest, read, require, sealed, verify
from ...core.paths import rounds_root


def proxy_agents(agents):
    """Use identical role defaults in standalone batches and automated rounds."""
    builder = agents.get("builder") or agents.get("planner")
    require(builder, "Proxy production needs a planner or builder profile")
    roles = {role: agents.get(role, {**builder, "effort": "medium"}) for role in ("planner", "subject_builder")}
    roles["scene_builder"] = agents.get("scene_builder", builder)
    if "proxy_builder" in agents:
        roles["proxy_builder"] = agents["proxy_builder"]
    return roles


def builder_settings(config, slots=None):
    devices = slots or config.get("resources", {}).get("video_gpus", [])
    count = len(devices.split(",")) if isinstance(devices, str) else len(devices)
    settings = dict(config["proxy_production"].get("proxy_builder", {}))
    if settings.get("workers", "auto") == "auto":
        from ..proxy.proxy_builder import configuration

        settings["workers"] = min(8, 2 * count) if count else configuration()["workers"]
    return settings


def configure(config):
    from ...training.experiment import validate_evaluation_devices
    from ..proxy.plan import ratios
    from ..proxy.proxy_builder import configuration as builder_config

    validate_evaluation_devices(config.get("evaluation", {}))
    validate_evaluation_devices(config.get("training", {}).get("evaluation", {}))
    design = config["design"]
    require(
        set(design) <= {"train", "test", "preview", "batch_size", "ratios", "seed"},
        "Round design supports train, test, preview, batch_size, ratios and seed",
    )
    for key, default in (("train", 200), ("batch_size", 32), ("preview", 5)):
        value = design.setdefault(key, default)
        require(type(value) is int and value > 0, f"Positive design.{key} required")
    require(design["batch_size"] <= 2000 and design["preview"] <= 10, "Invalid batch or preview size")
    test = design.setdefault("test", 0 if config.get("testset") else 20)
    require(
        type(test) is int and 0 <= test <= 2000 and (test or config.get("testset")),
        "Provide test proxies or a frozen testset",
    )
    delivery = config.setdefault("delivery", {})
    cap = delivery.setdefault("max_batches", 10)
    require(
        set(delivery) == {"max_batches"} and type(cap) is int and cap >= 0,
        "delivery.max_batches must be a nonnegative integer",
    )
    proxy = config.setdefault("proxy_production", {})
    require(set(proxy) <= {"environment", "max_target_batches", "proxy_builder"}, "Unknown proxy production option")
    ratios(proxy.setdefault("environment", "outdoor"), design.get("ratios"))
    limit = proxy.setdefault("max_target_batches", 3)
    require(type(limit) is int and limit > 0, "Positive proxy batch limit required")
    resources = config.get("resources", {})
    devices = {"video_gpus", "diagnostic_gpus", "training_gpus", "evaluation_gpus"}
    require(set(resources) <= devices | {"proxy_workers", "production_workers"}, "Unknown round resource")
    for name in devices & resources.keys():
        ids = resources[name]
        require(
            isinstance(ids, list) and all(type(g) is int and g >= 0 for g in ids) and len(set(ids)) == len(ids),
            f"{name} requires distinct nonnegative GPU indices",
        )
    pools = resources.get("production_workers", {})
    require(
        isinstance(pools, dict)
        and set(pools)
        <= {"review_workers", "proposal_workers", "cpu_workers", "image_workers", "image_review_workers"},
        "Unknown production worker pool",
    )
    require(
        all(type(n) is int and n > 0 for n in [resources.get("proxy_workers", 1), *pools.values()]),
        "Worker counts must be positive integers",
    )
    require(
        not set(resources.get("training_gpus", [])) & set(resources.get("evaluation_gpus", [])),
        "Concurrent training and evaluation require separate GPUs",
    )
    builder = builder_config(builder_settings(config))
    require(builder["mode"] == "adaptive", "Hybrid rounds require adaptive proxy construction")
    if "automation" in config:
        policy = config["automation"]
        require(not set(policy) - {"preview", "pilot", "select", "max_rounds"}, "Unknown automation option")
        for gate in ("preview", "pilot", "select"):
            require(policy.setdefault(gate, "auto") in ("manual", "auto"), f"Invalid automation.{gate}")
        limit = policy.setdefault("max_rounds", 1)
        require(type(limit) is int and limit > 0, "Positive automation.max_rounds required")
        if limit > 1:
            from .continuation import production_settings
            from .testsets import configuration

            require(builder["workers"] >= 2, "Allocate at least one builder worker to each A/B route")
            settings = config.setdefault("continuation", {})
            require(
                not set(settings) - {"augmentation", "complex_count", "test_policy", "production"},
                "Unknown continuation setting",
            )
            settings["augmentation"], settings["complex_count"], settings["production"] = production_settings(settings)
            settings["test_policy"] = configuration(settings.get("test_policy", {}))


def _spec(first, parent, providers, agents, number):
    config = first.config
    options = config["continuation"]
    resources = dict(config.get("resources", {}))
    resources.setdefault("evaluation_gpus", [])
    proxy = {
        **config["proxy_production"],
        "scene": first.scene_ref(),
        "agents": proxy_agents(agents),
        "proxy_builder": builder_settings(config),
    }
    spec = {
        **options,
        "share_diagnostic_devices": not resources.get("diagnostic_gpus"),
        "parent_experiment": str(parent),
        "mode": config.get("mode", "production"),
        "authorization": f"Round {number} enabled by {config['id']} automation ({config['sha256']})",
        "providers": providers,
        "agents": agents,
        "resources": resources,
        "proxy_production": proxy,
    }
    if number == 2:
        binding = first.state()["gates"]["select"]["record"]
        spec["selection_record"] = artifact(verify(binding, first.root))
    else:
        from .continuation import Continuation

        previous = Continuation(f"{config['id']}-r{number - 1:02d}")
        binding = previous.store.snapshot()["gates"]["select"]["record"]
        spec["selection_record"] = artifact(verify(binding, previous.root))
    return spec


def follow(first, providers, agents):
    """Resume from the same round ID, even after the supervisor was interrupted."""
    from .continuation import Continuation, create, serve

    config = first.config
    outputs = first.state()["outputs"]
    if not sealed(read(outputs["feedback"]))["renderer_lora"]:
        return first._wait("Base model selected. Continuation requires a trained adapter.")
    parent = Path(outputs["experiment"])
    for number in range(2, config["automation"]["max_rounds"] + 1):
        name = f"{config['id']}-r{number:02d}"
        path = rounds_root() / name
        spec = _spec(first, parent, providers, agents, number)
        if not (path / "continuation.json").is_file() or not (path / "proxy-production/config.json").is_file():
            create(name, spec)
        current = Continuation(path)
        require(current.config["spec_digest"] == digest(spec), "Continuation inputs changed")
        first._set("DONE", continuation=name)
        if current.store.snapshot()["stage"] != "DONE":
            live = config.get("mode") != "fixture"
            if live and not current.video_resources().get("video_gpus"):
                return first._wait(f"Assign video GPUs with aw round authorize-video {name}")
            if live and not current.training_resources().get("training_gpus"):
                return first._wait(f"Assign training GPUs with aw round authorize {name}")
            serve(path)
        state = current.store.snapshot()
        if state["stage"] != "DONE":
            return first._wait(f"Inspect aw round status {name}")
        parent = verify(state["experiment"]).parent
        gate = state["gates"].get("select", {})
        if gate.get("decision") == "REJECT":
            return first._block(f"Model selection rejected in {name}")
        if gate.get("decision") != "APPROVE":
            if not gate.get("presentation"):
                select_checkpoint(current)
            if config["automation"]["select"] == "manual":
                return first._wait(f"Review the ranking with aw round present {name} --gate select")
            select_checkpoint(current, decision="APPROVE", actor="automation",
                              evidence=f"automation.select=auto in round {config['id']} ({config['sha256']})")

    return first.status()


def select_checkpoint(current, *, decision=None, actor=None, evidence=None, selection=None):
    """Bind a continuation choice to the completed experiment ranking."""
    from ..video.gates import record_decision, record_presentation
    from . import selection_rows

    state = current.store.snapshot()
    require(state["stage"] == "DONE", "Finish training and evaluation first")
    ranking = sealed(read(verify(state["ranking"])))
    require(not state["gates"].get("select", {}).get("record"), "Selection already recorded")
    rows = selection_rows(ranking)
    if decision is None:
        return record_presentation(current, "select", rows, title=f"Checkpoint selection · {current.config['id']}")
    if decision == "APPROVE":
        selection = ranking["best"] if selection is None else int(selection)
        selected = next((e for e in ranking["epochs"] if e["epoch"] == selection and e["complete"]), None)
        require(selected, "Select a fully evaluated checkpoint")
        if selected.get("checkpoint"):
            verify({"path": selected["checkpoint"], "sha256": selected["checkpoint_sha256"]})
    record = record_decision(
        current, "select", rows, decision=decision, actor=actor, evidence=evidence, selection=selection
    )
    current.publish_selection()
    return record


def weakness_from_ranking(ranking, epoch=None):
    """Dimension score deficits of the selected epoch, in the rubric's own units."""
    epoch = ranking["best"] if epoch is None else epoch
    row = next((e for e in ranking["epochs"] if e["epoch"] == epoch), None)
    require(row is not None, f"Epoch {epoch} was not evaluated")
    require(
        isinstance(row.get("dimensions"), dict) and row["dimensions"],
        f"Epoch {epoch} has no rubric dimensions; only a scored evaluation can name a weakness",
    )
    rates = {name: 1 - value["score"] / 100 for name, value in row["dimensions"].items()}
    return {"source": f"evaluation epoch {epoch}", "cases": row["cases"], "rates": rates}


def weakness_from_runs(runs):
    """Failing-check rates over the production reviews of the given runs (first attempt of each case)."""
    counts, cases = {}, 0
    for run in runs:
        state = run.store.snapshot()
        for row in state["cases"].values():
            first = next((a for a in row["attempts"] if a.get("review")), None)
            if not first:
                continue
            cases += 1
            result = run.root / "reviews" / first["review"] / "result.json"
            if result.exists():
                for check, verdict in read(result)["checks"].items():
                    if verdict == "REWORK":
                        counts[check] = counts.get(check, 0) + 1
    return {
        "source": "production first-attempt reviews",
        "cases": cases,
        "rates": {k: v / cases for k, v in sorted(counts.items())} if cases else {},
    }


def merge_weaknesses(*weaknesses, weights=None):
    """Keep the largest weighted deficit per check to avoid double counting."""
    weights = weights or [1.0] * len(weaknesses)
    rates = {}
    for w, weight in zip(weaknesses, weights):
        for check, rate in w["rates"].items():
            rates[check] = max(rates.get(check, 0.0), rate * weight)
    return {"source": " + ".join(w["source"] for w in weaknesses), "rates": rates}
