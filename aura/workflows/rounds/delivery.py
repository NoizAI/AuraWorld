"""First-round hybrid batches, verified handoffs and bounded replenishment."""
from concurrent.futures import ThreadPoolExecutor

from ...core import artifact, ledger, read, require, seal, sealed, verify, write_new
from ..video.imported import adopt
from ..proxy import Batch, batches_root, create
from ..handoff import capture
from .automation import builder_settings, proxy_agents
from .produce import proxy_workers


def progress(run, state, target):
    passed = sum(row["status"] == "PASS" for row in state["cases"].values())
    return {"target": target, "accepted": passed, "missing": max(0, target - passed),
            "batches": len(state.get("supplements", [])),
            "remaining_sends": run.send_limit(state=state) - ledger.budget_used(state)}


class BatchBlocked(Exception):
    """A batch must be resumed or inspected before its round can continue."""


def prepare(current, key, count, previous, *, agents, providers, slots):
    """Fill a fixed group. Only validated READY clips can reach the video controller."""
    cfg = current.config
    spec = cfg["design"]
    split = "test" if key == "test" else "train"
    folder = current.root / "proxy-production" / key
    path = folder / "group.json"
    request = {"round": cfg["sha256"], "key": key, "count": count, "previous": [p["sha256"] for p in previous]}
    if path.exists():
        saved = sealed(read(path))
        require(saved["request"] == request, "Proxy group inputs changed")
        return saved
    excluded = [verify(b).parent for group in previous for b in group["batches"]]
    seen = {item["proxy"] for group in previous for item in group["items"]}
    holdouts = list(cfg["dataset"].get("holdouts", []))
    if cfg.get("testset"):
        holdouts.append(cfg["testset"])
    from ...scene.testsets import discover
    for manifest in [*holdouts, *discover(current.state()["scene"])]:
        seen.update(row["proxy"]["sha256"] for row in sealed(read(manifest))["cases"])
    evidence = f"Hybrid {key} production for round {cfg['id']} ({cfg['sha256']})"
    resources = cfg.get("resources", {})
    workers = proxy_workers(slots, resources)
    batches, items, duplicates = [], [], []
    for attempt in range(cfg["proxy_production"]["max_target_batches"]):
        name = f"{cfg['id']}-{key}-{attempt + 1}"
        root = batches_root() / name
        missing = count - len(items)
        if not (root / "batch.json").exists():
            create(name, scene=current.scene_ref(), count=missing, split=split, testset_owner="round",
                   case_prefix=f"p{cfg['sha256'][:8]}-{key}-{attempt + 1}-",
                   seed=spec.get("seed", 42) + len(excluded), ratios=spec.get("ratios"),
                   environment=cfg["proxy_production"]["environment"], planning_mode="hybrid",
                   proxy_builder=builder_settings(cfg, slots), render_workers=workers,
                   compile_workers="auto", subject_workers=min(4, workers), execution_mode="pipeline",
                   honor_scene_required=key == "pilot" and not attempt,
                   motion_exclusion=True, holdouts=holdouts, exclude_batches=excluded,
                   authorization={"actor": "round", "evidence": evidence})
        batch = Batch(root)
        require(batch.config["authorization"]["evidence"] == evidence and batch.config["count"] == missing,
                "Batch belongs to a different round or request")
        if key == "pilot" and not attempt:
            require(cfg["profile"] in batch.scene.review["profiles"], "Unknown review profile for this scene")
        status = batch.advance(agents=proxy_agents(agents), providers=providers)
        state = batch.store.snapshot()
        if status["stage"] != "DONE" or any(r["status"] in (*ledger.OPEN, "UNCERTAIN")
                                           for book in ledger.BOOKS for r in state[book].values()):
            raise BatchBlocked(f"{name}: {status['stage']} — {status['waiting'] or 'check batch status'}")
        batches.append(artifact(root / "batch.json"))
        excluded.append(root)
        for cid, row in sorted(state["cases"].items()):
            if row["status"] != "READY":
                continue
            manifest = capture(root, row, cid, folder / cid, actor="round", evidence=evidence, scope="round", batch=batch)
            sha = read(manifest)["products"]["proxy"]["sha256"]
            if sha in seen:
                duplicates.append(cid)
                continue
            seen.add(sha)
            items.append({"case_id": cid, "handoff": artifact(manifest), "proxy": sha})
        if len(items) == count:
            break
    if len(items) != count:
        raise BatchBlocked(f"{key}: only {len(items)}/{count} unique proxies passed within the batch limit")
    group = seal({"request": request, "batches": batches, "items": items, "duplicates": duplicates})
    write_new(path, group)
    return group


def initial_plan(current, **runtime):
    """Keep the initial video pilot small and freeze the test split before bulk production."""
    spec = current.config["design"]
    groups, cases, splits = [], [], {}
    for split, count in (("train", min(10, spec["train"])), ("test", spec["test"])):
        if not count:
            continue
        key = "pilot" if split == "train" else "test"
        group = prepare(current, key, count, groups, **runtime)
        groups.append(group)
        splits[split] = [item["case_id"] for item in group["items"]]
        for item in group["items"]:
            path = verify(item["handoff"])
            cases.append(read(verify(read(path)["products"]["case"], path.parent)))
    return seal({"scene_id": current.state()["scene"], "groups": groups, "cases": cases,
                 "splits": splits, "pilot_cases": {k: ids[:10] for k, ids in splits.items()},
                 "preview_cases": splits["train"][:spec.get("preview", 5)]})


def deliver(current, run, produce, **runtime):
    """Overlap one bounded proxy batch with video production of the previous group."""
    cfg = current.config
    target = cfg["design"]["train"]
    groups = list(current.plan()["groups"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            state = run.store.snapshot()
            if pending := state.get("pending_group"):
                # A restart may find a partially imported group. Finish it before counting pairs.
                group = sealed(read(verify(pending["binding"])))
                for item in group["items"]:
                    adopt(run, verify(item["handoff"]))
                with run.store.transaction() as state:
                    require(state.pop("pending_group") == pending, "Pending proxy group changed")
                    state.setdefault(pending["book"], []).append(pending["binding"])
                    run.store.event(state, "PROXY_BATCH_ADOPTED", group=pending["binding"])
                continue

            bulk = state.get("bulk_batches", [])
            supplements = state.get("supplements", [])
            previous = groups + [sealed(read(verify(b))) for b in [*bulk, *supplements]]
            left = target - len(state["cases"])
            future = None
            if left > 0:
                key = f"bulk-{len(bulk) + 1:03d}"
                size = min(left, cfg["design"]["batch_size"])
                future = pool.submit(prepare, current, key, size, previous, **runtime)
            while run.phase() == "bulk":
                if not produce():
                    return current._technical_wait("train") or current._block("Training video production stalled")
            if run.phase() != "done":
                return current._block(f"Unresolved production phase: {run.phase()}")
            if future:
                future.result()
                book = "bulk_batches"
            else:
                state = run.store.snapshot()
                counts = progress(run, state, target)
                missing = counts["missing"]
                if not missing:
                    current._set("EXPORT")
                    return None
                if len(supplements) >= cfg["delivery"]["max_batches"] or counts["remaining_sends"] < missing:
                    return current._block(f"Insufficient batches or send budget for {missing} missing pairs")
                if state["adopted"] or state.get("send_budget_grants") or any(
                        r["status"] in (*ledger.OPEN, "UNCERTAIN") for book in ledger.BOOKS for r in state[book].values()):
                    return current._block("Cannot extend a frozen run or one with unsettled calls")
                book = "supplements"
                key = f"fill-{len(supplements) + 1:03d}"
                prepare(current, key, min(missing, cfg["design"]["batch_size"]), previous, **runtime)
            binding = artifact(current.root / "proxy-production" / key / "group.json")
            with run.store.transaction() as state:
                require(not state.get("pending_group") and binding not in state.get(book, []),
                        "Another worker already reserved this group")
                state["pending_group"] = {"binding": binding, "book": book}
