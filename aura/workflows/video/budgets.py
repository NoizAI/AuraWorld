"""Explicit, durable send additions for a single-case run; frozen budgets stay intact."""
from ...core import artifact, identifier, now, read, require, seal, verified_read
from ...core.records import sealed, write_new


def send_limit(run, state=None, case_id=None):
    state = run.store.snapshot() if state is None else state
    limit = run.config["budgets"]["max_sends"]
    for binding in state.get("send_budget_grants", {}).values():
        grant = sealed(verified_read(binding, run.root))
        require(grant["configuration"] == artifact(run.root / "run.json", run.root),
                "Send authorization belongs to another configuration")
        require(set(state["cases"]) == {grant["case_id"]}, "Send addition requires a single-case run")
        if case_id is None or case_id == grant["case_id"]:
            limit += grant["additional_sends"]
    return limit


def authorize_sends(run, *, grant_id, case_id, additional_sends, actor, evidence):
    identifier(grant_id)
    require(type(additional_sends) is int and additional_sends > 0, "Send addition must be a positive integer")
    require(isinstance(actor, str) and actor.strip() and isinstance(evidence, str) and evidence.strip(),
            "Actual actor and authorization evidence required")
    body = {"schema": "worldharness-send-budget-grant-v1", "id": grant_id,
            "case_id": case_id, "additional_sends": additional_sends,
            "actor": actor, "evidence": evidence,
            "configuration": artifact(run.root / "run.json", run.root)}
    path = run.root / "budget-grants" / (grant_id + ".json")
    with run.store.transaction() as state:
        require(set(state["cases"]) == {case_id}, "Send addition requires the named single-case run")
        grants = state.setdefault("send_budget_grants", {})
        if grant_id in grants:
            old = sealed(verified_read(grants[grant_id], run.root))
            require({k: v for k, v in old.items() if k not in ("at", "sha256")} == body,
                    "Existing send authorization changed")
            return grants[grant_id]
        require(not any(c["status"] in ("INTENT", "RUNNING", "UNCERTAIN") for c in state["calls"].values()),
                "Settle open or uncertain sends before authorizing an addition")
        if path.exists():
            old = sealed(read(path))
            require({k: v for k, v in old.items() if k not in ("at", "sha256")} == body,
                    "Existing send authorization changed")
        else:
            write_new(path, seal({**body, "at": now()}))
        binding = artifact(path, run.root)
        grants[grant_id] = binding
        run.store.event(state, "send_budget_authorized", grant=binding, case_id=case_id,
                        additional_sends=additional_sends, actor=actor)
        return binding
