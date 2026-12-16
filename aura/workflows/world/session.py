"""Run the scene builder in an isolated workspace and audit the saved revision.

Transfer only retained artifacts and relevant feedback to the next attempt.
"""
from __future__ import annotations

import shutil

from ...agents import AgentCall, run_charged
from ...core import artifact, now, read, require, seal, verify, write
from . import bench
from . import pictures as visuals
from . import threejs_program as js

NL = chr(10)

#: Agent settings a build config may override for its builder (a session call runs long).
SESSION_SETTINGS = ("timeout_seconds", "answer_seconds", "stall_seconds", "autocompact", "effort", "max_turns", "session_resume")

TECHNICAL = {"FAILED", "RECONCILED_FAILED", "SETTLED_FAILED", "UNCERTAIN"}


def kept_files(build, record) -> dict:
    """{relative path: text} a BUILD revision kept."""
    folder = build.root / record["session"]
    return bench.collect(folder)


def continuation_receipt(build, previous, settings, *, binding=None):
    """Resume the last actual send for this revision, including charged technical retries."""
    from pathlib import Path
    from ...agents.sessions import previous as previous_session
    if not previous:
        return None
    calls = build.store.snapshot().get("agent_calls", {})
    key = previous.get("builder_call")
    if key:
        require(key in calls, "Saved builder call is missing from the ledger")
        row = calls[key]
    else:
        # Existing revisions already bind sends by stage and attempt in the ledger.
        candidates = [(name, row) for name, row in calls.items()
                      if row.get("stage") == "BUILD" and row.get("attempt") == previous["id"]]
        if not candidates:
            return None
        _, row = max(candidates, key=lambda item: int(item[0].rsplit("-t", 1)[1])
                     if "-t" in item[0] else 1)
    require(row.get("stage") == "BUILD" and row.get("attempt") == previous["id"],
            "Saved builder call belongs to another revision")
    if row.get("status") not in ("SUCCEEDED", "FAILED") or not row.get("receipt"):
        return None
    path = verify(row["receipt"], build.root)
    require(path.resolve().parent == Path(row["folder"]).resolve(), "Builder receipt folder changed")
    receipt = read(path)
    if receipt.get("session_state"):
        require(receipt.get("transport") == settings.get("transport") and
                receipt.get("requested_model") == settings.get("model"),
                "Session backend/model changed; disable session_resume to start a new conversation")
    return previous_session(path.parent, settings, binding=binding)


def handoff(build, previous, root, folder, *, feedback_text, resume_from):
    """Bind the saved world and new external feedback without replaying the full task."""
    prior = build.revision(previous["id"]) if previous else None
    old = read(verify(previous["handoff"], build.root)) if previous and previous.get("handoff") else {}
    blocks = feedback_text.split(NL + NL)
    old_blocks = old.get("feedback", [])
    templates = {name: (build.config.get("prompt_templates", {}).get(template) or {}).get("sha256")
                 for name, template in (("TASK.md", "worldbuild/session-task"),
                                        ("API.md", "worldbuild/session-api"))}
    # TASK is re-rendered with feedback each round; that is a delta, not a new contract.
    changed = [name for name in templates if prior is None or "contract_templates" not in old
               or old["contract_templates"].get(name) != templates[name]]
    if prior and "API.md" not in changed and ((not (prior / "api.md").is_file())
            or (root / "API.md").read_bytes() != (prior / "api.md").read_bytes()):
        changed.append("API.md")
    inherited_names = sorted(bench.collect(root))
    reference_names = [str(p.relative_to(root)) for p in sorted((root / "references").rglob("*"))
                       if p.is_file()]
    # These are the inputs before the agent edits its workspace, not its eventual delivery.
    # Keep their bytes outside the writable workspace so bindings remain verifiable afterwards.
    snapshots = {}
    for name in sorted(set(inherited_names + reference_names)):
        source = root / name
        require(source.resolve().is_relative_to(root.resolve()), "Handoff input escapes the workspace")
        target = folder / "handoff-inputs" / name
        require(not target.exists(), "Handoff input snapshot already exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        snapshots[name] = artifact(target, build.root)
    inherited = {name: snapshots[name] for name in inherited_names}
    record = seal({"goal": build.config.get("goal"), "inherited_from": previous["id"] if previous else None,
                   "resume_from": resume_from, "workspace": str(root), "inherited_files": inherited,
                   "contract_templates": templates, "changed_contracts": changed, "feedback": blocks,
                   "new_feedback": [block for block in blocks if block not in old_blocks],
                   "references": {name: snapshots[name] for name in reference_names},
                   "instructions": "Continue the saved world. Read new_feedback and notes.json first. Use the inherited_files and references keys as paths relative to this workspace; their artifact paths name archived inputs for harness verification, not agent read or edit targets. Consult only relevant saved files and changed contracts; TASK.md and API.md remain authoritative. A resumed conversation retains context, but files in this workspace are the current source of truth. Save REWORK with next_steps for unfinished handoffs; only the harness can accept delivery."})
    write(folder / "handoff.json", record)
    write(root / "HANDOFF.json", record)
    return artifact(folder / "handoff.json", build.root)


def last(build, stage, key=None):
    revs = [r for r in build.store.snapshot()["revisions"] if r["stage"] == stage and (key is None or r.get(key))]
    return max(revs, key=lambda r: int(r["id"][1:]), default=None)


def build_source(build):
    """Use an explicitly selected saved revision for one new call, retaining later history."""
    previous = last(build, "BUILD", "session")
    selected = build.store.snapshot().get("build_source_selection") or {}
    if not selected or not previous or previous["id"] != selected.get("after_revision"):
        return previous
    require(selected.get("actor") and selected.get("evidence"), "A saved-source selection needs real operator evidence")
    source = next((r for r in build.store.snapshot()["revisions"]
                   if r["stage"] == "BUILD" and r["id"] == selected.get("revision") and r.get("session")), None)
    require(source, "Selected saved source does not exist")
    require(selected.get("files"), "Bind the selected source files before dispatch")
    for bound in selected["files"]:
        require(artifact(build.root / bound["path"], build.root) == bound, "Selected saved source changed")
    return source


def _source_audit(state, previous):
    """A resumed or explicitly selected revision may predate the most recent audit."""
    if previous:
        return next((row for row in reversed(state["revisions"])
                     if row["stage"] == "AUDIT" and row.get("audit_of") == previous["id"]), None)


def feedback(build, previous=None) -> str:
    """What the next BUILD call must know: the last audit, the last verdict, the probe, the user."""
    state = build.store.snapshot()
    from .npcs import effective
    npc_request = effective(build)
    used = sum(c.get("stage") == "BUILD" for c in state.get("agent_calls", {}).values())
    limit = build._build_call_limit()
    lines = ["The harness owns the delivery webpage: interactive world, GT comparison, accepted reference "
             "images and their proxies, every current probe clip, and review findings. Do not build or debug "
             "a separate website. READY and exhausted budgets export automatically. To request an earlier "
             "diagnostic delivery, set notes.json delivery_requested=true and hand off; this does not grant "
             "acceptance. Clear that flag when resuming repairs. Preserve accepted references and earlier "
             "review evidence. ./wb review checks the scene before sending and includes motion probes "
             "only for moving actors. Skip ./wb probe --full before review. The harness checks the "
             "final camera routes at delivery."]
    lines.append(f"Actual BUILD sends already charged: {used}/{limit}; remaining actual sends: {max(0, limit-used)}. "
                 "Technical failures also consume this allowance. This is separate from the effective round cap; "
                 "do not assume a future call or grant will exist when choosing what to finish now.")
    if npc_request.get("mode") == "dynamic":
        import json
        lines.append("Selected background motion: " + json.dumps(npc_request, ensure_ascii=False) +
                     ". Use npcs.json for the requested actors. Bind existing subjects to their original "
                     "geometry. Do not duplicate them or substitute a head turn for walking.")
    elif npc_request.get("mode") == "none":
        lines.append("Keep background subjects stationary. No npcs.json is needed.")
    if state.get("extra_review_authorizations"):
        from .review import review_call_limit
        used = sum(c.get("stage") == "REVIEW" for c in state.get("agent_calls", {}).values())
        lines.append(f"Review calls used: {used}/{review_call_limit(build)}. "
                     "One review per BUILD and a passed self-check are still required.")
    previous = previous or last(build, "BUILD")
    audit = _source_audit(state, previous)
    if audit:
        if audit.get("problems"):
            lines.append(f"The delivery audit of {audit['audit_of']} refused it:" + NL +
                         NL.join("- " + p for p in audit["problems"][:40]))
        if audit.get("failed_views"):
            lines.append("Inspect source/failed-views.json and the marked image if present. "
                         "Fix the shared cause before running ./wb probe --failed. "
                         "Only the final audit needs to scan the whole volume.")
        off = (audit.get("align") or {}).get("off") or []
        if off:
            lines.append(f"./wb align marked {len(off)} OFF at that audit: {off[:40]}")
        if audit.get("probe_problems"):
            lines.append("Dynamic probe problems (cameras moving through your world):" + NL +
                         NL.join("- " + p for p in audit["probe_problems"][:20]) + NL +
                         "Those frames are in this directory: ./wb probe replays them against your current "
                         "world and marks each hole in analysis/probe.jpg.")
    context = state.get("coordinator_feedback") or {}
    if previous and context.get("after_revision") == previous["id"]:
        bound = context.get("record")
        require(bound and artifact(build.root / bound["path"], build.root) == bound,
                "Coordinator diagnostic context changed")
        note = read(build.root / bound["path"])
        require(note.get("actor") and note.get("message"), "Coordinator context needs its actor and message")
        lines.append("Coordinator diagnostic context for this inherited revision (verify against the evidence; "
                     "not a user decision, resource grant, or independent review):" + NL + note["message"])
    if previous and previous.get("status") in TECHNICAL:
        lines.append(f"The previous call ({previous['id']}) ended without finishing: "
                     + "; ".join(previous.get("problems") or [])[:600]
                     + ". Its files up to that point are in this directory.")
        if audit and audit.get("audit"):
            checked = read(build.root / audit["audit"]["path"])
            lines.append(f"After interruption, the harness locally checked these saved files in {audit['id']}: "
                         f"program problems={checked.get('problems')}; volume={checked.get('volume')}; "
                         f"motion cases={checked.get('probe', {}).get('cases')}. "
                         "This does not change the failed call or grant visual acceptance. notes.json may still "
                         "describe an earlier checkpoint: inspect the newest WORKLOG entries, saved repair scripts "
                         "and actual geometry before repeating edits. Preserve repairs already present.")
        if previous.get("session"):
            path = build.root / previous["session"] / "notes.json"
            try:
                saved = read(path) if path.is_file() else {}
            except (OSError, ValueError):
                saved = {}
            if isinstance(saved, dict):
                accepted = [key for key, value in (saved.get("references") or {}).items()
                            if isinstance(value, dict) and value.get("verdict") in ("consistent", "accepted")]
                lines.append("Recovery scope: finish the saved work, not a fresh reconstruction. "
                             "Compare saved geometry with any existing review snapshot before repeating repairs. "
                             "Saved next_steps: " + str(saved.get("next_steps") or "read the current notes")[:1800]
                             + ". Already accepted references: " + str(accepted)
                             + ". Keep these images unless new evidence invalidates them. Earlier reviews remain "
                             "evidence; this BUILD still follows its own self-check and review requirements. "
                             "A saved instruction to wait for an audit may be stale: read its final log and actual "
                             "process state first. If the only remaining refusal is no answered review, use ./wb review "
                             "to run its enforced preflight and obtain the independent findings, then answer and deliver.")
    if state.get("human_feedback"):
        fb = state["human_feedback"]
        lines.append(f"The user looked at {fb['source_revision']} and asked for this repair:" + NL + fb["evidence"])
    usage = reference_usage(build)
    if usage:
        lines.append("Reference generation attempts already charged (including inherited/failed calls): "
                     + str(usage) + ". Maximum THREE per camera position. Renaming a view or changing its "
                     "note does not reset the count. At the cap, accept, adapt only outside GT visibility "
                     "with before/after GT evidence, or discard with generate=false and a reason.")
    if not lines:
        return ""
    return "## What the harness found since" + NL + NL + (NL + NL).join(lines)


def builder_settings(build, agents):
    settings = dict(agents["builder"])
    if settings.get("transport") == "codex":
        settings.setdefault("effort", "xhigh")
    settings.update({k: v for k, v in ((build.config.get("agents") or {}).get("builder") or {}).items()
                     if k in SESSION_SETTINGS})
    for grant in build.store.snapshot().get("builder_runtime_authorizations", []):
        require(grant.get("actor") and grant.get("evidence"), "Runtime changes need explicit operator evidence")
        values = grant.get("settings") or {}
        require(set(values) <= {"timeout_seconds"}, "Runtime authorization may only change the total deadline")
        require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in values.values()),
                "The total deadline must be nonnegative; zero disables it")
        settings.update(values)
    return settings


def build_call(build, agents):
    """One BUILD revision: a workbench seeded with the last kept files, one charged builder call."""
    from .npcs import effective
    from .review import Reviewer, reviewer_settings
    request = effective(build)
    require(not request or request['mode']!='ask','Resolve NPC_SETUP before a Builder call')
    # Configuration errors must leave the revision and its immutable handoff unused.
    settings = builder_settings(build, agents)
    reviewer = reviewer_settings(agents, settings) if build.config.get("review") else None
    if settings.get("transport") == "codex":
        from ...agents.transport import check_profile
        for role, profile in (("builder", settings), ("world_reviewer", reviewer)):
            if profile:
                problems = check_profile(profile, role)["problems"]
                require(not problems, f"{role}: " + "; ".join(problems))
    rev = build._new_revision("BUILD")
    folder = build.revision(rev)
    previous = build_source(build)
    context_files=build.store.snapshot().get('builder_context_files')
    inherited = kept_files(build, previous) if previous else {}
    seed = build.config.get("seed")
    if not previous and seed:
        inherited = _seed_files(seed)
    if context_files:
        from pathlib import Path
        from ...core import verify
        require(context_files.get('actor') and context_files.get('evidence'),'Builder context needs operator evidence')
        for name,bound in context_files['files'].items():
            require(name.startswith('analysis/') and '..' not in Path(name).parts and not Path(name).is_absolute(),
                    'Supplemental Builder context must be an analysis input')
            inherited[name]=verify(bound,build.root).read_text()
    w, h = build.image_size()
    if not previous and seed:
        continuation = (f"Continue from the recorded world of build {seed['build']} ({seed['revision']}): "
                        "trace.json, measure.py, program/, notes.json, analysis/ and the reference views hold "
                        "that work. Read analysis/WORKLOG.md and notes.json first, then re-run ./wb measure and "
                        "./wb align. Do only what the operator notes below ask; keep everything else as it is.")
    elif previous:
        continuation = (f"Continue from {previous['id']}: trace.json, measure.py, program/, notes.json and "
                        "analysis/ hold that work. Read HANDOFF.json and notes.json first. Use the resumed "
                        "conversation and saved work; inspect only files relevant to the new feedback. "
                        "Checks refresh measurement when needed; do not reconstruct or repeat checks solely "
                        "because the harness handed back control.")
    else:
        continuation = "Nothing exists yet: start with the camera and the trace."
    notes = build.config.get("notes") or ""
    api = build.fill("worldbuild/session-api", help=bench.HELP, max_triangles=js.MAX_TRIANGLES)
    feedback_text = feedback(build, previous=previous)
    task = build.fill("worldbuild/session-task", width=w, height=h, continuation=continuation,
                      pictures=PICTURE_GUIDANCE,
                      notes=("Operator notes: " + notes) if notes else "", feedback=feedback_text,
                      style=build.config.get("style") or "Read it from the photograph.")
    system = build.template("worldbuild/session-system").fill()
    root = js.workspace_root(folder)
    if root.exists():
        shutil.rmtree(root)               # a derived scratch copy; the revision keeps the record
    made = bench.create(root, photo=build.reference, task=task, api=api, inherited={"files": inherited},
                        settings={**workbench_settings(build), "revision": rev})
    _hand_over_probe(build, made["root"], previous)
    _hand_over_references(build, made["root"])
    _hand_over_reviews(build, previous, made["root"])
    (folder / "task.md").write_text(task)
    (folder / "api.md").write_text(api)
    (folder / "system.txt").write_text(system)
    if settings.get("sandbox"):
        from pathlib import Path
        from ...agents.profiles import python_workspace
        from ...proxy import threejs
        settings = python_workspace(settings, made["root"], local_services=True)
        browser_env = {threejs.PLAYWRIGHT_ENV: str(threejs._root()), **js._browser_env()}
        settings["env"].update(browser_env)
        roots = settings["sandbox"]["read_roots"]
        roots.extend(str(Path(path).resolve()) for path in browser_env.values()
                     if Path(path).is_dir() and str(Path(path).resolve()) not in roots)
    persist_session = settings.get('session_resume', True)
    require(type(persist_session) is bool, 'session_resume must be boolean')
    call = AgentCall(role="builder", system=system,
                     prompt="Read TASK.md and HANDOFF.json in your working directory and pursue the delivery goal. Work only there.",
                     schema=None, images=[], tools=js.WORKSPACE_TOOLS, workdir=made["root"],
                     persist_session=persist_session,
                     templates=[build.binding(t) for t in ("worldbuild/session-system", "worldbuild/session-task",
                                                          "worldbuild/session-api")])
    from ...agents.transport import request_binding
    resume_from = continuation_receipt(build, previous, settings, binding=request_binding(call, settings)) \
        if persist_session else None
    call.resume_from = resume_from
    if resume_from:
        call.prompt = ("Read HANDOFF.json and notes.json in your current working directory, then continue "
                       "the saved goal using new_feedback. Consult TASK.md for changed requirements and "
                       "API.md only when needed. Work only in this directory.")
    bound_handoff = handoff(build, previous, made["root"], folder,
                            feedback_text=feedback_text, resume_from=resume_from)
    from contextlib import nullcontext
    # The peer reviewer answers `./wb review` requests while the builder works (`review.py`).
    watcher = Reviewer(build, made["root"], reviewer, rev) if reviewer else nullcontext()
    with watcher:
        result = run_charged(build.store, f"build-{rev}", call, settings, folder / "builder", stage="BUILD",
                             limit=build._build_call_limit(), attempt=rev)
    record = {"id": rev, "stage": "BUILD", "status": result.status, "at": now(), "route": build.route,
              "builder_call": result.attempt, "handoff": bound_handoff,
              "session_id": result.receipt.get("session_id"), "resumed_from": resume_from,
              "workbench": str(made["root"]), "inherited_from": previous["id"] if previous else None,
              "contract": {name: artifact(folder / name, build.root) for name in ("task.md", "api.md", "system.txt")}}
    files = _keep(build, folder, made["root"])
    if files:
        record["session"] = str((folder / "session").relative_to(build.root))
        record["files"] = sorted(files)
    try:
        notes_now = read(made["root"] / "notes.json")
        record["verdict"] = notes_now.get("verdict") if isinstance(notes_now, dict) else None
    except Exception:  # noqa: BLE001 - absent or unreadable notes are the audit's finding
        record["verdict"] = None
    record["compactions"] = _compactions(folder / "builder")
    if result.status != "SUCCEEDED":
        record["problems"] = result.receipt["problems"]
        build._record(record)
        if result.status == "UNCERTAIN":
            build._set("BLOCKED", waiting=f"builder call UNCERTAIN; see {folder / 'builder'}")
        else:
            build._set("BUILD", waiting=f"builder call {result.status}; files kept for the next call")
        record["status"] = "SALVAGED" if files and result.status != "UNCERTAIN" else result.status
        return record
    record["status"] = "DELIVERED"
    build._record(record)
    # Views asked for a generated reference: the harness makes them before anything is audited.
    build._set("REFERENCE" if record.get("session") and pending_views(build, record) else "AUDIT", waiting=None)
    return record


def audit(build):
    """The delivery audit (no model): the kept files, the engine's own ruler, then compile and package."""
    source = last(build, "BUILD", "session")
    rev = build._new_revision("AUDIT", free=True)
    folder = build.revision(rev)
    record = {"id": rev, "stage": "AUDIT", "audit_of": source["id"], "at": now(), "route": build.route}
    files = kept_files(build, source)
    root = folder / "workbench"
    if root.exists():
        shutil.rmtree(root)
    bench.create(root, photo=build.reference, task="(audit)", api="(audit)", inherited={"files": files},
                 settings={**workbench_settings(build), "revision": source["id"]})
    _hand_over_references(build, root)
    if source.get("session") and (build.root / source["session"] / "review").is_dir():
        shutil.copytree(build.root / source["session"] / "review", root / "review", dirs_exist_ok=True)
    proxy = dict(build.config.get("proxy") or {})
    caches = [build.root / "probe-cache"]
    if build.config.get("seed"):
        from pathlib import Path
        caches.append(Path(build.config["seed"]["root"]) / "probe-cache")
    result = bench.audit(root, proxy={k: proxy[k] for k in ("near_clip", "far_clip", "camera_probe_radius")
                                      if k in proxy}, caches=caches)
    if result.get("probe", {}).get("accepted"):
        record["probe_accepted"] = result["probe"]["accepted"]
    write(folder / "audit.json", result)
    record["audit"] = artifact(folder / "audit.json", build.root)
    if result["problems"] and result.get("volume"):
        report = root / ".wb/volume.json"
        if report.is_file() and read(report)["problems"]:
            record["failed_views"] = [artifact(report, build.root)]
            marked = root / "analysis/volume.jpg"
            if marked.is_file():
                record["failed_views"].append(artifact(marked, build.root))
    record["align"] = result.get("align")
    for name in ("align.json", "layout.json", "measure.json"):
        if (root / ".wb" / name).is_file():
            shutil.copy2(root / ".wb" / name, folder / name)
    if (root / "trace.json").is_file():
        shutil.copy2(root / "trace.json", folder / "trace.json")
    if (root / "exploration.json").is_file():
        shutil.copy2(root / "exploration.json", folder / "exploration.json")
    if (root / "controls.json").is_file():
        shutil.copy2(root / "controls.json", folder / "controls.json")
    if (root / "npcs.json").is_file():
        shutil.copy2(root / "npcs.json", folder / "npcs.json")
    problems = list(result["problems"])
    if (root / 'npcs.json').is_file() and not problems:
        from .npcs import environment_check
        current=read(root / '.wb/render/world.json')
        scoped=environment_check(build,current,read(root/'npcs.json'))
        if scoped:
            write(folder/'npc-environment-check.json',scoped)
            record['npc_environment_check']=artifact(folder/'npc-environment-check.json',build.root)
            if scoped['status']!='PASS':problems.append('NPC-only upgrade changed unrelated environment entities: '+str({k:scoped[k][:8] for k in ('missing','added','changed')}))
    if not problems and result.get("verdict") != "PASS":
        problems.append("notes.json verdict is REWORK: the builder says the world is not finished")
    if (folder / "align.json").is_file():
        from PIL import Image
        from .align import overlay
        overlay(read(folder / "align.json"), Image.open(build.reference)).save(folder / "align.jpg", quality=85)
    if problems:
        record.update(status="INVALID", problems=problems)
        build._record(record)
        _back_to_build(build, "the audit refused the delivery")
        return record
    program = [{"path": name.split("/", 1)[1], "content": text} for name, text in files.items()
               if name.startswith("program/") and name.count("/") == 1]
    # The measured ground the module imports, written from this audit's own measurement: the package
    # carries it beside world.js, as the production page serves the module directory as it is.
    program.append({"path": bench.TERRAIN, "content": (root / "program" / bench.TERRAIN).read_text()})
    compiled = build.compile(rev, program, record, notes=read(root / "notes.json").get("summary", ""))
    if compiled["status"] == "COMPILED":
        extra = folder / "scene" / "build"
        extra.mkdir(parents=True, exist_ok=True)
        for name in ("trace.json", "align.json"):
            shutil.copy2(folder / name, extra / name)
        shutil.copy2(root / "notes.json", extra / "notes.json")
        shutil.copy2(root / "measure.py", extra / "measure.py")
        # The generated reference views travel with the scene: multi-view references for video generation.
        # Each reference as generated, beside the render it was generated from (same size and framing).
        decisions = read(root / "notes.json").get("references") or {}
        active = {v["id"] for v in bench.views(root)}
        for key, (image, entry) in sorted(_reference_sources(build).items()):
            if key not in active or decisions.get(key, {}).get("verdict") not in ("consistent", "accepted"):
                continue
            (extra / "references").mkdir(exist_ok=True)
            shutil.copy2(image, extra / "references" / f"{key}.png")
            if (image.parent / "proxy.png").is_file():
                shutil.copy2(image.parent / "proxy.png", extra / "references" / f"{key}-proxy.png")
            packaged = extra / "references"
            write(packaged / f"{key}.json", {"view": entry["view"],
                  "image": artifact(packaged / f"{key}.png", packaged), "source_image": artifact(image),
                  "target_size": entry.get("target_size"), "returned_size": entry.get("returned_size"),
                  "transform": entry.get("transform"),
                  **({"proxy": artifact(packaged / f"{key}-proxy.png", packaged)}
                     if (packaged / f"{key}-proxy.png").is_file() else {})})
        # The moving-camera probe already ran in this audit, on a package of exactly these files
        # (bench.full_probe); a second run on the compiled package would render the same frames.
        probe_dir = folder / "probe"
        if probe_dir.exists():
            shutil.rmtree(probe_dir)
        shutil.copytree(root / ".wb" / "probe-run", probe_dir)
        done = read(probe_dir / "cases.json")
        if result.get("probe", {}).get("accepted"):
            build._update(rev, probe_accepted=result["probe"]["accepted"])
        build._update(rev, probe_reused_from=result.get("reused"))
        return build._mechanical_probe(rev, probe_dir, done["cases"],
                                       [probe_dir / "cases" / c["case_id"] / "probe-sheet.jpg" for c in done["cases"]])
    elif build.store.snapshot()["stage"] == "BUILD":
        _back_to_build(build, "the compiled package was refused")
    return compiled


def _back_to_build(build, why):
    if build._agent_revisions() >= build.round_cap():
        build._set("REWORK_CAPPED", waiting=f"{why}; every build round is spent, the operator decides")
    else:
        build._set("BUILD", waiting=why)


def _hand_over_probe(build, root, previous):
    """Carry the audit cache forward, plus failing probe cases for ./wb probe diagnostics."""
    checked = _source_audit(build.store.snapshot(), previous)
    if checked and checked.get("audit"):
        for bound in checked.get("failed_views", []):
            path = verify(bound, build.root)
            shutil.copyfile(path, root / "source" / ("failed-views" + path.suffix))
        report = read(verify(checked["audit"], build.root))
        fingerprint = report.get("fingerprint")
        if fingerprint:
            cache = build.root / "probe-cache" / fingerprint
            if all((cache / name).exists() for name in bench.CACHED):
                # bench.audit recomputes the geometry/settings/implementation key before reuse.
                shutil.copytree(cache, root / ".wb" / "cache" / fingerprint)
    if not checked or not checked.get("probe_problems"):
        return
    cases = build.revision(checked["id"]) / "probe" / "cases"
    for case_dir in sorted(cases.iterdir()) if cases.is_dir() else []:
        check = case_dir / "proxy-check.json"
        if not check.is_file() or not read(check).get("issues"):
            continue
        target = root / ".wb" / "probe" / case_dir.name
        target.mkdir(parents=True, exist_ok=True)
        for name in ("case.json", "trace.json", "page-world.json", "proxy-check.json", "first-frame.png",
                     "proxy-0000.png"):
            if (case_dir / name).is_file():
                shutil.copy2(case_dir / name, target / name)


def workbench_settings(build) -> dict:
    """What the workbench's own checks need: the build's proxy, design, camera reach, scene id."""
    out = {"proxy": dict(build.config.get("proxy") or {}), "design": dict(build.config.get("design") or {}),
           "scene_id": build.config["scene_id"], "controls_required": bool(build.config.get("controls_required"))}
    if build.config.get("camera_reach") is not None:
        out["camera_reach"] = build.config["camera_reach"]
        out["references_required"] = bool(build.config.get("references", True))
    out["review"] = bool(build.config.get("review", False))
    from .npcs import effective
    out["npc_request"] = effective(build)
    out["reference_attempts"] = reference_usage(build)
    return out


PICTURE_GUIDANCE = """- Use focused crops for detail. Inspect new renders after meaningful changes and record
  findings in `analysis/WORKLOG.md` to avoid reopening unchanged images. If the session reaches
  its image limit, save your work and report the error without retrying the request."""


def _hand_over_reviews(build, previous, root):
    """The earlier calls' reviews (snapshots, pictures, findings) into this workbench, so the builder's
    answers and the audit name the same requests."""
    if previous is None:
        return
    kept = build.root / previous["session"] / "review" if previous.get("session") else None
    if kept is not None and kept.is_dir():
        shutil.copytree(kept, root / "review", dirs_exist_ok=True)


def _keep(build, folder, root) -> dict:
    """Copy what a workbench holds into the revision (session/ and trace-history/); return the files."""
    files = bench.collect(root)
    if (root / "review").is_dir():
        shutil.copytree(root / "review", folder / "session" / "review", dirs_exist_ok=True)
    kept = folder / "session"
    for name, text in files.items():
        (kept / name).parent.mkdir(parents=True, exist_ok=True)
        (kept / name).write_text(text)
    history = root / ".wb" / "history"
    if history.is_dir():
        shutil.copytree(history, folder / "trace-history", dirs_exist_ok=True)
    return files


def keep_workbench(build, rev):
    """After a session call was settled from evidence: keep its workbench files on the revision."""
    folder = build.revision(rev)
    root = js.workspace_root(folder)
    files = _keep(build, folder, root) if root.is_dir() else {}
    with build.store.transaction() as state:
        record = next((r for r in state["revisions"] if r["id"] == rev), None)
        if record is None:
            # Stopped before the call wrote its revision record: record it now, as the settlement left it.
            record = {"id": rev, "stage": "BUILD", "status": "STOPPED", "at": now(), "route": build.route}
            state["revisions"].append(record)
        if files:
            record.update(session=str((folder / "session").relative_to(build.root)), files=sorted(files),
                          workbench=str(root))
    return files


def pending_views(build, record) -> list[dict]:
    """Anchor views the last BUILD asked to be generated (or regenerated)."""
    folder = build.root / record["session"]
    if not (folder / "references" / "views.json").is_file():
        return []
    root = folder
    out = []
    for view in bench.views(root):
        done = _latest_reference(build, view["id"])
        if view.get("generate") and (done is None or any((done["view"].get(k) != view.get(k))
                                                         for k in visuals.VIEW_KEYS)):
            out.append(view)
    return out


def _latest_reference(build, view_id):
    """The newest generated reference of a view (this build's, else its seed's), or None."""
    found = _reference_sources(build).get(view_id)
    return found[1] if found else None


def _reference_lineage(build):
    """Oldest to newest; reference opt-out is a provenance boundary."""
    from pathlib import Path
    from .loop import ProgramBuild
    seed = build.config.get("seed") or {}
    if seed and seed.get("inherit_references", True):
        yield from _reference_lineage(ProgramBuild(Path(seed["root"])))
    yield build


def reference_position(view):
    """Stable camera position, independent of view label, target and prompt."""
    return ",".join(f"{float(v):.3f}" for v in view["eye"])


def reference_usage(build):
    """Count sends at intent, including failures and uncertain calls, across inherited references."""
    from pathlib import Path
    from ...core import verify
    from ...core.ledger import CHARGED
    counts = {}
    campaigns = set()
    for parent in _reference_lineage(build):
        state = parent.store.snapshot()
        for call in state.get("calls", {}).values():
            if call.get("stage") != "IMAGE" or not call.get("folder"):
                continue
            view_path = Path(call["folder"]) / "view.json"
            if not view_path.is_file():
                continue  # Source/subject-removal images are not reference views.
            key = reference_position(read(view_path))
            counts[key] = counts.get(key, 0) + 1
        # Reference-only refreshes keep their original charged ledger. Bind its
        # immutable snapshot instead of duplicating paid intents in this build.
        for record in state.get('revisions', []):
            bound = record.get('reference_campaign')
            if not bound or bound['sha256'] in campaigns:
                continue
            campaign = read(verify(bound, parent.root))
            campaigns.add(bound['sha256'])
            for call in campaign['calls'].values():
                if call.get('stage') == 'IMAGE' and call.get('status') in CHARGED:
                    key = reference_position(call['view'])
                    counts[key] = counts.get(key, 0) + 1
    return counts


def references(build, providers):
    """REFERENCE (no builder call): render the requested anchor views of the delivered world and ask the
    image model, once per view (charged at intent, never resent), for the photograph from each."""
    from PIL import Image
    from ... import providers as registry
    from ...core import ledger
    source = last(build, "BUILD", "session")
    views = pending_views(build, source)
    usage = reference_usage(build)
    rev = build._new_revision("REFERENCE", free=True)
    folder = build.revision(rev)
    root = folder / "workbench"
    if root.exists():
        shutil.rmtree(root)
    bench.create(root, photo=build.reference, task="(reference)", api="(reference)",
                 inherited={"files": kept_files(build, source)}, settings=workbench_settings(build))
    record = {"id": rev, "stage": "REFERENCE", "of": source["id"], "at": now(), "references": {}}
    measured = bench.measure_step(root)
    problems = list(measured["problems"])
    if not problems:
        problems += bench.view_problems(root, read(root / ".wb" / "layout.json"))
    rendered = None if problems else bench.render(root)
    if rendered is not None and rendered["world"] is None:
        problems += rendered["problems"]
    if not problems:
        capped = [v["id"] for v in views if usage.get(reference_position(v), 0) >= 3]
        views = [v for v in views if v["id"] not in capped]
        if capped:
            record["capped_views"] = capped
    limit = int(build.config["budgets"].get("max_image_calls", 1)) + \
        int(build.config["budgets"].get("max_reference_images", 0))
    used = ledger.budget_used(build.store.snapshot(), "IMAGE")
    scope = build.config["budgets"].get("reference_budget_scope", "build")
    constraint = build.store.snapshot().get("reference_budget_scope")
    if constraint:
        require(constraint.get("scope") == "lineage" and constraint.get("actor") and constraint.get("evidence"),
                "A runtime lineage budget constraint needs its actor and actual instruction")
        scope = "lineage"  # Restrict an existing budget; never grant more calls.
    require(scope in ("build", "lineage"), "Unknown reference budget scope")
    remaining = max(0, limit - used)
    if scope == "lineage":
        reference_limit = int(build.config["budgets"].get("max_reference_images", 0))
        remaining = max(0, min(remaining, reference_limit - sum(usage.values())))
    budget_exhausted = not problems and len(views) > remaining
    if budget_exhausted:
        basis = "including inherited attempts" if scope == "lineage" else "in this build"
        problems.append(f"{len(views)} reference views requested but only {remaining} reference images "
                        f"remain in the budget {basis}")
    if problems:
        record.update(status="INVALID", problems=problems)
        build._record(record)
        build._set("REWORK_CAPPED" if budget_exhausted else "BUILD",
                   waiting="; ".join(problems) if budget_exhausted else
                           "reference views could not be generated; see the record")
        return record
    if views:
        registry.require_image(providers)
    template = build.template("worldbuild/reference-view")
    size = bench.reference_size(root)
    for view in views:
        position = reference_position(view)
        if usage.get(position, 0) >= 3:
            record.setdefault("capped_views", []).append(view["id"])
            continue
        out = folder / "references" / view["id"]
        out.mkdir(parents=True, exist_ok=True)
        shot = bench.render_view(root, rendered, view, size=size)
        shot["image"].save(out / "proxy.png")
        Image.open(build.reference).convert("RGB").save(out / "gt.png")
        call_id = f"reference-{rev}-{view['id']}"
        request = {"schema": "worldharness-image-request-v1", "mode": "edit",
                   "prompt": template.fill(note=("Notes for this view: " + view["note"]) if view.get("note") else ""),
                   "images": [str(out / "gt.png"), str(out / "proxy.png")],
                   "size": f"{size[0]}x{size[1]}", "target_size": list(size)}
        write(out / "request.json", request)
        write(out / "view.json", view)
        with build.store.transaction() as state:
            ledger.reserve(state, call_id, case_id=None, stage="IMAGE", attempt=rev, limit=limit, folder=out,
                           request_binding=artifact(out / "request.json", build.root))
        usage[position] = usage.get(position, 0) + 1
        try:
            receipt = registry.dispatch("IMAGE", request, out, providers)
        except BaseException as error:
            with build.store.transaction() as state:
                ledger.mark(state, call_id, "UNCERTAIN", error=str(error)[:2000])
            raise
        write(out / "provider-receipt.json", receipt)
        ok = receipt.get("status") == "SUCCEEDED" and (out / "image.png").is_file()
        delivery = _reference_delivery(out, size, build.root) if ok else {}
        ok = ok and not delivery.get("error")
        with build.store.transaction() as state:
            ledger.mark(state, call_id, "SUCCEEDED" if ok else "FAILED",
                        possibly_billed=bool(receipt.get("possibly_billed")),
                        receipt=artifact(out / "provider-receipt.json", build.root))
        record["references"][view["id"]] = {"status": "SUCCEEDED" if ok else "FAILED", "view": view,
                                            "target_size": list(size), **delivery,
                                            "folder": str(out.relative_to(build.root)),
                                            **({} if ok else {"error": delivery.get("error") or
                                                             str(receipt.get("error", ""))[:300]})}
    failed = [k for k, v in record["references"].items() if v["status"] != "SUCCEEDED"]
    record["status"] = "GENERATED" if not failed and not record.get("capped_views") else "PARTIAL"
    if failed:
        record["problems"] = [f"reference {k} failed: {record['references'][k].get('error')}" for k in failed]
    build._record(record)
    build._set("BUILD", waiting=None)
    return record


def _reference_delivery(folder, size, root):
    """Preserve provider bytes; accept equal-aspect outputs without stretching or cropping."""
    from PIL import Image
    source = folder / "image.png"
    delivery = {"source_image": artifact(source, root)}
    try:
        with Image.open(source) as raw:
            raw.load()
            delivery["returned_size"] = list(raw.size)
            if raw.width * size[1] != raw.height * size[0]:
                return {**delivery, "error": f"Reference aspect mismatch: returned {raw.size}, requested {size}"}
            image = source
            if raw.size != tuple(size):
                image = folder / "image-normalized.png"
                raw.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(image)
                delivery["transform"] = {"kind": "uniform_resize", "from_size": list(raw.size),
                                         "to_size": list(size), "resampling": "LANCZOS"}
            return {**delivery, "image": artifact(image, root)}
    except (OSError, ValueError) as error:
        return {**delivery, "error": f"Invalid reference image: {error}"}


def seed_record(seed_build: str | dict) -> dict:
    """What a seeded build starts from: the seed's accepted audit and the BUILD it passed."""
    from .loop import ProgramBuild
    requested = seed_build if isinstance(seed_build, dict) else {"build": seed_build}
    other = ProgramBuild(requested["build"])
    state = other.store.snapshot()
    if requested.get("revision"):
        source = next((r for r in state["revisions"] if r["id"] == requested["revision"]), None)
        require(source and source["stage"] == "BUILD" and source.get("session"), "Seed needs a saved BUILD revision")
        require(source.get("status") == "DELIVERED", "Explicit seed must be a delivered BUILD")
    else:
        require(state.get("accepted"), f"build {seed_build} has no accepted world to start from")
        audit_rev = next(r for r in state["revisions"] if r["id"] == state["accepted"])
        source = next(r for r in state["revisions"] if r["id"] == audit_rev["audit_of"])
    folder = other.root / source["session"]
    files = bench.collect(folder)
    return {"build": other.config["id"], "accepted": state.get("accepted"), "revision": source["id"],
            "inherit_references": requested.get("inherit_references", True),
            "files": {name: artifact(folder / name, other.root) for name in files},
            "session": artifact(other.root / source["session"] / "trace.json", other.root),
            "root": str(other.root)}


def _seed_files(seed) -> dict:
    from pathlib import Path
    from ...core import verify
    folder = Path(seed["root"]) / "revisions" / seed["revision"] / "session"
    if "files" in seed:
        return {name: verify(ref, Path(seed["root"])).read_text() for name, ref in seed["files"].items()}
    return {str(p.relative_to(folder)): p.read_text(errors="replace")
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _reference_sources(build):
    """{view id: (image path, entry)} of the newest generated references: this build's, over its seed's."""
    seen = {}
    for b in _reference_lineage(build):
        for r in b.store.snapshot()["revisions"]:
            if r["stage"] == "REFERENCE":
                for key, entry in (r.get("references") or {}).items():
                    if entry.get("status") == "SUCCEEDED":
                        seen[key] = (b.root / entry["image"]["path"], entry)
    return seen


def _hand_over_references(build, root):
    """Every view's newest generated reference into the workbench (full size under source/, readable copy)."""
    from PIL import Image
    for key, (image, entry) in _reference_sources(build).items():
        target = root / "source" / "references"
        target.mkdir(parents=True, exist_ok=True)
        picture = Image.open(image).convert("RGB")
        picture.save(target / f"{key}.bin", format="PNG")
        write(target / f"{key}.json", {"view": entry["view"], "image": artifact(target / f"{key}.bin", root),
                                     "source_image": entry["image"], "size": list(picture.size)})
        readable = root / "references" / key
        readable.mkdir(parents=True, exist_ok=True)
        visuals.save_picture(picture, readable / "generated.jpg")


def _compactions(folder) -> int:
    """How many times the call's conversation was compacted (each one forgets the turns before it)."""
    total = 0
    for events in sorted(folder.rglob("events.jsonl")):
        total += sum(1 for line in events.read_text(errors="replace").splitlines() if '"compact_boundary"' in line)
    return total
