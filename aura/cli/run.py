"""Commands for an individual production run and its review decisions."""
import sys
from pathlib import Path

from ..core import read
from . import _agents_and_providers, _decision_options, _print, _providers


def cmd_run(args):
    from ..core import require
    from ..workflows.video import Run, create
    if args.action == "create":
        round_config = read(args.round) if args.round else {}
        providers = None if args.fixture else _providers(args.providers)
        if args.fixture_agents:
            require(args.fixture, "--fixture-agents only applies to a --fixture run")
            round_config = {**round_config,
                            "agents": {"reviewer": {"transport": "fixture"}, "proposer": {"transport": "fixture"}}}
        root = create(args.run, scene_id=args.scene, plan=read(args.plan), profile=args.profile,
                      round_config=round_config, mode="fixture" if args.fixture else "production",
                      providers=providers)
        _print({"run": str(root)})
        return
    run = Run(args.run)
    if args.action == "proxies":
        _print(run.render_proxies(args.cases))
    elif args.action == "status":
        _print(run.status())
    elif args.action == "present":
        _print(run.present(args.gate))
    elif args.action == "decide":
        _print(run.decide(args.gate, decision=args.decision, actor=args.actor, evidence=args.evidence))
    elif args.action == "produce":
        from ..workflows.rounds.produce import produce
        # Use the frozen settings when available. A fixture must never need live credentials.
        settings = {} if run.config["mode"] == "fixture" else _providers(args.providers)
        providers = run.config.get("providers") or settings
        agents = run.config.get("agents") or settings.get("agents", {})
        progressed = produce(run, providers, agents, cases=args.cases, slots=args.slots)
        _print({"progressed": progressed, **run.status()})
    elif args.action == "export":
        _print(run.export(args.id, actor=args.actor))
    elif args.action == "report":
        from ..reporting import run_report
        _print(run_report(run))
    elif args.action == "accept":
        require(args.cases and len(args.cases) == 1, "accept takes exactly one --case")
        _print(run.accept_video(args.cases[0], gate=args.gate or "pilot", actor=args.actor, evidence=args.evidence))
    elif args.action == "recover":
        _print(run.recover())
    elif args.action == "reconcile":
        require(args.call, "reconcile needs a call id")
        _print(run.reconcile_call(args.call, status=args.reconcile_status, evidence=args.reconcile_evidence,
                                  operator=args.operator, ledger_name=args.ledger))
    elif args.action == "review-reopen":
        require(args.cases and len(args.cases) == 1, "review-reopen takes exactly one --case")
        _print(run.reopen_review(args.cases[0], evidence_path=args.evidence_file, reason=args.reason,
                                 actor=args.actor))
    elif args.action == "review-retry":
        from ..workflows.rounds.produce import retry_reviews
        providers, agents = _agents_and_providers(run.config, args.providers)
        _print(retry_reviews(run, agents["reviewer"], cases=args.cases))
    elif args.action == "review-unskip":
        require(args.cases and len(args.cases) == 1, "review-unskip takes exactly one --case")
        _print(run.unskip_review(args.cases[0], actor=args.actor, reason=args.reason))
    elif args.action == "renderer-fallback":
        fixture = run.config["mode"] == "fixture"
        # Where this machine's H3 weights are (verified against the lock); a fixture run may lack the file.
        configured = {} if fixture and not args.providers.is_file() else _providers(args.providers)
        providers = run.provider_config() if fixture else configured
        root = run.renderer_fallback(args.cases, run_id=args.id, actor=args.actor, reason=args.reason,
                                     evidence=args.evidence or "", providers=providers, lock=args.weights_lock,
                                     model_dir=(configured.get("video") or {}).get("model_dir"),
                                     rerender_proxies=args.rerender_proxies)
        _print({"run": str(root), "parent": run.config["id"], "cases": args.cases})
    elif args.action == "resume":
        # Resume only checks that the current checkout matches the recorded commit.
        _print(run.check_execution())
    elif args.action == "bind-provider":
        require(args.stage and args.reason and args.actor,
                "bind-provider needs --stage, --reason and --actor")
        record = run.bind_provider(args.stage, config=_providers(args.providers),
                                   reason=args.reason, actor=args.actor)
        _print({"binding": {k: record.get(k) for k in ("stage", "actor", "reason", "at")},
                "transport": sorted(record["transport"]), "sha256": record["sha256"]})
    elif args.action == "technical-failures":
        # Without --decide: list (and show) the reviews / IMAGE sends whose retries are used up.
        _print(run.technical_failures(decision=args.decide, cases=args.cases, actor=args.actor,
                                      evidence=args.evidence, image_send_cap=args.image_send_cap))
    elif args.action == "authorize-image-sends":
        if args.id is None:
            require(not args.spec and args.image_send_cap is None and not args.actor and not args.evidence,
                    "An IMAGE send authorization needs --id")
            _print(run.authorize_image_sends())
        else:
            require(args.spec, "Authorize IMAGE sends with the displayed scope in --spec")
            _print(run.authorize_image_sends(grant_id=args.id, image_send_cap=args.image_send_cap,
                actor=args.actor, evidence=args.evidence, **read(args.spec)))
    elif args.action.startswith("subject-"):
        _subject(run, args)


def _subject(run, args):
    """Complex subjects."""
    from ..core import require
    from ..workflows.video import subjects
    if args.action == "subject-status":
        _print(subjects.status(run, args.cases[0] if args.cases else None))
        return
    require(args.cases and len(args.cases) == 1, f"{args.action} takes exactly one --case")
    case_id = args.cases[0]
    if args.action in ("subject-concept", "subject-revision", "subject-chain"):
        agents = run.config.get("agents") or _providers(args.providers).get("agents") or {}
        require(agents.get("reviewer"), "An independent reviewer agent is required")
    if args.action == "subject-concept":
        require(args.spec, "subject-concept needs --spec")
        entry = subjects.concept(run, case_id, spec=args.spec, actor=args.actor, evidence=args.evidence)
        outcome = subjects.review_concept(run, case_id, entry["id"], agents["reviewer"]) \
            if entry["status"] == "SUCCEEDED" else None
        _print({"concept": subjects.status(run, case_id)["concepts"][-1], "review": outcome})
    elif args.action == "subject-revision":
        require(args.package, "subject-revision needs --package (the proxy session's revision package)")
        _print(subjects.revise(run, case_id, package=args.package, actor=args.actor, evidence=args.evidence,
                               agent_settings=agents["reviewer"], concept_id=args.concept,
                               modeling_review=args.modeling_review))
    elif args.action == "subject-chain":
        from ..workflows.video.subject_chain import chain
        require(args.spec, "subject-chain needs --spec")
        row = run.store.snapshot()["cases"].get(case_id)
        require(row is not None, f"Unknown case {case_id}")
        require((row.get("bindings") or {}).get("proxy"),
                f"{case_id} has no rendered proxy; run `aw run proxies` first")
        result = chain(run, case_id, spec=args.spec, actor=args.actor, evidence=args.evidence,
                       concept_reviewer=agents["reviewer"], revision_reviewer=agents.get("revision_reviewer"),
                       modeler=args.modeler, concept_id=args.concept, echo=lambda line: print(line, file=sys.stderr))
        _print(result)
    elif args.action == "subject-present":
        _print(subjects.present(run, case_id))
    elif args.action == "subject-decide":
        _print(subjects.decide(run, case_id, decision=args.decision, actor=args.actor, evidence=args.evidence))


def register(sub):
    r = sub.add_parser("run", help="inspect, produce or recover a single run")
    r.add_argument("action", choices=("create", "proxies", "status", "present", "decide", "produce",
                                      "export", "report", "review-reopen", "review-retry", "review-unskip",
                                      "accept", "recover", "reconcile",
                                      "resume", "bind-provider", "renderer-fallback", "subject-concept",
                                      "subject-revision", "subject-chain", "subject-present", "subject-decide", "subject-status",
                                      "technical-failures", "authorize-image-sends"))
    r.add_argument("run")
    r.add_argument("--decide", choices=("retry", "mark"),
                   help="technical-failures: retry (one more retry budget) or mark (final technical failure)")
    r.add_argument("--image-send-cap", type=int, help="maximum new IMAGE sends for an explicitly authorized scope")
    r.add_argument("--scene")
    r.add_argument("--plan", type=Path)
    r.add_argument("--profile")
    r.add_argument("--round", type=Path)
    r.add_argument("--fixture", action="store_true")
    r.add_argument("--fixture-agents", action="store_true")
    r.add_argument("--slots", help="execution slots for produce, e.g. gpu:3,gpu:4")
    r.add_argument("--cases", "--case", nargs="*", dest="cases")
    r.add_argument("--evidence-file", type=Path, help="review-reopen: the user's observation (<= 12000 B)")
    r.add_argument("--call", help="reconcile: the uncertain call id")
    r.add_argument("--reconcile-status", choices=("SUCCEEDED", "FAILED"), help="reconcile: the settled outcome")
    r.add_argument("--reconcile-evidence", help="reconcile: the evidence the operator read")
    r.add_argument("--operator", help="reconcile: who decided")
    r.add_argument("--ledger", choices=("calls", "agent_calls"), help="reconcile: which book (default: found)")
    r.add_argument("--json", action="store_true", help="kept for symmetry; every command prints JSON")
    r.add_argument("--stage", choices=("IMAGE", "VIDEO"), help="bind-provider: which stage's transport")
    r.add_argument("--weights-lock", type=Path, help="renderer-fallback: override the packaged H3 weights lock")
    r.add_argument("--rerender-proxies", action="store_true",
                   help="renderer-fallback: render the child's proxies afresh instead of inheriting identical ones")
    r.add_argument("--reason", help="review-reopen: why the review is reopened (20-1200 characters)")
    r.add_argument("--gate", choices=("proxy", "pilot"))
    _decision_options(r)
    r.add_argument("--id")
    r.add_argument("--spec", type=Path, help="subject-concept inputs; authorize-image-sends: case_id, purpose, round_index, summary_sha256")
    r.add_argument("--package", type=Path, help="subject-revision: the proxy session's revision package")
    r.add_argument("--concept", help="subject-revision: the concept id (default: the latest whole-image PASS)")
    r.add_argument("--modeler", help="subject-chain: the modeling step as module:function (default: "
                                     "scale the subject to spec.dimensions.height)")
    r.add_argument("--modeling-review", type=Path, help="subject-revision: anatomy-only evidence (JSON)")
    r.set_defaults(func=cmd_run)
