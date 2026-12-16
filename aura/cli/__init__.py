"""AuraWorld command-line interface. Use aw <command> --help for options."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from ..core import HarnessError, read, require
from ..core.paths import config_path, repo_root


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _stage(root):
    """Read just the active stage, without rendering reports or exposing agent output."""
    state = read(root / "state.json")
    if state["stage"] == "WORLD" and state.get("world_build"):
        from ..workflows.world import builds_root
        return "WORLD / " + read(builds_root() / state["world_build"] / "state.json")["stage"]
    if state["stage"] == "DONE" and (next_round := state.get("outputs", {}).get("continuation")):
        return "NEXT ROUND / " + read(root.parent / next_round / "state.json")["stage"]
    return state["stage"]


@contextmanager
def _progress(root):
    """Keep stdout available for JSON and avoid polling in noninteractive jobs."""
    if not sys.stderr.isatty():
        yield
        return

    stop = threading.Event()
    start = time.monotonic()

    def report():
        previous, last = None, start
        while not stop.is_set():
            try:
                stage = _stage(root)
            except (OSError, KeyError, ValueError):
                stage = "RUNNING"
            now = time.monotonic()
            if stage != previous or now - last >= 30:
                print(f"[aw] {stage} · {int(now - start)}s elapsed", file=sys.stderr, flush=True)
                previous, last = stage, now
            stop.wait(5)

    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _providers(path):
    from ..providers import load
    return load(path)


def cmd_doctor(args):
    from .doctor import run as doctor
    _print(doctor(args.providers, agents=args.agents, verify_weights=args.verify_weights))


def cmd_review(args):
    from .. import scene
    from ..review.policy import base, compose
    if args.scene:
        review = scene.load(args.scene).review
        if args.action == "list":
            _print(sorted(review["profiles"]))
            return
        require(review.get("profiles"), "This scene has no review profiles")
        policy = compose(review, args.profile or max(review["profiles"]))
    else:
        require(args.action != "list" and not args.profile, "Provide a scene to list or select review profiles")
        policy = {"id": "base", **base()}
    if args.action == "calibration":
        from ..review import calibration
        result = calibration.run(args.cases, policy)
        print(calibration.report(result))
        if result["failed"]:
            raise SystemExit(1)
        return
    _print(policy)


def cmd_scene(args):
    from .. import scene
    require(args.action == "list" or args.scene, f"aw scene {args.action} requires a scene ID")
    if args.action == "list":
        _print(scene.list_scenes())
    elif args.action == "inspect":
        _print(scene.inspect(args.scene))
    elif args.action == "golden":
        from ..scene.construction import golden
        s = scene.load(args.scene)
        _print(golden(s.world, s.construction) if s.construction else {})
    elif args.action == "clarify":
        # Store only the review instruction, without the original conversation.
        from ..review import lessons
        require(args.text and args.actor, "clarify needs --text (the rewritten instruction) and --actor")
        stages = tuple(s.strip().upper() for s in args.stages.split(",")) if args.stages else lessons.STAGES
        _print(lessons.add(args.scene, text=args.text, stages=stages,
                           profiles=[args.profile] if args.profile else None,
                           source={"kind": "user", "actor": args.actor, "gate": args.gate}))


def _agents_and_providers(config_doc, providers_path):
    if config_doc.get("mode") == "fixture":
        providers = {"video": {"kind": "fixture"}, "image": {"kind": "fixture"}}
        agents = config_doc.get("agents") or {}
    else:
        providers = _providers(providers_path)
        agents = {**providers.get("agents", {}), **(config_doc.get("agents") or {})}
    return providers, agents


def cmd_round(args):
    from ..workflows.rounds import Round, authorize, create_round
    if args.action == 'continue':
        from ..workflows.rounds.continuation import create
        _print({'round': str(create(args.round, read(args.config)))})
        return
    if args.action == "create":
        path = args.config or config_path("round.json")
        require(path.is_file(), f"Round configuration not found: {path}")
        config = read(path)
        if args.image:
            require("world" in config and not config["world"].get("prompt"),
                    "--image requires an image-based world configuration")
            config["world"]["image"] = str(args.image)
        if "world" in config:
            world = config["world"]
            world["scene_id"] = world.get("scene_id") or args.round
            if not world.get("prompt"):
                require(world.get("image"), f"Pass --image FILE or set world.image in {path}")
                world["image"] = str(Path(world["image"]).expanduser().resolve())
                require(Path(world["image"]).is_file(), f"Image not found: {world['image']}")
        _print({"round": str(create_round(args.round, config))})
        return
    from ..core.paths import rounds_root
    path = Path(args.round) if Path(args.round).is_absolute() else rounds_root() / args.round
    if (path / 'continuation.json').exists():
        from ..workflows.rounds.continuation import Continuation, serve
        current = Continuation(path)
        if args.action in ("present", "decide"):
            from ..workflows.rounds.automation import select_checkpoint
            require(args.gate == "select", "Continuation rounds expose checkpoint selection only")
            options = {} if args.action == "present" else dict(decision=args.decision, actor=args.actor,
                                                               evidence=args.evidence, selection=args.selection)
            _print(select_checkpoint(current, **options))
        elif args.action in ("configure-proxies", "configure-proxy-agents", "configure-proxy-workers"):
            from ..workflows.rounds import proxies
            configure = {"configure-proxies": proxies.configure,
                         "configure-proxy-agents": proxies.configure_agents,
                         "configure-proxy-workers": proxies.configure_workers}[args.action]
            value = args.workers if args.action == "configure-proxy-workers" else read(args.config)
            _print(str(configure(current, value, actor=args.actor, evidence=args.evidence)))
        elif args.action == 'authorize-video':
            settings = read(args.config) if args.config else {}
            _print(current.authorize_video(gpus=_gpu_ids(args.gpus),
                actor=args.actor, evidence=args.evidence, agent_overrides=settings.get('agent_overrides'),
                workers=settings.get('production_workers')))
        elif args.action == 'authorize':
            settings = read(args.config) if args.config else {}
            require(isinstance(settings, dict) and set(settings) <= {'agent_overrides'},
                    'Training authorization config accepts only agent_overrides. Assign GPUs via CLI flags.')
            _print(current.authorize_training(gpus=_gpu_ids(args.gpus),
                evaluation_gpus=_evaluation_gpus(args.evaluation_gpus), actor=args.actor, evidence=args.evidence,
                agent_overrides=settings.get('agent_overrides')))
        elif args.action == 'status':
            _print(current.status())
        elif args.action == 'report':
            from ..reporting.continuation import publish
            _print(str(publish(path, current.status())))
        else:
            require(args.action == 'advance', 'Continuation rounds use status/report/advance')
            with _progress(path):
                serve(path)
            _print(current.status())
        return
    if args.action == "authorize":
        _print(authorize(args.round, gpus=_gpu_ids(args.gpus), actor=args.actor,
                         evidence=args.evidence, evaluation_gpus=_evaluation_gpus(args.evaluation_gpus)))
        return
    r = Round(args.round)
    if args.action == "status":
        _print(r.status())
    elif args.action == "report":
        from ..reporting import publish_round
        _print(publish_round(r))
    elif args.action == "present":
        _print(r.present(args.gate))
    elif args.action == "decide":
        _print(r.decide(args.gate, decision=args.decision, actor=args.actor, evidence=args.evidence,
                        selection=args.selection))
    else:
        providers, agents = _agents_and_providers(r.config, args.providers)
        with _progress(r.root):
            status = r.advance(providers=providers, agents=agents, slots=args.slots,
                               providers_path=None if r.config.get("mode") == "fixture" else args.providers)
        _print(status)


def cmd_world(args):
    from ..workflows.world import open_build
    if args.action == "create":
        from ..workflows.world.loop import create_program_build
        prompt = args.prompt
        if prompt and Path(prompt).is_file():
            prompt = read(prompt)
        root = create_program_build(args.build, scene_id=args.scene_id or args.build, image=args.image, prompt=prompt,
                                    notes=args.notes or "", npc_request=read(args.npc_request) if args.npc_request else None)
        _print({"build": str(root)})
        return
    build = open_build(args.build)
    if args.action == 'configure-npcs':
        from ..workflows.world.npcs import configure
        _print(configure(build,read(args.npc_request)))
    elif args.action == "status":
        _print(build.status())
    elif args.action == "present":
        from ..workflows.world.visual_preview import present
        _print(present(build))
    elif args.action == "serve":
        from ..workflows.world.visual_preview import preview_server
        with preview_server(build, host=args.bind, port=args.port) as server:
            print(f"http://{args.bind}:{server.server_port}/viewer.html", flush=True)
            server.serve_forever()
    elif args.action == "decide":
        from ..workflows.world.visual_preview import decide
        if not args.feedback_file:
            raise SystemExit("aw world decide needs --feedback-file with the actual user's answer")
        _print(decide(build, read(args.feedback_file)))
    elif args.action == "promote":
        _print({"scene": str(build.promote(actor=args.actor))})
    elif args.action == "authorize":
        if not args.evidence:
            raise SystemExit("aw world authorize needs --evidence with the operator's actual words")
        _print(build.authorize_round(actor=args.actor, evidence=args.evidence, rounds=args.rounds,
                                     charged_calls=getattr(args, 'calls', None)))
    elif args.action == "prune":
        from ..workflows.world.prune import prune
        _print(prune(build, actor=args.actor, revisions=args.revision, dry_run=args.dry_run))
    elif args.action == "verify":
        from ..workflows.world.prune import verify
        report = verify(build)
        _print(report)
        if not report["ok"]:
            sys.exit(1)
    else:
        providers = _providers(args.providers)
        with _progress(build.root):
            status = build.advance(providers=providers, agents=providers.get("agents", {}))
        _print(status)


def cmd_design(args):
    from .. import scene
    from ..core import write
    from ..scene.design import design
    start_mix = None if args.gt_start is None else {"gt": args.gt_start, "site": 1 - args.gt_start}
    plan = design(scene.load(args.scene), train=args.train, test=args.test, seed=args.seed, prefix=args.prefix,
                  start_mix=start_mix)
    write(args.out, plan)
    _print({"plan": str(args.out), "diversity": plan["diversity"], "preview": plan["preview_cases"],
            "pilot": plan["pilot_cases"]})


def cmd_dataset(args):
    if args.spec is None:
        raise SystemExit("aw dataset assemble needs --spec")
    from ..training.dataset import assemble
    _print({"dataset": str(assemble(read(args.spec)))})


def _gpu_ids(value):
    items = value.split(",") if value else []
    require(items and all(item.strip().isdecimal() for item in items),
            "Specify allocated GPU indices with --gpus, for example 0,1")
    ids = [int(item) for item in items]
    require(len(set(ids)) == len(ids), "Specify each GPU index only once")
    return ids


def _evaluation_gpus(value):
    if value is None:
        return None
    return [] if value == 'after-training' else _gpu_ids(value)


def cmd_train(args):
    from ..training import experiment as exp
    if args.action == "prepare":
        require(args.config, "Provide the experiment settings with --config FILE")
        _print({"experiment": str(exp.prepare(read(args.config), _providers(args.providers)))})
        return
    require(args.experiment, f"aw train {args.action} requires an experiment ID")
    root = exp.output_root({}) / args.experiment
    if args.action == "status":
        latest = exp.latest_state(root)
        _print({"checkpoints": exp.epoch_checkpoints(root),
                "latest_state": str(latest[1]) if latest else None,
                "report": str(root / "report/index.html")})
        return
    gpus = _gpu_ids(args.gpus)
    providers = _providers(args.providers)
    if args.action == "cache":
        exp.cache(root, providers, gpus)
        _print({"cached": str(root)})
        return
    resume = None
    if args.action == "resume":
        latest = exp.latest_state(root)
        require(latest, "No complete epoch-boundary state to resume")
        resume = latest[1]
    _print(exp.train(root, gpus, epochs=args.epochs, resume=resume, dry_run=args.dry_run,
                     providers=providers, evaluation_gpus=_evaluation_gpus(args.evaluation_gpus)))


def cmd_eval(args):
    from ..training import evaluation, experiment as exp
    root = exp.output_root({}) / args.experiment
    if args.action == "plan":
        testset = read(args.testset)
        _print(evaluation.plan(root, testset, policy=testset["policy"], include_base=args.include_base))
    elif args.action == "work":
        _print({"completed": evaluation.work(root, _providers(args.providers), limit=args.limit)})
    elif args.action == "review":
        _print({"reviewed": evaluation.review(root, read(args.testset), _providers(args.providers)["agents"],
                                              limit=args.limit)})
    elif args.action == "rank":
        _print(evaluation.rank(root, read(args.testset)))
    else:
        _print(evaluation.status(root))


def cmd_controller(args):
    from ..controller import Controller, create
    from ..controller import serve as S
    if args.action == "create":
        require(args.spec, "Provide the controller settings with --spec FILE")
        spec = read(args.spec)
        lanes_file = args.lanes or spec.get("lanes_file")
        require(lanes_file or spec.get("lanes"), "Give the lanes: --lanes FILE, or lanes_file / lanes in the spec")
        lanes = read(_repo_path(lanes_file))["lanes"] if lanes_file else spec["lanes"]
        # A fixture spec reads no provider configuration at all (no keys, no model paths).
        providers = {} if spec.get("fixture") else _providers(args.providers)
        agents = spec.get("agents") or providers.get("agents", {})
        root = create(args.controller, members=spec["members"], lanes=lanes, resources=spec.get("resources"),
                      agents=agents, providers={k: v for k, v in providers.items() if k != "agents"},
                      providers_path=args.providers)
        _print({"controller": str(root)})
        return
    controller = Controller(args.controller)
    if args.action == "serve":
        _print(S.serve(controller, idle_exit=args.idle_exit))
    elif args.action == "status":
        _print(controller.status())
    elif args.action == "stop":
        _print(S.stop(controller, actor=args.actor, reason=args.reason))
    elif args.action == "release":
        _print(S.release(controller, args.case, actor=args.actor, evidence=args.evidence))
    elif args.action == "lift-brake":
        _print(controller.lift_review_failure_brake(actor=args.actor, reason=args.reason))
    elif args.action == "handoff":
        _print({"controller": str(S.handoff(controller, args.to, actor=args.actor, reason=args.reason))})


def _repo_path(value):
    path = Path(value)
    return path if path.is_absolute() else repo_root() / path


def cmd_workspace(args):
    from ..core import workspace as W
    if args.action == "create":
        target = W.create(args.commit, path=args.path)
        _print({"checkout": str(target), "commit": W.head(Path(target)) if not args.path else args.commit})
    elif args.action == "inventory":
        _print(W.inventory())
    else:
        _print(W.reclaim(args.commit, path=args.path, all_free=args.all_free, force=args.force))


def cmd_reference(args):
    from ..workflows.video import references as R
    if args.action == "list":
        _print([R.summary(e) | {"valid": not R.check(e)} for e in R.entries(args.scene)])
    elif args.action == "index":
        require(args.scene, "index needs --scene")
        _print(R.index(args.scene))
    elif args.action == "show":
        require(args.entry, "show needs an ENTRY id")
        entry = R.get(args.entry, scene_id=args.scene)
        _print({**entry, "problems": R.check(entry)})
    else:
        from ..core.paths import runs_root
        run = Path(args.run) if Path(args.run).is_absolute() else runs_root() / args.run
        defect = None
        if args.defect_error_type:
            require(args.defect_structure, "a defect index needs --defect-structure (the place the reviewer named)")
            defect = {"error_type": args.defect_error_type, "structure": args.defect_structure,
                      "check": args.defect_check}
        _print(R.summary(R.add(run, call_id=args.call, review=args.review, kind=args.kind, covers=args.covers,
                               entities=args.entities, actor=args.actor, purpose=args.purpose, frame=args.frame,
                               view_label=args.view, crop_image=args.crop_image,
                               crop_box=args.crop_box, scoped_review=args.scoped_review, defect=defect)))


def cmd_proposal(args):
    from ..review.experience import promotion as P
    if args.action == "generate":
        _print(P.propose(args.config))
    elif args.action == "list":
        _print([P.summary(r) for r in P.entries()])
    elif args.action == "show":
        require(args.proposal, "show needs a PROPOSAL id")
        record = P.get(args.proposal)
        print(record["target"]["diff"], file=sys.stderr)
        _print(record)
    elif args.action == "playbook":
        require(args.scene, "playbook needs --scene")
        _print(P.playbook(args.scene))
    else:
        require(args.proposal and args.actor and args.evidence and args.sha256,
                f"{args.action} needs PROPOSAL, --actor, --evidence (the actual answer) and --sha256 (from show)")
        _print(P.decide(args.proposal, args.action.upper(), actor=args.actor, evidence=args.evidence,
                        shown_sha256=args.sha256))


def cmd_agent(args):
    from .doctor import agent_probe
    _print(agent_probe(_providers(args.providers), args.role))


def _decision_options(parser):
    parser.add_argument("--decision", choices=("APPROVE", "REJECT"))
    parser.add_argument("--actor")
    parser.add_argument("--evidence")


def _register_doctor(sub):
    d = sub.add_parser("doctor", help="check the setup offline")
    d.add_argument("--agents", action="store_true")
    d.add_argument("--verify-weights", action="store_true", help="hash every H3 file against the packaged H3 weights lock")
    d.set_defaults(func=cmd_doctor)


def _register_inspection(sub):
    rv = sub.add_parser("review", help="inspect or calibrate review policies")
    rv.add_argument("action", choices=("policy", "list", "calibration"))
    rv.add_argument("scene", nargs="?", help="omit for the base policy or offline calibration")
    rv.add_argument("--profile")
    rv.add_argument("--cases", type=Path, help="calibration: custom JSON case folder (default: bundled policy checks)")
    rv.set_defaults(func=cmd_review)

    s = sub.add_parser("scene", help="inspect scenes and manage review instructions")
    s.add_argument("action", choices=("list", "inspect", "golden", "clarify"))
    s.add_argument("scene", nargs="?")
    s.add_argument("--text", help="clarify: the remark rewritten as a standing English instruction to the reviewer")
    s.add_argument("--actor", help="clarify: who said it")
    s.add_argument("--gate", help="clarify: where it was said, e.g. RUN:pilot")
    s.add_argument("--stages", help="clarify: IMAGE,VIDEO (default both)")
    s.add_argument("--profile", help="clarify: limit it to one review profile")
    s.set_defaults(func=cmd_scene)


def _register_world_and_round(sub):
    rd = sub.add_parser("round", help="run or resume the full workflow from a photo")
    rd.add_argument("action", choices=("create", "continue", "configure-proxies", "configure-proxy-agents", "configure-proxy-workers", "authorize-video", "advance", "status", "report", "present", "decide", "authorize"))
    rd.add_argument("round")
    rd.add_argument("--config", type=Path, help="Round settings (create defaults to configs/round.json)")
    rd.add_argument("--image", type=Path, help="create: use this input image instead of world.image")
    rd.add_argument("--workers", type=int, help="total proxy builder workers across A/B routes")
    rd.add_argument("--gate", choices=("preview", "select"))
    _decision_options(rd)
    rd.add_argument("--selection", type=int, help="selected epoch (default: the ranking's best)")
    rd.add_argument("--gpus")
    rd.add_argument("--evaluation-gpus", help="explicit separate GPUs, or after-training")
    rd.add_argument("--slots", help="GPU slots for production, e.g. gpu:3,gpu:4")
    rd.set_defaults(func=cmd_round)

    w = sub.add_parser("world", help="build a scene package from one image or prompt")
    w.add_argument("action", choices=("create", "advance", "status", "present", "decide", "promote", "prune",
                                      "verify", "authorize", "serve", "configure-npcs"))
    w.add_argument("build")
    w.add_argument('--npc-request',type=Path,help='create/configure-npcs: explicit role choices and actual operator evidence')
    w.add_argument("--scene-id")
    w.add_argument("--image", type=Path)
    w.add_argument("--prompt", help="text, or a JSON file with environment/style/subject/camera")
    w.add_argument("--notes")
    w.add_argument("--feedback-file", type=Path, help="import revision-bound human visual feedback JSON")
    w.add_argument("--actor")
    w.add_argument("--evidence", help="authorize: the operator's actual words granting the extra rounds")
    w.add_argument("--rounds", type=int, default=1, help="authorize: how many extra BUILD rounds")
    w.add_argument("--calls", type=int, help="authorize: exact additional charged BUILD calls, including failures")
    w.add_argument("--port", type=int, default=8765, help="serve: local preview port")
    w.add_argument("--bind", default="127.0.0.1", help="serve: local preview bind address")
    w.add_argument("--revision", action="append", help="prune only these revisions (all checks must hold)")
    w.add_argument("--dry-run", action="store_true")
    w.set_defaults(func=cmd_world)


def _register_design(sub):
    dg = sub.add_parser("design", help="plan training and evaluation cases")
    dg.add_argument("scene")
    dg.add_argument("--train", type=int, required=True)
    dg.add_argument("--test", type=int, default=20)
    dg.add_argument("--seed", type=int, default=42)
    dg.add_argument("--prefix")
    dg.add_argument("--gt-start", type=float, default=None,
                    help="fraction of cases whose first frame is the GT camera (default 0.4 when the world has one)")
    dg.add_argument("--out", type=Path, required=True)
    dg.set_defaults(func=cmd_design)


def _register_training(sub):
    ds = sub.add_parser("dataset", help="assemble a dataset from reviewed pairs")
    ds.add_argument("action", choices=("assemble",))
    ds.add_argument("--spec", type=Path)
    ds.set_defaults(func=cmd_dataset)

    t = sub.add_parser("train", help="train or resume a LoRA")
    t.add_argument("action", choices=("prepare", "cache", "start", "resume", "status"))
    t.add_argument("experiment", nargs="?")
    t.add_argument("--config", type=Path, help="prepare: experiment settings, e.g. configs/standalone/training.json")
    t.add_argument("--gpus", help="allocated local GPU indices, separated by commas")
    t.add_argument("--evaluation-gpus", help="explicit separate GPUs, or after-training; ask user before assigning")
    t.add_argument("--epochs", type=int)
    t.add_argument("--dry-run", action="store_true")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="evaluate and rank checkpoints")
    e.add_argument("action", choices=("plan", "work", "review", "rank", "status"))
    e.add_argument("experiment")
    e.add_argument("--testset", type=Path)
    e.add_argument("--include-base", action="store_true")
    e.add_argument("--limit", type=int)
    e.set_defaults(func=cmd_eval)


def _register_controller(sub):
    c = sub.add_parser("controller", help="schedule workers across production runs")
    c.add_argument("action", choices=("create", "serve", "status", "stop", "release", "lift-brake", "handoff"))
    c.add_argument("controller")
    c.add_argument("--spec", type=Path, help="create: members + resources (configs/standalone/controller.json)")
    c.add_argument("--lanes", help="create: override the controller lanes with a JSON file")
    c.add_argument("--idle-exit", type=float, default=30.0, help="serve: exit after this long with no work")
    c.add_argument("--case", help="release: RUN/CASE whose hold is lifted after reconciliation")
    c.add_argument("--to", help="handoff: id of the new controller")
    c.add_argument("--actor")
    c.add_argument("--reason")
    c.add_argument("--evidence")
    c.set_defaults(func=cmd_controller)

    w = sub.add_parser("workspace", help="manage isolated execution checkouts")
    w.add_argument("action", choices=("create", "inventory", "reclaim"))
    w.add_argument("--commit")
    w.add_argument("--path")
    w.add_argument("--all-free", action="store_true")
    w.add_argument("--force", action="store_true")
    w.set_defaults(func=cmd_workspace)


def _register_references(sub):
    rf = sub.add_parser("reference", help="manage approved reference images")
    rf.add_argument("action", choices=("list", "index", "add", "show"))
    rf.add_argument("entry", nargs="?", help="show: the entry id")
    rf.add_argument("--scene", help="list/index/show: only this scene (index requires it)")
    rf.add_argument("--run", help="add: the run holding the IMAGE call and its review")
    rf.add_argument("--call", help="add: the IMAGE call id (calls/<id>/)")
    rf.add_argument("--review", help="add: the whole-image IMAGE review token")
    rf.add_argument("--kind", help="add: structure | layout | opening_exterior | material | state")
    rf.add_argument("--purpose", help="add: region | opening_view | defect_region (default: the request's purpose)")
    rf.add_argument("--covers", nargs="+", help="add: structures/regions shown")
    rf.add_argument("--entities", nargs="+", help="add: world entities included in the image")
    rf.add_argument("--frame", type=int, help="add: source proxy frame (default: the request's frame)")
    rf.add_argument("--view", help="add: a short view label")
    rf.add_argument("--crop-image", help="add: a rectangular crop of the image (needs --crop-box, --scoped-review)")
    rf.add_argument("--crop-box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    rf.add_argument("--scoped-review", help="add: the scoped review token of the crop")
    rf.add_argument("--defect-error-type", help="add: index the image under this reviewer error type")
    rf.add_argument("--defect-structure", help="add: the structure/place the defect is about")
    rf.add_argument("--defect-check", help="add: the failing review check of that defect")
    rf.add_argument("--actor")
    rf.set_defaults(func=cmd_reference)

    pr = sub.add_parser("proposal", help="review proposed changes to generation rules")
    pr.add_argument("action", choices=("generate", "list", "show", "approve", "reject", "playbook"))
    pr.add_argument("proposal", nargs="?", help="show/approve/reject: the proposal id")
    pr.add_argument("--config", type=Path, help="generate: promotion config (default aura/assets/configs/experience-promotion.json)")
    pr.add_argument("--scene", help="playbook: draft for this scene from approved proposals")
    pr.add_argument("--actor")
    pr.add_argument("--evidence", help="approve/reject: the actual answer text")
    pr.add_argument("--sha256", help="approve/reject: the proposal sha256 printed by show")
    pr.set_defaults(func=cmd_proposal)

    a = sub.add_parser("agent", help="send a live probe to an agent")
    a.add_argument("action", choices=("probe",))
    a.add_argument("--role", default="reviewer")
    a.set_defaults(func=cmd_agent)


def parser():
    prog = "aura" if Path(sys.argv[0]).name == "aura" else "aw"
    p = argparse.ArgumentParser(prog=prog, description="Build a 3D world from a photo and train a video model.")
    p.add_argument("--providers", type=Path, default=config_path("providers.json"), help="Provider settings (default configs/providers.json)")
    sub = p.add_subparsers(title="commands", dest="command", metavar="COMMAND", required=True)
    from .batch import register as register_batch
    from .inference import register as register_inference
    from .pilot import register as register_pilot
    from .report import register as register_report
    from .run import register as register_run

    _register_doctor(sub)
    _register_world_and_round(sub)
    _register_design(sub)
    register_batch(sub)
    register_pilot(sub)
    register_run(sub)
    _register_training(sub)
    register_inference(sub)
    register_report(sub)

    _register_inspection(sub)
    _register_controller(sub)
    _register_references(sub)
    p.epilog = f"Start with {prog} round create NAME --image PHOTO, then run {prog} round advance NAME."
    return p


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if not arguments:
        parser().print_help()
        return 0
    args = parser().parse_args(arguments)
    try:
        args.func(args)
    except (HarnessError, json.JSONDecodeError, FileNotFoundError) as error:
        if argv is not None:
            raise
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
