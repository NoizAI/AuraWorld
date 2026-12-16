"""Create and advance independent proxy batches."""
import argparse
from pathlib import Path

from ..core import read, require
from . import _decision_options, _print, _progress, _providers


def batch_agents(providers: dict, settings_path=None) -> dict:
    """Use configured role profiles; scene building inherits the builder settings.

    An explicit role-settings file takes precedence.
    """
    if settings_path:
        return read(settings_path)
    from ..workflows.rounds.automation import proxy_agents
    return proxy_agents(providers["agents"])


def cmd_proxy_batch(args):
    from ..workflows.proxy import Batch, batches_root, create
    if args.proxy_builder_workers is not None:
        require(args.action in ("create", "build-workers"),
                "Use create or build-workers to set --proxy-builder-workers")
    if args.action == "create":
        builder = read(args.proxy_builder_config) if args.proxy_builder_config else {}
        if args.proxy_builder_workers is not None:
            builder["workers"] = args.proxy_builder_workers
        root = create(args.batch, scene=args.scene, count=args.count, environment=args.environment, seed=args.seed,
                      ratios=read(args.ratios) if args.ratios else None, frames=args.frames,
                      authorization={"actor": args.actor, "evidence": args.evidence or ""},
                      render_workers=args.render_workers,
                      ambient_scene_motion=getattr(args, "ambient_scene_motion", False),
                      required_routes=getattr(args, "required_route", None),
                      subject_profiles=read(args.subject_profiles) if args.subject_profiles else None,
                      slot_requirements=read(args.slot_requirements) if args.slot_requirements else None,
                      planning_notes=args.planning_notes or "",coverage_scope=args.coverage_scope,npc_seed=args.npc_seed,
                      planning_mode=args.planning_mode,plan_chunk=args.plan_chunk,compile_workers=args.compile_workers,
                      render_backend=args.render_backend,render_capture=args.render_capture,execution_mode=args.execution_mode,
                      proxy_builder=builder,
                      budgets={name:getattr(args,name) for name in ("builder_calls","max_build_rounds")
                               if hasattr(args,name)},
                      split=args.split, exclude_batches=args.exclude_training_batch,
                      production=None if args.standalone or args.split == "test" else {'train': args.production_train_count,
                                                               'test': args.production_test_count})
        _print({"batch": str(root)})
        return
    batch = Batch(batches_root() / args.batch)
    if args.action == "advance":
        providers = _providers(args.providers)
        with _progress(batch.root):
            status = batch.advance(agents=batch_agents(providers, args.agent_settings), providers=providers)
        _print(status)
    elif args.action == "decide":
        decision = batch.decide(decision=args.decision, actor=args.actor, evidence=args.evidence or "")
        if args.decision == 'APPROVE' and batch.config.get('production'):
            providers = _providers(args.providers)
            batch.advance(agents=batch_agents(providers, args.agent_settings), providers=providers)
        _print({"decision": str(decision), "status": batch.status()})
    elif args.action == 'remember-actions':
        _print(batch.remember_actions())
    elif args.action == 'actions':
        from ..workflows.proxy import actions
        _print(actions.choices(batch, batch.config['slots']))
    elif args.action == 'resume-build':
        from ..workflows.proxy.proxy_builder import resume_failed
        resume_failed(batch,args.case,actor=args.actor,reason=args.evidence or '')
        _print(batch.status())
    elif args.action == 'settle-repair':
        _print({'settlement': str(batch.settle_failed_repair(args.assignment,
            actor=args.actor, reason=args.evidence or ''))})
    elif args.action == 'build-workers':
        from ..workflows.proxy.proxy_builder import configure_workers
        _print({'amendment': str(configure_workers(batch, args.proxy_builder_workers,
            actor=args.actor, reason=args.evidence or ''))})
    else:
        _print(batch.status())


def _optional_limit(value):
    return None if value == "unlimited" else int(value)


def register(sub):
    pb = sub.add_parser("proxy-batch", help="produce a standalone batch of proxies")
    pb.add_argument("action", choices=("create", "advance", "status", "decide", "remember-actions", "actions", "resume-build", "build-workers", "settle-repair"))
    pb.add_argument('--assignment', help='settle-repair: failed repair assignment path relative to the batch')
    pb.add_argument("batch")
    pb.add_argument('--case',action='append',help='Case ID for resuming a definite construction failure; repeat as needed')
    pb.add_argument("--scene", help="scene package (output/scenes/<id> or a READY build's revision scene)")
    pb.add_argument("--count", type=int, help="default: 10 pilot proxies, or 20 standalone test proxies")
    pb.add_argument('--split', choices=('train', 'test'), default='train')
    pb.add_argument('--exclude-training-batch', action='append', type=Path,
                    help='Standalone test planning: exclude this training proxy batch; repeat for multiple batches')
    pb.add_argument('--production-train-count', type=int, default=200, help='Training proxies after pilot approval (default 200)')
    pb.add_argument('--production-test-count', type=int, default=20)
    pb.add_argument('--standalone', action='store_true', help='Produce this batch only, without approved-pilot followup')
    pb.add_argument("--environment", choices=("outdoor", "indoor"), default="outdoor")
    pb.add_argument("--seed", type=int, default=0)
    pb.add_argument("--frames", type=int, help="override the scene's proxy frame count (192 = 8 s at 24 fps)")
    pb.add_argument("--ratios", type=Path, help="JSON overrides of the content / viewpoint / gt_start / speed shares")
    pb.add_argument('--render-workers',type=lambda value: 'auto' if value=='auto' else int(value),default='auto',
                    help='auto sizes renderer concurrency by available CPU/memory; or set a positive count')
    pb.add_argument('--execution-mode',choices=('staged','pipeline'),default='staged',
                    help='finish batch compilation before rendering, or overlap per-case work with final batch checks')
    pb.add_argument('--compile-workers',type=lambda value: 'auto' if value == 'auto' else int(value),default='auto',
                    help='auto sizes independent compilation by available CPU/memory and jobs; or set a positive count')
    pb.add_argument('--planning-mode',choices=('hybrid','whole_batch'),default='hybrid',
                    help='sample simple cases and plan complex cases, or plan every slot with the model')
    pb.add_argument('--plan-chunk',type=int,help='hybrid complex-case chunk size, with a shared batch overview')
    pb.add_argument('--render-backend',choices=('threejs','pybullet'),
                    help='explicit renderer override; pybullet uses geometric proxy materials, no silent fallback')
    pb.add_argument('--render-capture',choices=('canvas','raw'),help='page pixel transfer; frozen in batch configuration')
    pb.add_argument("--ambient-scene-motion", action="store_true",
                    help="gently move declared existing animal assemblies in every clip")
    pb.add_argument("--subject-profiles", type=Path, help="JSON identity profiles keyed by exact subject category")
    pb.add_argument("--slot-requirements", type=Path, help="JSON per-slot behavior, route and camera-speed requirements")
    pb.add_argument("--planning-notes", help="batch-specific planning requirements, frozen before any call")
    pb.add_argument('--coverage-scope',choices=('scene',),default='scene',help='Scene production; dedicated NPC observation batches are disabled')
    pb.add_argument('--npc-seed',type=int,help='explicit NPC world episode seed; independent of planner sampling seed')
    pb.add_argument("--required-route", action="append",
                    help="route id that this batch must cover; repeat for multiple destinations")
    pb.add_argument("--builder-calls", type=_optional_limit, default=argparse.SUPPRESS,
                    help="scene capability calls: unlimited by default; zero disables; or set a count")
    pb.add_argument("--max-build-rounds", type=_optional_limit, default=argparse.SUPPRESS,
                    help="scene construction rounds: unlimited by default; or set a count")
    pb.add_argument("--proxy-builder-config", type=Path, help="Construction policy overrides, frozen at batch creation")
    pb.add_argument('--proxy-builder-workers', type=int, help='Set builder concurrency at creation or change it with build-workers')
    pb.add_argument("--agent-settings", type=Path, help="JSON with planner, proxy_builder, subject_builder and scene_builder profiles")
    _decision_options(pb)
    pb.set_defaults(func=cmd_proxy_batch)
