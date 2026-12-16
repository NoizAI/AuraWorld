"""CLI for selected-proxy production pilots with explicitly configured role transports."""
from pathlib import Path

from ..core import read, require


def register(subparsers):
    parser = subparsers.add_parser("pilot", help="try video production on selected proxies")
    parser.add_argument("action", choices=("create", "run", "status", "report", "authorize", "handoff"))
    parser.add_argument("session")
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--agent-settings", type=Path)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--slots", nargs="+")
    parser.add_argument("--actor")
    parser.add_argument("--evidence")
    parser.add_argument("--execution")
    parser.set_defaults(func=command)


def command(args):
    from . import _print
    from ..workflows.pilot import PilotSession, create
    from ..providers import load
    if args.action == "create":
        require(args.spec, "create needs --spec")
        spec = read(args.spec)
        providers = load(args.providers)
        supplied = spec.pop("agents", {})
        agents = providers.get("agents", {})
        settings_path = args.agent_settings
        if settings_path is not None:
            require(settings_path.is_file(), f"Agent settings not found: {settings_path}")
            shared = read(settings_path)
            # Shared runtime configuration; builders' role/tool policies are not imported.
            base = {k: v for k, v in shared.items() if k not in ("roles", "builder_loop")}
            defaults = {"reviewer": {"timeout_seconds": 600, "max_turns": 8},
                        "proposer": {"timeout_seconds": 300, "max_turns": 6}}
            agents = {role: {**agents.get(role, {}), **base, **defaults[role],
                      **shared.get("roles", {}).get(role, {}), **supplied.get(role, {})}
                      for role in ("reviewer", "proposer")}
        else:
            agents = {role: {**agents.get(role, {}), **supplied.get(role, {})} for role in ("reviewer", "proposer")}
        root = create(args.session, providers=providers, agents=agents, **spec)
        session = PilotSession(root)
        session.report()
        _print(session.status())
        return
    session = PilotSession(args.session)
    if args.action == "run":
        _print(session.run(max_seconds=args.max_seconds))
    elif args.action == "authorize":
        session.authorize(slots=args.slots, actor=args.actor, evidence=args.evidence)
        _print(session.status())
    elif args.action == "handoff":
        require(args.spec and args.execution, "handoff needs --spec and --execution")
        _print({"execution": str(session.handoff(args.execution, actor=args.actor, evidence=args.evidence,
                                                **read(args.spec)))})
    elif args.action == "report":
        _print({"report": str(session.report())})
    else:
        _print(session.status())
