"""Public inference commands. Provider settings stay outside world exports."""
from pathlib import Path


def register(sub):
    parser = sub.add_parser('inference', help='explore a trained world and render video')
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('export', 'init', 'bind', 'serve', 'step', 'proxy', 'render', 'adopt', 'status', 'history', 'inspect'):
        p = actions.add_parser(action)
        p.set_defaults(func=run)
        if action != 'export':
            p.add_argument('session')
        if action in ('export', 'init'):
            src = p.add_mutually_exclusive_group(required=True)
            src.add_argument('--scene', help='Scene ID or package path')
            if action == 'export':
                src.add_argument('--round', dest='round_id')
                p.add_argument('--output', type=Path, required=True)
            else:
                src.add_argument('--world', type=Path)
            p.add_argument('--lora', type=Path)
        if action == 'bind':
            p.add_argument('--lora', type=Path, required=True, help='Add a trained adapter to a proxy-only session')
        if action in ('step', 'proxy'):
            p.add_argument('--from', dest='parent', help='initial or a saved take (default current head)')
            p.add_argument('--prompt', required=True)
            p.add_argument('--subject', action='append', default=[], metavar='ID=IMAGE')
            p.add_argument('--actor', dest='subject_id', metavar='ID', help='Person to control in this take')
            p.add_argument('--fixed-camera', action='store_true', help='Disable automatic panning for direct walks')
            p.add_argument('--camera-cut', action='store_true')
            p.add_argument('--advance', type=float, default=0, metavar='SECONDS', help='Skip simulated time before this take')
            p.add_argument('--builder', action='store_true', help='Send even simple commands to the inference planner')
        if action in ('render', 'adopt', 'inspect'):
            p.add_argument('--step', required=action != 'inspect')
        if action in ('render', 'step', 'proxy'):
            p.add_argument('--seed', type=int)
        if action in ('render', 'step', 'serve'):
            p.add_argument('--gpu', help='GPU assigned to the H3 worker')
        if action == 'serve':
            p.add_argument('--scene', help='Expected scene ID for this session or training round')
            p.add_argument('--round', dest='round_id', help='Completed round ID or directory with the selected LoRA')
            p.add_argument('--port', type=int, default=8765)


def run(args):
    from ..core import HarnessError
    try:
        return _run(args)
    except (OSError, ValueError) as exc:
        raise HarnessError(str(exc)) from exc


def _run(args):
    from . import _print
    from ..core import identifier, require
    from ..inference import runtime, package
    action = args.action
    if action == 'export':
        return _print({'world': package.export_world(args.output, round_id=args.round_id,
                                                     scene=args.scene, lora=args.lora)})
    if action == 'init':
        return _print(runtime.create(args.session, world=args.world, scene=args.scene, lora=args.lora).status())
    if action == 'serve':
        from ..inference.server import serve
        session = runtime.studio(args.session, args.scene, args.round_id)
        return serve(session, args.port, args.providers, args.gpu)
    session = runtime.Session(args.session)
    if action == 'bind':
        return _print(session.bind(args.lora))
    if action == 'status':
        return _print(session.status())
    if action == 'history':
        return _print(session.status()['history'])
    if action == 'inspect':
        return _print(session.snapshot(args.step))
    options = {key: getattr(args, key) for key in ('parent', 'step', 'prompt', 'seed', 'gpu', 'camera_cut', 'advance', 'builder')
               if hasattr(args, key)}
    if getattr(args, 'subject_id', None):
        options['subject'] = identifier(args.subject_id)
    if getattr(args, 'fixed_camera', False):
        options['fixed_camera'] = True
    identities = {}
    for value in getattr(args, 'subject', []):
        sid, _, path = value.partition('=')
        require(path and identifier(sid) not in identities, 'Use unique --subject ID=IMAGE values')
        identities[sid] = Path(path)
    row = session.execute(action, providers=args.providers, identities=identities, **options)
    _print({**row, 'folder': session.root / 'steps' / row['id']})
