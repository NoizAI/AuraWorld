"""CLI presentation commands. They do not dispatch agents, providers or training."""
from pathlib import Path

from ..core import read, require
from ..core.paths import scenes_root
from ..reporting import hub


def register(subparsers):
    parser = subparsers.add_parser('report', help='browse scene previews and results')
    parser.add_argument('action', choices=('build', 'publish', 'preview', 'serve'))
    parser.add_argument('--root', type=Path, help='report directory (defaults to WORLDHARNESS_REPORT, then report/ under the output root)')
    parser.add_argument('--scene')
    parser.add_argument('--stage', choices=tuple(hub.STAGES))
    parser.add_argument('--id', dest='entry_id')
    parser.add_argument('--page', type=Path)
    parser.add_argument('--workflow', type=Path, help='existing proxy batch or video session; render a presentation copy')
    parser.add_argument('--collection', type=Path, help='fixed selection of run cases to refresh as one video batch')
    parser.add_argument('--title')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--scene-source', type=Path)
    parser.add_argument('--superseded-by', help='current scene ID replacing this archived scene package in navigation')
    parser.add_argument('--asset-root', type=Path)
    parser.add_argument('--status', default='')
    parser.add_argument('--port', type=int, default=18760)
    parser.add_argument('--bind', default='127.0.0.1')
    parser.set_defaults(func=command)


def command(args):
    from . import _print
    root = (args.root or hub.report_root()).resolve()
    if args.action == 'build':
        _print({'report': str(hub.build(root))})
    elif args.action == 'publish':
        require(args.scene and args.stage and args.entry_id,
                'publish needs --scene, --stage and --id')
        require(sum(bool(value) for value in (args.page, args.workflow, args.collection)) == 1,
                'publish needs exactly one of --page, --workflow or --collection')
        if args.collection:
            from ..reporting.video_collection import publish
            require(args.stage in ('video-trial', 'video-batch'), '--collection publishes a video stage')
            require(read(args.collection)['scene_id'] == args.scene, 'Collection belongs to another scene')
            _print({'page': str(publish(args.collection, root=root, entry_id=args.entry_id, title=args.title, stage=args.stage))})
            return
        source = args.page
        reference = args.reference
        metadata = {}
        if args.workflow:
            from ..core import identifier
            identifier(args.scene); identifier(args.entry_id)
            source = root / '_sources' / args.scene / args.stage / args.entry_id / 'index.html'
            if args.stage.startswith('proxy-'):
                from ..workflows.proxy import Batch
                from ..workflows.proxy.page import publication, write_page
                batch = Batch(args.workflow)
                require(batch.scene.id == args.scene, 'Workflow belongs to another scene')
                write_page(batch, out=source, publish=False)
                metadata = publication(batch)
                reference = reference or batch.scene.photograph
            else:
                require(args.stage.startswith('video-'), '--workflow supports proxy/video stages')
                from ..workflows.pilot import PilotSession
                from ..reporting.video_collection import publish_session
                session = PilotSession(args.workflow)
                pages = publish_session(session, root=root, scene_id=args.scene, stage=args.stage,
                                        entry_id=args.entry_id, title=args.title)
                require(bool(pages), 'Workflow has no cases for this scene')
                _print({'page': str(pages[0])})
                return
        _print({'page': str(hub.register(args.scene, args.stage, args.entry_id, source,
            title=args.title, reference=reference, root=root,
            asset_root=args.asset_root, scene_source=args.scene_source, superseded_by=args.superseded_by,
            **{**metadata, 'status': args.status or metadata.get('status', '')}))})
    elif args.action == 'preview':
        require(args.scene, 'preview needs --scene')
        from ..scene import load
        from ..workflows.world.visual_preview import publish_scene
        path = Path(args.scene)
        scene = load(path if path.is_dir() else scenes_root() / args.scene, with_module=False)
        _print({'page': str(publish_scene(scene, root=root))})
    else:
        from ..reporting.hub_server import server
        from ..workflows.world.live_npcs import SceneNPCs
        hub.build(root)
        streams = {}
        def callbacks(sid):
            scene = read(root / 'catalog.json')['scenes'].get(sid, {})
            if not scene.get('source'):
                return None
            key = (scene['source'], scene.get('source_digest'), scene.get('source_revision', sid))
            if sid not in streams or streams[sid][0] != key:
                streams[sid] = (key, SceneNPCs(scene['source'], expected=key[1], revision=key[2]))
            return streams[sid][1].chunk
        with server(root, host=args.bind, port=args.port, state_handlers=callbacks) as http:
            print(f'Report hub: http://{args.bind}:{http.server_port}/', flush=True)
            http.serve_forever()
