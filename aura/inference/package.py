"""Portable scene, calibrated actions and optional trained H3 adapter."""
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .. import scene as scenes
from ..contracts.conditioning import CONTRACT
from ..core import HarnessError, artifact, identifier, read, require, seal, sealed, verify, write, write_new
from ..core.paths import rounds_root
from ..scene.events import local_asset
from ..workflows.proxy import actions, library

SCHEMA = 'worldharness-inference-world-v1'


def profiles(scene):
    name = (scene.spec.get('proxy_production') or {}).get('subject_profiles')
    if not name:
        return {}
    return {library.category_key(k): {**p, 'reference': artifact(local_asset(scene.root, p['reference']))}
            for k, p in read(local_asset(scene.root, name)).items()}


def _run_scene(path, expected):
    run = sealed(read(path))
    require(run.get('mode') != 'fixture', 'Fixture training cannot supply a renderer')
    require(not expected or run['scene']['scene_id'] == expected, 'Training run belongs to another scene')
    for binding in run['scene']['files'].values():
        verify(binding, path.parent)
    return path.parent / 'inputs/scene'


def selection(round_id):
    """Resolve the approved checkpoint of this round, independent of its parent adapter."""
    root = Path(round_id)
    if not root.is_dir():
        root = rounds_root() / identifier(str(round_id))
    if (root / 'feedback.json').exists():
        row = sealed(read(root / 'feedback.json'))
        require(row['schema'] == 'worldharness-round-feedback-v1', 'Unknown feedback schema')
        require(row.get('renderer_lora'), 'No trained checkpoint selected. Use --scene for proxy-only inference.')
        scene = row['scene']
        if row.get('train_cases'):
            run = Path(row['train_cases'][0]).parents[2] / 'run.json'
            scene = _run_scene(run, scene if '/' not in scene else None)
        return scene, row['renderer_lora'], {'round': row['round'], 'epoch': row['selected_epoch'],
                                              'selection': 'feedback', 'sha256': row['sha256']}

    # selection.json identifies the *parent* checkpoint. Use this round's final ranking.
    require((root / 'continuation.json').is_file(), 'Expected round feedback or a completed continuation')
    config = sealed(read(root / 'continuation.json'))
    require(config['schema'] == 'worldharness-continuation-v1' and config.get('mode') != 'fixture',
            'Expected a production continuation')
    state = read(root / 'state.json')
    require(state['stage'] == 'DONE' and state.get('ranking'), 'Finish training and evaluation first')
    ranking = sealed(read(verify(state['ranking'])))
    gate = state.get('gates', {}).get('select')
    if gate:
        require(gate.get('record'), 'Checkpoint selection is awaiting approval')
        decision = sealed(read(verify(gate['record'], root)))
        shown = sealed(read(verify(decision['presentation'], root)))
        require(decision['gate'] == 'select' and decision['decision'] == 'APPROVE' and
                shown['rows'][-1]['sha256'] == ranking['sha256'], 'No approved selection for this ranking')
        epoch = decision['selection']
    else:
        epoch = ranking['selection']['epoch']
    row = next((r for r in ranking['epochs'] if r['epoch'] == epoch and r['complete']), None)
    require(row and row['checkpoint'] and row.get('checkpoint_sha256'), 'No trained checkpoint selected')
    scene = _run_scene(verify(config['first_run']), config['scene_id'])
    adapter = {'path': row['checkpoint'], 'sha256': row['checkpoint_sha256']}
    return scene, adapter, {'round': config['id'], 'epoch': epoch, 'selection': 'gate' if gate else 'ranking',
                            'sha256': decision['sha256'] if gate else ranking['sha256']}


def _check_adapter(path):
    # Read only tensor metadata. Fixture training also writes files named *.safetensors.
    try:
        from safetensors import safe_open, SafetensorError
    except ImportError as exc:
        raise HarnessError('Install safetensors to validate a trained LoRA') from exc
    require(path.suffix == '.safetensors' and path.is_file(), 'Expected a trained .safetensors LoRA')
    try:
        with safe_open(path, framework='numpy') as adapter:
            keys = set(adapter.keys())
            down = {k.removesuffix('.lora_down.weight') for k in keys if k.endswith('.lora_down.weight')}
            up = {k.removesuffix('.lora_up.weight') for k in keys if k.endswith('.lora_up.weight')}
            require(down and down == up, 'Missing paired H3 LoRA tensors')
            for key in down:
                left = adapter.get_slice(key + '.lora_down.weight').get_shape()
                right = adapter.get_slice(key + '.lora_up.weight').get_shape()
                require(len(left) >= 2 and len(right) >= 2 and left[0] == right[1] > 0,
                        'Incompatible H3 LoRA tensor ranks')
    except SafetensorError as exc:
        raise HarnessError('Invalid LoRA safetensors file') from exc


def _build(root, scene, lora, source):
    if lora:
        require(Path(lora['path']).suffix == '.safetensors', 'Expected a trained .safetensors LoRA')
    scene = scenes.load(Path(scene) if Path(scene).is_dir() else scene, with_module=False)
    # Use the same declared scene assets and READY action evidence as proxy production.
    with TemporaryDirectory(dir=root) as scratch:
        stage = Path(scratch)
        scenes.freeze(scene, stage, inference_only=True)
        (stage / 'inputs/scene').rename(root / 'scene')
        name = (scene.spec.get('proxy_production') or {}).get('subject_profiles')
        if name:
            # Variant directories belong to the training library. The renderer uses the local image.
            path = local_asset(root / 'scene', name)
            fields = {'reference', 'kind', 'description', 'identity_selection', 'size_m', 'shape'}
            write(path, {key: {k: v for k, v in row.items() if k in fields}
                         for key, row in read(path).items()})
        if actions.freeze(scene, scene.proxy, profiles(scene), stage, portable=True):
            (stage / 'inputs/action-recipes').rename(root / 'recipes')
    if lora:
        shutil.copyfile(lora['path'], root / 'adapter.safetensors')
        _check_adapter(root / 'adapter.safetensors')
    files = [artifact(p, root) for p in sorted(root.rglob('*')) if p.is_file()]
    if lora and lora.get('sha256'):
        require(next(f['sha256'] for f in files if f['path'] == 'adapter.safetensors') == lora['sha256'],
                'Selected LoRA differs from the recorded checkpoint')
    manifest = seal({'schema': SCHEMA, 'scene_id': scene.id, 'source': source, 'condition': CONTRACT,
                     'files': files, 'multiplier': lora.get('multiplier', 1.0) if lora else None})
    write_new(root / 'world.json', manifest)
    return manifest


def export_world(output, *, round_id=None, scene=None, lora=None):
    """Publish a verified directory atomically, without changing the source round."""
    require(bool(round_id) != bool(scene), 'Choose one round or an explicit scene')
    require(not (round_id and lora), 'A round supplies its own selected LoRA')
    if round_id:
        scene, adapter, source = selection(round_id)
    else:
        adapter, source = {'path': str(lora)} if lora else None, {'selection': 'explicit'}
    output = Path(output).resolve()
    require(not output.exists(), f'World already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / 'world'
        stage.mkdir()
        _build(stage, scene, adapter, source)
        stage.rename(output)
    return output


def initialize(folder, *, world=None, scene=None, lora=None, selected=None):
    """Materialize only manifest entries. Rebase the renderer onto the session copy."""
    folder = Path(folder).resolve()
    require(not any(folder.iterdir()), 'Session inputs must be empty')
    require(sum(map(bool, (world, scene, selected))) == 1 and (not lora or scene),
            'Choose a round, a world or a scene with optional LoRA')
    if world:
        root = Path(world).resolve()
        manifest = sealed(read(root / 'world.json'))
        require(manifest['schema'] == SCHEMA and manifest['condition'] == CONTRACT,
                'Unsupported inference world or conditioning contract')
        for binding in manifest['files']:
            name = Path(binding['path'])
            require('..' not in name.parts and not name.is_absolute() and
                    (name.parts[:1] in [('scene',), ('recipes',)] or name == Path('adapter.safetensors')),
                    'Invalid world asset path')
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            require(not target.exists(), 'Duplicate world asset')
            shutil.copyfile(local_asset(root, str(name)), target)
            verify(binding, folder)
        write_new(folder / 'world.json', manifest)
    elif selected:
        manifest = _build(folder, *selected)
    else:
        manifest = _build(folder, scene, {'path': str(lora)} if lora else None, {'selection': 'explicit'})
    frozen = scenes.load(folder / 'scene', with_module=False)
    require(frozen.id == manifest['scene_id'], 'Packaged scene identity changed')
    for path in (folder / 'recipes').glob('*/recipe.json'):
        record = sealed(read(path))
        require(record['id'] == path.parent.name and record['schema'] == 'worldharness-action-recipe-v1',
                'Invalid packaged action recipe')
        for evidence in record['evidence'].values():
            verify(evidence, path.parent)
    renderer = None
    binding = next((f for f in manifest['files'] if f['path'] == 'adapter.safetensors'), None)
    multiplier = manifest['multiplier']
    require(bool(binding) == (multiplier is not None), 'Packaged LoRA and multiplier must be present together')
    if binding:
        require(type(multiplier) in (int, float) and math.isfinite(multiplier), 'Invalid LoRA multiplier')
        if world:
            _check_adapter(folder / binding['path'])
        renderer = {'name': f'h3-{frozen.id}', 'lora': {**binding, 'path': str(folder / binding['path']),
                                                        'multiplier': manifest['multiplier']}}
    return {'scene_id': frozen.id, 'proxy': frozen.proxy, 'renderer': renderer,
            'source': manifest['source'], 'sha256': manifest['sha256']}
