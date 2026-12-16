"""Publish an epoch only after the trainer has finished saving its numbered checkpoint."""
from pathlib import Path

from ..core import artifact, file_lock, now, read, require, seal, sealed, verify, write


def initial_model(root):
    """Bind epoch zero to the actual warm start, with evidence of its source epoch."""
    root = Path(root).resolve()
    experiment = root / 'experiment.json'
    config = read(experiment)['config']
    initial = config.get('initial_lora')
    binding = {'epoch': 0, 'path': None, 'sha256': None, 'kind': 'original_base',
               'experiment': artifact(experiment), 'source_experiment': None, 'source_epoch': None}
    if not initial:
        return binding
    checkpoint = verify(initial)
    binding.update(artifact(checkpoint), kind='initial_lora')
    source = checkpoint.parent.parent
    for marker in sorted((source / 'checkpoints/ready').glob('epoch-*.json')):
        value = sealed(read(marker))
        if Path(value['checkpoint']['path']).resolve() == checkpoint.resolve():
            require(value['checkpoint']['sha256'] == binding['sha256'],
                    'Initial model source marker hash differs')
            binding.update(source_experiment=artifact(source / 'experiment.json'),
                           source_epoch=value['epoch'], source_marker=artifact(marker))
            break
    return binding


def publish(root, epoch, checkpoint, *, step=None):
    root, checkpoint = Path(root), Path(checkpoint)
    path = root / 'checkpoints' / 'ready' / f'epoch-{int(epoch):06d}.json'
    with file_lock(root / 'checkpoints' / '.publish.lock'):
        binding = artifact(checkpoint)
        if path.exists():
            require(read(path)['checkpoint'] == binding, 'Published epoch checkpoint changed')
        else:
            write(path, seal({'epoch': int(epoch), 'checkpoint': binding, 'step': step, 'at': now()}))
    return path


def ready(root, *, verify_contents=True):
    rows = []
    for path in sorted((Path(root) / 'checkpoints' / 'ready').glob('epoch-*.json')):
        value = sealed(read(path))
        binding = value['checkpoint']
        # The live queue freezes this hash into each task; the GPU provider verifies it before
        # loading. Do not re-read every large adapter on every polling tick.
        resolved = str(verify(binding)) if verify_contents else binding['path']
        rows.append({'epoch': value['epoch'], 'path': resolved, 'sha256': binding['sha256']})
    return rows
