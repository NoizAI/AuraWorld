"""Immutable evaluation assets associated with a scene, separate from its geometry definition.

Large proxy media live in the data asset store. Adding a test version never changes the scene's
geometry digest or an existing run. Consumers freeze the exact manifest they select.
"""
import shutil

from ..core import artifact, file_lock, identifier, read, require, seal, sealed, verify, write_new
from ..core.paths import data_root


def discover(scene_id, *, scene_digest=None):
    root = data_root() / 'scene-assets' / identifier(scene_id) / 'testsets'
    return [p for p in sorted(root.glob('*/testset.json'))
            if scene_digest is None or read(p).get('scene_digest') == scene_digest]


def register(manifest):
    """Copy only proxy inputs and evaluation metadata, with idempotent interrupted-copy recovery."""
    root = data_root() / 'scene-assets' / identifier(manifest['scene_id']) / 'testsets' / identifier(manifest['id'])
    with file_lock(root.parent / '.register.lock'):
        target = root / 'testset.json'
        if target.exists():
            old = sealed(read(target))
            require(old['source_sha256'] == manifest['sha256'], 'Test asset version already exists')
            return target
        rows = []
        for row in manifest['cases']:
            copied = {k: v for k, v in row.items() if k != 'reference_video'}
            for role in ('case', 'proxy', 'trace', 'controls', 'proxy_check'):
                if role not in row: continue
                source = verify(row[role])
                dest = root / 'cases' / identifier(row['case_id']) / source.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copyfile(source, dest)
                require(artifact(dest)['sha256'] == row[role]['sha256'], 'Test asset copy differs')
                copied[role] = artifact(dest)
            condition = row.get('condition', {'prompt': '', 'references': []})
            references = []
            for index, ref in enumerate(condition.get('references', [])):
                source = verify(ref['reference'])
                dest = root / 'cases' / identifier(row['case_id']) / f'subject-{index:02d}{source.suffix}'
                if not dest.exists():
                    shutil.copyfile(source, dest)
                require(artifact(dest)['sha256'] == ref['reference']['sha256'], 'Subject reference copy differs')
                references.append({**ref, 'reference': artifact(dest)})
            copied['condition'] = {**condition, 'references': references}
            rows.append(copied)
        value = {**manifest, 'cases': rows, 'source_sha256': manifest['sha256'], 'input_contract': manifest.get('input_contract', 'proxy_only')}
        value.pop('sha256', None)
        if manifest.get('reference'):
            source = verify(manifest['reference'])
            dest = root / ('reference' + source.suffix)
            if not dest.exists():
                shutil.copyfile(source, dest)
            require(artifact(dest)['sha256'] == manifest['reference']['sha256'], 'Test reference copy differs')
            value['reference'] = artifact(dest)
        write_new(target, seal(value))
    return target
