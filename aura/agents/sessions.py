"""Per-call conversation snapshots, restored into a fresh private CLI home.

Only transcript trees travel between calls. Credentials, settings and HOME do not.
The caller selects a work order; this module never picks the latest global session.
"""
from pathlib import Path
import shutil

from ..core import artifact, read, require, seal, sealed, verify, write_new

TRANSCRIPTS = 'codex-home/sessions'
CONTRACT_FIELDS = ('role', 'transport', 'model', 'effort', 'system_sha256', 'schema_sha256',
                   'tools', 'workspace', 'mcp_sha256', 'mcp_tools')


def settled_status(folder):
    """Read a definite outcome from the receipt, settlement or reconciliation.

    Settlement and reconciliation leave the original receipt unchanged.
    """
    folder = Path(folder)
    receipt_path = folder / 'receipt.json'
    status = read(receipt_path).get('status') if receipt_path.is_file() else None
    if status in ('SUCCEEDED', 'FAILED'):
        return status
    for name in ('settlement.json', 'reconciliation.json'):
        record = folder / name
        if record.is_file() and read(record).get('status') in ('SUCCEEDED', 'FAILED'):
            return read(record)['status']
    return None


def previous(folder, settings, *, binding=None):
    """Resume only a settled call with a saved transcript and a matching contract."""
    path = Path(folder) / 'receipt.json'
    if not path.is_file():
        return None
    receipt = read(path)
    if not receipt.get('session_state') or settled_status(folder) is None:
        return None
    if binding is not None and any(receipt.get('request',{}).get(k) != binding.get(k) for k in CONTRACT_FIELDS):
        return None
    require(receipt['transport'] == settings['transport'] and
            receipt.get('requested_model') == settings.get('model'),
            'Session backend/model changed; disable session_resume to start a new conversation')
    return artifact(path.resolve())


def restore(call, settings, home, binding):
    if not call.resume_from:
        return
    require(call.persist_session and call.workdir, 'Resume needs persistent session mode and a workspace')
    receipt_path = verify(call.resume_from)
    receipt = read(receipt_path)
    require(settled_status(receipt_path.parent) in ('SUCCEEDED', 'FAILED'),
            'Cannot resume an unsettled agent session')
    prior = receipt['request']
    for key in CONTRACT_FIELDS:
        require(prior.get(key) == binding.get(key), 'Session contract changed: ' + key)
    state = sealed(read(verify(receipt['session_state'])))
    require(state['session_id'] == receipt['session_id'] and state['transport'] == settings['transport'],
            'Session snapshot identity mismatch')
    prefix = TRANSCRIPTS
    require(state['files'], 'Session transcript is missing')
    for name, bound in state['files'].items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts and
                relative.is_relative_to(prefix), 'Session file escapes transcript tree')
        target = home / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(verify(bound), target)


def snapshot(home, folder, transport, session_id):
    """Save immutable transcript evidence before temporary HOME cleanup, without login files."""
    prefix = TRANSCRIPTS
    source = home / prefix
    files = {}
    if source.is_dir():
        for path in sorted(source.rglob('*')):
            require(not path.is_symlink(), 'Session transcript cannot contain symlinks')
            if not path.is_file():
                continue
            name = str(path.relative_to(home))
            target = folder / 'session-state' / name
            require(not target.exists(), 'Session snapshot already exists')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            files[name] = artifact(target.resolve())
    if not files:
        return None
    path = folder / 'session-state' / 'manifest.json'
    write_new(path, seal({'transport': transport, 'session_id': session_id, 'files': files}))
    return artifact(path.resolve())
