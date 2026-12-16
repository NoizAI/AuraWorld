"""Whole-process filesystem/PID confinement; no silent unconfined fallback.

Network is deliberately reported separately: the CLI needs its configured model
endpoint. This backend does not claim egress isolation or a container kernel.
"""
from pathlib import Path
import os
import subprocess

from ..core import artifact, require


class SandboxUnavailable(ValueError):
    pass


def wrap(argv, settings, *, home, workdir, input_paths=(), runtime_paths=(), probe_command=None, probe_env=None):
    spec = settings.get('sandbox')
    if not spec:
        return list(argv), {'kind': 'none', 'os_enforced': False, 'network_isolated': False}
    require(isinstance(spec, dict) and spec.get('kind') == 'bubblewrap', 'Unsupported sandbox backend')
    binary = Path(spec.get('binary', '')).resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise SandboxUnavailable('SANDBOX_UNAVAILABLE: configured bubblewrap executable unavailable')
    home, workdir = Path(home).resolve(), Path(workdir).resolve()
    require(home != workdir and not home.is_relative_to(workdir) and not workdir.is_relative_to(home),
            'Sandbox HOME and task workspace must be distinct')
    require(workdir != Path('/') and home != Path('/'), 'Invalid sandbox writable root')
    cmd = [str(binary), '--unshare-user', '--unshare-pid', '--new-session', '--die-with-parent',
           '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp']
    reads = []
    def mount(path, writable=False):
        p = Path(path).absolute()
        require(p.exists() and not p.is_symlink(), 'Sandbox mount must be an existing non-symlink: ' + str(p))
        cmd.extend(['--bind' if writable else '--ro-bind', str(p), str(p)])
        if not writable: reads.append(str(p))
    for name in ['/usr', '/bin', '/sbin', '/lib', '/lib64']:
        p = Path(name)
        if p.is_symlink(): cmd.extend(['--symlink', os.readlink(p), name])
        elif p.exists(): mount(p)
    cmd.extend(['--dir', '/etc'])
    for name in ['/etc/ssl/certs', '/etc/hosts', '/etc/resolv.conf', '/etc/nsswitch.conf', '/etc/passwd', '/etc/group']:
        p=Path(name)
        if p.exists():
            # A symlink is resolved only on the source; destination retains the CLI's expected path.
            cmd.extend(['--ro-bind', str(p.resolve()), name]);reads.append(name)
    for raw in [*spec.get('read_roots', []), str(Path(argv[0]).resolve()), *runtime_paths]:
        p = Path(raw).resolve()
        require(not home.is_relative_to(p) and not workdir.is_relative_to(p), 'Runtime read root exposes HOME or task parent')
        if any(p.is_relative_to(Path(q)) for q in reads):
            continue
        require(p.is_file() or len(p.parts) > 2, 'Overbroad sandbox read root')
        mount(p)
    write_workspace = spec.get('write_workspace', False)
    require(isinstance(write_workspace, bool), 'Sandbox write_workspace must be boolean')
    mount(workdir, write_workspace)
    writable = [str(home)]
    if write_workspace:
        writable.append(str(workdir))
    mount(home, True)
    extra_writes = spec.get('write_subdirs', [])
    require(isinstance(extra_writes, list) and all(isinstance(p, str) for p in extra_writes),
            'Sandbox write_subdirs must be a list of relative directories')
    for name in dict.fromkeys(['outputs', *extra_writes]):
        relative = Path(name)
        require(name and not relative.is_absolute() and '..' not in relative.parts
                and relative != Path('.'), 'Sandbox writable directory escapes task workspace')
        p=workdir/name
        require(not p.is_symlink() and p.resolve().is_relative_to(workdir),
                'Sandbox writable directory cannot escape through a symlink')
        p.mkdir(parents=True, exist_ok=True)
        mount(p, True);writable.append(str(p))
    # Images/configuration staged in HOME must remain immutable despite the writable CLI state.
    for raw in input_paths:
        p=Path(raw).resolve()
        if p.exists() and (write_workspace or p.is_relative_to(home) or not p.is_relative_to(workdir)):
            if not any(p.is_relative_to(Path(q)) for q in reads):mount(p)
    cmd.extend(['--chdir', str(workdir), '--', *map(str,argv)])
    # Probe the SAME mount profile before any paid model request. No agent content executes here.
    # `/bin/true` proves the mounts are valid; a caller-supplied command proves the agent CLI
    # itself starts inside them, which is the failure a valid mount profile still allows.
    probe = cmd[:cmd.index('--')+1] + list(probe_command or ['/bin/true'])
    try:
        r = subprocess.run(probe, capture_output=True, text=True, timeout=15, env=probe_env)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SandboxUnavailable('AGENT_STARTUP_UNAVAILABLE: agent probe could not run'
                                 if probe_command else 'SANDBOX_UNAVAILABLE: runner probe failed') from e
    if r.returncode:
        label = 'AGENT_STARTUP_UNAVAILABLE' if probe_command else 'SANDBOX_UNAVAILABLE'
        detail = 'agent exited ' if probe_command else 'runner refused profile: '
        raise SandboxUnavailable(f'{label}: {detail}{r.returncode}: ' + (r.stderr or '')[-1500:])
    facts = {'kind':'bubblewrap','os_enforced':True,'filesystem_isolated':True,
        'pid_namespace':True,'network_isolated':False,'clean_home':True,
        'runtime':artifact(binary),'readonly_roots':reads,'writable_roots':writable,
        'temporary_root':'/tmp','probe_exit_code':0,'no_unconfined_fallback':True}
    if probe_command:
        # The transport validates this transient output before persisting any sandbox facts.
        facts['cli_probe'] = {'argv': list(probe_command), 'exit_code': 0, 'stdout': r.stdout[:256]}
    return cmd, facts
