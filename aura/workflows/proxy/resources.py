"""Runtime CPU/memory limits and bounded compilation concurrency; no resource acquisition."""
from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path

from ...core import require

GIB = 1024 ** 3
THREAD_ENV = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def _text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ''


def _integer(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _ancestors(path, root):
    while path.is_relative_to(root):
        yield path
        if path == root:
            break
        path = path.parent


def machine_capacity():
    """Honor affinity, scheduler allocation, and ancestor cgroup v1/v2 hard limits."""
    cpu = os.cpu_count() or 1
    if hasattr(os, 'sched_getaffinity'):
        cpu = min(cpu, max(1, len(os.sched_getaffinity(0))))
    for key in ('SLURM_CPUS_PER_TASK', 'SLURM_CPUS_ON_NODE'):
        value = _integer(os.environ.get(key))
        if value > 0:
            cpu = min(cpu, value)
    mem = {}
    for line in _text('/proc/meminfo').splitlines():
        key, _, value = line.partition(':')
        mem[key] = _integer(value.strip().split()[0] if value.strip() else '') * 1024
    available = mem.get('MemAvailable', mem.get('MemTotal', 2 * GIB))
    root = Path('/sys/fs/cgroup')
    for line in _text('/proc/self/cgroup').splitlines():
        _, controllers, relative = line.split(':', 2)
        controls = controllers.split(',')
        if not controllers:
            directories = [(root, root / relative.lstrip('/'), True)]
        else:
            directories = [(root / controllers, root / controllers / relative.lstrip('/'), False)]
            if 'cpu' in controls and not (root / controllers).exists():
                directories = [(root / 'cpu', root / 'cpu' / relative.lstrip('/'), False)]
        for mount, start, unified in directories:
            for folder in _ancestors(start, mount):
                if unified or 'cpu' in controls:
                    values = _text(folder / 'cpu.max').split() if unified else [
                        _text(folder / 'cpu.cfs_quota_us'), _text(folder / 'cpu.cfs_period_us')]
                    if len(values) == 2:
                        quota, period = map(_integer, values)
                        if quota > 0 and period > 0:
                            cpu = min(cpu, max(1, math.floor(quota / period)))
                if unified or 'memory' in controls:
                    limit = _integer(_text(folder / ('memory.max' if unified else 'memory.limit_in_bytes')))
                    used = _integer(_text(folder / ('memory.current' if unified else 'memory.usage_in_bytes')))
                    if limit > 0:
                        available = min(available, max(0, limit - used))
    for key, multiplier in (('SLURM_MEM_PER_NODE', 1), ('SLURM_MEM_PER_CPU', cpu)):
        value = _integer(os.environ.get(key))
        if value > 0:
            available = min(available, value * 1024 ** 2 * multiplier)
    return {'cpu_limit': max(1, cpu), 'available_memory_bytes': available}


def compile_capacity(requested, jobs, *, capacity=None):
    require(requested == 'auto' or type(requested) is int and requested >= 1,
            'Compile workers must be auto or a positive integer')
    require(type(jobs) is int and jobs >= 0, 'Independent job count must be nonnegative')
    limits = machine_capacity() if capacity is None else capacity
    threads = max(1, *(_integer(os.environ.get(k)) for k in THREAD_ENV))
    cpu_workers = max(1, math.floor(limits['cpu_limit'] * .75) // threads)
    memory_workers = max(1, math.floor(limits['available_memory_bytes'] * .75) // (4 * GIB))
    # A portable cold-start ceiling, overridable by an explicit positive worker count.
    # Keep several jobs per process to amortize loading and native setup on large batches.
    work_workers = min(jobs, max(4, math.ceil(jobs / 4)))
    automatic = min(64, cpu_workers, memory_workers, work_workers)
    workers = min(jobs, automatic if requested == 'auto' else requested)
    return {**limits, 'requested': requested, 'independent_jobs': jobs, 'workers': workers,
            'native_threads_per_worker': threads, 'memory_estimate_per_worker_bytes': 4 * GIB,
            'auto_cpu_fraction': .75, 'auto_memory_fraction': .75, 'auto_ceiling': 64,
            'auto_target_jobs_per_worker': 4}


def render_capacity(requested, jobs, *, capacity=None, reserved_cpus=0, reserved_memory=0):
    require(requested == 'auto' or type(requested) is int and requested >= 1,
            'Render workers must be auto or a positive integer')
    require(type(jobs) is int and jobs>=0, 'Render job count must be nonnegative')
    limits = machine_capacity() if capacity is None else capacity
    cpu = max(1, math.floor(limits['cpu_limit'] * .75) - reserved_cpus)
    memory = max(0, math.floor(limits['available_memory_bytes'] * .75) - reserved_memory)
    native_threads = max(1, *(_integer(os.environ.get(k)) for k in THREAD_ENV))
    cpu_per_worker = max(4,native_threads)
    automatic = min(32, max(1, cpu // cpu_per_worker), max(1, memory // (4 * GIB)))
    workers = min(jobs, automatic if requested == 'auto' else requested)
    return {**limits, 'requested':requested, 'jobs':jobs, 'workers':workers,
            'reserved_compile_cpus':reserved_cpus, 'reserved_compile_memory_bytes':reserved_memory,
            'cpu_estimate_per_worker':cpu_per_worker, 'native_threads_per_worker':native_threads,
            'memory_estimate_per_worker_bytes':4*GIB, 'auto_ceiling':32}


@contextmanager
def compilation_environment():
    """Spawn native numerical libraries with one thread unless the caller configured them."""
    added = []
    try:
        for key in THREAD_ENV:
            if key not in os.environ:
                os.environ[key] = '1'
                added.append(key)
        yield
    finally:
        for key in added:
            os.environ.pop(key, None)
