"""Bounded speculative rendering; batch validation remains the acceptance barrier."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing
import shutil
from functools import lru_cache
from pathlib import Path
import time

from ...core import artifact, file_lock, read, require, seal, sealed, verify, write, write_new
from .resources import compile_capacity, render_capacity, compilation_environment


def independent(row):
    """Only planned cases with no timeline dependency can compile in a worker."""
    if row['status'] != 'PLANNED':
        return False
    request = row['plan'].get('npc_start') or {}
    return request.get('policy') != 'continue' and not request.get('previous_case')


def compile_render(batch, render_job, *, builders=None):
    started=time.perf_counter()
    marks={'first_submit_seconds':None,'first_completion_seconds':None}
    state=batch.store.snapshot()
    jobs = sum(independent(row) for row in state['cases'].values())
    candidates=sum(row['status'] in ('PLANNED','COMPILED') for row in state['cases'].values())
    compiler=compile_capacity(batch.config.get('compile_workers',1),jobs)
    renderer=render_capacity(batch.config['render_workers'],candidates,
                             reserved_cpus=compiler['workers']*compiler['native_threads_per_worker'],
                             reserved_memory=compiler['workers']*compiler['memory_estimate_per_worker_bytes'])
    queue_limit = max(1, 2 * renderer['workers'])
    batch._execution_record('pipeline',{'compile':compiler,'render':renderer,'queue_limit':queue_limit})
    export=batch._page_export() if candidates else None
    gt=batch.first_frame() if candidates else None
    pending={};results={};submitted={}
    with compilation_environment(),ProcessPoolExecutor(max(1,renderer['workers']),mp_context=multiprocessing.get_context('spawn')) as pool:
        def collect(block=False):
            done,_=wait(pending,return_when=FIRST_COMPLETED,timeout=None if block else 0)
            for future in done:
                cid=pending.pop(future)
                if marks['first_completion_seconds'] is None:marks['first_completion_seconds']=time.perf_counter()-started
                try:
                    results[cid]=future.result()
                except Exception as error:  # A failed worker is a technical failure, never a quality PASS.
                    results[cid]=([],f'render: {type(error).__name__}: {error}'[:1500])

        # A fixed holdout cannot lose to an incoming case. Avoid paying for a render
        # it will veto; the normal batch check still owns both the verdict and evidence.
        policy=batch.config.get('diversity_policy')
        held=(batch._held_cases(with_scope=True) if policy and policy.get('enforce',True) else ())
        def submit(cid, row=None):
            if cid in submitted:return
            if row is None:
                row = batch.store.snapshot()['cases'][cid]
            if row['status']!='COMPILED':return
            if held:
                from ...proxy.testsets import comparison_case
                case=comparison_case(read(batch.root/row['folder']/'case.json'))
                if batch._fixed_overlap(cid,case,held):return
            while len(pending) >= queue_limit:
                collect(True)
            job=(str(batch.root),cid,row['folder'],str(export) if export else None,
                 batch.config['check_every'],str(gt) if gt else None)
            pending[pool.submit(render_job,job)]=cid
            submitted[cid]=row['folder']
            if marks['first_submit_seconds'] is None:marks['first_submit_seconds']=time.perf_counter()-started
            collect()

        for cid,row in sorted(state['cases'].items()):
            if row['status']=='COMPILED':submit(cid, row)
        compile_started=time.perf_counter()
        compiled=0
        if builders is not None:
            from .proxy_builder import advance
            deferred={}
            def available(ids):
                nonlocal compiled
                compiled+=batch.compile(on_compiled=submit,available=ids,deferred=deferred)
            advance(batch,builders,on_available=available)
            if batch.store.snapshot()['stage']!='COMPILE': return
            if deferred:
                with batch.store.transaction() as st:
                    for cid,update in deferred.items():
                        if st['cases'][cid]['status']=='PLANNED': st['cases'][cid].update(update)
        compiled+=batch.compile(on_compiled=submit)
        compile_and_queue_seconds=time.perf_counter()-compile_started
        # compile() has now run the entire batch's checks. Render completion order cannot select winners.
        while pending:collect(True)
    if results:
        batch._adopt_renders((cid, results[cid], submitted[cid]) for cid in sorted(results))
    from .page import write_page
    write_page(batch)
    batch._finish_execution()
    batch._execution_record('pipeline_result',{'wall_seconds':time.perf_counter()-started,
        'compile_and_queue_seconds':compile_and_queue_seconds,'compiled':compiled,'rendered':len(results),**marks,
        'scope':'Concurrent wall time; compile_and_queue includes builder waits and downstream backpressure, not isolated compilation cost'})
    return {'compiled':compiled,'rendered':len(results)}


def _compile_stream(pool, jobs, limit):
    """Bound outstanding case payloads even when downstream rendering applies backpressure."""
    source=iter(jobs);pending={}
    def fill():
        while len(pending)<limit:
            job=next(source,None)
            if job is None:break
            pending[pool.submit(_compile_job,job)]=job[1]
    fill()
    while pending:
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for future in sorted(done,key=lambda f:pending[f]):
            pending.pop(future)
            yield future.result()
            fill()


@lru_cache(maxsize=1)
def _worker_compiler(root):
    from . import Batch
    from .compile import compiler_for

    return compiler_for(Batch(root))


def _compile_job(job):
    root,cid,planned,subjects,follow=job
    try:
        return cid,_worker_compiler(root).compile_case(planned,subjects,follow=follow)
    except ValueError as error:
        return cid,(None,{'issues':[f'compile: {error}'],'notes':[],'checks':[]})


@lru_cache(maxsize=1)
def _render_inputs(root, export, scene_path=None):
    """Frozen inputs are decoded once per worker, without sharing any mutable frame state."""
    from ...scene import load as load_scene
    root=Path(root)
    scene=load_scene(Path(scene_path) if scene_path else root/'inputs/scene',with_module=False)
    page_world=read(Path(export)) if export else None
    if page_world is not None:
        from ...world.geometry import inherit_export_annotations
        # Match _PageRenderer.world_payload before binding the preflight digest. The raw
        # page export lacks source class/instance annotations; its meshes stay authoritative.
        page_world=inherit_export_annotations(scene.world,page_world)
    return sealed(read(root/'batch.json')),scene,page_world


def _render_job(job):
    """Keep technical failures local to this case, including lock and recovery errors."""
    root, _, folder, *_ = job
    try:
        with file_lock(Path(root)/folder/'render.lock'):
            return _render_locked_job(job)
    except Exception as error:
        return [],f'render: {type(error).__name__}: {error}'[:1500]


def _verify_render_outputs(receipt, folder):
    outputs = receipt["outputs"]
    for binding in outputs.values():
        verify(binding, folder)
    if "proxy_sheet" not in outputs or receipt["sheet"] != outputs["proxy_sheet"]:
        verify(receipt["sheet"], folder)


def _render_locked_job(job):
    """Render one compiled case in a spawned process or reuse identical verified inputs."""
    from ...proxy.render import _geometry_digest, geometry_preflight, page_proxy, render_case, render_signature
    from .capabilities import revision_root

    root, cid, folder, export, check_every, gt = job
    root = Path(root)
    case = read(root / folder / "case.json")
    revision = case.get("scene_revision")
    scene_path = str(revision_root(root, revision))
    config, scene, page_world = _render_inputs(str(root), export, scene_path)
    source_case = artifact(root / folder / "case.json", root)
    batch_binding = artifact(root / "batch.json", root)
    renderer_signature = render_signature()
    out = root / folder / "render"
    if out.exists():
        completion = out / "completion.json"
        require(completion.exists(), "Incomplete prior render retained; use a new case round to render again")
        receipt = sealed(read(completion))
        require(receipt["source_case"]["sha256"] == source_case["sha256"], "Render source changed")
        require(receipt["batch"]["sha256"] == batch_binding["sha256"], "Render configuration changed")
        require(receipt.get("renderer_signature") == renderer_signature,
                "Prior render uses a different renderer/checker; retain it and render a new case round")
        _verify_render_outputs(receipt, out)
        return receipt["issues"], None

    # Replanning can change declarations while leaving executable inputs identical.
    for prior in sorted((root / folder).parent.glob("r*/render/completion.json"), reverse=True):
        receipt = sealed(read(prior))
        if (receipt["source_case"]["sha256"] != source_case["sha256"]
                or receipt["batch"]["sha256"] != batch_binding["sha256"]
                or receipt.get("renderer_signature") != renderer_signature):
            continue
        verify(receipt["source_case"], root)
        verify(receipt["batch"], root)
        _verify_render_outputs(receipt, prior.parent)
        shutil.copytree(prior.parent, out, ignore=lambda path, names:
                        ["completion.json"] if Path(path) == prior.parent else [])
        write_new(out / "completion.json", seal({
            **receipt, "source_case": source_case, "batch": batch_binding, "reused_from": artifact(prior, root)
        }))
        return receipt["issues"], None

    proxy = page_proxy(config["proxy"], scene.root)
    geometry = None
    if page_world is not None:
        collision_world = {k: v for k, v in scene.world.items() if k not in ('entities', 'joints')}
        collision_world.update(entities=page_world['entities'], joints=page_world.get('joints') or {})
        preflight_path = root / folder / 'geometry-preflight.json'
        previous_geometry = read(preflight_path) if preflight_path.exists() else None
        if previous_geometry and previous_geometry.get('sha256'):
            geometry = sealed(previous_geometry)
            require(geometry['input_digest'] == _geometry_digest(collision_world, case, proxy)
                    and geometry['frames_checked'] == proxy['frames'], 'Prior geometry inputs changed')
        else:
            geometry = geometry_preflight(collision_world, case, proxy)
            if previous_geometry:
                require(previous_geometry == geometry, 'Prior geometry preflight changed')
            else:
                write_new(preflight_path, seal(geometry))
        if geometry['issues']:
            return list(geometry['issues']), None
    (out / "cases" / cid).mkdir(parents=True)
    write(out / "cases" / cid / "case.json", case)
    bindings=render_case(out, case, scene.world, proxy, semantics=None, gt=Path(gt) if gt else None,
                check_every=check_every, page_world=page_world,
                geometry_evidence=geometry,
                extra_evidence=[round(e["time"] * proxy["fps"]) for e in case.get("action_events", [])
                                if "time" in e][:6])
    check = read(out / "cases" / cid / "proxy-check.json")
    write_new(out/'completion.json',seal({'schema':'worldharness-render-completion-v1',
        'renderer_signature':renderer_signature,
        **({'scene_revision':revision} if revision else {}),
        'source_case':source_case,'batch':batch_binding,
        'outputs':bindings,'sheet':bindings['proxy_sheet'],'issues':list(check['issues'])}))
    return list(check["issues"]), None
