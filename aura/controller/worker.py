"""Resident GPU worker: one process per slot, claims generation jobs until told to stop.

    python -m aura.controller.worker --controller ROOT --worker ID --slot SLOT

The process sees one device (its lane set CUDA_VISIBLE_DEVICES or equivalent). It keeps
one provider pipeline loaded (`providers.h3.ResidentH3`) and reloads only when the
renderer of the claimed job differs. Each job goes through the run's own `dispatch`
(send intent first, charged, never retried). A crash inside a job leaves that call
UNCERTAIN for `aw run recover` / `reconcile`; the worker exits instead of continuing.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import time
import uuid

from ..core import now, read
from . import Controller
from .lease import renewing


class Generator:
    """Generation through the run's ledger, with a resident H3 pipeline when the provider is H3."""

    def __init__(self, session):
        self.session = session
        self.resident = None

    def pipeline(self, video):
        from ..providers.h3 import ResidentH3
        if self.resident is None or self.resident.config != video:
            self.close()
            self.resident = ResidentH3(video, session=self.session)
        return self.resident

    def generate(self, run, call_id, providers):
        video = run.provider_config(providers).get("video", {})
        if video.get("kind") != "h3":
            return {**run.dispatch(call_id,providers),"worker_session":self.session}
        return run.dispatch(call_id,providers,generate=self.pipeline(video).generate)

    def close(self):
        if self.resident is not None:
            self.resident.close()
            self.resident = None


def _group(controller, jobs, generator, worker_id, session):
    """Each dispatch retains its own intent and lease; only this thread uses the GPU.

    Dispatch threads wait at the provider boundary while the GPU worker encodes and
    samples their bounded group. Each receipt settles independently as it becomes ready.
    """
    from concurrent.futures import Future, ThreadPoolExecutor
    from queue import Queue
    queued = Queue()

    def dispatch(job):
        submitted = False
        class Submitter:
            def generate(self, run, call_id, providers):
                video = run.provider_config(providers)['video']
                if video.get('kind') != 'h3':
                    return run.dispatch(call_id,providers)
                def submit(request,folder):
                    nonlocal submitted
                    result = Future()
                    submitted = True
                    queued.put((request,folder,video,result))
                    return result.result()
                return run.dispatch(call_id,providers,generate=submit)
        try:
            with renewing(controller,job):
                result = controller.execute(job,worker=Submitter())
            controller.finish(job,'SUCCEEDED',worker=worker_id,session=session,returned=result)
        except BaseException as error:
            controller.finish(job,'FAILED',worker=worker_id,session=session,
                error=f'{type(error).__name__}: {error}'[:500])
            raise
        finally:
            if not submitted:
                queued.put(None)

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        calls = [pool.submit(dispatch,job) for job in jobs]
        items = [item for _ in jobs if (item := queued.get()) is not None]
        try:
            for call in calls:
                if call.done():
                    call.result()  # failures before provider entry abort the claimed cohort
            while items:
                config = items[0][2]
                group = [item for item in items if item[2] == config]
                engine = generator.pipeline(config)
                for offset in range(0,len(group),engine.group_size):
                    part = group[offset:offset+engine.group_size]
                    for index,receipt in engine.generate_many([(r,p) for r,p,_,_ in part]):
                        part[index][3].set_result(receipt)
                items = [item for item in items if item[2] != config]
        except BaseException as error:
            for *_,future in items:
                if not future.done():
                    future.set_exception(RuntimeError(f'Generation group stopped: {error}'))
            raise
        finally:
            for call in calls:
                call.result()


def serve_worker(controller: Controller, worker_id: str, slot, *, stop=None):
    """Prioritize production and use idle GPU time for pending evaluations."""
    session = uuid.uuid4().hex
    generator = Generator(session)
    serve_session = _register(controller, worker_id, slot, session)
    try:
        while not (stop and stop.is_set()) and not controller.stopping() and not _quiet(controller, serve_session):
            job = controller.claim("gpu", worker_id, slot=slot)
            if job is None:
                if controller.config.get("evaluations"):
                    providers = controller.config.get("providers") or {"video": {"kind": "fixture"}}
                    if controller.evaluation_work(slot, providers, generator=generator.pipeline(providers["video"])):
                        continue
                time.sleep(controller.limits["poll_seconds"])
                continue
            video = controller.providers_for(controller.run(job['payload']['run']))['video']
            count = generator.pipeline(video).group_size if video.get('kind') == 'h3' else 1
            jobs = [job]
            while len(jobs) < count:
                following = controller.claim('gpu',worker_id,slot=slot)
                if following is None:
                    break
                jobs.append(following)
            _group(controller,jobs,generator,worker_id,session)
            for job in jobs:
                _note_renderer(controller,worker_id,slot,job)
    finally:
        generator.close()
        _unregister(controller, worker_id, slot)


def _quiet(controller, serve_session):
    """Stop only when this session ends or another session takes over."""
    try:
        current = controller.store.snapshot().get("serve_session")
    except Exception:  # noqa: BLE001 - an unreadable state: keep serving, the next poll reads it again
        return False
    if serve_session and current and current != serve_session:
        return True                                   # a newer serve owns this controller now
    path = controller.quiet_file
    if not path.exists():
        return False
    try:
        written = read(path).get("serve")
    except Exception:  # noqa: BLE001 - a quiet file being replaced; read it again next poll
        return False
    return written == serve_session


def _register(controller, worker_id, slot, session):
    """Record this worker on its slot; returns the serve session it works for (None outside a serve)."""
    with controller.store.transaction() as state:
        serve_session = state.get("serve_session")
        state["workers"][slot.id] = {"worker": worker_id, "session": session, "pid": os.getpid(),
                                     "host": socket.gethostname(), "started_at": now(), "renderer": None,
                                     "serve_session": serve_session}
    return serve_session


def _note_renderer(controller, worker_id, slot, job):
    with controller.store.transaction() as state:
        if slot.id in state["workers"]:
            state["workers"][slot.id]["renderer"] = job["payload"]["renderer"]


def _unregister(controller, worker_id, slot):
    with controller.store.transaction() as state:
        row = state["workers"].get(slot.id)
        if row and row["worker"] == worker_id:
            row.update(stopped_at=now())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--slot", required=True)
    args = parser.parse_args(argv)
    controller = Controller(args.controller)
    slot = next(s for s in controller.slots() if s.id == args.slot)
    serve_worker(controller, args.worker, slot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
