"""Dedicated evaluation GPUs consume completed epoch checkpoints while training continues."""
from pathlib import Path
import multiprocessing
import os
import time
import uuid

from ..core import file_lock, now, require, write, write_new
from ..reporting.training_report import publish as publish_report
from . import evaluation
from .checkpoints import ready


def plan_ready(root, testset, settings):
    return evaluation.plan(root, testset, policy=testset.get('policy', {}),
                           include_base=settings.get('include_base', False),
                           seed=settings.get('seed', 42), checkpoints=ready(root, verify_contents=False),
                           name=settings.get('name', 'evaluation'), baseline=settings.get('baseline'),
                           generation=settings.get('generation'), reviewer=settings.get('reviewer'))


def _protocol_settings(settings, providers):
    if settings.get('baseline') != 'initial_model': return settings
    return {**settings, 'generation': settings.get('generation', providers['video']),
            'reviewer': settings.get('reviewer') or (settings.get('agents') or providers.get('agents', {}))['reviewer']}


def _failure(root, worker, error, name="evaluation"):
    write_new(Path(root) / name / 'worker-errors' / (uuid.uuid4().hex + '.json'),
              {'worker': worker, 'at': now(), 'error': f'{type(error).__name__}: {error}',
               'automatic_retry': False})


def inference_worker(root, providers, gpu_uuid, done, interval, name="evaluation"):
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu_uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID')
    from ..providers.h3 import ResidentH3
    generator = ResidentH3(providers["video"])
    try:
        while True:
            made = evaluation.work(Path(root), providers, limit=generator.group_size, generator=generator, name=name)
            if not made:
                if done.is_set():
                    return
                done.wait(interval)
    except Exception as error:
        _failure(root, gpu_uuid, error, name)
        raise
    finally:
        generator.close()


def review_worker(root, testset, agents, settings, done, interval):
    name = settings.get('name', 'evaluation')
    try:
        while True:
            made = evaluation.review(Path(root), testset, agents, limit=1,
                                     max_calls=settings.get('max_review_calls'),
                                     retry_budget=settings.get('review_retry_budget', 2), name=name)
            if made:
                evaluation.rank(Path(root), testset, name=name)
            elif done.is_set():
                return
            else:
                done.wait(interval)
    except Exception as error:
        _failure(root, 'reviewer', error, name)
        raise


def serve(root, providers, testset, settings, gpu_uuids, training_done, interval=3):
    settings = _protocol_settings(settings, providers)
    root = Path(root)
    name = settings.get('name', 'evaluation')
    ctx = multiprocessing.get_context('spawn')
    inference_done, reviews_done = ctx.Event(), ctx.Event()
    agents = settings.get('agents') or providers.get('agents') or {}
    children = []
    with file_lock(root / name / '.live.lock', blocking=bool(settings.get('reuse_from'))):
        plan_ready(root, testset, settings)
        for gpu in gpu_uuids:
            worker = ctx.Process(target=inference_worker,
                                 args=(str(root), providers, gpu, inference_done, interval, name))
            worker.start()
            children.append(worker)
        reviewer = ctx.Process(target=review_worker,
                               args=(str(root), testset, agents, settings, reviews_done, interval))
        reviewer.start()
        try:
            while True:
                plan_ready(root, testset, settings)
                write(root / name / 'live.json', {'at': now(), 'training_finished': training_done.is_set(),
                    'evaluation_gpu_uuids': gpu_uuids,
                    'inference_workers': [{'pid': p.pid, 'exitcode': p.exitcode} for p in children],
                    'reviewer_exitcode': reviewer.exitcode})
                publish_report(root, name=name)
                if training_done.wait(interval):
                    # The trainer publishes the final marker before its process returns.
                    plan_ready(root, testset, settings)
                    break
        finally:
            inference_done.set()
            while any(p.is_alive() for p in children):
                publish_report(root, name=name)
                time.sleep(interval)
            for worker in children:
                worker.join()
            reviews_done.set()
            while reviewer.is_alive():
                publish_report(root, name=name)
                time.sleep(interval)
            reviewer.join()
            ranking = evaluation.rank(root, testset, name=name)
            publish_report(root, name=name)
        require(all(p.exitcode == 0 for p in children) and reviewer.exitcode == 0,
                'Live evaluation stopped technically; retain tasks and inspect worker-errors before resuming')
        require(not ranking['incomplete'], 'Live evaluation is incomplete; inspect scoring failures before resuming')


class Supervisor:
    """The parent owns only its spawned evaluator; it never takes GPUs outside the authorization."""
    def __init__(self, root, providers, testset, settings, gpu_uuids):
        ctx = multiprocessing.get_context('spawn')
        self.done = ctx.Event()
        self.process = ctx.Process(target=serve,
            args=(str(root), providers, testset, settings, gpu_uuids, self.done))

    def start(self):
        self.process.start()

    def finish(self):
        self.done.set()
        self.process.join()
        require(self.process.exitcode == 0, 'Live evaluation failed; inspect its preserved tasks and worker-errors')
