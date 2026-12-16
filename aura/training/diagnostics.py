"""Previous-training-set inference and scoring using the ordinary evaluation workers."""
from pathlib import Path
import multiprocessing
import os
import sys
import time

from ..core import artifact, file_lock, now, read, require, seal, sealed, verify, write, write_new
from ..reporting.training_report import publish
from . import evaluation


def prepare(root, *, dataset, checkpoint, reference, providers, reviewer, seed=42):
    root, dataset = Path(root), Path(dataset).resolve()
    source = sealed(read(dataset))
    require(not source.get('fixture') or providers['video']['kind'] == 'fixture', 'Fixture data needs fixture inference')
    verify(checkpoint)
    rows = []
    for row in source['records']:
        export = Path(row['source']['export'])
        run = export.parents[2]
        case = artifact(run / 'cases' / row['source'].get('case_id', row['case_id']) / 'case.json')
        condition = row['condition']
        require(not condition.get('prompt'), 'Training diagnostics use the training empty caption')
        require(all(r['role'] == 'subject_identity' for r in condition['references']), 'Unexpected conditioning image')
        verify(row['proxy'])
        for ref in condition['references']:
            verify(ref['reference'])
        rows.append({'case_id': row['case_id'], 'case': case, 'proxy': row['proxy'],
                     'condition': condition, 'difficulty': row.get('kind') or 'unclassified',
                     'training_source': {'dataset': artifact(dataset), 'case_id': row['case_id']}})
    manifest = seal({'schema': 'worldharness-training-diagnostic-inputs-v1', 'id': root.name,
        'reference': reference, 'cases': rows, 'dataset': artifact(dataset),
        **{k: source['spec'][k] for k in ('frames', 'fps', 'size')}})
    config = seal({'schema': 'worldharness-training-diagnostics-v1', 'dataset': artifact(dataset),
                  'checkpoint': checkpoint, 'inputs': manifest, 'providers': providers,
                  'reviewer': reviewer, 'seed': seed})
    with file_lock(root / '.prepare.lock'):
        path = root / 'diagnostics.json'
        if path.exists():
            require(sealed(read(path)) == config, 'Diagnostic inputs changed')
        else:
            write_new(path, config)
            write_new(root / 'experiment.json', {'config': {'experiment': root.name},
                                                'fixture': source.get('fixture', False)})
        evaluation.plan(root, manifest, policy={}, purpose='training_diagnostic', seed=seed,
            checkpoints=[{'epoch': checkpoint['epoch'], 'path': checkpoint['path'], 'sha256': checkpoint['sha256']}])
    return root


def inference(root, gpu):
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID')
    config = sealed(read(Path(root) / 'diagnostics.json'))
    from ..providers.h3 import ResidentH3
    with ResidentH3(config['providers']['video']) as generator:
        while not (Path(root)/'STOP').exists() and evaluation.work(Path(root), config['providers'],
                limit=generator.group_size, generator=generator):
            print('INFERENCE', gpu, evaluation.status(Path(root)), file=sys.stderr, flush=True)


def score(root, done, interval):
    root = Path(root)
    config = sealed(read(root / 'diagnostics.json'))
    while True:
        made = evaluation.review(root, config['inputs'], {'reviewer': config['reviewer']}, limit=1)
        if made:
            evaluation.rank(root, config['inputs'])
            print('SCORE', evaluation.status(root), file=sys.stderr, flush=True)
        elif done.is_set():
            return
        else:
            done.wait(interval)


def serve(root, *, gpus, score_workers=2, interval=5, scene_id=None):
    """Drain one frozen diagnostic queue; resumed workers never resend uncertain tasks."""
    root = Path(root)
    require(gpus and len(set(gpus)) == len(gpus), 'Explicit distinct inference GPUs required')
    require(type(score_workers) is int and score_workers > 0, 'Positive scoring worker count required')
    config = sealed(read(root / 'diagnostics.json'))
    ctx = multiprocessing.get_context('spawn')
    done = ctx.Event()
    workers = [ctx.Process(target=inference, args=(str(root), str(g))) for g in gpus]
    scorers = [ctx.Process(target=score, args=(str(root), done, interval)) for _ in range(score_workers)]
    with file_lock(root / '.serve.lock', blocking=False):
        write(root / 'runtime.json', {'at': now(), 'gpus': gpus, 'score_workers': score_workers})
        for p in workers + scorers:
            p.start()
        try:
            while any(p.is_alive() for p in workers + scorers):
                if not any(p.is_alive() for p in workers):
                    done.set()
                    if not (root/'STOP').exists() and not any(evaluation.pending(root)) and not (root / 'inference-finished.json').exists():
                        write_new(root / 'inference-finished.json', {'at': now(),
                            'returncodes': [p.exitcode for p in workers]})
                evaluation.rank(root, config['inputs'])
                publish(root, scene_id=scene_id, entry_id=root.name)
                print('DIAGNOSTICS', evaluation.status(root), file=sys.stderr, flush=True)
                time.sleep(interval)
        finally:
            done.set()
            for p in workers + scorers:
                p.join()
        ranking = evaluation.rank(root, config['inputs'])
        publish(root, scene_id=scene_id, entry_id=root.name)
        require(all(p.exitcode == 0 for p in workers + scorers), 'Diagnostic worker failed; inspect logs before resuming')
        if (root/'STOP').exists():
            write(root/'stopped.json',{'at':now(),'status':evaluation.status(root)})
            return
        require(ranking['epochs'] and all(e['complete'] for e in ranking['epochs']),
                'Diagnostics remain incomplete; preserve failed or uncertain calls')
        write(root / 'complete.json', {'at': now(), 'ranking': artifact(root / 'evaluation/ranking.json')})


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--gpus', required=True)
    parser.add_argument('--score-workers', type=int, default=2)
    parser.add_argument('--scene')
    args = parser.parse_args()
    serve(args.root, gpus=args.gpus.split(','), score_workers=args.score_workers, scene_id=args.scene)
