"""Prepare and run an H3 LoRA experiment with concurrent or deferred evaluation.

The experiment directory stores frozen inputs and source, checkpoints,
per-rank metrics and evaluation receipts. An initial LoRA starts a fresh
optimizer. Resume restores the full training state.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from ..core import now, read, require, sha256_file, write
from ..core.paths import PACKAGE_ROOT, data_root, repo_root
from ..core.provenance import freeze_source, git_manifest
from .dataset import dataset_toml

OUTPUT_NAME = "h3-lora"
LORA_DEFAULTS = {
    "task": "ref2va", "network_module": "networks.lora_minimax_h3", "network_dim": 128, "network_alpha": 128,
    "network_dropout": 0.0, "mixed_precision": "bf16", "sdpa": True, "gradient_checkpointing": True,
    "blocks_to_swap": 40, "optimizer_type": "AdamW",
    "optimizer_args": ["betas=(0.9, 0.999)", "eps=1e-8", "weight_decay=0.01", "foreach=False"],
    "learning_rate": 1e-4, "lr_scheduler": "constant_with_warmup", "lr_warmup_steps": 40, "max_grad_norm": 1.0,
    "gradient_accumulation_steps": 1, "max_data_loader_n_workers": 0, "persistent_data_loader_workers": False,
    "seed": 42, "h3_video_loss_weight": 1.0, "h3_audio_loss_weight": 0.0, "h3_visual_cond_clean": 0.999,
    "h3_audio_cond_clean": 1.0, "h3_shift_video": 12.0, "h3_shift_audio": 3.0, "save_precision": "bf16",
    "metadata_reso": "768,512", "save_state": True, "max_train_epochs": 10, "save_every_n_epochs": 1,
}


def output_root(config):
    return Path(config.get("output_root") or data_root() / "training" / "minimax-h3").resolve()


def _model(providers):
    video = providers["video"]
    return Path(video["model_dir"]), Path(video["processor"])


def gpu_uuids(indices):
    uuids = []
    for index in indices:
        value = subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-gpu=uuid",
                                         "--format=csv,noheader"], text=True, timeout=15).strip()
        require(value.startswith("GPU-"), f"Unexpected GPU UUID: {value}")
        uuids.append(value)
    return uuids


def runtime_source(root):
    path = Path(root) / 'experiment.json'
    runtime = read(path).get('runtime', {}) if path.exists() else {}
    return Path(runtime['source_root']) if runtime.get('source_root') else PACKAGE_ROOT.parent


def _env(uuids, root=None):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=",".join(uuids), CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="8",
               PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               WORLDHARNESS_DATA=str(data_root()),
               PYTHONPATH=str(runtime_source(root) if root else PACKAGE_ROOT.parent) + os.pathsep + env.get("PYTHONPATH", ""))
    env.setdefault('PYTORCH_ALLOC_CONF', env.get('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True'))
    return env


def validate_evaluation_devices(settings):
    # An external allocation must never implicitly authorize local inference.
    require('slurm' not in settings, 'Use evaluation_gpus to assign local evaluation devices')


def prepare(config: dict, providers: dict) -> Path:
    """Freeze inputs: dataset TOML, LoRA TOML, mixing manifest and source snapshot."""
    validate_evaluation_devices(config.get('evaluation', {}))
    require(not config.get('lora', {}).get('flash3'),
            'The pinned FlashAttention-3 build supports inference only; use sdpa for training')
    root = output_root(config) / config["experiment"]
    require(not (root / "experiment.json").exists(), f"Experiment exists: {root}")
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    dataset = Path(config["dataset"])
    if not dataset.is_absolute():
        dataset = repo_root() / dataset
    manifest = read(dataset / "manifest.json")
    require(not manifest.get("fixture"), "A fixture dataset cannot be trained")
    config = dict(config)
    from ..scene.testsets import discover
    from ..core import sealed, verify
    test_path = config.get('testset')
    if not test_path:
        scene_ids = {r['scene_id'] for r in manifest['records']}
        require(len(scene_ids) == 1, 'Multi-scene training needs an explicitly combined test set')
        choices = discover(next(iter(scene_ids)))
        require(choices, 'Produce and register scene test proxies before training')
        test_path = max(choices, key=lambda p: p.stat().st_mtime_ns)
    testset = sealed(read(test_path))
    from ..proxy.testsets import validate
    if testset.get('schema') == 'worldharness-testset-v2':
        validate(testset)
    require(not testset.get('fixture'), 'Fixture test inputs cannot evaluate real training')
    require(testset.get('timing') not in ('before_training_supplement', 'post_training_supplement', 'during_training_supplement'),
            'Supplementary tests cannot select a new training experiment')
    from ..proxy.testsets import assert_disjoint
    for held_path in dict.fromkeys([Path(test_path), *[p for sid in {r['scene_id'] for r in manifest['records']} for p in discover(sid)]]):
        held = sealed(read(held_path))
        require(not {r['case_id'] for r in held['cases']} & {r['case_id'] for r in manifest['records']}
                and not {r['proxy']['sha256'] for r in held['cases']} & {r['proxy']['sha256'] for r in manifest['records']},
                'Training overlaps registered test inputs')
        held_cases = [read(verify(r['case'])) for r in held['cases'] if r.get('case')]
        if not held_cases: continue
        candidates = []
        for row in manifest['records']:
            source = row.get('source', {})
            if held.get('scene_id') in (None, row['scene_id']) and source.get('export'):
                candidates.append(read(Path(source['export']).parents[2] / 'cases' / source.get('case_id', row['case_id']) / 'case.json'))
        assert_disjoint(candidates, held_cases)
    sealed(manifest)
    test_copy = inputs / 'testset.json'
    write(test_copy, testset)
    config['testset'] = str(test_copy)
    config.setdefault('evaluation', {})
    config['evaluation'].setdefault('scoring', 'pair-quality')
    config['evaluation'].setdefault('agents', providers.get('agents', {}))
    reuse = config['evaluation'].get('reuse_from')
    if reuse:
        previous = Path(reuse).resolve()
        prior = read(previous / 'experiment.json')['config']
        require(read(prior['testset']) == testset, 'Shared evaluation test inputs differ')
        keys = ('agents', 'scoring', 'steps', 'seed', 'attention', 'blocks_to_swap', 'include_base')
        require(all(prior['evaluation'].get(k) == config['evaluation'].get(k) for k in keys),
                'Shared evaluation settings differ')
        require(all(read(p)['epoch'] == 0 for p in (previous / 'evaluation/tasks').glob('*/task.json')),
                'Only base evaluation may be shared with a fresh training experiment')
        require((previous / 'evaluation/evaluation.json').is_file(), 'Source evaluation is not initialized')
        config['evaluation']['reuse_from'] = str(previous)
        (root / 'evaluation').symlink_to(previous / 'evaluation', target_is_directory=True)
    selected = config.get('case_ids') or [r['case_id'] for r in manifest['records']]
    require(len(selected) == len(set(selected)) and set(selected) <= {r['case_id'] for r in manifest['records']},
            'Training selection contains duplicate or unknown case IDs')
    cache = Path(config.get('cache_root') or root / 'cache')
    import toml
    geometry = manifest['spec']
    (inputs / "dataset.toml").write_text(toml.dumps(dataset_toml(dataset, cache,
        frames=geometry['frames'], fps=geometry['fps'], size=geometry['size'], case_ids=selected)))
    model, processor = _model(providers)
    lora = {**LORA_DEFAULTS, **config.get("lora", {}),
            "dataset_config": str(inputs / "dataset.toml"),
            "dit": str(model / "diffusion_models/minimax_h3_ref2va_bf16.safetensors"),
            "output_name": config.get("output_name", OUTPUT_NAME),
            "logging_dir": str(output_root(config) / "tensorboard" / config["experiment"])}
    lora['save_every_n_epochs'] = 1
    config['lora'] = {**config.get('lora', {}), 'max_train_epochs': lora['max_train_epochs']}
    lora['metadata_reso'] = ','.join(str(v) for v in geometry['size'])
    require(not lora.get('save_last_n_epochs'),
            'Per-epoch evaluation requires preserving every numbered epoch checkpoint')
    if config.get("initial_lora"):
        require(sha256_file(config["initial_lora"]["path"]) == config["initial_lora"]["sha256"],
                "Initial LoRA SHA-256 differs")
        lora.update(network_weights=config["initial_lora"]["path"], initial_lora_sha256=config["initial_lora"]["sha256"])
    selected_ids = set(selected)
    members = [{"case_id": r["case_id"], "cohort": r["cohort"]}
               for r in manifest["records"] if r["case_id"] in selected_ids]
    cohorts = {r["cohort"] for r in members}
    if cohorts == {"new", "old"}:
        write(inputs / "mixing.json", {"schema": "worldharness-mixing-v1", "cases": members})
        lora.update(mixing_manifest=str(inputs / "mixing.json"), mixing_manifest_sha256=sha256_file(inputs / "mixing.json"))
    (inputs / "lora.toml").write_text(toml.dumps(lora))
    shutil.copyfile(dataset / "manifest.json", inputs / "dataset-manifest.json")
    snapshot = root / "source"
    runtime = {'source_root': str(snapshot), 'files': freeze_source(snapshot)}
    write(root / "experiment.json", {"schema": "worldharness-experiment-v1", "config": config, "created_at": now(),
                                     "git": git_manifest(), "dataset_sha256": manifest["sha256"],
                                     "pairs": len(selected), "cohorts": manifest.get("cohort_counts"), 'runtime': runtime})
    return root


def cache(root: Path, providers: dict, gpus):
    """Latent and text-encoder caches (one GPU per shard; skip existing)."""
    from concurrent.futures import ThreadPoolExecutor
    import toml
    from ..core import write_text
    require(gpus and len(gpus) == len(set(gpus)), 'Cache GPUs must be explicitly assigned')
    model, processor = _model(providers)
    dataset = root / "inputs" / "dataset.toml"
    config = toml.loads(dataset.read_text())
    uuids = gpu_uuids(gpus)
    shards = []
    for index, gpu in enumerate(uuids):
        rows = config['datasets'][index::len(uuids)]
        if not rows:
            continue
        path = root / 'inputs' / f'cache-shard-{index:02d}.toml'
        content = toml.dumps({**config, 'datasets': rows})
        if path.exists():
            require(path.read_text() == content, 'Frozen cache shard configuration changed')
        else:
            write_text(path, content)
        shards.append((gpu, path, index))

    def build(kind, shard):
        gpu, path, index = shard
        module = "minimax_h3_cache_latents" if kind == "latents" else "minimax_h3_cache_text_encoder_outputs"
        command = [sys.executable, "-m", f"musubi_tuner.{module}", "--dataset_config", str(path),
                   "--task", "ref2va", "--skip_existing", "--batch_size", "1", "--num_workers", "1"]
        if kind == "latents":
            command += ["--video_vae", str(model / "vae/minimax_h3_video_vae_fp16.safetensors"),
                        "--audio_vae", str(model / "vae/minimax_h3_audio_vae_fp32.safetensors")]
        else:
            command += ["--text_encoder", str(model / "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"),
                        "--processor", str(processor), "--text_cache_dtype", "bf16"]
        log_path = root / f'cache-{kind}-shard-{index:02d}.log'
        with log_path.open('a') as log:
            code = subprocess.run(command, cwd=runtime_source(root), env=_env([gpu], root), stdout=log, stderr=subprocess.STDOUT).returncode
        require(code == 0, f'{kind} caching failed; see {log_path}')

    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        for kind in ('latents', 'text'):
            list(pool.map(lambda shard: build(kind, shard), shards))


def train_command(root: Path, gpus, *, epochs=None, resume=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(len(gpus)),
               "--num_machines", "1", "--mixed_precision", "bf16", "--num_cpu_threads_per_process", "8",
               "--main_process_port", str(port), "--dynamo_backend", "no"]
    if len(gpus) > 1:
        command.append("--multi_gpu")
    command += ["--module", "aura.training.trainer", "--config_file", str(root / "inputs" / "lora.toml"),
                "--output_dir", str(root / "checkpoints")]
    if epochs:
        command += ["--max_train_epochs", str(epochs)]
    if resume:
        command += ["--resume", str(resume)]
    return command


def _train_once(root: Path, gpus, *, epochs=None, resume=None, dry_run=False):
    command = train_command(root, gpus, epochs=epochs, resume=resume)
    receipt = {"command": command, "gpus": list(gpus), "host": socket.gethostname(), "started_at": now(),
               "resume": str(resume) if resume else None}
    if dry_run:
        return receipt
    uuids = gpu_uuids(gpus)
    receipt["gpu_uuids"] = uuids
    write(root / f"train-{int(time.time())}.json", receipt)
    with (root / "console.log").open("a") as log:
        code = subprocess.run(command, cwd=runtime_source(root), env=_env(uuids, root), stdout=log, stderr=subprocess.STDOUT).returncode
    receipt.update(returncode=code, finished_at=now())
    write(root / "train-latest.json", receipt)
    require(code == 0, f"Training failed ({code}); see {root / 'console.log'}")
    return receipt


def _evaluation_worker(root, providers, gpu_uuid):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_uuid
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    from . import evaluation
    evaluation.work(Path(root), providers)


def run_evaluation_worker(root, providers, gpus):
    """Each assigned device claims pending cases from the same locked queue."""
    require(gpus, 'Evaluation inference requires an assigned GPU')
    import multiprocessing
    ctx = multiprocessing.get_context('spawn')
    workers = [ctx.Process(target=_evaluation_worker, args=(str(root), providers, device))
               for device in gpu_uuids(gpus)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    require(all(worker.exitcode == 0 for worker in workers),
            'Epoch inference interrupted; preserve evaluation tasks before resuming')


def evaluation_providers(providers, settings):
    validate_evaluation_devices(settings)
    overrides = {k: settings[k] for k in ('steps', 'blocks_to_swap', 'attention') if k in settings}
    return {**providers, 'video': {**providers.get('video', {}), **overrides}}


def train(root: Path, gpus, *, epochs=None, resume=None, dry_run=False, providers=None, evaluation_gpus=None):
    """Infer and score ready epochs on explicitly separate GPUs, or use the declared deferred mode.

    Training stays continuous with its full optimizer, scheduler and RNG resume contract.
    """
    config = read(root / 'experiment.json').get('config', {})
    if dry_run or not config.get('testset'):
        return _train_once(root, gpus, epochs=epochs, resume=resume, dry_run=dry_run)
    require(providers is not None and gpus, 'Automatic test inference needs providers and authorized GPUs')
    settings = config.get('evaluation', {})
    providers = evaluation_providers(providers, settings)
    reviewers = settings.get('agents') or providers.get('agents') or {}
    require(reviewers.get('reviewer'), 'Epoch scoring requires an explicit reviewer profile')
    devices = evaluation_gpus if evaluation_gpus is not None else settings.get('gpus')
    require(devices is not None, 'Ask the user which GPUs may train and which may infer. '
            'Declare evaluation_gpus explicitly; [] means evaluation on training GPUs after training.')
    require(isinstance(devices, (list, tuple)) and all(type(g) is int and g >= 0 for g in devices)
            and len(devices) == len(set(devices)), 'Invalid evaluation GPU assignment')
    require(not set(devices) & set(gpus), 'Concurrent inference GPUs must be separate from training GPUs')
    require(all(type(g) is int and g >= 0 for g in gpus) and len(set(gpus)) == len(gpus),
            'Invalid training GPU assignment')
    from ..core import write_new
    from uuid import uuid4
    write_new(root / 'authorizations' / (uuid4().hex + '.json'), {
        'source': 'explicit_caller_gpu_assignment', 'training_gpus': list(gpus),
        'evaluation_gpus': list(devices),
        'evaluation_mode': 'concurrent' if devices else 'after_training', 'at': now()})
    from ..reporting.training_report import publish as publish_report
    publish_report(root)
    testset = read(config['testset'])
    if devices:
        settings = {**settings, 'generation': providers['video'], 'reviewer': reviewers['reviewer']}
        evaluation_ids = gpu_uuids(devices)
        require(not set(evaluation_ids) & set(gpu_uuids(gpus)), 'Training and evaluation resolve to the same GPU')
        from .live import Supervisor
        service = Supervisor(root, providers, testset, settings, evaluation_ids)
        service.start()
        try:
            receipt = _train_once(root, gpus, epochs=epochs, resume=resume)
        finally:
            service.finish()
        from . import evaluation
        return {**receipt, 'evaluation': evaluation.status(root), 'report': str(root / 'report/index.html')}
    from ..reporting.training_report import LiveReport
    with LiveReport(root):
        receipt = _train_once(root, gpus, epochs=epochs, resume=resume)
        return _deferred_evaluation(root, gpus, config, providers, receipt)


def _deferred_evaluation(root, gpus, config, providers, receipt):
    from ..reporting.training_report import publish as publish_report
    from . import evaluation
    testset = read(config['testset'])
    settings = config.get('evaluation', {})
    checkpoints = epoch_checkpoints(root)
    require(checkpoints, 'Training produced no numbered epoch checkpoints for evaluation')
    reviewers = settings.get('agents') or providers.get('agents') or {}
    evaluation.plan(root, testset, policy=testset.get('policy', {}),
                    include_base=settings.get('include_base', False), seed=settings.get('seed', 42),
                    baseline=settings.get('baseline'), checkpoints=checkpoints,
                    generation=providers['video'], reviewer=reviewers['reviewer'])
    fresh, uncertain = evaluation.pending(root)
    require(not uncertain, 'Evaluation has uncertain tasks; reconcile before continuing')
    if fresh:
        run_evaluation_worker(root, providers, gpus)
    evaluation.review(root, testset, reviewers, max_calls=settings.get('max_review_calls'))
    evaluation.rank(root, testset)
    publish_report(root)
    return {**receipt, 'evaluation': evaluation.status(root), 'report': str(root / 'report/index.html')}


def latest_state(root: Path):
    """The newest complete epoch-boundary state, for `aw train resume`."""
    states = []
    for path in (root / "checkpoints").glob("*-state/resume.json"):
        value = json.loads(path.read_text())
        if value.get("status") == "complete" and value.get("updates_in_epoch") == 0:
            states.append((value["global_step"], path.parent, value))
    return max(states, key=lambda s: s[0]) if states else None


def epoch_checkpoints(root: Path, name=None):
    if name is None and (root / 'checkpoints/ready').is_dir():
        from .checkpoints import ready
        return ready(root, verify_contents=False)
    if name is None:
        config = read(root / 'experiment.json').get('config', {}) if (root / 'experiment.json').exists() else {}
        name = config.get('output_name', OUTPUT_NAME)
    rows = []
    for path in sorted((root / "checkpoints").glob(f"{name}-[0-9]*.safetensors")):
        epoch = int(path.stem.rsplit("-", 1)[1])
        rows.append({"epoch": epoch, "path": str(path)})
    return rows


def fixture_train(root: Path, epochs: int, *, dataset: Path, testset: Path, initial_lora=None):
    """CPU stand-in for training: numbered placeholder checkpoints, marked fixture (never a model)."""
    manifest = read(dataset / "manifest.json")
    require(manifest.get("fixture"), "fixture training only accepts a fixture dataset")
    if initial_lora:
        from ..core import verify
        verify(initial_lora)
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        path = root / "checkpoints" / f"{OUTPUT_NAME}-{epoch:06d}.safetensors"
        if not path.exists():
            path.write_text(f"FIXTURE CHECKPOINT epoch {epoch} - not a model\n")
    if not (root / "experiment.json").exists():
        write(root / "experiment.json", {"schema": "worldharness-experiment-v1", "fixture": True, "created_at": now(),
                                         "dataset_sha256": manifest["sha256"], "pairs": manifest["count"],
                                         "config": {"experiment": root.name, "dataset": str(dataset),
                                                    "testset": str(testset), "lora": {"max_train_epochs": epochs},
                                                    "initial_lora": initial_lora}})
    if not (root / "train-latest.json").exists():
        write(root / "train-latest.json", {"fixture": True, "returncode": 0, "finished_at": now()})
    return epoch_checkpoints(root)
