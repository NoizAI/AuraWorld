"""Complete, verifiable resume state for H3 LoRA training.

Each saved state directory (`<output>/checkpoints/<name>-stepNNNNNNNN-state/`)
contains the LoRA training weights, optimizer, LR scheduler, per-rank Python/NumPy/
Torch/CUDA RNG states, per-rank dataloader sampler state and `resume.json`
(signature of all training settings + SHA-256 of every file). Resume is allowed
only at an epoch boundary, with the same data and the same number of processes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

from ..core import HarnessError

SIGNATURE_FIELDS = (
    "task", "dit", "network_module", "network_dim", "network_alpha", "network_dropout",
    "mixed_precision", "sdpa", "gradient_checkpointing", "blocks_to_swap",
    "optimizer_type", "optimizer_args", "learning_rate", "lr_scheduler", "lr_warmup_steps",
    "lr_scheduler_min_lr_ratio", "lr_scheduler_num_cycles", "lr_scheduler_power",
    "max_grad_norm", "gradient_accumulation_steps", "seed",
    "h3_video_loss_weight", "h3_audio_loss_weight", "h3_visual_cond_clean",
    "h3_audio_cond_clean", "h3_shift_video", "h3_shift_audio", "network_args",
    "max_data_loader_n_workers", "persistent_data_loader_workers",
)


def resolve_path(value) -> Path:
    """Training config paths are absolute or relative to the repository root."""
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parents[2] / path


def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def signature(args):
    values = {key: getattr(args, key, None) for key in SIGNATURE_FIELDS}
    values["dataset_config_sha256"] = sha256(resolve_path(args.dataset_config))
    for key in ("initial_lora_sha256", "mixing_manifest_sha256"):
        if getattr(args, key, None):
            values[key] = getattr(args, key)
    return values


def required_files(world_size):
    return {"model.safetensors", "optimizer.bin", "scheduler.bin"} | {
        f"{prefix}_{rank}.{suffix}" for rank in range(world_size)
        for prefix, suffix in (("random_states", "pkl"), ("data_progress", "pt"))}


def publish_state(folder, *, args, step, updates_per_epoch, world_size=1):
    folder = Path(folder)
    files = {p.name: p for p in folder.iterdir() if p.is_file()}
    missing = required_files(world_size) - files.keys()
    if missing:
        raise HarnessError(f"Training state is incomplete: missing {sorted(missing)}")
    value = {"status": "complete", "global_step": step, "world_size": world_size,
             "updates_per_epoch": updates_per_epoch, "completed_epochs": step // updates_per_epoch,
             "updates_in_epoch": step % updates_per_epoch, "planned_total_steps": args.max_train_steps,
             "signature": signature(args),
             "restores": ["training-precision LoRA", "optimizer", "LR scheduler", "Python RNG", "NumPy RNG",
                          "Torch CPU RNG", "Torch CUDA RNG", "dataloader sampler RNG", "training progress"],
             "files": {name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                       for name, p in files.items() if name != "resume.json"},
             "scope": "Resume with the same data and GPU count, at a completed epoch boundary."}
    atomic_json(folder / "resume.json", value)
    return value


def validate_resume(folder, args, *, world_size=None, updates_per_epoch=None):
    folder = Path(folder)
    value = json.loads((folder / "resume.json").read_text())
    if value.get("status") != "complete":
        raise HarnessError("Resume state was not published as complete")
    if not required_files(value["world_size"]) <= value["files"].keys():
        raise HarnessError("Resume manifest omits required training state files")
    if world_size is not None and value["world_size"] != world_size:
        raise HarnessError("Resume requires the original GPU/process count")
    if updates_per_epoch is not None and value["updates_per_epoch"] != updates_per_epoch:
        raise HarnessError("Resume would change the number of updates per epoch")
    if value["updates_in_epoch"]:
        raise HarnessError("Resume requires an epoch-boundary checkpoint")
    current, saved = signature(args), value["signature"]
    changed = [k for k in sorted(current.keys() | saved.keys()) if current.get(k) != saved.get(k)]
    if changed:
        raise HarnessError(f"Resume would change training settings: {changed}")
    if args.max_train_steps <= value["global_step"]:
        raise HarnessError("max_train_steps is the total target and must exceed the saved step")
    if (args.max_train_steps != value["planned_total_steps"]
            and getattr(args, "lr_scheduler", None) not in {"constant", "constant_with_warmup"}):
        raise HarnessError("Changing total steps changes this scheduler; keep the original total target")
    for name, record in value["files"].items():
        path = folder / name
        if Path(name).name != name or not path.is_file() or path.stat().st_size != record["bytes"] \
                or sha256(path) != record["sha256"]:
            raise HarnessError(f"Changed or incomplete resume state: {name}")
    return value


def restore_rng(folder, rank):
    import random
    import numpy as np
    import torch
    # Locally produced, hash-verified training state (not downloaded weights).
    state = torch.load(Path(folder) / f"random_states_{rank}.pkl", map_location="cpu", weights_only=False)
    random.setstate(state["random_state"])
    np.random.set_state(state["numpy_random_seed"])
    torch.set_rng_state(state["torch_manual_seed"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda_manual_seed"])


def sampler_generators(dataloader):
    sampler = dataloader.get_sampler() if hasattr(dataloader, "get_sampler") else dataloader.sampler
    # Accelerate's BatchSamplerShard wraps the BatchSampler; get_sampler() can
    # return None even though its nested RandomSampler owns the shuffle RNG.
    batch_sampler = getattr(dataloader, "batch_sampler", None)
    while sampler is None and batch_sampler is not None:
        sampler = getattr(batch_sampler, "sampler", None)
        batch_sampler = getattr(batch_sampler, "batch_sampler", None)
    return {name: g for name, g in {"sampler": getattr(sampler, "generator", None),
                                    "loader": getattr(dataloader, "generator", None)}.items() if g is not None}


class ResumableTraining:
    """Mixin for the musubi NetworkTrainer: saves and restores complete state."""
    initial_step = 0
    resume_info = None

    def train(self, args):
        args.save_state = True
        if not args.save_every_n_steps and not args.save_every_n_epochs:
            args.save_every_n_epochs = 1
        super().train(args)

    def _prepare_with_accelerator(self, *args, **kwargs):
        result = super()._prepare_with_accelerator(*args, **kwargs)
        self.state_dataloader = result[3]
        return result

    def _register_hooks_and_resume(self, args, accelerator, network):
        self.updates_per_epoch = math.ceil(len(self.state_dataloader) / args.gradient_accumulation_steps)
        if args.resume:
            self.resume_info = validate_resume(args.resume, args, world_size=accelerator.num_processes,
                                               updates_per_epoch=self.updates_per_epoch)
            self.initial_step = self.resume_info["global_step"]
        super()._register_hooks_and_resume(args, accelerator, network)
        if args.resume:
            import torch
            data = torch.load(Path(args.resume) / f"data_progress_{accelerator.process_index}.pt",
                              weights_only=True, map_location="cpu")
            if hasattr(self, "cohort_sampler"):
                previous = data["cohort_sampler"]
                self.cohort_sampler.set_epoch(previous["epoch"])
                if (self.cohort_sampler.state_dict() != previous
                        or data["next_epoch"] != self.resume_info["completed_epochs"]):
                    raise HarnessError("Saved cohort sampler order differs from the frozen mixture")
            generators = sampler_generators(self.state_dataloader)
            if generators.keys() != data["generators"].keys():
                raise HarnessError("Dataloader generators differ from saved state")
            for name, generator in generators.items():
                generator.set_state(data["generators"][name])
            self.state_dataloader.set_epoch(self.resume_info["completed_epochs"])
            restore_rng(args.resume, accelerator.process_index)
            accelerator.print(f"RESUMED step={self.initial_step} "
                              f"completed_epochs={self.resume_info['completed_epochs']}", flush=True)

    def save_training_state(self, args, accelerator, step, *, epoch=None, final=False):
        import torch
        folder = Path(args.output_dir) / f"{args.output_name}-step{step:08d}-state"
        accelerator.wait_for_everyone()
        receipt = folder / "resume.json"
        if receipt.is_file():
            value = json.loads(receipt.read_text())
            if value["status"] == "complete" and value["global_step"] == step:
                return
        if accelerator.is_main_process:
            folder.mkdir(parents=True, exist_ok=False)
        accelerator.wait_for_everyone()
        accelerator.save_state(str(folder))          # every rank saves its RNG state
        progress = {"generators": {n: g.get_state() for n, g in sampler_generators(self.state_dataloader).items()}}
        if hasattr(self, "cohort_sampler"):
            progress["cohort_sampler"] = self.cohort_sampler.state_dict()
            progress["next_epoch"] = step // self.updates_per_epoch
        torch.save(progress, folder / f"data_progress_{accelerator.process_index}.pt")
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            publish_state(folder, args=args, step=step, world_size=accelerator.num_processes,
                          updates_per_epoch=self.updates_per_epoch)
            accelerator.print(f"STATE_READY step={step} path={folder}", flush=True)
        accelerator.wait_for_everyone()
