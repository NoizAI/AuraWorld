"""Train H3 LoRA adapters with the pinned musubi trainer under Accelerate.

Verify warm-start tensors, mix cohorts deterministically, record per-rank
optimizer metrics and save a numbered checkpoint for each epoch.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

from ..core import HarnessError

import torch

from .resume_state import ResumableTraining, atomic_json, sha256
from .sampler import CohortSampler, EpochMixedDataset, dataset_cohorts


def _musubi():
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, minimax_h3_setup_parser
    from musubi_tuner.training.parser_common import read_config_from_file, setup_parser_common
    from musubi_tuner.utils import train_utils
    return MiniMaxH3NetworkTrainer, minimax_h3_setup_parser, read_config_from_file, setup_parser_common, train_utils


def validate_initialization(args):
    path, expected = getattr(args, "network_weights", None), getattr(args, "initial_lora_sha256", None)
    if expected and (not path or sha256(path) != expected):
        raise HarnessError("Initial LoRA fingerprint changed")
    if path and not expected:
        raise HarnessError("Initial LoRA requires its frozen fingerprint (--initial_lora_sha256)")
    if getattr(args, "mixing_manifest", None) and sha256(args.mixing_manifest) != args.mixing_manifest_sha256:
        raise HarnessError("Frozen cohort membership changed")


def verify_loaded_adapter(network, path):
    from safetensors import safe_open
    state = network.state_dict()
    with safe_open(str(path), framework="pt", device="cpu") as source:
        if set(source.keys()) != set(state):
            raise HarnessError("Initial adapter keys do not match the trainable network")
        for key, tensor in state.items():
            initial, actual = source.get_tensor(key), tensor.detach().cpu()
            if initial.shape != actual.shape or not torch.equal(initial.to(actual.dtype), actual):
                raise HarnessError(f"Initial adapter did not load exactly: {key}")
    return len(state)


def build_trainer_class():
    MiniMaxH3NetworkTrainer, _, _, _, train_utils = _musubi()

    class HarnessTrainer(ResumableTraining, MiniMaxH3NetworkTrainer):
        def train(self, args):
            validate_initialization(args)
            return super().train(args)

        def _build_network(self, args, accelerator, transformer, vae, weight_dtype):
            # Keep forward outputs on their device; move only autograd's saved tensors.
            self.offload_activations = bool(getattr(args, 'gradient_checkpointing_cpu_offload', False))
            requested = getattr(args, 'gradient_checkpointing_cpu_offload', False)
            args.gradient_checkpointing_cpu_offload = False
            try:
                network = super()._build_network(args, accelerator, transformer, vae, weight_dtype)
            finally:
                args.gradient_checkpointing_cpu_offload = requested
            if getattr(args, "initial_lora_sha256", None):
                self.initial_adapter_tensors = verify_loaded_adapter(network, args.network_weights)
            return network

        def _build_optimizer_and_dataloader(self, args, accelerator, network, dataset, collator, transformer):
            result = list(super()._build_optimizer_and_dataloader(args, accelerator, network, dataset, collator, transformer))
            if not getattr(args, "mixing_manifest", None):
                return tuple(result)
            from torch.utils.data import DataLoader
            original = result[-1]
            sampler = CohortSampler(dataset_cohorts(dataset, args.dataset_config, args.mixing_manifest), args.seed)
            result[-1] = DataLoader(EpochMixedDataset(dataset, sampler), batch_size=1, sampler=sampler,
                                    collate_fn=original.collate_fn, num_workers=original.num_workers,
                                    persistent_workers=original.persistent_workers)
            if len(result[-1]) != len(original):
                raise HarnessError("Cohort mixing changed the number of training batches")
            self.cohort_sampler = sampler
            return tuple(result)

        def on_train_start(self, args, accelerator, network, transformer, optimizer):
            super().on_train_start(args, accelerator, network, transformer, optimizer)
            self.rank = accelerator.process_index
            self.metrics = Path(args.output_dir).parent / "metrics"
            self.metrics.mkdir(parents=True, exist_ok=True)
            self.metric_file = self.metrics / f"rank-{self.rank}.jsonl"
            self.update_started, self.micro_losses, self.measured_optimizer = None, [], optimizer
            self.condition_shapes = []
            self.probe_name, self.probe = next((n, p) for n, p in network.named_parameters()
                                               if p.requires_grad and "lora_up" in n)
            actual = getattr(optimizer, "optimizer", optimizer)
            atomic_json(self.metrics / f"rank-{self.rank}-initialization.json", {
                "mode": "resume" if args.resume else (
                    "warm_start_fresh_optimizer" if getattr(args, "initial_lora_sha256", None) else "fresh_adapter"),
                "initial_lora": getattr(args, "network_weights", None),
                "initial_lora_sha256": getattr(args, "initial_lora_sha256", None),
                "exact_loaded_tensors": getattr(self, "initial_adapter_tensors", 0),
                "optimizer_states_at_start": len(actual.state), "initial_step": self.initial_step,
                "sampler": self.cohort_sampler.state_dict() if hasattr(self, "cohort_sampler") else None})

        def process_batch(self, args, accelerator, transformer, network, batch, latents, noise,
                          noise_scheduler, dit_dtype, network_dtype, vae, global_step):
            if self.update_started is None:
                torch.cuda.synchronize(accelerator.device)
                torch.cuda.reset_peak_memory_stats(accelerator.device)
                self.update_started = time.perf_counter()
            offload = (torch.autograd.graph.save_on_cpu(pin_memory=True)
                       if getattr(self, 'offload_activations', False) else nullcontext())
            with offload:
                loss, metrics = super().process_batch(args, accelerator, transformer, network, batch, latents, noise,
                                                      noise_scheduler, dit_dtype, network_dtype, vae, global_step)
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError(f"Non-finite training loss at update {global_step}")
            self.micro_losses.append({k: float(v) for k, v in metrics.items()})
            self.condition_shapes.append({k: list(v.shape) for k, v in batch.items()
                                          if k.startswith('latents_ref_') and isinstance(v, torch.Tensor)})
            return loss, metrics

        def on_post_optimizer_step(self, args, accelerator, network, transformer, sync_gradients, global_step):
            super().on_post_optimizer_step(args, accelerator, network, transformer, sync_gradients, global_step)
            if not sync_gradients:
                return
            torch.cuda.synchronize(accelerator.device)
            probe = self.probe.detach().float().cpu()
            if not torch.isfinite(probe).all():
                raise FloatingPointError("Non-finite LoRA parameter after optimizer update")
            row = {"rank": self.rank, "step": global_step + 1, "world_size": accelerator.num_processes,
                   "seconds": time.perf_counter() - self.update_started, "losses": self.micro_losses,
                   "learning_rates": [g["lr"] for g in self.measured_optimizer.param_groups],
                   "peak_allocated_gib": torch.cuda.max_memory_allocated(accelerator.device) / 1024 ** 3,
                   "lora_probe": self.probe_name, "lora_probe_norm": float(torch.linalg.vector_norm(probe)),
                   "lora_probe_sha256": hashlib.sha256(probe.numpy().tobytes()).hexdigest(),
                   "condition_batches": self.condition_shapes}
            with self.metric_file.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            video = [x.get("loss/video") for x in self.micro_losses if "loss/video" in x]
            accelerator.print(f"MEASURE step={row['step']} seconds={row['seconds']:.3f} "
                              f"video_loss={sum(video) / max(1, len(video)):.6f} lr={row['learning_rates'][0]:.3e}",
                              flush=True)
            self.update_started, self.micro_losses = None, []
            self.condition_shapes = []

        def on_post_save(self, args, accelerator, network, transformer, ckpt_name, save_dtype, metadata, force_sync_upload):
            super().on_post_save(args, accelerator, network, transformer, ckpt_name, save_dtype, metadata, force_sync_upload)
            if ckpt_name == train_utils.get_last_ckpt_name(args.output_name):
                final = Path(args.output_dir) / ckpt_name
                numbered = final.with_name(train_utils.get_epoch_ckpt_name(args.output_name, int(metadata["ss_epoch"])))
                if numbered.exists():
                    raise FileExistsError(f"Refusing to replace epoch checkpoint: {numbered}")
                final.rename(numbered)
            else:
                numbered = Path(args.output_dir) / ckpt_name
            epoch = int(metadata['ss_epoch'])
            if accelerator.is_main_process and numbered.name == train_utils.get_epoch_ckpt_name(args.output_name, epoch):
                from .checkpoints import publish
                publish(Path(args.output_dir).parent, epoch, numbered, step=int(metadata.get('ss_steps', 0)))


    return HarnessTrainer


def main():
    _, setup_parser, read_config_from_file, setup_parser_common, _ = _musubi()
    parser = setup_parser(setup_parser_common())
    parser.add_argument("--initial_lora_sha256")
    parser.add_argument("--mixing_manifest")
    parser.add_argument("--mixing_manifest_sha256")
    args = read_config_from_file(parser.parse_args(), parser)
    args.dit_dtype = args.dit_dtype or "bfloat16"
    args.vae_dtype = args.vae_dtype or "bfloat16"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    build_trainer_class()().train(args)


if __name__ == "__main__":
    main()
