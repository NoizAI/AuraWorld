"""Deterministic new/old cohort mixing (e.g. 2:1) with prefix-balanced order."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from ..core import HarnessError


class CohortSampler:
    """Visit every case once per epoch; at every prefix the new/old count differs from
    the target fraction by less than one sample. The order changes with the epoch."""

    def __init__(self, cohorts, seed=42):
        self.cohorts = list(cohorts)
        if set(self.cohorts) != {"new", "old"}:
            raise HarnessError("Mixing requires both new and old cases")
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.cohorts)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + 104729 * self.epoch)
        groups = {name: [i for i, v in enumerate(self.cohorts) if v == name] for name in ("new", "old")}
        for group in groups.values():
            rng.shuffle(group)
        count, total = len(groups["new"]), len(self)
        phase = rng.randrange(total)
        offsets = {"new": 0, "old": 0}
        for i in range(total):
            cohort = "new" if ((i + 1) * count + phase) // total > (i * count + phase) // total else "old"
            yield groups[cohort][offsets[cohort]]
            offsets[cohort] += 1

    def state_dict(self):
        order = list(self)
        return {"algorithm": "cohort-prefix-balanced-v1", "seed": self.seed, "epoch": self.epoch,
                "samples": len(self), "order_sha256": hashlib.sha256(json.dumps(order).encode()).hexdigest()}


class EpochMixedDataset:
    """Expose Accelerate's dataset epoch callback across sharded batch samplers."""

    def __init__(self, dataset, sampler):
        self.dataset, self.cohort_sampler = dataset, sampler

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]

    def set_epoch(self, epoch):
        self.cohort_sampler.set_epoch(epoch)

    def __getattr__(self, name):
        return getattr(self.dataset, name)


def dataset_cohorts(dataset_group, dataset_config, mixing_manifest):
    import toml
    rows = json.loads(Path(mixing_manifest).read_text())["cases"]
    by_id = {row["case_id"]: row["cohort"] for row in rows}
    configs = toml.load(dataset_config)["datasets"]
    configured = {Path(r["video_jsonl_file"]).stem: Path(r["video_jsonl_file"]).resolve() for r in configs}
    paths = [Path(d.video_jsonl_file).resolve() for d in dataset_group.datasets]
    ids = [p.stem for p in paths]
    if (len(by_id) != len(rows) or set(ids) != set(by_id) or len(ids) != len(set(ids))
            or set(configured) != set(ids) or any(configured.get(p.stem) != p for p in paths)
            or any(len(d) != 1 for d in dataset_group.datasets)):
        raise HarnessError("Mixing requires exactly one cached batch per frozen case")
    return [by_id[case] for case in ids]
