"""Assemble verified training pairs from adopted exports and previous datasets.

Exclude holdout matches by case ID, media hash and motion fingerprint.
Training records use an empty caption, silent audio and the proxy followed
by optional subject references. Real training requires independent approval.
"""
from __future__ import annotations

import json
import math
import random
import shutil
from fractions import Fraction
from pathlib import Path

from ..core import artifact, identifier, now, read, require, seal, sealed, sha256_file, verify, write, write_text
from ..core.paths import data_root
from ..contracts.conditioning import CONTRACT, from_export


def _clock(path, frames, size, fps):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        require((stream.width, stream.height) == tuple(size) and stream.average_rate == Fraction(fps),
                f"Wrong geometry/rate: {path}")
        count = sum(1 for _ in container.decode(video=0))
        audio = len(container.streams.audio)
    require(count >= frames, f"Decoded {count} frames; need {frames}: {path}")
    return {"frames": count, "audio_streams": audio}


def _pairs_from_export(path: Path, *, allow_fixture=False):
    manifest = sealed(read(path))
    require(manifest.get("schema") == "worldharness-export-v1", f"Not an export manifest: {path}")
    require(allow_fixture or not manifest.get("fixture"), f"Fixture exports never become training data: {path}")
    run_root = path.parents[2]
    for row in manifest["pairs"]:
        yield {"case_id": row["case_id"], "scene_id": row["scene_id"], "dataset_round": row["dataset_round"],
               "renderer": row["renderer"], "kind": row.get("kind"), "fingerprint": row.get("fingerprint"),
               "condition": row.get("condition") or from_export(run_root, row['case_id']),
               "proxy": {**row["proxy"], "path": str(run_root / row["proxy"]["path"])},
               "video": {**row["video"], "path": str(run_root / row["video"]["path"])},
               "source": {"export": str(path), "run": manifest["run"], "attempt": row["attempt"], "review": row["review"]}}


def _pairs_from_dataset(path: Path, *, allow_fixture=False):
    manifest = sealed(read(path))
    require(allow_fixture or not manifest.get("fixture"), f"Fixture datasets never become training data: {path}")
    for row in manifest["records"]:
        result = {k: row.get(k) for k in ("case_id", "scene_id", "dataset_round", "renderer", "kind", "fingerprint",
                                         "proxy", "video", "source", "condition")}
        if result['condition'] is None:
            source = result.get('source') or {}
            require(source.get('export'), 'Legacy dataset needs production provenance for subject conditions')
            result['condition'] = from_export(Path(source['export']).parents[2],
                                              source.get('case_id', row['case_id']))
        yield result


def assemble(spec: dict, *, root: Path | None = None, allow_fixture=False):
    """Freeze a dataset. `allow_fixture` exists only for CPU pipeline tests; such a dataset is
    marked `fixture: true` and real training refuses it."""
    root = root or data_root() / "datasets"
    folder = root / spec["id"]
    require(not (folder / "manifest.json").exists(), f"Dataset already frozen: {folder}")
    rows, loaded = [], []
    for source in spec["sources"]:
        if "export" in source:
            items = list(_pairs_from_export(Path(source["export"]), allow_fixture=allow_fixture))
        else:
            items = list(_pairs_from_dataset(Path(source["dataset"]), allow_fixture=allow_fixture))
        aliases = source.get('case_id_map')
        if aliases is not None:
            require(isinstance(aliases, dict) and set(aliases) == {r['case_id'] for r in items},
                    'case_id_map must name every source case exactly once')
            for item in items:
                original = item['case_id']
                identifier(aliases[original])
                item['case_id'] = aliases[original]
                item['source'] = {**item.get('source', {}),
                                  'case_id': item.get('source', {}).get('case_id', original)}
        loaded.append((source, sorted(items, key=lambda r: r["case_id"])))
    fixed = {}
    for source, items in loaded:
        if source.get("sample") != "auto":
            fixed[source["cohort"]] = fixed.get(source["cohort"], 0) + (source.get("sample") or len(items))
    for source, items in loaded:
        sample = source.get("sample")
        if sample == "auto":
            # Size this cohort from the mixture and the other cohorts (e.g. new:old = 2:1).
            target = spec.get("mixture") or {}
            others = [c for c in target if c != source["cohort"]]
            require(len(others) == 1 and fixed.get(others[0]), "sample 'auto' needs a two-cohort mixture")
            sample = math.floor(fixed[others[0]] * target[source["cohort"]] / target[others[0]] + 0.5)
            sample = min(sample, len(items))
        if sample is not None:
            require(sample <= len(items), "Sample larger than its source")
            items = random.Random(source.get("seed", 42)).sample(items, sample)
        for item in items:
            rows.append({**item, "cohort": source["cohort"]})
    ids = [r["case_id"] for r in rows]
    for row in rows:
        source = row.get('source') or {}
        if source.get('export'):
            case_path = Path(source['export']).parents[2] / 'cases' / source.get('case_id', row['case_id']) / 'case.json'
            if case_path.exists():
                require(read(case_path).get('split') != 'test', 'Test proxy inputs cannot enter a training dataset')
    require(len(ids) == len(set(ids)), "Duplicate case ids across sources")
    if spec.get("mixture"):
        counts = {c: sum(r["cohort"] == c for r in rows) for c in spec["mixture"]}
        target = spec["mixture"]
        require(all(counts[c] > 0 for c in target), f"Mixture {target} needs cases in every cohort: {counts}")
        ratio = counts["new"] / counts["old"]
        expected = target["new"] / target["old"]
        require(abs(ratio - expected) <= spec.get("mixture_tolerance", 0.05) * expected or
                abs(counts["old"] - counts["new"] / expected) <= 0.5,
                f"Cohort counts {counts} do not match the mixture {target}")
    from ..scene.testsets import discover
    holdouts = list(spec.get("holdouts") or ([spec["holdout"]] if spec.get("holdout") else []))
    for scene_id in {r['scene_id'] for r in rows}:
        holdouts.extend(str(p) for p in discover(scene_id))
    holdouts = sorted(set(holdouts))
    spec = {**spec, 'holdouts': holdouts}
    for holdout_path in holdouts:
        holdout = read(Path(holdout_path))
        if holdout.get('schema') == 'worldharness-testset-v2':
            from ..proxy.testsets import assert_disjoint
            tests = [read(verify(c['case'])) for c in holdout['cases']]
            candidates = []
            for row in rows:
                if row['scene_id'] != holdout['scene_id']:
                    continue
                source = row.get('source', {})
                require(source.get('export'), 'A proxy test holdout requires the source export for motion checks')
                export_root = Path(source['export']).parents[2]
                candidates.append(read(export_root / 'cases' / source.get('case_id', row['case_id']) / 'case.json'))
            assert_disjoint(candidates, tests)
        held_ids = {c["case_id"] for c in holdout["cases"]}
        held_hashes = {c["proxy"]["sha256"] for c in holdout["cases"]} | \
            {c["reference_video"]["sha256"] for c in holdout["cases"] if c.get("reference_video")}
        held_prints = {c["fingerprint"] for c in holdout["cases"] if c.get("fingerprint")}
        require(not held_ids & set(ids), "Training and test set share case ids")
        require(not held_hashes & ({r["proxy"]["sha256"] for r in rows} | {r["video"]["sha256"] for r in rows}),
                "Training and test set share proxy or video files")
        require(not held_prints & {r["fingerprint"] for r in rows if r.get("fingerprint")},
                "Training and test set share a case motion")
    (folder / "media").mkdir(parents=True, exist_ok=True)
    (folder / "records").mkdir(exist_ok=True)
    records = []
    for row in sorted(rows, key=lambda r: r["case_id"]):
        media = {}
        for role in ("proxy", "video"):
            source = Path(row[role]["path"])
            require(sha256_file(source) == row[role]["sha256"], f"Media changed: {row['case_id']} {role}")
            target = folder / "media" / f"{row['case_id']}-{role}.mp4"
            if not target.exists():
                shutil.copyfile(source, target)
            require(sha256_file(target) == row[role]["sha256"], f"Copy differs: {target}")
            clock = _clock(target, spec["frames"], spec["size"], spec["fps"])
            media[role] = {**artifact(target), **clock}
        require(media["proxy"]["audio_streams"] == 0, f"Proxy has audio: {row['case_id']}")
        references = []
        for index, ref in enumerate(row['condition']['references']):
            require(ref['role'] == 'subject_identity', 'Only subject identity images condition training')
            source = verify(ref['reference'])
            target = folder / 'media' / f"{row['case_id']}-subject-{index:02d}{source.suffix}"
            if not target.exists():
                shutil.copyfile(source, target)
            require(sha256_file(target) == ref['reference']['sha256'], 'Subject identity copy differs')
            references.append({**ref, 'reference': artifact(target)})
        condition = {'prompt': '', 'references': references}
        record = {"video_path": media["video"]["path"], "caption": "", "audio_mode": "silence",
                  "references": [{"type": "video", "path": media["proxy"]["path"]}] +
                                [{'type': 'image', 'path': ref['reference']['path']} for ref in references]}
        write_text(folder / "records" / f"{row['case_id']}.jsonl", json.dumps(record) + "\n")
        records.append({**row, "proxy": media["proxy"], "video": media["video"],
                        "condition": condition, "frames_used": [0, spec["frames"]], "audio_loss_weight": 0})
    mixing = {"schema": "worldharness-mixing-v1", "cases": [{"case_id": r["case_id"], "cohort": r["cohort"]} for r in records]}
    write(folder / "mixing.json", mixing)
    manifest = seal({"schema": "worldharness-dataset-v1", "id": spec["id"], "spec": spec, "contract": CONTRACT,
                     "records": records, "count": len(records), "fixture": bool(allow_fixture),
                     "cohort_counts": {c: sum(r["cohort"] == c for r in records) for c in {r["cohort"] for r in records}},
                     "created_at": now()})
    write(folder / "manifest.json", manifest)
    return folder


def dataset_toml(folder: Path, cache_root: Path, *, frames=192, fps=24, size=(768, 512), case_ids=None):
    """musubi dataset configuration: one dataset per case, per-case cache directories."""
    manifest = read(folder / "manifest.json")
    ids = case_ids or [r["case_id"] for r in manifest["records"]]
    return {"general": {"resolution": list(size), "batch_size": 1, "enable_bucket": False},
            "datasets": [{"video_jsonl_file": str(folder / "records" / f"{case}.jsonl"),
                          "cache_directory": str(cache_root / case), "target_frames": [frames],
                          "frame_extraction": "head", "source_fps": float(fps), "num_repeats": 1}
                         for case in ids]}
