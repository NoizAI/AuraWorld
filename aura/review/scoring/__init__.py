"""Quantitative pair scoring, independent of scene packages and binary admission.

``prepare`` freezes evidence and rubric; ``execute`` uses the existing charged
agent transport. Training, test and later inference callers share this interface.
No operation here adopts data, selects GPUs, or changes production review records.
"""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from ...agents import run_charged
from ...agents.transport import request_binding
from ...core import artifact, digest, file_lock, read, require, seal, sealed, verify, write_new
from ...proxy.media import frames_at, inspect_video
from ..sampling import select
from ..workspace import _side_by_side
from .. import delivery, workspace as visual
from . import evidence as scoring_evidence, rubric
from .summary import summarize


def _identity(settings):
    return {**{key: settings.get(key) for key in (
        "transport", "model", "effort", "binary", "max_images", "max_image_side", "max_image_bytes", "sandbox")},
        "config_sha256": digest(settings.get("config", {}))}


def _verify(binding, root):
    return verify(binding) if Path(binding["path"]).is_absolute() else verify(binding, root)


def _prompt(packet):
    policy = packet["rubric"]
    sections = [
        ("Task requirements (data)", json.dumps(packet["intent"], ensure_ascii=False)),
        ("Terms and evidence roles", json.dumps(policy["glossary"], ensure_ascii=False)),
        ("Delivered evidence", json.dumps({
            "sampling": packet["sampling"], "video_frame_mapping": packet["video_frame_mapping"],
            "images_in_order": [{k: v for k, v in e.items() if k != "artifact"} for e in packet["evidence"]]})),
        ("Observation and assessment procedure", "\n".join(f"{i}. {step}" for i, step in enumerate(policy["procedure"], 1))),
        ("Scoring standard", json.dumps({
            "rubric": policy["id"], "rating_basis": policy["rating_basis"],
            "dimensions": {k: policy["dimensions"][k] for k in packet["applicable"]},
            "anchors": policy["anchors"], "defect_severity": policy["defect_severity"]})),
        ("Tool permissions", policy["workspace_instructions"]),
        ("Output field consistency", packet["output_schema"]["properties"]["defects"]["items"]["description"]),
    ]
    return "\n\n".join("## " + title + "\n" + body for title, body in sections)


def prepare(store, *, proxy, video, intent, settings, evaluator, producer,
            subject_references=(), appearance_references=(), controls=None):
    """Create an immutable scoring assignment and return its artifact binding.

    ``intent`` declares ``subjects`` as a list of {id, introduced?} objects and
    any action_events / camera / visual requirements. Subject references are
    {subject_id, path}; appearance references are evaluator-only image paths.
    Videos must have a common time origin and duration (within one source frame).
    Different frame rates are mapped by time, never by normalized clip position.
    """
    require(isinstance(intent, dict) and isinstance(intent.get("subjects"), list),
            "Scoring intent must explicitly declare subjects (an empty list is valid)")
    subjects = intent["subjects"]
    require(all(isinstance(s, dict) and isinstance(s.get("id"), str) and s["id"] for s in subjects),
            "Scoring subjects need IDs")
    subject_ids = {s["id"] for s in subjects}
    require(len(subject_ids) == len(subjects), "Duplicate scoring subjects")
    references = list(subject_references)
    require(all(r.get("subject_id") in subject_ids for r in references), "Undeclared subject reference")
    referenced = {r["subject_id"] for r in references}
    require(all(not s.get("introduced") or s["id"] in referenced for s in subjects),
            "Introduced subjects require identity references")
    require(isinstance(evaluator, str) and evaluator and isinstance(producer, str)
            and producer and evaluator != producer, "Evaluator must differ from producer")
    appearance_references = list(appearance_references)
    require(appearance_references, "Comprehensive scoring requires a GT appearance reference")
    scoring_evidence.require_permissions(settings)
    sources = {"proxy": artifact(Path(proxy).resolve()), "video": artifact(Path(video).resolve())}
    metadata = {name: inspect_video(verify(binding), max_seconds=float("inf"))
                for name, binding in sources.items()}
    p, v = metadata["proxy"], metadata["video"]
    require(abs(p["duration_seconds"] - v["duration_seconds"]) <= 1 / min(p["fps"], v["fps"]) + 1e-6,
            "Scoring videos must have matching durations")
    sampling = select(p["frame_count"], p["fps"], intent, controls)
    mapping = {str(f): min(v["frame_count"] - 1, round(f / p["fps"] * v["fps"]))
               for f in sampling["frames"]}
    folder = store.root / "scores" / uuid4().hex
    folder.mkdir(parents=True)
    decoded_proxy = frames_at(verify(sources["proxy"]), sampling["frames"])
    decoded_video = frames_at(verify(sources["video"]), mapping.values())
    evidence = []
    for frame in sampling["frames"]:
        path = folder / f"pair-{frame:06d}.png"
        _side_by_side(decoded_video[mapping[str(frame)]], decoded_proxy[frame], path,
                      label_left=f"generated frame {mapping[str(frame)]}", label_right=f"proxy frame {frame}")
        evidence.append({"id": f"pair-{frame}", "role": "paired_frame", "frame": frame,
                         "video_frame": mapping[str(frame)], "seconds": frame / p["fps"],
                         "artifact": artifact(path, store.root)})
    for index, reference in enumerate(references):
        evidence.append({"id": f"subject-{index}", "role": "subject_identity",
                         "subject_id": reference["subject_id"],
                         "artifact": artifact(Path(reference["path"]).resolve())})
    for index, path in enumerate(appearance_references):
        evidence.append({"id": f"appearance-{index}", "role": "appearance_reference",
                         "artifact": artifact(Path(path).resolve())})
    require(len(evidence) <= settings.get("max_images", 24), "Scoring evidence exceeds transport image limit")
    packet = {"schema": "pair-scoring-assignment-v1", "token": folder.name,
              "producer": producer, "evaluator": evaluator, "agent": _identity(settings),
              "intent": intent, "sources": sources, "metadata": metadata,
              "sampling": sampling, "video_frame_mapping": mapping, "evidence": evidence,
              "rubric": rubric.definition(),
              "applicable": [name for name in rubric.DIMENSIONS if name != "subjects" or subjects]}
    packet["workspace"] = scoring_evidence.prepare(folder, sources, metadata, sampling, evidence, settings)
    packet["output_schema"] = rubric.schema(packet)
    packet["prompt"] = _prompt(packet)
    write_new(folder / "assignment.json", seal(packet))
    return artifact(folder / "assignment.json", store.root)


def execute(store, assignment, settings, *, limit):
    """Score once, or recover a settled receipt without another send.

    Definite failures return FAILED with no numeric score; a new explicitly
    scheduled assignment is needed for another charged attempt. Open/UNCERTAIN
    calls are never resent. Shared REVIEW limits are enforced by run_charged.
    """
    path = verify(assignment, store.root)
    packet = sealed(read(path))
    folder = path.parent
    require(folder.parent == store.root / "scores" and folder.name == packet["token"],
            "Scoring assignment belongs to another store")
    require(packet["agent"] == {k: _identity(settings)[k] for k in packet["agent"]},
            "Scoring agent differs from frozen assignment")
    for binding in packet["sources"].values():
        _verify(binding, store.root)
    images = [_verify(e["artifact"], store.root) for e in packet["evidence"]]
    work = scoring_evidence.load(packet, store.root)
    with file_lock(folder / ".execute.lock"):
        if (folder / "outcome.json").exists():
            record = sealed(read(folder / "outcome.json"))
            require(record["assignment"] == assignment, "Scoring assignment binding changed")
            if record.get("agent_receipt"):
                receipt = read(verify(record["agent_receipt"], store.root))
                if receipt.get("output"):
                    verify(receipt["output"])
            if record.get("supplemental_evidence"):
                audit = read(_verify(record["supplemental_evidence"], store.root))
                for row in audit["images"]:
                    verify(row["image"], work["root"])
            return record
        # Exclude producer identities, epochs, split names and prior judgments from
        # evaluator text. Transport receipts retain the actual requested model.
        call = visual.workspace_call(packet['prompt'], packet['output_schema'], work, images,
                                     system=packet['rubric']['system'])
        call_id = "score-" + packet["token"]
        prior = store.snapshot().get("agent_calls", {}).get(call_id)
        if prior:
            status = prior["status"]
            if status not in ("SUCCEEDED", "FAILED"):
                return {"status": "UNCERTAIN" if status == "UNCERTAIN" else "PENDING",
                        "assignment": assignment, "call_id": call_id}
            receipt_binding = prior.get("receipt")
            receipt = read(verify(receipt_binding, store.root)) if receipt_binding else {}
            if receipt:
                require(receipt.get("status") == status and receipt.get("request") == request_binding(call, settings),
                        "Recovered scoring receipt differs from frozen request")
            output = read(verify(receipt["output"])) if status == "SUCCEEDED" else None
        else:
            if work:
                settings = visual.visual_settings(settings)
            result = run_charged(store, call_id, call, settings, folder / "agent", stage="REVIEW",
                                 limit=limit, case_id=call_id, attempt=packet["token"], retries=0)
            if result.status == "UNCERTAIN":
                return {"status": "UNCERTAIN", "assignment": assignment, "call_id": call_id}
            status, receipt, output = result.status, result.receipt, result.output
            receipt_binding = artifact(folder / "agent" / "receipt.json", store.root)
        record = _interpret(packet, assignment, call_id, call, images, work, receipt_binding, receipt, output)
        write_new(folder / "outcome.json", record)
        return record


def _interpret(packet, assignment, call_id, call, images, work, receipt_binding, receipt, output):
    """One interpretation path for first execution and explicit local revalidation."""
    record = {"assignment": assignment, "call_id": call_id, "agent_receipt": receipt_binding,
              "status": "FAILED", "real_model": receipt.get("real_model"),
              "actual_model": receipt.get("actual_model"),
              "evaluator_profile_sha256": digest(packet["agent"])}
    if receipt.get('status') == "SUCCEEDED":
        try:
            sent = delivery.check(receipt, system=call.system, prompt=call.prompt, schema=call.schema, images=images)
            record["delivery"] = sent
            require(sent["status"] != "no_images", "Scoring images were not delivered")
            supplemental, binding = scoring_evidence.supplemental(work)
            if binding:
                record["supplemental_evidence"] = binding
            quality = rubric.calculate(packet, output, supplemental=supplemental)
            record.update(quality, status="SCORED")
        except (ValueError, TypeError, KeyError) as error:
            record["reason"] = "Invalid quantitative reply: " + str(error)
    else:
        record["reason"] = "Agent technical failure; no quality score"
    return seal(record)



def revalidate(store, assignment, settings):
    """Explicitly reinterpret a settled successful answer after a validator correction.

    Does not send, retry, replace the rubric or overwrite the original failure.
    Returns the binding of a new immutable outcome with its predecessor attached.
    """
    folder = verify(assignment, store.root).parent
    packet = sealed(read(verify(assignment, store.root)))
    original = sealed(read(folder / 'outcome.json'))
    require(original['status'] == 'FAILED', 'Revalidation is only for failed interpretation')
    require(packet['agent'] == {k: _identity(settings)[k] for k in packet['agent']}, 'Scoring profile changed')
    for binding in packet['sources'].values():
        _verify(binding, store.root)
    images = [_verify(e['artifact'], store.root) for e in packet['evidence']]
    work = scoring_evidence.load(packet, store.root)
    call = visual.workspace_call(packet['prompt'], packet['output_schema'], work, images,
                                 system=packet['rubric']['system'])
    receipt = read(verify(original['agent_receipt'], store.root))
    require(receipt['status'] == 'SUCCEEDED' and receipt['request'] == request_binding(call, settings),
            'Revalidation requires the original settled successful agent receipt')
    output = read(verify(receipt['output']))
    result = _interpret(packet, assignment, original['call_id'], call, images, work,
                        original['agent_receipt'], receipt, output)
    result = seal({**result, 'revalidates': artifact(folder / 'outcome.json', store.root),
                   'validator': artifact(Path(rubric.__file__).resolve())})
    target = folder / 'revalidations' / (uuid4().hex + '.json')
    write_new(target, result)
    return artifact(target, store.root)


__all__ = ["prepare", "execute", "revalidate", "summarize"]
