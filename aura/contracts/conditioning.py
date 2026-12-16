"""Shared empty-caption and subject-identity input contract for trained renderers."""
from pathlib import Path

from ..core import artifact, read, require, sealed, verify


POLICY = "proxy_subject_identity"
CONTRACT = {"condition": POLICY, "caption": "", "audio_mode": "silence",
            "reference_order": ["proxy", "subject_identity"]}


def images(condition):
    """Resolve the model inputs; scene and repair references never belong here."""
    require(condition.get("prompt") == "", "Trained renderer requires an empty prompt")
    refs = condition["references"]
    require(len(refs) <= 9 and all(r.get("role") == "subject_identity" and r.get("subject_id") for r in refs),
            "Trained renderer accepts only named subject identity references")
    require(len({r["subject_id"] for r in refs}) == len(refs), "Duplicate subject identity")
    return [str(verify(r["reference"])) for r in refs]


def handoff_binding(run_root, case_id, config):
    """A selected pilot binds its single handoff on the run. Rounds bind one per case."""
    binding = config.get("round", {}).get("proxy_handoff")
    if binding:
        return binding
    path = Path(run_root) / "cases" / case_id / "proxy-handoff.json"
    if path.is_file():
        return sealed(read(path))["source_handoff"]


def from_export(run_root, case_id):
    """Read only introduced-subject identities; the scene appearance is not a condition."""
    config_path = Path(run_root) / 'run.json'
    if not config_path.exists():
        return {'prompt': '', 'references': []}
    config = sealed(read(config_path))
    binding = handoff_binding(run_root, case_id, config)
    if not binding:
        return {'prompt': '', 'references': []}
    path = verify(binding)
    handoff = sealed(read(path))
    require(handoff['case_id'] == case_id, 'Subject condition belongs to another case')
    subjects = handoff.get('subject_references', handoff.get('video_references', {}))
    if handoff.get('schema') == 'worldharness-proxy-handoff-v3':
        expected = {s['id'] for s in handoff['intent'].get('subjects', [])}
        require(set(subjects) == expected, 'Introduced subjects need their frozen identity references')
    refs = [{'subject_id': sid, 'role': 'subject_identity', 'kind': row.get('kind', 'subject'),
             'reference': artifact(verify(row['identity'], path.parent))}
            for sid, row in sorted(subjects.items())]
    require(len(refs) <= 9, 'H3 supports at most nine subject identity images')
    return {'prompt': '', 'references': refs}
