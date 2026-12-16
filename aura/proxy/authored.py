"""Replay sandbox-produced geometry and poses. The worker never imports a builder's program."""
from __future__ import annotations

import numpy as np

from ..core import identifier, require, verified_read
from ..world.geometry import primitive, rotate


def load_motion(binding):
    """Keep dense samples out of the shared batch state and bind them to the preview."""
    return verified_read(binding["candidate"])["motion"]


def bind_motion(motion, plan, candidate, family):
    source = motion["source"]
    require(isinstance(source, str) and source.strip() and len(source.encode()) <= 32768,
            "Provide a motion program up to 32 KiB")
    actors = motion["actors"]
    require(isinstance(actors, list) and 0 < len(actors) <= 32, "build(task) must return a list of actors")
    ids = [identifier(a["subject"]) for a in actors]
    require(len(set(ids)) == len(ids) and set(ids) <= {s["id"] for s in plan["subjects"]},
            "Each authored actor must be a distinct declared subject")
    other = {p["subject"] for p in plan.get("people", []) + plan.get("things", [])}
    require(not other.intersection(ids), "Remove authored actors from people and things")
    return {"subjects": ids, "family": family, "candidate": candidate}


def _part(part, name, frames):
    """Use the renderer's single clock. Coordinates are absolute metres, Z up."""
    samples = np.asarray(part["poses"], dtype=float)
    require(samples.ndim == 2 and len(samples) in (1, frames) and samples.shape[1] in (3, 7)
            and np.isfinite(samples).all() and np.abs(samples).max() <= 1e4,
            f"{name}: supply one or {frames} finite poses [x,y,z] or [x,y,z,qx,qy,qz,qw]")
    if samples.shape[1] == 7:
        norms = np.linalg.norm(samples[:, 3:], axis=1)
        require(np.allclose(norms, 1, atol=.01), f"{name}: rotation must be a unit quaternion")
        samples[:, 3:] /= norms[:, None]
    poses = [{"position": row[:3].tolist(), "quaternion": row[3:].tolist() or [0, 0, 0, 1],
              "exists": True} for row in samples]
    color = np.asarray(part.get("rgba", [.42, .63, .82, 1]), dtype=float)
    require(color.shape == (4,) and ((color >= 0) & (color <= 1)).all() and color[3] == 1,
            f"{name}: use opaque RGBA in [0,1]")
    if part.get("shape") == "mesh":
        from .motion.object_assets import validate_triangles

        validate_triangles(part)
        entity = dict(id=name, vertices=part["vertices"], indices=part["indices"], position=poses[0]["position"],
                      rgba=color.tolist(), scope="declared_completion", motion="fixed", collision=True)
    else:
        size = np.asarray(part["size"], dtype=float)
        require(size.shape == (3,) and ((size > 0) & (size <= 100)).all(), f"{name}: invalid dimensions")
        entity = primitive(part.get("shape", "box"), name, poses[0]["position"], size.tolist(), color.tolist(),
                           scope="declared_completion")
    entity["quaternion"] = poses[0]["quaternion"]
    return entity, poses if len(poses) == frames else poses * frames


def anchor(case, sid, frame):
    """Locate a rig from the torso and lowest actual vertex, even in a crouch."""
    tracks = case["entity_tracks"]
    body = tracks[sid + "-body"]["poses"][frame]
    bottom = min(pose["position"][2] + float(rotate(pose["quaternion"], e["vertices"])[:, 2].min())
                 for e in case["additions"] if e.get("motion_subject") == sid
                 for pose in [tracks[e["id"]]["poses"][frame]])
    return [*body["position"][:2], bottom]


def apply_motion(compiler, case, planned, subjects, centres):
    """Only case-owned parts can be animated here. World controls retain their own authority."""
    binding = planned["authored_motion"]
    actors = load_motion(binding)["actors"]
    require([a["subject"] for a in actors] == binding["subjects"], "Motion subject binding changed")
    require(sum(len(a["parts"]) for a in actors) <= 128, "Use at most 128 moving parts per shot")
    used = {e["id"] for e in compiler.world["entities"] + case["additions"]} | set(case["entity_tracks"])
    prior = {e["id"]: e for e in (compiler.initial_state or {}).get("additions", [])}
    times = np.linspace(0, 1, compiler.frames).tolist()
    kinds = {"person": "articulated_person", "animal": "animal", "object": "kinematic_object"}
    for actor in actors:
        sid, parts = actor["subject"], actor["parts"]
        require(parts and sid not in used and sid not in centres, f"Missing parts or occupied subject {sid}")
        kind = subjects[sid]["kind"]
        if kind == "person":
            require(any(p["id"] == "body" for p in parts), f"{sid}: name the torso body")
        for part in parts:
            name = sid + "-" + identifier(part["id"])
            require(name not in used, f"Duplicate part {name}")
            used.add(name)
            entity, poses = _part(part, name, compiler.frames)
            if name in prior:
                # Continuing a take must preserve the original mesh before framing.
                entity.update({k: prior[name][k] for k in ("vertices", "indices", "rgba")})
            entity.update(parent=sid, motion_subject=sid)
            case["additions"].append(entity)
            case["entity_tracks"][name] = {"times": times, "poses": poses}
        case["motion_subjects"].append({"id": sid, "group": sid, "kind": kinds[kind], "authored": True})
        centres[sid] = compiler._centre(case, sid)
