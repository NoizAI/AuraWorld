"""Select reference frames and compute crop bounds in proxy pixels.

For defects, use the reviewer's frame. Opening views use frame zero.
For subjects, compare projections across the shot for visibility and support.
"""
from __future__ import annotations

from ....core import require

PURPOSES = ("subject", "opening_view", "defect_region")
#: `box=WHOLE_FRAME`: the reference covers the whole view (used when one of its defects gave no region).
WHOLE_FRAME = "whole_frame"
SELECTION_SCHEMA = "worldharness-reference-selection-v1"
# What `projection(case, frame)` returns for the case's subject at one proxy frame (or None when
# the proxy has nothing to say about that frame). Bounding boxes are proxy-frame pixels.
PROJECTION_FIELDS = ("visible", "in_frame", "bbox", "visible_fraction", "cut_by_frame", "support_visible",
                     "support_bbox", "occluded_parts")
# Scene-package settings (`review.json` repair.reference_selection): crop margins as fractions of
# the required box. `neighbors` / `check_targets` are read for the crop source order only.
SETTINGS = {"neighbors": {}, "check_targets": {}, "crop_margin": 0.15, "subject_crop_margin": 0.2}


def settings(scene_review: dict) -> dict:
    value = (scene_review.get("repair") or {}).get("reference_selection") or {}
    unknown = set(value) - set(SETTINGS)
    require(not unknown, f"Unknown reference_selection settings: {sorted(unknown)}")
    merged = {**SETTINGS, **value}
    for key in ("crop_margin", "subject_crop_margin"):
        require(isinstance(merged[key], (int, float)) and 0 <= merged[key] <= 1,
                f"reference_selection.{key} must be a fraction in [0, 1]")
    for key in ("neighbors", "check_targets"):
        require(isinstance(merged[key], dict) and all(isinstance(v, list) for v in merged[key].values()),
                f"reference_selection.{key} must map a name to a list of structure ids")
    return merged


def joint_state(world, case, frame, frames) -> dict:
    """Every world joint's value at `frame` (unlisted joints stay at the world's initial pose)."""
    from ....world.geometry import interpolate
    fraction = frame / max(frames - 1, 1)
    tracks = case.get("joints", {})
    return {name: round(float(interpolate(tracks[name], fraction)), 6) if name in tracks else 0.0
            for name in sorted(world.get("joints", {}))}


def _area(box):
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0) if box else 0


def _union(boxes):
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _record(purpose, frame, fps, *, reason, visible, occluded=(), joints, candidates, **details):
    from ....prompting import frame_selection
    base = frame_selection(frame=frame, fps=fps, reason=reason, visible=list(visible), occluded=list(occluded),
                           joint_state=joints, candidates=candidates)
    return {"schema": SELECTION_SCHEMA, "purpose": purpose, "status": "SELECTED", **base, **details}


def select(purpose, *, world, case, frames, fps, size=None, subject_ids=(), projection=None, frame=None,
           box=None, defect=None) -> dict:
    """Choose (or check a requested) proxy frame for one reference image. See the module doc.

    `size` is the proxy frame size in pixels (a crop's coordinates are scaled from it).
    """
    require(purpose in PURPOSES, f"Reference purpose must be one of {PURPOSES}, got {purpose!r}")
    size = list(size) if size else None
    if purpose == "opening_view":
        require(frame in (None, 0), f"An opening-view reference uses proxy frame 0, not {frame}")
        return _record(purpose, 0, fps, reason="opening-view references always use proxy frame 0",
                       visible=["the opening view"], joints=joint_state(world, case, 0, frames), candidates=[0],
                       targets=[], rejected=[], scores=[], limitation=None, size=size)
    if purpose == "subject":
        return _subject(world, case, frames, fps, subject_ids, projection, frame, size)
    return _defect_region(world, case, frames, fps, frame, box, defect, size)


def _defect_region(world, case, frames, fps, frame, box, defect, size):
    """A reference at exactly the reviewer's frame, covering the region it named."""
    require(frame is not None or (isinstance(defect, dict) and defect.get("proxy_frame") is not None),
            "A defect reference needs the reviewer's proxy frame (proxy_frame)")
    defect = defect or {}
    index = defect.get("proxy_frame") if frame is None else frame
    require(type(index) is int and 0 <= index < frames, f"Proxy frame {index} is not a frame of the proxy")
    # `box` overrides the defect's own region; WHOLE_FRAME says the view has no single region.
    region = None if box is WHOLE_FRAME else (box or defect.get("region"))
    if region is not None:
        require(isinstance(region, dict) and all(k in region for k in ("x0", "y0", "x1", "y1")),
                "A defect region is a box {x0, y0, x1, y1} in fractions of the picture")
        require(all(0 <= region[k] <= 1 for k in ("x0", "y0", "x1", "y1"))
                and region["x1"] > region["x0"] and region["y1"] > region["y0"],
                f"Defect region {region} is empty or outside the picture")
        region = {k: float(region[k]) for k in ("x0", "y0", "x1", "y1")}
    named = defect.get("structure_id") if isinstance(defect.get("structure_id"), str) else None
    reason = (f"the reviewer saw the {defect.get('error_type') or 'defect'} at proxy frame {index}"
              + ("; the reference covers the region it enlarged" if region is not None else
                 "; the whole frame is the region (no region was recorded)"))
    return _record("defect_region", index, fps, reason=reason,
                   visible=[named or defect.get("structure") or "the reviewed view"],
                   joints=joint_state(world, case, index, frames), candidates=[index],
                   targets=[named] if named else [], rejected=[], scores=[], limitation=None,
                   size=size, region=region, defect={k: defect.get(k) for k in
                                                     ("structure", "structure_id", "video_frame", "proxy_frame",
                                                      "error_type", "check", "reason") if k in defect})


def _subject(world, case, frames, fps, subject_ids, projection, frame, size):
    require(subject_ids, "A subject reference needs the ids of what the case introduces")
    require(callable(projection), "A subject reference needs the proxy's per-frame subject projection "
                                  "(an interface the proxy session provides)")
    scores, rejected = [], []
    for index in range(frames):
        p = projection(case, index)
        if not p or not p.get("visible"):
            rejected.append({"frame": index, "reason": "subject not visible"})
            continue
        missing = [k for k in PROJECTION_FIELDS if k not in p]
        require(not missing, f"Subject projection at frame {index} lacks {missing}")
        complete = p["in_frame"] == "full" and not p["cut_by_frame"] and bool(p["support_visible"])
        scores.append({"frame": index, "complete": complete, "visible_fraction": p["visible_fraction"],
                       "area": _area(p["bbox"]), "projection": dict(p)})
    candidates = [s["frame"] for s in scores]
    if frame is not None:
        refused = next((r for r in rejected if r["frame"] == frame), None)
        require(not refused, f"Frame {frame} cannot be a subject reference: the subject is not visible there")
        require(frame in candidates, f"Frame {frame} has no subject projection")
    complete = [s for s in scores if s["complete"]]
    order = lambda s: (-s["visible_fraction"], -s["area"], s["frame"])
    if not complete:
        return {"schema": SELECTION_SCHEMA, "purpose": "subject", "status": "NEEDS_CAMERA_OR_PROXY",
                "reason": "no candidate frame shows the whole new subject with its support; change the camera or "
                          "the proxy and review again (a crop is not the default substitute)",
                "candidates": candidates, "rejected": rejected,
                "scores": [{k: v for k, v in s.items() if k != "projection"} for s in sorted(scores, key=order)],
                "crop_default": False, "subject": sorted(subject_ids), "size": size}
    if frame is not None:
        chosen = next(s for s in scores if s["frame"] == frame)
        require(chosen["complete"], f"Frame {frame} does not show the whole subject with its support; "
                                    f"frame {sorted(complete, key=order)[0]['frame']} does")
        reason = "requested frame; shows the whole subject and its support"
    else:
        chosen = sorted(complete, key=order)[0]
        reason = (f"shows the whole subject and its support, unclipped, with the largest visible fraction "
                  f"({chosen['visible_fraction']:g}) of {len(candidates)} projected candidates")
    p = chosen["projection"]
    return _record("subject", chosen["frame"], fps, reason=reason,
                   visible=sorted(subject_ids), occluded=list(p.get("occluded_parts") or []),
                   joints=joint_state(world, case, chosen["frame"], frames), candidates=candidates,
                   subject={"ids": sorted(subject_ids), **{k: p[k] for k in PROJECTION_FIELDS}},
                   targets=sorted(subject_ids), rejected=rejected,
                   scores=[{k: v for k, v in s.items() if k != "projection"} for s in sorted(scores, key=order)],
                   limitation=None, size=size)



def introduces(world, case) -> list:
    """Return introduced entity IDs, including the subject name for pre-manifest cases."""
    from ....contracts.content import read as read_content
    content = read_content(case, world)
    ids = [eid for subject in content['introduced_subjects'] for eid in subject['entities']]
    if content['compatibility'] and case.get("subject"):
        ids.append(str(case["subject"]))
    return sorted(set(ids))


def for_run(run, case_id, purpose, *, projection=None, frame=None, introduces=None, box=None, defect=None) -> dict:
    """Select a frame using the supplied content declaration or infer additions from the case."""
    case = run.case(case_id)
    new = sorted(introduces) if introduces is not None else globals()["introduces"](run.scene.world, case)
    record = select(purpose, world=run.scene.world, case=case, frames=run.config["proxy"]["frames"],
                    fps=run.config["proxy"]["fps"], size=run.config["proxy"].get("size"), subject_ids=new,
                    projection=projection, frame=frame, box=box, defect=defect)
    if record["status"] == "SELECTED" and purpose != "subject" and new:
        # Record whether the new subject is in the picture: a library entry needs it (references.add).
        seen = projection(case, record["frame"]) if callable(projection) else None
        if seen is None:
            # Unknown counts as possibly visible, so the image stays with its case (references.add).
            record["visible"] = record["visible"] + new
            record["subject_visibility"] = "UNKNOWN"
        elif seen.get("visible"):
            record["visible"] = record["visible"] + new
            record["subject_visibility"] = "VISIBLE"
        else:
            record["subject_visibility"] = "NOT_VISIBLE"
    return record


def required_box(selection, image_size, *, margin) -> list:
    """Compute the minimum crop in image pixels, including margins and any subject support."""
    size = selection.get("size")
    require(size, "The selection has no proxy frame size; a crop cannot be scaled")
    if selection["purpose"] == "subject":
        subject = selection["subject"]
        boxes = [subject.get("bbox"), subject.get("support_bbox")]
        require(subject.get("bbox") and subject.get("support_bbox"),
                "A subject crop needs the projection boxes of the subject and its support")
    else:
        require(selection["purpose"] == "defect_region", f"No crop rule for a {selection['purpose']} reference")
        region = selection.get("region")
        boxes = [[region["x0"] * size[0], region["y0"] * size[1], region["x1"] * size[0],
                  region["y1"] * size[1]]] if region else [[0, 0, size[0], size[1]]]
    box = _union(boxes)
    sx, sy = image_size[0] / size[0], image_size[1] / size[1]
    box = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
    w, h = box[2] - box[0], box[3] - box[1]
    out = [int(box[0] - margin * w), int(box[1] - margin * h), int(round(box[2] + margin * w + 0.4999)),
           int(round(box[3] + margin * h + 0.4999))]
    return [max(0, out[0]), max(0, out[1]), min(image_size[0], out[2]), min(image_size[1], out[3])]


def check_crop(crop_box, image_size, required) -> list:
    """A rectangle inside the image that contains `required` (not cut too tight)."""
    require(isinstance(crop_box, (list, tuple)) and len(crop_box) == 4 and all(type(v) is int for v in crop_box),
            "A crop is a rectangle of four whole pixels [left, top, right, bottom]")
    left, top, right, bottom = crop_box
    require(0 <= left < right <= image_size[0] and 0 <= top < bottom <= image_size[1],
            f"crop_box {list(crop_box)} is outside the {list(image_size)} image")
    require(left <= required[0] and top <= required[1] and right >= required[2] and bottom >= required[3],
            f"crop_box {list(crop_box)} is too tight: it must contain {required} (the targets, their "
            "neighbours or the whole subject and its support, with margin)")
    return list(crop_box)
