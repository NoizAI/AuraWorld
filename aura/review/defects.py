"""Validate the defects supporting an independent VIDEO verdict.

REWORK requires defects tied to failed checks and inspected frames. PASS
requires an empty list. Optional regions locate the proxy view used for repair.
"""
from __future__ import annotations

from ..core import require

MAX_REASON = 600
# Types that need not name one declared structure (also used to rank fixture/library choices).
# Any type may use null for a visible place absent from the scene's declared ids.
STRUCTURE_FREE_ERROR_TYPES = frozenset({
    "route_coverage", "temporal_discontinuity", "appearance_identity_change", "proxy_gt_conflict",
    "subject_plausibility"})


def schema(checks, error_types, frames, total_frames, *, supplemental=False, checklist=True, structures=None):
    """Build the defect array schema for the available evidence.

    With checklist=False, the structure field describes a visible place.
    When the scene declares IDs, structure_id must name one or be null.
    """
    check_enum = sorted(checks)
    type_enum = sorted(error_types)
    ids = sorted({str(s) for s in (structures or []) if isinstance(s, str) and s.strip()})
    box = {
        "type": "object", "additionalProperties": False,
        "required": ["x0", "y0", "x1", "y1"],
        "properties": {key: {"type": "number", "minimum": 0, "maximum": 1}
                       for key in ("x0", "y0", "x1", "y1")},
        "description": (("The defect's region in normalized coordinates of the original full PROXY "
                         "frame at proxy_frame (origin top-left), never the generated frame, pair image "
                         "or enlarged crop. With separate crop boxes, use the RIGHT/proxy box. "
                         "If only a generated-frame box is known, omit region so the reference uses "
                         "the whole proxy frame.") if not checklist else
                        "The defect's region in fractions of the picture (origin top-left), "
                        "measured on the enlarged view you took."),
    }
    item = {
        "type": "object", "additionalProperties": False,
        "required": ["structure", "video_frame", "proxy_frame", "error_type", "check", "reason"],
        "properties": {
            "structure": {"type": "string", "minLength": 2, "maxLength": 120,
                          "description": ("The checklist structure's own name (or id); for a route "
                                          "or transition defect, the place it happens.") if checklist else
                                         ("The part or place in the picture this defect is about, named "
                                          "as it appears there (which surface, which side of the view, "
                                          "which region); for a route or transition defect, the place "
                                          "it happens. Be specific enough that the same place can be "
                                          "found again in the proxy.")},
            "video_frame": {"type": "integer", "minimum": 0,
                            **({} if supplemental else {"enum": sorted(frames)})},
            "proxy_frame": {"type": ["integer", "null"], "description":
                            "The proxy frame where this flaw is clearest; a reference picture is made at "
                            "this view to repair it. Flaws visible in the same view share one proxy_frame. "
                            "Null for a defect about time (route, order, transition)."},
            "error_type": {"type": "string", "enum": type_enum},
            "check": {"type": "string", "enum": check_enum},
            "reason": {"type": "string", "minLength": 20, "maxLength": MAX_REASON},
            "region": box,
        },
    }
    if ids:
        item["properties"]["structure_id"] = {
            "type": ["string", "null"], "enum": ids + [None],
            "description": "The declared structure this defect is about, chosen from the scene's ids, or "
                           "null when it is about time, a transition, an identity change or a place the "
                           "scene does not declare. Required.",
        }
        item["required"] = [*item["required"], "structure_id"]
    return {"type": "array", "items": item}


def validate(rows, *, verdict, checks, frames, supplemental=(), error_types=(), total_frames=None,
             structures=None):
    """Check each defect against the verdict, failed checks, frame evidence and scene IDs."""
    require(isinstance(rows, list), "defects must be a list")
    allowed_frames = set(frames) | set(supplemental)
    ids = sorted({str(s) for s in (structures or [])})
    failing = {name for name, value in checks.items() if value == "REWORK"}
    seen = set()
    for index, row in enumerate(rows):
        where = f"defect {index + 1}"
        require(isinstance(row, dict), f"{where} must be an object")
        for key in ("structure", "video_frame", "error_type", "check", "reason"):
            require(key in row, f"{where} needs a {key}")
        if ids:
            require("structure_id" in row, f"{where} needs a structure_id (a scene id, or null for a "
                                          "route, transition or identity defect)")
            structure_id = row["structure_id"]
            if structure_id is not None:
                require(isinstance(structure_id, str) and structure_id in ids,
                        f"{where} names structure_id {structure_id!r}, which this scene does not declare "
                        f"({ids})")
        require(isinstance(row["reason"], str) and len(row["reason"].strip()) >= 20,
                f"{where} needs a reason of at least 20 characters: say what is wrong there")
        require(len(row["reason"]) <= MAX_REASON, f"{where} reason is over {MAX_REASON} characters")
        require(row["check"] in checks, f"{where} names check {row['check']!r}, which this review does not have")
        require(row["check"] in failing,
                f"{where} fails check {row['check']!r}, but the review passed that check; a defect and the "
                "check it fails must agree")
        if error_types:
            require(row["error_type"] in error_types,
                    f"{where} names error type {row['error_type']!r}, which this policy does not define")
        frame = row["video_frame"]
        require(type(frame) is int, f"{where} video_frame must be a whole frame index")
        require(frame in allowed_frames,
                f"{where} cites frame {frame}, which is neither a prescribed frame nor one you said you "
                f"inspected ({sorted(allowed_frames)})")
        if total_frames is not None:
            require(0 <= frame < total_frames, f"{where} cites frame {frame}, outside the video")
        proxy = row.get("proxy_frame")
        require(proxy is None or (type(proxy) is int and 0 <= proxy),
                f"{where} proxy_frame must be a frame index or null")
        if total_frames is not None and proxy is not None:
            require(proxy < total_frames, f"{where} compares against proxy frame {proxy}, outside the video")
        region = row.get("region")
        if region is not None:
            require(isinstance(region, dict) and all(k in region for k in ("x0", "y0", "x1", "y1")),
                    f"{where} region needs x0, y0, x1, y1")
            require(all(0 <= region[k] <= 1 for k in ("x0", "y0", "x1", "y1")),
                    f"{where} region must be in fractions of the picture")
            require(region["x1"] > region["x0"] and region["y1"] > region["y0"],
                    f"{where} region is empty: x1 must exceed x0 and y1 exceed y0")
        # Deduplicate by declared ID when possible. Reviewers may describe the same place differently.
        named = row.get("structure_id")
        key = (named if isinstance(named, str) and named.strip() else row["structure"], frame,
               row["error_type"])
        require(key not in seen, f"{where} repeats {key}: one row per structure, frame and error type")
        seen.add(key)

    if verdict == "REWORK":
        require(rows, "A REWORK verdict must name at least one defect: a failing check with no defect "
                      "cannot be repaired")
    else:
        require(not rows, "A PASS verdict cannot carry a defect; a difference within tolerance is not a "
                          "defect, and an out-of-tolerance one is REWORK")


def lines(defects):
    """Format one line per defect for the proposer and report, prefixed by any declared structure ID."""
    out = []
    for row in defects or []:
        proxy = row.get("proxy_frame")
        where = f"video frame {row['video_frame']}"
        if proxy is not None:
            where += f" (proxy frame {proxy})"
        named = row.get("structure_id")
        lead = f"[{named}] " if isinstance(named, str) and named.strip() else ""
        out.append(f"- {lead}{row['structure']} — {where} — {row['error_type']} / {row['check']}: {row['reason']}")
    return out
