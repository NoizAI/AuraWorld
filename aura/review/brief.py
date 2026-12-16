"""Render stage-specific review briefs from frozen assignments.

Include the evidence, scene, case, checks and defect types. Keep production
history and retry budgets out of the independent review.
"""
from __future__ import annotations

import re

from ..core.templates import load as load_template

TEMPLATES = {"VIDEO": "review/video", "IMAGE": "review/image", "INPUT": "review/input"}

# Omit image-specific coordinates from builder notes.
_PIXELS = re.compile(r",?\s*(?:\b(?:filling|at|in|above|below)\s+)?\b(?:rows?|col(?:umn)?s?)\s+"
                     r"(?:[uv]\s*)?(?:[<>]=?\s*)?\d+(?:\s*[-–]\s*\d+)?", re.I)


def plain(text: str) -> str:
    return " ".join(_PIXELS.sub("", str(text)).split())


def _lines(items, prefix="- "):
    return "\n".join(prefix + item for item in items)


def _evidence(packet) -> str:
    roles = [entry.get("role") or _role(entry["path"]) for entry in packet["evidence"]]
    stage = packet["stage"]
    out = []
    if stage == "VIDEO":
        pairs = [i + 1 for i, r in enumerate(roles) if r == "pair"] or [0]
        total = (packet.get("media_grid") or {}).get("frames")
        span = f"Images {pairs[0]}-{pairs[-1]}" if len(pairs) > 1 else f"Image {pairs[0]}"
        out.append(f"{span}: the sampled frames {packet['frames']}"
                   + (f" of {total}" if total else "") + f" ({packet['fps']} fps), each with the generated "
                   "frame on the LEFT and the proxy at the same frame on the RIGHT.")
    elif stage == "IMAGE":
        out.append("Image 1: the generated candidate.")
        frame = packet["frames"][0] if packet.get("frames") else None
        out.append("Image 2: the flat 3D render of the target view" + (f" (proxy frame {frame})." if frame is not None
                                                                         else "."))
        if (packet.get("scope") or {}).get("kind") == "crop":
            out.append("Images 1 and 2 show the same cropped region of their source images: "
                       + plain(packet["scope"].get("region") or "the selected region")
                       + ". Review the entire visible crop and its context. Content outside this crop is "
                       "outside this assignment; PASS applies only to this region, not the whole source image.")
    else:
        sheets = [i + 1 for i, r in enumerate(roles) if r == "proxy-sheet"]
        frames = [i + 1 for i, r in enumerate(roles) if r == "proxy"]
        if sheets:
            out.append(f"Image {sheets[0]}: a contact sheet of the revised proxy.")
        if frames:
            out.append(f"Images {frames[0]}-{frames[-1]}: the revised proxy at frames {packet['frames']}.")
    gt = [i + 1 for i, r in enumerate(roles) if r == "gt"]
    if gt:
        out.append(f"Image {gt[0]}: the original photograph (GT).")
    for i, entry in enumerate(packet["evidence"], 1):
        if entry.get("role") and entry["role"] not in ("pair", "gt", "candidate", "target", "proxy", "proxy-sheet"):
            out.append(f"Image {i}: {entry['role']}.")
    return "\n".join(out)


def _role(path: str) -> str:
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    for prefix, role in (("pair-", "pair"), ("proxy-sheet", "proxy-sheet"), ("proxy-", "proxy"),
                         ("video-", "video"), ("image", "candidate"), ("target", "target")):
        if stem.startswith(prefix):
            return role
    return "gt"


def _amount(row, representation) -> str:
    parts = [f"{p['part']} x {p['count']}" if p.get("count") is not None else p["part"]
             for p in row.get("count_rules") or []]
    if parts:
        return ", ".join(parts)
    if representation.get(row["id"]) == "aggregate":
        return "a mass: judge its extent, not a count"
    return str(row["count"]) if row.get("count") is not None else ""


def _scene(packet) -> str:
    out = []
    rows = packet.get("structures") or []
    if rows:
        representation = packet.get("representation") or {}
        if packet["stage"] == "IMAGE":
            out.append("Structures of the whole scene (id: what - how many); only those inside the target view "
                       "should appear, and a structure partly in view counts only as far as it shows:")
        elif packet["stage"] == "VIDEO":
            out.append("Structures of the whole scene (id: what - how many); in each frame count only the "
                       "instances visible in the proxy view:")
        else:
            out.append("Structures (id: what - how many):")
        for row in rows:
            amount = _amount(row, representation)
            line = f"{row['id']}: {plain(row.get('label') or row['id'])}" + (f" - {amount}" if amount else "")
            notes = [plain(r) for r in row.get("rules") or []] + ([plain(row["notes"])] if row.get("notes") else [])
            out.append("- " + line + ("" if not notes else ". " + " ".join(n.rstrip(".") + "." for n in notes)))
    if packet.get("open_regions"):
        out.append("Must stay empty:\n" + _lines(plain(r) for r in packet["open_regions"]))
    if packet.get("confusables"):
        out.append("Do not mistake one for the other:\n" + _lines(plain(c) for c in packet["confusables"]))
    if packet.get("backdrop"):
        out.append("Backdrop appearance notes (only unmodelled detail may be completed; "
                   "declared objects still follow the target/proxy's visibility, position and counts): "
                   + "; ".join(plain(b) for b in packet["backdrop"]) + ".")
    notes = [plain(c["text"]) for c in packet.get("clarifications") or []]
    if notes:
        out.append("Scene notes:\n" + _lines(notes))
    return "\n".join(out) or "No declared structures; compare with the proxy directly."


def _case(packet) -> str:
    out = []
    if packet.get("description") and packet["stage"] != "IMAGE":
        # A still shows one moment; the shot's motion would only invite comparing it with other views.
        out.append("What happens: " + packet["description"].strip())
    if packet.get("scene_constraints"):
        out.append("Constraints: " + " ".join(dict.fromkeys(packet["scene_constraints"])))
    if packet.get("subjects"):
        out.append("Introduced people and objects: " + ", ".join(packet["subjects"]) + ".")
    if packet.get("round_context"):
        out.append(packet["round_context"])
    # Sorted by frame: a frozen assignment read back from JSON must render to the same bytes it was sent as.
    reasons = (packet.get("sampling") or {}).get("reasons") or {}
    chosen = [f"{frame} ({', '.join(r for r in why if r != 'uniform')})" for frame, why in sorted(reasons.items(), key=lambda kv: int(kv[0]))
              if any(r != "uniform" for r in why)]
    if chosen:
        out.append("Frames sampled for events: " + "; ".join(chosen) + ".")
    return "\n".join(out) or ("One still moment, as the target render shows." if packet["stage"] == "IMAGE"
                               else "Camera motion only, as the proxy shows.")


def _decisions(packet) -> str:
    text = packet.get("tolerance", "")
    timing = (packet.get("time_alignment") or {}).get("text")
    if timing and packet["stage"] == "VIDEO":
        text += " " + timing
        if (packet.get("time_alignment") or {}).get("note"):
            text += " " + packet["time_alignment"]["note"]
    return text.strip()


def render(packet, *, templates=None) -> str:
    stage = packet["stage"]
    template = (templates or load_template)(TEMPLATES[stage])
    values = {"case_id": packet["case_id"], "evidence": _evidence(packet), "scene": _scene(packet),
              "case": _case(packet), "checks": _lines(f"{name}: {text}" for name, text in packet["checks"].items())}
    if stage in ("VIDEO", "IMAGE"):
        values.update(attempt=packet["attempt"], tolerance=_decisions(packet))
    if stage == "VIDEO":
        from .workspace import VISUAL_LIMITS
        values["error_types"] = _lines(f"{name}: {row['text']}" for name, row in packet["error_types"].items())
        values.update(crops=VISUAL_LIMITS["crops"], images=VISUAL_LIMITS["added_images"],
                      megapixels=f"{VISUAL_LIMITS['added_pixels'] / 1e6:g}",
                      frames=VISUAL_LIMITS["sampled_frames"])
    return template.fill(**values)


def binding(stage, *, templates=None) -> dict:
    return (templates or load_template)(TEMPLATES[stage]).binding
