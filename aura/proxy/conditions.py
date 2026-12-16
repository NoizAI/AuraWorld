"""Derive metric depth, semantic IDs and per-frame visibility from proxy renders.

Semantic class declarations match entity ID prefixes. Unmatched entities use
generic classes, and empty background pixels have class zero.
"""
from __future__ import annotations

import numpy as np

from ..core import require

SKY = 0
GENERIC = {"background": 1, "ground": 2, "observed": 3, "inferred": 3, "declared_completion": 4, "subject": 5}
VISIBILITY_SCHEMA = "worldharness-visibility-v1"


def metric_depth(buffer, near, far):
    """OpenGL depth buffer (0..1, non-linear) -> meters along the optical axis; sky = +inf."""
    d = np.asarray(buffer, dtype=np.float64)
    meters = far * near / (far - (far - near) * d)
    # The conservative hole check also flags distant geometry. Only the clear
    # value means no surface was hit when exporting metric depth.
    meters[d >= 1.0] = np.inf
    return meters.astype(np.float32)


def semantic_classes(world, semantics, additions=()):
    """{entity id: class id} and the class table, from the scene's semantics (generic fallback)."""
    declared = (semantics or {}).get("semantic_classes", {})
    table = {"sky": SKY, "far-background": 1, "ground": 2, "structure": 3, "completion": 4, "subject": 5}
    for name in declared:
        if name not in table:
            table[name] = len(table)
    require(len(table) <= 255, "At most 255 semantic classes")
    out = {}
    for e in list(world["entities"]) + list(additions):
        match = next((name for name, prefixes in declared.items() for p in prefixes if e["id"].startswith(p)), None)
        if match:
            out[e["id"]] = table[match]
        elif e in additions or str(e.get("parent", "")).startswith("introduced-"):
            out[e["id"]] = table["subject"]
        elif e["id"].split("/")[0] in ("ground", "terrain") or e.get("class") == "ground":
            out[e["id"]] = table["ground"]
        else:
            out[e["id"]] = GENERIC.get(e.get("scope", "observed"), 3)
    return out, table


def semantic_map(masks, classes, size):
    w, h = size
    out = np.zeros((h, w), dtype=np.uint8)
    for name, mask in masks.items():
        out[mask] = classes.get(name, 3)
    return out


def visibility(masks, inventory, joints_state, joint_members, total, *, seen_instances=None):
    """Visible inventory items for one frame.

    `inventory`: {item id: {"label", "count", "instances": {instance id: [entity ids]}}} — an
    instance counts as visible when any of its entities has pixels. `joint_members`:
    {joint: [entity ids]} gives the item's state text.
    """
    rows = []
    for item_id, item in inventory.items():
        visible, pixels = 0, 0
        for instance, entities in item["instances"].items():
            seen = sum(np.count_nonzero(masks[n]) for n in entities if n in masks)
            pixels += seen
            visible += seen > 0
            if seen and seen_instances is not None:
                seen_instances.setdefault(item_id, set()).add(instance)
        if not pixels:
            continue
        state = None
        for joint, members in joint_members.items():
            if any(m.split("/")[0] == item_id for m in members):
                state = f"{joint} = {joints_state.get(joint, 0):.3g}"
        rows.append({"item": item_id, "label": item["label"], "count": visible, "state": state,
                     "screen_fraction": round(pixels / total, 4), "occluded": pixels / total < 0.0005})
    return rows


#: Minimum bounding-box fill for full visibility. Low fill alone does not fail a case.
FILL_FULL = 0.55


def structures_from(semantics):
    """Select structure and part bindings that can be measured from entity masks."""
    rows = []
    for row in (semantics or {}).get("salient_structures") or []:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        parts = [{"part": rule.get("part"), "entities": list(rule.get("entities") or [])}
                 for rule in row.get("count_rules") or []
                 if isinstance(rule, dict) and rule.get("part")]
        rows.append({"id": row["id"], "label": row.get("label") or row["id"],
                     "entities": list(row.get("entities") or []), "parts": parts})
    return rows or None


def visibility_v2(masks, structures, joints_state, joint_members, size, *_ignored):
    """Measure per-frame structure visibility for `worldharness-visibility-v2`.

    `visible_fraction` is the painted share of the clipped bounding box. A structure
    with no pixels is outside the frame. Edge contact or low fill marks it partial.
    Only parts with entity bindings contribute to `visible_parts`.
    """
    w, h = size
    rows = []
    for structure in structures:
        members = [m for m in masks]
        painted = np.zeros((h, w), dtype=bool)
        for prefix in structure["entities"]:
            for name, mask in masks.items():
                if name.startswith(prefix):
                    painted |= mask
        pixels = int(painted.sum())
        if not pixels:
            rows.append({"structure": structure["id"], "label": structure["label"],
                         "in_frame": "outside", "bbox": None, "visible_fraction": 0.0,
                         "cut_by_frame": False, "occluded": False, "visible_parts": {}, "state": {}})
            continue
        ys, xs = np.nonzero(painted)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
        fill = pixels / area
        cut = box[0] <= 0 or box[1] <= 0 or box[2] >= w or box[3] >= h
        parts = {}
        for part in structure["parts"]:
            if not part["entities"]:
                continue
            seen = 0
            for prefix in part["entities"]:
                for name, mask in masks.items():
                    if name.startswith(prefix) and mask.any():
                        seen += 1
            parts[part["part"]] = seen
        state = {}
        for joint, members in joint_members.items():
            for entity in members:
                if any(entity.startswith(prefix) for prefix in structure["entities"]):
                    state[entity] = f"{joint} = {joints_state.get(joint, 0):.3g}"
        rows.append({"structure": structure["id"], "label": structure["label"],
                     "in_frame": "partial" if (cut or fill < FILL_FULL) else "full",
                     "bbox": box, "visible_fraction": round(fill, 4), "cut_by_frame": bool(cut),
                     "occluded": bool(fill < FILL_FULL), "visible_parts": parts, "state": state})
    return rows


def save_condition(folder, index, depth, classes):
    """One frame's depth (float32 meters) and class ids (uint8) as a lossless npz chunk."""
    np.savez_compressed(folder / f"condition-{index:04d}.npz", depth=depth, semantic_id=classes)


def colorize(classes, table):
    """A stable palette picture of a class-id map (for contact sheets and the user)."""
    palette = np.array([[110, 150, 230], [70, 90, 80], [70, 65, 60], [150, 130, 110], [120, 120, 95],
                        [60, 170, 240]] + [[(37 * k) % 200 + 40, (83 * k) % 200 + 40, (59 * k) % 200 + 40]
                                           for k in range(6, 256)], dtype=np.uint8)
    return palette[np.asarray(classes)]
