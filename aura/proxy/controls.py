"""Camera-relative WASD/look controls derived from actual sampled camera poses."""
from __future__ import annotations

import numpy as np

MOVE_THRESHOLD = 0.025   # scene units per second
TURN_THRESHOLD = 1.0     # degrees per second


def annotate(trace, *, include_entity_state=False, include_camera_intrinsics=False):
    """Derive camera controls and optionally include entity poses for motion exports."""
    times = np.array([s["time"] for s in trace], float)
    eyes = np.array([s["camera"]["eye"] for s in trace], float)
    targets = np.array([s["camera"]["target"] for s in trace], float)
    forward = targets - eyes
    lengths = np.linalg.norm(forward[:, :2], axis=1)
    horizontal = forward[:, :2] / np.maximum(lengths[:, None], 1e-9)
    right = np.stack([horizontal[:, 1], -horizontal[:, 0]], axis=1)
    velocity = np.gradient(eyes, times, axis=0)
    yaw = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    pitch = np.arctan2(forward[:, 2], lengths)
    yaw_rate, pitch_rate = (np.degrees(np.gradient(x, times)) for x in (yaw, pitch))
    if include_camera_intrinsics:
        fov = np.array([s['camera']['horizontal_fov'] for s in trace], float)
        if not (np.isfinite(fov).all() and ((fov > 0) & (fov < 180)).all()):
            raise ValueError('Camera horizontal FOV must be finite and between zero and 180')
        fov_rate = np.gradient(fov, times)
        focal_rate = np.gradient(np.log(1 / np.tan(np.radians(fov) / 2)), times)
    rows = []
    for i, sample in enumerate(trace):
        ahead, lateral = float(velocity[i, :2] @ horizontal[i]), float(velocity[i, :2] @ right[i])
        keys = []
        if abs(ahead) > MOVE_THRESHOLD:
            keys.append("W" if ahead > 0 else "S")
        if abs(lateral) > MOVE_THRESHOLD:
            keys.append("D" if lateral > 0 else "A")
        if abs(velocity[i, 2]) > MOVE_THRESHOLD:
            keys.append("UP" if velocity[i, 2] > 0 else "DOWN")
        look = []
        if abs(yaw_rate[i]) > TURN_THRESHOLD:
            look.append("LOOK_LEFT" if yaw_rate[i] > 0 else "LOOK_RIGHT")
        if abs(pitch_rate[i]) > TURN_THRESHOLD:
            look.append("LOOK_UP" if pitch_rate[i] > 0 else "LOOK_DOWN")
        rows.append({"frame": sample["frame"], "time": sample["time"], "keys": keys, "look": look,
                     "forward_speed": ahead, "right_speed": lateral, "vertical_speed": float(velocity[i, 2]),
                     "yaw_deg_s": float(yaw_rate[i]), "pitch_deg_s": float(pitch_rate[i]),
                     "joint_state": sample["joints"]})
        if include_entity_state:
            rows[-1]["entity_state"] = sample.get("entities", sample.get("introduced", {}))
        if "scene_subjects" in sample:
            rows[-1]["scene_subjects"] = sample["scene_subjects"]
        if 'scene_events' in sample:
            rows[-1]['scene_events'] = sample['scene_events']
        if include_camera_intrinsics:
            rows[-1].update(horizontal_fov=float(fov[i]), fov_deg_s=float(fov_rate[i]),
                zoom=(['ZOOM_IN' if fov_rate[i] < 0 else 'ZOOM_OUT'] if abs(fov_rate[i]) > .1 else []))
    segments = []
    for row in rows:
        signature = (row["keys"], row["look"], row.get('zoom'))
        if not segments or signature != (segments[-1]["keys"], segments[-1]["look"], segments[-1].get('zoom')):
            segments.append({"start": row["time"], "end": row["time"], "keys": row["keys"], "look": row["look"]})
            if include_camera_intrinsics:
                segments[-1]['zoom'] = row['zoom']
        else:
            segments[-1]["end"] = row["time"]
    result = {"schema": "worldharness-controls-v1",
            "coordinate_frame": "camera-local horizontal WASD; world-Z UP/DOWN",
            "derived_from": "actual camera poses, not manual labels",
            "frames": rows, "segments": segments,
            "metrics": {"distance": float(np.linalg.norm(np.diff(eyes, axis=0), axis=1).sum()),
                        "max_speed": float(np.linalg.norm(velocity, axis=1).max()),
                        "max_yaw_deg_s": float(abs(yaw_rate).max()),
                        "max_pitch_deg_s": float(abs(pitch_rate).max())}}
    if include_camera_intrinsics:
        result['metrics'].update(max_fov_deg_s=float(abs(fov_rate).max()),
                                 max_log_focal_rate_per_s=float(abs(focal_rate).max()))
        result['intrinsics_scope'] = 'Optical FOV changes; zoom does not imply camera translation or manual key presses'
    return result
