"""Reuse the independent reviewer's bounded visual workspace and delivery audit."""
from fractions import Fraction

from ...core import artifact, verify
from ...proxy.media import VideoWriter, frames_at
from .. import workspace as visual
from ..workspace import require_permissions as require_permissions, supplemental as supplemental


def prepare(folder, sources, metadata, sampling, images, settings):
    p, v = metadata["proxy"], metadata["video"]
    candidate = verify(sources["video"])
    # The shared look tool operates on one timeline. Normalize only its derived
    # evidence video when source frame rates differ; never replace the candidate.
    if p["frame_count"] != v["frame_count"] or abs(p["fps"] - v["fps"]) > 1e-6:
        mapping = [min(v["frame_count"] - 1, round(f / p["fps"] * v["fps"]))
                   for f in range(p["frame_count"])]
        decoded = frames_at(candidate, mapping)
        candidate = folder / "aligned-evidence-video.mp4"
        with VideoWriter(candidate, Fraction(str(p["fps"])), decoded[mapping[0]].size) as writer:
            for frame in mapping:
                writer.add(decoded[frame])
    work = visual.workspace(folder / "workspace", {"proxy": verify(sources["proxy"]), "video": candidate},
                            sampling["frames"], p["fps"], p["frame_count"],
                            remaining_images=settings.get("max_images", 24) - len(images))
    return {"record": artifact(work["root"] / "workspace.json", folder.parent.parent)}


def load(packet, root):
    return visual.load(packet["workspace"], root)
