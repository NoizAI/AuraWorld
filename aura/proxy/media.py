"""Video IO: H.264 encoding, decoded-frame inspection, frame sampling and retiming.

Retiming implements the "longer generation, then frame sampling" repair: a video
generated with N source frames is mapped to M target frames with
`source_index(i) = round(i * (N - 1) / (M - 1))`; the exact map is recorded.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from ..core import require


def reference_size(proxy_size, *, min_long_edge=1536, min_pixels=0):
    """Integer upscale of the actual proxy canvas; never round its axes independently."""
    require(len(proxy_size) == 2 and all(type(v) is int and v > 0 for v in proxy_size),
            "Reference rendering needs positive integer proxy dimensions")
    require(type(min_pixels) is int and min_pixels >= 0, "Reference minimum pixels must be nonnegative")
    factor = max(1, (min_long_edge + max(proxy_size) - 1) // max(proxy_size))
    while proxy_size[0] * proxy_size[1] * factor * factor < min_pixels:
        factor += 1
    return tuple(v * factor for v in proxy_size)

try:
    import av
except ImportError:  # pragma: no cover - reported by `aw doctor`
    av = None


def _av():
    require(av is not None, "PyAV is required for video IO (pip install av)")
    return av


class VideoWriter:
    def __init__(self, path, fps, size, *, crf=20):
        require(type(crf) is int and 0 <= crf <= 51, "Invalid H264 quality")
        self.container = _av().open(str(path), "w")
        self.stream = self.container.add_stream("libx264", rate=fps)
        self.stream.width, self.stream.height = size
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": str(crf), "preset": "fast"}

    def add(self, image):
        frame = av.VideoFrame.from_ndarray(np.asarray(image.convert("RGB")), format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def inspect_video(path, *, frames=None, fps=None, size=None, max_seconds=10.001):
    with _av().open(str(path)) as video:
        stream = video.streams.video[0]
        rate = float(stream.average_rate)
        count, stamps = 0, []
        for frame in video.decode(stream):
            stamps.append(float(frame.time or 0))
            require(not size or [frame.width, frame.height] == list(size), "Video dimensions differ")
            count += 1
    require(count > 0 and rate > 0 and count / rate <= max_seconds, "Invalid or too-long video")
    require(not frames or count == frames, f"Expected {frames} frames; received {count}")
    require(not fps or abs(rate - fps) < 1e-3, "Unexpected video frame rate")
    require(all(b > a for a, b in zip(stamps, stamps[1:])), "Nonmonotonic timestamps")
    return {"frame_count": count, "fps": rate, "duration_seconds": count / rate}


def read_frames(path):
    with _av().open(str(path)) as video:
        return [frame.to_image() for frame in video.decode(video=0)]


def frames_at(path, indices):
    wanted, result = set(indices), {}
    with _av().open(str(path)) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if i in wanted:
                result[i] = frame.to_image()
                if len(result) == len(wanted):
                    break
    require(len(result) == len(wanted), "Requested frame is outside the video")
    return result


def contact_sheet(path, out, indices, *, cell=(320, 210)):
    """Return the decoded frames so callers can also save the individual evidence."""
    images = frames_at(path, indices)
    columns = 3
    canvas = Image.new("RGB", (cell[0] * columns, (cell[1] + 22) * ((len(indices) + columns - 1) // columns)), "#eeeeee")
    draw = ImageDraw.Draw(canvas)
    for j, i in enumerate(indices):
        image = images[i].copy()
        image.thumbnail(cell)
        x, y = (j % columns) * cell[0], (j // columns) * (cell[1] + 22)
        canvas.paste(image, (x, y))
        draw.text((x + 4, y + cell[1] + 2), f"frame {i}", fill="black")
    canvas.save(out)
    return images


def retime_map(source_frames: int, target_frames: int):
    require(source_frames >= target_frames >= 2, "Retiming only samples a longer source")
    return [round(i * (source_frames - 1) / (target_frames - 1)) for i in range(target_frames)]


def retime(source, out, *, target_frames, fps, crf=18):
    """Sample a longer video down to `target_frames`, returning the frame map."""
    frames = read_frames(source)
    mapping = retime_map(len(frames), target_frames)
    width, height = frames[0].size
    with VideoWriter(out, fps, (width, height), crf=crf) as writer:
        for index in mapping:
            writer.add(frames[index])
    return {"source_frames": len(frames), "target_frames": target_frames, "map": mapping,
            "formula": "round(i * (N - 1) / (M - 1))"}
