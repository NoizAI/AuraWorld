"""The reviewer's working directory: full media and the bounded look tool behind its MCP server.

The prescribed pairs are attached to the review; this directory is what the reviewer can go
and look at beyond them. `visual_tool.py` (an MCP server copied in) runs `look.py` to return one
generated|proxy comparison per call — an unsampled frame, or an enlarged region of both halves —
and keeps a ledger in `work/` so no sequence of calls can exceed the limits below.

    work = workspace(root, media, frames, fps, total_frames)
    call = workspace_call(prompt, schema, work, images, system=...)

The directory is frozen alongside the assignment: `workspace.json` records what was put in it,
and everything the tool writes stays under `work/` (`delivered.json` lists each image delivered).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from ..core import artifact, read, require, verify, write, write_text

#: How many enlargements one review may take.
MAX_CROPS = 3

# Bound the number of additional image reads across crops, grids and nearby frames.
MAX_ADDED_IMAGES = 3

# Bound the cumulative size of images added by the visual tool. Each later
# turn may resend them together with the original evidence.
ADDED_PIXELS = 1_500_000

#: Crop geometry: one side-by-side crop, both halves together, at most this many pixels.
CROP_PIXELS = 1_200_000
CROP_HALF_WIDTH = 768

#: A coordinate grid should leave enough detail budget for the one decisive crop.
GRID_PIXELS = 300_000

# Use compact pairs and let the visual tool enlarge details on demand.
PAIR_HALF_WIDTH = 512

#: Largest side of an image the reviewer is given. Above this the crop stops being free to zoom:
#: the transport would downscale it anyway, so enlarging further adds tokens, not detail.
MAX_SIDE = 1568

TOOLKIT = r'''#!@PYTHON@
"""Look closer: pick a frame, pick a region, enlarge it, put the proxy beside it.

Nothing here judges anything. Every command writes a PNG under ./work/ and prints its path;
look at that file, then say what you saw.

    ./look.py frames                          what frames exist
    ./look.py crop 115 0.55,0.05,0.95,0.45    that region of both halves, at up to 2x
    ./look.py crop 115 0.55,0.05,0.95,0.45 --zoom 1  native size, without enlargement
    ./look.py crop 115 0.55,0.05,0.95,0.45 --proxy-frame 0
    ./look.py grid 115                        frame 115 with tenths ruled on it, to read a box off
    ./look.py pair 115                        video 115 | proxy 115, full size
    ./look.py pair 115 --proxy-frame 96       video 115 | proxy 96
    ./look.py near 115                        frames 114..116, each as a pair (a flip book)
    ./look.py zoom 115 0.55,0.05,0.95,0.45 --side video

A box is x0,y0,x1,y1 in fractions of the picture, origin top left. Widen it if you are unsure
where the structure's edge is; a box that clips what you are looking at hides the answer.
`--side both` (default) puts the video on the left and the proxy on the right of one image, so
a difference between them is visible without moving your eyes.

The @PRESCRIBED_N@ sampled frames are already attached to your instructions as pairs; `pair` is
for a frame that was NOT sampled, and refuses a sampled one (it would only duplicate a picture you
already have). At most @MAX_CROPS@ crop in this review, and at most @MAX_ADDED_IMAGES@ new
pictures in all: `work/` keeps a ledger of what you have already made and refuses the one that
would cross the limit — a request carrying too many pictures is rejected whole, so a refused
command is the tool protecting your review, not a failure.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "work"
LEDGER = OUT / "ledger.json"
VIDEO = HERE / "video.mp4"
PROXY = HERE / "proxy.mp4"
MAX_SIDE = @MAX_SIDE@
CROP_PIXELS = @CROP_PIXELS@
CROP_HALF_WIDTH = @CROP_HALF_WIDTH@
MAX_CROPS = @MAX_CROPS@
MAX_ADDED_IMAGES = @MAX_ADDED_IMAGES@
ADDED_PIXELS = @ADDED_PIXELS@
GRID_PIXELS = @GRID_PIXELS@
CROP_RESERVED_PIXELS = @CROP_RESERVED_PIXELS@
PRESCRIBED = @PRESCRIBED@
INTERPRETER = "@PYTHON@"


def _ensure_libraries():
    """Re-run under the interpreter that has av/PIL, whichever `python` started this script.

    An explicit invocation such as `python3 look.py` may bypass the shebang.
    """
    try:
        import av  # noqa: F401
        import PIL  # noqa: F401
        return
    except ImportError:
        pass
    if Path(sys.executable).resolve() == Path(INTERPRETER).resolve():
        raise SystemExit("this script needs the 'av' and 'Pillow' packages and the interpreter it "
                         "ran under does not have them")
    os.execv(INTERPRETER, [INTERPRETER, *sys.argv])


_ensure_libraries()


def ledger():
    try:
        state = json.loads(LEDGER.read_text())
    except FileNotFoundError:
        return {"images": 0, "pixels": 0, "crops": 0, "made": []}
    except (ValueError, OSError):
        raise SystemExit("no-evidence: the evidence ledger cannot be read. Stop requesting images.")
    if any(not isinstance(state.get(k), int) or state[k] < 0
           for k in ("images", "pixels", "crops")) or not isinstance(state.get("made"), list):
        raise SystemExit("no-evidence: invalid evidence ledger. Stop requesting images.")
    return state


def save_ledger(state):
    # The command lock serializes invocations; replacement avoids a partially written ledger.
    temporary = LEDGER.with_suffix(".tmp")
    temporary.write_text(json.dumps(state))
    temporary.replace(LEDGER)


def no_evidence(reason, *, cropped=False):
    if cropped:
        state = ledger()
        state["crops"] += 1
        state.setdefault("unavailable", []).append(reason)
        save_ledger(state)
    raise SystemExit("no-evidence: " + reason + ". Do not retry or guess --zoom; "
                     "use the attached evidence and report any unresolved detail.")


def available_pixels(*, cropped=False, grid=False):
    state = ledger()
    if cropped and state["crops"] >= MAX_CROPS:
        raise SystemExit(f"refused: this review has already used its {MAX_CROPS} crop. "
                         "Answer from the pairs you were given.")
    if state["images"] >= MAX_ADDED_IMAGES:
        no_evidence(f"the {MAX_ADDED_IMAGES}-image allowance is exhausted", cropped=cropped)
    remaining = ADDED_PIXELS - state["pixels"]
    if not cropped and state["crops"] < MAX_CROPS:
        remaining -= CROP_RESERVED_PIXELS
    return min(remaining, GRID_PIXELS if grid else CROP_PIXELS)


def _require_keep(path, *, cropped=False, evidence=None):
    """Charge the actual labelled canvas, under the invocation-wide ledger lock."""
    from PIL import Image
    with Image.open(path) as image:
        pixels = image.width * image.height
        size = list(image.size)
    state = ledger()
    if (state["images"] >= MAX_ADDED_IMAGES or state["pixels"] + pixels > ADDED_PIXELS
            or cropped and state["crops"] >= MAX_CROPS):
        path.unlink(missing_ok=True)
        no_evidence("the final canvas exceeds the remaining evidence allowance", cropped=cropped)
    state.update(images=state["images"] + 1, pixels=state["pixels"] + pixels,
                 crops=state["crops"] + int(cropped))
    state["made"].append(path.name)
    state.setdefault("evidence", []).append({"path": path.name, "pixels": pixels,
                                             "canvas_size": size, **(evidence or {})})
    save_ledger(state)


def output_path(name):
    path = (OUT / name).resolve()
    if not path.is_relative_to(OUT.resolve()) or path == LEDGER or path.exists():
        raise SystemExit("refused: --out must name a new image under work/; existing evidence "
                         "and the ledger cannot be overwritten.")
    return path


def frame(path, index):
    import av
    wanted, result = {index}, None
    with av.open(str(path)) as container:
        for i, decoded in enumerate(container.decode(video=0)):
            if i in wanted:
                result = decoded.to_image()
                break
    if result is None:
        raise SystemExit(f"frame {index} is past the end of {path.name}")
    return result


def frame_count(path):
    import av
    with av.open(str(path)) as container:
        return container.streams.video[0].frames or sum(1 for _ in container.decode(video=0))


def box(values):
    try:
        parts = [float(v) for v in values.split(",")]
        if len(parts) != 4:
            raise ValueError
    except ValueError:
        raise SystemExit("a box is four fractions: x0,y0,x1,y1  e.g. 0.55,0.05,0.95,0.45")
    if not (0 <= parts[0] < parts[2] <= 1 and 0 <= parts[1] < parts[3] <= 1):
        raise SystemExit("box must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return parts


def boxes(values, two=False):
    """One box, or two when the two halves do not show the same place.

    The generated camera does not track the proxy exactly, so at a given frame the same object
    can sit in different places in the two halves: a single box then cuts the object out of one
    half and cuts the wall out of the other. `a,b` gives the
    generated half and the proxy half separate boxes; a single box means both.
    """
    if not two:
        return box(values), box(values)
    pieces = values.split(";") if ";" in values else values.split("|")
    if len(pieces) == 1:
        shared = box(pieces[0])
        return shared, shared
    if len(pieces) != 2:
        raise SystemExit("give one box, or two separated by ';' (generated; proxy)")
    return box(pieces[0]), box(pieces[1])


def cut(image, values):
    w, h = image.size
    x0, y0, x1, y1 = values
    return image.crop((max(0, int(x0 * w)), max(0, int(y0 * h)),
                       min(w, int(x1 * w)), min(h, int(y1 * h))))


def enlarge(image, zoom, width_share=1, cap=None):
    """Honor 1x; bound explicitly requested enlargement without inventing source detail."""
    from PIL import Image
    scale = min(max(1, zoom), (cap or MAX_SIDE) / max(1, width_share) / max(image.size))
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.LANCZOS) if size != image.size else image


def fit_pixels(left, right, budget=CROP_PIXELS, *, side="both", cropped=False):
    """Fit the final canvas, including the gap, label row and unequal-height whitespace.

    A shared scale keeps local normalized coordinates unchanged. If fitting loses useful native
    detail, stop once with no evidence instead of returning a token-saving but unreadable image.
    """
    from PIL import Image
    images = [left, right] if side == "both" else [right if side == "proxy" else left]
    minimum = [(min(96, image.width), min(64, image.height)) for image in images]

    def sizes(scale):
        return [(max(1, int(im.width * scale)), max(1, int(im.height * scale))) for im in images]

    def fits(scale):
        dims = sizes(scale)
        width = sum(w for w, h in dims) + (12 if len(dims) == 2 else 0)
        height = max(h for w, h in dims) + 26
        return width * height <= budget and width <= MAX_SIDE and height <= MAX_SIDE

    scale = 1.0
    if not fits(scale):
        lo, hi = 0.0, 1.0
        for _ in range(40):
            middle = (lo + hi) / 2
            if fits(middle):
                lo = middle
            else:
                hi = middle
        scale = lo
    dims = sizes(scale)
    if (not fits(scale) or any(w < mw or h < mh
                              for (w, h), (mw, mh) in zip(dims, minimum))):
        no_evidence("the remaining budget cannot hold a readable labelled comparison", cropped=cropped)
    resized = [image.resize(size, Image.LANCZOS) if image.size != size else image
               for image, size in zip(images, dims)]
    if side == "both":
        return resized[0], resized[1]
    return (left, resized[0]) if side == "proxy" else (resized[0], right)


def side_by_side(left, right, out, labels=("video", "proxy")):
    from PIL import Image, ImageDraw
    width = left.width + right.width + 12
    height = max(left.height, right.height)
    sheet = Image.new("RGB", (width, height + 26), "white")
    sheet.paste(left, (0, 26))
    sheet.paste(right, (left.width + 12, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 8), labels[0], fill="black")
    draw.text((left.width + 16, 8), labels[1], fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def one(image, out, label):
    from PIL import Image, ImageDraw
    sheet = Image.new("RGB", (image.width, image.height + 26), "white")
    sheet.paste(image, (0, 26))
    ImageDraw.Draw(sheet).text((4, 8), label, fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def deliver(left, right, args, stem):
    out = output_path(args.out or stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.side == "both" and right is not None:
        return side_by_side(left, right, out, (args.label_left, args.label_right))
    return one(left if args.side != "proxy" else right, out,
               args.label_left if args.side != "proxy" else args.label_right)


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("command", nargs="?", default="help",
                    choices=("frames", "pair", "crop", "near", "grid", "zoom", "gt", "help"))
    ap.add_argument("frame", nargs="?", type=int)
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--zoom", type=int, help="crop defaults to 2x; explicit 1 preserves native size")
    ap.add_argument("--side", choices=("both", "video", "proxy"), default="both")
    ap.add_argument("--out")
    ap.add_argument("--gt-box")
    ap.add_argument("--proxy-frame", type=int)
    ap.add_argument("--two-boxes", action="store_true",
                    help="give a separate box for each half: 'generated; proxy'")
    ap.add_argument("--label-left")
    ap.add_argument("--label-right")
    args = ap.parse_args()
    # The legacy `pair FRAME BOX` syntax is a crop too, and shares the one-crop allowance.
    if args.command == "pair" and args.rest:
        args.command = "crop"
    if args.zoom is None:
        args.zoom = 2 if args.command in ("crop", "zoom") else 1
    if args.command == "help" or args.frame is None and args.command not in ("frames", "sheet", "gt", "help"):
        print(__doc__)
        return 0
    OUT.mkdir(exist_ok=True)

    if args.command == "gt":
        from PIL import Image
        from _records import read, verify
        binding = read(HERE / "workspace.json").get("gt")
        if not binding or not args.gt_box:
            raise SystemExit("No frozen GT or GT box supplied")
        source = verify(binding, HERE)
        budget = available_pixels(cropped=True)
        bounds = box(args.gt_box)
        with Image.open(source) as image:
            detail = cut(image.convert("RGB"), bounds)
        if detail.width < 8 or detail.height < 8:
            no_evidence("the selected source box has fewer than 8 pixels on a side", cropped=True)
        detail = enlarge(detail, 2)
        detail, _ = fit_pixels(detail, detail, budget, side="video", cropped=True)
        path = output_path(f"gt-{ledger()['images'] + 1:02d}.png")
        one(detail, path, "GT detail (original scene reference)")
        _require_keep(path, cropped=True, evidence={"command": "gt", "gt_box": bounds,
                      "source": binding, "coordinate_system": "normalized GT image"})
        print(path)
        return 0

    if args.command == "grid":
        # Mark normalized coordinates in both halves so crop boxes can be read independently.
        from PIL import ImageDraw
        i = args.frame if args.frame is not None else 0
        marks = [k / 10 for k in range(11)]
        halves = []
        left, right = fit_pixels(frame(VIDEO, i), frame(PROXY, i), available_pixels(grid=True))
        for image, label in ((left, f"generated frame {i}"), (right, f"proxy frame {i}")):
            image = image.copy()
            draw = ImageDraw.Draw(image)
            for f in marks[1:-1]:
                x, y = round(f * image.width), round(f * image.height)
                draw.line([(x, 0), (x, image.height)], fill=(255, 0, 0), width=1)
                draw.line([(0, y), (image.width, y)], fill=(255, 0, 0), width=1)
                draw.text((x + 2, 2), f"{f:.1f}", fill=(255, 60, 60))
                draw.text((2, y + 1), f"{f:.1f}", fill=(255, 60, 60))
            halves.append((image, label))
        left, right = halves[0][0], halves[1][0]
        path = output_path(args.out or f"grid-{i:04d}.png")
        side_by_side(left, right, path, (halves[0][1], halves[1][1]))
        _require_keep(path, evidence={"command": "grid", "video_frame": i, "proxy_frame": i,
                                      "coordinate_system": "normalized source frame"})
        print(path)
        return 0

    if args.command == "frames":
        total = frame_count(VIDEO)
        print(f"{total} frames at the video's own rate; any index 0..{total - 1} can be asked for.")
        print("prescribed (already attached as pairs): " + ", ".join(str(i) for i in PRESCRIBED))
        return 0

    if args.command in ("crop", "zoom"):
        available_pixels(cropped=True)  # Refuse a spent allowance before decoding anything.
    index = args.frame
    proxy_index = args.proxy_frame if args.proxy_frame is not None else index
    video = frame(VIDEO, index)
    proxy = frame(PROXY, proxy_index)
    args.label_left = args.label_left or f"video frame {index}"
    args.label_right = args.label_right or f"proxy frame {proxy_index}"

    if args.command == "near":
        # One sampling step either side of a frame: enough to see a cut, a jump or a ghost at that
        # moment. Delivered as ONE strip (three rows, video | proxy in each) rather than three
        # images, because the session's limit counts pictures, not rows: three separate pairs
        # would spend the whole addition allowance and leave nothing for the crop.
        from PIL import Image, ImageDraw
        rows = []
        # Clamped to the video's own length: `near` on the last frame used to ask for frame n,
        # which is past the end, and the command died instead of showing the two frames that exist.
        last_frame = frame_count(VIDEO) - 1
        for i in sorted({max(0, index - 1), index, min(last_frame, index + 1)}):
            v, p = frame(VIDEO, i), frame(PROXY, i)
            halves = []
            for image in (v, p):
                width = min(image.width, 480)
                halves.append(image.resize((width, round(image.height * width / image.width)), Image.LANCZOS))
            row = Image.new("RGB", (sum(h.width for h in halves) + 12, max(h.height for h in halves)), "white")
            row.paste(halves[0], (0, 0))
            row.paste(halves[1], (halves[0].width + 12, 0))
            rows.append((i, row))
        width = max(row.width for _, row in rows)
        height = sum(row.height for _, row in rows)
        strip = Image.new("RGB", (width, height + 18 * len(rows)), "white")
        draw = ImageDraw.Draw(strip)
        y = 0
        for i, row in rows:
            draw.text((2, y + 2), f"frame {i}   left video / right proxy", fill="black")
            strip.paste(row, (0, y + 16))
            y += row.height + 18
        # This whole strip is one image; fit its complete labels and rows to the session balance.
        strip, _ = fit_pixels(strip, None, available_pixels(), side="video")
        path = output_path(args.out or f"near-{index:04d}.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        strip.save(path)
        _require_keep(path)
        print(path)
        return 0

    if args.command == "crop" or args.command == "zoom":
        if not args.rest:
            raise SystemExit("give a box: x0,y0,x1,y1 in fractions of the picture")
        # Refuse before doing any work: the second crop is refused by the ledger, and there is no
        # reason to decode, cut and enlarge a picture that will be deleted again.
        if ledger()["crops"] >= MAX_CROPS:
            raise SystemExit(f"refused: this review has already used its {MAX_CROPS} crop. "
                             "Answer from the pairs you were given.")
        left_box, right_box = boxes(args.rest[0], two=args.two_boxes)
        left, right = cut(video, left_box), cut(proxy, right_box)
        shown = (left, right) if args.side == "both" else (right if args.side == "proxy" else left,)
        if any(image.width < 8 or image.height < 8 for image in shown):
            no_evidence("the selected source box has fewer than 8 pixels on a side", cropped=True)
        budget = available_pixels(cropped=True)
        share = 2 if args.side == "both" else 1
        left, right = (enlarge(left, args.zoom, share, CROP_HALF_WIDTH * share),
                       enlarge(right, args.zoom, share, CROP_HALF_WIDTH * share))
        left, right = fit_pixels(left, right, budget, side=args.side, cropped=True)
        stem = (f"{args.command}-{index:04d}-{left_box[0]:.2f}-{left_box[1]:.2f}-"
                f"{left_box[2]:.2f}-{left_box[3]:.2f}.png")
        path = deliver(left, right, args, stem)
        _require_keep(path, cropped=True,
                      evidence={"command": args.command, "video_frame": index,
                                "proxy_frame": proxy_index, "video_box": left_box,
                                "proxy_box": right_box, "side": args.side,
                                "coordinate_system": "normalized source frame"})
        print(path)
        return 0

    if args.frame in PRESCRIBED and args.proxy_frame in (None, args.frame):
        # A sampled pair is already attached. Reusing it avoids sending duplicate pixels.
        print(f"frame {args.frame} is already attached as one of the prescribed pairs; "
              "look at it there. `pair` is for a frame you were not given.")
        return 0
    if not args.rest:
        # `pair`: whole frames, enlarged only as far as the caps allow.
        left, right = video, proxy
    else:
        left_box, right_box = boxes(args.rest[0], two=args.two_boxes)
        left, right = cut(video, left_box), cut(proxy, right_box)
    if args.zoom > 1:
        left = enlarge(left, args.zoom) if max(left.size) * args.zoom <= MAX_SIDE else enlarge(left, 2)
        right = enlarge(right, args.zoom) if max(right.size) * args.zoom <= MAX_SIDE else enlarge(right, 2)
    left, right = fit_pixels(left, right, available_pixels(), side=args.side)
    path = deliver(left, right, args, args.out or f"pair-{index:04d}.png")
    _require_keep(path)
    print(path)
    return 0


if __name__ == "__main__":
    import fcntl
    OUT.mkdir(exist_ok=True)
    # Protect the persisted balance across simultaneous command processes.
    with (OUT / ".ledger.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sys.exit(main())
'''

FILES_NOTE = """# What is in this directory

- `video.mp4` — the generated video, {frames} frames at {fps} fps. Frame time = index / {fps} s.
- `proxy.mp4` — expected camera, layout and motion control on the same timeline.
- `gt` (when supplied) — byte-bound original scene reference, available only through a GT detail crop.
- `visual_tool.py` and `look.py` — trusted tool implementation, read-only.
- `work/` — tool images and their delivery ledger; `outputs/` — runtime outputs.

The {count} prescribed pairs and assigned references are attached directly. The original GT is
also frozen here so its details can be enlarged without granting arbitrary file access.
The agent uses only mcp__review_visual__look to request additional pairs or crops. No shell,
arbitrary file access or edits are granted. Only work/ and outputs/ are writable.
The tool permits {crops} crops and at most {max_images} added images ({mp:.1f} MP together).
Successful images are byte-bound in work/delivered.json; a refusal supplies no evidence.
"""


def _python() -> str:
    """The interpreter that can import the imaging libraries this toolkit needs (this one)."""
    return sys.executable


def _side_by_side(left, right, out, *, label_left=None, label_right=None, half_width=PAIR_HALF_WIDTH):
    """Two frames as one sheet. Each half is scaled to `half_width` unless it is already smaller.

    Scaling down is not a loss here: the pair's job is to show at a glance whether the two views
    agree on the big things. Anything that turns on a few pixels is what `look.py` is for, at the
    video's own resolution.
    """
    from PIL import Image, ImageDraw
    if half_width:
        halves = []
        for image in (left, right):
            if image.width > half_width:
                height = round(image.height * half_width / image.width)
                image = image.resize((half_width, height), Image.LANCZOS)
            halves.append(image)
        left, right = halves
    width = left.width + right.width + 12
    height = max(left.height, right.height)
    sheet = Image.new("RGB", (width, height + 26), "white")
    sheet.paste(left, (0, 26))
    sheet.paste(right, (left.width + 12, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 8), label_left or "", fill="black")
    draw.text((left.width + 16, 8), label_right or "", fill="black")
    sheet.save(out)



#: The limits the review text states and the tool enforces (`review/video.md` reads these).
VISUAL_LIMITS = {"crops": MAX_CROPS, "added_images": MAX_ADDED_IMAGES, "added_pixels": ADDED_PIXELS,
                 "sampled_frames": 12, "image_pixels": 500_000}


def workspace(root: Path, media: dict, frames: list, fps: float, total_frames: int, *,
              remaining_pixels=None, remaining_images=None) -> dict:
    """Build the reviewer's directory and return a record of what it holds.

    It holds the two videos, an optional GT source for bounded crops, the tool and its server.
    Attached pairs are not duplicated for re-reading.
    The added-image allowance never exceeds what the call's frozen image budget has left.
    """
    root = Path(root)
    require(not root.exists(), "Review workspace already exists; preserve its evidence")
    (root / "work").mkdir(parents=True)
    shutil.copy2(media["video"], root / "video.mp4")
    shutil.copy2(media["proxy"], root / "proxy.mp4")
    if media.get("gt"):
        shutil.copy2(media["gt"], root / "gt")
    added_pixels = ADDED_PIXELS if remaining_pixels is None else min(ADDED_PIXELS, max(0, remaining_pixels))
    added_images = MAX_ADDED_IMAGES if remaining_images is None else min(MAX_ADDED_IMAGES, max(0, remaining_images))
    tool = root / "look.py"
    tool.write_text(TOOLKIT.replace("@PYTHON@", _python())
                    .replace("@MAX_SIDE@", str(MAX_SIDE))
                    .replace("@CROP_PIXELS@", str(VISUAL_LIMITS["image_pixels"]))
                    .replace("@CROP_HALF_WIDTH@", str(CROP_HALF_WIDTH))
                    .replace("@MAX_CROPS@", str(MAX_CROPS))
                    .replace("@MAX_ADDED_IMAGES@", str(added_images))
                    .replace("@ADDED_PIXELS@", str(added_pixels))
                    .replace("@GRID_PIXELS@", str(GRID_PIXELS))
                    .replace("@CROP_RESERVED_PIXELS@", "0")
                    .replace("@PRESCRIBED_N@", str(len(frames)))
                    .replace("@PRESCRIBED@", repr(sorted(frames))))
    tool.chmod(0o755)
    write_text(root / "README.md", FILES_NOTE.format(frames=total_frames, fps=fps, count=len(frames),
                                                     crops=MAX_CROPS, max_images=added_images,
                                                     mp=added_pixels / 1e6))
    from ..core import artifact, records
    shutil.copy2(Path(__file__).with_name("visual_tool.py"), root / "visual_tool.py")
    shutil.copy2(Path(records.__file__), root / "_records.py")
    record = {"dir": "workspace", "video": "video.mp4", "proxy": "proxy.mp4",
              **({"gt": artifact(root / "gt", root)} if media.get("gt") else {}),
              "prescribed_frames": sorted(frames), "pairs": [],
              "limits": {"crops": MAX_CROPS, "added_images": added_images, "added_pixels": added_pixels,
                         "sampled_frames": VISUAL_LIMITS["sampled_frames"]},
              "tools": ["mcp__review_visual__look"], "visual_protocol": "event-visual-v1",
              "fps": fps, "total_frames": total_frames,
              "files": [artifact(path, root) for path in sorted(root.iterdir()) if path.is_file()]}
    write(root / "workspace.json", record)
    return {"root": root, **record}


def workspace_call(prompt: str, schema: dict, work: dict, images=(), *, system: str = "", templates=()):
    """An `AgentCall` that answers the schema with the bounded look tool as its only tool.

    The schema is the contract: the verdict and its defects are structured output. The prescribed
    evidence stays attached; the MCP tool is what the reviewer can do beyond it.
    """
    from ..agents.transport import AgentCall
    return AgentCall(role="reviewer", system=system, prompt=prompt, schema=schema,
                     images=list(images), workdir=Path(work["root"]), templates=list(templates),
                     mcp_servers={"review_visual": {"command": _python(),
                                  "args": [str(Path(work["root"]) / "visual_tool.py")]}},
                     mcp_tools=["mcp__review_visual__look"])


def visual_settings(settings):
    """The bounded image tool needs the active Python environment but no project sources."""
    from ..agents.profiles import python_runtime
    require_permissions(settings)
    return settings if settings.get("transport") == "fixture" else python_runtime(settings)


def require_permissions(settings):
    """One read-only execution policy for both acceptance and quantitative review."""
    if settings.get("transport") == "fixture":
        return
    spec = settings.get("sandbox") or {}
    require(spec.get("kind") == "bubblewrap" and not spec.get("write_workspace", False)
            and set(spec.get("write_subdirs", [])) <= {"work", "outputs"},
            "Visual review requires a read-only bubblewrap workspace; only work/outputs may be writable")


def load(binding, root):
    """Restore immutable visual inputs; never rebuild tools during receipt recovery."""
    # Older scoring assignments bound each file outside workspace.json.
    for item in binding.get("files", []):
        verify(item, root)
    path = verify(binding.get("record", binding), root)
    record = read(path)
    for item in record.get("files", record.get("tool_sources", [])):
        verify(item, path.parent)
    return {**record, "root": path.parent}


def supplemental(work):
    """Only successfully delivered, byte-verified tool images count as observations."""
    path = work["root"] / "work" / "delivered.json"
    if not path.exists():
        return [], None
    result = []
    for index, row in enumerate(read(path)["images"], 1):
        image = verify(row["image"], work["root"])
        source = {}
        if row.get("role") == "gt":
            require(row["source"] == work.get("gt"), "GT detail source differs from frozen GT")
            verify(row["source"], work["root"])
            require(row["video_frame"] is None and row["proxy_frame"] is None,
                    "GT detail cannot supply a video frame")
            source = {"source": row["source"], "gt_box": row["gt_box"]}
        result.append({"id": f"look-{index}", "frame": row["video_frame"],
                       "proxy_frame": row["proxy_frame"], "role": row.get("role", "supplemental_frame"),
                       "artifact": artifact(image), **source})
    return result, artifact(path)
