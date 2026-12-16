"""A bounded stdio MCP server returning a comparison image in one tool result.

Copied with core.records into the immutable review workspace; no model requests.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import subprocess
import sys

if __package__:
    from ..core.records import artifact, file_lock, read, require, write
else:
    from _records import artifact, file_lock, read, require, write

BOX = {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
       "minItems": 4, "maxItems": 4}
TOOL = {"name": "look", "description": "Return a generated-left/proxy-right comparison. "
        "Supply both boxes for a crop, or omit both for an unsampled frame. "
        "Alternatively supply only gt_box for a GT detail crop. "
        "Boxes are x0,y0,x1,y1 in each original full image. The image is returned directly.",
        "inputSchema": {"type": "object", "additionalProperties": False,
            "oneOf": [{"required": ["frame"]}, {"required": ["gt_box"]}],
            "properties": {"frame": {"type": "integer", "minimum": 0},
                           "proxy_frame": {"type": "integer", "minimum": 0},
                           "video_box": BOX, "proxy_box": BOX, "gt_box": BOX}}}


def look(root, args):
    root = Path(root)
    require(isinstance(args, dict) and set(args) <= {"frame", "proxy_frame", "video_box", "proxy_box", "gt_box"},
            "Only frame, proxy_frame, video_box, proxy_box or exclusive gt_box are accepted")
    spec = read(root / "workspace.json")
    gt = "gt_box" in args
    require(not gt or set(args) == {"gt_box"}, "gt_box cannot be combined with frames or other boxes")
    require(not gt or spec.get("gt"), "No frozen GT is available in this workspace")
    frame, proxy = args.get("frame"), args.get("proxy_frame", args.get("frame"))
    require(gt or all(type(f) is int and 0 <= f < spec["total_frames"] for f in (frame, proxy)),
            "Frame outside the videos")
    boxes = [args["gt_box"]] if gt else [args.get("video_box"), args.get("proxy_box")]
    cropped = gt or any(b is not None for b in boxes)
    if cropped:
        for box in boxes:
            require(isinstance(box, list) and len(box) == 4 and all(
                    type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in box),
                    "Supply normalized full-image boxes (both boxes for a comparison)")
            require(box[0] < box[2] and box[1] < box[3], "Empty crop box")
    else:
        require(frame not in spec["prescribed_frames"] or proxy != frame,
                "This pair is already attached; use boxes only when a detail needs enlargement")
    with file_lock(root / "work" / ".visual.lock"):
        path = root / "work" / "delivered.json"
        delivered = read(path) if path.exists() else {"frames": [], "images": []}
        added_frames = set() if gt else {frame, proxy}
        indices = set(spec["prescribed_frames"]) | set(delivered["frames"]) | added_frames
        require(len(indices) <= spec["limits"]["sampled_frames"],
                "The total 12-frame allowance is exhausted; crop an already inspected frame")
        command = [sys.executable, str(root / "look.py")]
        if gt:
            command += ["gt", "--gt-box", ",".join(str(x) for x in boxes[0])]
        else:
            command += ["crop" if cropped else "pair", str(frame)]
            if cropped:
                command += [";".join(",".join(str(x) for x in b) for b in boxes), "--two-boxes"]
            command += ["--proxy-frame", str(proxy)]
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=60)
        require(result.returncode == 0, result.stderr.strip() or "No image produced")
        image = Path(result.stdout.splitlines()[0]).resolve()
        require(image.is_relative_to((root / "work").resolve()) and image.suffix == ".png",
                "Unexpected tool output path")
        delivered["frames"] = sorted(set(delivered["frames"]) | added_frames)
        delivered["images"].append({"image": artifact(image, root), "video_frame": frame,
                                    "proxy_frame": proxy, "cropped": cropped,
                                    **({"role": "gt", "gt_box": boxes[0], "source": spec["gt"]} if gt else {})})
        write(path, delivered)
        balance = read(root / "work" / "ledger.json")
        return {"content": [{"type": "image", "mimeType": "image/png",
                              "data": base64.b64encode(image.read_bytes()).decode()},
                             {"type": "text", "text": json.dumps({"role": "gt" if gt else "comparison", "video_frame": frame,
                              "proxy_frame": proxy, "remaining_crops": spec["limits"]["crops"] - balance["crops"],
                              "remaining_images": spec["limits"]["added_images"] - balance["images"],
                              "remaining_pixels": spec["limits"]["added_pixels"] - balance["pixels"],
                              "remaining_frames": spec["limits"]["sampled_frames"] - len(indices)})}],
                "isError": False}


def dispatch(root, request):
    method, params = request.get("method"), request.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}}, "serverInfo": {"name": "review_visual", "version": "1"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [TOOL]}
    if method == "tools/call":
        try:
            require(params.get("name") == "look", "Unknown tool")
            return look(root, params.get("arguments", {}))
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            return {"content": [{"type": "text", "text": str(error)}], "isError": True}
    raise ValueError("Unknown method")


def main():
    root = Path(__file__).resolve().parent
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        response = {"jsonrpc": "2.0", "id": request["id"]}
        try:
            response["result"] = dispatch(root, request)
        except ValueError as error:
            response["error"] = {"code": -32601, "message": str(error)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
