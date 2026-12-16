"""`aw doctor` and `aw agent probe`: environment checks without hidden model calls."""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from ..core import Store, initial_state, require, seal, sha256_file, write
from ..core.paths import asset_path, data_root, repo_root, scratch_root, secrets_root

# Pins of the runtime built by ./setup-env.sh.
MUSUBI_REVISION = "c4dc6b8038c114f730f1aa24a98064de3bd62437"
FA3_BINARY_SHA256 = "849c250b477fa2950e525082e2c9ac0eba66ba34cd5cb8895554c4c3d16b5899"


def _module(name):
    try:
        module = importlib.import_module(name)
        return getattr(module, "__version__", "ok")
    except Exception as error:  # noqa: BLE001
        return f"missing: {error.__class__.__name__}"


def runtime():
    """Verify the local interpreter and pinned H3 checkout."""
    root = repo_root()
    report = {"python": sys.executable, "version": platform.python_version(),
              "repo_venv": Path(sys.prefix).resolve() == (root / ".venv").resolve()}
    patch = asset_path("musubi-h3.patch")
    try:
        import musubi_tuner
        source = Path(musubi_tuner.__file__).resolve().parents[2]
        report["musubi"] = str(source)
        # Match setup-env.sh even when the user's Git config customizes patches.
        diff = subprocess.run(
            ["git", "-C", str(source), "diff", "--no-color", "--no-ext-diff", "--no-textconv",
             "--abbrev=7", "--src-prefix=a/", "--dst-prefix=b/", "HEAD"],
            env=dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1"),
            capture_output=True, check=True,
        ).stdout
        head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        report["musubi_pinned"] = head == MUSUBI_REVISION and hashlib.sha256(diff).digest() == \
            hashlib.sha256(patch.read_bytes()).digest()
    except Exception as error:  # noqa: BLE001
        report["musubi_pinned"] = f"unverified: {error.__class__.__name__}"
    try:
        spec = importlib.util.find_spec("flash_attn_3._C")
    except (ImportError, OSError):
        spec = None
    report["flash_attn_3"] = (sha256_file(spec.origin) == FA3_BINARY_SHA256) if spec else "missing"
    return report


def weights(video: dict, *, full=False):
    """Compare `model_dir` / `processor` with the packaged H3 weights lock: size always, SHA-256 when `full`."""
    lock = json.loads(asset_path("configs", "h3-lock.json").read_text())
    report = {}
    for key in ("model_dir", "processor"):
        if not video.get(key):
            report[key] = "not configured"
            continue
        problems = []
        for entry in lock[key]["files"]:
            path = Path(video[key]) / entry["filename"]
            if not path.is_file():
                problems.append(f"missing {entry['filename']}")
            elif "size_bytes" in entry and path.stat().st_size != entry["size_bytes"]:
                problems.append(f"size differs: {entry['filename']}")
            elif full and sha256_file(path) != entry["sha256"]:
                problems.append(f"sha256 differs: {entry['filename']}")
        report[key] = problems or ("sha256 verified" if full else "sizes match (run --verify-weights to hash)")
    return report


def run(providers_path=None, *, agents=False, verify_weights=False):
    from ..proxy import threejs
    report = {"repo": str(repo_root()), "data_root": str(data_root()), "secrets_dir": str(secrets_root()),
              "runtime": runtime(), "threejs": threejs.probe(), "model_requests_sent": 0,
              "python_modules": {m: _module(m) for m in ("numpy", "scipy", "PIL", "av", "pybullet", "toml", "torch",
                                                          "musubi_tuner", "accelerate")},
              "ffmpeg": shutil.which("ffmpeg"), "nvidia_smi": shutil.which("nvidia-smi")}
    secrets = secrets_root()
    if secrets.exists():
        # Only credential-shaped files (KEY=value) must be private.
        loose = []
        for path in secrets.iterdir():
            if not path.is_file() or path.name.endswith((".md", ".example")):
                continue
            if path.stat().st_mode & 0o077 and any("=" in line for line in path.read_text(errors="replace").splitlines()):
                loose.append(path.name)
        report["secrets_private"] = not loose
        if loose:
            report["secrets_fix"] = f"chmod 600 {' '.join(loose)}"
    try:
        from ..providers import load
        config = load(providers_path, require_models=False)
    except Exception as error:  # noqa: BLE001
        report["providers"] = f"not configured: {error}"
        return report
    video = config.get("video", {})
    report["video"] = {"kind": video.get("kind"),
                       "model_dir_exists": bool(video.get("model_dir")) and Path(video["model_dir"]).is_dir(),
                       "processor_exists": bool(video.get("processor")) and Path(video["processor"]).is_dir()}
    if video.get("kind") == "h3":
        report["video"]["weights"] = weights(video, full=verify_weights)
    if config.get("image", {}).get("kind") == "image_api":
        from ..providers.gpt_image import environment_ok
        report["image"] = environment_ok(config["image"])
    if agents:
        from ..agents import doctor
        profiles = config.get("agents", {})
        if not profiles:
            report["providers"] = "No agent profiles configured"
        probes = {}
        report["agents"] = {role: doctor(settings, role=role, probes=probes) for role, settings in profiles.items()}
    return report


def agent_probe(config, role):
    """One real, explicitly requested agent call with a synthetic image."""
    import tempfile
    from PIL import Image, ImageDraw
    from ..agents import AgentCall, run_charged
    from ..agents.transport import check_profile

    settings = config.get("agents", {}).get(role)
    require(settings, f"No agent settings are configured for role {role!r}")
    problems = check_profile(settings, role)["problems"]
    require(not problems, "; ".join(problems))
    scratch_root().mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="wh-probe-", dir=str(scratch_root())))
    image = folder / "probe.png"
    canvas = Image.new("RGB", (512, 320), "white")
    draw = ImageDraw.Draw(canvas)
    for x in (80, 220, 360):
        draw.rectangle([x, 100, x + 80, 220], outline="black", width=4)
    canvas.save(image)
    schema = {"type": "object", "additionalProperties": False, "required": ["boxes", "verdict"],
              "properties": {"boxes": {"type": "integer"}, "verdict": {"type": "string", "enum": ["PASS", "REWORK"]}}}
    call = AgentCall(role=role, system="You are a careful visual checker. Reply through the JSON schema.",
                     prompt="Count the outlined rectangles. Verdict PASS if there are exactly three, else REWORK.",
                     schema=schema, images=[image])
    write(folder / "probe.json", seal({"id": folder.name, "role": role}))
    write(folder / "state.json", initial_state())
    store = Store(folder, config="probe.json")
    result = run_charged(store, "probe", call, settings, folder / "call", stage="REVIEW", limit=1, retries=0)
    return {"status": result.status, "output": result.output, "receipt": result.receipt, "folder": str(folder)}
