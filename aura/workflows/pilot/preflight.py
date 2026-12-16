"""Verify runtime and the exact OS boundary before using a GPU or sending a model call."""
from pathlib import Path
import importlib.util
import subprocess
import sys
import tempfile

from ...agents.transport import doctor
from ...agents.sandbox import wrap
from ...core import now, require, seal, write
from ...providers.h3 import BASE_CHECKPOINT, VIDEO_VAE, AUDIO_VAE, TEXT_ENCODER


def check(session):
    # A soft image reference cannot silently satisfy an exact first-frame contract.
    from ...core import read, verify
    for binding in session.config.get('handoffs', []):
        handoff = read(verify(binding, session.root))
        # v3 batch gt_start fixes the proxy camera, not the generated image's pixels.
        if (handoff.get('schema') == 'worldharness-proxy-handoff-v2' and
                handoff['intent'].get('gt_start') and session.config['providers']['video']['kind'] == 'h3'):
            require(False, 'This H3 adapter accepts soft image references, not the required original-image first frame')
    image = session.config["providers"].get("image", {})
    if image.get("kind") == "image_api":
        from ...providers import require_image
        require_image(session.config["providers"])
    video = session.config["providers"]["video"]
    require(all(video.get(k) for k in ("model_dir", "processor")), "H3 runtime configuration is incomplete")
    model = Path(video["model_dir"])
    for name in (BASE_CHECKPOINT, VIDEO_VAE, AUDIO_VAE, TEXT_ENCODER):
        require((model / name).is_file(), "H3 runtime asset missing: " + name)
    require(Path(video["processor"]).is_dir(), "H3 processor is unavailable")
    require(importlib.util.find_spec("musubi_tuner") is not None, "Pinned H3 backend is unavailable")
    from ...proxy.threejs import missing
    for binding in session.config["handoffs"]:
        from ...core import read, verify
        handoff = read(verify(binding, session.root))
        if handoff["proxy_settings"].get("threejs"):
            require(not missing(), "Frozen JS rendering runtime unavailable: " + "; ".join(missing()))
    results = {}
    agents = session.config["agents"]
    if session.store.snapshot().get("execution"):
        from .execution import load
        agents = load(session)["agents"]
    for role, settings in agents.items():
        result = doctor(settings)
        require(not result.get("binary_error") and not result["problems"], role + " CLI preflight failed")
        require(all(v == "present" for k, v in result.items() if k.startswith("credential:")),
                role + " credentials are unavailable")
        with tempfile.TemporaryDirectory(prefix="wh-pilot-preflight-") as folder:
            home, work = Path(folder) / "home", Path(folder) / "task"
            home.mkdir(); work.mkdir()
            work.joinpath("work").mkdir()
            command = ([sys.executable, "-c", "import av, PIL; print('visual-runtime-ready')"]
                       if role == "reviewer" else ["/bin/true"])
            argv, facts = wrap(command, settings, home=home, workdir=work)
            probe = subprocess.run(argv, capture_output=True, text=True, timeout=30)
            require(probe.returncode == 0, role + " sandbox runtime probe failed: " + probe.stderr[-1000:])
            result.update(sandbox=facts, runtime_probe_exit_code=probe.returncode)
        results[role] = result
    record = seal({"schema": "worldharness-pilot-preflight-v1", "at": now(),
                   "session": session.config["sha256"], "agents": results,
                   "model_request_sent": False,
                   "gpu_started": False})
    write(session.root / "preflight.json", record)
    return record
