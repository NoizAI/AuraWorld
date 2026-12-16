"""Run one MiniMax-H3 Ref2VA generation for production or evaluation.

The proxy is the first input and defines layout, motion and timing. Optional
photographs guide identity and appearance. Hard first or last frames are
unsupported. The pinned musubi_tuner backend can merge a LoRA in BF16.
"""
from __future__ import annotations

import json
import time
import wave
from pathlib import Path

from PIL import Image

from ..core import artifact, require, sha256_file, write
from ..proxy.media import VideoWriter, inspect_video

BASE_CHECKPOINT = "diffusion_models/minimax_h3_ref2va_bf16.safetensors"
VIDEO_VAE = "vae/minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "vae/minimax_h3_audio_vae_fp32.safetensors"
TEXT_ENCODER = "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"
SAMPLER = {"h3_shift_video": "12", "h3_shift_audio": "3", "h3_visual_cond_clean": "0.999",
           "h3_audio_cond_clean": "1.0"}


def renderer_identity(config: dict, renderer: dict) -> dict:
    """Verify the configured weights against the frozen renderer binding."""
    model = Path(config["model_dir"])
    base = model / BASE_CHECKPOINT
    require(base.is_file(), f"H3 base checkpoint missing: {base}")
    identity = {"name": renderer["name"], "base_path": str(base)}
    if renderer.get("base_sha256"):
        require(sha256_file(base) == renderer["base_sha256"], "H3 base checkpoint SHA-256 differs")
        identity["base_sha256"] = renderer["base_sha256"]
    lora = renderer.get("lora")
    if lora:
        path = Path(lora["path"])
        require(path.is_file(), f"LoRA missing: {path}")
        digest = sha256_file(path)
        require(not lora.get("sha256") or digest == lora["sha256"], "LoRA SHA-256 differs from the binding")
        identity["lora"] = {"path": str(path), "sha256": digest, "multiplier": float(lora.get("multiplier", 1.0))}
    else:
        identity["lora"] = None
    return identity


def _schema_inputs(folder: Path, frames: int, fps: int, size):
    """The backend needs a target-shaped video/audio record even at inference."""
    black, silence = folder / "schema-black.mp4", folder / "schema-silence.wav"
    with VideoWriter(black, fps, size) as writer:
        for _ in range(frames):
            writer.add(Image.new("RGB", tuple(size)))
    with wave.open(str(silence), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(24000)
        stream.writeframes(b"\0\0" * round(24000 * frames / fps))
    return black, silence


HARD_FRAME_KEYS = ("first_frame", "last_frame", "end_frame", "start_frame")


def build_arguments(request: dict, config: dict, identity: dict, folder: Path, output: Path):
    present = [k for k in HARD_FRAME_KEYS if request.get(k)]
    require(not present, f"Photographs are soft references; hard first/last frames are not used ({present})")
    black, silence = _schema_inputs(folder, request["frames"], request["fps"], request["size"])
    references = [{"type": "video", "path": request["proxy"]}] + \
                 [{"type": "image", "path": p} for p in request.get("images", [])]
    record = {"video_path": str(black), "audio_path": str(silence), "caption": request["prompt"],
              "references": references}
    (folder / "references.jsonl").write_text(json.dumps(record, ensure_ascii=False) + "\n")
    model = Path(config["model_dir"])
    args = ["--task", "ref2va", "--dit", str(model / BASE_CHECKPOINT),
            "--video_vae", str(model / VIDEO_VAE), "--audio_vae", str(model / AUDIO_VAE),
            "--text_encoder", str(model / TEXT_ENCODER), "--processor", config["processor"],
            "--reference_jsonl", str(folder / "references.jsonl"), "--prompt", request["prompt"],
            "--width", str(request["size"][0]), "--height", str(request["size"][1]),
            "--frame_count", str(request["frames"]), "--steps", str(config.get("steps", 30)),
            "--seed", str(request["seed"]), "--attn_mode", config.get("attention", "sdpa"),
            "--blocks_to_swap", str(config.get("blocks_to_swap", 0)), "--output", str(output)]
    if identity["lora"]:
        args += ["--lora_weight", identity["lora"]["path"], "--lora_multiplier", str(identity["lora"]["multiplier"])]
    for key, value in SAMPLER.items():
        args += [f"--{key}", value]
    return args, references


def _prepare_call(request, folder, config, backend, identity):
    output = folder / "video.mp4"
    require(not output.exists(), "Refusing to overwrite an existing provider output")
    args, references = build_arguments(request, config, identity, folder, output)
    parsed = backend.setup_parser().parse_args(args)
    backend.validate_generation_args(parsed)
    require(not getattr(parsed, "first_frame", None) and not getattr(parsed, "last_frame", None),
            "Photographs are soft references; hard first/last frames are not used")
    trace = {"ordered_references": references, "arguments": args, "renderer": identity}

    def on_inputs(record, raw, visuals):
        require([str(item.path) for item in record.references] == [r["path"] for r in references],
                "Backend changed the ordered reference attachments")
        trace["presentation_text"] = backend.build_presentation(record, "ref2va", visuals).text
    return parsed, trace, on_inputs


def _finish_call(request, folder, backend, identity, trace, elapsed):
    trace["elapsed_seconds"] = elapsed
    write(folder / "conditioning-trace.json", trace)
    output = folder / "video.mp4"
    video = inspect_video(output, frames=request["frames"], fps=request["fps"], size=request["size"])
    return {"real_model": True, "provider": "h3", "renderer": identity, "video": artifact(output),
            "video_check": video, "elapsed_seconds": elapsed, "gpu_seconds": round(elapsed, 3),
            "gpu_time_scope": "sum of encoding, sampling and decoding wall time; excludes queue wait",
            "backend_source": artifact(Path(backend.__file__))}


def generate(request: dict, folder: Path, config: dict, *, backend=None, identity=None) -> dict:
    """One independent generation; workers use ResidentH3 to share loaded weights."""
    if backend is None:
        from musubi_tuner import minimax_h3_generate_video as backend
    identity = identity or renderer_identity(config, request["renderer"])
    parsed, trace, on_inputs = _prepare_call(request, folder, config, backend, identity)
    start = time.monotonic()
    backend.run_generation(parsed, on_inputs=on_inputs)
    return _finish_call(request, folder, backend, identity, trace, time.monotonic()-start)


def fixture(request: dict, folder: Path, config: dict | None = None) -> dict:
    """CPU fixture: copies the proxy with a watermark; never training data.

    `delay_seconds` in the config simulates generation time for scheduling tests.
    """
    from PIL import ImageDraw
    from ..proxy.media import read_frames
    if (config or {}).get("delay_seconds"):
        time.sleep(float(config["delay_seconds"]))

    output = folder / "video.mp4"
    with VideoWriter(output, request["fps"], request["size"]) as writer:
        for frame in read_frames(request["proxy"]):
            ImageDraw.Draw(frame).text((8, 8), "FIXTURE - NOT A MODEL OUTPUT", fill="red")
            writer.add(frame)
    return {"real_model": False, "provider": "fixture", "video": artifact(output),
            "video_check": inspect_video(output, frames=request["frames"], fps=request["fps"], size=request["size"])}


class ResidentH3:
    """One model session per GPU worker, shared by evaluation and production.

    A bounded group encodes each independent input, samples sequentially with the same
    model on GPU, then decodes outputs. Tensor batch size stays one. Inactive components
    keep their weights in host memory; changing LoRA replaces only the transformer.
    """

    def __init__(self, config: dict, *, backend=None, session=None):
        self.config = config
        settings = config.get("resident") or {}
        self.enabled = settings.get("enabled", True)
        self.group_size = settings.get("group_size", 1) if self.enabled else 1
        require(type(self.group_size) is int and self.group_size > 0, "Positive inference group_size required")
        self.session = session or __import__("uuid").uuid4().hex
        self._backend, self.models, self._identity = backend, None, None
        self.calls = 0

    @property
    def backend(self):
        if self._backend is None:
            from musubi_tuner import minimax_h3_generate_video as backend
            self._backend = backend
        return self._backend

    def _bind(self, identity):
        if self.models is None:
            self.models = self.backend.GenerationModels()
        lora = identity.get('lora')
        key = (identity['base_path'], identity.get('base_sha256'),
               lora and lora['sha256'], lora and lora['multiplier'])
        if self._identity is not None and self._identity != key:
            self.models.invalidate('transformer')
        self._identity = key

    def generate_many(self, items):
        """Yield (index, receipt) as each video is written. No retries or automatic resends."""
        require(len(items) <= self.group_size, "Inference group exceeds its configured size")
        if not self.enabled:
            for index,(request,folder) in enumerate(items):
                yield index, generate(request,folder,self.config,backend=self.backend)
            return
        calls = []
        for request,folder in items:
            identity = renderer_identity(self.config,request['renderer'])
            self._bind(identity)
            parsed,trace,on_inputs = _prepare_call(request,folder,self.config,self.backend,identity)
            start = time.monotonic()
            prepared = self.backend.prepare_generation(parsed,self.models,on_inputs=on_inputs)
            calls.append({'request':request,'folder':folder,'identity':identity,'args':parsed,'trace':trace,
                          'prepared':prepared,'seconds':{'encode':time.monotonic()-start}})
        for call in calls:
            self._bind(call['identity'])
            start = time.monotonic()
            call['sample'] = self.backend.sample_prepared(call['args'],call.pop('prepared'),self.models)
            call['seconds']['sample'] = time.monotonic()-start
        for index,call in enumerate(calls):
            start = time.monotonic()
            sample = call.pop('sample')
            self.backend.decode_joint_latents(call['args'],sample.video,sample.audio,
                self.backend._device(call['args']),models=self.models)
            call['seconds']['decode'] = time.monotonic()-start
            call['trace']['phase_seconds'] = call['seconds']
            receipt = _finish_call(call['request'],call['folder'],self.backend,call['identity'],
                call['trace'],sum(call['seconds'].values()))
            self.calls += 1
            receipt.update(worker_session=self.session,resident={'enabled':True,'group_size':len(items),
                'calls_in_session':self.calls,'component_loads':dict(self.models.loads)})
            yield index,receipt

    def generate(self, request, folder):
        return next(self.generate_many([(request,folder)]))[1]

    def close(self):
        if self.models is not None:
            self.models.close()
            self.models = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
