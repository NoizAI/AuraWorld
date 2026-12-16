"""Run a single trained-renderer request in an isolated H3 process."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from PIL import Image

from ..contracts.conditioning import images
from ..core import file_lock, read, require, verify, write_new
from ..core.paths import config_path, data_root, repo_root
from ..providers import h3
from ..proxy.media import inspect_video


def _video_config(providers):
    # Video-only clients need no Codex agent credentials or agent defaults.
    config = providers if isinstance(providers, dict) else read(providers or config_path('providers.json'))
    video = dict(config.get('video') or {})
    require(video.get('kind') == 'h3', 'Inference requires an H3 video provider')
    for key in ('model_dir', 'processor'):
        require(video.get(key), f'Configure video.{key} for H3 inference')
        video[key] = str((repo_root() / video[key]).resolve())
    missing = [name for name in (h3.BASE_CHECKPOINT, h3.TEXT_ENCODER, h3.VIDEO_VAE, h3.AUDIO_VAE)
               if not (Path(video['model_dir']) / name).is_file()]
    require(not missing, f"Missing H3 weights under {video['model_dir']}: {', '.join(missing)}")
    require(Path(video['processor']).is_dir(), f"Missing H3 processor: {video['processor']}")
    return video


def _request(proxy_path, proxy, renderer, subjects, seed):
    require(renderer and renderer.get('lora'), 'No trained LoRA in this world. Use proxy-only mode.')
    # The H3 worker checks the full digest after acquiring the device lock.
    lora = renderer['lora']
    path = Path(lora['path'])
    require(lora.get('sha256') and path.is_file() and path.stat().st_size == lora['size_bytes'],
            'Missing or incomplete session LoRA')
    shape = {key: proxy[key] for key in ('frames', 'fps', 'size')}
    require(shape['fps'] == 24, 'H3 requires a 24 fps proxy')
    inspect_video(proxy_path, **shape)
    refs = [{'subject_id': sid, 'role': 'subject_identity', 'kind': row['kind'],
             'reference': row['reference']} for sid, row in sorted(subjects.items()) if row.get('reference')]
    paths = images({'prompt': '', 'references': refs})
    for path in paths:
        with Image.open(path) as image:
            image.verify()
    return {**shape, 'proxy': str(Path(proxy_path).resolve()), 'renderer': renderer, 'seed': seed,
            'prompt': '', 'images': paths,
            'image_roles': [{k: v for k, v in ref.items() if k != 'reference'} for ref in refs]}


def device_id(gpu):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = [v.strip() for v in visible.split(',') if v.strip()] if visible is not None else None
    require(devices is None or (devices and devices[0] != '-1'), 'No GPU is visible to this session')
    device = str(gpu) if gpu is not None else devices[0] if devices else '0'
    require(device.isdecimal() or (device.startswith(('GPU-', 'MIG-')) and
            device.replace('-', '').isalnum()), 'Choose one visible CUDA device for H3')
    require(devices is None or device in devices, 'GPU outside CUDA_VISIBLE_DEVICES')
    return device


def render(folder, proxy_path, proxy, renderer, subjects, seed, providers, gpu, progress=lambda *args: None):
    folder = Path(folder).resolve()
    device = device_id(gpu)
    request = _request(proxy_path, proxy, renderer, subjects, seed)
    write_new(folder / 'request.json', {**request, 'gpu': device})
    video = _video_config(providers)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
    # Serialize H3 workers sharing the same allocated device and data root.
    progress('Waiting for GPU ' + device, .80)
    lock = data_root() / 'inference' / f'.gpu-{socket.gethostname()}-{device}'
    with file_lock(lock), (folder / 'h3.log').open('xb') as log:
        progress('Rendering H3', .82)
        try:
            result = subprocess.run([sys.executable, '-m', 'aura.inference.renderer', str(folder)],
                                    env=env, input=json.dumps(video).encode(), stdout=log,
                                    stderr=subprocess.STDOUT, timeout=video.get('timeout_seconds', 7200))
        except subprocess.TimeoutExpired as error:
            raise ValueError(f"H3 timed out. See {folder / 'h3.log'}") from error
    if result.returncode:
        reason = read(folder / 'error.json')['error'] if (folder / 'error.json').exists() else 'Worker exited'
        raise ValueError(f"H3 generation failed. {reason}. See {folder / 'h3.log'}")
    receipt = read(folder / 'receipt.json')
    actual = receipt['renderer']['lora']
    expected = renderer['lora']
    require(receipt['real_model'] and receipt['provider'] == 'h3' and
            actual['sha256'] == expected['sha256'] and actual['multiplier'] == expected['multiplier'] and
            verify(receipt['video']) == folder / 'video.mp4', 'Invalid H3 generation receipt')
    return receipt


if __name__ == '__main__':
    target = Path(sys.argv[1])
    try:
        import torch
        torch.cuda.init()  # Never silently run H3 on the CPU.
        request = read(target / 'request.json')
        receipt = h3.generate(request, target, json.load(sys.stdin))
        write_new(target / 'receipt.json', {**receipt, 'gpu': request['gpu']})
    except Exception as error:
        write_new(target / 'error.json', {'error': str(error)[:600]})
        raise
