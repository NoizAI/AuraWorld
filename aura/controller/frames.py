"""Exact reference frames from each run's approved, hash-bound proxy video."""
from pathlib import Path
import shutil

from ..core import HarnessError, artifact, digest, file_lock, read, require, seal, sealed, verify, write_new

INTERFACE = "aura.controller.frames:extract_frame"


class ProxyFrameExtractor:
    """Take the approved video's exact frame without a world render or resizing."""
    target_source = "proxy_video_frame"

    def __init__(self, run):
        self.run = run

    def _inputs(self, case):
        row = self.run.store.snapshot()['cases'][case['case_id']]
        bindings = row.get('bindings', {})
        require('case' in bindings and 'proxy' in bindings, 'Approved proxy case/video bindings are missing')
        require(case == read(verify(bindings['case'], self.run.root)),
                'The reference case differs from its approved proxy')
        video = verify(bindings['proxy'], self.run.root)
        return video, bindings['case'], bindings['proxy']

    def unavailable(self, case):
        try:
            self._inputs(case)
        except (HarnessError, OSError) as error:
            return f'Proxy reference frame unavailable: {error}'
        return None

    def __call__(self, case, frame, out_path):
        from ..proxy.media import frames_at
        video, case_binding, proxy_binding = self._inputs(case)
        settings = self.run.config['proxy']
        require(type(frame) is int and 0 <= frame < settings['frames'],
                'Reference frame is outside the proxy timeline')
        out = Path(out_path)
        require(not out.exists() and not out.with_suffix('.render.json').exists(),
                f'Reference frame already exists: {out}')
        key = digest({'source': proxy_binding, 'frame': frame, 'decoder': artifact(Path(__file__))['sha256']})
        cache = self.run.root / 'reference-frames' / f'extracted-{key}.json'
        with file_lock(cache.with_suffix('.lock')):
            if cache.exists():
                cached = sealed(read(cache))
                require(cached['proxy'] == proxy_binding and cached['frame'] == frame,
                        'Cached proxy frame has different inputs')
                image_path = verify(cached['image'])
            else:
                image = frames_at(video, [frame])[frame]
                require(list(image.size) == list(settings['size']), 'Proxy frame dimensions differ')
                image_path = cache.with_suffix('.png')
                image.save(image_path, format='PNG')
                write_new(cache, seal({'proxy': proxy_binding, 'frame': frame, 'image': artifact(image_path)}))
            shutil.copyfile(image_path, out)
        write_new(out.with_suffix('.render.json'), seal({
            'schema': 'worldharness-reference-frame-v1', 'source': 'approved_proxy_video',
            'frame': frame, 'time': frame / settings['fps'], 'proxy': proxy_binding,
            'case': case_binding, 'proxy_size': settings['size'], 'render_size': settings['size'],
            'image': artifact(out), 'cache': artifact(cache), 'resized': False}))


def extract_frame(run, case, frame, out_path):
    return ProxyFrameExtractor(run)(case, frame, out_path)


extract_frame.bind_run = ProxyFrameExtractor
extract_frame.fixture_passthrough = True


# Keep the alias for frozen controller configurations.
render_frame = extract_frame
