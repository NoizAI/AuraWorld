"""Render Three.js scenes with Playwright and headless Chromium on the CPU.

A scene's `world.js` exports `buildWorld(layout)`, which returns a THREE.Object3D
with entity metadata in `userData.meta` and optional joints in `userData.joints`.
The page applies world-space poses from `world.geometry.state_at` once per frame.
The collision probe uses the meshes exported by the same page.

`WORLDHARNESS_PLAYWRIGHT_PATH` overrides the shared runtime directory for
`pydeps/`, `browser-libs/` and `fonts/fonts.conf`. System installs also work.
"""
from __future__ import annotations

import json
import base64
import functools
import hashlib
import http.server
import importlib
import importlib.util
import io
import os
import sys
import threading
from collections.abc import Mapping
from ctypes.util import find_library
from pathlib import Path

import numpy as np
from PIL import Image

from ..core import require
from ..core.paths import data_root
from ..core.provenance import private_file

#: The environment override: one directory holding pydeps/, browser-libs/ and fonts/.
PLAYWRIGHT_ENV = "WORLDHARNESS_PLAYWRIGHT_PATH"

#: The page shell the engine owns; `threejs.Page` copies these into the build workdir.
PAGE_ROOT = Path(__file__).resolve().parent / "page"
SHELL_FILES = ("index.html", "shell.js", "vendor/three.module.js", "vendor/LICENSE.threejs")

#: Only these extensions are ever served, and only from the served directory.
SERVED_SUFFIXES = (".html", ".js", ".json", ".css", ".mjs")

#: SwiftShader provides software WebGL on the CPU.
LAUNCH_ARGS = ("--disable-dev-shm-usage", "--use-gl=angle", "--use-angle=swiftshader",
               "--enable-unsafe-swiftshader", "--no-proxy-server")

READY_TIMEOUT_MS = 120_000


def module_files(folder: Path):
    """Only the flat module served by the renderer belongs in a portable world."""
    require(not folder.is_symlink() and (folder / "world.js").is_file(),
            f"The Three.js page needs a local world.js in {folder}")
    for path in sorted(folder.iterdir()):
        if path.suffix not in (".js", ".json") or path.name in SHELL_FILES or private_file(path):
            continue
        require(not path.is_symlink() and path.is_file(), "Expected a local scene module file")
        yield path


def _root() -> Path:
    override = os.environ.get(PLAYWRIGHT_ENV)
    return Path(override).resolve() if override else data_root() / "scratch" / "threejs-runtime"


def _pydeps(root: Path) -> Path:
    return root / "pydeps"


def _browser_libs(root: Path) -> Path:
    return root / "browser-libs"


def _fonts(root: Path) -> Path:
    return root / "fonts" / "fonts.conf"


def _import_playwright(root: Path):
    """Import Playwright at launch, keeping any bundled dependencies on sys.path."""
    pydeps = _pydeps(root)
    if (pydeps / "playwright").is_dir():
        if str(pydeps) not in sys.path:
            sys.path.insert(0, str(pydeps))
        return importlib.import_module("playwright.sync_api")
    return importlib.import_module("playwright.sync_api")


def _ambient_playwright() -> bool:
    """Check for a Playwright installation outside the bundled pydeps directory."""
    spec = importlib.util.find_spec("playwright")
    return bool(spec and spec.origin and "pydeps" not in Path(spec.origin).parts)


def _launch(root: Path):
    """Build Chromium launch arguments and an isolated copy of the browser environment."""
    env = dict(os.environ)
    libraries = _browser_libs(root)
    if libraries.is_dir():
        env["LD_LIBRARY_PATH"] = f"{libraries}:{env.get('LD_LIBRARY_PATH', '')}"
    fonts = _fonts(root)
    if fonts.is_file():
        env.setdefault("FONTCONFIG_FILE", str(fonts))
    # The route serves 127.0.0.1 only; a proxy in the environment would break the page load.
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(name, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    return LAUNCH_ARGS, env


@functools.lru_cache(maxsize=1)
def _system_browser_libraries() -> bool:
    return all(find_library(name) for name in ("atk-1.0", "atk-bridge-2.0", "Xdamage", "xkbcommon", "asound", "atspi"))


def missing() -> list[str]:
    """Check the Python package, shared libraries and page files without launching Chromium.

    Use `probe()` to verify the browser executable and software WebGL.
    """
    problems = []
    root = _root()
    if not (_pydeps(root) / "playwright").is_dir() and not _ambient_playwright():
        problems.append(f"playwright is not importable; expected the package in this environment or "
                        f"{_pydeps(root)} (set {PLAYWRIGHT_ENV} to the directory that holds it)")
    libraries = _browser_libs(root)
    if not libraries.is_dir() and not _system_browser_libraries():
        problems.append("Chromium shared libraries are missing. Run playwright install --with-deps chromium "
                        f"or set {PLAYWRIGHT_ENV} to the directory that holds browser-libs/.")
    if not _shell_digests():
        problems.append(f"the engine page shell is incomplete under {PAGE_ROOT}")
    return problems


def probe() -> dict:
    """Exercise headless Chromium and software WebGL once for `aw doctor`."""
    problems = missing()
    report = {"problems": problems}
    if problems:
        return report
    try:
        arguments, env = _launch(_root())
        with _import_playwright(_root()).sync_playwright() as runtime:
            with runtime.chromium.launch(args=list(arguments), env=env, timeout=15000) as browser:
                report["chromium"] = browser.version
                if not browser.new_page().evaluate("!!document.createElement('canvas').getContext('webgl2')"):
                    problems.append("Chromium could not create a WebGL 2 context")
    except Exception as error:
        message = (str(error).strip() or type(error).__name__).splitlines()[0]
        problems.append(f"{message}. Run python -m playwright install --with-deps chromium")
    return report


def _shell_digests() -> dict:
    """{relative path: sha256} of the engine's page shell, in a fixed order (byte-stable assets)."""
    out = {}
    for name in SHELL_FILES:
        path = PAGE_ROOT / name
        if not path.is_file():
            return {}
        out[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def shell_digest() -> dict:
    """The page shell's own hashes, recorded by the caller that copies it into a build workdir."""
    digests = _shell_digests()
    require(digests, f"The engine page shell is incomplete under {PAGE_ROOT}")
    return digests


def install(workdir: Path) -> dict:
    """Copy the engine page shell into `workdir` and return {name: {path, sha256}}.

    The scene module's `world.js` is *not* copied: it stays the scene's own file, placed by the
    caller that knows which scene is being rendered.
    """
    workdir = Path(workdir)
    for name, digest in shell_digest().items():
        target = workdir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((PAGE_ROOT / name).read_bytes())
        require(hashlib.sha256(target.read_bytes()).hexdigest() == digest,
                f"Copied page asset changed: {name}")
    return {name: {"path": str(workdir / name), "sha256": digest} for name, digest in shell_digest().items()}


class _Handler(http.server.SimpleHTTPRequestHandler):
    """Serve allowed page files from one directory with a per-session token.

    Other local processes can reach the loopback port, so each request must present the token.
    """

    token = ""
    directory = ""

    def _allowed(self, path: str) -> bool:
        return path.lower().endswith(SERVED_SUFFIXES)

    def do_GET(self):  # noqa: N802 - http.server's own spelling
        if self.headers.get("X-Proxy-Token") != self.token:
            self.send_error(403, "missing proxy token")
            return
        target = self.path.split("?", 1)[0].split("#", 1)[0]
        if not self._allowed(target) or ".." in Path(target).parts:
            self.send_error(403, "path not served")
            return
        super().do_GET()

    def log_message(self, *_):
        pass


class _EntityMasks(Mapping):
    """Keep the label plane and expand only the entity masks a check actually reads."""

    def __init__(self, labels, ids):
        self.labels, self.ids = labels, ids
        self.visible = set(np.unique(labels).tolist())
        self.empty = np.zeros(labels.shape, dtype=bool)
        self.empty.flags.writeable = False
        self.cache = {}

    def __len__(self):
        return len(self.ids)

    def __iter__(self):
        return iter(self.ids)

    def __contains__(self, name):
        return name in self.ids

    def __getitem__(self, name):
        index = self.ids[name]
        if index not in self.visible:
            return self.empty
        if index not in self.cache:
            self.cache[index] = self.labels == index
        return self.cache[index]


def entity_masks(labels, ids):
    return _EntityMasks(labels, ids)


class Page:
    """Open a headless browser for one scene module.

        with Page(workdir) as page:
            page.init(layout)
            geometry = page.export()
            image = page.shot(state, additions, size)
    """

    def __init__(self, workdir: Path, *, width=768, height=512, near=0.05, far=600.0,
                 ready_timeout_ms: int = READY_TIMEOUT_MS, capture='canvas', state_deltas=True,
                 reuse_passes=True, render_quality='standard'):
        self.workdir = Path(workdir)
        self.ready_timeout_ms = int(ready_timeout_ms)
        self.size = (int(width), int(height))
        self.near, self.far = float(near), float(far)
        self.entities = 0
        self.subjects: set[str] = set()
        self.errors: list[str] = []
        self._current = self.size
        self._applied = None      # the frame currently on screen (see seek)
        self._applied_state = None  # retain identity; Python may otherwise reuse the previous id
        self._sent_objects = None
        require(capture in ('canvas', 'screenshot', 'raw'), 'Unknown page capture mode')
        require(render_quality in ('standard', 'fast'), 'Unknown page render quality')
        self.capture = capture
        self.reuse_passes, self.render_quality = bool(reuse_passes), render_quality
        self.state_deltas = bool(state_deltas)
        self._server = None
        self._thread = None
        self._token = ""
        self._playwright = None
        self._browser = None
        self.page = None
        require((self.workdir / "index.html").is_file(),
                f"The page workdir needs index.html (threejs.install copies the engine shell): {self.workdir}")
        require((self.workdir / "world.js").is_file(),
                f"The page workdir needs the scene module's own world.js: {self.workdir}")
        problems = missing()
        require(not problems, "The Three.js proxy backend cannot start: " + "; ".join(problems)
                + f". The fix is `pip install playwright` plus `playwright install chromium` "
                  f"(and the distribution's Chromium libraries); {PLAYWRIGHT_ENV} is the stopgap.")

    # ------------------------------------------------------------------ lifecycle

    @classmethod
    def available(cls) -> bool:
        """Whether the route can launch here. Cheap: no browser is started, nothing is served."""
        return not missing()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.close()

    def start(self):
        """Serve the workdir and open the page, but do not build the world yet (`init` does)."""
        require(self.page is None, "This page is already open")
        arguments, browser_env = _launch(_root())
        sync_playwright = _import_playwright(_root()).sync_playwright
        self._token = hashlib.sha256(os.urandom(32)).hexdigest()
        # SimpleHTTPRequestHandler sets directory in its constructor. Bind the token per page.
        bound = type("_BoundHandler", (_Handler,), {"token": self._token})
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0),
                                                       functools.partial(bound, directory=str(self.workdir)))
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self._playwright = sync_playwright().start()
        try:
            self._browser = self._playwright.chromium.launch(args=list(arguments), env=browser_env)
        except Exception as error:  # noqa: BLE001 - an unusable browser is a backend problem, not a bug
            self.close()
            raise RuntimeError(f"Chromium did not launch for the Three.js proxy backend: {error}. "
                               f"Install the distribution dependencies or provide them in {_browser_libs(_root())}"
                               + (f"; {PLAYWRIGHT_ENV} redirects that." if not os.environ.get(PLAYWRIGHT_ENV) else ".")) from error
        self.page = self._browser.new_page(viewport={"width": self.size[0], "height": self.size[1]},
                                           device_scale_factor=1)
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("console", lambda message: self.errors.append(message.text)
                     if message.type == "error" else None)
        self.page.set_extra_http_headers({"X-Proxy-Token": self._token})
        url = f"http://127.0.0.1:{self._server.server_port}/index.html"
        try:
            self.page.goto(url)
            # Module import failures are terminal. Waiting for readiness only hides the cause.
            self._raise_on_page_errors("module loading")
            self.page.wait_for_function("window.proxyReady === true", timeout=self.ready_timeout_ms)
        except Exception as error:  # noqa: BLE001 - the page never came up: report what it said
            detail = "; ".join(self.errors) or str(error)
            self.close()
            raise RuntimeError(f"The proxy page never set window.proxyReady ({url}): {detail}") from error
        return self

    def init(self, layout: dict) -> int:
        """Serve the workdir, open the page and build the static world once; return the mesh count."""
        if self.page is None:
            self.start()
        self.entities = self.page.evaluate("cfg => window.proxy.init(cfg)",
                                           {"layout": layout, "width": self.size[0], "height": self.size[1],
                                            "near": self.near, "far": self.far,
                                            "reuse_passes":self.reuse_passes,"quality":self.render_quality})
        self._raise_on_page_errors("init")
        require(isinstance(self.entities, int) and self.entities > 0,
                f"The scene's world.js built no meshes (init returned {self.entities!r})")
        return self.entities

    def close(self):
        for closer in (getattr(self._browser, "close", None), getattr(self._playwright, "stop", None)):
            if closer is not None:
                try:
                    closer()
                except Exception:  # noqa: BLE001 - closing a broken browser must not mask the cause
                    pass
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._browser = self._playwright = self.page = self._server = self._thread = None

    # ------------------------------------------------------------------ frames

    def _raise_on_page_errors(self, where: str):
        if self.errors:
            errors, self.errors = self.errors, []
            raise RuntimeError(f"The proxy page reported errors during {where}: " + "; ".join(errors[:4]))

    def _resize(self, size):
        size = tuple(int(v) for v in size)
        require(len(size) == 2 and all(v > 0 for v in size), f"Invalid page size: {size}")
        if size != self._current:
            self.page.set_viewport_size({"width": size[0], "height": size[1]})
            self.page.evaluate("([w, h]) => window.proxy.resize(w, h)", list(size))
            self._current = size
            self._applied = None
        return size

    def seek(self, state: dict, additions=()) -> None:
        """Render a state and its runtime additions.

        Repeated reads reuse the frame while the state object, addition IDs and size stay
        the same. Pass a new state object to apply changes.
        """
        require(self.page is not None, "Call init(layout) before seek(state)")
        additions = list(additions)
        mark = (id(state), tuple(e['id'] for e in additions), self._current)
        if mark == self._applied:
            return
        new = [e for e in additions if e["id"] not in self.subjects]
        self.subjects.update(e["id"] for e in new)
        # Native entities and runtime additions share the same world-space pose ABI.
        objects = state["objects"]
        signatures = {name: (tuple(p['position']), tuple(p['quaternion']), p.get('exists'),
                            tuple(p['rgba']) if p.get('rgba') is not None else None)
                      for name, p in objects.items()}
        delta = bool(self.state_deltas and self._sent_objects is not None
                     and signatures.keys() == self._sent_objects.keys())
        sent = ({name: p for name,p in objects.items() if signatures[name] != self._sent_objects[name]}
                if delta else objects)
        self.page.evaluate("([s, a]) => window.proxy.seek(s, a)",
                           [{"camera": state["camera"], "joints": state["joints"], "objects": sent,
                             "delta": delta}, new])
        self._raise_on_page_errors("seek")
        self._applied = mark
        self._applied_state = state
        self._sent_objects = signatures

    def shot(self, state: dict, additions=(), size=None) -> Image.Image:
        """One frame as an RGB PIL image, screenshot from the WebGL canvas."""
        if size is not None:
            self._resize(size)
        self.seek(state, additions)
        if self.capture == 'raw':
            packed = self.page.evaluate('window.proxy.colorBuffer()')
            rgba = np.frombuffer(base64.b64decode(packed), dtype=np.uint8)
            require(rgba.size == self._current[0]*self._current[1]*4, 'Invalid raw color buffer size')
            return Image.fromarray(rgba.reshape(self._current[1],self._current[0],4)[::-1,:,:3].copy(),'RGB')
        if self.capture == 'canvas':
            # Read the existing rendered canvas without a compositor screenshot/animation wait.
            payload = self.page.evaluate("document.querySelector('canvas').toDataURL('image/png')")
            png = base64.b64decode(payload.split(',', 1)[1])
        else:
            canvas = self.page.locator("canvas")
            require(canvas.count() == 1, f"The proxy page must have exactly one canvas, found {canvas.count()}")
            png = canvas.screenshot(type="png")
        image = Image.open(io.BytesIO(png)).convert("RGB")
        require(image.size == tuple(self._current),
                f"The page returned {image.size} for a {tuple(self._current)} viewport")
        return image

    def frame(self, state: dict, additions=(), *, size=None, depth=True, ids=False):
        """Read RGB and requested check buffers in one browser round trip, without resampling."""
        if self.capture == 'screenshot':
            image = self.shot(state, additions, size=size)
            values = self.depth(state, additions) if depth or ids else None
            return (image, values, self.masks(state, additions)) if ids else (image, values)
        if size is not None:
            self._resize(size)
        self.seek(state, additions)
        payload = self.page.evaluate("""([raw, depth, ids, w, h]) => {
            const color = raw ? window.proxy.colorBuffer() : document.querySelector('canvas').toDataURL('image/png');
            return {color, depth: depth ? window.proxy.depthBuffer(w, h) : null,
                    ids: ids ? JSON.stringify(window.proxy.idBuffer(w, h)) : null};
        }""", [self.capture == 'raw', bool(depth or ids), bool(ids), *self._current])
        self._raise_on_page_errors('frame')
        if self.capture == 'raw':
            rgba = np.frombuffer(base64.b64decode(payload['color']), dtype=np.uint8)
            require(rgba.size == self._current[0]*self._current[1]*4, 'Invalid raw color buffer size')
            image = Image.fromarray(rgba.reshape(self._current[1],self._current[0],4)[::-1,:,:3].copy(),'RGB')
        else:
            image = Image.open(io.BytesIO(base64.b64decode(payload['color'].split(',', 1)[1]))).convert('RGB')
            require(image.size == tuple(self._current), 'Invalid frame image size')
        values = self._decode_depth(payload['depth']) if depth or ids else None
        return (image, values, self._decode_masks(json.loads(payload['ids']))) if ids else (image, values)

    def reset_runtime(self):
        """Remove case additions and restore authored transforms before reusing this page."""
        self.page.evaluate('window.proxy.resetRuntime()')
        self._raise_on_page_errors('reset')
        self.subjects.clear()
        self._applied = self._applied_state = self._sent_objects = None

    def export(self, source_world: dict | None = None) -> dict:
        """Export actual meshes; optionally retain source instance/class annotations by exact ID.

        Source annotations never replace exported geometry, materials or motion. A conflicting
        explicit annotation is an error rather than a silent override.
        """
        require(self.page is not None, "Call init(layout) before export()")
        # Playwright repeatedly copies partial messages. Bound each transfer for dense meshes.
        reader = self.page.evaluate_handle(r"""() => {
            const text = JSON.stringify(window.proxy.exportWorld());
            let start = 0;
            return () => {
                let end = start + 512 * 1024;
                if (/[\uD800-\uDBFF]/.test(text[end - 1])) ++end;
                const part = text.slice(start, end);
                start = end;
                return part;
            };
        }""")
        try:
            payload = json.loads("".join(iter(lambda: reader.evaluate("next => next()"), "")))
        finally:
            reader.dispose()
        self._raise_on_page_errors("export")
        require(payload.get("entities"), "The exported world has no entities")
        result={"entities": payload["entities"], "joints": payload.get("joints") or {}}
        if source_world is not None:
            from ..world.geometry import inherit_export_annotations
            result=inherit_export_annotations(source_world,result)
        return result

    # ------------------------------------------------------------------ check passes

    def depth(self, state: dict, additions=()) -> np.ndarray:
        """The frame's raw OpenGL depth buffer (1.0 = nothing hit), shape (h, w), like pybullet's.

        pybullet returns this without being asked; the page needs a second pass, so `Shot`-style
        callers ask for it explicitly and a caller that does not need depth pays nothing.
        """
        self.seek(state, additions)
        packed = self.page.evaluate("s => window.proxy.depthBuffer(...s)", list(self._current))
        self._raise_on_page_errors("depthBuffer")
        return self._decode_depth(packed)

    def camera_depth(self, camera: dict) -> np.ndarray:
        """Sample the current static pose from another camera without rendering RGB."""
        require(self._applied_state is not None, "Apply the scene pose before sampling depth")
        self._applied = None  # The next color frame must restore its own camera.
        packed = self.page.evaluate("args => window.proxy.depthBuffer(...args)", [*self._current, camera])
        self._raise_on_page_errors("depthBuffer")
        return self._decode_depth(packed)

    def _decode_depth(self, packed):
        values = np.frombuffer(base64.b64decode(packed), dtype=np.float32)
        count = self._current[0] * self._current[1]
        require(values.size in (count,count*4),
                f"The depth pass returned {values.size} floats for {self._current}")
        depth = values.reshape(self._current[1], self._current[0], -1)[::-1, :, 0].copy()
        require(np.isfinite(depth).all(), "The WebGL depth buffer contains non-finite values")
        return depth

    def masks(self, state: dict, additions=()) -> Mapping:
        """{entity id: boolean visibility mask} for the frame, from the page's id pass.

        The same contract as `Renderer.render(..., ids=True)` on the pybullet route, so
        `proxy/conditions.py` (visible inventory, semantic maps) is backend-blind.
        """
        self.seek(state, additions)
        # Avoid Playwright's per-entry transport encoding for thousands of mesh IDs.
        payload = self.page.evaluate("s => JSON.stringify(window.proxy.idBuffer(...s))", list(self._current))
        self._raise_on_page_errors("idBuffer")
        return self._decode_masks(json.loads(payload))

    def _decode_masks(self, payload):
        width, height = self._current
        if payload.get('format') == 'uint16-le':
            pixels=np.frombuffer(base64.b64decode(payload['packed']),dtype='<u2')
            require(pixels.size==width*height,'Invalid compact id buffer size')
            decoded=pixels.reshape(height,width)[::-1]
            return entity_masks(decoded, payload["ids"])
        packed = np.frombuffer(base64.b64decode(payload["packed"]), dtype=np.uint8)
        pixels = packed.reshape(height, width, 4)[::-1, :, :3].astype(np.uint32)
        if pixels.shape[0] != height and pixels.ndim != 3:  # pragma: no cover - shape guard
            raise RuntimeError(f"The id pass returned {packed.size} bytes for {self._current}")
        decoded = pixels[:, :, 0] | (pixels[:, :, 1] << 8) | (pixels[:, :, 2] << 16)
        return entity_masks(decoded, payload["ids"])
