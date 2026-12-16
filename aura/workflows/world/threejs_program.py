"""Validate and load scene modules in the shared Three.js renderer.

The harness supplies the page shell. Scene modules supply geometry,
materials and controls through the measured layout.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import subprocess
import textwrap
from pathlib import Path

from ...core import read, require, write
from ...core.paths import PACKAGE_ROOT, PYTHON_EXECUTABLE
from ...world.geometry import validate_world

#: The route name recorded in a build's config.
ROUTE = "program-js"

#: The scene module's entry: exports `buildWorld(layout)`.
ENTRY = "world.js"

#: Path shape of a scene module: JavaScript modules, plus an optional JSON data file.
PATH_PATTERN = r"^[a-z][a-z0-9_]{0,40}\.(?:js|json)$"
SUFFIXES = ("*.js", "*.json")

#: Answers' sidecar: which answer wrote each module file. Never served, never part of the module.
ORIGIN_FILE = "origins.meta"

#: Names the engine owns. The page shell is the harness's; a scene module may not ship it.
ENGINE_FILES = ("index.html", "shell.js")
ENGINE_PREFIX = "vendor/"

MAX_FILES = 24
MAX_SOURCE_BYTES = 400_000
MAX_TRIANGLES = 1_500_000
MAX_WORLD_BYTES = 400 << 20
TIMEOUT_SECONDS = 600

#: How long the page has to load its module and set `window.proxyReady` inside the child.
READY_TIMEOUT_MS = 60_000

#: The export is geometry, not a picture: the viewport only has to exist for the canvas.
PAGE_SIZE = (768, 512)


FILES_SCHEMA = {
    "type": "array", "minItems": 1, "maxItems": MAX_FILES,
    "items": {"type": "object", "additionalProperties": False, "required": ["path", "content"],
              "properties": {"path": {"type": "string", "pattern": PATH_PATTERN},
                             "content": {"type": "string", "maxLength": 120000}}},
    "description": f"JavaScript modules of the scene program; {ENTRY} exports buildWorld(layout). "
                   "The engine owns index.html, shell.js and vendor/; never return them.",
}

#: The child's entry. It runs inside the isolated subprocess with the scene module and the engine's
#: shell already laid out in `work/program/`, and it writes the export to `work/world.json`.
DRIVER = textwrap.dedent('''
    import fcntl, json, resource, socket, struct, sys
    from pathlib import Path

    work = Path(sys.argv[1])
    timeout, world_bytes = int(sys.argv[2]), int(sys.argv[3])
    src, isolated, ready_ms = sys.argv[4], sys.argv[5] == "1", int(sys.argv[6])
    resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout + 5))
    resource.setrlimit(resource.RLIMIT_FSIZE, (world_bytes, world_bytes))
    sys.path.insert(0, src)

    def raise_loopback():
        """A fresh network namespace starts with `lo` down; the page is served on 127.0.0.1.

        Only the loopback interface's IFF_UP flag is set, and only inside the namespace this
        process was given. Outside one (no `unshare` on the machine) there is nothing to do.
        """
        SIOCGIFFLAGS, SIOCSIFFLAGS, IFF_UP = 0x8913, 0x8914, 0x1
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            request = struct.pack("16sh", b"lo", 0)
            flags = struct.unpack("16sh", fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, request))[1]
            fcntl.ioctl(sock.fileno(), SIOCSIFFLAGS, struct.pack("16sh", b"lo", flags | IFF_UP))
        finally:
            sock.close()

    if isolated:
        raise_loopback()
    from aura.proxy import threejs
    layout = json.loads((work / "layout.json").read_text())
    # A page that refuses the module — it throws while building, never becomes ready, or exports a
    # world the schema rejects — is builder feedback, so the reason is written where the parent
    # reads it as one sentence instead of the driver's traceback.
    def fail(error):
        (work / "error.json").write_text(json.dumps(
            {"error": str(error) or type(error).__name__, "kind": type(error).__name__}))

    try:
        with threejs.Page(work / "program", width=int(sys.argv[7]), height=int(sys.argv[8]),
                          ready_timeout_ms=ready_ms) as page:
            meshes = page.init(layout)
            payload = page.export()
    except BaseException as error:
        fail(error)
        raise
    (work / "world.json").write_text(json.dumps({"entities": payload["entities"],
                                                 "joints": payload.get("joints") or {}},
                                                separators=(",", ":")))
    (work / "driver.json").write_text(json.dumps({"meshes": meshes}))
''')


# ------------------------------------------------------------------ the agent's files

def is_engine_file(path: str) -> bool:
    """Whether `path` is part of the page shell the engine owns (never the scene module's)."""
    return path in ENGINE_FILES or path.startswith(ENGINE_PREFIX)


_SPECIFIER = re.compile(r"""(?:\bfrom\s+|\bimport\s*\(?\s*)['"]([^'"]+)['"]""")


def imported_specifiers(content: str) -> list[str]:
    """Every module specifier the source imports (a static import, a re-export or a dynamic import)."""
    return _SPECIFIER.findall(content)


def _check_source(f):
    """The checks a source file can be refused for without a browser: what it loads, where from."""
    problems = []
    for specifier in imported_specifiers(f["content"]):
        if not specifier.startswith("./"):
            problems.append(f"{f['path']}: imports {specifier!r}; the page serves one flat directory, so every "
                            "import must be a relative './name.js' beside it (Three.js is at "
                            "'./vendor/three.module.js')")
    return problems


def check_files(files, *, entry=True):
    """Everything decidable about an answer before it runs: names, sizes, imports, the entry point.

    `entry=False` for a segment answer, which is not expected to carry `world.js` by itself: the
    assembled program is what must have it, and `check_assembly` says so.
    """
    problems, seen, total = [], set(), 0
    for f in files:
        path = f["path"]
        if path in seen:
            problems.append(f"duplicate scene module file {path}")
        seen.add(path)
        if path != "measured-terrain.js":       # written by the engine from the measured ground
            total += len(f["content"].encode())
        if "\x00" in f["content"]:
            problems.append(f"{path}: NUL byte in source")
        if is_engine_file(path):
            problems.append(f"{path}: the engine owns the page shell ({', '.join(ENGINE_FILES)}, {ENGINE_PREFIX}); "
                            "the scene module ships only its own world.js and helpers")
    if entry and ENTRY not in seen:
        problems.append(f"the scene module needs {ENTRY} exporting buildWorld(layout)")
    if total > MAX_SOURCE_BYTES:
        problems.append(f"scene module source is {total} bytes; the limit is {MAX_SOURCE_BYTES}")
    for f in files:
        if not is_engine_file(f["path"]):
            problems.extend(_check_source(f))
    entry_file = next((f for f in files if f["path"] == ENTRY), None)
    if entry_file is not None and "buildWorld" not in entry_file["content"]:
        problems.append(f"{ENTRY} does not define buildWorld(layout)")
    return problems


def write_files(folder: Path, files):
    """Write the module, and beside it the answer each file came from (`from`, when the file has one).

    The origin sidecar is what lets a later assembly say which answer wrote which file after the
    answers are pages of history; it never reaches the page, which serves the `.js`/`.json` files.
    """
    folder.mkdir(parents=True, exist_ok=True)
    origins = {}
    for f in files:
        require("/" not in f["path"] and not f["path"].startswith("."), f"Bad scene module path {f['path']}")
        require(not is_engine_file(f["path"]), f"The engine owns {f['path']}; a scene module never ships it")
        (folder / f["path"]).write_text(f["content"])
        if f.get("from"):
            origins[f["path"]] = f["from"]
    if origins:
        write(folder / ORIGIN_FILE, {"files": origins})


def load_files(folder: Path):
    folder = Path(folder)
    paths = sorted(p for suffix in SUFFIXES for p in folder.glob(suffix))
    origins = {}
    if (folder / ORIGIN_FILE).is_file():
        origins = read(folder / ORIGIN_FILE).get("files", {})
    return [{"path": p.name, "content": p.read_text(), **({"from": origins[p.name]} if p.name in origins else {})}
            for p in paths]


# ------------------------------------------------------------------ the engine's page shell

def install_shell(workdir: Path) -> dict:
    """Copy the engine page shell into `workdir`; {name: {path, sha256}} as `threejs.install` returns."""
    from ...proxy import threejs
    return threejs.install(workdir)


def verify_shell(workdir: Path, shell=None) -> dict:
    """Compare installed shell files with the recorded hashes or the current engine defaults."""
    from ...proxy import threejs
    workdir = Path(workdir)
    given = shell or threejs.shell_digest()
    expected = {name: (entry["sha256"] if isinstance(entry, dict) else entry)
                for name, entry in given.items()}
    actual = {}
    for name in expected:
        path = workdir / name
        require(path.is_file(), f"The page shell is incomplete in {workdir}: {name} is missing")
        actual[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    swapped = sorted(name for name in expected if expected[name] != actual[name])
    require(not swapped, f"The page shell was swapped in {workdir}: {', '.join(swapped)} no longer hash to the "
                         "engine's own (index.html, shell.js and vendor/ are the harness's files)")
    return actual


# ------------------------------------------------------------------ running the module

def engine_shell_digest() -> dict:
    """{name: sha256} of the engine's own page shell, for the prompt and for a revision's record."""
    from ...proxy import threejs
    return threejs.shell_digest()


#: What each instance kind carries, in words, so the builder reads the numbers instead of guessing.
KIND_FIELDS = {
    "envelope": "a population's approximate projected boundary, NOT an individual solid object. `box_px` is "
                "its GT image bounds, `corners` are rays at a range hint, `ground_anchor` is optional, and "
                "`range_source` states whether depth is measured or inferred. A high boundary has no "
                "ground contact by itself. Use recognizable representative geometry across related bands; "
                "never render each envelope as an opaque solid or insist its internal count is exact.",
    "upright": "a vertical thing that stands on the ground (trunk, post, pole): `base` is the CENTRE of "
               "its bottom face, `width` its diameter, `height` how tall it is",
    "mound": "a lump on the ground (boulder, rock, fire ring): `center` is its CENTRE, `width`/`depth`/"
             "`height` its size, `facing` the yaw in degrees",
    "box": "a rectangular building or block: `center` is the centre of its FOOTPRINT at floor level, "
           "`yaw` its rotation in degrees, `width`/`depth`/`height` its size, `lift` how far its bottom "
           "sits above the floor",
    "segment": "a span between two points (a bridge deck, a fallen log): `a` and `b` are the two ends, "
               "at their centres' height",
    "silhouette": "something far away seen only as a shape (a forest wall, a mountain flank): `corners` "
                  "is its image box projected to that range, `crest` the skyline over it, `base_z` where "
                  "it meets the ground. Build it as a sheet or ridge; nothing there is individually visible",
}

SIZE_KEYS = ("base", "center", "width", "depth", "height", "facing", "yaw", "lift", "a", "b",
             "corners", "crest", "base_z", "range")


def module_layout(layout: dict, *, step=2.5) -> dict:
    """Expose the measured geometry and camera parameters needed by the scene module."""
    from .measure import Ground

    out = {k: layout[k] for k in ("camera", "rules", "regions", "sites", "style", "subject", "title",
                                  "backdrop", "visibility_regions", "open_regions", "focus_regions", "assembly_relations") if k in layout}
    out["coordinates"] = ("X points right, Y points forwards (away from the camera), Z is up, all in "
                          "metres. `floor_z` is the ground height at the camera; every instance position "
                          "is already in these coordinates, so place it exactly where the number says.")
    g = layout["ground"]
    extent = [round(min(g["xs"]), 2), round(max(g["xs"]), 2), round(min(g["ys"]), 2), round(max(g["ys"]), 2)]
    surface = Ground.from_json(g)
    # A handful of samples are enough to say how the ground behaves; the shape is not the subject.
    samples = []
    for y in (extent[2] + 2, 0.25 * extent[3], 0.5 * extent[3], 0.75 * extent[3], extent[3] - 2):
        row = [round(surface(x, y), 2) for x in (extent[0] + 2, 0.0, 0.5 * extent[1], extent[1] - 2)]
        samples.append({"y": round(float(y), 2), "z_at_x_minus60_0_30_60": row})
    # `ground` keeps the shape a scene module reads (`layout.ground.extent`, `floor_z`) without the
    # 177 x 169 height grid: a module that places its own ground sheet needs the extent, and the
    # height samples below carry the shape.
    out["ground"] = {"extent": extent, "floor_z": g["floor_z"],
                     "note": "the height grid is not here; see `terrain.heights` for the shape"}
    out["terrain"] = {
        "floor_z": g["floor_z"], "extent": extent,
        "heights": samples,
        "note": "A gentle slope, not a mountain: about "
                f"{max(max(r) for r in (s['z_at_x_minus60_0_30_60'] for s in samples)) - min(min(r) for r in (s['z_at_x_minus60_0_30_60'] for s in samples)):.1f} m "
                "of relief across the whole extent. Build ONE ground surface through these heights; a "
                "stack of flat plates laid over each other reads as flickering diamonds.",
    }
    rows = []
    for item_id, item in layout["items"].items():
        for inst in item["instances"]:
            row = {"item": item_id, "id": inst["id"], "kind": inst["kind"],
                   "label": item.get("label"), "count_of_item": item["count"]}
            for key in SIZE_KEYS:
                if key in inst and inst[key] not in (None, [], {}):
                    row[key] = inst[key]
            if item.get("gt_color"):
                row["color"] = item["gt_color"]
            rows.append(row)
    # Both shapes: `items` is the grouped form a module iterates (`layout.items.crate.instances`),
    # `instances` the flat table the TASK.md prints. Only the height grid was ever the bulk.
    out["items"] = layout["items"]
    out["instances"] = rows
    out["instance_kinds"] = KIND_FIELDS
    out["counts"] = {k: v["count"] for k, v in layout["items"].items()}
    if "scene" in layout:          # the scene's own measurement extras (bench measure.py `refine`)
        out["scene"] = layout["scene"]
    if "camera_volume" in layout:  # where cameras may go: the world must be complete for all of it
        out["camera_volume"] = layout["camera_volume"]
    return out


def terrain_helper(layout: dict) -> str:
    """An ordinary delivered module: exact measured ground without an agent decoding its grid."""
    ground = json.dumps(layout["ground"], separators=(",", ":"))
    return "import * as THREE from './vendor/three.module.js';\nconst G=" + ground + ";\n" + r"""
function cell(xs,x) { let i=0; while(i<xs.length-2 && xs[i+1]<x) i++; return i; }
export function groundAt(x,y) {
 const i=cell(G.xs,x),j=cell(G.ys,y);
 const u=Math.max(0,Math.min(1,(x-G.xs[i])/(G.xs[i+1]-G.xs[i])));
 const v=Math.max(0,Math.min(1,(y-G.ys[j])/(G.ys[j+1]-G.ys[j])));
 return (1-v)*((1-u)*G.z[j][i]+u*G.z[j][i+1])+v*((1-u)*G.z[j+1][i]+u*G.z[j+1][i+1]);
}
export function addTerrain(root,color=0x777766) {
 root.userData.meta ||= {};
 const material=new THREE.MeshStandardMaterial({color,side:THREE.DoubleSide});
 for(let y0=0;y0<G.ys.length-1;y0+=32) for(let x0=0;x0<G.xs.length-1;x0+=32) {
  const x1=Math.min(x0+32,G.xs.length-1),y1=Math.min(y0+32,G.ys.length-1);
  const nx=x1-x0+1,vertices=[],indices=[];
  for(let j=y0;j<=y1;j++) for(let i=x0;i<=x1;i++) vertices.push(G.xs[i],G.ys[j],G.z[j][i]);
  for(let j=0;j<y1-y0;j++) for(let i=0;i<x1-x0;i++) {
   const a=j*nx+i,b=a+1,c=a+nx,d=c+1;indices.push(a,b,d,a,d,c);
  }
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
  g.setIndex(indices);g.computeVertexNormals();
  const mesh=new THREE.Mesh(g,material);mesh.name=`terrain/tile-${x0}-${y0}/surface`;
  root.add(mesh);root.userData.meta[mesh.name]={scope:'inferred',collision:true,motion:'fixed'};
 }
}
"""


def _browser_env() -> dict:
    """The browser's own location, which the child's minimal environment would move out from under it.

    Playwright looks for its Chromium under `$HOME/.cache/ms-playwright`, and the child's `HOME` is
    its own working directory — so the location is passed through instead.
    The engine's own override travels with it. These are engine assets, not program inputs: nothing
    about the scene module reaches them.
    """
    from ...proxy import threejs
    env = {}
    configured = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    cache = Path(configured) if configured else Path.home() / ".cache" / "ms-playwright"
    if cache.is_dir():
        env["PLAYWRIGHT_BROWSERS_PATH"] = str(cache.resolve())
    if os.environ.get(threejs.PLAYWRIGHT_ENV):
        env[threejs.PLAYWRIGHT_ENV] = str(Path(os.environ[threejs.PLAYWRIGHT_ENV]).resolve())
    return env


#: Workspace tools edit the scene. Shell hashes protect the engine files used for evaluation.
WORKSPACE_TOOLS = "Bash,Read,Write,Edit,Glob,Grep"


def workspace_root(folder: Path) -> Path:
    """Where a build's work directory lives: OUTSIDE the repository, beside the agent's temp homes.

    Keeping this directory outside the checkout limits project and configuration discovery.
    """
    root = Path(os.environ.get("WORLDHARNESS_SCRATCH") or tempfile.gettempdir()).resolve()
    require(not root.is_relative_to(PACKAGE_ROOT.parent),
            "The work directory must be outside the repository")
    return root / "worldbuild-workspaces" / Path(folder).resolve().parent.parent.name / Path(folder).name


def detail_sheet(photo, target: Path, *, cell=320, quality=82):
    """The photograph's four quarters on one sheet, so a builder never crops its own."""
    from PIL import Image
    with Image.open(photo) as image:
        image = image.convert("RGB")
        w, h = image.size
        quadrants = [image.crop((0, 0, w // 2, h // 2)), image.crop((w // 2, 0, w, h // 2)),
                     image.crop((0, h // 2, w // 2, h)), image.crop((w // 2, h // 2, w, h))]
        sheet = Image.new("RGB", (cell * 2 + 6, cell * 2 + 6), "white")
        for i, quad in enumerate(quadrants):
            quad.thumbnail((cell, cell), Image.Resampling.LANCZOS)
            sheet.paste(quad, (2 + (i % 2) * (cell + 2), 2 + (i // 2) * (cell + 2)))
        sheet.save(target, format="JPEG", quality=quality, optimize=True)
    return target


def shrink(source, target: Path, *, max_side=768, quality=86):
    """Write `source` as a JPEG no larger than `max_side`, for a tool that reads it without scaling.

    768 px is the Code Video Model's own scale: its whole review is a sheet of 320 px thumbnails.
    A builder judges framing, what is where and what is missing, and at 768 px it reads all of that
    from ~128 KB. The full-resolution original stays in the revision for the engine's checks.
    """
    from PIL import Image
    with Image.open(source) as image:
        image = image.convert("RGB")
        if max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        image.save(target, format="JPEG", quality=quality, optimize=True)
    return target


def workspace_files(root: Path):
    """What a workspace build left, as route files (the page's own files excluded)."""
    page = Path(root) / "program"
    return [{"path": p.name, "content": p.read_text()}
            for suffix in SUFFIXES for p in sorted(page.glob(suffix))
            if not is_engine_file(p.name)]


def run(files, layout: dict, folder: Path, *, timeout=TIMEOUT_SECONDS, ready_timeout_ms=READY_TIMEOUT_MS):
    """Build `layout` with a scene module in `folder/work/`; returns (world or None, problems, log).

    A module that fails `check_files` — an engine file returned, an unresolvable import, no world.js —
    never reaches a work directory: the refusal is the answer, and nothing is laid out on disk.
    """
    problems = check_files(files)
    folder = Path(folder).resolve()
    if problems:
        return None, problems, {"status": "REJECTED", "route": ROUTE}
    work = folder / "work"
    if work.exists():
        shutil.rmtree(work)
    page = work / "program"
    page.mkdir(parents=True)
    write_files(page, files)
    shell = install_shell(page)
    if layout is not None:
        helper = terrain_helper(layout)
        (page / "measured-terrain.js").write_text(helper)
        shell["measured-terrain.js"] = {"sha256": hashlib.sha256(helper.encode()).hexdigest()}
    verify_shell(page, shell)
    # The module is served `module_layout` (not the dense grid; `measured-terrain.js` carries the ground).
    write(work / "layout.json", module_layout(layout))
    (work / "driver.py").write_text(DRIVER)
    prefix, isolation = _sandbox_prefix()
    src = PACKAGE_ROOT.parent
    env = {**child_env(work), **_browser_env()}
    argv = prefix + [PYTHON_EXECUTABLE, "-I", "-c",
                     "import sys; sys.path.insert(0, sys.argv[4]); exec(open(sys.argv[1] + '/driver.py').read())",
                     str(work), str(timeout), str(MAX_WORLD_BYTES), str(src), "1" if prefix else "0",
                     str(ready_timeout_ms), str(PAGE_SIZE[0]), str(PAGE_SIZE[1])]
    log = {"route": ROUTE, "isolation": isolation, "python": PYTHON_EXECUTABLE, "timeout_seconds": timeout,
           "ready_timeout_ms": ready_timeout_ms, "shell": {name: entry["sha256"] for name, entry in shell.items()}}
    try:
        done = subprocess.run(argv, cwd=work, env=env, capture_output=True, timeout=timeout + 60)
    except subprocess.TimeoutExpired:
        return None, [f"the scene module did not build within {timeout} s"], {**log, "status": "TIMEOUT"}
    (folder / "program.log").write_bytes(done.stdout[-20000:] + b"\n--- stderr ---\n" + done.stderr[-40000:])
    log.update(status="OK" if done.returncode == 0 else "ERROR", returncode=done.returncode)
    if done.returncode != 0:
        reported = work / "error.json"
        if reported.is_file():                       # the page's own refusal, as one sentence
            reason = read(reported)["error"].splitlines()[0][:600]
            log["error_kind"] = read(reported)["kind"]
            return None, [f"the scene module's page refused the world: {reason}"], log
        tail = done.stderr.decode(errors="replace").strip().splitlines()[-12:]
        if done.returncode < 0 or not tail:          # killed by a signal: the CPU or file-size limit
            reason = f"stopped by signal {-done.returncode}" if done.returncode < 0 else f"exit {done.returncode}"
            return None, [f"the scene module was stopped ({reason}; CPU limit {timeout} s, output limit "
                          f"{MAX_WORLD_BYTES >> 20} MB)"], log
        return None, ["the scene module failed while its page was building the world:\n" + "\n".join(tail)], log
    reported = work / "driver.json"
    if reported.is_file():
        log["meshes"] = read(reported).get("meshes")
    out = work / "world.json"
    if not out.is_file():
        return None, ["the scene module's page exported no world"], log
    built = tag_instances(read(out), layout)
    out.unlink()
    return built, check_world(built), log


def tag_instances(built: dict, layout: dict) -> dict:
    """Recover instance IDs from exported mesh names for counting and alignment checks."""
    items = layout.get("items", {})
    for entity in built.get("entities", []):
        head = str(entity["id"]).split("/")
        item = head[0]
        if item not in items or entity.get("instance") is not None:
            continue
        traced = [str(i["id"]) for i in items[item]["instances"]]
        if len(head) >= 2 and head[1] in traced:
            entity["instance"] = head[1]
        elif len(traced) == 1:
            entity["instance"] = traced[0]
    return built


# ------------------------------------------------------------------ isolation and the world document

def _sandbox_prefix():
    unshare = shutil.which("unshare")
    if unshare:
        probe = subprocess.run([unshare, "-rn", "true"], capture_output=True, timeout=30)
        if probe.returncode == 0:
            return [unshare, "-rn"], "network namespace (unshare -rn)"
    return [], "no network namespace available; proxy variables cleared"


def child_env(work: Path) -> dict:
    """The minimal environment a scene module's (or a measure.py's) subprocess runs in.

    `HOME` and `TMPDIR` are the work directory, so a program that writes somewhere unexpected
    writes there and nowhere else; `PYTHONPATH` names the parent of the `aura` package because the child
    can import the harness (the page driver, `bench`'s measurement runner).
    """
    src = PACKAGE_ROOT.parent
    return {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(work), "TMPDIR": str(work),
            "PYTHONPATH": str(src), "PYTHONDONTWRITEBYTECODE": "1", "NUMPY_MADVISE_HUGEPAGE": "0",
            "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}


RESERVED = ("subject", "introduced")      # the photograph's subject is a per-case addition, never world geometry


def check_world(built):
    """Naming, scopes and limits of a scene module's world (beyond `validate_world`)."""
    problems = []
    entities = built.get("entities", [])
    if not entities:
        return ["scene program added no entities"]
    reserved = sorted({e["id"].split("/")[0] for e in entities if e["id"].split("/")[0].startswith(RESERVED)})
    if reserved:
        problems.append(f"entities {reserved} model the photograph's subject; it is a per-case addition drawn by "
                        "the harness and must not be part of the fixed world")
    triangles = sum(len(e["indices"]) // 3 for e in entities)
    if triangles > MAX_TRIANGLES:
        problems.append(f"{triangles} triangles; the limit is {MAX_TRIANGLES} (merge or simplify distant parts)")
    from ...world.kit import MAX_TRIANGLES as PER_ENTITY
    for e in entities:
        if e.get("scope") not in ("observed", "inferred", "declared_completion", "background"):
            problems.append(f"{e['id']}: unknown scope {e.get('scope')!r}")
        if len(e["indices"]) // 3 > PER_ENTITY:
            problems.append(f"{e['id']}: {len(e['indices']) // 3} triangles in one entity; the renderer takes "
                            f"{PER_ENTITY} (world.add splits automatically; do not build entities by hand)")
    try:
        validate_world({"schema": "worldharness-world-v1", "entities": entities, "joints": built.get("joints", {})})
    except Exception as error:  # noqa: BLE001
        problems.append(f"invalid world: {error}")
    return problems


def world_document(built, layout, title):
    """The full world.json of a scene module's output and its layout."""
    cam = layout["camera"]
    floor = cam["floor_z"]
    world = {"schema": "worldharness-world-v1", "name": title, "floor_z": floor,
             "coordinates": "X right, Y forward from the GT camera, Z up; meters (single-view calibration)",
             "source_camera": {"eye": [0, 0, 0], "target": cam["target"], "up": [0, 0, 1],
                               "horizontal_fov": cam["horizontal_fov"]},
             "support_planes": {"ground": floor},
             "metric_status": "Single-view calibration; traced objects stand on their GT camera rays, untraced "
                              "regions are declared completion. GT is the appearance authority.",
             "entities": built["entities"], "joints": built.get("joints", {})}
    validate_world(world)
    return world


def summary(world, layout):
    """Inventory as built (entity counts per item) beside the trace, for the reviewer and the operator."""
    built = {}
    for e in world["entities"]:
        item = e["id"].split("/")[0]
        built.setdefault(item, {"entities": 0, "triangles": 0, "scopes": set()})
        built[item]["entities"] += 1
        built[item]["triangles"] += len(e["indices"]) // 3
        built[item]["scopes"].add(e["scope"])
    rows = []
    for item_id, item in layout["items"].items():
        b = built.get(item_id, {"entities": 0, "triangles": 0, "scopes": set()})
        rows.append({"item": item_id, "label": item["label"], "salient": item["salient"], "count": item["count"],
                     "traced": len(item["instances"]), "entities": b["entities"], "triangles": b["triangles"],
                     "scopes": sorted(b["scopes"])})
    extra = sorted(set(built) - set(layout["items"]))
    return {"items": rows, "unlisted_entity_groups": extra,
            "missing": [r["item"] for r in rows if r["entities"] == 0],
            "triangles": sum(len(e["indices"]) // 3 for e in world["entities"])}


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
