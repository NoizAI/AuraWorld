"""Bind each independent review to a frozen scene snapshot.

The digest covers the files used to render the review images. The audit
accepts responses only for findings from that specific snapshot.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
from pathlib import Path

from PIL import Image

from ...core import read, require, write
from . import pictures as visuals

SCHEMA = "worldharness-world-review-v1"
#: Files a world is made of; the snapshot digest is over exactly these.
WORLD_FILES = ("trace.json", "measure.py", "references/views.json", "exploration.json", "npcs.json", "controls.json")
# A technical failure also consumes the review slot for this build.
MAX_REVIEWS = 1
MAX_TOTAL_REVIEWS = 3
#: Views of the snapshot beside the photograph's own: turned round, both sides, ahead, from above.
AWAY = {"behind": ([0, 0, 0], [0, -10, -0.6]), "left": ([0, 0, 0], [-10, 1, -0.6]),
        "right": ([0, 0, 0], [10, 1, -0.6]), "ahead": ([0, 6, 0], [0, 20, -0.6])}

FINDINGS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["digest", "findings", "summary"],
    "properties": {
        "digest": {"type": "string"},
        "summary": {"type": "string"},
        "findings": {"type": "array", "maxItems": 40, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["id", "where", "what", "photograph", "render", "severity"],
            "properties": {
                "id": {"type": "string"},
                "where": {"type": "string", "description": "a traced item/region id, or a picture and area"},
                "what": {"type": "string", "enum": ["shape", "position", "missing", "extra", "continuity",
                                                    "colour", "scale", "other"]},
                "photograph": {"type": "string", "description": "what the photograph shows there"},
                "render": {"type": "string", "description": "what the render shows there instead"},
                "severity": {"type": "string", "enum": ["major", "minor"]}}}}}}

ANSWER_STATUSES = ("fixed", "not_fixed")


# ------------------------------------------------------------------ the snapshot (workbench side)

def world_files(root: Path) -> dict:
    """{relative path: bytes} of the files the world is made of (program/ minus the engine's files)."""
    from .bench import TERRAIN
    from .threejs_program import workspace_files
    root = Path(root)
    out = {}
    for name in WORLD_FILES:
        if (root / name).is_file():
            out[name] = (root / name).read_bytes()
    # measure.py may import scene-authored helpers; their geometry changes must change the digest.
    for path in sorted((root / "analysis").glob("*.py")):
        out[str(path.relative_to(root))] = path.read_bytes()
    for f in workspace_files(root):
        if f["path"] != TERRAIN:
            out["program/" + f["path"]] = f["content"].encode()
    return out


def digest_of(files: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode() + b"\0" + hashlib.sha256(files[name]).hexdigest().encode() + b"\n")
    return h.hexdigest()


def requests(root: Path) -> list[int]:
    folder = Path(root) / "review"
    return sorted(int(p.name) for p in folder.iterdir() if p.is_dir() and p.name.isdigit()) if folder.is_dir() else []


def _has_motion(root: Path) -> bool:
    path = root / "npcs.json"
    return path.is_file() and any(a.get("dynamic") for a in read(path).get("actors", []))


def request(root: Path, rendered=None) -> dict:
    """Freeze the current world and its pictures as review request n+1 (the builder's `./wb review`)."""
    from . import bench
    root = Path(root)
    settings = read(root / "settings.json") if (root / "settings.json").is_file() else {}
    require(settings.get("review"), "this build has no reviewer; deliver with your own checks")
    call = settings.get("revision")
    done = requests(root)
    mine = [n for n in done if read(root / "review" / str(n) / "snapshot.json").get("revision") == call]
    require(len(mine) < MAX_REVIEWS, "this BUILD has used its one review; answer it and deliver, or leave REWORK")
    for n in done:
        require((root / "review" / str(n) / "findings.json").is_file() or
                (root / "review" / str(n) / "failed.json").is_file(),
                f"review {n} is still with the reviewer: ./wb review --wait")
    motion = _has_motion(root)
    self_check = bench.audit(root, proxy=settings.get("proxy"), peer_review=False, static_only=not motion)
    require(not self_check["problems"] and self_check.get("verdict") == "PASS",
            "self-check must pass before independent review: " + "; ".join(self_check["problems"][:10]) +
            ("; notes.json verdict must be PASS" if self_check.get("verdict") != "PASS" else ""))
    # Freeze the checked version after the audit, even if the caller had an older render.
    rendered = bench.render(root)
    n = (done[-1] + 1) if done else 1
    folder = root / "review" / str(n)
    snap = folder / "snapshot"
    files = world_files(root)
    for name, data in files.items():
        (snap / name).parent.mkdir(parents=True, exist_ok=True)
        (snap / name).write_bytes(data)
    digest = digest_of(files)
    pictures = _pictures(root, rendered, folder / "pictures")
    record = {"schema": SCHEMA, "request": n, "digest": digest, "revision": call,
              "image_size": list(Image.open(root / "source" / "gt.bin").size),
              "files": {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())},
              "pictures": pictures, "self_check": self_check, "status": "REQUESTED"}
    if "exploration.json" in files:
        exploration = json.loads(files["exploration.json"])
        record["exploration"] = {k: exploration.get(k, []) for k in ("regions", "connections", "routes")}
    if 'npcs.json' in files:
        record['npcs']=json.loads(files['npcs.json'])
    write(folder / "snapshot.json", record)
    write(folder / "request.json", {"request": n, "digest": digest})
    visuals.save_picture(Image.open(folder / "pictures" / pictures[0]["file"]), folder / "gt-view.jpg")
    return record


def _exploration_views(asset, limit=4):
    routes = [r for r in asset.get("routes", []) if r.get("camera_eyes")]
    count = min(limit, len(routes))
    required = [i for i, r in enumerate(routes) if r.get("required")][:count]
    remaining = count - len(required)
    spread = [round(k * (len(routes) - 1) / max(remaining - 1, 1)) for k in range(remaining)]
    fallback = [round(k * (len(routes) - 1) / max(count - 1, 1)) for k in range(count)]
    indices = list(dict.fromkeys(required + spread + fallback + list(range(len(routes)))))[:count]
    return [routes[i] for i in indices]


def _npc_close_pictures(root, rendered, page, out, size):
    """Readable native-pose samples supplement wide diagnostic clips."""
    if not (root / 'npcs.json').is_file():
        return []
    from PIL import ImageDraw
    from ...proxy.npcs import compile_npcs
    asset = read(root / 'npcs.json')
    actors = [a for a in asset['actors'] if a['dynamic']][:4]
    if not actors:
        return []
    times = (0, 4, 12)
    motion = compile_npcs(rendered['world'], asset, {'gt_start': True},
                          frames=times[-1]*24+1, fps=24, seed=int(asset.get('seed', 7)))
    rows = []
    for actor in actors:
        sheet = Image.new('RGB', (size[0]*len(times), size[1]+24), 'white')
        draw = ImageDraw.Draw(sheet)
        for column, seconds in enumerate(times):
            frame = seconds*24
            position = motion['scene_subjects'][actor['id']]['frames'][frame]['position']
            x, y, z = position
            height = actor['height_m']; distance = max(2., height*2.5)
            state = {'camera': {'eye': [x-distance*.45, y-distance, z+max(1.5, height*1.1)],
                                'target': [x, y, z+height*.5], 'horizontal_fov': 60, 'up': [0, 0, 1]},
                     'joints': {}, 'objects': {eid: track['poses'][frame]
                                               for eid, track in motion['entity_tracks'].items()}}
            sheet.paste(page.shot(state, [], size=size), (column*size[0], 24))
            draw.text((column*size[0]+8, 6), f"{actor['id']} world time {seconds}s", fill='black')
        name = f"npc-close-{len(rows)}.jpg"
        sheet.save(out / name, quality=94)
        rows.append({'file': name, 'box': None,
                     'note': f"Native actor {actor['id']} at world times 0, 4, 12 seconds, compiled from the frozen asset. "
                             'Diagnostic cameras follow the actor for readable articulation/support/identity; '
                             'these samples do not certify every frame or continuous speed.'})
    return rows


def _pictures(root: Path, rendered: dict, out: Path) -> list[dict]:
    """GT | render pairs of the photograph's view (whole and in parts) and the world from away views."""
    from ...proxy import threejs
    from ...world.geometry import state_at
    from .pictures import still_pose, gt_size
    from .threejs_program import module_layout
    out.mkdir(parents=True, exist_ok=True)
    photo = Image.open(root / "source" / "gt.bin").convert("RGB")
    render = rendered["image"].resize(photo.size, Image.Resampling.LANCZOS)
    w, h = photo.size
    rows = []

    def pair(name, box, note):
        a, b = photo.crop(box), render.crop(box)
        scale = min(1.0, 1400 / max(a.size))
        size = (max(1, round(a.width * scale)), max(1, round(a.height * scale)))
        sheet = Image.new("RGB", (size[0], 2 * size[1] + 8), "white")
        sheet.paste(a.resize(size, Image.Resampling.LANCZOS), (0, 0))
        sheet.paste(b.resize(size, Image.Resampling.LANCZOS), (0, size[1] + 8))
        sheet.save(out / f"{name}.png")
        rows.append({"file": f"{name}.png", "box": list(box), "note": note})

    pair("gt-whole", (0, 0, w, h), "the photograph (top) and the world rendered from the photograph's camera (bottom)")
    for i, (u0, u1) in enumerate(((0, w // 2), (w // 4, 3 * w // 4), (w // 2, w))):
        for j, (v0, v1) in enumerate(((0, h * 3 // 5), (h * 2 // 5, h))):
            pair(f"gt-part-{i}{j}", (u0, v0, u1, v1),
                 f"a part of the same view at higher resolution (photograph top, render bottom), GT px {[u0, v0, u1, v1]}")
    layout = read(root / ".wb" / "layout.json")
    size = gt_size(layout["camera"]["image"], 1024)
    fov = layout["camera"]["horizontal_fov"]
    with threejs.Page(root / "program", width=size[0], height=size[1]) as page:
        page.init(module_layout(layout))
        for name, (eye, target) in AWAY.items():
            page.shot(state_at(rendered["world"], still_pose(eye, target, fov), 0), [], size=size).save(out / f"away-{name}.png")
            rows.append({"file": f"away-{name}.png", "box": None,
                         "note": f"the world from the photograph's camera position, looking {name} (no photograph exists here)"})
        if (root / "exploration.json").is_file():
            for k, route in enumerate(_exploration_views(read(root / "exploration.json"))):
                eye, target = route["camera_eyes"][0], route["look_at"]
                name = f"exploration-{k}"
                page.shot(state_at(rendered["world"], still_pose(eye, target, fov), 0), [], size=size).save(out / f"{name}.png")
                rows.append({"file": f"{name}.png", "box": None,
                             "note": f"completed exploration view for route {route['id']}, eye {eye}, target {target}; "
                                     "no photograph exists here: inspect coherent geometry, support and connected space"})
        rows.extend(_npc_close_pictures(root, rendered, page, out, size))
    if _has_motion(root):
        for i,sheet in enumerate(sorted((root / '.wb/probe-run/cases').glob('*/proxy-sheet.jpg'))[:2]):
            name=f'npc-motion-{i}.jpg';shutil.copy2(sheet,out / name)
            rows.append({'file':name,'box':None,'note':'Sampled persistent actor motion from the current program-checked proxy: inspect articulation, foot support, speed and identity. Sampling does not certify every frame.'})
    return rows


def wait(root: Path, *, seconds=540, poll=5.0) -> int:
    """The builder's `./wb review --wait`: print the newest review's findings (waiting up to `seconds`)."""
    import time
    root = Path(root)
    done = requests(root)
    if not done:
        print("no review requested yet: ./wb review")
        return 2
    n = done[-1]
    folder = root / "review" / str(n)
    end = time.monotonic() + seconds
    while time.monotonic() < end and not (folder / "findings.json").is_file() and not (folder / "failed.json").is_file():
        time.sleep(poll)
    if (folder / "failed.json").is_file():
        failed = read(folder / "failed.json")
        print(f"review {n} did not happen ({failed.get('status')}): {'; '.join(failed.get('problems') or [])[:400]}. "
              "That is not a judgement of the world; this BUILD cannot send another review. Leave REWORK.")
        return 2
    if not (folder / "findings.json").is_file():
        print(f"review {n} is still with the reviewer; keep working and run ./wb review --wait again.")
        return 3
    findings = read(folder / "findings.json")
    now = digest_of(world_files(root))
    print(f"review {n} of snapshot {findings['digest'][:12]} ({len(findings['findings'])} findings; "
          + ("your files are unchanged since)" if now == findings["digest"] else "you have changed files since: "
             "the findings describe the snapshot in review/" + str(n) + "/snapshot)"))
    print("summary: " + findings["summary"])
    for f in findings["findings"]:
        print(f"- [{f['id']}] {f['severity']} {f['what']} at {f['where']}: photograph shows {f['photograph']}; "
              f"render shows {f['render']}")
    print(f"Answer every id in notes.json review = {{\"request\": {n}, \"digest\": \"{findings['digest']}\", "
          "\"findings\": {id: {\"status\": \"fixed\", \"how\": ...} or {\"status\": \"not_fixed\", \"why\": ...}}}")
    return 0


# ------------------------------------------------------------------ the reviewer (harness side)

SYSTEM = ("You review a 3D world built to reproduce a photograph. You look at pictures and list what in the "
          "render differs from the photograph. You do not fix anything and you never say the world is fine "
          "when you see a difference. Answer with JSON only.")


def prompt_fields(snapshot: dict, trace: dict) -> dict:
    items = [{"id": i["id"], "label": i.get("label", ""), "count": len(i.get("instances", []))} for i in trace.get("items", [])]
    regions = [{"id": r["id"], "label": r.get("label", "")} for r in trace.get("regions", [])]
    pictures = "\n".join(f"{k + 1}. {p['file']}: {p['note']}" for k, p in enumerate(snapshot["pictures"]))
    if snapshot.get("exploration"):
        pictures += "\nFrozen exploration geometry declarations (not prior review conclusions): " + json.dumps(snapshot["exploration"], ensure_ascii=False)
    if snapshot.get('npcs'):
        pictures+='\nFrozen NPC capability declarations, not visual proof: '+json.dumps(snapshot['npcs'],ensure_ascii=False)
    w, h = snapshot.get("image_size") or [0, 0]
    return {"digest": snapshot["digest"], "pictures": pictures, "items": json.dumps(items, ensure_ascii=False),
            "regions": json.dumps(regions, ensure_ascii=False), "width": w, "height": h}


def reviewer_settings(agents: dict, builder_settings: dict) -> dict:
    """Use a separate review call with the configured Codex role."""
    if builder_settings.get("transport") == "fixture":
        return dict(agents.get("world_reviewer") or agents.get("world_reviewer_fixture")
                    or {"transport": "fixture"})
    require(builder_settings.get("transport") == "codex", "World building requires Codex CLI")
    settings = agents.get("world_reviewer") or agents.get("reviewer")
    require(settings and settings.get("transport") == "codex",
            "World review requires a Codex profile in agents.world_reviewer or agents.reviewer")
    return dict(settings)


def review_call_limit(build) -> int:
    """Default cap, plus explicitly recorded operator grants; failed calls still count."""
    base = min(MAX_TOTAL_REVIEWS, int(build.config["budgets"].get("max_review_calls", MAX_TOTAL_REVIEWS)))
    state = build.store.snapshot() if hasattr(build, "store") else {}
    return base + sum(g.get("additional_calls", 1)
                      for g in state.get("extra_review_authorizations", []))


def authorize_extra_review(build, *, evidence: str, operator: str, additional_calls: int = 1):
    """Record an explicit call allowance without changing frozen budgets or past charges."""
    from ...core import ledger, now
    require(evidence.strip() and operator.strip(), "An extra review needs the actual instruction and operator")
    require(type(additional_calls) is int and additional_calls > 0,
            "Additional review calls must be a positive integer")
    with build.store.transaction() as state:
        require(not any(c["status"] in ledger.OPEN + ("UNCERTAIN",)
                        for c in state.get("agent_calls", {}).values()),
                "Settle pending calls before authorizing an extra review")
        grants = state.setdefault("extra_review_authorizations", [])
        require(not any(g["evidence"] == evidence and g["operator"] == operator for g in grants),
                "This instruction already authorized an extra review")
        grant = {"number": len(grants) + 1, "additional_calls": additional_calls, "evidence": evidence,
                 "operator": operator, "at": now()}
        grants.append(grant)
        build.store.event(state, "EXTRA_REVIEW_AUTHORIZED", **grant)
    return grant


def review_one(build, root: Path, n: int, settings: dict, rev: str) -> dict:
    """Run the reviewer on request n of `root` (one charged call); write findings.json or failed.json."""
    from ...agents import AgentCall, run_charged
    from ...contracts import validate_json
    root = Path(root)
    folder = root / "review" / str(n)
    snapshot = read(folder / "snapshot.json")
    # The snapshot must still be what was requested: the pictures and files are judged as frozen.
    files = {str(p.relative_to(folder / "snapshot")): p.read_bytes()
             for p in sorted((folder / "snapshot").rglob("*")) if p.is_file()}
    require(digest_of(files) == snapshot["digest"], f"review {n}: the frozen snapshot changed after the request")
    require(snapshot.get("revision") == rev, "review request belongs to another BUILD")
    self_check = snapshot.get("self_check") or {}
    require(self_check.get("verdict") == "PASS" and not self_check.get("problems"),
            "independent review needs a passed self-check")
    prior = [c for c in build.store.snapshot().get("agent_calls", {}).values()
             if c.get("stage") == "REVIEW" and c.get("attempt") == rev]
    require(not prior, "this BUILD has already sent its one independent review")
    trace = json.loads(files["trace.json"])
    fields = prompt_fields(snapshot, trace)
    if not fields["width"]:               # a snapshot taken before sizes were recorded
        fields.update(zip(("width", "height"), Image.open(root / "source" / "gt.bin").size))
    call = AgentCall(role="world_reviewer", system=SYSTEM,
                     prompt=build.fill("worldbuild/world-review", **fields),
                     schema=FINDINGS_SCHEMA,
                     images=[folder / "pictures" / p["file"] for p in snapshot["pictures"]],
                     templates=[build.binding("worldbuild/world-review")])
    out = build.revision(rev) / "reviews" / str(n)
    result = run_charged(build.store, f"world-review-{rev}-{n}", call, settings, out, stage="REVIEW",
                         limit=review_call_limit(build), attempt=rev,
                         retries=0)
    if result.status == "SUCCEEDED" and result.output is not None:
        answer = result.output
        problems = []
        try:
            validate_json(answer, FINDINGS_SCHEMA)
        except Exception as error:  # noqa: BLE001
            problems.append(f"the review answer does not follow its schema: {error}"[:400])
        if answer.get("digest") != snapshot["digest"]:
            problems.append("the review answer names a different snapshot digest")
        ids = [f["id"] for f in answer.get("findings", [])]
        if len(set(ids)) != len(ids):
            problems.append("two findings share an id")
        if not problems:
            findings = {"schema": SCHEMA, "request": n, "digest": snapshot["digest"], "reviewer": {
                "transport": settings.get("transport"), "model": settings.get("model"), "effort": settings.get("effort"),
                "call": result.attempt}, "summary": answer["summary"], "findings": answer["findings"]}
            write(folder / "findings.json", findings)
            shutil.copyfile(out / "receipt.json", folder / "receipt.json") if (out / "receipt.json").is_file() else None
            return findings
        failure = {"request": n, "digest": snapshot["digest"], "status": "REFUSED", "problems": problems,
                   "call": result.attempt}
    else:
        failure = {"request": n, "digest": snapshot["digest"], "status": result.status,
                   "problems": (result.receipt or {}).get("problems") or [], "call": result.attempt}
    # A technical failure is not a judgement: the builder is told the review did not happen.
    write(folder / "failed.json", failure)
    return failure


class Reviewer:
    """A thread beside one BUILD call: answers each review request the workbench writes."""

    def __init__(self, build, root: Path, settings: dict, rev: str, poll=5.0):
        self.build, self.root, self.settings, self.rev, self.poll = build, Path(root), settings, rev, poll
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="world-review", daemon=True)
        self.errors: list[str] = []

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        # A request written in the call's last seconds is still answered: the next call reads it.
        self._pending()

    def _pending(self):
        for n in requests(self.root):
            folder = self.root / "review" / str(n)
            if (folder / "snapshot.json").is_file() and not (folder / "findings.json").is_file() \
                    and not (folder / "failed.json").is_file():
                try:
                    review_one(self.build, self.root, n, self.settings, self.rev)
                except Exception as error:  # noqa: BLE001 - recorded, the build continues
                    self.errors.append(f"review {n}: {error}"[:600])
                    write(folder / "failed.json", {"request": n, "status": "ERROR", "problems": [str(error)[:600]]})

    def _run(self):
        while not self._stop.wait(self.poll):
            self._pending()


# ------------------------------------------------------------------ the builder's answers (audit side)

def answered_in(root: Path, revision) -> list[int]:
    """The answered reviews requested during BUILD call `revision`."""
    root = Path(root)
    return [n for n in requests(root) if (root / "review" / str(n) / "findings.json").is_file()
            and read(root / "review" / str(n) / "snapshot.json").get("revision") == revision]


def check_answers(root: Path, notes: dict) -> list[str]:
    """What is wrong with notes.json `review` against the newest review of this workbench."""
    root = Path(root)
    answered = [n for n in requests(root) if (root / "review" / str(n) / "findings.json").is_file()]
    if not answered:
        return []
    n = answered[-1]
    findings = read(root / "review" / str(n) / "findings.json")
    given = notes.get("review") if isinstance(notes, dict) else None
    if not isinstance(given, dict):
        return [f"notes.json has no `review` answer to review {n} ({len(findings['findings'])} findings)"]
    problems = []
    if given.get("request") != n or given.get("digest") != findings["digest"]:
        problems.append(f"notes.json review answers request {given.get('request')} / digest "
                        f"{str(given.get('digest'))[:12]}, but the newest review is {n} / {findings['digest'][:12]}")
    answers = given.get("findings") or {}
    missing = [f["id"] for f in findings["findings"] if f["id"] not in answers]
    if missing:
        problems.append(f"review {n} findings without an answer in notes.json review: {missing[:12]}")
    for key, a in answers.items():
        if not isinstance(a, dict) or a.get("status") not in ANSWER_STATUSES or len(str(a.get("how") or a.get("why") or "")) < 10:
            problems.append(f"review answer {key}: status fixed (with how) or not_fixed (with why)")
    return problems
