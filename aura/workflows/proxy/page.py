"""Publish the evidence needed to review each shot. Full plans stay in the batch state."""
from __future__ import annotations

from collections import Counter
import html
import os
from pathlib import Path
import re
from urllib.parse import quote

from ...core import read, write_text
from ...reporting import case_browser, hub
from ...reporting.case_browser import CONTENT_LABEL, STATUS_LABEL
from .retention import production_history

VIEWS = {"first_person": "Scene camera", "external": "External camera"}
_LOCAL_DETAIL = re.compile(r"(?<![\w.])(?:[a-z]:[\\/]|(?:~|\.\.?)?[/\\](?=\S)|[a-z]+://|"
                           r"bearer\s|sk-\w{8}|\w*(?:api_key|password|token)\s*[:=])", re.I)


def _text(value):
    """Keep a readable description while omitting local paths and service details."""
    match = _LOCAL_DETAIL.search(value)
    if match:
        value = value[:match.start()] + "[details omitted]"
    return html.escape(value)


def _rel(path, page_dir):
    return quote(Path(os.path.relpath(path, page_dir)).as_posix())


def _stage(batch):
    if batch.config.get("split") == "test":
        return "proxy-test"
    return "proxy-trial" if batch.config.get("production") else "proxy-batch"


def publication(batch, *, state=None, history=None):
    """Group retained shots with their source batch in automatic and CLI reports."""
    state = state if state is not None else batch.store.snapshot()
    history = history if history is not None else production_history(batch, state)
    stage = _stage(batch)
    ready = sum(r['status'] == 'READY' for r in state['cases'].values())
    expansions = sum(bool(h['config'].get('extension', {}).get('added_ids')) for h in history[1:])
    count = batch.config['count']
    return dict(count=count, target_count=count, purpose=batch.config.get('split', 'train'),
                status=f'Program checks {ready}/{count} · Supplements {len(history)-1-expansions}'
                       + (f' · Expansions {expansions}' if expansions else ''),
                members=[stage + '/' + h['config']['id'] for h in history[:-1]])


def _history_table(history, page_dir):
    if len(history) < 2:
        return ''
    rows = []
    supplements = 0
    for index, item in enumerate(history):
        config, state = item['config'], item['state']
        retained = (item['retention'] or {}).get('cases', {})
        ready = {cid for cid, r in state['cases'].items() if r['status'] == 'READY'}
        if config.get('extension', {}).get('added_ids'):
            label = f'Expanded to {config["count"]}'
        elif index:
            supplements += 1
            label = f'Supplement {supplements}'
        else:
            label = 'Initial batch'
        source = item['root'] / 'review.html'
        if item is not history[-1] and source.is_file():
            label = f'<a href="{_rel(source, page_dir)}">{label} · Results and findings</a>'
        rows.append(f'<tr><td>{label}</td><td>{len(retained)}</td><td>{config["count"]-len(retained)}</td>'
                    f'<td>{len(ready.difference(retained))}</td><td>{len(ready)}/{config["count"]}</td></tr>')
    return ('<details class="production-history"><summary>Batch history</summary>'
            '<p>Each retained shot counts once. Totals reflect automated checks only.</p>'
            '<table><thead><tr><th>Batch</th><th>Retained</th><th>Requested</th>'
            '<th>New passes</th><th>Total passed</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></details>')


def _motion(folder, media, page_dir):
    if not folder or not (folder / "case.json").is_file():
        return ""
    case = read(folder / "case.json")
    details = []
    for event in case.get("scene_event_records", []):
        window = event.get("evidence", {}).get("window")
        if window:
            duration = window['clip_frames'] / event['fps']
            details.append(f'<p class="event-window">{_text(event["id"])} · '
                           f'Start at {window["requested_start_s"]:g} s and record {duration:g} s. '
                           'Earlier motion sets the initial state and adds no time to the clip.</p>')
        identities = ', '.join(event['sources'] + event.get('entities', []))
        details.append(f'<details><summary>{_text(event["id"])} · {_text(event["type"])}</summary>'
                       f'<p>{_text(identities)}</p></details>')
    timeline = case.get("npc_simulation")
    if timeline:
        details.append(f'<p>NPC time {timeline["start_time_s"]:.2f}–{timeline["end_time_s"]:.2f} s · '
                       f'Seed {timeline["seed"]} · Start policy {_text(timeline["start_policy"])}</p>')
    tracked = case.get("scene_subjects", {})
    if tracked:
        rows = []
        for name, motion in tracked.items():
            frames = motion['frames']
            speed = max((f.get('speed_m_s', 0) for f in frames), default=0)
            distance = motion.get('path_length_m', motion['displacement_m'])
            rows.append(f'<tr><td>{_text(name)}</td><td>{_text(motion["motion_source"])}</td>'
                        f'<td>{motion["displacement_m"]:.2f} m</td><td>{distance:.2f} m</td>'
                        f'<td>{speed:.2f} m/s</td><td>{len(frames)}</td></tr>')
        details.append(f'<details><summary>Tracked subjects ({len(tracked)})</summary><table>'
                       '<tr><th>ID</th><th>Motion source</th><th>Displacement</th><th>Distance</th>'
                       f'<th>Peak speed</th><th>Frames</th></tr>{"".join(rows)}</table></details>')
    if details:
        files = (("scene-events", "Event evidence"), ("trace", "Frame data"),
                 ("controls", "Controls"), ("npc-state", "NPC snapshots"))
        details.append(' · '.join(f'<a href="{_rel(path, page_dir)}">{label}</a>'
                                  for name, label in files if (path := media / f"{name}.json").is_file()))
    return ''.join(details)


def _card(cid, row, subjects, root, page_dir, first):
    plan, slot, status = row.get("plan") or {}, row["slot"], row["status"]
    folder = root / row["folder"] if row.get("folder") else None
    media = folder / "render" / "cases" / cid if folder else None
    video = ""
    if media and (media / 'proxy.mp4').is_file():
        video = f'<video src="{_rel(media / "proxy.mp4", page_dir)}" controls muted loop playsinline preload="metadata"></video>'
    if slot["gt_start"] and first:
        video += f'<img class="gt" src="{_rel(first, page_dir)}" alt="First frame reference">'
    figures = []
    for subject in plan.get("subjects", []):
        record = subjects.get(f"{cid}/{subject['id']}")
        image, source = "", "No reference image"
        if record:
            ref = Path(record["folder"]) / "reference.png"
            image = f'<img src="{_rel(ref, page_dir)}" alt="Subject reference">'
            source = _text(record["variant"]) + (" · Reused" if record["reused"] else " · New library entry")
        figures.append(f'<figure>{image}<figcaption>{_text(subject["id"])} · {_text(subject["category"])} · '
                       f'{source}</figcaption></figure>')
    speeds = "".join(f"<li>{r['start']:.1f}–{r['end']:.1f} s · Planned {r['planned']} · Measured {r['measured']} "
                     f"({r['speed_m_s']} m/s, {r['turn_deg_s']}°/s, zoom {r['zoom_deg']}°)</li>"
                     for r in row.get("camera_speed") or [])
    problems = "".join("<li>" + _text(p.partition("\n")[0]) + "</li>" for p in row.get("problems") or [])
    exploration = plan.get("exploration") or {}
    stages = "".join(f'<li>{s["start"]:.1f}–{s["end"]:.1f} s · {_text(s["region"])} · '
                     f'{_text(s["purpose"])}</li>' for s in exploration.get("stages", []))
    route = _text(exploration.get("route") or "Free exploration")
    environment = ''.join(f'<li>{r["start"]:g}–{r["end"]:g} s · '
                          f'{_text(", ".join(r["targets"]))} · {_text(r["description"])}</li>'
                          for r in plan.get('shot', {}).get('environment', []))
    targets = ", ".join(m["target"] for m in plan.get("scene_motion", []))
    content = CONTENT_LABEL.get(slot["content"], slot["content"])
    view = VIEWS.get(slot["viewpoint"], slot["viewpoint"])
    tags = [content, view, "Photo start" if slot["gt_start"] else "Scene start"]
    if slot.get("follow"):
        tags.append("Follow subject")
    return f'''<section class="card case-card {'ok' if status == 'READY' else 'bad'}" {case_browser.attributes(plan, status=status, slot=slot)}>
<h2>{_text(cid)} · {_text(plan.get("title", ""))}</h2>
<p class="tags">{_text(" · ".join(tags))} · Plan {row.get("round", 0)} · <b>{_text(STATUS_LABEL.get(status, status))}</b></p>
<div class="media">{video}</div>
<p>{_text(plan.get("story", ""))}</p>
{f'<p>Route · {route}</p><ol>{stages}</ol>' if exploration else ''}
{f'<p>Moving subjects · {_text(targets)}</p>' if targets else ''}
{_motion(folder, media, page_dir)}
{f'<details><summary>Planned observations</summary><ol>{environment}</ol></details>' if environment else ''}
<p class="end">End state · {_text(plan.get("end_state", ""))}</p>
<div class="subjects">{"".join(figures)}</div>
{f'<details><summary>Camera speed</summary><ul>{speeds}</ul></details>' if speeds else ''}
{f'<details open><summary>Findings</summary><ul>{problems}</ul></details>' if problems else ''}
</section>'''


def write_page(batch, *, out=None, publish=True) -> Path:
    """Render a single snapshot so all cards and totals describe the same review."""
    state = batch.store.snapshot()
    history = production_history(batch, state)
    config, root = batch.config, batch.root
    page = Path(out or root / "review.html")
    first = batch.first_frame()
    cases = state["cases"]
    cards = [_card(cid, row, state["subjects"], root, page.parent, first) for cid, row in sorted(cases.items())]
    counts = Counter(row["status"] for row in cases.values())
    summary = " · ".join(f"{STATUS_LABEL.get(k, k)} {v}" for k, v in sorted(counts.items()))
    views = Counter(row["slot"]["viewpoint"] for row in cases.values())
    routes = [(r.get("plan") or {}).get("exploration") or {} for r in cases.values()]
    names = sorted({r["route"] for r in routes if r.get("route")})
    free = sum(r.get("mode") == "free" for r in routes)
    ratios = []
    for name, value in config["ratios"].items():
        if name == "viewpoint":
            continue
        label = "Photo start" if name == "gt_start" else name.replace("_", " ").capitalize()
        if isinstance(value, dict):
            shares = ", ".join(f"{CONTENT_LABEL.get(k, k)} {v:g}" for k, v in value.items() if v)
        else:
            shares = f"{value:.0%}"
        ratios.append(f"{label} {shares}")
    diversity_label = 'Diversity checks' if (config.get('diversity_policy') or {}).get('enforce', True) else 'Diversity guidance'
    diversity = ' · '.join(f'<a href="{_rel(root / r["path"], page.parent)}">{diversity_label} {i+1}</a>'
                           for i, r in enumerate(state.get('diversity_reports', [])))
    npc_scope = ('<p>This pilot assesses ongoing character behavior only.</p>'
                 if config.get('coverage_scope') == 'npc' else '')
    motion = ('Persistent NPCs' if getattr(batch.scene,'npcs',None) else
              'Ambient motion ' + ('on' if config.get('ambient_scene_motion') else 'off'))
    mode = {'whole_batch': 'Joint planning', 'hybrid': 'Procedural sampling and model planning'}.get(
        config.get('planning_mode'), 'Batch planning')
    text = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{_text(config["id"])} · Proxy batch</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;background:#f6f6f4;color:#222}}
.card{{background:#fff;border-radius:8px;padding:14px 18px;margin:18px 0;border-left:6px solid #3a7}}
.card.bad{{border-left-color:#c44}}
.media{{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-start}}
video{{max-width:100%;width:{config["proxy"]["size"][0]}px}} img.gt{{width:360px;max-width:100%}}
.subjects{{display:flex;gap:10px;flex-wrap:wrap}} .subjects img{{width:180px;border:1px solid #ddd}}
figure{{margin:0}} figcaption{{font-size:12px;color:#555;max-width:200px}}
.tags{{color:#555}}
table{{max-width:100%;table-layout:fixed;width:100%}} td,th,li,p{{overflow-wrap:anywhere}}
</style>
<h1>{_text(history[0]['config']["id"])} · {config["count"]} {"proxy" if config["count"] == 1 else "proxies"}</h1>
{npc_scope}
<p>Scene {_text(batch.scene.id)} ({_text(config["environment"])}) · {_text(summary)}</p>
{_history_table(history, page.parent)}
<p>Scene camera {views["first_person"]} · External camera {views["external"]} · Views follow the content mix.</p>
<p>Sampling weights · {_text(" · ".join(ratios))}</p>
<p>{mode} · {motion} · Free explorations {free} · Named routes {_text(", ".join(names) or "none")}</p>
{diversity}
{case_browser.controls()}<div class="case-grid">{"".join(cards)}</div>{case_browser.script()}</html>'''
    write_text(page, text)
    destination = hub.automatic_root(root) if publish else None
    if destination:
        stage = _stage(batch)
        # The hub numbers training batches and appends the case count to every label.
        title = f'Evaluation proxies · {config["id"]}' if stage == 'proxy-test' else None
        hub.register(batch.scene.id, stage, config['id'], page, root=destination,
                     title=title,
                     reference=batch.scene.photograph, **publication(batch, state=state, history=history))
    return page
