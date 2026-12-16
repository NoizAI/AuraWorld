"""Build offline run and round reports from frozen records.

The report embeds its source data as JSON and links to local media. It
keeps generation, independent review and adoption separate and never
changes a verdict or gate.
"""
from __future__ import annotations

import html
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from ..core import ledger, read, write, write_text
from ..core import usage as usage_records

HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>%(title)s</title>
<style>
 body{font-family:system-ui,-apple-system,"Noto Sans CJK SC",sans-serif;margin:24px;max-width:1500px}
 table{border-collapse:collapse;margin:12px 0}td,th{border:1px solid #ccc;padding:4px 8px;font-size:13px;vertical-align:top}
 figure{display:inline-block;margin:4px;vertical-align:top}figcaption{font-size:12px;color:#333}
 .PASS{color:#0a7}.REWORK{color:#b00}.FAILED{color:#a60}.BLOCKED{color:#a60}.pending{color:#36c}
 .tag{display:inline-block;border:1px solid #999;border-radius:3px;padding:0 4px;margin:1px;font-size:12px}
 .case{border-top:2px solid #ddd;padding:8px 0}.obs{white-space:pre-wrap;font-size:12px;max-width:900px}
 code{background:#f4f4f4;padding:1px 3px}img.frame{width:160px}
</style></head><body>"""

# Videos in one `.sync` group play, pause and seek together (proxy beside generated video).
SYNC = """<script>
document.querySelectorAll('.sync').forEach(function(group){
  var vs=[].slice.call(group.querySelectorAll('video')),busy=false;
  function each(src,f){if(busy)return;busy=true;vs.forEach(function(v){if(v!==src)f(v)});busy=false;}
  vs.forEach(function(v){
    v.addEventListener('play',function(){each(v,function(o){o.currentTime=v.currentTime;o.play()})});
    v.addEventListener('pause',function(){each(v,function(o){o.pause()})});
    v.addEventListener('seeked',function(){each(v,function(o){if(Math.abs(o.currentTime-v.currentTime)>0.05)o.currentTime=v.currentTime})});
  });
  var b=group.querySelector('button.play');
  if(b)b.addEventListener('click',function(){vs.forEach(function(v){v.currentTime=0;v.play()})});
});
</script>"""

# Status -> (label code, text). The code is what counts are grouped by.
LABELS = {
    "PLANNED": ("NOT_STARTED", "Awaiting proxy render"),
    "PROXY_READY": ("NOT_STARTED", "Proxy ready · Awaiting generation"),
    "PROXY_REWORK": ("PROXY_REWORK", "Proxy failed CPU checks"),
    "PREPARED": ("GENERATING", "Prepared · Awaiting generation"),
    "GENERATED": ("GENERATED_ONLY", "Generated · Awaiting review"),
    "REVIEW_REOPENED": ("REVIEW_REOPENED", "Review reopened at user request"),
    "PASS": ("PASS", "Review passed"),
    "REWORK": ("REWORK", "REWORK · Awaiting repair"),
    "REWORK_FINAL": ("REWORK", "REWORK · Round limit reached"),
    "FAILED_RETRY": ("FAILED", "Technical failure · Retrying without a quality verdict"),
    "FAILED_USER": ("FAILED", "Technical failure · Retries exhausted, awaiting user decision"),
    "FAILED_CLOSED": ("FAILED", "Technical failure · Closed by user without a verdict or export"),
    "REFERENCE_CAPPED": ("REFERENCE_CAPPED", "Stopped at the subject reference limit without approval"),
    "SUBJECT_REVISION": ("SUBJECT_REVISION", "Subject revision required · Rebuild the proxy"),
    "DROPPED": ("DROPPED", "Removed from scope"),
}
LEGEND = [
    ("GENERATED_ONLY", "Video generated. Independent review is pending."),
    ("REVIEW_PENDING", "Review requested. Awaiting the outcome."),
    ("REVIEW_REOPENED", "A user flagged a missed issue. The original review remains available while a new one is pending."),
    ("PASS", "The independent reviewer approved the sample. Export is recorded separately."),
    ("REWORK", "The reviewer requested changes. Repairs continue while budget remains. At the round limit the result stays REWORK."),
    ("FAILED", "A generation call failed or review produced no verdict. After automatic retries run out, the video and failure records remain available. "
               "Export waits for a user decision (`aw run technical-failures --decide retry|mark`)"),
    ("REFERENCE_CAPPED", "The subject reference reached its attempt limit without passing. The case stops before video generation or base H3 fallback."),
    ("SUBJECT_REVISION", "The reviewer requested REBUILD_PROXY. Image generation pauses until the subject is revised and approved."),
    ("BLOCKED", "An unconfirmed call or scheduling hold blocks progress. No quality verdict is available."),
    ("ACCEPTED", "User acceptance via `aw run accept` records the displayed version and user feedback. It leaves the verdict and training set unchanged."),
]
GROUPS = (("review", "Review"), ("reference", "Reference images"), ("repair", "Repair"), ("blocked", "Blocked"),
          ("skipped", "Technical failures on hold"))
OPEN = ("INTENT", "RUNNING")


def _e(value) -> str:
    return html.escape(str(value))


def _status_text(status):
    if status in ("UNCERTAIN", "REVIEW_UNCERTAIN"):
        return "Execution blocked · Unconfirmed outcome"
    if status in ("FAILED", "REVIEW_FAILED"):
        return "Execution failed"
    return status


def _href(target: Path, page: Path) -> str:
    return quote(os.path.relpath(Path(target), Path(page).parent))


def _snapshot_times(updated_at: str):
    """The record's own time (UTC) plus the same instant in the machine's local zone."""
    stamp = datetime.fromisoformat(updated_at)
    local = stamp.astimezone()
    return {"state_updated_at": updated_at, "local": local.isoformat(timespec="seconds"),
            "timezone": local.tzname() or str(local.utcoffset()),
            "report_generated_at": datetime.now(timezone.utc).isoformat()}


def _data_block(data: dict) -> str:
    # The underlying gate records include operator identities and verbatim feedback.
    if "gate_provenance" in data:
        data = {**data, "gate_provenance": {
            gate: {k: record.get(k) for k in ("at", "decision")}
            for gate, record in data["gate_provenance"].items()}}
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).replace("<", r"\u003c")
    return f'<script type="application/json" id="report-data">{text}</script>'


def _gate_provenance_html(gates: dict, provenance: dict) -> str:
    """Show the recorded decision and timestamp for each gate."""
    if not gates:
        return "<li>None</li>"
    rows = []
    for gate, decision in gates.items():
        prov = provenance.get(gate) or {}
        when = f" · {_e(prov['at'])}" if prov.get("at") else ""
        rows.append(f"<li>{_e(gate)} · <b>{_e(decision or 'Pending')}</b>{when}</li>")
    return "".join(rows)


def _read_optional(path: Path):
    return read(path) if path.is_file() else None


# ------------------------------------------------------------------ run


def _review_token(root: Path, state: dict, case_id: str, attempt: dict):
    """The review of an attempt: its recorded verdict review, else the latest outcome for it."""
    if attempt.get("review"):
        return attempt["review"]
    tokens = [t for t, v in state.get("reviews", {}).items()
              if v.get("case_id") == case_id and v.get("attempt") == attempt["id"]]
    def at(token):
        outcome = _read_optional(root / "reviews" / token / "outcome.json") or {}
        return outcome.get("at", "")
    return max(tokens, key=at) if tokens else None


def _repair_strategy(root: Path, case_id: str, attempt_id: str):
    plan = _read_optional(root / "repairs" / f"{case_id}-{attempt_id}" / "plan.json")
    return plan.get("strategy") if plan else None


def controller_holds(run) -> dict:
    """Read holds from the most recent controller for each case."""
    from ..core.paths import data_root
    latest = {}
    folders = list((run.root / "controllers").glob("*/controller.json"))
    shared = data_root() / "controllers"
    if shared.is_dir():
        folders += list(shared.glob("*/controller.json"))
    for path in folders:
        config = read(path)
        member = next((m for m in config.get("members", []) if m.get("run") == run.config["id"]
                       and m.get("run_sha256") == run.config["sha256"]), None)
        if not member:
            continue
        state = _read_optional(path.parent / "state.json") or {}
        if state.get("status") == "HANDED_OFF":
            continue                        # its holds were carried over to the successor
        for case_id in member.get("cases", []):
            if case_id not in latest or config["created_at"] > latest[case_id][0]:
                hold = state.get("holds", {}).get(f"{run.config['id']}/{case_id}")
                latest[case_id] = (config["created_at"], config["id"], hold)
    return {c: {**hold, "controller": cid} for c, (_, cid, hold) in latest.items() if hold}


FINAL_LABELS = ("PASS", "REWORK_FINAL", "FAILED_CLOSED", "REFERENCE_CAPPED", "DROPPED")


def _display_status(row) -> str:
    """Group cases by outcome, distinguishing pending decisions and capped repairs."""
    from ..core.results import is_capped, result_of, waiting_for
    result = result_of(row)
    if result == "REWORK":
        return "REWORK_FINAL" if is_capped(row) else "REWORK"
    if result == "FAILED":
        return {"retry": "FAILED_RETRY", "user": "FAILED_USER", "closed": "FAILED_CLOSED"}.get(waiting_for(row),
                                                                                              "FAILED_USER")
    return row["status"]


def _case_entry(root: Path, state: dict, case_id: str, row: dict, adopted: dict, hold=None):
    """One case's label, waiting group and review details, all read from records."""
    status = _display_status(row)
    code, text = LABELS.get(status, (status, status))
    attempts = row.get("attempts", [])
    latest = attempts[-1] if attempts else None
    group, detail = None, None
    call = state["calls"].get(latest["call_id"]) if latest and latest.get("call_id") else None
    if status == "PREPARED" and call:
        if call["status"] in OPEN:
            text = "Generating"
        elif call["status"] in ("UNCERTAIN", "FAILED"):
            code, text, group = "BLOCKED", "Generation blocked · " + (
                "Unconfirmed outcome" if call['status'] == "UNCERTAIN" else "Confirmed failure"), "blocked"
            detail = call.get("error")
    if status == "GENERATED":
        group = "review"
        running = [c for c in state.get("agent_calls", {}).values()
                   if c.get("stage") == "REVIEW" and c.get("case_id") == case_id
                   and c.get("attempt") == latest["id"] and c["status"] in OPEN]
        if running:
            code, text = "REVIEW_PENDING", "Review in progress"
    elif status == "REVIEW_REOPENED":
        group = "review"
    elif status == "REWORK":
        reviewed = next((a for a in reversed(attempts) if a.get("review")), None)
        if reviewed and reviewed is latest and "reference" in (_repair_strategy(root, case_id, latest["id"]) or "").split("+"):
            text, group = "REWORK · Awaiting reference image", "reference"
        else:
            group = "repair"
    elif status == "SUBJECT_REVISION":
        group = "reference"
    elif status == "FAILED_RETRY":
        group = "blocked"
        text = "Technical failure · Review · " + ("Unconfirmed outcome" if latest and latest['status'] == "REVIEW_UNCERTAIN"
                                        else "Retrying") + " (no quality verdict)"
    elif status == "FAILED_USER":
        # Not a verdict and not progress: it waits for the user's decision on the batch of
        # technical failures (retry with a fresh budget, or close them).
        group = "skipped"
        stage = "Generation" if (row.get("failure") or {}).get("stage") == "generation" \
            or row["status"] == "GENERATION_SKIPPED" else "Review"
        text = f"Technical failure · {stage} · Retries exhausted, awaiting user decision (no quality verdict)"
    if status not in FINAL_LABELS:
        calls = [c for book in ("calls", "agent_calls") for c in state.get(book, {}).values()
                 if c.get("case_id") == case_id]
        if any(c["status"] == "UNCERTAIN" for c in calls):
            code, text, group = "BLOCKED", "Execution blocked · Unconfirmed outcome", "blocked"
        elif row.get("images") and not any(c["status"] in OPEN for c in calls):
            image = row["images"][-1]
            entry = image.get("crops", [])[-1] if image.get("crops") else image
            if entry["status"] in ("FAILED", "REVIEW_SKIPPED") or (
                    entry["status"] in ("GENERATED", "AWAITING_SCOPED_REVIEW") and entry.get("failed_reviews")):
                code, text, group = "BLOCKED", "Image generation or review failed", "blocked"
    if hold and status not in FINAL_LABELS:
        code, group = "BLOCKED", "blocked"
        text = "Scheduling paused (" + ("Unconfirmed outcome" if hold.get("status") == "UNCERTAIN"
                                         else "Confirmed failure") + f") · {text}"
        detail = hold.get("reason") or detail
    shown = next((a for a in reversed(attempts) if a.get("output")), None)
    review = None
    if shown:
        token = _review_token(root, state, case_id, shown)
        if token:
            folder = root / "reviews" / token
            assignment = _read_optional(folder / "assignment.json") or {}
            result = _read_optional(folder / "result.json")
            outcome = state.get("reviews", {}).get(token, {})
            frames = []
            # Use the assignment to identify both paired and separate review frames.
            attached = {Path(e["path"]).name for e in assignment.get("evidence") or []}
            for index in assignment.get("frames", []):
                pair = {"frame": index}
                sheet = folder / f"pair-{index:04d}.png"
                if sheet.name in attached and sheet.is_file():
                    pair["pair"] = sheet
                else:
                    for kind in ("video", "proxy"):
                        path = folder / f"{kind}-{index:04d}.png"
                        if path.is_file():
                            pair[kind] = path
                frames.append(pair)
            review = {"token": token, "status": outcome.get("status") or ("SUBMITTED" if result else None),
                      "verdict": result["verdict"] if result else None,
                      "checks": dict(result["checks"]) if result else {},
                      "observations": result.get("observations", "") if result else "",
                      "coverage": result.get("coverage", "") if result else "",
                      # Expose the same structured findings used for repair.
                      "defects": list(result.get("defects") or []) if result else [],
                      "supplemental_frames": result.get("supplemental_frames", []) if result else [],
                      "reason": outcome.get("reason"), "frames": frames, "reviewer": outcome.get("reviewer")}
            if not detail and review["reason"]:
                detail = review["reason"]
    acceptances = [a["attempt"] for a in state.get("acceptances", {}).get(case_id, [])]
    return {"status": row["status"], "label": code, "text": text, "group": group, "detail": detail,
            "pilot": row.get("pilot", False), "attempts": attempts, "shown": shown, "review": review,
            "proxy": (row.get("bindings") or {}).get("proxy"), "accepted": acceptances,
            "adopted": sorted(adopted.get(case_id, [])), "input_reviews": row.get("input_reviews", [])}


def input_modes(run, state) -> dict:
    """VIDEO requests by actual input mode: requests, cases, images, text length, renderer.

    Read from each request.json: an adaptive request records `input_mode`; for the run-wide
    policies the mode follows from its images (none = `proxy_only`) and is marked `derived`. The
    renderer is the identity the provider receipt reports when it has one, else the request's.
    """
    table = {}
    for case_id, row in sorted(state["cases"].items()):
        for attempt in row.get("attempts", []):
            if attempt.get("stage") != "VIDEO" or attempt["status"] in ("SUPERSEDED", "SEND_FAILED"):
                continue
            request = _read_optional(run.root / attempt["request"]["path"]) or {}
            mode = request.get("input_mode") or ("with_references" if request.get("images") else "proxy_only")
            receipt = _read_optional(run.root / "calls" / attempt["call_id"] / "provider-receipt.json") or {}
            renderer = (receipt.get("renderer") or {}).get("name") or (request.get("renderer") or {}).get("name")
            slot = table.setdefault(mode, {"requests": 0, "cases": set(), "images": 0, "prompt_chars": 0,
                                           "renderers": {}, "derived": 0, "pass": 0})
            slot["requests"] += 1
            slot["cases"].add(case_id)
            slot["images"] += len(request.get("images", []))
            slot["prompt_chars"] += request.get("prompt_chars", len(request.get("prompt", "")))
            slot["renderers"][renderer] = slot["renderers"].get(renderer, 0) + 1
            slot["derived"] += "input_mode" not in request
            slot["pass"] += attempt["status"] == "PASS"
    return {mode: {**slot, "cases": len(slot["cases"]),
                   "mean_prompt_chars": round(slot["prompt_chars"] / slot["requests"], 1)}
            for mode, slot in sorted(table.items())}


def _input_modes_html(modes):
    if not modes:
        return ""
    rows = "".join(f"<tr><td>{_e(m)}</td><td>{s['requests']}</td><td>{s['cases']}</td><td>{s['pass']}</td>"
                   f"<td>{s['images']}</td><td>{s['mean_prompt_chars']}</td>"
                   f"<td>{_e(', '.join(f'{k}: {v}' for k, v in sorted(s['renderers'].items(), key=str)))}</td>"
                   f"<td>{s['derived']}</td></tr>" for m, s in modes.items())
    return ("<h2 id='input-modes'>Input modes</h2><table><tr><th>Mode</th><th>Requests</th><th>case</th><th>Review passed</th>"
            "<th>Images including GT</th><th>Mean prompt length (characters)</th><th>Renderers</th><th>Inferred from images</th></tr>" + rows + "</table>"
            "<p><small>Each video request uses its recorded inputs. proxy_only uses the proxy and optional text. with_references adds the "
            "original photo and approved references. When input_mode is absent, the report infers it from the images.</small></p>")


def run_summary(run, *, fallback_index=None) -> dict:
    """Everything a run report shows, from one snapshot of the run's records (no writes)."""
    state = run.store.snapshot()
    root = run.root
    adopted = {}
    for export_id, export in sorted(state.get("adopted", {}).items()):
        manifest = _read_optional(root / export["manifest"]["path"]) or {}
        for pair in manifest.get("pairs", manifest.get("cases", [])):
            adopted.setdefault(pair["case_id"], []).append(f"{export_id}:{pair.get('attempt', '')}".rstrip(":"))
    holds = controller_holds(run)
    cases = {cid: _case_entry(root, state, cid, row, adopted, holds.get(cid))
             for cid, row in sorted(state["cases"].items())}
    counts, labels = {}, {}
    for entry in cases.values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        labels[entry["label"]] = labels.get(entry["label"], 0) + 1
    waiting = {key: sorted(c for c, e in cases.items() if e["group"] == key) for key, _ in GROUPS}
    calls_used = ledger.budget_used(state)
    reviews_used = ledger.budget_used(state, "REVIEW", ledger="agent_calls")
    return {"run": run.config["id"], "scene": run.config["scene"]["scene_id"], "mode": run.config["mode"],
            "snapshot": {**_snapshot_times(state["updated_at"]), "state_revision": state.get("revision")},
            "counts": counts, "labels": labels, "waiting": waiting,
            "accepted": {c: e["accepted"] for c, e in cases.items() if e["accepted"]},
            "adopted": {k: v["count"] for k, v in sorted(state.get("adopted", {}).items())},
            "calls": {"used": calls_used, "max_sends": run.config["budgets"]["max_sends"],
                      "reviews_used": reviews_used,
                      "max_review_calls": None},
            "gates": {g: v.get("decision") for g, v in sorted(state["gates"].items())},
            "gate_provenance": gate_provenance(root, state),
            "holds": {c: {k: h.get(k) for k in ("controller", "job", "status")} for c, h in sorted(holds.items())},
            "usage": usage_records.summarize(state, root), "input_modes": input_modes(run, state),
            "fallback": fallback_links(run, index=fallback_index), "cases": cases}


def gate_provenance(root: Path, state: dict) -> dict:
    """Show the actor, timestamp and evidence for each recorded gate decision."""
    out = {}
    for gate, entry in sorted((state.get("gates") or {}).items()):
        record = entry.get("record") or {}
        path = record.get("path")
        if not path:
            continue
        data = _read_optional(root / path) or {}
        out[gate] = {"actor": data.get("actor"), "at": data.get("at"),
                     "decision": data.get("decision"),
                     "evidence": data.get("evidence"), "source": entry.get("source")}
    return out


def fallback_index(run_roots) -> dict:
    """Read sibling fallback declarations once per parent for one report invocation."""
    index = {}
    for parent in sorted({Path(root).parent for root in run_roots}):
        children = index[parent] = {}
        for path in sorted(parent.glob("*/run.json")):
            other = _read_optional(path) or {}
            owner = ((other.get("fallback") or {}).get("parent") or {}).get("run")
            if owner:
                children.setdefault(owner, []).append((path.parent, other))
    return index


def fallback_links(run, *, index=None) -> dict:
    """Original-H3 fallback links: this run's parent, and the child runs made from it.

    Read from sealed `run.json` files only: the child's `fallback` record names its parent; a
    parent finds its children among the runs beside it. The parent's own records never change.
    """
    record = run.config.get("fallback") or {}
    parent = record.get("parent")
    links = {"parent": None, "children": []}
    if parent:
        links["parent"] = {"run": parent["run"], "cases": sorted(record.get("cases", {})),
                           "basis": {c: (v.get("exhaustion") or {}).get("kind")
                                     for c, v in sorted(record.get("cases", {}).items())}}
    index = fallback_index([run.root]) if index is None else index
    root = run.root
    for child_root, other in index[root.parent].get(run.config["id"], []):
        if child_root == root:
            continue
        theirs = other.get("fallback") or {}
        links["children"].append({"run": other["id"], "cases": sorted(theirs.get("cases", {}))})
    return links


def _fallback_html(links) -> str:
    out = ""
    if links["parent"]:
        p = links["parent"]
        basis = ", ".join(f"{c}: {k}" for c, k in p["basis"].items())
        out += (f"<p id='fallback-parent'>Base H3 fallback · Parent run <b>{_e(p['run'])}</b>"
                f" (cases {_e(', '.join(p['cases']))} · Limit reached for {_e(basis)})</p>")
    for child in links["children"]:
        out += (f"<p class='fallback-child'>Base H3 fallback run <b>{_e(child['run'])}</b>"
                f" (cases {_e(', '.join(child['cases']))})</p>")
    return out


USAGE_LABELS = {"input_tokens": "Input tokens", "cached_input_tokens": "Cached input tokens", "output_tokens": "Output tokens",
                "cost_usd": "CLI cost estimate (USD)", "gpu_seconds": "GPU seconds", "images": "Images"}


def _usage_cell(slot):
    if not slot:
        return "<td>-</td>"
    known = f"{slot['sum']:,}" if slot["known"] else "Unknown"
    return f"<td>{_e(known)}<br><small>Known {slot['known']} · Unknown {slot['unknown']}</small></td>"


def _usage_html(usage):
    """Cost and usage: known sums with their known / unknown call counts."""
    metrics = [m for m in usage_records.METRICS if m in usage["total"]["metrics"]]
    head = "".join(f"<th>{_e(USAGE_LABELS[m])}</th>" for m in metrics)

    def rows(groups):
        return "".join(f"<tr><td>{_e(name)}</td><td>{g['calls']}</td>"
                       + "".join(_usage_cell(g["metrics"].get(m)) for m in metrics) + "</tr>"
                       for name, g in groups.items())
    reasons = "".join(f"<li>{_e(k)} · {v} calls</li>" for k, v in usage["unknown_reasons"].items())
    return ("<h2 id='usage'>Cost and usage</h2>"
            f"<table><tr><th>Stage</th><th>Calls</th>{head}</tr>{rows(usage['by_phase'])}"
            f"{rows({'Total': usage['total']})}</table>"
            f"<details><summary>By case</summary><table><tr><th>case</th><th>Calls</th>{head}</tr>"
            f"{rows(usage['by_case'])}</table></details>"
            + (f"<p>Reasons for missing usage data</p><ul>{reasons}</ul>" if reasons else "")
            + "<p><small>Totals include only known values. Missing fields, fixture calls and unconfirmed calls count as unknown. "
              "Budgets count send intents in the ledger. The CLI reports estimated costs.</small></p>")


def _video(path: Path, page: Path, label: str):
    return (f"<figure><figcaption>{_e(label)}</figcaption><video src='{_href(path, page)}' controls muted "
            f"preload='metadata' width='384'></video></figure>")


def _case_html(case_id, entry, root: Path, page: Path):
    tags = ["<span class='tag'>pilot</span>"] if entry["pilot"] else []
    tags += [f"<span class='tag'>User accepted {_e(a)}</span>" for a in entry["accepted"]]
    tags += [f"<span class='tag'>Adopted {_e(a)}</span>" for a in entry["adopted"]]
    head = (f"<h3 id='case-{_e(case_id)}'>{_e(case_id)} · <span class='{_e(entry['label'])}'>{_e(entry['text'])}</span> "
            f"{''.join(tags)}</h3>")
    if entry["detail"]:
        head += "<p class='BLOCKED'>See the local run records for technical details.</p>"
    media = ""
    if entry["proxy"] or entry["shown"]:
        media = "<div class='sync'><button class='play'>Restart together</button><br>"
        if entry["proxy"]:
            media += _video(root / entry["proxy"]["path"], page, "proxy")
        if entry["shown"]:
            media += _video(root / entry["shown"]["output"]["path"], page,
                            f"Generated video {entry['shown']['id']} ({entry['shown'].get('strategy', '')})")
        media += "</div>"
    review = ""
    rv = entry["review"]
    if rv:
        verdict = rv["verdict"] or f"No verdict ({_status_text(rv['status'])})"
        review = (f"<p>Review <code>{_e(rv['token'][:12])}</code> · Verdict <b class='{_e(rv['verdict'] or 'BLOCKED')}'>"
                  f"{_e(verdict)}</b> · Reviewer {_e(rv['reviewer'] or '-')}</p>")
        if rv["checks"]:
            review += ("<table><tr><th>Check</th><th>Verdict</th></tr>" +
                       "".join(f"<tr><td>{_e(k)}</td><td class='{_e(v)}'>{_e(v)}</td></tr>"
                               for k, v in sorted(rv["checks"].items())) + "</table>")
        if rv["observations"]:
            review += f"<div class='obs'><b>Observations · </b>{_e(rv['observations'])}</div>"
        defects = rv.get("defects") or []
        if defects:
            review += ("<table><tr><th>Structure</th><th>Frame</th><th>Type</th><th>Check</th><th>Reason</th></tr>" +
                       "".join(
                           "<tr><td>" + _e((f"[{d['structure_id']}] " if d.get("structure_id") else "")
                                           + str(d.get("structure", ""))) + "</td>"
                           f"<td>{_e(d.get('video_frame'))}"
                           + (f" (proxy {_e(d.get('proxy_frame'))})" if d.get("proxy_frame") is not None else "")
                           + f"</td><td>{_e(d.get('error_type'))}</td><td>{_e(d.get('check'))}</td>"
                           f"<td>{_e(d.get('reason'))}</td></tr>"
                           for d in defects) + "</table>")
        if rv["coverage"]:
            review += f"<div class='obs'><b>Coverage · </b>{_e(rv['coverage'])}</div>"
        if rv["supplemental_frames"]:
            review += f"<p>Additional frames outside the required sample · {_e(rv['supplemental_frames'])}</p>"
        if rv["frames"]:
            review += "<details><summary>Required sample frames</summary>"
            for pair in rv["frames"]:
                review += f"<figure><figcaption>frame {pair['frame']}</figcaption>"
                if pair.get("pair"):
                    # Paired images show the generated frame on the left and proxy on the right.
                    review += (f"<img class='frame' src='{_href(pair['pair'], page)}' "
                               f"alt='generated | proxy {pair['frame']}'>")
                for kind in ("video", "proxy"):
                    if pair.get(kind):
                        review += f"<img class='frame' src='{_href(pair[kind], page)}' alt='{kind} {pair['frame']}'>"
                review += "</figure>"
            review += "</details>"
    history = ""
    if entry["attempts"]:
        history = ("<details><summary>All attempts</summary><table><tr><th>attempt</th><th>strategy</th><th>Status</th>"
                   "<th>review</th></tr>" +
                   "".join(f"<tr><td>{_e(a['id'])}</td><td>{_e(a.get('strategy', ''))}</td>"
                           f"<td class='{_e(a['status'])}'>{_e(_status_text(a['status']))}</td>"
                           f"<td>{_e((a.get('review') or '-')[:12])}</td></tr>" for a in entry["attempts"]) +
                   "</table></details>")
    inputs = ""
    if entry["input_reviews"]:
        inputs = "<p>Input review · " + ", ".join(f"{_e(i.get('verdict') or i['status'])}"
                                                for i in entry["input_reviews"]) + "</p>"
    return f"<div class='case'>{head}{media}{review}{inputs}{history}</div>"


def _strip(summary):
    """The embedded data: plain values only (no paths of evidence files)."""
    cases = {c: {k: e[k] for k in ("status", "label", "text", "group", "accepted", "adopted", "pilot")}
             | {"verdict": e["review"]["verdict"] if e["review"] else None,
                "checks": e["review"]["checks"] if e["review"] else {},
                "attempts": len(e["attempts"])}
             for c, e in summary["cases"].items()}
    return {**{k: v for k, v in summary.items() if k != "cases"}, "cases": cases}


def run_report(run, out: Path | None = None, *, fallback_index=None):
    summary = run_summary(run, fallback_index=fallback_index)
    return _write_run_report(run, summary, out)


def _write_run_report(run, summary, out=None):
    root = run.root
    out = Path(out or root / "report.html")
    snap = summary["snapshot"]
    waiting = "".join(
        f"<li>{label} · <b>{len(summary['waiting'][key])}</b> "
        + " ".join(f"<a href='#case-{_e(c)}'>{_e(c)}</a>" for c in summary["waiting"][key]) + "</li>"
        for key, label in GROUPS)
    label_rows = "".join(f"<tr><td class='{_e(code)}'>{_e(code)}</td><td>{summary['labels'].get(code, 0)}</td>"
                         f"<td>{_e(text)}</td></tr>" for code, text in LEGEND if code != "ACCEPTED")
    extra = sorted(set(summary["labels"]) - {c for c, _ in LEGEND})
    label_rows += "".join(f"<tr><td>{_e(c)}</td><td>{summary['labels'][c]}</td><td></td></tr>" for c in extra)
    label_rows += (f"<tr><td>ACCEPTED</td><td>{len(summary['accepted'])}</td><td>{_e(LEGEND[-1][1])}</td></tr>")
    gates = _gate_provenance_html(summary["gates"], summary.get("gate_provenance") or {})
    exports = "".join(f"<li>{_e(k)}: {v} cases</li>" for k, v in summary["adopted"].items())
    status_cells = "".join(f"<tr><td>{_e(k)}</td><td>{v}</td></tr>" for k, v in sorted(summary["counts"].items()))
    calls = summary["calls"]
    page = (HEAD % {"title": _e(f"Run {summary['run']}")}
            + f"<h1>Run {_e(summary['run'])} · {_e(summary['scene'])}</h1>"
            + f"<p>Data snapshot · <b>{_e(snap['state_updated_at'])}</b> (UTC) = {_e(snap['local'])} "
              f"{_e(snap['timezone'])} · state revision {_e(snap['state_revision'])} · Page generated "
              f"{_e(snap['report_generated_at'])} (page and snapshot times may differ)</p>"
            + f"<p>profile <code>{_e(run.config['profile'])}</code> · input policy "
              f"<code>{_e(run.config['input_policy'])}</code> · renderer <code>{_e(run.config['renderer']['name'])}</code>"
              f" · mode {_e(summary['mode'])} · Generation calls {calls['used']}/{calls['max_sends']} · Review calls "
              f"{calls['reviews_used']} (limits apply per stage)</p>"
            + _fallback_html(summary["fallback"])
            + f"<h2>Pending work</h2><ul id='waiting'>{waiting}</ul>"
              "<p><small>The queue excludes PASS, final REWORK, closed failures and removed cases. "
              "User acceptance leaves the queue unchanged.</small></p>"
            + f"<h2>Status labels</h2><table><tr><th>Label</th><th>Count</th><th>Meaning</th></tr>{label_rows}</table>"
            + f"<details><summary>Raw status counts (state.json)</summary><table>{status_cells}</table></details>"
            + f"<h2>Approval gates</h2><ul>{gates or '<li>None</li>'}</ul><h2>Adopted exports</h2><ul>{exports or '<li>None</li>'}</ul>"
            + _usage_html(summary["usage"])
            + _input_modes_html(summary["input_modes"])
            + "<p><small>This read-only report preserves the recorded verdicts and adoption decisions.</small></p>"
            + "<h2>Cases</h2>" + "".join(_case_html(c, e, root, out) for c, e in summary["cases"].items())
            + SYNC + _data_block(_strip(summary)))
    write_text(out, page + "</body></html>")
    return {"report": str(out), "cases": len(summary["cases"]), "counts": summary["counts"],
            "labels": summary["labels"], "waiting": summary["waiting"], "snapshot": snap}


# ---------------------------------------------------------------- round

ROUND_STAGES = {
    "WORLD": "Scene construction and review", "DESIGN": "Pilot and test proxies",
    "PREVIEW": "Proxy review", "PILOT": "Video pilot", "BULK": "Video production",
    "EXPORT": "Exporting accepted pairs", "DATASET": "Dataset assembly",
    "TRAIN": "Training", "EVALUATE": "Checkpoint evaluation", "SELECT": "Checkpoint selection",
    "FEEDBACK": "Evaluation feedback", "DONE": "Round complete",
}


def _kind_rates(run):
    """PASS counts per case kind (from each case.json), over the cases still in scope."""
    state = run.store.snapshot()
    table = {}
    for case_id, row in sorted(state["cases"].items()):
        kind = (_read_optional(run.root / "cases" / case_id / "case.json") or {}).get("kind") or "unknown"
        entry = table.setdefault(kind, {"cases": 0, "dropped": 0, "pass": 0, "rework_final": 0, "failed": 0,
                                        "other": 0})
        entry["cases"] += 1
        if row["status"] == "DROPPED":
            entry["dropped"] += 1
        elif row["status"] == "PASS":
            entry["pass"] += 1
        elif _display_status(row) == "REWORK_FINAL":
            entry["rework_final"] += 1
        elif _display_status(row) == "FAILED_CLOSED":
            entry["failed"] += 1
        else:
            entry["other"] += 1
    for entry in table.values():
        scope = entry["cases"] - entry["dropped"]
        entry["pass_rate"] = round(entry["pass"] / scope, 4) if scope else None
    return table


def round_summary(r, *, render_runs=False) -> dict:
    state = r.state()
    plan = _read_optional(r.root / "plan.json") or {}
    runs = {}
    sources = {split: r.run(split) for split in sorted(state.get("runs", {}))}
    index = fallback_index(run.root for run in sources.values())
    for split, run in sources.items():
        run_id = state["runs"][split]
        summary = run_summary(run, fallback_index=index)
        if render_runs:
            _write_run_report(run, summary)
        runs[split] = {"id": run_id, "counts": summary["counts"], "labels": summary["labels"],
                       "waiting": summary["waiting"], "snapshot": summary["snapshot"]["state_updated_at"],
                       "kinds": _kind_rates(run), "report": str(run.root / "report.html"),
                       "usage": summary["usage"]}
    if "train" in runs and r.config.get("delivery"):
        runs["train"]["delivery"] = r.delivery()
    ranking = _read_optional(r.root / "evaluation" / "ranking.json")
    select = state["gates"].get("select", {})
    selected = None
    if select.get("record"):
        selected = (_read_optional(r.root / select["record"]["path"]) or {}).get("selection")
    feedback = _read_optional(r.root / "feedback.json")
    evaluation = None
    if ranking:
        evaluation = {"best": ranking["best"], "rule": ranking["rule"], "ranking": ranking["ranking"],
                      "incomplete": ranking.get("incomplete", []), "selected": selected,
                      "schema": ranking.get("schema"),
                      "epochs": [{k: e[k] for k in ("epoch", "cases", "score", "p10", "scored", "complete",
                                                    "dimensions", "critical_defects", "status_counts")
                                  if k in e}
                                 for e in ranking["epochs"]]}
    design = plan.get("design") if isinstance(plan.get("design"), dict) else {}
    return {"round": r.config["id"], "scene": state.get("scene") or (r.config.get("world") or {}).get("scene_id"),
            "stage": state["stage"],
            "waiting_on": state.get("waiting"), "blocked": state.get("blocked"),
            "snapshot": {**_snapshot_times(state["updated_at"]), "state_revision": state.get("revision")},
            "gates": {k: v.get("decision") for k, v in sorted(state["gates"].items())},
            # The same provenance the run page shows, read from the round's own gate records.
            "gate_provenance": gate_provenance(r.root, state),
            "composition": plan.get("composition", {}), "augmentation": design.get("augmentation"),
            "runs": runs, "evaluation": evaluation,
            "weakness": {k: feedback[k] for k in ("weakness", "evaluation_weakness", "production_weakness")}
            if feedback else None,
            "outputs": state.get("outputs", {})}


def _pct(rate):
    return "-" if rate is None else f"{rate:.2f}"


def _rates(rates):
    return ", ".join(f"{_e(k)} {v:.2f}" for k, v in sorted(rates.items())) or "-"


def _evaluation_table(epochs):
    """Keep missing scores distinct from zero and from production review outcomes."""
    def cell(value):
        return "—" if value is None else _e(value)

    rows = []
    for epoch in epochs:
        dimensions = ", ".join(f"{_e(name)} {cell(value.get('score'))}"
                               for name, value in sorted((epoch.get("dimensions") or {}).items()))
        complete = {True: "Yes", False: "No"}.get(epoch.get("complete"), "—")
        values = (cell(epoch.get("epoch")), cell(epoch.get("score")), cell(epoch.get("p10")),
                  f"{cell(epoch.get('scored'))}/{cell(epoch.get('cases'))}", complete, dimensions or "—")
        rows.append("<tr>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>")
    return ("<table><thead><tr><th>Epoch</th><th>Score</th><th>P10</th><th>Scored</th>"
            "<th>Complete</th><th>Scores by dimension</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def _round_usage_html(runs: dict):
    """Combine usage across splits while preserving separate known and unknown counts."""
    if not runs:
        return ""
    metrics = [m for m in usage_records.METRICS
               if any(m in r["usage"]["total"]["metrics"] for r in runs.values())]
    if not metrics:
        return ""
    merged = {"calls": 0, "metrics": {}}
    for entry in runs.values():
        total = entry["usage"]["total"]
        merged["calls"] += total["calls"]
        for metric, slot in total["metrics"].items():
            into = merged["metrics"].setdefault(metric, {"sum": 0, "known": 0, "unknown": 0})
            into["sum"] += slot["sum"]
            into["known"] += slot["known"]
            into["unknown"] += slot["unknown"]
    head = "".join(f"<th>{_e(USAGE_LABELS[m])}</th>" for m in metrics)
    body = "".join(f"<tr><td>{_e(split)}</td><td>{_e(v['usage']['total']['calls'])}</td>"
                   + "".join(_usage_cell(v["usage"]["total"]["metrics"].get(m)) for m in metrics) + "</tr>"
                   for split, v in sorted(runs.items()))
    return ("<h2 id='usage'>Cost and usage</h2>"
            f"<table><tr><th>split</th><th>Calls</th>{head}</tr>{body}"
            f"<tr><td>Total</td><td>{merged['calls']}</td>"
            + "".join(_usage_cell(merged["metrics"].get(m)) for m in metrics) + "</tr></table>"
            "<p><small>Totals include known values across splits. "
            "Each split lists missing usage separately. "
            "See the individual run reports for details.</small></p>")


def _waiting_label(message):
    """Use fixed labels for common pauses. Raw errors and paths stay in round status."""
    if not message:
        return None
    if "resources.video_gpus" in message:
        return "Waiting for video GPUs (resources.video_gpus)"
    if "aw world configure-npcs" in message:
        return "Waiting for a subject motion choice"
    if message.startswith("user visual confirmation"):
        return "Waiting for scene approval"
    if message.startswith(("GPU authorization", "Ask the user separately which GPUs")):
        return "Waiting for GPU authorization"
    return "Waiting for input"


def round_report(r):
    """One page per round: composition, PASS rate per kind, evaluation weaknesses, data plan."""
    summary = round_summary(r, render_runs=True)
    out = r.root / "report.html"
    snap = summary["snapshot"]
    comp = ""
    for split, value in summary["composition"].items():
        kinds = sorted(set(value.get("requested", {})) | set(value.get("allocated", {})))
        comp += (f"<h3>{_e(split)}</h3><table><tr><th>kind</th><th>requested</th><th>allocated</th>"
                 "<th>unavailable</th></tr>" +
                 "".join(f"<tr><td>{_e(k)}</td><td>{value.get('requested', {}).get(k, 0)}</td>"
                         f"<td>{value.get('allocated', {}).get(k, 0)}</td>"
                         f"<td class='{'REWORK' if value.get('unavailable', {}).get(k) else ''}'>"
                         f"{value.get('unavailable', {}).get(k, 0)}</td></tr>" for k in kinds) + "</table>")
        if value.get("unavailable"):
            comp += (f"<p class='REWORK'>Unavailable categories for this scene · {_e(json.dumps(value['unavailable'], ensure_ascii=False))}"
                     " (unfilled slots)</p>")
    if summary["augmentation"]:
        aug = summary["augmentation"]
        comp += ("<h3>Additional cases targeting weaknesses from the previous round</h3><table><tr><th>lever</th><th>cases</th><th>rate</th>"
                 "<th>checks</th></tr>" +
                 "".join(f"<tr><td>{_e(k)}</td><td>{v.get('cases')}</td><td>{_e(v.get('rate'))}</td>"
                         f"<td>{_e(', '.join(v.get('checks', [])))}</td></tr>" for k, v in aug.get("levers", {}).items())
                 + "</table>")
    runs = ""
    for split, value in summary["runs"].items():
        if delivery := value.get("delivery"):
            runs += (f"<p>Accepted pairs <strong>{delivery['accepted']} / {delivery['target']}</strong>"
                     f" · Missing {delivery['missing']} · Supplement batches {delivery['batches']}"
                     f" · Remaining sends {delivery['remaining_sends']}</p>")
        waiting = " · ".join(f"{label} {len(value['waiting'][key])}" for key, label in GROUPS)
        runs += (f"<h3>{_e(split)} · <a href='{_href(Path(value['report']), out)}'>{_e(value['id'])}</a></h3>"
                 f"<p>Snapshot {_e(value['snapshot'])} · Pending work · {_e(waiting)} · Labels "
                 f"{_e(json.dumps(value['labels'], ensure_ascii=False, sort_keys=True))}</p>"
                 "<table><tr><th>kind</th><th>cases</th><th>dropped</th><th>PASS</th><th>REWORK (final)</th>"
                 "<th>FAILED (closed)</th><th>Open</th><th>Pass rate</th></tr>" +
                 "".join(f"<tr><td>{_e(k)}</td><td>{v['cases']}</td><td>{v['dropped']}</td><td>{v['pass']}</td>"
                         f"<td>{v.get('rework_final', v.get('rework_capped', 0))}</td><td>{v.get('failed', 0)}</td>"
                         f"<td>{v['other']}</td>"
                         f"<td>{_pct(v['pass_rate'])}</td></tr>"
                         for k, v in sorted(value["kinds"].items())) + "</table>")
    evaluation = "<p>Awaiting evaluation results (evaluation/ranking.json)</p>"
    ev = summary["evaluation"]
    if ev:
        evaluation = (_evaluation_table(ev["epochs"]) +
                      f"<p>Best epoch {_e(ev['best'] if ev['best'] is not None else 'unknown')} ({_e(ev['rule'])}) · User selection · "
                      f"{_e(ev['selected'] if ev['selected'] is not None else 'pending')}</p>")
    weakness = "<p>No feedback yet (feedback.json)</p>"
    if summary["weakness"]:
        w = summary["weakness"]
        weakness = "<ul>" + "".join(f"<li>{_e(name)} ({_e(w[key].get('source', ''))}) · {_rates(w[key]['rates'])}</li>"
                                    for key, name in (("weakness", "Overall weaknesses"), ("evaluation_weakness", "Evaluation weaknesses"),
                                                      ("production_weakness", "Production weaknesses"))) + "</ul>"
    # The CLI keeps full paths and messages. The report only needs output names and pause labels.
    embedded = {**summary, "waiting_on": _waiting_label(summary["waiting_on"]),
                "blocked": "Blocked" if summary["blocked"] else None,
                "runs": {k: {field: v for field, v in run.items() if field != "report"}
                         for k, run in summary["runs"].items()},
                "outputs": {k: Path(v).name for k, v in summary["outputs"].items() if isinstance(v, str)}}
    next_id = embedded["outputs"].get("continuation")
    plans = f"<p>Continuation · {_e(next_id)}</p>" if next_id else "<p>No continuation yet.</p>"
    gates = _gate_provenance_html(summary["gates"], summary.get("gate_provenance") or {})
    stage = ROUND_STAGES.get(summary["stage"], summary["stage"])
    pause = embedded["blocked"] or embedded["waiting_on"]
    notice = (f" · {_e(pause)}. See <code>aw round status {_e(summary['round'])}</code> for details."
              if pause else "")
    page = (HEAD % {"title": _e(f"Round {summary['round']}")}
            + f"<h1>Round {_e(summary['round'])} · {_e(summary['scene'])}</h1>"
            + f"<p>Data snapshot · <b>{_e(snap['state_updated_at'])}</b> (UTC) = {_e(snap['local'])} {_e(snap['timezone'])}"
              f" · Page generated {_e(snap['report_generated_at'])}</p>"
            + f"<p>Stage <b>{_e(stage)}</b>{notice}</p>"
            + f"<h2>Approval gates</h2><ul>{gates or '<li>None</li>'}</ul>"
            + f"<h2>Composition</h2>{comp or '<p>Awaiting the shot plan</p>'}"
            + f"<h2>Pass rates by category</h2>{runs or '<p>No runs yet</p>'}"
            + f"<h2>Model evaluation</h2>{evaluation}<h2>Evaluation weaknesses</h2>{weakness}<h2>Augmentation plan</h2>{plans}"
            + _round_usage_html(summary["runs"])
            + "<p><small>This read-only report preserves verdicts, adoption decisions and augmentation plans.</small></p>"
            + _data_block(embedded))
    write_text(out, page + "</body></html>")
    return {"report": str(out), "stage": summary["stage"], "runs": {s: v["report"] for s, v in summary["runs"].items()}}


def publish_round(r, *, automatic=False, experiment=None):
    """Publish a first round's available results without advancing the workflow."""
    from . import hub, testsets, training_report, video_collection

    root = hub.automatic_root(r.root)
    if automatic and root is None:
        return
    report = round_report(r)
    state = r.state()
    world = r.config.get("world") or {}
    scene = state.get("scene") or world.get("scene_id")
    if root is None or not scene:
        return report

    name = r.config["id"]
    image = Path(world.get("image") or "")
    if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".avif"} or not image.is_file():
        image = None
    report["published"] = str(hub.register(
        scene, "production", name, report["report"], root=root, round_id=name,
        reference=image,
        round_number=1, title=f"Round 1 · Production · {name}", status=ROUND_STAGES.get(report["stage"], report["stage"])))
    entries = read(root / "catalog.json")["scenes"][scene]["entries"]

    def up_to_date(stage, key, source):
        # Video and test pages verify every clip. Reuse them across training pauses.
        row = entries.get(f"{stage}/{key}")
        if not automatic or not row:
            return False
        page = root / row["page"]
        return page.is_file() and page.stat().st_mtime_ns >= source.stat().st_mtime_ns

    if "train" in report["runs"] and report["stage"] not in ("WORLD", "DESIGN", "PREVIEW"):
        run = r.run("train")
        cases = run.store.snapshot()["cases"]
        for stage, pilot in (("video-trial", True), ("video-batch", False)):
            if up_to_date(stage, name, run.root / "state.json"):
                continue
            items = [{"id": cid, "run": str(run.root.resolve()), "case_id": cid}
                     for cid, row in cases.items() if bool(row.get("pilot")) == pilot]
            if not items:
                continue
            manifest = root / "collections" / scene / f"{stage}-{name}.json"
            write(manifest, {"schema": video_collection.SCHEMA, "scene_id": scene, "id": name,
                             "stage": stage, "cases": items})
            try:
                video_collection.publish(manifest, root=root, round_id=None if pilot else name, round_number=1)
            except (OSError, ValueError) as error:
                report.setdefault("warnings", []).append(f"{stage}: {error}")

    outputs = state.get("outputs", {})
    if outputs.get("testset"):
        path = Path(outputs["testset"])
        try:
            if path.is_file() and not up_to_date("proxy-test", read(path)["id"], path):
                testsets.publish(path, destination=root, round_number=1)
        except (OSError, ValueError) as error:
            report.setdefault("warnings", []).append(f"Test set: {error}")

    experiment = experiment or outputs.get("experiment")
    if experiment and (Path(experiment) / "experiment.json").is_file():
        folder = Path(experiment)
        page = folder / "report/index.html"
        progress = page.with_name("progress.json")
        ranking = folder / "evaluation/ranking.json"
        try:
            if not page.is_file() or not progress.is_file() or (
                    ranking.is_file() and ranking.stat().st_mtime_ns > progress.stat().st_mtime_ns):
                training_report.publish(folder, scene_id=scene)
            else:
                training_report.register_in_hub(page, page.parent, scene, name, root=folder)
        except (OSError, ValueError) as error:
            report.setdefault("warnings", []).append(f"Training: {error}")
    return report
