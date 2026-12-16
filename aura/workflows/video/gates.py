"""Bind approval decisions to the exact versions presented at a run or round gate.

Present changed versions again before recording a decision.
"""
from __future__ import annotations

import html
import os
from pathlib import Path

from ...core import artifact, digest, now, read, require, seal, sealed, verify, write

GATES = ("preview", "proxy", "pilot", "select")
DECISIONS = ("APPROVE", "REJECT")
SCOPE = {"preview": "proxies and pilot", "proxy": "pilot", "pilot": "bulk", "select": "model selection"}


def _media(path, kind):
    path = html.escape(path)
    if kind == "image":
        return f'<img src="{path}" width="384">'
    return f'<video src="{path}" controls muted loop width="384"></video>'


def page(title, rows, *, extra=""):
    cells = []
    for r in rows:
        media = "".join(_media(m["href"], m["kind"]) for m in r.get("media", []))
        cells.append(f"<figure><figcaption>{html.escape(r['label'])}</figcaption>{media}</figure>")
    return (f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>"
            "<style>body{font-family:system-ui,'Noto Sans CJK SC',sans-serif;margin:24px}"
            "figure{display:inline-block;margin:8px;vertical-align:top}figcaption{font-size:13px}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 8px;font-size:13px}</style>"
            f"<h1>{html.escape(title)}</h1>{extra}" + "".join(cells))


def record_presentation(target, gate, rows, *, title, extra=""):
    """Write page + sealed record under `<target.root>/gates/<gate>/` and point the state at it.

    Media paths are relative to `target.root` or absolute; the page links them relatively.
    """
    require(gate in GATES, f"Unknown gate {gate}")
    folder = target.root / "gates" / gate
    folder.mkdir(parents=True, exist_ok=True)
    version = digest(rows)[:16]

    def href(path):
        absolute = Path(path) if Path(path).is_absolute() else target.root / path
        return os.path.relpath(absolute, folder)
    shown = [{**r, "media": [{**m, "href": href(m["path"])} for m in r.get("media", [])]} for r in rows]
    path = folder / f"presentation-{version}.json"
    with target.store.transaction() as state:
        current = state["gates"].setdefault(gate, {})
        if gate == "select" and current.get("presentation"):
            record = sealed(read(verify(current["presentation"], target.root)))
            require(record["rows"] == rows, "Presented ranking changed")
            return record
        path.with_suffix(".html").write_text(page(f"{title} · version {version}", shown, extra=extra))
        record = seal({"gate": gate, "version": version, "rows": rows, "at": now(),
                       "page": f"gates/{gate}/presentation-{version}.html"})
        write(path, record)
        current["presentation"] = artifact(path, target.root)
    return record


def record_decision(target, gate, current_rows, *, decision, actor, evidence, selection=None):
    require(decision in DECISIONS, "Invalid gate decision")
    require(evidence and actor, "A gate decision needs the actual answer text and actor")
    with target.store.transaction() as state:
        current = state["gates"].get(gate, {})
        presentation = current.get("presentation")
        require(presentation, f"Present the {gate} gate first")
        require(gate != "select" or not current.get("record"), "Selection already recorded")
        shown = sealed(read(verify(presentation, target.root)))
        require(shown["rows"] == current_rows, "Presented versions changed; present again")
        body = {"gate": gate, "decision": decision, "actor": actor, "evidence": evidence,
                "presentation": presentation, "at": now(), "scope": SCOPE[gate]}
        if selection is not None:
            body["selection"] = selection
        record = seal(body)
        path = target.root / "gates" / gate / f"decision-{shown['version']}.json"
        write(path, record)
        current.update(decision=decision, record=artifact(path, target.root))
        target.store.event(state, "GATE", gate=gate, decision=decision)
    return record


def _rows(run, gate, state):
    rows = []
    for case_id, row in sorted(state["cases"].items()):
        if gate == "pilot" and (not row["pilot"] or row["status"] == "DROPPED"):
            continue
        if gate == "preview" and case_id not in run.config.get("preview_cases", []):
            continue
        item = {"case_id": case_id, "label": f"{case_id} · {row['status']}", "status": row["status"],
                "proxy": row.get("bindings", {}).get("proxy"), "sheet": row.get("bindings", {}).get("proxy_sheet")}
        media = [{"kind": "video", "path": item["proxy"]["path"]}] if item["proxy"] else []
        if gate == "pilot":
            done = [a for a in row["attempts"] if a.get("output")]
            item["video"] = done[-1]["output"] if done else None
            item["verdict"] = done[-1]["status"] if done else None
            item["label"] = f"{case_id} · {item['verdict'] or row['status']}"
            media = ([{"kind": "video", "path": item["video"]["path"]}] if item["video"] else []) + media
        item["media"] = media
        rows.append(item)
    return rows


def present(run, gate):
    require(gate in ("preview", "proxy", "pilot"), f"Runs have no {gate} gate")
    state = run.store.snapshot()
    rows = _rows(run, gate, state)
    if gate in ("proxy", "preview"):
        require(rows and all(r["status"] in ("PROXY_READY", "PROXY_REWORK") for r in rows),
                f"Render every {gate} proxy before presenting the {gate} gate")
    else:
        require(run.released("proxy"), "Pilot gate requires the proxy release")
        require(all(r["video"] for r in rows), "Every pilot case needs a completed video")
    return record_presentation(run, gate, rows, title=f"{gate} gate · {run.config['id']}")


def decide(run, gate, *, decision, actor, evidence):
    state = run.store.snapshot()
    return record_decision(run, gate, _rows(run, gate, state), decision=decision, actor=actor,
                           evidence=evidence)
