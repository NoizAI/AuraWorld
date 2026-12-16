"""A read-only, per-attempt production trace. Never grants gates or rewrites outcomes."""
from pathlib import Path
import json
import os
import re
from urllib.parse import quote

from ..core import now, read, write_text


_PRIVATE = re.compile(
    r"(?i)https?://|(?<!\w)(?:[a-z]:[\\/]|~/|/)[\w.-]+[\\/]|"
    r"(?<![a-z0-9])(?:authorization|bearer|api[_-]?key|access[_-]?token|password|session[_-]?id)\b|"
    r"\b(?:secret|token)\s*[:=]|\bsk-[\w-]{12,}"
)


def _text(value):
    """Keep copied system paths or credential strings out of otherwise public prose."""
    return value if isinstance(value, str) and not _PRIVATE.search(value) else ""


def _fields(record, *keys):
    """Only embed selected scalar fields. Detailed records stay behind local links."""
    return {key: value for key, value in record.items()
            if key in keys and (isinstance(value, (int, float)) or _text(value))}


def _receipt(record):
    summary = _fields(record, "status", "role", "transport", "provider", "requested_model", "actual_model",
                      "model", "model_attested", "real_model", "elapsed_seconds", "gpu_seconds", "total_cost_usd")
    for group in ("usage", "billing"):
        values = record.get(group)
        if isinstance(values, dict):
            summary[group] = {k: values[k] for k in ("input_tokens", "cached_input_tokens", "output_tokens",
                              "total_tokens", "output_images", "cost_usd") if type(values.get(k)) in (int, float)}
    if isinstance(record.get("output_size"), list):
        summary["output_size"] = [n for n in record["output_size"] if type(n) is int]
    return summary


def _verdict(record):
    result = _fields(record, "verdict", "observations", "coverage", "repair_instruction")
    result["checks"] = {k: v for k, v in record.get("checks", {}).items() if v in ("PASS", "REWORK")}
    result["defects"] = []
    for defect in record.get("defects") or []:
        row = _fields(defect, "video_frame", "proxy_frame", "error_type", "structure", "reason")
        if defect.get("region"):
            row["region"] = _fields(defect["region"], "x0", "y0", "x1", "y1")
        result["defects"].append(row)
    return result


def collect(session):
    cfg = session.config
    data_root = Path(cfg.get("data_root", session.root.parent)).resolve()

    def optional(path):
        return read(path) if path.is_file() else {}

    def url(path):
        if not path or not path.is_file():
            return None
        target = path.resolve()
        return quote(os.path.relpath(target, session.root), safe="/") if target.is_relative_to(data_root) else None

    def path(root, value):
        value = value.get("path") if isinstance(value, dict) else value
        return root / value if value else None

    def files(folder, names):
        return {name: link for name in names if (link := url(folder / name))}

    def agent(folder):
        return {"receipt": _receipt(optional(folder / "receipt.json")),
                "links": files(folder, ["invocation.json", "receipt.json", "output.json",
                    "send-intent.json", "settlement.json", "events.jsonl", "stderr.log"])}

    def reviews(root, state, cid, aid, crop=None):
        output = []
        for token, entry in state.get("reviews", {}).items():
            if entry.get("case_id") != cid or entry.get("attempt") != aid:
                continue
            if entry.get("crop") != crop:
                continue
            folder = root / "reviews" / token
            assignment = optional(folder / "assignment.json")
            outcome = optional(folder / "outcome.json")
            result = optional(folder / "result.json")
            delivered = optional(folder / "workspace/work/delivered.json")
            # Only a submitted result is a quality verdict. Failed drafts stay in their records.
            submitted = outcome.get("status", entry.get("status")) == "SUBMITTED"
            output.append({"token": token, "stage": assignment.get("stage"),
                "status": outcome.get("status", entry.get("status")), "result": _verdict(result) if submitted else {},
                "at": outcome.get("at"), "frame_count": len(assignment.get("frames", [])),
                "agent": agent(folder / "agent"),
                "evidence": [{"label": f"{b.get('role', 'evidence')} · {Path(b['path']).name}", "url": url(path(root, b))}
                             for b in assignment.get("evidence", [])],
                "supplemental": [{"label": "GT detail" if b.get("role") == "gt" else
                                  f"VIDEO f{b['video_frame']} / PROXY f{b['proxy_frame']}",
                                  "url": url(path(folder / "workspace", b["image"]))}
                                 for b in delivered.get("images", [])],
                "links": files(folder, ["assignment.json", "result.json", "outcome.json", "budget.json", "delivery.json"])})
        return output

    def attempt(root, state, cid, item, proxy):
        folder = root / "calls" / item["call_id"]
        request = optional(folder / "request.json")
        refs = request.get("images", [])
        if not refs:
            refs = [i.get("path") for i in request.get("inputs", [])]
        refs = [r for r in refs if r]
        receipt = optional(folder / "provider-receipt.json")
        repair = root / "repairs" / f"{cid}-{item['id']}"
        plan = optional(repair / "plan.json")
        input_ = optional(repair / "input.json")
        sending = state.get("calls", {}).get(item["call_id"], {}).get("status")
        cropped = []
        for c in item.get("crops", []):
            crop_path = path(root, c.get("record"))
            record = optional(crop_path) if crop_path else {}
            cropped.append({"id": c["id"], "status": c["status"], "record": url(crop_path),
                "image": url(path(root, record.get("image"))),
                "region": _text(record.get("region")), "reviews": reviews(root, state, cid, item["id"], crop=c["id"])})
        return {"id": item["id"], "stage": item.get("stage", "VIDEO"), "round": item.get("round"),
                "status": item["status"], "call_id": item["call_id"], "prompt": _text(request.get("prompt")),
                "phase": "RUNNING" if sending in ("INTENT", "RUNNING") else item["status"],
                "quality_round": request.get("round"),
                "strategy": request.get("strategy"),
                "reference_fallback": _fields(request.get("reference_fallback") or {}, "input_mode", "renderer_lora",
                                              "with_gt", "reason") or None,
                "seed": request.get("seed"), "frames": request.get("frames"), "fps": request.get("fps"),
                "size": request.get("size"),
                "appended": [_fields(a, "kind", "chars", "sha256") for a in request.get("appended", [])],
                "references": [{"label": f"Picture {i+1}" + (" · " + request["input_roles"][i]
                                  if i < len(request.get("input_roles", [])) else ""),
                                "url": url(path(root, r))} for i, r in enumerate(refs)],
                "proxy": proxy, "input_proxy": url(path(root, request.get("proxy"))),
                "raw_video": url(path(root, receipt.get("long_video") or receipt.get("video"))),
                "output": url(path(root, item.get("output"))), "receipt": _receipt(receipt),
                "error": bool(item.get("error") or receipt.get("error")),
                "reviews": reviews(root, state, cid, item["id"]),
                "links": files(folder, ["request.json", "prompt.txt", "provider-receipt.json", "conditioning-trace.json",
                    "send-intent.json", "settlement.json", "selection.json", "target.render.json", "retime.json"]),
                "repair": {"plan": _fields(plan, "strategy", "feedback"),
                    "prompt": _text(input_.get("prompt")), "agent": agent(repair),
                    "images": [{"label": Path(b["path"]).name, "url": url(path(root, b))}
                               for b in input_.get("images", [])],
                    "links": files(repair, ["input.json", "plan.json", "reference-sources.json"])},
                "crops": cropped}

    state = session.store.snapshot()
    cases = []
    for member in state.get("runs", {}).values():
        root, cid = Path(member["path"]), member["case_id"]
        config, run_state = read(root / "run.json"), read(root / "state.json")
        row = run_state["cases"][cid]
        case = read(root / "cases" / cid / "case.json")
        proxy = url(path(root, row.get("bindings", {}).get("proxy")))
        calls = [{"id": call_id, "book": book, **{k: call.get(k) for k in
                   ("stage", "status", "intent_at", "settled_at")}}
                 for book in ("calls", "agent_calls") for call_id, call in run_state.get(book, {}).items()
                 if call.get("case_id") == cid]
        cases.append({"id": cid, "run": config["id"], "scene_id": config['scene']['scene_id'],
            "title": _text(case.get("title")) or _text(case.get("description")) or cid,
            "status": row["status"], "capped": row.get("capped", False),
            "failure": _fields(row.get("failure") or {}, "stage", "failures", "retry_budget", "waiting") or None,
            "proxy": proxy, "budgets": _fields(config["budgets"], "max_rounds"),
            "active_calls": [c for c in calls if c["status"] in ("INTENT", "RUNNING")],
            "attempts": [attempt(root, run_state, cid, a, proxy) for a in row.get("attempts", [])],
            "images": [attempt(root, run_state, cid, a, proxy) for a in row.get("images", [])],
            "calls": calls, "links": files(root, ["run.json", "state.json", "report.html"]),
            "scene_digest": config["scene"]["digest"], "policy": config["policy"]["review_structure_version"]})
    ctl = path(session.root, state.get("controller"))
    controller = optional(ctl.parent / "state.json") if ctl else {}
    controller_config = optional(ctl) if ctl else {}
    execution_path = path(session.root, state.get("execution"))
    execution = optional(execution_path) if execution_path else {}
    revisions = []
    timings = {}
    for config_path in sorted((session.root / "controllers").glob("*/controller.json")):
        snapshot = optional(config_path.parent / "state.json")
        revisions.append({"id": config_path.parent.name, "status": snapshot.get("status"),
                          "config": url(config_path), "state": url(config_path.parent / "state.json")})
        for stage, values in snapshot.get("timings", {}).items():
            timings.setdefault(stage, []).extend(values)
    resources = controller_config.get("resources", cfg.get("resources", {}))
    jobs = [{"kind": job["kind"], "status": job["status"],
             "payload": _fields(job["payload"], "case_id", "slot", "pool")}
            for job in controller.get("tasks", {}).values() if job.get("status") in ("READY", "CLAIMED", "RUNNING")]
    return {"id": cfg["id"], "updated_at": now(), "stage": state.get("stage"),
        "blocked": bool(state.get("blocked")),
        "slots": [slot for lane in controller_config.get("lanes", []) for slot in lane.get("slots", [])]
                 or cfg.get("slots", []),
        "resources": _fields(resources, "review_workers", "image_review_workers", "proposal_workers", "image_workers"),
        "agents": {role: _fields(a, "transport", "model", "effort", "timeout_seconds", "max_turns")
                   for role, a in execution.get("agents", cfg.get("agents", {})).items()},
        "cases": cases, "holds": {key: _fields(hold, "status", "at") for key, hold in controller.get("holds", {}).items()},
        "jobs": jobs, "timings": timings, "executions": revisions,
        "links": files(session.root, ["session.json", "preflight.json", "report.html", "audit.json", "metrics.json",
                                      "production-notes.json"])}


def render(session):
    data = collect(session)
    template = Path(__file__).with_suffix(".html").read_text()
    encoded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    target = session.root / "flow.html"
    write_text(target, template.replace("__TRACE_DATA__", encoded))
    from . import hub
    destination = hub.automatic_root(session.root)
    if destination:
        from .video_collection import publish_session
        publish_session(session, root=destination)
    return target
