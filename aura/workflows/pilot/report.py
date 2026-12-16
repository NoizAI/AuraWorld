"""Offline pilot index; quality conclusions are only those in production records."""
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

from ...core import read, require, verified_read, verify, write_text
from ..video import Run
from ...reporting import fallback_index, run_report, SYNC


def _reference(run):
    """Resolve the frozen display reference without loading scene geometry."""
    bindings = run.config["scene"]["files"]
    spec = verified_read(bindings["scene.json"], run.root)
    name = spec.get("video_reference") or spec.get("reference")
    require(isinstance(name, str) and name in bindings, "Frozen GT reference is not bound")
    root = (run.root / "inputs" / "scene").resolve()
    expected = (root / name).resolve()
    require(not Path(name).is_absolute() and expected.is_relative_to(root), "GT reference escapes the scene")
    reference = verify(bindings[name], run.root)
    require(reference == expected, "Frozen GT reference binding names another asset")
    return reference


def render(session, *, scene_id=None, out=None):
    status = session.status()
    parts = ["<!doctype html><meta charset='utf-8'><meta http-equiv='refresh' content='15'><title>Production pilot</title>",
             "<style>body{font:16px system-ui;margin:2rem;max-width:1400px}"
             "video{width:46%;vertical-align:top}section{border-top:1px solid #ccc;padding:1rem 0}"
             "figure{display:inline-block;width:30%;vertical-align:top;margin:1%}img{max-width:100%}"
             "pre{white-space:pre-wrap}a{color:#267}</style>",
             "<h1>Production pilot · " + html.escape(session.config["id"]) + "</h1>",
             "<p>" + html.escape(status["stage"] + " · " + str(status["waiting"] or "")) + "</p>",
             "<p>Selected pilot only. Bulk production and training are disabled.</p>"]
    target = Path(out or session.root / ("report.html" if scene_id is None else
                                         "report-scene-" + scene_id + ".html"))
    def link(path):
        return quote(os.path.relpath(path, target.parent), safe="/")
    runs = session.store.snapshot()["runs"]
    fallbacks = fallback_index(row["path"] for row in runs.values())
    for row in runs.values():
        run = Run(row["path"])
        run_report(run, fallback_index=fallbacks)
        item = run.store.snapshot()["cases"][row["case_id"]]
        parts += ["<section><h2>" + html.escape(row["case_id"]) + " · " + html.escape(item["status"]) + "</h2>",
                  '<a href="' + link(run.root / "report.html") + '">Reviews, defects, repairs and call records</a><div class="sync">']
        outputs = [a for a in item["attempts"] if a.get("output")]
        if outputs:
            parts += ['<p><button class="play" type="button">Restart both</button> '
                      '<button class="resume" type="button">Play both</button> '
                      '<button class="pause" type="button">Pause both</button></p>']
        proxy = run.root / item["bindings"]["proxy"]["path"]
        parts += ['<video controls muted playsinline preload="metadata" src="' + link(proxy) + '"></video>']
        if outputs:
            video = run.root / outputs[-1]["output"]["path"]
            parts += ['<video controls muted playsinline preload="metadata" src="' + link(video) + '"></video>']
        parts += ["</div>"]
        images = item.get("images", [])
        if images:
            image = images[-1]
            request = read(verify(image["request"], run.root))
            parts += ["<h3>Reference IMAGE · frame " + str(request["frame"]) + " · "
                      + str(request["time"]) + " s · " + html.escape(image["status"]) + "</h3>"]
            views = [("Selected proxy view", run.root / "calls" / image["call_id"] / "target.png"),
                     ("GT appearance", _reference(run))]
            if image.get("output"):
                views.append(("Generated reference", verify(image["output"], run.root)))
            for label, path in views:
                parts += ['<figure><img loading="lazy" src="' + link(path) + '" alt="'
                          + label + '"><figcaption>' + label + '</figcaption></figure>']
        parts += ["</section>"]
    # Escaping '<' also prevents embedded source text from terminating this JSON element.
    parts += ['<script type="application/json" id="report-data">' +
              json.dumps(status, ensure_ascii=False).replace("<", "\\u003c") + "</script>"]
    parts += [SYNC, """<script>
document.querySelectorAll('.sync').forEach(function(g){
  var vs=Array.from(g.querySelectorAll('video'));
  var resume=g.querySelector('button.resume'),pause=g.querySelector('button.pause');
  if(resume)resume.onclick=function(){vs.forEach(function(v){v.currentTime=vs[0].currentTime;v.play().catch(function(){})})};
  if(pause)pause.onclick=function(){vs.forEach(function(v){v.pause()})};
});
</script>"""]
    target.parent.mkdir(parents=True, exist_ok=True)
    write_text(target, "\n".join(parts))
    return target
