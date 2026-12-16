"""Shared two-column case presentation and filters over recorded categories."""
import html
import json
from pathlib import Path

ASSETS = Path(__file__).with_name('site_assets')


CONTENT_LABEL = {
    "camera_exploration": "Camera exploration", "human_environment": "People and environment",
    "human_object": "Object interaction", "animal_nature": "Animals and nature", "new_object": "New object",
    "physics": "Physics", "scene_control": "Scene control", "transition": "Transition",
}
STATUS_LABEL = {
    "READY": "Checks passed", "CHECK_REJECTED": "Checks failed", "COMPILE_REJECTED": "Compilation rejected",
    "VISUAL_REWORK": "Visual revision needed", "PROXY_BUILD_CAPPED": "Revision limit reached",
    "PROXY_BUILD_FAILED": "Builder failed", "PLAN_REJECTED": "Plan rejected",
    "SUBJECT_FAILED": "Subject failed", "RENDER_FAILED": "Render failed",
    "PASS": "Review passed", "REWORK": "Revision needed", "FAILED": "Technical failure",
    "PREPARED": "Pending generation", "GENERATED": "Awaiting review", "PROXY_READY": "Proxy ready",
}


def attributes(case, *, status, slot=None):
    values = {**case, **(slot or {})}
    camera = case.get('camera') or {}
    segments = camera.get('segments', []) if isinstance(camera, dict) else camera
    speeds = sorted({s['speed'] for s in segments if s.get('speed')})
    data = {key: values.get(key) for key in ('content', 'viewpoint', 'gt_start')}
    data.update(status=status, speed=speeds)
    return 'data-case-record="' + html.escape(json.dumps(data, ensure_ascii=False), quote=True) + '"'


def run_case(run, case_id, row):
    """Prefer the frozen handoff intent; never read a mutable source batch's new plan."""
    from ..core import verified_read
    if row.get('proxy_handoff'):
        return verified_read(row['proxy_handoff'], run.root).get('intent', {})
    case = run.case(case_id)
    return {**case, 'content': case.get('content', case.get('kind')),
            'viewpoint': case.get('viewpoint', case.get('proxy_viewpoint')),
            'gt_start': case.get('gt_start', case.get('start') == 'gt' if 'start' in case else None)}


def controls():
    fields = [('content', 'Content'), ('viewpoint', 'View'), ('gt_start', 'Start'),
              ('speed', 'Planned speed'), ('status', 'Status')]
    selects = ''.join(f'<label>{label}<select data-case-filter="{key}"><option value="">All</option></select></label>'
                      for key, label in fields)
    labels = html.escape(json.dumps(dict(content=CONTENT_LABEL, status=STATUS_LABEL)))
    return ('<style>' + (ASSETS / 'case-browser.css').read_text() + '</style>'
            f'<div class="case-controls" role="search" data-case-labels="{labels}" aria-label="Filter shots">'
            '<label>Search<input type="search" data-case-search placeholder="Shot ID or keywords"></label>'
            + selects + '<button type="button" data-case-reset>Reset filters</button></div>'
            '<p class="case-count" data-case-count aria-live="polite"></p>'
            '<p class="case-share-note">Percentages use all shots. Filters only change this view.</p>')


def script():
    return '<script>' + (ASSETS / 'case-browser.js').read_text() + '</script>'
