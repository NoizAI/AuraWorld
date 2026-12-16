"""Scene-hub view of an automatic training continuation."""
from html import escape
from pathlib import Path

from ..core import read, write, write_text
from . import hub, round_production, training_report


def publish(root, status):
    root = Path(root)
    supplement = (status.get('purpose') == 'supplementary_test_inputs'
                  or status.get('test_timing') == 'post_training_supplement')
    folder = root / 'report'
    write(folder / 'progress.json', status)
    diag = root / 'diagnostics/report/index.html'
    links = ''
    if diag.exists():
        url = hub.media_url(diag, hub.report_root())
        links += f'<a href="{escape(url, quote=True)}">Training set predictions, references and scores</a>'
    if status.get('experiment'):
        report = Path(status['experiment']['path']).parent / 'report/index.html'
        if report.exists():
            links += f' · <a href="{escape(hub.media_url(report, hub.report_root()), quote=True)}">Training loss and test results by epoch</a>'
    rows = ''.join(f'<tr><td>{name}</td><td>{r["target"]}</td><td>{r["proxy"]}</td>'
                   + ('' if supplement else f'<td>{r["pass"]}</td><td>{r["rework"]}</td>')
                   + '</tr>' for name,r in status['routes'].items())
    allocation = root / 'test-allocation.json'
    selected = set(read(allocation)['sources']) if supplement and allocation.exists() else None
    sources = ''.join(f'<tr><td>{escape(cid)}</td><td>{v["score"]:.2f}</td></tr>'
                      for cid,v in status['sources'].items() if selected is None or cid in selected)
    proxy = status.get('proxy_production', {})
    pages = round_production.publish(root, status)
    collections = ('<p><a href="' + hub.media_url(pages['testset'], hub.report_root()) + '">Accepted test proxies</a></p>') if supplement else ''.join(
        f'<p>Route {route} · <a href="{hub.media_url(pages["proxy-" + route], hub.report_root())}">All proxies</a>'
        f' · <a href="{hub.media_url(pages["video-" + route], hub.report_root())}">All videos</a></p>'
        for route in ('A', 'B'))
    counts = {}
    for epoch in status['diagnostics'].values():
        for key,value in epoch.items():
            counts[key] = counts.get(key,0)+value
    stages = {'DIAGNOSTICS': 'Training set inference and scoring', 'WAITING_PROXY_BUILDER': 'Waiting for Proxy Builder',
              'PROXIES_AND_VIDEO': 'Proxy and video production', 'DATASET_READY': 'Training set exported',
              'TRAINING': 'Training and evaluation', 'DONE': 'Round complete',
              'TEST_PROXIES': 'Building additional test inputs', 'TESTSET_READY': 'Additional test set frozen'}
    diagnostics = ' · '.join(f'{label} {counts.get(key, 0)}' for key, label in
        [('scored','Scored'), ('generated','Awaiting score'), ('started','Running inference'), ('pending','Awaiting inference'),
         ('failed','Technical failures'), ('uncertain','Unconfirmed')])
    if supplement:
        diagnostics = 'Source model diagnostics on the original training set · ' + diagnostics
    stage = ('TESTSET_READY' if status.get('active_testset') else 'TEST_PROXIES') if supplement else status['stage']
    columns = ('<th>Target inputs</th><th>Accepted inputs</th>' if supplement else
               '<th>Target proxies</th><th>Accepted proxies</th><th>Passed videos</th><th>Rework or capped</th>')
    failure = status.get('service_failure')
    failure_notice = (f'<p role="alert">Coordinator stopped · {escape(failure["message"])}'
                      f' · {escape(failure["at"])}. Check the logs and restart the service.</p>' if failure else '')
    model = f'Parent model · Epoch {status["parent_epoch"]}'
    if status.get('selected_epoch') is not None:
        model += f' · Selected model · Epoch {status["selected_epoch"]}'
    elif status.get('selection', {}).get('decision') == 'REJECT':
        model += ' · Model selection rejected'
    elif status.get('ranking'):
        model += ' · Awaiting model selection'
    text = ('<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="refresh" content="15"><link rel="stylesheet" href="/assets/hub.css">'
        f'<title>{escape(status["id"])}</title><body class="content"><main>'
        f'<h1>{escape(status["id"])}</h1><p>{model} · '
        f'Stage · {escape(stages.get(stage, stage))} · Updated {escape(status["updated_at"])}</p>'
        f'{failure_notice}'
        + ('<p>Video generation is waiting for resources. Proxy production continues.</p>' if status.get('video_paused') else '') +
        f'<p>{links}</p><p>{diagnostics}</p>'
        + ('<p>Additional hard test set. Route A tests new variants of known weaknesses. Route B adds complex inputs. ' if supplement else
           f'<p>Route A creates {status.get("variants", 4)} training variants per low-scoring case, with separate test slots. Route B generates complex cases in the configured proportions. ')
        + ('The proxy scheduler is stopping. Active jobs will finish.' if proxy.get('stop_requested') else
           'The round coordinator connects the Planner and Proxy Builder.' if proxy.get('enabled') else 'Awaiting proxy production settings.') + '</p>'
        f'{collections}'
        f'<table><thead><tr><th>Route</th>{columns}</tr></thead><tbody>{rows}</tbody></table>'
        + ('<p>This stage accepts and exports test inputs. Inference and scoring run in a separate evaluation.</p>' if supplement else
           '<p>After the selected model reaches its attempt limit, generation falls back to base H3. '
           'Training mixes two new approved pairs for each earlier pair.</p>') +
        f'<h2>Selected sources for route A</h2><table><tr><th>Case</th><th>Diagnostic score</th></tr>{sources}</table>'
        '</main></body></html>')
    write_text(folder / 'index.html', text)
    page = hub.register(status['scene_id'], 'production', status['id'], folder / 'index.html',
                        title='Test input history' if supplement else 'Production by route', status=status['stage'],
                        round_id=status['id'], round_number=hub.production_round(root))
    if status.get('experiment'):
        experiment = Path(status['experiment']['path']).parent
        report = experiment / 'report/index.html'
        if report.is_file() and (report.parent / 'progress.json').is_file():
            training_report.register_in_hub(report, report.parent, status['scene_id'], status['id'], root=experiment)
    return page
