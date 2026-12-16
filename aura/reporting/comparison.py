"""Read-only comparison previews; originals remain the production artifacts."""
from html import escape
from pathlib import Path
import json
import subprocess


def probe(path):
    return json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-count_frames', '-show_entries',
        'stream=width,height,avg_frame_rate,nb_read_frames,duration',
        '-of', 'json', str(path)], text=True))['streams'][0]


def concatenate(proxy, generated, destination):
    """Join matching clocks without dropping, stretching or synthesizing frames."""
    if Path(destination).exists():
        raise FileExistsError(destination)
    left, right = probe(proxy), probe(generated)
    keys = ('height', 'avg_frame_rate', 'nb_read_frames')
    if any(left[k] != right[k] for k in keys) or abs(float(left['duration']) - float(right['duration'])) > .001:
        raise ValueError('Comparison inputs must have matching frame clocks and heights')
    subprocess.run([
        'ffmpeg', '-v', 'error', '-n', '-threads', '2', '-i', str(proxy),
        '-threads', '2', '-i', str(generated), '-filter_complex_threads', '1',
        '-filter_complex', '[0:v]setpts=PTS-STARTPTS[l];[1:v]setpts=PTS-STARTPTS[r];[l][r]hstack=inputs=2[v]',
        '-map', '[v]', '-an', '-r', left['avg_frame_rate'],
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
        '-threads', '2', '-movflags', '+faststart', str(destination)], check=True)
    output = probe(destination)
    if output['width'] != left['width'] + right['width'] or any(output[k] != left[k] for k in keys):
        raise ValueError('Comparison preview failed media validation')
    return output


def render_pair(proxy_url, generated_url, combined_url=None):
    """Uses the shared report sync-media.js controls, including native seeking."""
    def figure(label, source, role):
        source = escape(source, quote=True)
        return (f'<figure><video aria-label="{label}" data-{role}-video data-whole-file muted playsinline '
                f'controls preload="none" src="{source}"></video>'
                f'<figcaption>{label} <a href="{source}" target="_blank" rel="noopener">Original file ↗</a></figcaption></figure>')
    download = (f'<p class="pair-download"><a href="{escape(combined_url, quote=True)}" target="_blank" '
                'rel="noopener">Open or download the comparison video (proxy on the left, output on the right)</a></p>') if combined_url else ''
    return ('<section class="c3-case video-comparison"><div class="c3-columns">'
            + figure('Proxy', proxy_url, 'proxy') + figure('Video', generated_url, 'model')
            + '</div>' + download + '</section>')


def render_conditions(request, image_url, request_url):
    """Display the exact ordered image list and text sent on this attempt."""
    figures = []
    references = {str(r.get('path')): r for r in request.get('references', [])}
    for index, path in enumerate(request.get('images', [])):
        reference = references.get(str(path), {})
        roles = request.get('input_roles') or []
        role = roles[index] if index < len(roles) else (
            'Reference photo · Scene appearance' if index == 0 and request.get('input_policy') == 'gt_full_caption'
            else reference.get('purpose', 'Image input'))
        role = {'environment':'Reference photo · Scene appearance','subject':'Subject identity and appearance',
                'region':'Region repair','opening_view':'Opening view','defect_region':'Region repair',
                'target_proxy_frame':'Target proxy frame','original_gt':'Reference photo · Scene appearance',
                'subject_source':'Subject identity reference'}.get(role,role)
        conditions = request.get('input_conditions') or []
        if index < len(conditions) and conditions[index].get('subject_id'):
            role += ' · ' + str(conditions[index]['subject_id'])
        source = escape(image_url(path), quote=True)
        figures.append(f'<figure><a href="{source}" target="_blank" rel="noopener">'
                       f'<img loading="lazy" src="{source}" alt="Input image {index + 1}"></a>'
                       f'<figcaption>Image {index + 1} · {escape(str(role))}</figcaption></figure>')
    video_input = ('<p class="condition-note"><a href="'+escape(image_url(request['proxy']),quote=True)+
                   '" target="_blank" rel="noopener">Submitted proxy video ↗</a>'+
                   (' · The comparison follows the final video timeline.' if request.get('frames')!=request.get('target_frames',request.get('frames')) else '')+'</p>') if request.get('proxy') else ''
    return ('<section class="input-conditions"><h4>Inputs for this attempt</h4>'
            '<p class="condition-note">Images appear in submission order. Select a thumbnail to open the original.</p>'+video_input+
            '<div class="condition-images">' + ''.join(figures) + '</div>'
            '<h5>Full prompt</h5><pre class="condition-prompt">'
            + escape(request.get('prompt', '')) + '</pre>'
            f'<a href="{escape(request_url, quote=True)}" target="_blank" rel="noopener">Request summary (JSON)</a></section>')


def render_review(result, *, fps=24):
    labels = {'camera_route': 'Camera path', 'continuity': 'Continuity', 'environment_rendering': 'Scene appearance',
              'fixed_structure': 'Structural consistency', 'layout': 'Spatial layout', 'identity': 'Subject identity', 'subjects': 'Subject behavior',
              'subject_plausibility': 'Subject appearance and motion', 'count_change': 'Count changed',
              'division_change': 'Structure or opening changed', 'route_coverage': 'Missing or altered path',
              'beyond_boundary': 'Boundary or occlusion mismatch'}
    verdict = result.get('verdict', 'UNKNOWN')
    title = {'PASS': 'Review passed', 'REWORK': 'Revision required', 'FAILED': 'Review failed to run'}.get(verdict, 'Awaiting review')
    chips = ''.join(f'<span class="review-check {escape(str(value))}">{escape(labels.get(key,key))} · '
                    f'{"Pass" if value == "PASS" else "Rework"}</span>' for key,value in result.get('checks',{}).items())
    defects = []
    for d in result.get('defects', []):
        frame = d.get('video_frame')
        location = f'Video {frame / fps:.2f} s' if isinstance(frame, (int,float)) else 'Full clip or unspecified time'
        if isinstance(d.get('proxy_frame'), (int,float)):
            location += f' · proxy {d["proxy_frame"] / fps:.2f} s'
        defects.append(f'<li><strong>{escape(labels.get(d.get("error_type"), d.get("check", "Issue")))}</strong>'
                       f'<span class="defect-location">{escape(location)}</span>'
                       f'<p>{escape(d.get("reason", ""))}</p></li>')
    explanation = ('<ul class="review-defects">'+''.join(defects)+'</ul>' if defects else
                   '<p>'+escape(result.get('observations') or ('The sampled evidence met the requirements for this round.' if verdict=='PASS' else 'No review explanation yet.'))+'</p>')
    repair = (f'<details><summary>Suggested repair</summary><p>{escape(result["repair_instruction"])}</p></details>'
              if result.get('repair_instruction') else '')
    raw = '<details><summary>Review JSON</summary><pre>'+escape(json.dumps(result,ensure_ascii=False,indent=2))+'</pre></details>'
    return f'<section class="review-summary {escape(verdict)}"><h4>{title}</h4><div class="review-checks">{chips}</div>{explanation}{repair}{raw}</section>'


def render_image_comparison(proxy_url, image_url, *, frame=None):
    label = f'Target proxy frame {frame}' if frame is not None else 'Target proxy frame'
    def figure(source, caption):
        source = escape(source, quote=True)
        caption = escape(caption)
        return f'<figure><a href="{source}" target="_blank" rel="noopener"><img loading="lazy" src="{source}" alt="{caption}"></a><figcaption>{caption}</figcaption></figure>'
    return '<div class="reference-pair">'+figure(proxy_url,label)+figure(image_url,'Generated reference image')+'</div>'
