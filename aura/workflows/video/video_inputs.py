"""Ordered VIDEO image roles bound to the same declarations used in the caption."""
from pathlib import Path
import re

from ...core import artifact, require, verify
from ...prompting import reference_lines
from ...contracts.conditioning import POLICY, images as condition_images

SCHEMA = 'worldharness-video-inputs-v1'


def assemble(prompt, conditions, *, previous_base=(), input_policy=None):
    """Group all input roles first; keep the narrative/repair body separate."""
    if input_policy == POLICY:
        require(prompt == '', 'Trained renderer requires an empty prompt')
        return '', '', []
    declarations = [row['declaration'] for row in conditions if row['role'] != 'environment']
    lines = [line for line in prompt.split('\n') if line not in declarations]
    base = list(previous_base)
    if not base:
        base = [line for line in lines if line.startswith(('<Video 1>', '<Picture 1>', 'Generate <Video 1>'))]
    lines = [line for line in lines if line not in base]
    body = '\n'.join(lines)
    header = '\n'.join([*base, *declarations])
    return (header + '\n\n' + body if header and body else header or body), body, base


def describe(images, gt, references, *, previous=(), templates=None, bindings=None, input_policy=None):
    refs = {str(Path(r['path']).resolve()): r for r in references}
    kept = {row['image']['path']: row for row in previous}
    rows = []
    for index, path in enumerate(images, 1):
        image = bindings[index - 1] if bindings is not None else artifact(path)
        if Path(path).resolve() == Path(gt).resolve():
            row = {'role': 'environment', 'description': 'scene environment appearance',
                   'declaration': f'<Picture {index}>'}
        elif image['path'] in kept and (input_policy == POLICY or kept[image['path']].get('declaration')):
            row = {k: v for k, v in kept[image['path']].items() if k not in ('index', 'image')}
        else:
            ref = refs.get(image['path'])
            require(ref is not None, f'Picture {index} has no reference role')
            role = 'subject' if ref.get('purpose') == 'subject' else (
                'opening_view' if ref.get('role') == 'initial_frame' else 'region')
            row = {'role': role, 'description': ref.get('covers_text') or (
                'the introduced subject' if role == 'subject' else 'the depicted region'),
                'declaration': '' if input_policy == POLICY else reference_lines([ref], index, templates)[0]}
            if ref.get('reference_kind'):
                row['reference_kind'] = ref['reference_kind']
            if ref.get('subject_id'):
                row['subject_id'] = ref['subject_id']
        rows.append({'index': index, 'image': image, **row})
    return rows


def validate(request, *, verify_bytes=True):
    """No send or charge may precede this deterministic input/caption check."""
    rows = request['input_conditions']
    images = request.get('images', [])
    require(len(rows) == len(images), 'VIDEO image role count differs from actual images')
    if request.get('input_policy') == POLICY:
        condition = request['condition']
        identities = condition_images(condition)
        count = len(identities)
        require(images[:count] == identities, 'VIDEO identities differ from the frozen condition')
        require(all(row['role'] == 'subject' and row.get('reference_kind') == 'identity'
                    and row.get('subject_id') for row in rows[:count]),
                'Trained renderer must preserve its frozen subject identities')
        require([r['subject_id'] for r in rows[:count]] == [r['subject_id'] for r in condition['references']],
                'VIDEO subject identities differ from the frozen condition')
        for index, (row, path, ref) in enumerate(zip(rows, images, condition['references']), 1):
            require(row['index'] == index and row['image']['path'] == str(Path(path).resolve())
                    and row['image']['sha256'] == ref['reference']['sha256'], 'VIDEO identity binding differs')
        require(not any(row['role'] == 'environment' for row in rows), 'Trained VIDEO does not take a scene GT image')
        require(not any(row.get('reference_kind') == 'identity' for row in rows[count:]),
                'VIDEO adds an identity outside the frozen condition')
        if request.get('round', 0) == 0:
            require(request['prompt'] == '' and not request.get('caption_body') and not request.get('input_base'),
                    'The first trained VIDEO requires an empty prompt')
            require(images == identities and not any(row.get('declaration') for row in rows),
                    'The first trained VIDEO accepts only identities without caption declarations')
            return
        require(request.get('previous') and request['prompt'], 'Trained VIDEO repair needs its previous attempt and action prompt')
    expected = set(range(1, len(images) + 1))
    mentioned = {int(n) for n in re.findall(r'<Picture\s+(\d+)>', request['prompt'])}
    require(mentioned == expected, f'VIDEO prompt picture indices {sorted(mentioned)} do not match {sorted(expected)}')
    for index, (row, image) in enumerate(zip(rows, images), 1):
        require(row['index'] == index and row['image']['path'] == str(Path(image).resolve()),
                'VIDEO image role order differs from actual images')
        require(row['role'] in ('environment', 'subject', 'opening_view', 'region') and row['description'],
                f'Picture {index} needs an explicit role and description')
        require(row['declaration'] in request['prompt'], f'Picture {index} role is missing from the VIDEO prompt')
        if verify_bytes:
            verify(row['image'])
