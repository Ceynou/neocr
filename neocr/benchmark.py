"""Offline OCR evaluation and overlay inspection.

Only image-adjacent .json annotations are ground truth. A .mokuro file is
never used as a reference. Text matching is geometry-only and extra output
counts as insertions; region reads are not advertised as native line reads.
"""

import argparse
import json
import re
import time
import unicodedata
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .pipeline.geometry import overlap


def normalize_text(text):
    """An explicit, shared comparison policy; raw/page scores are also reported."""
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text))


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j-1] + 1, previous[j-1] + (char != other)))
        previous = current
    return previous[-1]


def _assignment(cost):
    """Minimum-cost square assignment (Hungarian algorithm, deterministic ties)."""
    size = len(cost)
    u, v, p, way = [0.]*(size+1), [0.]*(size+1), [0]*(size+1), [0]*(size+1)
    for row in range(1, size+1):
        p[0], column = row, 0
        minimum, used = [float('inf')]*(size+1), [False]*(size+1)
        while True:
            used[column] = True
            active, delta, next_column = p[column], float('inf'), 0
            for candidate in range(1, size+1):
                if not used[candidate]:
                    value = cost[active-1][candidate-1] - u[active] - v[candidate]
                    if value < minimum[candidate]:
                        minimum[candidate], way[candidate] = value, column
                    if minimum[candidate] < delta:
                        delta, next_column = minimum[candidate], candidate
            for candidate in range(size+1):
                if used[candidate]:
                    u[p[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if p[column] == 0:
                break
        while column:
            previous = way[column]
            p[column] = p[previous]
            column = previous
    return [(p[column]-1, column-1) for column in range(1, size+1)]


def score_units(predicted, reference, threshold=.3):
    """Units are (pixel xyxy, text). Misses and extra text are both penalized."""
    size = max(len(predicted), len(reference))
    scores = np.zeros((size, size))
    for i, (box, _) in enumerate(predicted):
        for j, (other, _) in enumerate(reference):
            value = overlap(box, other)
            if value >= threshold:
                scores[i, j] = value
    matches = [(i, j) for i, j in _assignment((1-scores).tolist())
               if i < len(predicted) and j < len(reference) and scores[i, j] >= threshold] if size else []
    used_p, used_r = {i for i, _ in matches}, {j for _, j in matches}
    missing = sum(len(normalize_text(text)) for j, (_, text) in enumerate(reference) if j not in used_r)
    extra = sum(len(normalize_text(text)) for i, (_, text) in enumerate(predicted) if i not in used_p)
    errors = missing + extra + sum(levenshtein(normalize_text(predicted[i][1]), normalize_text(reference[j][1])) for i, j in matches)
    total = sum(len(normalize_text(text)) for _, text in reference)
    return {'cer': errors / total if total else None, 'errors': errors, 'reference_characters': total,
            'missing_characters': missing, 'extra_characters': extra, 'matched': len(matches),
            'reference_count': len(reference), 'prediction_count': len(predicted),
            'recall': len(matches)/len(reference) if reference else None,
            'precision': len(matches)/len(predicted) if predicted else None,
            'mean_iou': float(np.mean([scores[i, j] for i, j in matches])) if matches else None}


def _box(b, size):
    w, h = size
    return b.left*w, b.top*h, b.right*w, b.bottom*h


def evaluate_hygiene(result, img_width, img_height):
    lines = [(line, _box(line.bounding_box, (img_width, img_height)))
             for para in result.paragraphs for line in para.lines]
    overlaps, duplicates = 0, 0
    for i, (line, box) in enumerate(lines):
        for other, other_box in lines[i+1:]:
            if line.granularity == other.granularity and overlap(box, other_box) > .3:
                overlaps += 1
                if normalize_text(line.text or '') == normalize_text(other.text or '') and line.text:
                    duplicates += 1
    return {'text_overlap_pairs': overlaps, 'same_text_overlap_pairs': duplicates,
            'paragraphs': len(result.paragraphs), 'lines': len(lines),
            'fallbacks': sum(bool(line.metadata.get('fallback')) for line, _ in lines),
            'unassigned_lines': sum(bool(line.metadata.get('unassigned')) for line, _ in lines),
            'layout_regions': len(result.layout_regions),
            'filtered': len(result.diagnostics)}


def evaluate_result(result, size, reference=None):
    report = {'hygiene': evaluate_hygiene(result, *size), 'has_ground_truth': reference is not None}
    if reference is None:
        return report
    if (reference['img_width'], reference['img_height']) != size:
        raise ValueError('Annotation dimensions differ from the original image')
    region_gt = [(block['box'], ''.join(block['lines'])) for block in reference['blocks']]
    line_gt = []
    for block in reference['blocks']:
        if len(block['lines']) != len(block['lines_coords']):
            raise ValueError('Ground truth has unequal text and geometry counts')
        for quad, text in zip(block['lines_coords'], block['lines']):
            points = np.asarray(quad)
            line_gt.append(((*points.min(axis=0), *points.max(axis=0)), text))
    regions = [(_box(p.bounding_box, size), ''.join(line.text or '' for line in p.lines)) for p in result.paragraphs]
    lines = [(_box(line.bounding_box, size), line.text or '') for p in result.paragraphs for line in p.lines if line.granularity == 'line']
    report['regions'] = score_units(regions, region_gt)
    report['native_lines'] = score_units(lines, line_gt) if result.engine_capabilities.line_bounding_boxes else None
    gt_text = ''.join(text for _, text in region_gt)
    predicted_text = ''.join(text for _, text in regions)
    report['page_cer_raw'] = levenshtein(predicted_text, gt_text) / max(1, len(gt_text))
    report['page_cer_normalized'] = levenshtein(normalize_text(predicted_text), normalize_text(gt_text)) / max(1, len(normalize_text(gt_text)))
    return report


def find_test_data(paths):
    extensions = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.jxl', '.avif'}
    images = []
    for value in paths or [Path.cwd() / 'test_ocr']:
        path = Path(value)
        if path.is_dir():
            images.extend(sorted(p for p in path.rglob('*') if p.suffix.lower() in extensions))
        elif path.is_file() and path.suffix.lower() in extensions:
            images.append(path)
    return list(dict.fromkeys(images))


def write_overlay(image, result, path):
    overlay = image.convert('RGB').copy()
    draw = ImageDraw.Draw(overlay)
    colors = {'panel': '#1a73e8', 'balloon': '#8e24aa', 'text': '#009688'}
    for region in result.layout_regions:
        if region.kind == 'text_mask':
            continue
        points = region.polygon
        color = colors.get(region.kind, '#666666')
        if points:
            draw.line([tuple(p) for p in points] + [tuple(points[0])], fill=color, width=2)
        else:
            draw.rectangle(_box(region.bounding_box, image.size), outline=color, width=2)
    for p in result.paragraphs:
        for line in p.lines:
            draw.rectangle(_box(line.bounding_box, image.size), outline='#ff6f00', width=2)
    overlay.save(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--pipeline')
    parser.add_argument('--detector')
    parser.add_argument('--region-detector')
    parser.add_argument('--recognizer')
    parser.add_argument('--engine')
    parser.add_argument('--paths', nargs='+')
    parser.add_argument('--hygiene-only', action='store_true', help='Never score sidecars as ground truth.')
    parser.add_argument('--output', type=Path, help='Write report, JSON OCR and original-coordinate overlay PNGs here.')
    parser.add_argument('--set', action='append', default=[], metavar='SETTING=VALUE')
    parser.add_argument('--model-param', action='append', default=[], metavar='ROLE.PARAMETER=VALUE')
    args = parser.parse_args(argv)
    from .config import Config
    from .pipeline_manager import PipelineDescriptor, PipelineManager
    from .pipeline.settings import merge_settings
    from .processing.output import _json_default

    manager = PipelineManager(configuration=Config(config_path=args.config))
    descriptor = manager.resolve(args.pipeline) if args.pipeline else PipelineDescriptor(
        'benchmark', detector=args.detector, recognizer=args.recognizer,
        unified=args.engine, region_detector=args.region_detector)
    if descriptor is None:
        parser.error('Unknown pipeline')
    for entry in args.model_param:
        key, separator, raw = entry.partition('=')
        role, dot, parameter = key.partition('.')
        if not separator or not dot:
            parser.error('--model-param requires role.parameter=value')
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
        descriptor.parameters.setdefault(role, {})[parameter] = value
    pipeline = manager.build(descriptor)
    if not pipeline.available:
        raise RuntimeError('Pipeline could not be loaded from local assets')
    overrides = {}
    for entry in args.set:
        key, separator, raw = entry.partition('=')
        if not separator:
            parser.error('--set requires setting=value')
        try:
            overrides[key] = json.loads(raw)
        except ValueError:
            overrides[key] = raw
    settings = merge_settings(recommendations=pipeline.settings.values, request_layer=overrides)
    images = find_test_data(args.paths)
    if not images:
        parser.error('No images found')
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for index, path in enumerate(images):
        with Image.open(path) as opened:
            image = opened.convert('RGB')
        start = time.monotonic()
        result = pipeline.run(image, settings=settings)
        annotation = path.with_suffix('.json')
        reference = json.loads(annotation.read_text(encoding='utf-8')) if annotation.exists() and not args.hygiene_only else None
        report = evaluate_result(result, image.size, reference)
        report.update(image=str(path), seconds=round(time.monotonic()-start, 3))
        reports.append(report)
        print(json.dumps(report, default=_json_default), flush=True)
        if args.output:
            name = f'{index:03d}_{path.stem}'
            (args.output / f'{name}.json').write_text(json.dumps(asdict(result), ensure_ascii=False, default=_json_default), encoding='utf-8')
            write_overlay(image, result, args.output / f'{name}.png')
    summary = {'pipeline': pipeline.name, 'settings': settings.values, 'pages': reports,
               'note': 'No .mokuro content was used as ground truth. Extra text counts as insertions.'}
    if args.output:
        (args.output / 'report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default), encoding='utf-8')


if __name__ == '__main__':
    main()
