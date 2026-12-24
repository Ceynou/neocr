"""Offline OCR evaluation and overlay inspection.

Only image-adjacent .json annotations are ground truth. A .mokuro file is
never used as a reference. Text matching is geometry-only and extra output
counts as insertions; region reads are not advertised as native line reads.
"""

import argparse
import itertools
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


def parse_value(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def choose(trials, metric):
    """`trials` is [(label, page reports)] over the same pages -> (index of the best trial, its CER, the CER
    when each page is read with the trial that was best on the other pages)."""
    errors = np.array([[page[metric]['errors'] for page in pages] for _, pages in trials])
    total = max(1, sum(page[metric]['reference_characters'] for page in trials[0][1]))
    best = int(errors.sum(1).argmin())
    others = errors.sum(1, keepdims=True) - errors
    unseen = errors[others.argmin(0), np.arange(errors.shape[1])].sum()
    return best, errors[best].sum() / total, unseen / total


def sweep(manager, descriptor, images, options, overrides, metric, output=None):
    """Try every combination of `options`, {name: values}, one pipeline in memory at a time."""
    import gc
    from .pipeline.settings import merge_settings
    names, trials, pipeline, built = sorted(options, key=lambda name: '.' not in name), [], None, None
    pages = [(path, json.loads(path.with_suffix('.json').read_text(encoding='utf-8')))
             for path in images if path.with_suffix('.json').exists()]
    if not pages:
        raise ValueError('A sweep needs annotated pages')
    base = {role: dict(values) for role, values in descriptor.parameters.items()}
    for values in itertools.product(*(options[name] for name in names)):
        trial = dict(zip(names, values))
        model = {name: value for name, value in trial.items() if '.' in name}
        if pipeline is None or model != built:
            pipeline = None
            gc.collect()
            descriptor.parameters = {role: dict(entries) for role, entries in base.items()}
            for name, value in model.items():
                role, parameter = name.split('.', 1)
                descriptor.parameters.setdefault(role, {})[parameter] = value
            pipeline, built = manager.build(descriptor), model
            if not pipeline.available:
                raise RuntimeError('Pipeline could not be loaded from local assets')
        settings = merge_settings(recommendations=pipeline.settings.values, request_layer={
            **overrides, **{name: value for name, value in trial.items() if '.' not in name}})
        start, reports = time.monotonic(), []
        for path, reference in pages:
            with Image.open(path) as opened:
                image = opened.convert('RGB')
            reports.append(evaluate_result(pipeline.run(image, settings=settings), image.size, reference))
        if reports[0].get(metric) is None:
            raise ValueError(f'This pipeline has no {metric} score')
        trials.append((trial, reports))
        scores = {key: round(sum(page[key]['errors'] for page in reports)
                             / max(1, sum(page[key]['reference_characters'] for page in reports)), 4)
                  for key in ('native_lines', 'regions') if reports[0].get(key)}
        print(json.dumps({**trial, **scores, 'seconds': round(time.monotonic() - start, 1)}, ensure_ascii=False), flush=True)
    best, cer, unseen = choose(trials, metric)
    summary = {'best': trials[best][0], 'metric': metric, 'cer': round(float(cer), 4),
               'cer_on_unseen_pages': round(float(unseen), 4)}
    print(json.dumps(summary, ensure_ascii=False))
    if output:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'sweep.json').write_text(json.dumps({**summary, 'trials': trials}, ensure_ascii=False, indent=1), encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--pipeline')
    parser.add_argument('--detector')
    parser.add_argument('--region-detector')
    parser.add_argument('--recognizer')
    parser.add_argument('--aligner', help='Character-box reader placing block text on lines (recognition_unit=block).')
    parser.add_argument('--masker', help='Text mask stage; add --set mask_crops=true to hide the artwork from the recognizer.')
    parser.add_argument('--engine')
    parser.add_argument('--paths', nargs='+')
    parser.add_argument('--hygiene-only', action='store_true', help='Never score sidecars as ground truth.')
    parser.add_argument('--output', type=Path, help='Write report, JSON OCR and original-coordinate overlay PNGs here.')
    parser.add_argument('--set', action='append', default=[], metavar='SETTING=VALUE')
    parser.add_argument('--model-param', action='append', default=[], metavar='ROLE.PARAMETER=VALUE')
    parser.add_argument('--sweep', action='append', default=[], metavar='NAME=V1,V2',
                        help='Try these values of a processing setting or ROLE.PARAMETER on annotated pages; repeat it to '
                             'try every combination. Reports the best one and how well such a choice does on unseen pages.')
    parser.add_argument('--metric', choices=['native_lines', 'regions'], default='native_lines', help='Score a sweep optimizes.')
    args = parser.parse_args(argv)
    from .config import Config
    from .pipeline_manager import PipelineDescriptor, PipelineManager
    from .pipeline.settings import merge_settings
    from .processing.output import _json_default

    manager = PipelineManager(configuration=Config(config_path=args.config))
    descriptor = manager.resolve(args.pipeline) if args.pipeline else PipelineDescriptor(
        'benchmark', detector=args.detector, recognizer=args.recognizer,
        unified=args.engine, region_detector=args.region_detector, aligner=args.aligner,
        masker=args.masker)
    if descriptor is None:
        parser.error('Unknown pipeline')
    for entry in args.model_param:
        key, separator, raw = entry.partition('=')
        role, dot, parameter = key.partition('.')
        if not separator or not dot:
            parser.error('--model-param requires role.parameter=value')
        descriptor.parameters.setdefault(role, {})[parameter] = parse_value(raw)
    overrides = {}
    for entry in args.set:
        key, separator, raw = entry.partition('=')
        if not separator:
            parser.error('--set requires setting=value')
        overrides[key] = parse_value(raw)
    images = find_test_data(args.paths)
    if not images:
        parser.error('No images found')
    if args.sweep:
        options = {}
        for entry in args.sweep:
            name, separator, raw = entry.partition('=')
            if not separator:
                parser.error('--sweep requires name=value,value')
            options[name] = [parse_value(value) for value in raw.split(',')]
        sweep(manager, descriptor, images, options, overrides, args.metric, args.output)
        return
    pipeline = manager.build(descriptor)
    if not pipeline.available:
        raise RuntimeError('Pipeline could not be loaded from local assets')
    settings = merge_settings(recommendations=pipeline.settings.values, request_layer=overrides)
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
