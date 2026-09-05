"""
Benchmark OCR pipeline configurations against ground truth annotations.

Ground truth format (mokuro JSON): one .json per image with `blocks`,
each block holding `lines` (text) and `lines_coords` (quads, pixel coords,
ordered clockwise starting top-left).

Usage:
    python -m neocr.benchmark --detector ctd --recognizer manga_ocr [paths...]
    python -m neocr.benchmark --engine ndlocrlite [paths...]

Defaults to the test_ocr directory shipped next to the repository root.
Scoring: per-image line-level character error rate (CER, after light
normalization) via greedy matching of predicted to ground truth lines, and
box IoU for matched lines. This is informative, not a gate: any pipeline
that produces output passes.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

from loguru import logger

from .pipeline.pipeline import build_pipeline
from .pipeline.data_types import OcrResult


def normalize_text(text: str) -> str:
    import re
    text = text.replace('…', '...')
    text = re.sub('[・.]{2,}', lambda x: (x.end() - x.start()) * '.', text)
    try:
        import jaconv
        text = jaconv.h2z(text, ascii=True, digit=True)
    except ImportError:
        pass
    text = re.sub(r'\s+', '', text)
    return text


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def flatten_result(result: OcrResult):
    """[(normalized_text, raw_text, bounding_box, is_fallback)] and fallback count."""
    lines = []
    fallback_count = 0
    if result.whole_image_texts:
        for text in result.whole_image_texts:
            if text.strip():
                lines.append((normalize_text(text), text, None, False))
        return lines, 0
    for p in result.paragraphs:
        is_fallback = bool((p.detection_metadata or {}).get('fallback'))
        for l in p.lines:
            text = l.text or ''.join(w.text for w in l.words)
            if text.strip():
                if is_fallback:
                    fallback_count += 1
                lines.append((normalize_text(text), text, l.bounding_box, is_fallback))
    return lines, fallback_count


def load_ground_truth(path: Path):
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as e:
        # tolerate hand-edited ground truth (e.g. a missing comma between blocks)
        text = path.read_text(encoding='utf-8')
        text = re.sub(r'\}\s*\{', '},\n{', text)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            logger.warning(f'{path.name}: malformed ground truth JSON ({e}); skipping file')
            return None, None, None
    gt_lines = []
    for block in data.get('blocks', []):
        for text, quad in zip(block.get('lines', []), block.get('lines_coords', [])):
            gt_lines.append({
                'text': normalize_text(text),
                'raw': text,
                'quad': quad,
                'vertical': block.get('vertical', False),
            })
    return data.get('img_width'), data.get('img_height'), gt_lines


def quad_iou(quad, box, img_width, img_height) -> Optional[float]:
    if box is None or quad is None:
        return None
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    gx1, gy1, gx2, gy2 = min(xs), min(ys), max(xs), max(ys)
    px1, px2 = box.left * img_width, box.right * img_width
    py1, py2 = box.top * img_height, box.bottom * img_height
    ix1, iy1 = max(gx1, px1), max(gy1, py1)
    ix2, iy2 = min(gx2, px2), min(gy2, py2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (gx2 - gx1) * (gy2 - gy1) + (px2 - px1) * (py2 - py1) - inter
    return inter / union if union > 0 else 0.0


def match_lines(pred_lines, gt_lines):
    """Greedy 1:1 matching by text similarity then distance."""
    candidates = []
    for pi, entry in enumerate(pred_lines):
        ptext = entry[0]
        for gi, gt in enumerate(gt_lines):
            if not ptext and not gt['text']:
                continue
            distance = levenshtein(ptext, gt['text'])
            max_len = max(len(ptext), len(gt['text']), 1)
            similarity = 1.0 - distance / max_len
            if similarity > 0.3:
                candidates.append((similarity, pi, gi))
    candidates.sort(reverse=True)
    used_p, used_g = set(), set()
    matches = []
    for similarity, pi, gi in candidates:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matches.append((pi, gi, similarity))
    return matches, used_p, used_g


def quad_box(quad):
    xs = [p[0] for p in quad]; ys = [p[1] for p in quad]
    return [min(xs), min(ys), max(xs), max(ys)]


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union


def match_boxes(pred_boxes, gt_boxes, thresh=0.3):
    used, ious = set(), []
    for g in gt_boxes:
        best, bi = 0.0, -1
        for i, p in enumerate(pred_boxes):
            v = box_iou(g, p)
            if v > best:
                best, bi = v, i
        if bi >= 0 and bi not in used and best > thresh:
            used.add(bi); ious.append(best)
    return len(ious), ious


def evaluate_hygiene(result, img_width: int, img_height: int) -> dict:
    """
    Output hygiene metrics (no ground truth needed):
    paragraph box overlaps, duplicated/near-duplicated text between
    overlapping paragraphs, and surviving tiny annotations.
    """
    paragraphs = []
    for p in result.paragraphs:
        b = p.bounding_box
        text = normalize_text(''.join((l.text or '') for l in p.lines))
        paragraphs.append({
            'box': [b.left * img_width, b.top * img_height, b.right * img_width, b.bottom * img_height],
            'text': text,
            'height': (b.bottom - b.top) * img_height,
            'lines': len(p.lines),
        })

    overlap_pairs = 0
    duplicate_pairs = 0
    dup_examples = []
    for i in range(len(paragraphs)):
        for j in range(i + 1, len(paragraphs)):
            v = box_iou(paragraphs[i]['box'], paragraphs[j]['box'])
            if v <= 0.1:
                continue
            a, b = paragraphs[i]['text'], paragraphs[j]['text']
            if not a or not b:
                continue
            overlap_pairs += 1
            shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
            common = _char_overlap(shorter, longer)
            if len(shorter) and common / len(shorter) >= 0.6:
                duplicate_pairs += 1
                if len(dup_examples) < 6:
                    dup_examples.append((shorter[:20], longer[:20]))

    heights = sorted(p['height'] for p in paragraphs if p['lines'])
    median_h = heights[len(heights) // 2] if heights else 0.0
    tiny = [p for p in paragraphs if median_h and p['height'] < 0.5 * median_h and len(p['text']) <= 8]
    return {
        'hygiene_overlap_pairs': overlap_pairs,
        'hygiene_duplicate_pairs': duplicate_pairs,
        'hygiene_dup_examples': dup_examples,
        'hygiene_tiny': len(tiny),
        'hygiene_tiny_texts': [p['text'] for p in tiny[:8]],
        'paragraphs': len(paragraphs),
    }


def _char_overlap(a: str, b: str) -> int:
    """Character multiset intersection size between two strings."""
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    return sum((ca & cb).values())


def evaluate_image(pipeline, image_path: Path, gt_path: Path):
    import pillow_jxl  # noqa: F401
    from PIL import Image
    try:
        import pillow_avif  # noqa: F401
    except ImportError:
        pass

    img = Image.open(image_path).convert('RGB')

    start = time.monotonic()
    ok, result = pipeline(img)
    elapsed = time.monotonic() - start
    if not ok:
        return {'error': result, 'elapsed': elapsed}

    if not gt_path.exists():
        hygiene = evaluate_hygiene(result, *img.size)
        hygiene['elapsed'] = elapsed
        return hygiene

    img_width, img_height, gt_lines = load_ground_truth(gt_path)
    if gt_lines is None:
        return {'error': 'invalid ground truth', 'elapsed': 0.0}
    gt_data_blocks = json.loads(gt_path.read_text(encoding='utf-8')).get('blocks', [])

    pred_lines, fallback_count = flatten_result(result)
    matches, used_p, used_g = match_lines(pred_lines, gt_lines)
    direct_lines = [pl for pl in pred_lines if not pl[3]]

    # paragraph/region-level correspondence vs GT blocks
    para_boxes = []
    for p in result.paragraphs:
        b = p.bounding_box
        para_boxes.append([b.left * img_width, b.top * img_height, b.right * img_width, b.bottom * img_height])
    gt_block_boxes = [b['box'] if isinstance(b.get('box'), list) else quad_box(b['lines_coords'][0]) if b.get('lines_coords') else None for b in gt_data_blocks]
    gt_block_boxes = [b for b in gt_block_boxes if b]
    para_matched, para_ious = match_boxes(para_boxes, gt_block_boxes)

    total_chars = sum(len(gt['text']) for gt in gt_lines) or 1
    total_distance = 0
    ious = []
    direct_ious = []
    for pi, gi, _similarity in matches:
        ptext, _praw, box = pred_lines[pi][0], pred_lines[pi][1], pred_lines[pi][2]
        gt = gt_lines[gi]
        total_distance += levenshtein(ptext, gt['text'])
        iou = quad_iou(gt['quad'], box, img_width, img_height)
        if iou is not None:
            ious.append(iou)
        if not pred_lines[pi][3]:
            direct_ious.append(iou)
    # unmatched ground truth lines count as full errors
    for gi in range(len(gt_lines)):
        if gi not in used_g:
            total_distance += len(gt_lines[gi]['text'])

    return {
        'elapsed': elapsed,
        'gt_lines': len(gt_lines),
        'pred_lines': len(pred_lines),
        'matched': len(matches),
        'cer': total_distance / total_chars,
        'line_recall': len(matches) / len(gt_lines) if gt_lines else 0.0,
        'precision': len(matches) / len(pred_lines) if pred_lines else 0.0,
        'mean_iou': sum(ious) / len(ious) if ious else None,
        'para_matched': para_matched,
        'gt_blocks': len(gt_block_boxes),
        'para_iou': sum(para_ious) / len(para_ious) if para_ious else None,
        'fallbacks': fallback_count,
        'direct_line_iou': (sum(d for d in direct_ious if d is not None) / len([d for d in direct_ious if d is not None])
                            if any(d is not None for d in direct_ious) else None),
    }


def find_test_data(paths: List[str]):
    if paths:
        candidates = [Path(p) for p in paths]
    else:
        candidates = [Path.cwd() / 'test_ocr']
    images = []
    for candidate in candidates:
        if candidate.is_dir():
            # a directory of volume subdirectories with .mokuro files: use every page
            mokuros = sorted(candidate.glob('*.mokuro'))
            if mokuros:
                for mokuro in mokuros:
                    vol_dir = mokuro.with_suffix('')
                    if vol_dir.is_dir():
                        images.extend(sorted(
                            p for p in vol_dir.iterdir()
                            if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.jxl', '.avif')
                        ))
                continue
            images.extend(sorted(
                p for p in candidate.iterdir()
                if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.jxl', '.avif')
            ))
        elif candidate.is_file():
            images.append(candidate)
    return images


_BENCHMARK_ONLY_ARGS = ('--region-detector', '--det', '--rec', '--paths')


def main():
    import sys as _sys
    argparser = argparse.ArgumentParser(prog='neocr-benchmark', description=__doc__)
    argparser.add_argument('--detector', type=str, help='Detector engine name')
    argparser.add_argument('--region-detector', type=str, help='Optional region detector (cascade, docs/specs/detector-cascades.md)')
    argparser.add_argument('--recognizer', type=str, help='Recognizer engine name')
    argparser.add_argument('--engine', type=str, help='Unified engine name (overrides detector/recognizer)')
    argparser.add_argument('--paths', nargs='*', default=None, help='Image files or a directory (default: ./test_ocr)')
    args, _unknown = argparser.parse_known_args()

    # strip benchmark-only flags before importing the main config (its
    # argparse runs at import and would reject them)
    argv = list(_sys.argv[1:])
    cleaned = []
    i = 0
    only_flags = set(_BENCHMARK_ONLY_ARGS)
    while i < len(argv):
        arg = argv[i]
        if arg in only_flags:
            i += 2
            continue
        if any(arg.startswith(f + '=') for f in only_flags):
            i += 1
            continue
        cleaned.append(arg)
        i += 1
    _sys.argv = [_sys.argv[0]] + cleaned

    from .config import config

    images = find_test_data(args.paths or [])
    if not images:
        logger.error('No test images with matching .json ground truth found')
        sys.exit(1)

    pipeline = build_pipeline(args.detector, args.recognizer, args.engine, config.get_engine,
                              language=config.get_general('language'),
                              region_detector_name=args.region_detector)
    if pipeline is None or not pipeline.available:
        logger.error('Requested pipeline is not available')
        sys.exit(1)

    logger.info(f'Benchmarking {pipeline.readable_name} on {len(images)} image(s)')
    results = []
    hygiene_results = []
    for image_path in images:
        gt_path = image_path.with_suffix('.json')
        result = evaluate_image(pipeline, image_path, gt_path)
        if 'error' in result:
            logger.warning(f'{image_path.name}: pipeline error: {result["error"]}')
            continue
        if not gt_path.exists():
            hygiene_results.append(result)
            logger.info(
                f'{image_path.parent.name}/{image_path.name}: paragraphs {result["paragraphs"]} '
                f'| overlaps {result["hygiene_overlap_pairs"]} | duplicates {result["hygiene_duplicate_pairs"]} '
                f'| tiny {result["hygiene_tiny"]} {result["hygiene_tiny_texts"][:4]}'
            )
            continue
        results.append(result)
        logger.info(
            f'{image_path.name}: CER {result["cer"]:.3f} | blocks {result["para_matched"]}/{result["gt_blocks"]} '
            f'(para IoU {result["para_iou"]:.2f}) | lines {result["matched"]}/{result["gt_lines"]} '
            f'(IoU {result["mean_iou"]:.2f}) | precision {result["precision"]:.2f}'
        )

    if results:
        n = len(results)
        cer = sum(r['cer'] for r in results) / n
        recall = sum(r['line_recall'] for r in results) / n
        precision = sum(r['precision'] for r in results) / n
        elapsed = sum(r['elapsed'] for r in results) / n
        ious = [r.get('direct_line_iou') for r in results if r.get('direct_line_iou') is not None]
        fallbacks = sum(r.get('fallbacks', 0) for r in results)
        para_ious = [r['para_iou'] for r in results if r.get('para_iou') is not None]
        para_match = sum(r['para_matched'] for r in results)
        gt_blocks = sum(r['gt_blocks'] for r in results)
        logger.info(f'== {pipeline.readable_name}: mean CER {cer:.3f} | line recall {recall:.2f} | precision {precision:.2f} '
                    f'| line IoU {sum(ious)/len(ious) if ious else float("nan"):.2f} | fallbacks {fallbacks} '
                    f'| blocks {para_match}/{gt_blocks} (para IoU {sum(para_ious)/len(para_ious) if para_ious else float("nan"):.2f}) '
                    f'| {elapsed:.2f}s/image')

    if hygiene_results:
        n = len(hygiene_results)
        overlaps = sum(r['hygiene_overlap_pairs'] for r in hygiene_results)
        dups = sum(r['hygiene_duplicate_pairs'] for r in hygiene_results)
        dup_examples = [ex for r in hygiene_results for ex in r['hygiene_dup_examples']][:4]
        tiny = sum(r['hygiene_tiny'] for r in hygiene_results)
        elapsed = sum(r['elapsed'] for r in hygiene_results) / n
        logger.info(f'== hygiene: {n} pages | overlap pairs {overlaps} | duplicate pairs {dups} '
                    f'| tiny annotations {tiny} | {elapsed:.1f}s/page')
        for shorter, longer in dup_examples:
            logger.info(f'   dup: {shorter!r} vs {longer!r}')


if __name__ == '__main__':
    main()
