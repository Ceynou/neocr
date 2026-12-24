"""Conservative, geometry-aware OCR cleanup shared by every output format."""

import re
from difflib import SequenceMatcher

from .geometry import area, intersection, overlap
from .settings import normalize_text

_KANA = re.compile(r'[\u3041-\u3096\u30a1-\u30fa\u30fc]')
_KANJI = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]')
_KATAKANA = re.compile(r'[\u30a0-\u30ff]')


def _ruby_text(text):
    """Chimahon's hybrid filter (PR #41) content rules: never kanji; Latin only beside
    katakana; digits only beside katakana or Latin. Ruby must also contain kana here,
    so lone punctuation boxes are never taken for ruby."""
    if not text or _KANJI.search(text) or not _KANA.search(text):
        return False
    latin, katakana = re.search('[A-Za-z]', text), _KATAKANA.search(text)
    if latin and not katakana:
        return False
    return not (re.search('[0-9]', text) and not katakana and not latin)


def _ruby_position(a, b):
    """Whether pixel rectangle `a` hugs the right of vertical body text `b`, or the top of
    horizontal body text, within 30% of the body thickness (Chimahon's hybrid filter)."""
    limit = 0.30 * min(b[2] - b[0], b[3] - b[1])
    x_shared = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y_shared = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    x_gap = 0 if x_shared > 0 else min(abs(a[0] - b[2]), abs(a[2] - b[0]))
    y_gap = 0 if y_shared > 0 else min(abs(a[1] - b[3]), abs(a[3] - b[1]))
    beside = x_gap < limit and y_shared / max(min(a[3] - a[1], b[3] - b[1]), 1e-3) > 0.05
    above = y_gap < limit and x_shared / max(min(a[2] - a[0], b[2] - b[0]), 1e-3) > 0.05
    right = beside and (b[0] + b[2]) < (a[0] + a[2])
    top = above and (b[1] + b[3]) > (a[1] + a[3])
    width, height = b[2] - b[0], b[3] - b[1]
    if height > 1.2 * width:
        return right
    if width > 1.2 * height:
        return top
    return right or top


def process_result(result, settings):
    from .utils import merge_bounding_boxes
    lines = [line for p in result.paragraphs for line in p.lines]
    removed = set()
    reasons = {}
    width, height = result.image_properties.width, result.image_properties.height

    def rect(line):
        b = line.bounding_box
        return b.left * width, b.top * height, b.right * width, b.bottom * height

    # Normalize each structured text value, not a concatenated display string.
    for line in lines:
        if line.raw_text is None:
            if line.text is not None:
                line.raw_text = line.text
            else:
                parts = []
                for index, word in enumerate(line.words):
                    parts.append(word.text)
                    if index < len(line.words) - 1:
                        parts.append(word.separator if word.separator is not None else ' ')
                line.raw_text = ''.join(parts)
        line.text = normalize_text(line.raw_text, settings)
        for word in line.words:
            word.text = normalize_text(word.text, settings)
        if settings.text_orientation != 'auto':
            line.writing_direction = 'TOP_TO_BOTTOM' if settings.text_orientation == 'vertical' else 'LEFT_TO_RIGHT'
            line.metadata['orientation_source'] = 'pipeline'

    if settings.min_line_confidence > 0:
        for index, line in enumerate(lines):
            if line.confidence is not None and line.confidence < settings.min_line_confidence:
                removed.add(index)
                reasons[index] = 'low confidence'

    if settings.deduplicate:
        # Most reliable read first. Region reads must never swallow genuine
        # line geometry, even if their output happens to contain more words.
        ranked = sorted(range(len(lines)), key=lambda i: (
            bool(lines[i].metadata.get('fallback')),
            -(lines[i].confidence if lines[i].confidence is not None else 0), i,
        ))
        accepted = []
        for index in ranked:
            if index in removed:
                continue
            line = lines[index]
            text = re.sub(r'\s+', '', line.text or '')
            if not text:
                accepted.append(index)
                continue
            for previous in accepted:
                other = lines[previous]
                if line.granularity != other.granularity or overlap(rect(line), rect(other)) < 0.85:
                    continue
                other_text = re.sub(r'\s+', '', other.text or '')
                if SequenceMatcher(None, text, other_text, autojunk=False).ratio() >= 0.96:
                    removed.add(index)
                    reasons[index] = 'duplicate'
                    break
            else:
                accepted.append(index)

    if settings.furigana_filter and settings.language.startswith('ja'):
        for index, line in enumerate(lines):
            if index in removed or line.granularity != 'line' or not _ruby_text(line.text):
                continue
            a = rect(line)
            thickness = min(a[2] - a[0], a[3] - a[1])
            for parent_index, parent in enumerate(lines):
                if parent_index == index or parent_index in removed or parent.granularity != 'line':
                    continue
                if not _KANJI.search(parent.text or ''):
                    continue
                container, parent_container = line.metadata.get('parent_region_id'), parent.metadata.get('parent_region_id')
                if container and parent_container and container != parent_container:
                    continue
                b = rect(parent)
                if 0 < thickness <= 0.75 * min(b[2] - b[0], b[3] - b[1]) and _ruby_position(a, b):
                    removed.add(index)
                    reasons[index] = 'ruby'
                    break

    for index in removed:
        line = lines[index]
        result.diagnostics.append({'reason': reasons[index], 'region_ids': line.region_ids, 'raw_text': line.raw_text})
        for region in result.layout_regions:
            if region.id in line.region_ids:
                region.metadata['disposition'] = reasons[index]

    remove_ids = {id(lines[index]) for index in removed}
    for paragraph in result.paragraphs:
        paragraph.lines = [line for line in paragraph.lines if id(line) not in remove_ids]
        if paragraph.lines and all(line.granularity == 'line' for line in paragraph.lines):
            paragraph.bounding_box = merge_bounding_boxes(paragraph.lines)
        directions = {line.writing_direction for line in paragraph.lines}
        paragraph.writing_direction = next(iter(directions)) if len(directions) == 1 else None
        if settings.reorder_text and all(line.granularity == 'line' for line in paragraph.lines):
            if paragraph.writing_direction == 'TOP_TO_BOTTOM':
                paragraph.lines.sort(key=lambda line: (-line.bounding_box.center_x, line.bounding_box.top))
            elif paragraph.writing_direction == 'LEFT_TO_RIGHT':
                paragraph.lines.sort(key=lambda line: (line.bounding_box.top, line.bounding_box.left))
    result.paragraphs = [paragraph for paragraph in result.paragraphs if paragraph.lines]
    if settings.merge_close_paragraphs:
        grouped = []
        for paragraph in result.paragraphs:
            if any(line.granularity != 'line' for line in paragraph.lines):
                grouped.append(paragraph)
                continue
            direction = paragraph.writing_direction
            parents = {line.metadata.get('parent_region_id') for line in paragraph.lines}
            for other in grouped:
                if other.writing_direction != direction or direction not in ('TOP_TO_BOTTOM', 'LEFT_TO_RIGHT'):
                    continue
                if any(line.granularity != 'line' for line in other.lines):
                    continue
                if parents != {line.metadata.get('parent_region_id') for line in other.lines}:
                    continue
                vertical = direction == 'TOP_TO_BOTTOM'
                a = rect(paragraph)
                b = rect(other)
                thicknesses = [(r[2]-r[0]) if vertical else (r[3]-r[1]) for r in
                               [rect(line) for line in paragraph.lines + other.lines]]
                if min(thicknesses) <= 0 or max(thicknesses) > 1.5 * min(thicknesses):
                    continue
                gap = max(a[0], b[0])-min(a[2], b[2]) if vertical else max(a[1], b[1])-min(a[3], b[3])
                alignment = abs(a[1]-b[1]) if vertical else abs(a[0]-b[0])
                if settings.support_center_aligned_text and not vertical:
                    alignment = min(alignment, abs((a[0]+a[2]-b[0]-b[2])/2))
                if not 0 <= gap <= max(thicknesses) or alignment > max(thicknesses):
                    continue
                other.lines.extend(paragraph.lines)
                other.lines.sort(key=lambda line: (-line.bounding_box.center_x, line.bounding_box.top)
                                 if vertical else (line.bounding_box.top, line.bounding_box.left))
                other.bounding_box = merge_bounding_boxes(other.lines)
                other.region_ids = list(dict.fromkeys(other.region_ids + paragraph.region_ids))
                if 'paragraph grouping' not in result.engine_capabilities.inferred:
                    result.engine_capabilities.inferred.append('paragraph grouping')
                break
            else:
                grouped.append(paragraph)
        result.paragraphs = grouped
    if result.whole_image_texts:
        result.whole_image_texts = [normalize_text(text, settings) for text in result.whole_image_texts]
    return result
