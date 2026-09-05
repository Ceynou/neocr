"""
Pipeline assembly: pair any detector with any recognizer, or run a unified
engine end-to-end.

The OcrPipeline is what the rest of the application calls. It normalizes
the legacy (bool, data) calling convention, performs generic crop
preprocessing (contact/uniform padding), maps recognizer-local symbol and
word boxes into global normalized coordinates, and groups detections into
lines/paragraphs using the detector's grouping hints when available.
"""

import inspect
from typing import List, Optional

from loguru import logger
from PIL import Image

from .data_types import (
    BoundingBox,
    DetectionData,
    EngineCapabilities,
    ImageProperties,
    Line,
    OcrResult,
    Paragraph,
    Symbol,
    Word,
    RecognitionData,
)
from .settings import Settings, LAYERABLE_DEFAULTS, merge_settings, model_settings_layer
from .utils import contact_pad_boxes, input_to_pil_image, merge_bounding_boxes


class OcrPipeline:
    """
    A runnable OCR configuration.

    Either `unified` is set (single-pass engine) or a `detector` +
    `recognizer` pair (two-step crop pipeline). With only a recognizer,
    the full image is passed as a single crop.
    """

    def __init__(self, detector=None, recognizer=None, unified=None, language: str = 'ja',
                 name_override: Optional[str] = None, settings: Optional[Settings] = None,
                 model_layers: Optional[List[dict]] = None, region_detector=None):
        self.detector = detector
        self.recognizer = recognizer
        self.unified = unified
        self.region_detector = region_detector
        self.language = language
        self.model_layers = model_layers or []
        self.settings = settings or merge_settings({'language': language}, model_layers=self.model_layers)

        if unified is not None:
            self.name = name_override or unified.name
            self.readable_name = unified.readable_name
            self.local = unified.local
            self.threading_support = unified.threading_support
            self.capabilities = unified.capabilities
            self.available = unified.available
        else:
            if region_detector is not None:
                self._validate_cascade(region_detector, detector)
                self.name = name_override or '+'.join(n for n in (
                    region_detector.name, detector.name if detector else None,
                    recognizer.name if recognizer else None) if n)
                self.readable_name = f'{region_detector.readable_name} → ' + (f'{detector.readable_name} + {recognizer.readable_name}' if detector else recognizer.readable_name)
                self.local = all(e.local for e in (region_detector, detector, recognizer) if e is not None)
                self.threading_support = all(e.threading_support for e in (region_detector, detector, recognizer) if e is not None)
                self.capabilities = self._cascade_capabilities(region_detector, detector, recognizer)
                self.available = bool((detector is None or detector.available) and (recognizer is not None and recognizer.available) and region_detector.available)
                self.region_metadata = {}
            else:
                det_name = detector.readable_name if detector else 'full image'
                rec_name = recognizer.readable_name if recognizer else 'no recognizer'
                self.name = name_override or '+'.join(n for n in (
                    (detector.name if detector else None),
                    (recognizer.name if recognizer else None),
                ) if n)
                self.readable_name = f'{det_name} + {rec_name}'
                self.local = all(e.local for e in (detector, recognizer) if e is not None)
                self.threading_support = all(e.threading_support for e in (detector, recognizer) if e is not None)
                self.capabilities = self._merged_capabilities(detector, recognizer)
                self.available = bool((detector is None or detector.available) and (recognizer is not None and recognizer.available))

    @staticmethod
    def _paragraph_text(p) -> str:
        import re
        text = ''.join((l.text or '') for l in p.lines)
        text = text.replace('…', '...')
        text = re.sub('[・.]{2,}', lambda x: (x.end() - x.start()) * '.', text)
        return re.sub(r'\s+', '', text)

    def _dedup_paragraphs_text(self, result: OcrResult):
        """
        Text-aware paragraph dedup (cascade output hygiene): for
        overlapping paragraphs whose texts largely share characters, keep
        the longer (more complete) read and drop the shorter one —
        typically whole-block fallbacks vs fragmented line reads.
        """
        from collections import Counter

        paras = result.paragraphs
        removed = set()
        for i in range(len(paras)):
            if i in removed:
                continue
            for j in range(i + 1, len(paras)):
                if j in removed:
                    continue
                b1, b2 = paras[i].bounding_box, paras[j].bounding_box
                ix = max(0.0, min(b1.right, b2.right) - max(b1.left, b2.left))
                iy = max(0.0, min(b1.bottom, b2.bottom) - max(b1.top, b2.top))
                inter = ix * iy
                if inter <= 0:
                    continue
                smaller = min(b1.width * b1.height, b2.width * b2.height)
                if inter / max(smaller, 1e-9) < 0.15:
                    continue
                t1, t2 = self._paragraph_text(paras[i]), self._paragraph_text(paras[j])
                if not t1 or not t2:
                    continue
                shorter_i = i if len(t1) <= len(t2) else j
                longer_i = j if shorter_i == i else i
                shorter, longer = (t1, t2) if shorter_i == i else (t2, t1)
                common = sum((Counter(shorter) & Counter(longer)).values())
                if not shorter or common / len(shorter) < 0.6:
                    continue
                if len(longer) > len(shorter):
                    removed.add(shorter_i)
                elif len(longer) >= 0.8 * len(shorter):
                    # near-identical reads of the same text: keep the
                    # non-fallback one; otherwise keep the first
                    fb_i = (i if (paras[i].detection_metadata or {}).get('fallback') else None)
                    fb_j = (j if (paras[j].detection_metadata or {}).get('fallback') else None)
                    if fb_i is not None:
                        removed.add(i)
                    elif fb_j is not None:
                        removed.add(j)
                    else:
                        removed.add(j)
        if removed:
            result.paragraphs = [p for k, p in enumerate(paras) if k not in removed]
            logger.debug(f'Text dedup removed {len(removed)} overlapping paragraph(s)')

    def _filter_standalone_annotations(self, result: OcrResult):
        """
        Drop standalone furigana/tiny annotation paragraphs that the
        reorder-based furigana filter cannot see (no larger sibling in the
        same paragraph): tiny height relative to the page median line
        height and very short text. Gated by the furigana_filter setting.
        """
        if not self.settings.furigana_filter:
            return
        heights = sorted(
            (l.bounding_box.height or 0) * (result.image_properties.height or 1)
            for p in result.paragraphs for l in p.lines
        )
        if not heights:
            return
        median_h = heights[len(heights) // 2]
        if median_h <= 0:
            return
        kept = []
        removed = 0
        for p in result.paragraphs:
            text = self._paragraph_text(p)
            para_h = max(((l.bounding_box.height or 0) for l in p.lines), default=0) * (result.image_properties.height or 1)
            if para_h < 0.45 * median_h and len(text) <= 4:
                removed += 1
                continue
            kept.append(p)
        if removed:
            result.paragraphs = kept
            logger.debug(f'Annotation filter removed {removed} tiny paragraph(s)')

    @staticmethod
    def _validate_cascade(region_detector, detector):
        if detector is None:
            raise ValueError('region_detector requires a line detector (docs/specs/detector-cascades.md §1)')
        if getattr(region_detector, 'detection_granularity', 'line') != 'region':
            logger.warning(f'{region_detector.readable_name} is a line-level detector; using it as region detector wastes its line output')
        if getattr(detector, 'detection_granularity', 'line') == 'region':
            raise ValueError(f'{detector.readable_name} is a region-level detector and cannot serve as the line detector in a cascade')

    @staticmethod
    def _cascade_capabilities(region_detector, detector, recognizer) -> EngineCapabilities:
        rec_caps = recognizer.capabilities if recognizer is not None else None
        det_caps = detector.capabilities if detector is not None else None
        reg_caps = region_detector.capabilities
        return EngineCapabilities(
            symbols=rec_caps.symbols if rec_caps else False,
            symbol_bounding_boxes=(rec_caps.symbol_bounding_boxes and det_caps.line_bounding_boxes) if rec_caps and det_caps else False,
            words=rec_caps.words if rec_caps else False,
            word_bounding_boxes=(rec_caps.word_bounding_boxes and det_caps.line_bounding_boxes) if rec_caps and det_caps else False,
            lines=(det_caps.lines or (rec_caps.lines if rec_caps else False)) if det_caps else (rec_caps.lines if rec_caps else False),
            line_bounding_boxes=det_caps.line_bounding_boxes if det_caps else False,
            paragraphs=True,
            paragraph_bounding_boxes=True,
            masks=reg_caps.masks or (det_caps.masks if det_caps else False),
            classes=reg_caps.classes,
            detection_confidence=reg_caps.detection_confidence or (det_caps.detection_confidence if det_caps else False),
            recognition_confidence=rec_caps.recognition_confidence if rec_caps else False,
        )

    def _run_cascade(self, img: Image.Image) -> 'OcrDetectionResult':
        """
        Region + line cascade via full-image assignment
        (docs/specs/detector-cascades.md §2, assignment variant):

        1. region detector on the full image (boxes optionally shrunk
           toward their center by `region_shrink`);
        2. line detector on the full image at its native scale;
        3. each line is assigned to the region containing most of its
           area (>= 50%); lines outside every region are dropped;
        4. regions without lines fall back to a whole-region detection.

        Running the line detector once on the full image keeps its
        native quality (region crops re-scale the input and fragment
        lines); regions act as gates and paragraph groups.
        """
        from .data_types import ImageProperties, OcrDetectionResult

        width, height = img.size
        region_result = self.region_detector.detect_bboxes(img)
        regions = region_result.detections
        if not regions:
            return OcrDetectionResult(image_properties=ImageProperties(width=width, height=height), detections=[])

        shrink = self.settings.region_shrink
        region_boxes = []
        for d in regions:
            xs = [p[0] for p in d.polygon] if d.polygon else [d.bounding_box.left * width, d.bounding_box.right * width]
            ys = [p[1] for p in d.polygon] if d.polygon else [d.bounding_box.top * height, d.bounding_box.bottom * height]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            if shrink != 1.0:
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                w, h = (x2 - x1) * shrink, (y2 - y1) * shrink
                x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            region_boxes.append([x1, y1, x2, y2])

        line_result = self.detector.detect_bboxes(img) if self.detector is not None else None
        lines = line_result.detections if line_result is not None else []

        def line_box(d):
            if d.polygon:
                xs = [p[0] for p in d.polygon]
                ys = [p[1] for p in d.polygon]
                return min(xs), min(ys), max(xs), max(ys)
            b = d.bounding_box
            return b.left * width, b.top * height, b.right * width, b.bottom * height

        detections = []
        assigned_counts = [0] * len(region_boxes)
        assigned_area = [0.0] * len(region_boxes)
        for d in lines:
            lx1, ly1, lx2, ly2 = line_box(d)
            line_area = max(1e-9, (lx2 - lx1) * (ly2 - ly1))
            best_region, best_cover = -1, 0.0
            for i, (rx1, ry1, rx2, ry2) in enumerate(region_boxes):
                ix = max(0.0, min(lx2, rx2) - max(lx1, rx1))
                iy = max(0.0, min(ly2, ry2) - max(ly1, ry1))
                cover = ix * iy / line_area
                if cover > best_cover:
                    best_cover, best_region = cover, i
            if best_region < 0 or best_cover < 0.5:
                continue  # orphan line: outside every region
            assigned_counts[best_region] += 1
            rx1, ry1, rx2, ry2 = region_boxes[best_region]
            ix = max(0.0, min(lx2, rx2) - max(lx1, rx1))
            iy = max(0.0, min(ly2, ry2) - max(ly1, ry1))
            assigned_area[best_region] += ix * iy
            det = DetectionData(
                bounding_box=d.bounding_box,
                polygon=d.polygon,
                confidence=d.confidence,
                group_id=best_region,
                line_id=d.line_id if d.line_id is not None else d.group_id,
                is_vertical=d.is_vertical,
                crop=d.crop,
                metadata={**(d.metadata or {}), 'subgroup': d.group_id},
            )
            detections.append(det)

        fallback_min_conf = self.settings.region_fallback_min_conf
        # fallback candidates: unassigned regions not already covered by
        # assigned-line text, above the confidence gate, highest conf first
        candidates = []
        for i, (region, (x1, y1, x2, y2)) in enumerate(zip(regions, region_boxes)):
            if assigned_counts[i] > 0:
                continue
            if region.confidence is not None and region.confidence < fallback_min_conf:
                continue
            region_area = max(1e-9, (x2 - x1) * (y2 - y1))
            if assigned_area[i] / region_area >= self.settings.region_fallback_coverage:
                continue  # text already read via assigned lines
            candidates.append((region.confidence or 0.0, i, region, (x1, y1, x2, y2)))
        candidates.sort(key=lambda c: -c[0])
        kept_fallbacks = []
        for conf, i, region, (x1, y1, x2, y2) in candidates:
            duplicate = False
            for _, _, _, (kx1, ky1, kx2, ky2) in kept_fallbacks:
                ix = max(0.0, min(x2, kx2) - max(x1, kx1))
                iy = max(0.0, min(y2, ky2) - max(y1, ky1))
                inter = ix * iy
                if inter <= 0:
                    continue
                smaller = min((x2 - x1) * (y2 - y1), (kx2 - kx1) * (ky2 - ky1))
                if inter / smaller > self.settings.region_fallback_overlap:
                    duplicate = True
                    break
            if duplicate:
                continue
            kept_fallbacks.append((conf, i, region, (x1, y1, x2, y2)))
        self._fallback_groups = {i for _, i, _, _ in kept_fallbacks}
        for conf, i, region, (x1, y1, x2, y2) in kept_fallbacks:
            detections.append(DetectionData(
                bounding_box=region.bounding_box,
                polygon=[[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]],
                class_label=region.class_label,
                class_index=region.class_index,
                confidence=region.confidence,
                group_id=i,
                is_vertical=region.is_vertical,
                metadata={'empty_region': True},
            ))

        self.region_metadata = {
            i: {'class_label': d.class_label, 'class_index': d.class_index,
                'confidence': d.confidence, 'polygon': d.polygon}
            for i, d in enumerate(regions)
        }
        return OcrDetectionResult(
            image_properties=ImageProperties(width=width, height=height),
            detections=detections,
        )

    @staticmethod
    def _clamp_polygon(polygon, x1, y1, x2, y2):
        return [[min(max(px, x1), x2), min(max(py, y1), y2)] for px, py in polygon]

    @staticmethod
    def _merged_capabilities(detector, recognizer) -> EngineCapabilities:
        det_caps = detector.capabilities if detector is not None else None
        rec_caps = recognizer.capabilities if recognizer is not None else None
        if det_caps is None and rec_caps is None:
            return EngineCapabilities(
                symbols=False, symbol_bounding_boxes=False, words=False, word_bounding_boxes=False,
                lines=False, line_bounding_boxes=False, paragraphs=False, paragraph_bounding_boxes=False)
        if det_caps is None:
            return rec_caps
        if rec_caps is None:
            return det_caps
        return EngineCapabilities(
            symbols=rec_caps.symbols,
            symbol_bounding_boxes=rec_caps.symbol_bounding_boxes and det_caps.line_bounding_boxes,
            words=rec_caps.words,
            word_bounding_boxes=rec_caps.word_bounding_boxes and det_caps.line_bounding_boxes,
            lines=det_caps.lines or rec_caps.lines,
            line_bounding_boxes=det_caps.line_bounding_boxes,
            paragraphs=det_caps.paragraphs,
            paragraph_bounding_boxes=det_caps.paragraph_bounding_boxes,
            masks=det_caps.masks,
            classes=det_caps.classes,
            detection_confidence=det_caps.detection_confidence,
            recognition_confidence=rec_caps.recognition_confidence,
        )

    def __call__(self, img) -> tuple:
        """Legacy-compatible entry point: returns (True, OcrResult|list) or (False, error)."""
        try:
            if self.unified is not None:
                result = self.unified.read_full_image(img)
                return (True, result)
            return (True, self.run(img))
        except RuntimeError as e:
            return (False, str(e))
        except Exception as e:
            logger.opt(exception=True).debug(f'Pipeline {self.name} failed: {e}')
            return (False, str(e))

    # ------------------------------------------------------------------

    def run(self, image) -> OcrResult:
        """Detect -> crop -> recognize -> assemble."""
        img, is_path = input_to_pil_image(image)
        if not img:
            raise RuntimeError('Invalid image provided')
        try:
            trim_offset = None
            original_size = img.size
            if self.settings.trim_margins:
                from .trim import trim_bbox, trim_image
                bbox = trim_bbox(img, self.settings.trim_threshold)
                if bbox is not None:
                    trim_offset = (bbox[0], bbox[1])
                    trimmed_size = (bbox[2] - bbox[0], bbox[3] - bbox[1])
                    img = trim_image(img, self.settings.trim_threshold)
                else:
                    trimmed_size = original_size
            else:
                trimmed_size = original_size
            if self.detector is None:
                return self._recognize_whole_image(img)
            if self.region_detector is not None:
                detection_result = self._run_cascade(img)
            else:
                detection_result = self.detector.detect_bboxes(img)
            detections = self._sort_detections(detection_result.detections)
            detection_result.detections = detections
            # crops and recognition run in the trimmed frame
            crops = self._make_crops(img, detections)
            if not detections:
                if trim_offset is not None:
                    self._untrim(detection_result, trim_offset, trimmed_size, original_size)
                return OcrResult(
                    image_properties=detection_result.image_properties,
                    engine_capabilities=self.capabilities,
                    paragraphs=[],
                )
            text_result = self.recognizer.recognize_texts(img, crops, detections)
            # geometry maps back to the original frame only for assembly/output
            if trim_offset is not None:
                self._untrim(detection_result, trim_offset, trimmed_size, original_size)
            assembled = self._assemble(detection_result, text_result.results)
            self._dedup_paragraphs_text(assembled)
            self._filter_standalone_annotations(assembled)
            return assembled
        finally:
            if is_path:
                img.close()

    def _untrim(self, detection_result, offset, trimmed_size, original_size):
        """Map normalized trimmed-frame coordinates back to the original frame."""
        ox, oy = offset
        tw, th = trimmed_size
        ow, oh = original_size
        for d in detection_result.detections:
            b = d.bounding_box
            cx_px = b.center_x * tw + ox
            cy_px = b.center_y * th + oy
            d.bounding_box = BoundingBox(
                center_x=cx_px / ow, center_y=cy_px / oh,
                width=b.width * tw / ow, height=b.height * th / oh,
                rotation_z=b.rotation_z)
            if d.polygon:
                d.polygon = [[px * tw + ox, py * th + oy] for px, py in d.polygon]
        detection_result.image_properties.width = int(ow)
        detection_result.image_properties.height = int(oh)
        for meta in getattr(self, 'region_metadata', {}).values():
            if meta.get('polygon'):
                meta['polygon'] = [[px + ox, py + oy] for px, py in meta['polygon']]

    def _recognize_whole_image(self, img: Image.Image) -> OcrResult:
        text_result = self.recognizer.recognize_texts(img, [img])
        result = OcrResult(
            image_properties=ImageProperties(width=img.size[0], height=img.size[1]),
            engine_capabilities=self.capabilities,
            paragraphs=[],
        )
        # whole-image recognition has no coordinates: mimic the legacy
        # non-coordinate engines by exposing the raw text list
        result.whole_image_texts = [r.text for r in text_result.results]
        return result

    def _sort_detections(self, detections: List[DetectionData]) -> List[DetectionData]:
        def sort_key(d: DetectionData):
            group = d.group_id if d.group_id is not None else 10 ** 9
            line = d.line_id if d.line_id is not None else 10 ** 9
            return (d.reading_order if d.reading_order is not None else 10 ** 9, group, line, d.bounding_box.top, d.bounding_box.left)
        return sorted(detections, key=sort_key)

    def _make_crops(self, img: Image.Image, detections: List[DetectionData]) -> List[Image.Image]:
        crops = []
        polys = [d.polygon for d in detections]
        pad_mode = self.settings.crop_padding_mode
        pad_ratio = self.settings.crop_padding_ratio
        # fallback (whole-region) detections crop their region box raw:
        # region boxes are already generous and padding feeds overcropping
        pad_eligible = [i for i, d in enumerate(detections)
                        if not (d.metadata or {}).get('empty_region')]
        padded = None
        if pad_mode != 'none' and pad_eligible and all(polys[i] is not None for i in pad_eligible):
            xyxys = []
            for i in pad_eligible:
                p = polys[i]
                xs = [pt[0] for pt in p]
                ys = [pt[1] for pt in p]
                xyxys.append([min(xs), min(ys), max(xs), max(ys)])
            if pad_mode == 'contact':
                padded_boxes = contact_pad_boxes(xyxys, img.size[0], img.size[1], pad_ratio)
            else:
                padded_boxes = []
                for (x1, y1, x2, y2) in xyxys:
                    pad = min(x2 - x1, y2 - y1) * pad_ratio
                    padded_boxes.append([max(0, x1 - pad), max(0, y1 - pad), min(img.size[0], x2 + pad), min(img.size[1], y2 + pad)])
            padded = dict(zip(pad_eligible, padded_boxes))

        for i, d in enumerate(detections):
            if d.crop is not None:
                import numpy as np
                crops.append(Image.fromarray(d.crop[:, :, :3] if d.crop.ndim == 3 else d.crop))
                continue
            if padded is not None and i in padded:
                x1, y1, x2, y2 = [int(v) for v in padded[i]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img.size[0], x2), min(img.size[1], y2)
                if x2 > x1 and y2 > y1:
                    crops.append(img.crop((x1, y1, x2, y2)))
                    continue
            xs = [pt[0] for pt in d.polygon] if d.polygon else [d.bounding_box.left * img.size[0], d.bounding_box.right * img.size[0]]
            ys = [pt[1] for pt in d.polygon] if d.polygon else [d.bounding_box.top * img.size[1], d.bounding_box.bottom * img.size[1]]
            crops.append(img.crop((max(0, min(xs)), max(0, min(ys)), min(img.size[0], max(xs)), min(img.size[1], max(ys)))))
        return crops

    def _assemble(self, detection_result, recognitions: List[RecognitionData]) -> OcrResult:
        img_w = detection_result.image_properties.width
        img_h = detection_result.image_properties.height

        # group detections: one line per (group_id, line_id), paragraphs by group_id
        lines_by_key = {}
        paragraph_key = {}
        for i, (detection, rec) in enumerate(zip(detection_result.detections, recognitions)):
            # drop empty-region fallbacks whose recognition found no text
            if (detection.metadata or {}).get('empty_region') and not rec.text.strip():
                continue
            group = detection.group_id if detection.group_id is not None else 10 ** 9 + i
            line = detection.line_id if detection.line_id is not None else i
            key = (group, line)
            paragraph_key[key] = group
            lines_by_key.setdefault(key, []).append((i, detection, rec))

        paragraphs = []
        para_groups = {}
        for key, entries in lines_by_key.items():
            words = []
            symbols = []
            line_text_parts = []
            writing_direction = None
            for i, detection, rec in entries:
                line_text_parts.append(rec.text)
                if rec.is_vertical is not None:
                    writing_direction = 'TOP_TO_BOTTOM' if rec.is_vertical else 'LEFT_TO_RIGHT'
                # map crop-local symbol boxes to global normalized coords
                offset_x = offset_y = 0.0
                if detection.polygon:
                    offset_x = min(p[0] for p in detection.polygon)
                    offset_y = min(p[1] for p in detection.polygon)
                for sym in (rec.symbols or []):
                    box = sym.bounding_box
                    symbols.append(Symbol(
                        text=sym.text,
                        bounding_box=BoundingBox(
                            center_x=(box.center_x + offset_x) / img_w if img_w else 0,
                            center_y=(box.center_y + offset_y) / img_h if img_h else 0,
                            width=box.width / img_w if img_w else 0,
                            height=box.height / img_h if img_h else 0,
                        ),
                        separator=sym.separator,
                    ))
                if rec.text:
                    if symbols and not rec.words:
                        words.append(Word(text=rec.text, bounding_box=detection.bounding_box, symbols=symbols))
                        symbols = []
                    else:
                        words.append(Word(text=rec.text, bounding_box=detection.bounding_box))

            text = ''.join(line_text_parts)
            line_bbox = merge_bounding_boxes([e[1] for e in entries])
            line = Line(
                bounding_box=line_bbox,
                words=words if words else [],
                text=text or None,
                writing_direction=writing_direction,
            )
            para_groups.setdefault(paragraph_key[key], []).append(line)

        region_metadata = getattr(self, 'region_metadata', {})
        fallback_groups = getattr(self, '_fallback_groups', set())
        for group, lines in para_groups.items():
            paragraph = Paragraph(bounding_box=merge_bounding_boxes(lines), lines=lines)
            if group in region_metadata:
                paragraph.detection_metadata = dict(region_metadata[group])
            if group in fallback_groups:
                if paragraph.detection_metadata is None:
                    paragraph.detection_metadata = {}
                paragraph.detection_metadata['fallback'] = True
            paragraphs.append(paragraph)

        return OcrResult(
            image_properties=detection_result.image_properties,
            engine_capabilities=self.capabilities,
            paragraphs=paragraphs,
        )


def build_pipeline(detector_name: Optional[str], recognizer_name: Optional[str], unified_name: Optional[str],
                   config_getter=None, language: str = 'ja', log_loading: bool = True,
                   global_settings: Optional[dict] = None, pipeline_settings: Optional[dict] = None,
                   pipeline_name: str = '', region_detector_name: Optional[str] = None) -> Optional[OcrPipeline]:
    """
    Build an OcrPipeline from engine names using the auto-registry.

    `config_getter(section)` returns the config dict for an engine section.
    Engines whose __init__ accepts a `language` parameter receive it.
    Settings resolve through the layered merge (docs/specs/settings-layering.md):
    global <- model SETTING_OVERRIDES <- pipeline section.
    """
    from ..engines.registry import get_engine_class

    def instantiate(engine_class, section):
        config = config_getter(section) if config_getter else {}
        config = dict(config or {})
        signature = inspect.signature(engine_class.__init__)
        if 'language' in signature.parameters:
            return engine_class(config, language=language)
        return engine_class(config)

    unified = None
    detector = None
    recognizer = None
    region_detector = None
    model_layers = []

    def register_layer(engine_class, config):
        layer = model_settings_layer(engine_class, config)
        if layer:
            model_layers.append(layer)

    if unified_name:
        cls = get_engine_class(unified_name, 'unified')
        if cls is None:
            logger.error(f'Unknown unified engine: {unified_name}')
            return None
        if log_loading:
            logger.info(f'Loading unified engine {unified_name}')
        unified = instantiate(cls, cls.config_entry or cls.name)
        register_layer(cls, config_getter(cls.config_entry or cls.name) if config_getter else {})
    else:
        if region_detector_name:
            cls = get_engine_class(region_detector_name, 'detector')
            if cls is None:
                logger.error(f'Unknown region detector: {region_detector_name}')
                return None
            if log_loading:
                logger.info(f'Loading region detector {region_detector_name}')
            region_detector = instantiate(cls, cls.config_entry or cls.name)
            register_layer(cls, config_getter(cls.config_entry or cls.name) if config_getter else {})
        if detector_name:
            cls = get_engine_class(detector_name, 'detector')
            if cls is None:
                logger.error(f'Unknown detector: {detector_name}')
                return None
            if log_loading:
                logger.info(f'Loading detector {detector_name}')
            detector = instantiate(cls, cls.config_entry or cls.name)
            register_layer(cls, config_getter(cls.config_entry or cls.name) if config_getter else {})
        if recognizer_name:
            cls = get_engine_class(recognizer_name, 'recognizer')
            if cls is None:
                logger.error(f'Unknown recognizer: {recognizer_name}')
                return None
            if log_loading:
                logger.info(f'Loading recognizer {recognizer_name}')
            recognizer = instantiate(cls, cls.config_entry or cls.name)
            register_layer(cls, config_getter(cls.config_entry or cls.name) if config_getter else {})

    settings = merge_settings(
        {**({'language': language} if language else {}), **(global_settings or {})},
        model_layers=model_layers,
        pipeline_layer=pipeline_settings,
        pipeline_name=pipeline_name,
    )
    pipeline = OcrPipeline(detector=detector, recognizer=recognizer, unified=unified,
                           language=settings.language, name_override=pipeline_name or None,
                           settings=settings, model_layers=model_layers, region_detector=region_detector)
    if log_loading:
        logger.info(f'Pipeline ready: {pipeline.name} ({pipeline.readable_name}) | {pipeline.capabilities.readable()} | languages: {settings.language}')
    return pipeline
