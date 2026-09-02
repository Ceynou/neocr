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
from .utils import contact_pad_boxes, input_to_pil_image, merge_bounding_boxes


class OcrPipeline:
    """
    A runnable OCR configuration.

    Either `unified` is set (single-pass engine) or a `detector` +
    `recognizer` pair (two-step crop pipeline). With only a recognizer,
    the full image is passed as a single crop.
    """

    def __init__(self, detector=None, recognizer=None, unified=None, language: str = 'ja', name_override: Optional[str] = None):
        self.detector = detector
        self.recognizer = recognizer
        self.unified = unified
        self.language = language

        if unified is not None:
            self.name = name_override or unified.name
            self.readable_name = unified.readable_name
            self.local = unified.local
            self.threading_support = unified.threading_support
            self.capabilities = unified.capabilities
            self.available = unified.available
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
            if self.detector is None:
                return self._recognize_whole_image(img)
            detection_result = self.detector.detect_bboxes(img)
            detections = detection_result.detections
            detections = self._sort_detections(detections)
            crops = self._make_crops(img, detections)
            if not detections:
                return OcrResult(
                    image_properties=detection_result.image_properties,
                    engine_capabilities=self.capabilities,
                    paragraphs=[],
                )
            text_result = self.recognizer.recognize_texts(img, crops, detections)
            return self._assemble(detection_result, text_result.results)
        finally:
            if is_path:
                img.close()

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
        boxes = [d.polygon_to_xyxy() if hasattr(d, 'polygon_to_xyxy') else None for d in detections]
        polys = [d.polygon for d in detections]
        pad_mode = getattr(self, 'crop_padding_mode', 'contact')
        pad_ratio = getattr(self, 'crop_padding_ratio', 0.3)
        padded = None
        if pad_mode != 'none' and all(p is not None for p in polys):
            xyxys = []
            for p in polys:
                xs = [pt[0] for pt in p]
                ys = [pt[1] for pt in p]
                xyxys.append([min(xs), min(ys), max(xs), max(ys)])
            if pad_mode == 'contact':
                padded = contact_pad_boxes(xyxys, img.size[0], img.size[1], pad_ratio)
            else:
                padded = []
                for (x1, y1, x2, y2) in xyxys:
                    pad = min(x2 - x1, y2 - y1) * pad_ratio
                    padded.append([max(0, x1 - pad), max(0, y1 - pad), min(img.size[0], x2 + pad), min(img.size[1], y2 + pad)])

        for i, d in enumerate(detections):
            if d.crop is not None:
                import numpy as np
                crops.append(Image.fromarray(d.crop[:, :, :3] if d.crop.ndim == 3 else d.crop))
                continue
            if padded is not None:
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

        for group, lines in para_groups.items():
            paragraph = Paragraph(bounding_box=merge_bounding_boxes(lines), lines=lines)
            paragraphs.append(paragraph)

        return OcrResult(
            image_properties=detection_result.image_properties,
            engine_capabilities=self.capabilities,
            paragraphs=paragraphs,
        )


def build_pipeline(detector_name: Optional[str], recognizer_name: Optional[str], unified_name: Optional[str],
                   config_getter=None, language: str = 'ja', crop_padding_mode: str = 'contact',
                   crop_padding_ratio: float = 0.3, log_loading: bool = True) -> Optional[OcrPipeline]:
    """
    Build an OcrPipeline from engine names using the auto-registry.

    `config_getter(section)` returns the config dict for an engine section.
    Engines whose __init__ accepts a `language` parameter receive it.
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

    if unified_name:
        cls = get_engine_class(unified_name, 'unified')
        if cls is None:
            logger.error(f'Unknown unified engine: {unified_name}')
            return None
        if log_loading:
            logger.info(f'Loading unified engine {unified_name}')
        unified = instantiate(cls, cls.config_entry or cls.name)
    else:
        if detector_name:
            cls = get_engine_class(detector_name, 'detector')
            if cls is None:
                logger.error(f'Unknown detector: {detector_name}')
                return None
            if log_loading:
                logger.info(f'Loading detector {detector_name}')
            detector = instantiate(cls, cls.config_entry or cls.name)
        if recognizer_name:
            cls = get_engine_class(recognizer_name, 'recognizer')
            if cls is None:
                logger.error(f'Unknown recognizer: {recognizer_name}')
                return None
            if log_loading:
                logger.info(f'Loading recognizer {recognizer_name}')
            recognizer = instantiate(cls, cls.config_entry or cls.name)

    pipeline = OcrPipeline(detector=detector, recognizer=recognizer, unified=unified, language=language)
    pipeline.crop_padding_mode = crop_padding_mode
    pipeline.crop_padding_ratio = crop_padding_ratio
    if log_loading:
        logger.info(f'Pipeline ready: {pipeline.readable_name} | {pipeline.capabilities.readable()} | languages: {language}')
    return pipeline
