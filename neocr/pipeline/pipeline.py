"""Detection, recognition and original-image layout assembly.

All processing is pipeline-local. Layout detections survive independently of
text selection, recognition, ordering, and optional ruby/duplicate filtering.

A run has two halves: `prepare` finds and crops the text, `read` recognizes it
and assembles the result. Stages of one half that do not need each other's
output run at the same time, and a caller with more pages waiting can prepare
the next one while this one is being read (neocr.processing.lookahead).
"""

import inspect
import math
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, replace

import numpy as np
from loguru import logger
from PIL import Image

from .data_types import (
    BoundingBox, DetectionData, EngineCapabilities, ImageProperties, LayoutRegion,
    Line, OcrDetectionResult, OcrResult, Paragraph, RecognitionData, Word, encode_mask,
)
from .geometry import (
    area, containment, covered_fraction, intersection, map_local_box, merge_contained, pixel_rect,
    rect_box, restore_box, suppress_contained, transform_points, union_mask, upright_quad,
)
from .alignment import capacity, character_lines, proportional_counts, reading_lines, reading_order, transfer_boxes
from .grouping import frames_join, line_frame, group_lines, is_vertical, split_block
from .postprocessing import process_result
from .settings import Settings, merge_settings, recommended_processing
from .utils import contact_pad_boxes, input_to_pil_image, merge_bounding_boxes


@dataclass
class Page:
    """A page between the two halves of a run: its text is found and cropped, but not read."""
    settings: Settings
    original: Image.Image
    owned: bool                     # Whether the run opened the image and must close it
    content: Image.Image = None     # The image without trimmed margins, at `offset` in the original
    offset: tuple = (0, 0)
    layout: list = field(default_factory=list)
    detections: list = field(default_factory=list)
    crops: list = field(default_factory=list)
    transforms: list = field(default_factory=list)
    members: dict = field(default_factory=dict)     # id of a block detection -> its lines
    text_boxes: list = field(default_factory=list)  # One rectangle per block of text, for the masker
    text_mask: np.ndarray = None
    seconds: float = 0.0            # Time spent on the first half

    def close(self):
        if self.owned:
            self.original.close()


class OcrPipeline:
    def __init__(self, detector=None, recognizer=None, unified=None, language='ja',
                 name_override=None, settings=None, model_layers=None, region_detector=None, aligner=None, masker=None):
        self.detector, self.recognizer, self.unified = detector, recognizer, unified
        self.region_detector, self.aligner, self.masker = region_detector, aligner, masker
        if unified is not None and any(e is not None for e in (region_detector, detector, recognizer, aligner, masker)):
            raise ValueError('A unified engine cannot be combined with detector/recognizer stages')
        if region_detector is not None:
            self._validate_cascade(region_detector, detector)
        if aligner is not None:
            self._validate_aligner(aligner, detector)
        if masker is not None:
            self._validate_masker(detector)
        if unified is None and recognizer is None:
            raise ValueError('A pipeline requires a recognizer or unified engine')
        engines = [e for e in (region_detector, detector, recognizer, aligner, masker, unified) if e is not None]
        self.settings = settings or merge_settings(
            recommendations=recommended_processing(detector, recognizer, unified, region_detector),
            pipeline_layer={'language': language},
        )
        self.language = self.settings.language
        self.name = name_override or '+'.join(e.name for e in engines)
        self.readable_name = ' + '.join(e.readable_name for e in engines)
        self.local = all(getattr(e, 'local', True) for e in engines)
        self.threading_support = all(getattr(e, 'threading_support', False) for e in engines)
        self.available = all(getattr(e, 'available', True) for e in engines)
        self.capabilities = (deepcopy(unified.capabilities) if unified else
                             self._cascade_capabilities(region_detector, detector, recognizer) if region_detector else
                             self._merged_capabilities(detector, recognizer))
        self.capabilities.masks |= masker is not None
        # Whether another page may be prepared while this pipeline is in use on another thread.
        self.lookahead = all(getattr(e, 'threading_support', False) for e in (region_detector, detector, masker) if e is not None)
        self._stages = ThreadPoolExecutor(4, thread_name_prefix=f'neocr-{self.name}')

    @staticmethod
    def _validate_cascade(region_detector, detector):
        if detector is None:
            raise ValueError('A region detector requires a line detector')
        if getattr(detector, 'detection_granularity', 'line') == 'region':
            raise ValueError(f'{detector.readable_name} does not provide individual text lines')

    @staticmethod
    def _validate_aligner(aligner, detector):
        if detector is None or getattr(detector, 'detection_granularity', 'line') == 'region':
            raise ValueError('An aligner places block text on detected lines and requires a line detector')
        if not getattr(aligner, 'capabilities', EngineCapabilities()).symbol_bounding_boxes:
            raise ValueError(f'{aligner.readable_name} does not return character boxes and cannot align text')

    @staticmethod
    def _validate_masker(detector):
        if detector is None:
            raise ValueError('A text mask is made from detected text and requires a detector')

    @staticmethod
    def _orders_symbols(recognizer):
        """Whether a recognizer finds the characters of a whole text box and their order, and so its lines."""
        capabilities = getattr(recognizer, 'capabilities', None) or EngineCapabilities()
        return capabilities.symbol_bounding_boxes and capabilities.reading_order

    @staticmethod
    def _merged_capabilities(detector, recognizer):
        result = deepcopy(getattr(recognizer, 'capabilities', EngineCapabilities()))
        det = getattr(detector, 'capabilities', EngineCapabilities())
        for field in ('masks', 'classes', 'polygons', 'detection_confidence', 'reading_order',
                      'orientation', 'regions', 'region_bounding_boxes'):
            setattr(result, field, getattr(result, field) or getattr(det, field))
        result.class_labels = list(dict.fromkeys(result.class_labels + det.class_labels))
        result.inferred = list(dict.fromkeys(result.inferred + det.inferred))
        result.line_bounding_boxes = bool(detector and det.line_bounding_boxes)
        if getattr(detector, 'detection_granularity', None) == 'region':
            result.lines = False
            result.line_bounding_boxes = False
            result.regions = result.region_bounding_boxes = True
        if OcrPipeline._orders_symbols(recognizer) and (
                detector is None or getattr(detector, 'detection_granularity', None) == 'region'):
            result.lines = result.line_bounding_boxes = True
            result.inferred.append('lines from character reading order')
            result.inferred = list(dict.fromkeys(result.inferred + ['paragraph grouping']))
        elif detector:
            result.lines = det.lines
        result.paragraphs = det.paragraphs
        result.paragraph_bounding_boxes = det.paragraph_bounding_boxes
        return result

    @staticmethod
    def _cascade_capabilities(region_detector, detector, recognizer):
        result = OcrPipeline._merged_capabilities(detector, recognizer)
        region = region_detector.capabilities
        for field in ('masks', 'classes', 'regions', 'region_bounding_boxes', 'polygons', 'detection_confidence'):
            setattr(result, field, getattr(result, field) or getattr(region, field))
        result.inferred = list(dict.fromkeys(result.inferred + region.inferred + ['region-to-line association', 'paragraph grouping']))
        result.class_labels = list(dict.fromkeys(result.class_labels + region.class_labels))
        return result

    def __call__(self, image, *, settings=None):
        """-> (True, OcrResult) or (False, message). `image` may be a page from `prepare`."""
        try:
            return True, self.read(image) if isinstance(image, Page) else self.run(image, settings=settings)
        except Exception as error:
            logger.opt(exception=True).debug(f'Pipeline {self.name} failed: {error}')
            return False, str(error)

    def _together(self, *tasks):
        """Results of stages that do not depend on each other, run at the same time.

        `tasks` are (engine, function) pairs. They run one after the other if an engine
        does not support threads; the first one always stays on the calling thread.
        """
        if len(tasks) < 2 or not all(getattr(engine, 'threading_support', False) for engine, _ in tasks):
            return [function() for _, function in tasks]
        waiting = [self._stages.submit(function) for _, function in tasks[1:]]
        try:
            first = tasks[0][1]()
        except BaseException:
            for future in waiting:  # Leave no stage working on an image about to be closed.
                future.cancel() or future.exception()
            raise
        return [first] + [future.result() for future in waiting]

    @staticmethod
    def _is_text(engine, detection):
        label = detection.class_label
        classes = getattr(engine, 'text_classes', None)
        if isinstance(classes, str):
            classes = {c.strip() for c in classes.split(',')}
        if classes is not None:
            return label in classes or detection.class_index in classes
        return (label is None or label in ('text', 'text_block', 'text-region', 'line', 'sfx', 'onomatopoeia')
                or label.startswith('line_'))

    @staticmethod
    def _accepts(method, name):
        try:
            return name in inspect.signature(method).parameters
        except (TypeError, ValueError):
            return False

    def _detect(self, engine, image, settings=None):
        # Only detectors returning raw candidates take `nms`; the rest suppress internally.
        extra = {'nms': settings.region_nms} if settings is not None and self._accepts(engine.detect_bboxes, 'nms') else {}
        result = engine.detect_bboxes(image, **extra)
        if isinstance(result, list):
            result = OcrDetectionResult(ImageProperties(*image.size), result)
        if not isinstance(result, OcrDetectionResult):
            raise TypeError(f'{engine.name}.detect_bboxes must return detections or OcrDetectionResult')
        # Do not mutate an engine-owned result or its cached detections.
        return replace(result, detections=[replace(d, metadata=dict(d.metadata or {})) for d in result.detections])

    def _nested(self, result, engine, size, settings):
        """Merge or drop text regions lying inside another region of the same class.

        IoU suppression misses a block returned together with its own columns,
        and score order cannot decide which to keep: the fragment often scores
        higher. Non-text classes are never compared, so panel/balloon/text
        nesting survives.
        """
        action, threshold = settings.region_contain_action, settings.region_contain_thresh
        if action == 'keep' or threshold <= 0:
            return result
        detections = result.detections
        classes = {}
        for index, detection in enumerate(detections):
            if self._is_text(engine, detection):
                classes.setdefault(detection.class_label, []).append(index)
        removed, merged = set(), {}
        for indices in classes.values():
            if len(indices) < 2:
                continue
            rects = [pixel_rect(detections[i], size) for i in indices]
            if action == 'drop':
                scores = [detections[i].confidence or 0.0 for i in indices]
                kept = suppress_contained(rects, scores, threshold)
                for k in set(range(len(indices))) - set(kept):
                    holder = indices[next(j for j in kept if containment(rects[k], rects[j]) >= threshold)]
                    merged.setdefault(holder, replace(detections[holder], metadata=dict(detections[holder].metadata)))
                    meta = merged[holder].metadata
                    meta['nested_regions'] = meta.get('nested_regions', 0) + 1
                    meta['nested_action'] = 'drop'
                    removed.add(indices[k])
                continue
            for union, members in merge_contained(rects, threshold):
                if len(members) == 1:
                    continue
                members = [indices[m] for m in members]
                container, parts = detections[members[0]], [detections[m] for m in members]
                grown = union != tuple(pixel_rect(container, size))
                mask, origin = union_mask([(d.mask, d.mask_origin) for d in parts])
                if mask is None:
                    mask, origin = container.mask, container.mask_origin
                scores = [d.confidence for d in parts if d.confidence is not None]
                merged[members[0]] = replace(
                    container, bounding_box=rect_box(union, size) if grown else container.bounding_box,
                    polygon=[[union[0], union[1]], [union[2], union[1]], [union[2], union[3]], [union[0], union[3]]]
                    if grown or not container.polygon else container.polygon,
                    mask=mask, mask_origin=origin, confidence=max(scores) if scores else None,
                    metadata={**container.metadata, 'nested_regions': len(members) - 1, 'nested_action': 'merge'})
                removed.update(members[1:])
        if not removed:
            return result
        return replace(result, detections=[merged.get(i, d) for i, d in enumerate(detections) if i not in removed])

    @staticmethod
    def _layout(result, source, stage, content_size, original_size, offset, masks=True):
        layout = []
        for index, detection in enumerate(result.detections):
            identifier = f'{stage}:{index}'
            detection.metadata['layout_id'] = identifier
            polygon = ([[float(x + offset[0]), float(y + offset[1])] for x, y in detection.polygon]
                       if detection.polygon else None)
            corner = detection.mask_origin or (0, 0)
            label = detection.class_label
            kind = {'frame': 'panel', 'bubble': 'balloon', 'text_block': 'text',
                    'text-region': 'text', 'onomatopoeia': 'text', 'sfx': 'text'}.get(label, label or 'text')
            if kind.startswith('line_'):
                kind = 'text'
            layout.append(LayoutRegion(
                identifier, restore_box(detection.bounding_box, content_size, original_size, offset),
                source, kind=kind, class_label=label, class_index=detection.class_index,
                confidence=float(detection.confidence) if detection.confidence is not None else None,
                polygon=polygon, mask=encode_mask(detection.mask, (corner[0] + offset[0], corner[1] + offset[1]))
                if masks and detection.mask is not None else None,
                metadata={k: v for k, v in detection.metadata.items() if not k.startswith('layout_')},
            ))
        if masks and result.mask is not None:
            w, h = content_size
            layout.append(LayoutRegion(
                f'{stage}:mask', restore_box(BoundingBox(.5, .5, 1, 1), content_size, original_size, offset),
                source, kind='text_mask', mask=encode_mask(result.mask, offset),
                metadata={'scope': 'semantic', 'width': w, 'height': h},
            ))
        return layout

    def _assign(self, regions, lines, size, settings):
        boxes = [pixel_rect(r, size) for r in regions]
        line_boxes = [pixel_rect(line, size) for line in lines]
        assigned = []
        group_sizes = [0] * len(regions)
        for index, (line, box) in enumerate(zip(lines, line_boxes)):
            candidates = []
            for region_index, original in enumerate(boxes):
                x1, y1, x2, y2 = original
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                hw, hh = (x2 - x1) * settings.region_shrink / 2, (y2 - y1) * settings.region_shrink / 2
                cover = area(intersection(box, (cx - hw, cy - hh, cx + hw, cy + hh))) / max(area(box), 1e-9)
                if cover >= 0.5:
                    candidates.append((cover, -area(original), region_index))
            metadata = dict(line.metadata)
            metadata['subgroup'] = line.group_id
            if candidates:
                group = max(candidates)[2]
                group_sizes[group] += 1
                metadata['parent_region_id'] = regions[group].metadata['layout_id']
            elif settings.keep_unassigned_lines:
                group = len(regions) + (line.group_id if line.group_id is not None else index)
                metadata['unassigned'] = True
            else:
                continue
            assigned.append(replace(line, group_id=group, metadata=metadata))

        if settings.region_fallback == 'empty':
            accepted = []
            for index in sorted(range(len(regions)), key=lambda i: -(regions[i].confidence or 0)):
                region = regions[index]
                if group_sizes[index] or (region.confidence is not None and region.confidence < settings.region_fallback_min_conf):
                    continue
                # Check ALL lines, not just those assigned to this region.
                if covered_fraction(boxes[index], line_boxes) >= settings.region_fallback_coverage:
                    continue
                if any(area(intersection(boxes[index], other)) / max(min(area(boxes[index]), area(other)), 1e-9)
                       > settings.region_fallback_overlap for other in accepted):
                    continue
                accepted.append(boxes[index])
                assigned.append(replace(region, group_id=index, line_id=None, crop=None,
                                        metadata={**region.metadata, 'fallback': True, 'granularity': 'region'}))
        return assigned

    @staticmethod
    def _margin(rect, settings):
        """Extra pixels around a crop: a share of its short side, up to the limit."""
        return min(min(rect[2] - rect[0], rect[3] - rect[1]) * settings.crop_padding_ratio,
                   settings.crop_padding_limit or math.inf)

    def _crop(self, image, detections, settings, page_mask=None):
        crops, transforms, accepted = [], [], []
        pixels = None  # The page as an array, made once for all deskewed lines
        boxes = [pixel_rect(d, image.size) for d in detections]
        padded = (contact_pad_boxes(boxes, *image.size, settings.crop_padding_ratio, settings.crop_padding_limit)
                  if settings.crop_padding_mode == 'contact' else boxes)
        for index, detection in enumerate(detections):
            raw = boxes[index]
            bounds = raw if detection.metadata.get('fallback') else padded[index]
            if settings.crop_padding_mode == 'uniform' and not detection.metadata.get('fallback'):
                pad = self._margin(raw, settings)
                bounds = raw[0] - pad, raw[1] - pad, raw[2] + pad, raw[3] + pad
            x1, y1 = max(0, math.floor(bounds[0])), max(0, math.floor(bounds[1]))
            x2, y2 = min(image.width, math.ceil(bounds[2])), min(image.height, math.ceil(bounds[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            if detection.crop is not None:
                crop = detection.crop if isinstance(detection.crop, Image.Image) else Image.fromarray(detection.crop)
                matrix = detection.crop_transform
                if matrix is None:
                    matrix = np.array([[(raw[2]-raw[0])/crop.width, 0, raw[0]],
                                       [0, (raw[3]-raw[1])/crop.height, raw[1]], [0, 0, 1]])
            elif settings.deskew and detection.polygon and len(detection.polygon) == 4:
                import cv2
                pts = upright_quad(detection.polygon)
                if settings.crop_padding_mode != 'none' and not detection.metadata.get('fallback'):
                    # Expand inside the same contact-limited rectangle before rectification.
                    pts[:, 0] = x1 + (pts[:, 0] - raw[0]) * (x2 - x1) / max(raw[2] - raw[0], 1e-9)
                    pts[:, 1] = y1 + (pts[:, 1] - raw[1]) * (y2 - y1) / max(raw[3] - raw[1], 1e-9)
                w = max(1, math.ceil(max(np.linalg.norm(pts[1]-pts[0]), np.linalg.norm(pts[2]-pts[3]))))
                h = max(1, math.ceil(max(np.linalg.norm(pts[3]-pts[0]), np.linalg.norm(pts[2]-pts[1]))))
                dest = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
                matrix = cv2.getPerspectiveTransform(dest, pts)
                if pixels is None:
                    pixels = np.asarray(image if image.mode == 'RGB' else image.convert('RGB'))
                crop = Image.fromarray(cv2.warpPerspective(pixels, np.linalg.inv(matrix), (w, h),
                                                           borderValue=(255, 255, 255)))
            else:
                crop = image.crop((x1, y1, x2, y2)).convert('RGB')
                matrix = np.array([[1, 0, x1], [0, 1, y1], [0, 0, 1]], dtype=float)
            source_mask, origin = ((detection.mask, detection.mask_origin) if detection.mask is not None
                                   else (page_mask, None))
            if settings.mask_crops and source_mask is not None:
                crop = self._hide_artwork(crop, matrix, source_mask, origin, image.size)
            crops.append(crop)
            transforms.append(matrix)
            accepted.append(detection)
        return accepted, crops, transforms

    @staticmethod
    def _hide_artwork(crop, matrix, mask, origin, page_size):
        """Paint everything but the masked text black or white, whichever is further from the text."""
        import cv2
        mask = np.asarray(mask)
        threshold = .5 if mask.dtype.kind == 'f' and mask.max(initial=0) <= 1 else 0
        if origin is None and mask.shape != page_size[::-1]:
            mask = cv2.resize(mask.astype(np.float32), page_size)
        to_crop = np.linalg.inv(matrix)
        if origin is not None:
            to_crop = to_crop @ np.array([[1, 0, origin[0]], [0, 1, origin[1]], [0, 0, 1]], dtype=float)
        if mask.dtype not in (np.uint8, np.float32):
            mask = mask.astype(np.float32)
        text = cv2.warpPerspective(mask, to_crop, crop.size) > threshold
        if not text.any():  # An empty mask says nothing about the crop.
            return crop
        values = np.asarray(crop.convert('RGB')).copy()
        light = not text.all() and np.median(values[text]) > np.median(values[~text])
        values[~text] = 0 if light else 255
        return Image.fromarray(values)

    def run(self, image, *, settings=None):
        return self.read(self.prepare(image, settings=settings))

    def prepare(self, image, *, settings=None):
        """First half of a run: open the image, find its text and crop it."""
        started = time.monotonic()
        original, owned = input_to_pil_image(image)
        if original is None:
            raise ValueError('Invalid image provided')
        page = Page(settings or self.settings, original, owned)
        try:
            original.load()  # Decoding is lazy and not safe once several stages share the image.
            page.content = original
            if page.settings.trim_margins:
                from .trim import trim_bbox
                bounds = trim_bbox(original, page.settings.trim_threshold)
                if bounds:
                    page.content, page.offset = original.crop(bounds), bounds[:2]
            if self.unified is None:
                self._find_text(page)
        except BaseException:
            page.close()
            raise
        page.seconds = time.monotonic() - started
        return page

    def _find_text(self, page):
        content, settings, page_mask = page.content, page.settings, None
        if self.detector is None:
            detections = [DetectionData(BoundingBox(.5, .5, 1, 1), metadata={'granularity': 'region'})]
        else:
            place = (content.size, page.original.size, page.offset, settings.layout_masks)
            stages = [(engine, lambda engine=engine: self._detect(engine, content, settings))
                      for engine in (self.detector, self.region_detector) if engine is not None]
            line_result, *region_result = self._together(*stages)
            if getattr(self.detector, 'detection_granularity', 'line') == 'region':
                line_result = self._nested(line_result, self.detector, content.size, settings)
            page_mask = line_result.mask
            page.layout.extend(self._layout(line_result, self.detector.name, 'detector', *place))
            detections = [d for d in line_result.detections if self._is_text(self.detector, d)]
            for detection in detections:
                detection.metadata.setdefault('granularity', getattr(self.detector, 'detection_granularity', 'line'))
            if settings.join_fragments and not region_result:
                detections = self._join_fragments(detections, content.size, settings.fragment_gap)
            if region_result:
                region_result = self._nested(region_result[0], self.region_detector, content.size, settings)
                page.layout.extend(self._layout(region_result, self.region_detector.name, 'region', *place))
                regions = [d for d in region_result.detections if self._is_text(self.region_detector, d)]
                detections = self._assign(regions, detections, content.size, settings)
                if settings.join_fragments:  # Now that pieces of different balloons can be told apart.
                    detections = self._join_fragments(detections, content.size, settings.fragment_gap)
                if settings.split_regions:
                    self._split_regions(detections, content.size, settings.split_gap)
            if settings.group_lines and self.region_detector is None:
                self._group(detections, content.size)
        detections.sort(key=lambda d: (d.reading_order if d.reading_order is not None else math.inf,
                                       d.bounding_box.top, -d.bounding_box.left))
        if self.masker is not None:
            page.text_boxes = self._text_boxes(detections, content.size)
            if settings.mask_crops:  # The crops need it; otherwise it is made while they are read.
                page.text_mask = page_mask = self._mask_text(page)
                detections = [replace(d, mask=None, mask_origin=None) for d in detections]
        if settings.recognition_unit == 'block' and self.detector is not None:
            detections, page.members = self._blocks(content, detections, settings)
        page.detections, page.crops, page.transforms = self._crop(content, detections, settings, page_mask)

    @staticmethod
    def _text_boxes(detections, size):
        """The extent of every group of lines and of every ungrouped detection, with a small margin."""
        blocks = {}
        for index, detection in enumerate(detections):
            key = ('group', detection.group_id) if detection.group_id is not None else ('single', index)
            blocks.setdefault(key, []).append(pixel_rect(detection, size))
        boxes = []
        for rects in blocks.values():
            x1, y1 = min(r[0] for r in rects), min(r[1] for r in rects)
            x2, y2 = max(r[2] for r in rects), max(r[3] for r in rects)
            pad = max(4, .1 * min(x2 - x1, y2 - y1))
            box = (max(0, math.floor(x1 - pad)), max(0, math.floor(y1 - pad)),
                   min(size[0], math.ceil(x2 + pad)), min(size[1], math.ceil(y2 + pad)))
            if box[2] > box[0] and box[3] > box[1]:
                boxes.append(box)
        return boxes

    def _mask_text(self, page):
        """Page-size mask (0 or 255) of the lettering, made from one crop per block of text."""
        mask = np.zeros((page.content.height, page.content.width), np.uint8)
        crops = [page.content.crop(box).convert('RGB') for box in page.text_boxes]
        for (x1, y1, x2, y2), local in zip(page.text_boxes, self.masker.mask_texts(crops) if crops else []):
            mask[y1:y2, x1:x2][np.asarray(local, bool)] = 255
        return mask

    def read(self, page):
        """Second half of a run: recognize the crops of a prepared page and assemble the result."""
        settings, content, original, offset = page.settings, page.content, page.original, page.offset
        try:
            if self.unified is not None:
                result = deepcopy(self.unified.read_full_image(content))
                if offset != (0, 0) or content.size != original.size:
                    self._restore_unified(result, content.size, original.size, offset)
                return process_result(result, settings)
            recognitions, aligned = self._read_crops(page)
            layout, detections, members = page.layout, page.detections, page.members
            if page.text_mask is not None and settings.layout_masks:
                w, h = content.size
                layout.append(LayoutRegion(
                    'mask:mask', restore_box(BoundingBox(.5, .5, 1, 1), content.size, original.size, offset),
                    self.masker.name, kind='text_mask', mask=encode_mask(page.text_mask, offset),
                    metadata={'scope': 'semantic', 'width': w, 'height': h}))
            result = OcrResult(ImageProperties(*original.size), deepcopy(self.capabilities), layout_regions=layout)
            groups, block_info = {}, {}
            place = (content.size, original.size, offset)
            for index, (detection, recognized, matrix) in enumerate(zip(detections, recognitions, page.transforms)):
                if id(detection) not in members:
                    if detection.metadata.get('granularity') == 'region' and self._orders_symbols(self.recognizer) \
                            and self._has_boxes(recognized):
                        self._add_region_lines(groups, layout, index, detection, recognized, matrix, place)
                        continue
                    self._add_line(groups, layout, index, detection, recognized, matrix, place)
                    continue
                method, parts = self._align(detection, members[id(detection)], recognized, aligned.get(index), content.size)
                block_info[detection.group_id] = {'recognition_unit': 'block', 'alignment': method,
                                                  'block_text': recognized.text, 'confidence': recognized.confidence,
                                                  'recognition': deepcopy(recognized.metadata)}
                for serial, (line, part) in enumerate(parts):
                    self._add_line(groups, layout, (index, serial), line, part, matrix, place)
            if members:
                result.engine_capabilities.inferred = list(dict.fromkeys(
                    result.engine_capabilities.inferred + ['block-to-line text alignment']))
            paragraphs = {}
            for (group, _, _), line in groups.items():
                paragraphs.setdefault(group, []).append(line)
            for group, lines in paragraphs.items():
                if group in block_info:
                    for line in lines:
                        if not line.text:  # A block member the reading left empty (ruby, artwork).
                            for region in layout:
                                if region.id in line.region_ids:
                                    region.metadata['disposition'] = 'no text after block alignment'
                    lines = [line for line in lines if line.text]
                if not lines:
                    continue
                region_ids = list(dict.fromkeys(identifier for line in lines for identifier in line.region_ids))
                result.paragraphs.append(Paragraph(merge_bounding_boxes(lines), lines,
                    detection_metadata={'fallback': any(line.metadata.get('fallback') for line in lines),
                                        **block_info.get(group, {})},
                    region_ids=region_ids))
            if self.detector is None:
                result.whole_image_texts = [r.text for r in recognitions]
            self._link_layout(layout)
            return process_result(result, settings)
        finally:
            page.close()

    def _read_crops(self, page):
        """-> (reading per crop, {index: the aligner's reading}); fills in the text mask if it is still missing."""
        blocks = [i for i, d in enumerate(page.detections) if id(d) in page.members] if self.aligner is not None else []

        def align(indices):
            readings = self._recognize(self.aligner, page.content, [page.detections[i] for i in indices],
                                       [page.crops[i] for i in indices])
            return dict(zip(indices, readings))
        tasks = [(self.recognizer, lambda: self._recognize(self.recognizer, page.content, page.detections, page.crops))]
        # A recognizer without character boxes always needs the aligner: no reason to wait for its text.
        early = bool(blocks) and not self.recognizer.capabilities.symbol_bounding_boxes
        if early:
            tasks.append((self.aligner, lambda: align(blocks)))
        if self.masker is not None and page.text_mask is None:
            tasks.append((self.masker, lambda: self._mask_text(page)))
        recognitions, *others = self._together(*tasks)
        if self.masker is not None and page.text_mask is None:
            page.text_mask = others.pop()
        if early:
            return recognitions, others[0]
        missing = [i for i in blocks if not self._has_boxes(recognitions[i])]
        return recognitions, align(missing) if missing else {}

    def _recognize(self, engine, content, detections, crops):
        if not crops:
            return []
        method = engine.recognize_texts
        extra = {'detections': detections} if self._accepts(method, 'detections') else {}
        texts = method(content, crops, **extra)
        recognitions = texts if isinstance(texts, list) else texts.results
        if len(recognitions) != len(detections):
            raise ValueError(f'{engine.name} returned {len(recognitions)} results for {len(detections)} crops')
        return recognitions

    @staticmethod
    def _has_boxes(recognized):
        return bool(recognized.symbols) and ''.join(s.text for s in recognized.symbols) == recognized.text

    @staticmethod
    def _join_fragments(detections, size, max_gap):
        """Merge pieces of one line that the detector split (see grouping.frames_join)."""
        import cv2

        def quad(detection):
            if detection.polygon and len(detection.polygon) == 4:
                return np.asarray(detection.polygon, dtype=float)
            x1, y1, x2, y2 = pixel_rect(detection, size)
            return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)

        def joinable(detection):
            return detection.metadata.get('granularity') == 'line' and detection.line_id is None \
                and not detection.metadata.get('fallback')

        items, index = list(detections), 0
        frames = [line_frame(quad(item)) for item in items]
        while index < len(items):
            first = items[index]
            partner = next((other for other in range(index + 1, len(items))
                            if joinable(first) and joinable(items[other])
                            and (first.group_id == items[other].group_id
                                 or first.metadata.get('unassigned') and items[other].metadata.get('unassigned'))
                            and frames_join(frames[index], frames[other], max_gap)), None)
            if partner is None:
                index += 1
                continue
            second = items.pop(partner)
            frames.pop(partner)
            corners = cv2.boxPoints(cv2.minAreaRect(np.vstack([quad(first), quad(second)]).astype(np.float32)))
            corners = np.clip(corners, 0, size).astype(float)
            mask, mask_origin = union_mask([(d.mask, d.mask_origin) for d in (first, second)])
            scores = [d.confidence for d in (first, second) if d.confidence is not None]
            texts = [d.metadata.get('text_polygon') for d in (first, second)]
            ids = [d.metadata.get('layout_id') for d in (first, second)]
            ids += first.metadata.get('fragment_layout_ids', []) + second.metadata.get('fragment_layout_ids', [])
            metadata = {**first.metadata, 'fragments': first.metadata.get('fragments', 1) + second.metadata.get('fragments', 1),
                        'fragment_layout_ids': list(dict.fromkeys(i for i in ids[1:] if i and i != ids[0]))}
            metadata.pop('text_polygon', None)
            if all(texts):
                metadata['text_polygon'] = upright_quad(cv2.boxPoints(cv2.minAreaRect(
                    np.vstack(texts).astype(np.float32)))).tolist()
            items[index] = replace(
                first, bounding_box=rect_box((*corners.min(axis=0), *corners.max(axis=0)), size),
                polygon=upright_quad(corners).tolist(), confidence=max(scores) if scores else None,
                mask=mask, mask_origin=mask_origin,
                is_vertical=first.is_vertical if first.is_vertical == second.is_vertical else None,
                metadata=metadata)
            frames[index] = line_frame(quad(items[index]))
            index = 0  # The grown line may now reach an earlier piece.
        return items

    @staticmethod
    def _split_regions(detections, size, max_gap):
        """Separate the balloons that share one text region, and gather the lines outside every region into blocks."""
        groups = {}
        for detection in detections:
            if detection.metadata.get('granularity') == 'line' and detection.line_id is None \
                    and detection.metadata.get('subgroup') is None:
                key = 'outside' if detection.metadata.get('unassigned') else detection.group_id
                groups.setdefault(key, []).append(detection)
        fresh = max((d.group_id for d in detections if d.group_id is not None), default=-1) + 1
        for key, lines in groups.items():
            if len(lines) < 2:
                continue
            polygons = []
            for line in lines:
                x1, y1, x2, y2 = pixel_rect(line, size)
                polygon = line.metadata.get('text_polygon') or line.polygon
                polygons.append(polygon if polygon and len(polygon) == 4 else [[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            blocks = split_block(polygons, max_gap)
            for block in sorted(set(blocks))[0 if key == 'outside' else 1:]:
                for line, number in zip(lines, blocks):
                    if number == block:
                        line.group_id = fresh
                        line.metadata['grouping'] = 'geometry'
                fresh += 1

    @staticmethod
    def _group(detections, size):
        """Cluster lines the detector left ungrouped into geometric blocks (Chimahon line merger)."""
        pending = [d for d in detections if d.group_id is None and d.metadata.get('granularity') == 'line']
        if len(pending) < 2:
            return
        # Group on the text's own extent when the detector reports one besides its crop box.
        polygons = [d.metadata.get('text_polygon') or d.polygon for d in pending]
        rects = [(*np.min(p, axis=0), *np.max(p, axis=0)) if d.metadata.get('text_polygon') else pixel_rect(d, size)
                 for d, p in zip(pending, polygons)]
        blocks = group_lines(rects, [d.is_vertical for d in pending], polygons)
        base = max((d.group_id for d in detections if d.group_id is not None), default=-1) + 1
        for detection, block in zip(pending, blocks):
            detection.group_id = base + block
            detection.metadata['grouping'] = 'geometry'

    def _blocks(self, content, detections, settings):
        """Replace every group of two or more lines by one block crop, in reading order of its first line."""
        groups = {}
        for detection in detections:
            if detection.group_id is not None and detection.metadata.get('granularity', 'line') == 'line' \
                    and not detection.metadata.get('fallback'):
                groups.setdefault(detection.group_id, []).append(detection)
        logical = {group: len({d.line_id if d.line_id is not None else id(d) for d in lines})
                   for group, lines in groups.items()}
        units, members = [], {}
        for detection in detections:
            lines = groups.get(detection.group_id) if detection.group_id is not None else None
            if not lines or logical[detection.group_id] < 2:
                units.append(detection)
            elif detection is lines[0]:
                block = self._block_crop(content, lines, settings)
                units.append(block)
                members[id(block)] = lines
        return units, members

    @staticmethod
    def _block_crop(content, lines, settings):
        """An axis-aligned crop of the lines' union; pixels away from every line take the border colour."""
        rects = [pixel_rect(d, content.size) for d in lines]
        x1, y1 = min(r[0] for r in rects), min(r[1] for r in rects)
        x2, y2 = max(r[2] for r in rects), max(r[3] for r in rects)
        if settings.crop_padding_mode != 'none':
            pad = OcrPipeline._margin((x1, y1, x2, y2), settings)
            x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
        x1, y1 = max(0, math.floor(x1)), max(0, math.floor(y1))
        x2, y2 = min(content.width, math.ceil(x2)), min(content.height, math.ceil(y2))
        pixels = np.asarray(content.crop((x1, y1, x2, y2)).convert('RGB')).copy()
        margin = 0.25 * float(np.median([min(r[2] - r[0], r[3] - r[1]) for r in rects]))
        keep = np.zeros(pixels.shape[:2], dtype=bool)
        for r in rects:
            keep[max(0, math.floor(r[1] - margin - y1)):max(0, math.ceil(r[3] + margin - y1)),
                 max(0, math.floor(r[0] - margin - x1)):max(0, math.ceil(r[2] + margin - x1))] = True
        border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        pixels[~keep] = np.median(border, axis=0).astype(np.uint8)
        hints = [bool(d.is_vertical) for d in lines if d.is_vertical is not None]
        vertical = bool(sum(hints) * 2 >= len(hints) if hints else
                        sum(is_vertical(r) for r in rects) * 2 >= len(rects))
        return DetectionData(rect_box((x1, y1, x2, y2), content.size),
                             polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                             group_id=lines[0].group_id, is_vertical=vertical, crop=Image.fromarray(pixels),
                             crop_transform=np.array([[1, 0, x1], [0, 1, y1], [0, 0, 1]], dtype=float),
                             metadata={'granularity': 'block'})

    def _align(self, block, lines, recognized, aligner, size):
        """Split a block reading onto its lines -> (method, [(line detection, RecognitionData)]).

        Detections sharing a line_id (long-line chunks) form one logical line: its text goes
        to the first chunk and the line pieces are reassembled as usual.
        """
        logical = {}
        for detection in lines:
            logical.setdefault(detection.line_id if detection.line_id is not None else id(detection), []).append(detection)
        logical = list(logical.values())
        rects = []
        for chunks in logical:
            boxes = [pixel_rect(d, size) for d in chunks]
            rects.append((min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)))
        polygons = [chunks[0].polygon if len(chunks) == 1 and chunks[0].polygon and len(chunks[0].polygon) >= 3
                    else [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]] for chunks, r in zip(logical, rects)]
        thickness = [min(r[2] - r[0], r[3] - r[1]) for r in rects]
        order = reading_order(rects, block.is_vertical)
        ox, oy = block.crop_transform[0, 2], block.crop_transform[1, 2]
        text = recognized.text or ''
        texts, symbols = [''] * len(logical), [[] for _ in logical]
        # Line breaks separate columns or rows. So do a CJK reader's spaces; Latin spaces separate words.
        segments = [part for part in text.split('\n') if part.strip()]
        if len(segments) < 2 and not any('a' <= ch.lower() <= 'z' for ch in text):
            segments = text.split()
        if self._has_boxes(recognized):
            method = 'recognizer character boxes'
            points = [(s.bounding_box.center_x + ox, s.bounding_box.center_y + oy) for s in recognized.symbols]
            for symbol, line in zip(recognized.symbols, character_lines(points, polygons, thickness, order)):
                texts[line] += symbol.text
                symbols[line].append(symbol)
        elif len(segments) == len(logical) > 1:
            method = 'recognizer line breaks'
            for segment, line in zip(segments, order):
                texts[line] = segment
        elif aligner is not None and self._has_boxes(aligner):
            method = 'aligner character boxes'
            reference, centres = '', []
            for symbol in aligner.symbols:
                reference += symbol.text
                centres += [(symbol.bounding_box.center_x + ox, symbol.bounding_box.center_y + oy)] * len(symbol.text)
            characters = list(text)
            points = transfer_boxes(characters, reference, centres)
            for character, line in zip(characters, character_lines(points, polygons, thickness, order)):
                texts[line] += character
            texts = [t.strip() for t in texts]
        else:
            method = 'line length'
            counts = proportional_counts(len(text), [capacity(rects[line], block.is_vertical) for line in order])
            start = 0
            for line, count in zip(order, counts):
                texts[line], start = text[start:start + count].strip(), start + count
        parts = []
        for i, chunks in enumerate(logical):
            for k, detection in enumerate(chunks):
                share = texts[i] if k == 0 else ''
                parts.append((detection, RecognitionData(share, symbols=symbols[i] if k == 0 else None,
                                                         confidence=recognized.confidence if share else None,
                                                         is_vertical=block.is_vertical,
                                                         metadata={'alignment': method})))
        return method, parts

    def _add_region_lines(self, groups, layout, index, region, recognized, matrix, place):
        """Add the lines a recognizer's ordered characters form inside a text region."""
        size = place[0]
        group = region.group_id if region.group_id is not None else f'region:{index}'
        metadata = {**region.metadata, 'granularity': 'line', 'line_source': 'character reading order'}
        glyph = float(np.median([max(s.bounding_box.width, s.bounding_box.height) for s in recognized.symbols]))
        for serial, symbols in enumerate(reading_lines(recognized.symbols, recognized.is_vertical)):
            boxes = [s.bounding_box for s in symbols]
            x1, y1 = min(b.left for b in boxes), min(b.top for b in boxes)
            x2, y2 = max(b.right for b in boxes), max(b.bottom for b in boxes)
            # A line of dashes or dots alone is a hairline: give it the width of the region's glyphs.
            if recognized.is_vertical and x2 - x1 < glyph / 2:
                x1, x2 = (x1 + x2 - glyph) / 2, (x1 + x2 + glyph) / 2
            elif recognized.is_vertical is False and y2 - y1 < glyph / 2:
                y1, y2 = (y1 + y2 - glyph) / 2, (y1 + y2 + glyph) / 2
            corners = np.clip(transform_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], matrix), 0, size)
            line = DetectionData(rect_box((*corners.min(axis=0), *corners.max(axis=0)), size),
                                 polygon=corners.tolist(), confidence=region.confidence, group_id=group,
                                 metadata=dict(metadata))
            scores = [s.confidence for s in symbols if s.confidence is not None]
            part = RecognitionData(''.join(s.text for s in symbols), symbols=symbols,
                                   confidence=float(np.mean(scores)) if scores else recognized.confidence,
                                   is_vertical=recognized.is_vertical, metadata=recognized.metadata)
            before = set(groups)
            self._add_line(groups, layout, (index, serial), line, part, matrix, place)
            for key in set(groups) - before:  # Lines of two regions are never one paragraph.
                groups[key].metadata.setdefault('parent_region_id', region.metadata.get('layout_id') or group)
        for item in layout:
            if item.id == region.metadata.get('layout_id'):
                item.metadata['raw_text'] = recognized.text

    def _add_line(self, groups, layout, index, detection, recognized, matrix, place):
        content_size, original_size, offset = place
        meta = dict(detection.metadata)
        if recognized.metadata is not None:
            meta['recognition'] = [deepcopy(recognized.metadata)]
        granularity = meta.get('granularity', 'line')
        group = detection.group_id if detection.group_id is not None else index
        line_key = (group, meta.get('subgroup'), detection.line_id if detection.line_id is not None else index)
        box = restore_box(detection.bounding_box, content_size, original_size, offset)
        polygon = ([[float(x + offset[0]), float(y + offset[1])] for x, y in detection.polygon]
                   if detection.polygon else None)
        direction = recognized.is_vertical if recognized.is_vertical is not None else detection.is_vertical
        # Inference from a real line shape is allowed, never from a multi-line region's aspect.
        if direction is None and granularity == 'line':
            x1, y1, x2, y2 = pixel_rect(detection, content_size)
            direction = True if y2-y1 > 1.5*(x2-x1) else False if x2-x1 > 1.5*(y2-y1) else None
            if direction is not None:
                meta['orientation_source'] = 'line geometry'
        translated = np.array([[1, 0, offset[0]], [0, 1, offset[1]], [0, 0, 1]]) @ matrix
        symbols = [replace(s, bounding_box=map_local_box(s.bounding_box, translated, original_size))
                   for s in (recognized.symbols or [])]
        words = [replace(w, bounding_box=map_local_box(w.bounding_box, translated, original_size),
                         symbols=[replace(s, bounding_box=map_local_box(s.bounding_box, translated, original_size))
                                  for s in (w.symbols or [])] or None)
                 for w in (recognized.words or [])]
        if not words:
            words = [Word(recognized.text, box, symbols=symbols or None, confidence=recognized.confidence)]
        ids = [meta['layout_id']] if meta.get('layout_id') else []
        ids += [i for i in meta.get('fragment_layout_ids', []) if i not in ids]
        if line_key in groups:
            line = groups[line_key]
            line.text += recognized.text
            line.raw_text += recognized.text
            line.words.extend(words)
            line.region_ids.extend(ids)
            line.metadata.setdefault('recognition', []).extend(meta.get('recognition', []))
            line.confidence = None  # Retain individual chunk scores on their words.
            line.bounding_box = merge_bounding_boxes(line.words)
        else:
            groups[line_key] = Line(box, words, recognized.text,
                'TOP_TO_BOTTOM' if direction is True else 'LEFT_TO_RIGHT' if direction is False else None,
                raw_text=recognized.text, confidence=recognized.confidence, polygon=polygon,
                granularity=granularity, region_ids=ids, metadata=meta)
        for region in layout:
            if region.id in ids:
                region.metadata['raw_text'] = recognized.text
                if meta.get('parent_region_id'):
                    region.parent_ids.append(meta['parent_region_id'])
                if meta.get('unassigned'):
                    region.metadata['unassigned'] = True

    @staticmethod
    def _link_layout(regions):
        for child in regions:
            if child.kind not in ('text', 'balloon'):
                continue
            box = child.bounding_box
            rect = box.left, box.top, box.right, box.bottom
            for kind in ('balloon', 'panel'):
                if child.kind == kind:
                    continue
                candidates = []
                for parent in regions:
                    b = parent.bounding_box
                    other = b.left, b.top, b.right, b.bottom
                    if parent.kind == kind and area(intersection(rect, other)) >= 0.9 * area(rect):
                        candidates.append((area(other), parent.id))
                if candidates:
                    child.parent_ids.append(min(candidates)[1])
                    child.metadata['parent_relationship_source'] = 'inferred containment'
            child.parent_ids = list(dict.fromkeys(child.parent_ids))

    @staticmethod
    def _restore_unified(result, content_size, original_size, offset):
        for p in result.paragraphs:
            elements = [p] + p.lines + [w for line in p.lines for w in line.words]
            elements += [s for line in p.lines for word in line.words for s in (word.symbols or [])]
            for element in elements:
                element.bounding_box = restore_box(element.bounding_box, content_size, original_size, offset)
                if getattr(element, 'polygon', None):
                    element.polygon = [[x + offset[0], y + offset[1]] for x, y in element.polygon]
        for region in result.layout_regions:
            region.bounding_box = restore_box(region.bounding_box, content_size, original_size, offset)
            if region.polygon:
                region.polygon = [[x + offset[0], y + offset[1]] for x, y in region.polygon]
            if region.mask:
                origin = region.mask.get('origin', [0, 0])
                region.mask['origin'] = [origin[0] + offset[0], origin[1] + offset[1]]
        result.image_properties = ImageProperties(*original_size)


def build_pipeline(detector_name, recognizer_name, unified_name, config_getter=None, language=None,
                   log_loading=True, global_settings=None, pipeline_settings=None, pipeline_name='',
                   region_detector_name=None, model_parameters=None, aligner_name=None, masker_name=None):
    from ..engines.registry import get_engine_class

    classes, configurations = {}, {}
    for role, kind, name in (('region_detector', 'detector', region_detector_name),
                             ('detector', 'detector', detector_name),
                             ('recognizer', 'recognizer', recognizer_name),
                             ('aligner', 'recognizer', aligner_name),
                             ('masker', 'masker', masker_name),
                             ('unified', 'unified', unified_name)):
        if not name:
            continue
        cls = get_engine_class(name, kind)
        if cls is None:
            raise ValueError(f'Unknown or removed {kind}: {name}')
        classes[role] = cls
        cfg = dict(config_getter(cls.config_entry or cls.name) if config_getter else {})
        cfg.update((model_parameters or {}).get(role, {}))
        configurations[role] = cfg
    overrides = dict(pipeline_settings or {})
    if language is not None:
        overrides['language'] = language
    recommendations = recommended_processing(**classes, language=overrides.get('language'))
    settings = merge_settings(recommendations=recommendations, pipeline_layer=overrides)
    reader = classes.get('recognizer') or classes.get('unified')
    languages = getattr(reader, 'languages', [])
    if languages and '*' not in languages and settings.language.split('-')[0] not in languages:
        raise ValueError(f'{reader.readable_name} supports {", ".join(languages)}, not {settings.language}')
    instances = {}
    for role, cls in classes.items():
        if log_loading:
            logger.info(f'Loading {role.replace("_", " ")} {cls.name}')
        kwargs = {'language': settings.language} if 'language' in inspect.signature(cls.__init__).parameters else {}
        instances[role] = cls(configurations[role], **kwargs)
    pipeline = OcrPipeline(**instances, name_override=pipeline_name or None, settings=settings)
    if log_loading:
        logger.info(f'Pipeline {pipeline.name}: {pipeline.capabilities.readable()}')
    return pipeline
