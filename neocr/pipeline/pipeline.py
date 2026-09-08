"""Detection, recognition and original-image layout assembly.

All processing is pipeline-local. Layout detections survive independently of
text selection, recognition, ordering, and optional ruby/duplicate filtering.
"""

import inspect
import math
from copy import deepcopy
from dataclasses import replace

import numpy as np
from loguru import logger
from PIL import Image

from .data_types import (
    BoundingBox, DetectionData, EngineCapabilities, ImageProperties, LayoutRegion,
    Line, OcrDetectionResult, OcrResult, Paragraph, Word, encode_mask,
)
from .geometry import (
    area, covered_fraction, intersection, map_local_box, pixel_rect, rect_box,
    restore_box, transform_points,
)
from .postprocessing import process_result
from .settings import Settings, merge_settings, recommended_processing
from .utils import contact_pad_boxes, input_to_pil_image, merge_bounding_boxes


class OcrPipeline:
    def __init__(self, detector=None, recognizer=None, unified=None, language='ja',
                 name_override=None, settings=None, model_layers=None, region_detector=None):
        self.detector, self.recognizer, self.unified = detector, recognizer, unified
        self.region_detector = region_detector
        if unified is not None and any(e is not None for e in (region_detector, detector, recognizer)):
            raise ValueError('A unified engine cannot be combined with detector/recognizer stages')
        if region_detector is not None:
            self._validate_cascade(region_detector, detector)
        if unified is None and recognizer is None:
            raise ValueError('A pipeline requires a recognizer or unified engine')
        engines = [e for e in (region_detector, detector, recognizer, unified) if e is not None]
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

    @staticmethod
    def _validate_cascade(region_detector, detector):
        if detector is None:
            raise ValueError('A region detector requires a line detector')
        if getattr(detector, 'detection_granularity', 'line') == 'region':
            raise ValueError(f'{detector.readable_name} does not provide individual text lines')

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
        try:
            return True, self.run(image, settings=settings)
        except Exception as error:
            logger.opt(exception=True).debug(f'Pipeline {self.name} failed: {error}')
            return False, str(error)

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

    def _detect(self, engine, image):
        result = engine.detect_bboxes(image)
        if isinstance(result, list):
            result = OcrDetectionResult(ImageProperties(*image.size), result)
        if not isinstance(result, OcrDetectionResult):
            raise TypeError(f'{engine.name}.detect_bboxes must return detections or OcrDetectionResult')
        # Do not mutate an engine-owned result or its cached detections.
        return replace(result, detections=[replace(d, metadata=dict(d.metadata or {})) for d in result.detections])

    @staticmethod
    def _layout(result, source, stage, content_size, original_size, offset):
        layout = []
        for index, detection in enumerate(result.detections):
            identifier = f'{stage}:{index}'
            detection.metadata['layout_id'] = identifier
            polygon = ([[float(x + offset[0]), float(y + offset[1])] for x, y in detection.polygon]
                       if detection.polygon else None)
            label = detection.class_label
            kind = {'frame': 'panel', 'bubble': 'balloon', 'text_block': 'text',
                    'text-region': 'text', 'onomatopoeia': 'text', 'sfx': 'text'}.get(label, label or 'text')
            if kind.startswith('line_'):
                kind = 'text'
            layout.append(LayoutRegion(
                identifier, restore_box(detection.bounding_box, content_size, original_size, offset),
                source, kind=kind, class_label=label, class_index=detection.class_index,
                confidence=float(detection.confidence) if detection.confidence is not None else None,
                polygon=polygon, mask=encode_mask(detection.mask, offset) if detection.mask is not None else None,
                metadata={k: v for k, v in detection.metadata.items() if not k.startswith('layout_')},
            ))
        if result.mask is not None:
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

    def _crop(self, image, detections, settings, page_mask=None):
        crops, transforms, accepted = [], [], []
        boxes = [pixel_rect(d, image.size) for d in detections]
        padded = (contact_pad_boxes(boxes, *image.size, settings.crop_padding_ratio)
                  if settings.crop_padding_mode == 'contact' else boxes)
        for index, detection in enumerate(detections):
            raw = boxes[index]
            bounds = raw if detection.metadata.get('fallback') else padded[index]
            if settings.crop_padding_mode == 'uniform' and not detection.metadata.get('fallback'):
                pad = min(raw[2] - raw[0], raw[3] - raw[1]) * settings.crop_padding_ratio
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
                pts = np.asarray(detection.polygon, dtype=np.float32)
                if settings.crop_padding_mode != 'none' and not detection.metadata.get('fallback'):
                    # Expand inside the same contact-limited rectangle before rectification.
                    pts[:, 0] = x1 + (pts[:, 0] - raw[0]) * (x2 - x1) / max(raw[2] - raw[0], 1e-9)
                    pts[:, 1] = y1 + (pts[:, 1] - raw[1]) * (y2 - y1) / max(raw[3] - raw[1], 1e-9)
                w = max(1, math.ceil(max(np.linalg.norm(pts[1]-pts[0]), np.linalg.norm(pts[2]-pts[3]))))
                h = max(1, math.ceil(max(np.linalg.norm(pts[3]-pts[0]), np.linalg.norm(pts[2]-pts[1]))))
                dest = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
                matrix = cv2.getPerspectiveTransform(dest, pts)
                crop = Image.fromarray(cv2.warpPerspective(np.asarray(image.convert('RGB')),
                                       np.linalg.inv(matrix), (w, h), borderValue=(255, 255, 255)))
            else:
                crop = image.crop((x1, y1, x2, y2)).convert('RGB')
                matrix = np.array([[1, 0, x1], [0, 1, y1], [0, 0, 1]], dtype=float)
            source_mask = detection.mask if detection.mask is not None else page_mask
            if settings.mask_crops and source_mask is not None:
                import cv2
                mask = np.asarray(source_mask)
                threshold = .5 if mask.dtype.kind == 'f' and mask.max() <= 1 else 0
                if mask.shape != (image.height, image.width):
                    mask = cv2.resize(mask.astype(np.float32), image.size)
                local = cv2.warpPerspective(mask.astype(np.float32), np.linalg.inv(matrix), crop.size)
                values = np.asarray(crop.convert('RGB')).copy()
                values[local <= threshold] = 255
                crop = Image.fromarray(values)
            crops.append(crop)
            transforms.append(matrix)
            accepted.append(detection)
        return accepted, crops, transforms

    def run(self, image, *, settings=None):
        settings = settings or self.settings
        original, owned = input_to_pil_image(image)
        if original is None:
            raise ValueError('Invalid image provided')
        try:
            content, offset = original, (0, 0)
            if settings.trim_margins:
                from .trim import trim_bbox
                bounds = trim_bbox(original, settings.trim_threshold)
                if bounds:
                    content, offset = original.crop(bounds), bounds[:2]
            if self.unified is not None:
                result = deepcopy(self.unified.read_full_image(content))
                if offset != (0, 0) or content.size != original.size:
                    self._restore_unified(result, content.size, original.size, offset)
                return process_result(result, settings)
            layout = []
            page_mask = None
            if self.detector is None:
                detections = [DetectionData(BoundingBox(.5, .5, 1, 1), metadata={'granularity': 'region'})]
            else:
                line_result = self._detect(self.detector, content)
                page_mask = line_result.mask
                layout.extend(self._layout(line_result, self.detector.name, 'detector', content.size, original.size, offset))
                detections = [d for d in line_result.detections if self._is_text(self.detector, d)]
                for detection in detections:
                    detection.metadata.setdefault('granularity', getattr(self.detector, 'detection_granularity', 'line'))
                if self.region_detector is not None:
                    region_result = self._detect(self.region_detector, content)
                    layout.extend(self._layout(region_result, self.region_detector.name, 'region', content.size, original.size, offset))
                    regions = [d for d in region_result.detections if self._is_text(self.region_detector, d)]
                    detections = self._assign(regions, detections, content.size, settings)
            detections.sort(key=lambda d: (d.reading_order if d.reading_order is not None else math.inf,
                                            d.bounding_box.top, -d.bounding_box.left))
            detections, crops, matrices = self._crop(content, detections, settings, page_mask)
            recognitions = []
            if crops:
                method = self.recognizer.recognize_texts
                signature = inspect.signature(method)
                extra = {'detections': detections} if 'detections' in signature.parameters else {}
                texts = method(content, crops, **extra)
                recognitions = texts if isinstance(texts, list) else texts.results
                if len(recognitions) != len(detections):
                    raise ValueError(f'{self.recognizer.name} returned {len(recognitions)} results for {len(detections)} crops')
            result = OcrResult(ImageProperties(*original.size), deepcopy(self.capabilities), layout_regions=layout)
            groups = {}
            for index, (detection, recognized, matrix) in enumerate(zip(detections, recognitions, matrices)):
                meta = dict(detection.metadata)
                if recognized.metadata is not None:
                    meta['recognition'] = [deepcopy(recognized.metadata)]
                granularity = meta.get('granularity', 'line')
                group = detection.group_id if detection.group_id is not None else index
                line_key = (group, meta.get('subgroup'), detection.line_id if detection.line_id is not None else index)
                box = restore_box(detection.bounding_box, content.size, original.size, offset)
                polygon = ([[float(x + offset[0]), float(y + offset[1])] for x, y in detection.polygon]
                           if detection.polygon else None)
                direction = recognized.is_vertical if recognized.is_vertical is not None else detection.is_vertical
                # Inference from a real line shape is allowed, never from a multi-line region's aspect.
                if direction is None and granularity == 'line':
                    x1, y1, x2, y2 = pixel_rect(detection, content.size)
                    direction = True if y2-y1 > 1.5*(x2-x1) else False if x2-x1 > 1.5*(y2-y1) else None
                    if direction is not None:
                        meta['orientation_source'] = 'line geometry'
                translated = np.array([[1, 0, offset[0]], [0, 1, offset[1]], [0, 0, 1]]) @ matrix
                symbols = [replace(s, bounding_box=map_local_box(s.bounding_box, translated, original.size))
                           for s in (recognized.symbols or [])]
                words = [replace(w, bounding_box=map_local_box(w.bounding_box, translated, original.size),
                                 symbols=[replace(s, bounding_box=map_local_box(s.bounding_box, translated, original.size))
                                          for s in (w.symbols or [])] or None)
                         for w in (recognized.words or [])]
                if not words:
                    words = [Word(recognized.text, box, symbols=symbols or None, confidence=recognized.confidence)]
                ids = [meta['layout_id']] if meta.get('layout_id') else []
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
            paragraphs = {}
            for (group, _, _), line in groups.items():
                paragraphs.setdefault(group, []).append(line)
            for lines in paragraphs.values():
                region_ids = list(dict.fromkeys(identifier for line in lines for identifier in line.region_ids))
                result.paragraphs.append(Paragraph(merge_bounding_boxes(lines), lines,
                    detection_metadata={'fallback': any(line.metadata.get('fallback') for line in lines)},
                    region_ids=region_ids))
            if self.detector is None:
                result.whole_image_texts = [r.text for r in recognitions]
            self._link_layout(layout)
            return process_result(result, settings)
        finally:
            if owned:
                original.close()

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
                   region_detector_name=None, model_parameters=None):
    from ..engines.registry import get_engine_class

    classes, configurations = {}, {}
    for role, kind, name in (('region_detector', 'detector', region_detector_name),
                             ('detector', 'detector', detector_name),
                             ('recognizer', 'recognizer', recognizer_name),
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
