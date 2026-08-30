"""
KoharuLayout — manga page layout analysis with instance masks.

RF-DETR Seg 2XL at 1152px, four classes (text, onomatopoeia, bubble,
panel) with instance segmentation masks. The `text` class detections are
text regions ready for crop+recognize pairing; masks and class labels are
exposed on every detection.

Weights and reference loader: https://huggingface.co/mayocream/koharu-layout-rfdetr-seg-2xl-1152
(requires the `rfdetr` pip package, which pulls detectron2-heavy deps —
Linux/Windows only).
"""

from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, log_model_resolved, resolve_family
from ...pipeline.base import BaseDetector
from ...pipeline.data_types import DetectionData, EngineCapabilities, ImageProperties, OcrDetectionResult
from ...pipeline.utils import input_to_pil_image, rectangle_to_bounding_box

KOHARU_FAMILY = ModelFamily(
    name='koharu',
    specs=[
        ModelSpec(filename='model.safetensors', repo_id='mayocream/koharu-layout-rfdetr-seg-2xl-1152'),
    ],
)

CLASS_NAMES = ['text', 'onomatopoeia', 'bubble', 'panel']
RECOMMENDED_THRESHOLDS = {'text': 0.25, 'onomatopoeia': 0.2, 'bubble': 0.5, 'panel': 0.5}


class KoharuDetector(BaseDetector):
    name = 'koharu'
    readable_name = 'KoharuLayout'
    key = 'H'
    config_entry = 'koharu'
    local = True
    languages = ['ja']
    threading_support = True
    requirements = ['rfdetr', 'safetensors', 'torch']
    model_url = 'https://huggingface.co/mayocream/koharu-layout-rfdetr-seg-2xl-1152'
    platforms = ['Linux', 'Windows']
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=True,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=True,
        classes=True,
        detection_confidence=True,
        recognition_confidence=False,
    )

    def __init__(self, config: Optional[dict] = None):
        config = config or {}
        try:
            import warnings
            from rfdetr import RFDETRSeg2XLarge
            from rfdetr.config import PretrainWeightsCompatibilityWarning
            from safetensors.torch import load_file
        except ImportError as e:
            logger.warning(f'Dependencies not available ({e}), KoharuLayout will not work!')
            return

        model_path = resolve_family(KOHARU_FAMILY, self.name, config)
        log_model_resolved(self.readable_name, 'rfdetr-seg-2xl-1152', model_path)

        logger.info('Loading KoharuLayout model')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', PretrainWeightsCompatibilityWarning)
            self.model = RFDETRSeg2XLarge(
                pretrain_weights=None,
                resolution=int(config.get('resolution', 1152)),
                num_select=int(config.get('num_select', 160)),
                num_classes=len(CLASS_NAMES),
            )
        try:
            self.model.model.model.load_state_dict(load_file(str(model_path), device='cpu'), strict=True)
        except Exception as e:
            logger.warning(f'Could not load KoharuLayout weights: {e}')
            return
        self.model.model.class_names = CLASS_NAMES.copy()

        thresholds = {**RECOMMENDED_THRESHOLDS, **(config.get('thresholds') or {})}
        self.thresholds = thresholds
        self.text_classes = set(config.get('text_classes', ['text', 'onomatopoeia']))

        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready')

    def detect_bboxes(self, image) -> OcrDetectionResult:
        img, is_path = input_to_pil_image(image)
        if not img:
            return OcrDetectionResult(image_properties=ImageProperties(0, 0), detections=[])
        try:
            return self._detect(img)
        finally:
            if is_path:
                img.close()

    def _detect(self, img: Image.Image) -> OcrDetectionResult:
        w, h = img.size
        result = self.model.predict(img.convert('RGB'), threshold=min(self.thresholds.values()))

        detections: List[DetectionData] = []
        boxes = getattr(result, 'boxes', None)
        classes = getattr(result, 'class_names', None) or getattr(result, 'classes', None)
        confidences = getattr(result, 'confidence', None) or getattr(result, 'confidences', None)
        masks = getattr(result, 'masks', None)

        if boxes is None:
            return OcrDetectionResult(image_properties=ImageProperties(width=w, height=h), detections=[])

        for i, box in enumerate(boxes):
            class_label = None
            if classes is not None and i < len(classes):
                class_label = str(classes[i])
            threshold = self.thresholds.get(class_label or '', 0.5)
            confidence = float(confidences[i]) if confidences is not None and i < len(confidences) else None
            if confidence is not None and confidence < threshold:
                continue

            x1, y1, x2, y2 = [float(v) for v in box]
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            if x2 <= x1 or y2 <= y1:
                continue

            mask = None
            if masks is not None and i < len(masks):
                mask_arr = np.asarray(masks[i])
                if mask_arr.size:
                    mask = mask_arr

            detections.append(DetectionData(
                bounding_box=rectangle_to_bounding_box(x1, y1, x2, y2, w, h),
                polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                class_label=class_label,
                class_index=CLASS_NAMES.index(class_label) if class_label in CLASS_NAMES else None,
                confidence=confidence,
                mask=mask,
                is_vertical=(y2 - y1) > (x2 - x1),
            ))

        return OcrDetectionResult(
            image_properties=ImageProperties(width=w, height=h),
            detections=detections,
        )
