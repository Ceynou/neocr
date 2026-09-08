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
from ...pipeline.base import BaseDetector, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, ImageProperties, OcrDetectionResult
from ...pipeline.utils import input_to_pil_image, rectangle_to_bounding_box

KOHARU_FAMILY = ModelFamily(
    name='koharu',
    specs=[
        ModelSpec(filename='model.safetensors', repo_id='mayocream/koharu-layout-rfdetr-seg-2xl-1152',
                  backend='torch', precision='fp32'),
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
    platforms = []  # Runtime availability is checked when loaded; the card recommends CUDA, not an OS restriction.
    detection_granularity = 'region'
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=False,
        line_bounding_boxes=False,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=True,
        classes=True,
        detection_confidence=True,
        recognition_confidence=False,
        regions=True,
        region_bounding_boxes=True,
        polygons=True,
        class_labels=CLASS_NAMES,
    )
    RECOMMENDED_PROCESSING = {'crop_padding_mode': 'none', 'reorder_text': False, 'furigana_filter': False}

    PARAMS = [
        Param('threshold_text', float, default=0.25, min=0.0, max=1.0, help='Confidence threshold for text'),
        Param('threshold_onomatopoeia', float, default=0.2, min=0.0, max=1.0, help='Confidence threshold for onomatopoeia'),
        Param('threshold_bubble', float, default=0.5, min=0.0, max=1.0, help='Confidence threshold for bubbles'),
        Param('threshold_panel', float, default=0.5, min=0.0, max=1.0, help='Confidence threshold for panels'),
        Param('resolution', int, default=1152, min=256, max=2048, help='Inference resolution'),
        Param('num_select', int, default=160, min=1, help='Max selected detections'),
        Param('text_classes', str, default='text,onomatopoeia', help='Comma-separated classes treated as text regions'),
        Param('model_path', str, default=None, help='Explicit local model path override'),
    ]

    def __init__(self, config: Optional[dict] = None):
        params = resolve_params(self.__class__, config)
        try:
            import warnings
            from rfdetr import RFDETRSeg2XLarge
            from rfdetr.config import PretrainWeightsCompatibilityWarning
            from safetensors.torch import load_file
        except ImportError as e:
            logger.warning(f'Dependencies not available ({e}), KoharuLayout will not work!')
            return

        model_path = resolve_family(KOHARU_FAMILY, self.name, params)
        log_model_resolved(self.readable_name, 'rfdetr-seg-2xl-1152', model_path)

        logger.info('Loading KoharuLayout model')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', PretrainWeightsCompatibilityWarning)
            self.model = RFDETRSeg2XLarge(
                pretrain_weights=None,
                resolution=int(params['resolution']),
                num_select=int(params['num_select']),
                num_classes=len(CLASS_NAMES),
            )
        try:
            self.model.model.model.load_state_dict(load_file(str(model_path), device='cpu'), strict=True)
        except Exception as e:
            logger.warning(f'Could not load KoharuLayout weights: {e}')
            return
        self.model.model.class_names = CLASS_NAMES.copy()

        self.thresholds = {
            'text': params['threshold_text'],
            'onomatopoeia': params['threshold_onomatopoeia'],
            'bubble': params['threshold_bubble'],
            'panel': params['threshold_panel'],
        }
        self.text_classes = {c.strip() for c in params['text_classes'].split(',') if c.strip()}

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
        result = self.model.predict(img.convert('RGB'), threshold=min(self.thresholds.values()),
                                    shape=(1152, 1152), include_source_image=False)

        detections: List[DetectionData] = []
        boxes = result.xyxy
        classes = result.class_id
        confidences = result.confidence
        masks = result.mask

        if boxes is None:
            return OcrDetectionResult(image_properties=ImageProperties(width=w, height=h), detections=[])

        for i, box in enumerate(boxes):
            class_label = None
            if classes is not None and i < len(classes):
                class_label = CLASS_NAMES[int(classes[i])]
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
                is_vertical=None,
            ))

        return OcrDetectionResult(
            image_properties=ImageProperties(width=w, height=h),
            detections=detections,
        )
