"""
meiki.text.detect — low-latency text detection for video games and manga.

D-FINE detector with MobileNetV4 backbone exported to ONNX. Two resolution
variants (960x544, 320x192), up to 64 text boxes, Japanese/English focused.

Reference: https://huggingface.co/rtr46/meiki.text.detect.v0
"""

from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, log_model_resolved, onnx_providers, resolve_family
from ...pipeline.base import BaseDetector
from ...pipeline.data_types import DetectionData, EngineCapabilities, ImageProperties, OcrDetectionResult
from ...pipeline.utils import input_to_pil_image, rectangle_to_bounding_box

MEIKI_DETECT_FAMILY = ModelFamily(
    name='meiki_detect',
    specs=[
        ModelSpec(
            filename='meiki.text.detect.v0.1.960x544.onnx',
            repo_id='rtr46/meiki.text.detect.v0',
            variant='960x544',
        ),
        ModelSpec(
            filename='meiki.text.detect.v0.1.320x192.onnx',
            repo_id='rtr46/meiki.text.detect.v0',
            variant='320x192',
        ),
    ],
)

_INPUT_SIZES = {
    '960x544': (960, 544),
    '320x192': (320, 192),
}


class MeikiDetector(BaseDetector):
    name = 'meiki'
    readable_name = 'meiki.text.detect'
    key = 'M'
    config_entry = 'meiki_detect'
    local = True
    languages = ['ja', 'en']
    threading_support = True
    requirements = ['onnxruntime']
    model_url = 'https://huggingface.co/rtr46/meiki.text.detect.v0'
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=True,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=True,
        recognition_confidence=False,
    )

    def __init__(self, config: Optional[dict] = None):
        config = config or {}
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning('onnxruntime not available, meiki.text.detect will not work!')
            return

        variant = config.get('variant', '960x544')
        if variant not in _INPUT_SIZES:
            logger.warning(f'Unknown meiki detector variant {variant}, falling back to 960x544')
            variant = '960x544'
        self.variant = variant
        self.input_width, self.input_height = _INPUT_SIZES[variant]

        model_path = resolve_family(MEIKI_DETECT_FAMILY, self.name, config)
        log_model_resolved(self.readable_name, variant, model_path)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        opts.add_session_config_entry('session.inter_op.allow_spinning', '0')
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=onnx_providers(config))

        self.det_threshold = float(config.get('det_threshold', 0.5))
        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready ({self.session.get_providers()[0]})')

    def _preprocess(self, img: Image.Image):
        w_orig, h_orig = img.size
        scale = min(self.input_width / w_orig, self.input_height / h_orig)
        w_resized = max(1, int(w_orig * scale))
        h_resized = max(1, int(h_orig * scale))
        resized = img.convert('RGB').resize((w_resized, h_resized), Image.Resampling.BILINEAR)
        tensor = np.zeros((self.input_height, self.input_width, 3), dtype=np.float32)
        tensor[:h_resized, :w_resized] = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis]
        return tensor, scale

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
        w_orig, h_orig = img.size
        tensor, scale = self._preprocess(img)
        orig_target_sizes = np.array([[w_orig, h_orig]], dtype=np.int64)
        inputs = {
            self.session.get_inputs()[0].name: tensor,
            self.session.get_inputs()[1].name: orig_target_sizes,
        }
        labels, boxes, scores = self.session.run(None, inputs)

        boxes = boxes[0]
        scores = scores[0]
        detections: List[DetectionData] = []
        for box, score in zip(boxes, scores):
            if score < self.det_threshold:
                continue
            x1, y1, x2, y2 = np.clip(box, 0, [w_orig, h_orig, w_orig, h_orig]).astype(int)
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(DetectionData(
                bounding_box=rectangle_to_bounding_box(x1, y1, x2, y2, w_orig, h_orig),
                polygon=[[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]],
                confidence=float(score),
                is_vertical=(y2 - y1) > (x2 - x1),
            ))

        detections.sort(key=lambda d: d.bounding_box.top)
        return OcrDetectionResult(
            image_properties=ImageProperties(width=w_orig, height=h_orig),
            detections=detections,
        )
