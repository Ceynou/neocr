"""
manga-text-detector-v0 — one box per text region (bubble/caption/line)
for manga pages, plus an `sfx` class for sound effects.

YOLO11s, 1024x1024 input, 2 classes. Multiple export formats (PyTorch,
ONNX fp16/fp32, TFLite fp32/int8). Designed to be paired with contact
padding (see neocr.pipeline.utils.contact_pad_boxes) before cropping.

Reference: https://huggingface.co/lordtrilink/manga-text-detector-v0
(CC-BY-NC-SA-4.0 weights)
"""

from typing import Optional

from loguru import logger

from ...engines.models import ModelFamily, ModelSpec, log_model_resolved, resolve_family
from ...pipeline.base import BaseDetector, Choice, Param
from ...pipeline.data_types import EngineCapabilities
from ._ultralytics_base import UltralyticsDetectorMixin

LORDTRILINK_MTD_FAMILY = ModelFamily(
    name='lordtrilink_mtd',
    specs=[
        ModelSpec(filename='best.pt', repo_id='lordtrilink/manga-text-detector-v0', variant='pt', backend='torch', precision='fp32'),
        ModelSpec(filename='best-1024-fp32.onnx', repo_id='lordtrilink/manga-text-detector-v0', variant='onnx-fp32', backend='onnx', precision='fp32'),
        ModelSpec(filename='best-1024-fp16.onnx', repo_id='lordtrilink/manga-text-detector-v0', variant='onnx-fp16', backend='onnx', precision='fp16'),
        ModelSpec(filename='best-1024-fp32.tflite', repo_id='lordtrilink/manga-text-detector-v0', variant='tflite-fp32', backend='tflite', precision='fp32'),
        ModelSpec(filename='best-1024-int8.tflite', repo_id='lordtrilink/manga-text-detector-v0', variant='tflite-int8', backend='tflite', precision='int8'),
    ],
)


class LordtrilinkDetector(UltralyticsDetectorMixin, BaseDetector):
    name = 'lordtrilink'
    readable_name = 'manga-text-detector'
    key = 'L'
    config_entry = 'lordtrilink'
    local = True
    languages = ['ja']
    threading_support = True
    requirements = ['ultralytics']
    model_url = 'https://huggingface.co/lordtrilink/manga-text-detector-v0'
    detection_granularity = 'region'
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
        classes=True,
        detection_confidence=True,
        recognition_confidence=False,
    )
    PARAMS = [
        Param('variant', choices=Choice(['pt', 'onnx-fp32', 'onnx-fp16', 'tflite-fp32', 'tflite-int8']),
              default='pt', help='Model backend/precision variant'),
        Param('conf_threshold', float, default=0.25, min=0.0, max=1.0, help='Confidence threshold'),
        Param('iou', float, default=0.7, min=0.0, max=1.0, help='NMS IoU threshold'),
        Param('max_det', int, default=300, min=1, help='Max detections per image'),
        Param('agnostic_nms', bool, default=False, help='Class-agnostic NMS'),
        Param('imgsz', int, default=1024, min=64, max=4096, help='Inference image size'),
        Param('device', str, default='auto', help='cpu/cuda/mps/auto'),
        Param('model_path', str, default=None, help='Explicit local model path override'),
    ]

    def __init__(self, config: Optional[dict] = None):
        from ...pipeline.base import resolve_params
        params = resolve_params(self.__class__, config)
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            logger.warning('ultralytics not available, manga-text-detector will not work!')
            return

        model_path = resolve_family(LORDTRILINK_MTD_FAMILY, self.name, params)
        log_model_resolved(self.readable_name, params['variant'], model_path)
        self._load_yolo(model_path, params)

        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready')
