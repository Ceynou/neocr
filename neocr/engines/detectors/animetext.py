"""
AnimeText_yolo — YOLO12 text-block detectors for anime/manga scenes.

Five sizes (n/s/m/l/x) trained on the deepghs/AnimeText dataset; single
`text_block` class. PT (torch) and ONNX exports per size. Region-level
detector: one box per text region (see detector-cascades.md for pairing
with a line detector).

Reference: https://huggingface.co/deepghs/AnimeText_yolo (GPL-3.0)
"""

from typing import List, Optional

from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, log_model_resolved, resolve_family
from ...pipeline.base import BaseDetector, Choice, Param
from ...pipeline.data_types import DetectionData, ImageProperties, OcrDetectionResult, EngineCapabilities
from ...pipeline.utils import input_to_pil_image, rectangle_to_bounding_box
from ._ultralytics_base import UltralyticsDetectorMixin

_ANIMETEXT_SIZES = ('n', 's', 'm', 'l', 'x')

ANIMETEXT_FAMILY = ModelFamily(
    name='animetext_yolo',
    specs=[
        spec
        for size in _ANIMETEXT_SIZES
        for spec in (
            ModelSpec(
                filename=f'yolo12{size}_animetext/model.pt',
                repo_id='deepghs/AnimeText_yolo',
                size=f'yolo12{size}',
                variant='pt',
                backend='torch',
                precision='fp32',
            ),
            ModelSpec(
                filename=f'yolo12{size}_animetext/model.onnx',
                repo_id='deepghs/AnimeText_yolo',
                size=f'yolo12{size}',
                variant='onnx',
                backend='onnx',
                precision='fp32',
            ),
        )
    ],
)

# region-level detector by design (one box per text region/bubble)
detection_granularity = 'region'


class AnimeTextYoloDetector(UltralyticsDetectorMixin, BaseDetector):
    name = 'animetext'
    readable_name = 'AnimeText YOLO'
    key = 'Y'
    config_entry = 'animetext'
    local = True
    languages = ['*']  # Domain bias is anime/manga; detection does not select recognition languages.
    threading_support = True
    requirements = ['ultralytics']
    model_url = 'https://huggingface.co/deepghs/AnimeText_yolo'
    detection_granularity = 'region'
    text_classes = {'text_block'}
    RECOMMENDED_PROCESSING = {'reorder_text': False, 'furigana_filter': False, 'crop_padding_mode': 'none'}
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=False,
        line_bounding_boxes=False,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=True,
        recognition_confidence=False,
        regions=True,
        region_bounding_boxes=True,
        class_labels=['text_block'],
    )
    PARAMS = [
        Param('size', choices=Choice([f'yolo12{s}' for s in _ANIMETEXT_SIZES]), default='yolo12x',
              help='Model size (speed/accuracy tradeoff)'),
        Param('variant', choices=Choice(['pt', 'onnx']), default='pt', help='Model backend variant'),
        Param('conf_threshold', float, default=0.425, min=0.0, max=1.0, help='Region confidence. Model-card F1 threshold for size X is 0.425; lower thresholds retain more uncertain artwork.'),
        Param('iou', float, default=0.7, min=0.0, max=1.0, help='Same-class NMS IoU threshold; not a reading-order or ruby filter.'),
        Param('max_det', int, default=300, min=1, help='Max detections per image'),
        Param('agnostic_nms', bool, default=False, help='Class-agnostic NMS'),
        Param('imgsz', int, default=1280, min=64, max=4096, help='Inference image size'),
        Param('half', bool, default=False, help='FP16 inference (GPU, pt backend only)'),
        Param('device', str, default='auto', help='cpu/cuda/mps/auto'),
        Param('model_path', str, default=None, help='Explicit local model path override'),
    ]

    @classmethod
    def parameter_defaults(cls, selection):
        return {'conf_threshold': {'yolo12n': .251, 'yolo12s': .272, 'yolo12m': .299,
                                   'yolo12l': .426, 'yolo12x': .425}.get(selection.get('size'), .425)}

    def __init__(self, config: Optional[dict] = None):
        from ...pipeline.base import resolve_params
        params = resolve_params(self.__class__, config)
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            logger.warning('ultralytics not available, AnimeText YOLO will not work!')
            return

        model_path = resolve_family(ANIMETEXT_FAMILY, self.name, params)
        log_model_resolved(self.readable_name, f'{params["size"]} {params["variant"]}', model_path)
        self._load_yolo(model_path, params)

        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready')
