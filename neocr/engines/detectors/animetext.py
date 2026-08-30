"""
AnimeText_yolo — YOLO12 text-block detectors for anime/manga scenes.

Five sizes (n/s/m/l/x) trained on the deepghs/AnimeText dataset; single
`text_block` class. PT and ONNX exports per size.

Reference: https://huggingface.co/deepghs/AnimeText_yolo (GPL-3.0)
"""

from typing import Optional

from loguru import logger

from ...engines.models import ModelFamily, ModelSpec, log_model_resolved, resolve_family
from ...pipeline.base import BaseDetector
from ...pipeline.data_types import EngineCapabilities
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
            ),
            ModelSpec(
                filename=f'yolo12{size}_animetext/model.onnx',
                repo_id='deepghs/AnimeText_yolo',
                size=f'yolo12{size}',
                variant='onnx',
            ),
        )
    ],
)


class AnimeTextYoloDetector(UltralyticsDetectorMixin, BaseDetector):
    name = 'animetext'
    readable_name = 'AnimeText YOLO'
    key = 'Y'
    config_entry = 'animetext'
    local = True
    languages = ['ja', '*']
    threading_support = True
    requirements = ['ultralytics']
    model_url = 'https://huggingface.co/deepghs/AnimeText_yolo'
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
            import ultralytics  # noqa: F401
        except ImportError:
            logger.warning('ultralytics not available, AnimeText YOLO will not work!')
            return

        size = config.get('size', 'yolo12s')
        config = {**config, 'size': size, 'variant': config.get('variant', 'pt')}
        model_path = resolve_family(ANIMETEXT_FAMILY, self.name, config)
        log_model_resolved(self.readable_name, f'{size} {config["variant"]}', model_path)
        self._load_yolo(model_path, config)

        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready')
