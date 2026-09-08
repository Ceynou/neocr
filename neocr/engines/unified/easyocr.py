"""
EasyOCR — local OCR supporting 80+ languages.

Optional [easyocr] config section ('gpu' flag). The global language
code is mapped to the model language together with English.
"""

import logging
from typing import Optional

from loguru import logger

from ...pipeline.base import BaseUnifiedEngine, Param, resolve_params
from ...pipeline.data_types import (
    EngineCapabilities,
    ImageProperties,
    Line,
    OcrResult,
    Paragraph,
    Word,
)
from ...pipeline.utils import input_to_pil_image, merge_bounding_boxes, pil_image_to_numpy_array, quad_to_bounding_box


class EasyOCREngine(BaseUnifiedEngine):
    name = 'easyocr'
    readable_name = 'EasyOCR'
    key = 'E'
    config_entry = 'easyocr'
    local = True
    languages = ['*']
    threading_support = True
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
        detection_confidence=False,
        recognition_confidence=True,
        polygons=True,
    )
    requirements = ['easyocr']
    model_url = None
    SETTING_OVERRIDES = ['language']
    PARAMS = [
        Param('gpu', bool, default=True, help='Use GPU acceleration'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        logger.info('Loading dependencies for EasyOCR')
        try:
            import easyocr
        except ImportError:
            logger.warning('Dependencies not available, EasyOCR will not work!')
            return

        logger.info('Loading EasyOCR model')
        logging.getLogger('easyocr.easyocr').setLevel(logging.ERROR)
        from ..models import downloads_disabled
        self.model = easyocr.Reader(list(dict.fromkeys([language, 'en'])), gpu=params['gpu'],
                                    verbose=False, download_enabled=not downloads_disabled(params))
        self.available = True
        self.log_capabilities()
        logger.info('EasyOCR ready')

    def _convert_bbox(self, rect, img_width, img_height):
        (x1, y1), (x2, y2), (x3, y3), (x4, y4) = [(float(x), float(y)) for x, y in rect]
        return quad_to_bounding_box(x1, y1, x2, y2, x3, y3, x4, y4, img_width, img_height)

    def _to_generic_result(self, response, img_width, img_height):
        lines = []

        for detection in response:
            quad_coords = detection[0]
            text = detection[1]

            bbox = self._convert_bbox(quad_coords, img_width, img_height)
            confidence = float(detection[2])
            word = Word(text=text, bounding_box=bbox, confidence=confidence)
            line = Line(bounding_box=bbox, words=[word], text=text, confidence=confidence,
                        polygon=[[float(x), float(y)] for x, y in quad_coords])
            lines.append(line)

        if lines:
            p_bbox = merge_bounding_boxes(lines)
            paragraph = Paragraph(bounding_box=p_bbox, lines=lines)
            paragraphs = [paragraph]
        else:
            paragraphs = []

        return OcrResult(
            image_properties=ImageProperties(width=img_width, height=img_height),
            paragraphs=paragraphs,
            engine_capabilities=self.capabilities
        )

    def read_full_image(self, image) -> OcrResult:
        img, is_path = input_to_pil_image(image)
        if not img:
            raise RuntimeError('Invalid image provided')
        try:
            return self._read(img)
        finally:
            if is_path:
                img.close()

    def _read(self, img) -> OcrResult:
        read_results = self.model.readtext(self._preprocess(img))
        return self._to_generic_result(read_results, img.width, img.height)

    def _preprocess(self, img):
        return pil_image_to_numpy_array(img)
