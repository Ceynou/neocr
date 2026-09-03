"""
Apple Vision — macOS on-device OCR via the Vision framework (macOS 13+).
"""

import platform
import sys
from typing import Optional

from loguru import logger
from PIL import Image

from ...pipeline.base import BaseUnifiedEngine, Param, resolve_params
from ...pipeline.data_types import (
    BoundingBox,
    EngineCapabilities,
    ImageProperties,
    Line,
    OcrResult,
    Paragraph,
    Word,
)
from ...pipeline.utils import input_to_pil_image, merge_bounding_boxes, pil_image_to_bytes


class AppleVisionEngine(BaseUnifiedEngine):
    name = 'avision'
    readable_name = 'Apple Vision'
    key = 'A'
    config_entry = 'avision'
    local = True
    platforms = ['macOS']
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
        recognition_confidence=False,
    )
    requirements = ['pyobjc']
    SETTING_OVERRIDES = ['language']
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
        recognition_confidence=False,
    )
    PARAMS = [
        Param('fast_mode', bool, default=False, help='Use the fast recognition level (less accurate)'),
        Param('language_correction', bool, default=True, help='Apply language correction during recognition'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        if sys.platform != 'darwin':
            return
        if int(platform.mac_ver()[0].split('.')[0]) < 13:
            logger.warning('Apple Vision is not supported on macOS older than Ventura/13.0!')
            return

        try:
            import Vision
            import objc
        except ImportError:
            logger.warning('pyobjc not available, Apple Vision will not work!')
            return

        params = resolve_params(self.__class__, config)
        self.recognition_level = Vision.VNRequestTextRecognitionLevelFast if params['fast_mode'] else Vision.VNRequestTextRecognitionLevelAccurate
        self.language_correction = params['language_correction']
        self.language = [language, 'en']
        self._Vision = Vision
        self._objc = objc

        self.available = True
        self.log_capabilities()
        logger.info('Apple Vision ready')

    def _to_generic_result(self, response, img_width, img_height) -> OcrResult:
        lines = []
        for l in response:
            bbox_raw = l.boundingBox()
            bbox = BoundingBox(
                width=bbox_raw.size.width,
                height=bbox_raw.size.height,
                center_x=bbox_raw.origin.x + (bbox_raw.size.width / 2),
                center_y=(1 - bbox_raw.origin.y - bbox_raw.size.height / 2),
            )

            word = Word(
                text=l.text(),
                bounding_box=bbox
            )
            words = [word]

            line = Line(
                text=l.text(),
                bounding_box=bbox,
                words=words
            )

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
            engine_capabilities=self.capabilities,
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

    def _read(self, img: Image.Image) -> OcrResult:
        with self._objc.autorelease_pool():
            req = self._Vision.VNRecognizeTextRequest.alloc().init()

            req.setRevision_(self._Vision.VNRecognizeTextRequestRevision3)
            req.setRecognitionLevel_(self.recognition_level)
            req.setUsesLanguageCorrection_(self.language_correction)
            req.setRecognitionLanguages_(self.language)

            handler = self._Vision.VNImageRequestHandler.alloc().initWithData_options_(
                self._preprocess(img), None
            )

            success = handler.performRequests_error_([req], None)
            if not success[0]:
                raise RuntimeError('Unknown error!')

            return self._to_generic_result(req.results(), img.width, img.height)

    def _preprocess(self, img):
        return pil_image_to_bytes(img, 'tiff')
