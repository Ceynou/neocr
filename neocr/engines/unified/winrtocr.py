"""
WinRT OCR — Windows on-device OCR via the Windows.Media.Ocr runtime.

Hybrid engine: runs locally on Windows 10+ (winocrfix), on other platforms
it delegates to a remote bridge via the `url` key of the [winrtocr] config
section.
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


class WinRTOCREngine(BaseUnifiedEngine):
    name = 'winrtocr'
    readable_name = 'WinRT OCR'
    key = 'W'
    config_entry = 'winrtocr'
    local = True
    platforms = []
    languages = ['ja', 'en', 'zh', 'ko', 'de', 'fr', 'es', 'it', 'pt', 'ru', 'ar', 'hi', 'th', 'vi', 'id', 'nl', 'sv', 'pl', 'tr', 'el', 'he', 'da', 'fi', 'nb', 'cs', 'hu', 'ro', 'uk']
    threading_support = True
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=True,
        word_bounding_boxes=True,
        lines=True,
        line_bounding_boxes=False,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
    )
    requirements = ['winocrfix', 'curl_cffi']
    SETTING_OVERRIDES = ['language']
    PARAMS = [
        Param('url', str, default=None, help='URL for WinRT OCR service (ignored on Windows)'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        self.language = language

        if sys.platform == 'win32':
            if int(platform.release()) < 10:
                logger.warning('WinRT OCR is not supported on Windows older than 10!')
                return
            try:
                import winocrfix
            except ImportError:
                logger.warning('Dependencies not available, WinRT OCR will not work!')
                return
            self._winocr = winocrfix
        else:
            url = params['url']
            if not url:
                logger.warning('Error reading URL from config, WinRT OCR will not work!')
                return
            try:
                import curl_cffi
            except ImportError:
                logger.warning('curl_cffi not available, WinRT OCR will not work!')
                return
            self.url = url
            self._curl_cffi = curl_cffi

        self.available = True
        self.log_capabilities()
        logger.info('WinRT OCR ready')

    def _normalize_bbox(self, rect, img_width, img_height) -> BoundingBox:
        x_norm = rect['x'] / img_width
        y_norm = rect['y'] / img_height
        width_norm = rect['width'] / img_width
        height_norm = rect['height'] / img_height

        center_x = x_norm + (width_norm / 2)
        center_y = y_norm + (height_norm / 2)

        return BoundingBox(
            center_x=center_x,
            center_y=center_y,
            width=width_norm,
            height=height_norm
        )

    def _to_generic_result(self, response, img_width, img_height) -> OcrResult:
        lines = []
        for l in response.get('lines', []):
            words = []
            for i, w in enumerate(l.get('words', [])):
                word = Word(
                    text=w.get('text', ''),
                    bounding_box=self._normalize_bbox(w['bounding_rect'], img_width, img_height)
                )
                words.append(word)

            l_bbox = merge_bounding_boxes(words)
            line = Line(
                text=l.get('text', ''),
                bounding_box=l_bbox,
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
        if sys.platform == 'win32':
            res = self._winocr.recognize_pil_sync(img, lang=self.language)
        else:
            params = {'lang': self.language}
            try:
                res = self._curl_cffi.post(self.url, params=params, data=self._preprocess(img), timeout=3)
            except self._curl_cffi.requests.exceptions.Timeout:
                raise RuntimeError('Request timeout!')
            except self._curl_cffi.requests.exceptions.ConnectionError:
                raise RuntimeError('Connection error!')

            if res.status_code != 200:
                raise RuntimeError('Unknown error!')

            res = res.json()

        return self._to_generic_result(res, img.width, img.height)

    def _preprocess(self, img):
        return pil_image_to_bytes(img, png_compression=1)
