"""
OCRSpace — free/paid OCR API (api.ocr.space).

Requires an API key ([ocrspace] config section). Supports many languages
mapped from the global language code.
"""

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
from ...pipeline.utils import input_to_pil_image, limit_image_size, merge_bounding_boxes, rectangle_to_bounding_box


class OcrSpaceEngine(BaseUnifiedEngine):
    name = 'ocrspace'
    readable_name = 'OCRSpace'
    key = 'O'
    config_entry = 'ocrspace'
    local = False
    languages = ['*']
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
    SETTING_OVERRIDES = ['language']
    PARAMS = [
        Param('api_key', str, default=None, help='OCRSpace API key'),
        Param('file_size_limit', int, default=1000000, min=1, help='Max image file size in bytes'),
        Param('engine_version', int, default=2, min=1, max=2, help='OCR engine version'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        try:
            import curl_cffi
        except ImportError:
            logger.warning('curl_cffi not available, OCRSpace will not work!')
            return

        if not params['api_key']:
            logger.warning('No API key provided, OCRSpace will not work!')
            return

        self.api_key = params['api_key']
        self.file_size_limit = params['file_size_limit']
        self.engine_version = params['engine_version']
        self.language = language
        self._curl_cffi = curl_cffi

        self.available = True
        self.log_capabilities()
        logger.info('OCRSpace ready')

    def language_to_model_language(self, language):
        return {
            'ja': 'jpn',
            'zh': 'chs',
            'ko': 'kor',
            'ar': 'ara',
            'ru': 'rus',
            'el': 'gre',
            'th': 'tha',
        }.get(language, 'auto')

    def _convert_bbox(self, rect, img_width, img_height) -> BoundingBox:
        left, top, width, height = map(float, rect)
        return rectangle_to_bounding_box(left, top, left + width, top + height, img_width, img_height)

    def _to_generic_result(self, response, img_width, img_height, elapsed) -> OcrResult:
        lines = []
        for parsed_result in response['ParsedResults']:
            text_overlay = parsed_result.get('TextOverlay', {})
            for line_data in text_overlay.get('Lines', []):
                words = []
                for word_data in line_data['Words']:
                    word = Word(
                        text=word_data['WordText'],
                        bounding_box=self._convert_bbox(word_data, img_width, img_height),
                    )
                    words.append(word)
                line = Line(
                    text=line_data['LineText'],
                    bounding_box=merge_bounding_boxes(words),
                    words=words,
                )
                lines.append(line)

        paragraph = Paragraph(bounding_box=merge_bounding_boxes(lines), lines=lines)
        return OcrResult(
            image_properties=ImageProperties(width=img_width, height=img_height),
            engine_capabilities=self.capabilities,
            paragraphs=[paragraph],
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
        buffer, img_format, (req_width, req_height) = limit_image_size(img, self.file_size_limit)
        if not buffer:
            raise RuntimeError('Image is too big!')

        response = None
        for attempt in range(2):
            try:
                res = self._curl_cffi.post(
                    'https://api.ocr.space/parse/image',
                    files={f'file.{img_format}': buffer},
                    data={
                        'apikey': self.api_key,
                        'language': self.language_to_model_language(self.language),
                        'OCREngine': str(self.engine_version),
                        'isOverlayRequired': 'true',
                    },
                    timeout=20,
                )
                if res.status_code != 200:
                    if attempt == 0:
                        continue
                    raise RuntimeError('Connection error!')
                response = res.json()
                break
            except self._curl_cffi.requests.errors.Timeout:
                raise RuntimeError('Request timeout!')
            except self._curl_cffi.requests.errors.RequestsError:
                if attempt == 0:
                    continue
                raise RuntimeError('Connection error!')

        if isinstance(response, str) or response is None:
            raise RuntimeError('Unknown error!')
        if int(response.get('OCRExitCode', 1)) != 1 or response.get('IsErroredOnProcessing'):
            errors = response.get('ErrorMessage')
            if isinstance(errors, list):
                errors = errors[0]
            raise RuntimeError(errors or 'Unknown error!')

        return self._to_generic_result(response, req_width, req_height, None)
