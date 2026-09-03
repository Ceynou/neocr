"""
Google Vision — cloud OCR via the Google Cloud Vision API.

Requires a service account credentials file at
~/.config/google_vision.json. Language detection is automatic.
"""

from pathlib import Path
from typing import Optional

from loguru import logger

from ...pipeline.base import BaseUnifiedEngine, Param, resolve_params
from ...pipeline.data_types import (
    BoundingBox,
    EngineCapabilities,
    ImageProperties,
    Line,
    OcrResult,
    Paragraph,
    Symbol,
    Word,
)
from ...pipeline.utils import input_to_pil_image, merge_bounding_boxes, pil_image_to_bytes, quad_to_bounding_box


class GoogleVisionEngine(BaseUnifiedEngine):
    name = 'gvision'
    readable_name = 'Google Vision'
    key = 'G'
    config_entry = None
    local = False
    languages = ['*']
    threading_support = True
    capabilities = EngineCapabilities(
        symbols=True,
        symbol_bounding_boxes=True,
        words=True,
        word_bounding_boxes=True,
        lines=True,
        line_bounding_boxes=False,
        paragraphs=True,
        paragraph_bounding_boxes=True,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
    )
    requirements = ['google-cloud-vision', 'google-auth']
    model_url = None
    SETTING_OVERRIDES = ['language', 'normalization_nfkc', 'normalization_cjk_spaces', 'normalization_strip_control', 'regex_filter']
    PARAMS = [
        Param('credentials_path', str, default=None, help='Service account credentials file (default: ~/.config/google_vision.json)'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        logger.info('Loading dependencies for Google Vision')
        try:
            from google.cloud import vision
            from google.oauth2 import service_account
            from google.api_core.exceptions import ServiceUnavailable
        except ImportError:
            logger.warning('Dependencies not available, Google Vision will not work!')
            return

        self._vision = vision
        self._ServiceUnavailable = ServiceUnavailable

        logger.info('Parsing Google credentials')
        google_credentials_file = Path(params['credentials_path']) if params['credentials_path'] else Path.home() / '.config' / 'google_vision.json'
        try:
            google_credentials = service_account.Credentials.from_service_account_file(google_credentials_file)
            self.client = vision.ImageAnnotatorClient(credentials=google_credentials)
            self.available = True
            self.log_capabilities()
            logger.info('Google Vision ready')
        except:
            logger.warning('Error parsing Google credentials, Google Vision will not work!')

    def _break_type_to_char(self, break_type):
        if break_type == self._vision.TextAnnotation.DetectedBreak.BreakType.SPACE:
            return ' '
        elif break_type == self._vision.TextAnnotation.DetectedBreak.BreakType.SURE_SPACE:
            return ' '
        elif break_type == self._vision.TextAnnotation.DetectedBreak.BreakType.EOL_SURE_SPACE:
            return '\n'
        elif break_type == self._vision.TextAnnotation.DetectedBreak.BreakType.HYPHEN:
            return '-'
        elif break_type == self._vision.TextAnnotation.DetectedBreak.BreakType.LINE_BREAK:
            return '\n'
        return ''

    def _convert_bbox(self, quad, img_width, img_height):
        vertices = quad.vertices

        return quad_to_bounding_box(
            vertices[0].x, vertices[0].y,
            vertices[1].x, vertices[1].y,
            vertices[2].x, vertices[2].y,
            vertices[3].x, vertices[3].y,
            img_width, img_height
        )

    def _create_word_from_google_word(self, google_word, img_width, img_height):
        w_bbox = self._convert_bbox(google_word.bounding_box, img_width, img_height)

        w_separator = ''
        w_text_parts = []
        symbols = []
        for i, symbol in enumerate(google_word.symbols):
            s_separator = ''
            separator = None
            if hasattr(symbol, 'property') and hasattr(symbol.property, 'detected_break'):
                detected_break = symbol.property.detected_break
                s_separator = self._break_type_to_char(detected_break.type_)
                if i == len(google_word.symbols) - 1:
                    w_separator = s_separator
                else:
                    separator = s_separator
            s_text = symbol.text
            s_bbox = self._convert_bbox(symbol.bounding_box, img_width, img_height)
            symbol = Symbol(
                text=s_text,
                bounding_box=s_bbox,
                separator=s_separator
            )
            symbols.append(symbol)
            w_text_parts.append(s_text)
            if separator:
                w_text_parts.append(separator)
        word_text = ''.join(w_text_parts)

        return Word(
            text=word_text,
            bounding_box=w_bbox,
            separator=w_separator,
            symbols=symbols
        )

    def _create_lines_from_google_paragraph(self, google_paragraph, p_bbox, img_width, img_height):
        lines = []
        words = []
        for google_word in google_paragraph.words:
            word = self._create_word_from_google_word(google_word, img_width, img_height)
            words.append(word)
            if word.separator == '\n':
                line = Line(bounding_box=BoundingBox(0, 0, 0, 0), words=words)
                lines.append(line)
                words = []

        if len(lines) == 1:
            lines[0].bounding_box = p_bbox
        else:
            for line in lines:
                l_bbox = merge_bounding_boxes(line.words, True)
                line.bounding_box = l_bbox

        return lines

    def _to_generic_result(self, full_text_annotation, img_width, img_height):
        paragraphs = []

        if full_text_annotation:
            for page in full_text_annotation.pages:
                if page.width == img_width and page.height == img_height:
                    for block in page.blocks:
                        for google_paragraph in block.paragraphs:
                            p_bbox = self._convert_bbox(google_paragraph.bounding_box, img_width, img_height)
                            lines = self._create_lines_from_google_paragraph(google_paragraph, p_bbox, img_width, img_height)
                            paragraph = Paragraph(bounding_box=p_bbox, lines=lines)
                            paragraphs.append(paragraph)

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
        image_bytes = self._preprocess(img)
        image = self._vision.Image(content=image_bytes)

        try:
            response = self.client.document_text_detection(image=image)
        except self._ServiceUnavailable:
            raise RuntimeError('Connection error!')
        except Exception:
            raise RuntimeError('Unknown error!')

        return self._to_generic_result(response.full_text_annotation, img.width, img.height)

    def _preprocess(self, img):
        return pil_image_to_bytes(img)
