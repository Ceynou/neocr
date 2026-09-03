"""
Azure Document Intelligence — cloud OCR via the prebuilt-read model
(configurable through the `model` parameter).

Requires an [azure] config section with endpoint and api_key. Language
detection is automatic.
"""

import io
from typing import Optional

from loguru import logger
from PIL import Image

from ...pipeline.base import BaseUnifiedEngine, Param, resolve_params
from ...pipeline.data_types import (
    EngineCapabilities,
    ImageProperties,
    Line,
    OcrResult,
    Paragraph,
    Word,
)
from ...pipeline.utils import input_to_pil_image, merge_bounding_boxes, pil_image_to_bytes, quad_to_bounding_box


class AzureDocumentIntelligenceEngine(BaseUnifiedEngine):
    name = 'azure'
    readable_name = 'Azure Document Intelligence'
    key = 'V'
    config_entry = 'azure'
    local = False
    languages = ['*']
    threading_support = True
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=True,
        word_bounding_boxes=True,
        lines=True,
        line_bounding_boxes=True,
        paragraphs=True,
        paragraph_bounding_boxes=True,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
    )
    requirements = ['azure-ai-documentintelligence']
    model_url = None
    SETTING_OVERRIDES = ['language']
    PARAMS = [
        Param('api_key', str, default=None, help='Azure Document Intelligence API key'),
        Param('endpoint', str, default=None, help='Azure Document Intelligence endpoint URL'),
        Param('model', str, default='prebuilt-read', help='Azure model id'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        logger.info('Loading dependencies for Azure Document Intelligence')
        try:
            from azure.ai.documentintelligence import DocumentIntelligenceClient
            from azure.core.credentials import AzureKeyCredential
            from azure.core.exceptions import ServiceRequestError
        except ImportError:
            logger.warning('Dependencies not available, Azure Document Intelligence will not work!')
            return

        self._ServiceRequestError = ServiceRequestError

        logger.info('Parsing Azure credentials')
        try:
            self.client = DocumentIntelligenceClient(endpoint=params['endpoint'], credential=AzureKeyCredential(params['api_key']))
            self.model_id = params['model']
            self.available = True
            self.log_capabilities()
            logger.info('Azure Document Intelligence ready')
        except:
            logger.warning('Error parsing Azure credentials, Azure Document Intelligence will not work!')

    def _convert_bbox(self, polygon, img_width, img_height):
        return quad_to_bounding_box(
            polygon[0], polygon[1],
            polygon[2], polygon[3],
            polygon[4], polygon[5],
            polygon[6], polygon[7],
            img_width, img_height
        )

    def _create_line_from_azure_line(self, azure_line, all_words, word_used, img_width, img_height):
        l_words = []
        for idx, azure_word in enumerate(all_words):
            if word_used[idx]:
                continue

            word_span = azure_word.span
            word_in_line = any(
                word_span.offset >= l_span.offset and (word_span.offset + word_span.length) <= (l_span.offset + l_span.length)
                for l_span in azure_line.spans
            )
            if word_in_line:
                word_used[idx] = True
                w_bbox = self._convert_bbox(azure_word.polygon, img_width, img_height)
                word = Word(text=azure_word.content, bounding_box=w_bbox)
                l_words.append(word)

        l_bbox = self._convert_bbox(azure_line.polygon, img_width, img_height)
        return Line(
            bounding_box=l_bbox,
            words=l_words,
            text=azure_line.content
        )

    def _to_generic_result(self, read_result, img_width, img_height, og_img_width, og_img_height):
        all_lines = []
        all_words = []
        for page in read_result.pages:
            if page.lines:
                all_lines.extend(page.lines)
            if page.words:
                all_words.extend(page.words)

        paragraphs = []
        line_used = [False] * len(all_lines)
        word_used = [False] * len(all_words)

        if read_result.paragraphs:
            sorted_paragraphs = sorted(read_result.paragraphs, key=lambda p: p.spans[0].offset if p.spans else 0)
            for azure_paragraph in sorted_paragraphs:
                p_lines = []
                for idx, azure_line in enumerate(all_lines):
                    if line_used[idx]:
                        continue

                    line_in_paragraph = any(
                        any(
                            l_span.offset >= p_span.offset and (l_span.offset + l_span.length) <= (p_span.offset + p_span.length)
                            for p_span in azure_paragraph.spans
                        )
                        for l_span in azure_line.spans
                    )
                    if line_in_paragraph:
                        line_used[idx] = True
                        p_lines.append(self._create_line_from_azure_line(azure_line, all_words, word_used, img_width, img_height))

                if p_lines:
                    if azure_paragraph.bounding_regions:
                        p_bbox = self._convert_bbox(azure_paragraph.bounding_regions[0].polygon, img_width, img_height)
                    else:
                        p_bbox = merge_bounding_boxes(p_lines)
                    paragraph = Paragraph(bounding_box=p_bbox, lines=p_lines)
                    paragraphs.append(paragraph)

        for idx, azure_line in enumerate(all_lines):
            if not line_used[idx]:
                line = self._create_line_from_azure_line(azure_line, all_words, word_used, img_width, img_height)
                paragraph = Paragraph(bounding_box=line.bounding_box, lines=[line])
                paragraphs.append(paragraph)

        return OcrResult(
            image_properties=ImageProperties(width=og_img_width, height=og_img_height),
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
        img_processed, img_width, img_height = self._preprocess(img)

        try:
            poller = self.client.begin_analyze_document(self.model_id, body=io.BytesIO(img_processed))
            read_result = poller.result()
        except self._ServiceRequestError:
            raise RuntimeError('Connection error!')
        except:
            raise RuntimeError('Unknown error!')

        return self._to_generic_result(read_result, img_width, img_height, img.width, img.height)

    def _preprocess(self, img):
        min_pixel_size = 50
        max_pixel_size = 10000

        if any(x < min_pixel_size for x in img.size):
            resize_factor = max(min_pixel_size / img.width, min_pixel_size / img.height)
            new_w = int(img.width * resize_factor)
            new_h = int(img.height * resize_factor)
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        if any(x > max_pixel_size for x in img.size):
            resize_factor = min(max_pixel_size / img.width, max_pixel_size / img.height)
            new_w = int(img.width * resize_factor)
            new_h = int(img.height * resize_factor)
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        return pil_image_to_bytes(img), img.width, img.height
