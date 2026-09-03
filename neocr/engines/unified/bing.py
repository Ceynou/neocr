"""
Bing — remote OCR via the Bing image insights/visual search API.
Requires curl_cffi.
"""

import base64
import json
from typing import Optional
from urllib.parse import parse_qs, urlparse

from loguru import logger
from PIL import Image

from ...pipeline.base import BaseUnifiedEngine, resolve_params
from ...pipeline.data_types import (
    EngineCapabilities,
    ImageProperties,
    Line,
    OcrResult,
    Paragraph,
    Word,
)
from ...pipeline.utils import input_to_pil_image, limit_image_size, quad_to_bounding_box


class BingEngine(BaseUnifiedEngine):
    name = 'bing'
    readable_name = 'Bing'
    key = 'B'
    config_entry = None
    local = False
    languages = ['*']
    threading_support = True
    requirements = ['curl_cffi']
    SETTING_OVERRIDES = ['language', 'normalization_nfkc', 'normalization_cjk_spaces', 'normalization_strip_control', 'regex_filter']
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
    PARAMS = []

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        resolve_params(self.__class__, config)
        try:
            import curl_cffi
        except ImportError:
            logger.warning('curl_cffi not available, Bing will not work!')
            return

        self._curl_cffi = curl_cffi
        self.requests_session = curl_cffi.Session()

        self.available = True
        self.log_capabilities()
        logger.info('Bing ready')

    def _convert_bbox(self, quad):
        # Quirk preserved from the monolith: image dimensions are not passed, so coordinates remain in pixels (not normalized).
        return quad_to_bounding_box(
            quad['topLeft']['x'], quad['topLeft']['y'],
            quad['topRight']['x'], quad['topRight']['y'],
            quad['bottomRight']['x'], quad['bottomRight']['y'],
            quad['bottomLeft']['x'], quad['bottomLeft']['y']
        )

    def _to_generic_result(self, response, img_width, img_height, og_img_width, og_img_height):
        paragraphs = []
        text_tag = None
        for tag in response.get('tags', []):
            if tag.get('displayName') == '##TextRecognition':
                text_tag = tag
                break

        if text_tag:
            text_action = None
            for action in text_tag.get('actions', []):
                if action.get('_type') == 'ImageKnowledge/TextRecognitionAction':
                    text_action = action
                    break

            if text_action:
                for p in text_action.get('data', {}).get('regions', []):
                    lines = []
                    for l in p.get('lines', []):
                        words = []
                        for w in l.get('words', []):
                            word = Word(
                                text=w.get('text', ''),
                                bounding_box=self._convert_bbox(w['boundingBox'])
                            )
                            words.append(word)

                        line = Line(
                            text=l.get('text', ''),
                            bounding_box=self._convert_bbox(l['boundingBox']),
                            words=words
                        )
                        lines.append(line)

                    paragraph = Paragraph(
                        bounding_box=self._convert_bbox(p['boundingBox']),
                        lines=lines
                    )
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

    def _read(self, img: Image.Image) -> OcrResult:
        img_bytes, img_size = self._preprocess(img)
        if not img_bytes:
            raise RuntimeError('Image is too big!')

        upload_url = 'https://www.bing.com/images/search?view=detailv2&iss=sbiupload'
        upload_headers = {
            'origin': 'https://www.bing.com'
        }
        mp = self._curl_cffi.CurlMime()
        mp.addpart(name='imgurl', data='')
        mp.addpart(name='cbir', data='sbi')
        mp.addpart(name='imageBin', data=img_bytes)

        for _ in range(2):
            api_host = urlparse(upload_url).netloc
            try:
                res = self.requests_session.post(upload_url, headers=upload_headers, multipart=mp, allow_redirects=False, impersonate='chrome', timeout=20)
            except self._curl_cffi.requests.exceptions.Timeout:
                raise RuntimeError('Request timeout!')
            except self._curl_cffi.requests.exceptions.ConnectionError:
                raise RuntimeError('Connection error!')

            if res.status_code != 302:
                raise RuntimeError('Unknown error!')

            redirect_url = res.headers.get('Location')
            if not redirect_url:
                raise RuntimeError('Error getting redirect URL!')
            if not redirect_url.startswith('https://'):
                break
            upload_url = redirect_url

        parsed_url = urlparse(redirect_url)
        query_params = parse_qs(parsed_url.query)

        image_insights_token = query_params.get('insightsToken')
        if not image_insights_token:
            raise RuntimeError('Error getting token!')
        image_insights_token = image_insights_token[0]

        api_url = f'https://{api_host}/images/api/custom/knowledge'
        api_headers = {
            'origin': 'https://www.bing.com',
            'referer': f'https://www.bing.com/images/search?view=detailV2&insightstoken={image_insights_token}'
        }
        api_data_json = {
            'imageInfo': {'imageInsightsToken': image_insights_token, 'source': 'Url'},
            'knowledgeRequest': {'invokedSkills': ['OCR'], 'index': 1}
        }
        mp2 = self._curl_cffi.CurlMime()
        mp2.addpart(name='knowledgeRequest', content_type='application/json', data=json.dumps(api_data_json))

        try:
            res = self.requests_session.post(api_url, headers=api_headers, multipart=mp2, impersonate='chrome', timeout=20)
        except self._curl_cffi.requests.exceptions.Timeout:
            raise RuntimeError('Request timeout!')
        except self._curl_cffi.requests.exceptions.ConnectionError:
            raise RuntimeError('Connection error!')

        if res.status_code != 200:
            raise RuntimeError('Unknown error!')

        data = res.json()

        img_width, img_height = img_size
        return self._to_generic_result(data, img_width, img_height, img.width, img.height)

    def _preprocess(self, img):
        min_pixel_size = 50
        max_pixel_size = 4000
        max_byte_size = 767772
        res = None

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

        img_bytes, _, img_size = limit_image_size(img, max_byte_size)

        if img_bytes:
            res = base64.b64encode(img_bytes).decode('utf-8')

        return res, img_size
