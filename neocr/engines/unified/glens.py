"""
Google Lens — remote OCR via the Lens overlay API used by Chrome
(lensfrontend-pa.googleapis.com). Requires protobuf and curl_cffi.
"""

from math import sqrt
from typing import Optional

from loguru import logger
from PIL import Image

from ...pipeline.base import BaseUnifiedEngine, resolve_params
from ...pipeline.data_types import (
    BoundingBox,
    EngineCapabilities,
    ImageProperties,
    Line,
    OcrResult,
    Paragraph,
    Word,
)
from ...pipeline.utils import input_to_pil_image, pil_image_to_bytes


class GoogleLensEngine(BaseUnifiedEngine):
    name = 'glens'
    readable_name = 'Google Lens'
    key = 'l'
    config_entry = None
    local = False
    languages = ['*']
    threading_support = True
    requirements = ['protobuf', 'curl_cffi']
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
            import random

            import curl_cffi
            from google.protobuf.json_format import MessageToDict
            from ...lens_protos.lens_overlay_filters_pb2 import AUTO_FILTER
            from ...lens_protos.lens_overlay_platform_pb2 import PLATFORM_WEB
            from ...lens_protos.lens_overlay_server_pb2 import LensOverlayServerRequest, LensOverlayServerResponse
            from ...lens_protos.lens_overlay_surface_pb2 import SURFACE_CHROMIUM
        except ImportError:
            logger.warning('Dependencies not available, Google Lens will not work!')
            return

        self._random = random
        self._curl_cffi = curl_cffi
        self._message_to_dict = MessageToDict
        self._lens_overlay_server_request = LensOverlayServerRequest
        self._lens_overlay_server_response = LensOverlayServerResponse
        self._platform_web = PLATFORM_WEB
        self._surface_chromium = SURFACE_CHROMIUM
        self._auto_filter = AUTO_FILTER

        self.available = True
        self.log_capabilities()
        logger.info('Google Lens ready')

    def _to_generic_result(self, response, img_width, img_height):
        paragraphs = []
        if 'objects_response' in response and 'text' in response['objects_response']:
            text_data = response['objects_response']['text']
            if 'text_layout' in text_data:
                for p in text_data['text_layout'].get('paragraphs', []):
                    lines = []
                    for l in p.get('lines', []):
                        words = []
                        for w in l.get('words', []):
                            w_bbox = w.get('geometry', {}).get('bounding_box', {})
                            word = Word(
                                text=w.get('plain_text', ''),
                                separator=w.get('text_separator'),
                                bounding_box=BoundingBox(
                                    center_x=w_bbox.get('center_x'),
                                    center_y=w_bbox.get('center_y'),
                                    width=w_bbox.get('width'),
                                    height=w_bbox.get('height'),
                                    rotation_z=w_bbox.get('rotation_z')
                                )
                            )
                            words.append(word)

                        l_bbox = l.get('geometry', {}).get('bounding_box', {})
                        line = Line(
                            bounding_box=BoundingBox(
                                center_x=l_bbox.get('center_x'),
                                center_y=l_bbox.get('center_y'),
                                width=l_bbox.get('width'),
                                height=l_bbox.get('height'),
                                rotation_z=l_bbox.get('rotation_z')
                            ),
                            words=words
                        )
                        lines.append(line)

                    p_bbox = p.get('geometry', {}).get('bounding_box', {})
                    writing_direction = p.get('writing_direction')
                    if writing_direction:
                        writing_direction = writing_direction.replace('WRITING_DIRECTION_', '')

                    paragraph = Paragraph(
                        bounding_box=BoundingBox(
                            center_x=p_bbox.get('center_x'),
                            center_y=p_bbox.get('center_y'),
                            width=p_bbox.get('width'),
                            height=p_bbox.get('height'),
                            rotation_z=p_bbox.get('rotation_z')
                        ),
                        lines=lines,
                        writing_direction=writing_direction
                    )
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

    def _read(self, img: Image.Image) -> OcrResult:
        request = self._lens_overlay_server_request()

        request.objects_request.request_context.request_id.uuid = self._random.randint(0, 2**64 - 1)
        request.objects_request.request_context.request_id.sequence_id = 0
        request.objects_request.request_context.request_id.image_sequence_id = 0
        request.objects_request.request_context.request_id.analytics_id = self._random.randbytes(16)
        request.objects_request.request_context.request_id.routing_info.Clear()

        request.objects_request.request_context.client_context.platform = self._platform_web
        request.objects_request.request_context.client_context.surface = self._surface_chromium

        request.objects_request.request_context.client_context.locale_context.language = 'ja'
        request.objects_request.request_context.client_context.locale_context.region = 'Asia/Tokyo'
        request.objects_request.request_context.client_context.locale_context.time_zone = ''

        request.objects_request.request_context.client_context.app_id = ''

        filter = request.objects_request.request_context.client_context.client_filters.filter.add()
        filter.filter_type = self._auto_filter

        img_bytes, img_width, img_height = self._preprocess(img)
        request.objects_request.image_data.payload.image_bytes = img_bytes
        request.objects_request.image_data.image_metadata.width = img_width
        request.objects_request.image_data.image_metadata.height = img_height

        payload = request.SerializeToString()

        headers = {
            'Host': 'lensfrontend-pa.googleapis.com',
            'Connection': 'keep-alive',
            'Content-Type': 'application/x-protobuf',
            'X-Goog-Api-Key': 'AIzaSyDr2UxVnv_U85AbhhY8XSHSIavUW0DC-sY',
            'Sec-Fetch-Mode': 'no-cors',
            'Sec-Fetch-Dest': 'empty'
        }

        try:
            res = self._curl_cffi.post('https://lensfrontend-pa.googleapis.com/v1/crupload', data=payload, headers=headers, impersonate='chrome', timeout=20)
        except self._curl_cffi.requests.exceptions.Timeout:
            raise RuntimeError('Request timeout!')
        except self._curl_cffi.requests.exceptions.ConnectionError:
            raise RuntimeError('Connection error!')

        if res.status_code != 200:
            raise RuntimeError('Unknown error!')

        response_proto = self._lens_overlay_server_response()
        response_proto.ParseFromString(res.content)
        response_dict = self._message_to_dict(response_proto, preserving_proto_field_name=True)

        return self._to_generic_result(response_dict, img.width, img.height)

    def _preprocess(self, img):
        if img.width * img.height > 3000000:
            aspect_ratio = img.width / img.height
            new_w = int(sqrt(3000000 * aspect_ratio))
            new_h = int(new_w / aspect_ratio)
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        return pil_image_to_bytes(img), img.width, img.height
