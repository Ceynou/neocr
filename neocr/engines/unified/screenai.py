"""
Chrome Screen AI — local OCR component used by Chrome, distributed as a
CIPD package.

The runtime library is downloaded via CIPD into ~/.config/screen_ai/resources
and loaded through ctypes. Requires protobuf for parsing the
VisualAnnotation response.
"""

import os
import platform
import sys
import urllib.request
from math import cos, radians, sin
from pathlib import Path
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
    Symbol,
    Word,
)
from ...pipeline.utils import input_to_pil_image, merge_bounding_boxes

try:
    import ctypes
    from google.protobuf.json_format import MessageToDict
except ImportError:
    ctypes = None
    MessageToDict = None

LIBRARY_NAME = 'chrome_screen_ai.dll' if sys.platform == 'win32' else 'libchromescreenai.so'


def cipd_platforms(system=None, machine=None):
    """(platform of the CIPD client, name of the Screen AI package) for a computer.

    Google publishes linux (x86-64 only), mac-amd64, mac-arm64, windows-386 and
    windows-amd64; the package name is None elsewhere.
    """
    system = (system or platform.system()).lower()
    machine = (machine or platform.machine()).lower()
    system = {'darwin': 'mac'}.get(system, system)
    arch = {'x86_64': 'amd64', 'aarch64': 'arm64', 'x86': '386', 'i386': '386', 'i686': '386'}.get(machine, machine)
    client = f'{system}-{arch}'
    package = 'linux' if client == 'linux-amd64' else client
    published = ('linux', 'mac-amd64', 'mac-arm64', 'windows-386', 'windows-amd64')
    return client, package if package in published else None


class ChromeScreenAIEngine(BaseUnifiedEngine):
    name = 'screenai'
    readable_name = 'Chrome Screen AI'
    key = 'J'
    config_entry = None
    local = True
    languages = ['*']
    platforms = []
    threading_support = True
    requirements = ['protobuf']
    model_url = 'https://chrome-infra-packages.appspot.com/p/chromium/third_party/screen-ai'
    SETTING_OVERRIDES = ['language', 'normalization_nfkc', 'normalization_cjk_spaces', 'normalization_strip_control', 'regex_filter']
    # It returns Japanese ruby as lines and often splits a balloon into its columns.
    RECOMMENDED_PROCESSING = {'furigana_filter': True, 'merge_close_paragraphs': True}
    capabilities = EngineCapabilities(
        symbols=True,
        symbol_bounding_boxes=True,
        words=True,
        word_bounding_boxes=True,
        lines=True,
        line_bounding_boxes=True,
        paragraphs=True,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
    )
    PARAMS = [
        Param('light_mode', bool, default=False, help='Light mode (faster, less accurate)'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        if ctypes is None or MessageToDict is None:
            logger.warning('Dependencies not available, Chrome Screen AI will not work!')
            return

        try:
            from ...screenai_protos.chrome_screen_ai_pb2 import VisualAnnotation
        except ImportError:
            logger.warning('Dependencies not available, Chrome Screen AI will not work!')
            return

        self._visual_annotation = VisualAnnotation

        self.model_dir = Path.home() / '.config' / 'screen_ai' / 'resources'

        if not self._download_files_if_needed():
            return

        @ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_char_p)
        def get_file_content_size(p):
            path = self.model_dir / p.decode('utf-8')
            return os.path.getsize(path) if path.exists() else 0

        @ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_void_p)
        def get_file_content(p, s, ptr):
            path = self.model_dir / p.decode('utf-8')
            if path.exists():
                with open(path, 'rb') as f:
                    ctypes.memmove(ptr, f.read(s), s)

        class SkColorInfo(ctypes.Structure):
            _fields_ = [('fColorSpace', ctypes.c_void_p), ('fColorType', ctypes.c_int32), ('fAlphaType', ctypes.c_int32)]
        class SkISize(ctypes.Structure):
            _fields_ = [('fWidth', ctypes.c_int32), ('fHeight', ctypes.c_int32)]
        class SkImageInfo(ctypes.Structure):
            _fields_ = [('fColorInfo', SkColorInfo), ('fDimensions', SkISize)]
        class SkPixmap(ctypes.Structure):
            _fields_ = [('fPixels', ctypes.c_void_p), ('fRowBytes', ctypes.c_size_t), ('fInfo', SkImageInfo)]
        class SkBitmap(ctypes.Structure):
            _fields_ = [('fPixelRef', ctypes.c_void_p), ('fPixmap', SkPixmap), ('fFlags', ctypes.c_uint32)]

        self.get_file_content_size = get_file_content_size
        self.get_file_content = get_file_content
        self.SkBitmap = SkBitmap

        dll_mode = os.RTLD_LAZY if hasattr(os, 'RTLD_LAZY') else ctypes.DEFAULT_MODE
        self.screen_ai = ctypes.CDLL(str(self.model_dir / LIBRARY_NAME), mode=dll_mode)
        self.screen_ai.SetFileContentFunctions.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.screen_ai.InitOCRUsingCallback.restype = ctypes.c_bool
        self.screen_ai.SetOCRLightMode.argtypes = [ctypes.c_bool]
        self.screen_ai.PerformOCR.argtypes = [ctypes.POINTER(self.SkBitmap), ctypes.POINTER(ctypes.c_uint32)]
        self.screen_ai.PerformOCR.restype = ctypes.c_void_p
        self.screen_ai.FreeLibraryAllocatedCharArray.argtypes = [ctypes.c_void_p]
        self.screen_ai.GetMaxImageDimension.restype = ctypes.c_uint32

        self.screen_ai.SetFileContentFunctions(self.get_file_content_size, self.get_file_content)
        self.screen_ai.InitOCRUsingCallback()
        self.screen_ai.SetOCRLightMode(params['light_mode'])
        self.max_pixel_size = self.screen_ai.GetMaxImageDimension()

        self.available = True
        self.log_capabilities()
        logger.info('Chrome Screen AI ready')

    def _download_files_if_needed(self):
        if (self.model_dir / LIBRARY_NAME).is_file():
            return True
        from ..models import downloads_disabled
        if downloads_disabled():
            logger.warning(f'Chrome Screen AI resources are not cached: {self.model_dir}. Set allow_model_downloads = true to download them (about 100 MB)')
            return False

        import subprocess
        import tempfile

        target_path = self.model_dir.parent
        logger.info(f'Downloading screen AI files to {target_path}')

        cipd_platform, package = cipd_platforms()
        if not package:
            logger.warning(f'Google does not publish Chrome Screen AI for {cipd_platform}')
            return False
        package_name = f'chromium/third_party/screen-ai/{package}'
        ensure_content = f'{package_name} latest\n'

        with tempfile.TemporaryDirectory() as temp_dir:
            cipd_bin = 'cipd.exe' if sys.platform == 'win32' else 'cipd'
            cipd_path = os.path.join(temp_dir, cipd_bin)
            cipd_url = f'https://chrome-infra-packages.appspot.com/client?platform={cipd_platform}&version=latest'

            try:
                urllib.request.urlretrieve(cipd_url, cipd_path)
                if sys.platform != 'win32':
                    os.chmod(cipd_path, 0o755)
            except:
                logger.warning('Unable to download temporary CIPD client, Chrome Screen AI will not work!')
                return False

            cmd = [cipd_path, 'export', '-root', str(target_path), '-ensure-file', '-']
            creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
            try:
                subprocess.run(cmd, input=ensure_content, text=True, check=True, creationflags=creationflags)
            except:
                logger.warning('Unable to download screen AI files, Chrome Screen AI will not work!')
                return False

        return True

    def _normalize_bbox(self, bbox, img_width, img_height):
        x1 = bbox.get('x', 0)
        y1 = bbox.get('y', 0)
        width = bbox.get('width', 0)
        height = bbox.get('height', 0)
        angle = bbox.get('angle', 0)

        angle_rad = radians(angle)
        cx_offset = (width / 2) * cos(angle_rad) - (height / 2) * sin(angle_rad)
        cy_offset = (width / 2) * sin(angle_rad) + (height / 2) * cos(angle_rad)
        center_x = x1 + cx_offset
        center_y = y1 + cy_offset

        return BoundingBox(
            center_x=center_x / img_width,
            center_y=center_y / img_height,
            width=width / img_width,
            height=height / img_height,
            rotation_z=angle_rad
        )

    def _to_generic_result(self, response, img_width, img_height, og_img_width, og_img_height):
        lines_by_block = {}
        for l in response.get('lines', []):
            block_id = l.get('block_id', 0)
            words = []
            for w in l.get('words', []):
                symbols = []
                for s in w.get('symbols', []):
                    s_bbox = s.get('bounding_box', {})
                    symbol = Symbol(
                        text=s.get('utf8_string', ''),
                        bounding_box=self._normalize_bbox(s_bbox, img_width, img_height)
                    )
                    symbols.append(symbol)

                w_bbox = w.get('bounding_box', {})
                word = Word(
                    text=w.get('utf8_string', ''),
                    bounding_box=self._normalize_bbox(w_bbox, img_width, img_height),
                    symbols=symbols
                )
                words.append(word)

            l_bbox = l.get('bounding_box', {})
            writing_direction = l.get('direction')
            if writing_direction:
                writing_direction = writing_direction.replace('DIRECTION_', '')

            line = Line(
                text=l.get('utf8_string', ''),
                bounding_box=self._normalize_bbox(l_bbox, img_width, img_height),
                words=words,
                writing_direction=writing_direction
            )
            if block_id not in lines_by_block:
                lines_by_block[block_id] = []
            lines_by_block[block_id].append(line)

        paragraphs = []
        for block_id in sorted(lines_by_block.keys()):
            lines = lines_by_block[block_id]

            p_bbox = merge_bounding_boxes(lines)

            paragraph = Paragraph(
                bounding_box=p_bbox,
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
        img_bytes, img_width, img_height = self._preprocess(img)

        bitmap = self.SkBitmap()
        bitmap.fPixmap.fPixels = ctypes.cast(ctypes.c_char_p(img_bytes), ctypes.c_void_p)
        bitmap.fPixmap.fRowBytes = img_width * 4
        bitmap.fPixmap.fInfo.fColorInfo.fColorType = 4
        bitmap.fPixmap.fInfo.fColorInfo.fAlphaType = 1
        bitmap.fPixmap.fInfo.fDimensions.fWidth = img_width
        bitmap.fPixmap.fInfo.fDimensions.fHeight = img_height

        output_length = ctypes.c_uint32(0)

        result_ptr = self.screen_ai.PerformOCR(ctypes.byref(bitmap), ctypes.byref(output_length))

        if not result_ptr:
            raise RuntimeError('Unknown error!')

        proto_bytes = ctypes.string_at(result_ptr, output_length.value)
        self.screen_ai.FreeLibraryAllocatedCharArray(result_ptr)
        response_proto = self._visual_annotation()
        response_proto.ParseFromString(proto_bytes)
        response_dict = MessageToDict(response_proto, preserving_proto_field_name=True)

        return self._to_generic_result(response_dict, img_width, img_height, img.width, img.height)

    def _preprocess(self, img):
        if any(x > self.max_pixel_size for x in img.size):
            resize_factor = min(self.max_pixel_size / img.width, self.max_pixel_size / img.height)
            new_w = int(img.width * resize_factor)
            new_h = int(img.height * resize_factor)
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        return img.convert('RGBA').tobytes(), img.width, img.height
