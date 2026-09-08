"""
OneOCR — Microsoft's OCR model shipped with the Windows 11 Snipping Tool.

Hybrid engine: runs locally on Windows 10+ (oneocr pip package, model files
extracted from the Snipping Tool appx into ~/.config/oneocr), on other
platforms it delegates to a remote bridge via the `url` key of the [oneocr]
config section.
"""

import platform
import sys
from pathlib import Path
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
from ...pipeline.utils import (
    input_to_pil_image,
    merge_bounding_boxes,
    pil_image_to_bytes,
    quad_to_bounding_box,
)


class OneOCREngine(BaseUnifiedEngine):
    name = 'oneocr'
    readable_name = 'OneOCR'
    key = 'Z'
    config_entry = 'oneocr'
    local = True
    platforms = []
    languages = ['*']  # Native/remote engine model languages; no verified fixed ja/en restriction.
    threading_support = True
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=True,
        word_bounding_boxes=True,
        lines=True,
        line_bounding_boxes=True,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
    )
    requirements = ['oneocr', 'curl_cffi']
    SETTING_OVERRIDES = ['language']
    PARAMS = [
        Param('url', str, default=None, help='URL for OneOCR service (ignored on Windows)'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)

        if sys.platform == 'win32':
            if int(platform.release()) < 10:
                logger.warning('OneOCR is not supported on Windows older than 10!')
                return

            try:
                import oneocr
            except ImportError:
                logger.warning('Dependencies not available, OneOCR will not work!')
                return
            self._oneocr = oneocr

            if self._copy_files_if_needed():
                try:
                    self.model = oneocr.OcrEngine()
                except RuntimeError as e:
                    logger.warning(str(e) + ', OneOCR will not work!')
                else:
                    self.available = True
                    self.log_capabilities()
                    logger.info('OneOCR ready')
        else:
            url = params['url']
            if not url:
                logger.warning('Error reading URL from config, OneOCR will not work!')
                return
            try:
                import curl_cffi
            except ImportError:
                logger.warning('curl_cffi not available, OneOCR will not work!')
                return
            self.url = url
            self._curl_cffi = curl_cffi

            self.available = True
            self.log_capabilities()
            logger.info('OneOCR ready')

    def _copy_files_if_needed(self):
        target_path = Path.home() / '.config' / 'oneocr'
        files_to_copy = ['oneocr.dll', 'oneocr.onemodel', 'onnxruntime.dll']
        copy_needed = False

        for filename in files_to_copy:
            file_target_path = target_path / filename
            if not file_target_path.exists():
                copy_needed = True

        if not copy_needed:
            return True

        if int(platform.release()) < 11:
            logger.warning(f'Unable to find OneOCR files in {target_path}, OneOCR will not work!')
            return False

        import subprocess
        import shutil

        logger.info(f'Copying OneOCR files to {target_path}')

        cmd = ['powershell', '-Command', 'Get-AppxPackage Microsoft.ScreenSketch | Select-Object -ExpandProperty InstallLocation']
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
            snipping_path = result.stdout.strip()
        except:
            snipping_path = None

        if not snipping_path:
            logger.warning('Error getting Snipping Tool folder, OneOCR will not work!')
            return False

        source_path = Path(snipping_path) / 'SnippingTool'
        if not source_path.exists():
            logger.warning('Error getting OneOCR SnippingTool folder, OneOCR will not work!')
            return False

        target_path.mkdir(parents=True, exist_ok=True)

        for filename in files_to_copy:
            file_source_path = source_path / filename
            file_target_path = target_path / filename

            if file_source_path.exists():
                try:
                    shutil.copy2(file_source_path, file_target_path)
                except Exception as e:
                    logger.warning(f'Error copying {file_source_path}: {e}, OneOCR will not work!')
                    return False
            else:
                logger.warning(f'File not found {file_source_path}, OneOCR will not work!')
                return False
        return True

    def _convert_bbox(self, rect, img_width, img_height):
        return quad_to_bounding_box(
            rect['x1'], rect['y1'],
            rect['x2'], rect['y2'],
            rect['x3'], rect['y3'],
            rect['x4'], rect['y4'],
            img_width, img_height
        )

    def _to_generic_result(self, response, img_width, img_height, og_img_width, og_img_height) -> OcrResult:
        lines = []
        for l in response.get('lines', []):
            words = []
            for i, w in enumerate(l.get('words', [])):
                word = Word(
                    text=w.get('text', ''),
                    bounding_box=self._convert_bbox(w['bounding_rect'], img_width, img_height)
                )
                words.append(word)

            line = Line(
                text=l.get('text', ''),
                bounding_box=self._convert_bbox(l['bounding_rect'], img_width, img_height),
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
            image_properties=ImageProperties(width=og_img_width, height=og_img_height),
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
            img_processed = self._preprocess_windows(img)
            img_width, img_height = img_processed.size
            try:
                raw_res = self.model.recognize_pil(img_processed)
            except RuntimeError as e:
                raise RuntimeError(str(e))
        else:
            img_processed, img_width, img_height = self._preprocess_notwindows(img)
            try:
                res = self._curl_cffi.post(self.url, data=img_processed, timeout=3)
            except self._curl_cffi.requests.exceptions.Timeout:
                raise RuntimeError('Request timeout!')
            except self._curl_cffi.requests.exceptions.ConnectionError:
                raise RuntimeError('Connection error!')

            if res.status_code != 200:
                raise RuntimeError('Unknown error!')

            raw_res = res.json()

        if 'error' in raw_res:
            raise RuntimeError(raw_res['error'])

        return self._to_generic_result(raw_res, img_width, img_height, img.width, img.height)

    def _preprocess_windows(self, img):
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

        return img

    def _preprocess_notwindows(self, img):
        img = self._preprocess_windows(img)
        return pil_image_to_bytes(img, png_compression=1), img.width, img.height
