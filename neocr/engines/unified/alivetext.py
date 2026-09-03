"""
Apple Live Text — macOS on-device OCR via VisionKit's VKCImageAnalyzer
(macOS 13+). Not thread-safe (pumps the main CFRunLoop during requests).
"""

import platform
import sys
from typing import Optional

from loguru import logger
from PIL import Image

from ...pipeline.base import BaseUnifiedEngine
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


class AppleLiveTextEngine(BaseUnifiedEngine):
    name = 'alivetext'
    readable_name = 'Apple Live Text'
    key = 'D'
    config_entry = None
    local = True
    platforms = ['macOS']
    languages = ['*']
    threading_support = False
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
    requirements = ['pyobjc']
    SETTING_OVERRIDES = ['language']
    PARAMS = []

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        if sys.platform != 'darwin':
            return
        if int(platform.mac_ver()[0].split('.')[0]) < 13:
            logger.warning('Apple Live Text is not supported on macOS older than Ventura/13.0!')
            return

        try:
            import objc
            from AppKit import NSData, NSImage, NSBundle
            from CoreFoundation import CFRunLoopRunInMode, kCFRunLoopDefaultMode, CFRunLoopStop, CFRunLoopGetCurrent
        except ImportError:
            logger.warning('pyobjc not available, Apple Live Text will not work!')
            return

        app_info = NSBundle.mainBundle().infoDictionary()
        app_info['LSBackgroundOnly'] = '1'
        self.VKCImageAnalyzer = objc.lookUpClass('VKCImageAnalyzer')
        self.VKCImageAnalyzerRequest = objc.lookUpClass('VKCImageAnalyzerRequest')
        objc.registerMetaDataForSelector(
            b'VKCImageAnalyzer',
            b'processRequest:progressHandler:completionHandler:',
            {
                'arguments': {
                    3: {
                        'callable': {
                            'retval': {'type': b'v'},
                            'arguments': {
                                0: {'type': b'^v'},
                                1: {'type': b'd'},
                            }
                        }
                    },
                    4: {
                        'callable': {
                            'retval': {'type': b'v'},
                            'arguments': {
                                0: {'type': b'^v'},
                                1: {'type': b'@'},
                                2: {'type': b'@'},
                            }
                        }
                    }
                }
            }
        )
        self.language = [language, 'en']
        self._objc = objc
        self._NSData = NSData
        self._NSImage = NSImage
        self._CFRunLoopRunInMode = CFRunLoopRunInMode
        self._kCFRunLoopDefaultMode = kCFRunLoopDefaultMode
        self._CFRunLoopStop = CFRunLoopStop
        self._CFRunLoopGetCurrent = CFRunLoopGetCurrent

        self.available = True
        self.log_capabilities()
        logger.info('Apple Live Text ready')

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
        self.result = None

        with self._objc.autorelease_pool():
            analyzer = self.VKCImageAnalyzer.alloc().init()
            req = self.VKCImageAnalyzerRequest.alloc().initWithImage_requestType_(self._preprocess(img), 1)
            req.setLocales_(self.language)
            analyzer.processRequest_progressHandler_completionHandler_(req, lambda progress: None, self._process)

            self._CFRunLoopRunInMode(self._kCFRunLoopDefaultMode, 10.0, False)

        if self.result is None:
            raise RuntimeError('Unknown error!')

        return OcrResult(
            image_properties=ImageProperties(width=img.width, height=img.height),
            paragraphs=self.result,
            engine_capabilities=self.capabilities,
        )

    def _process(self, analysis, error):
        lines = []
        response_lines = analysis.allLines()
        if response_lines:
            for l in response_lines:
                words = []
                for i, w in enumerate(l.children()):
                    w_bbox = w.quad().boundingBox()
                    word = Word(
                        text=w.string(),
                        bounding_box=BoundingBox(
                            width=w_bbox.size.width,
                            height=w_bbox.size.height,
                            center_x=w_bbox.origin.x + (w_bbox.size.width / 2),
                            center_y=w_bbox.origin.y + (w_bbox.size.height / 2)
                        )
                    )
                    words.append(word)

                l_bbox = l.quad().boundingBox()
                line = Line(
                    text=l.string(),
                    bounding_box=BoundingBox(
                        width=l_bbox.size.width,
                        height=l_bbox.size.height,
                        center_x=l_bbox.origin.x + (l_bbox.size.width / 2),
                        center_y=l_bbox.origin.y + (l_bbox.size.height / 2)
                    ),
                    words=words
                )
                lines.append(line)

        if lines:
            p_bbox = merge_bounding_boxes(lines)
            paragraph = Paragraph(bounding_box=p_bbox, lines=lines)
            paragraphs = [paragraph]
        else:
            paragraphs = []

        self.result = paragraphs
        self._CFRunLoopStop(self._CFRunLoopGetCurrent())

    def _preprocess(self, img):
        image_bytes = pil_image_to_bytes(img, 'tiff')
        ns_data = self._NSData.dataWithBytes_length_(image_bytes, len(image_bytes))
        ns_image = self._NSImage.alloc().initWithData_(ns_data)
        return ns_image
