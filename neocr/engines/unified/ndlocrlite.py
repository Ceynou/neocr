"""
NDLOCR-Lite — full OCR pipeline from the Japanese National Diet Library.

Composes the composable NDL engines (DEIM detector + PARSEQ cascade
recognizer) with the original XML-based reading order and layout grouping
(xy-cut algorithm), reproducing the upstream ndlocr-lite output: paragraphs
of lines in proper Japanese reading order.

Vendored parser and reading order from
https://github.com/ndl-lab/ndlocr-lite (see _vendor/ndlocr_lite/LICENCE).
Requires extra deps: lxml, networkx, tqdm, pyyaml, onnxruntime.

Config passthrough: this engine declares no parameters of its own
(PARAMS = []); the config dict is forwarded as-is to the NdlDeimDetector
and NdlParseqRecognizer sub-engines, whose PARAMS schemas (see
engines/detectors/ndl_deim.py and engines/recognizers/ndl_parseq.py)
describe the accepted keys.
"""

import xml.etree.ElementTree as ET
from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.detectors.ndl_deim import LINE_CLASSES, NDL_CLASSES, NdlDeimDetector
from ...engines.recognizers.ndl_parseq import NdlParseqRecognizer
from ...pipeline.base import BaseUnifiedEngine
from ...pipeline.data_types import (
    EngineCapabilities,
    ImageProperties,
    Line,
    OcrResult,
    Paragraph,
    Word,
    BoundingBox,
)
from ...pipeline.utils import input_to_pil_image, quad_to_bounding_box, merge_bounding_boxes


class NdlOcrLiteEngine(BaseUnifiedEngine):
    name = 'ndlocrlite'
    readable_name = 'NDLOCR-Lite'
    key = 'H'
    config_entry = 'ndlocrlite'
    local = True
    languages = ['ja']
    threading_support = True
    requirements = ['onnxruntime', 'pyyaml', 'lxml', 'networkx', 'tqdm']
    model_url = 'https://github.com/ndl-lab/ndlocr-lite'
    SETTING_OVERRIDES = ['language', 'reorder_text']
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=True,
        paragraphs=True,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=True,
        detection_confidence=True,
        recognition_confidence=False,
    )
    PARAMS = []

    def __init__(self, config: Optional[dict] = None):
        config = dict(config or {})
        try:
            from ...engines._vendor.ndlocr_lite.ndl_parser import convert_to_xml_string3
            from ...engines._vendor.ndlocr_lite.reading_order.xy_cut.eval import eval_xml
        except ImportError as e:
            logger.warning(f'Dependencies not available ({e}), NDLOCR-Lite will not work!')
            return
        self._convert_to_xml_string3 = convert_to_xml_string3
        self._eval_xml = eval_xml

        self.detector = NdlDeimDetector(config)
        self.recognizer = NdlParseqRecognizer(config)
        if not self.detector.available or not self.recognizer.available:
            logger.warning('NDL detector/recognizer unavailable, NDLOCR-Lite will not work!')
            return

        self.available = True
        self.log_capabilities()
        logger.info('NDLOCR-Lite ready')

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
        img_width, img_height = img.size
        img_np = np.asarray(img.convert('RGB'))

        detection_result = self.detector.detect_bboxes(img)
        detections = detection_result.detections

        # split detections by class, mirroring the upstream flow
        resultobj = [dict(), dict()]
        resultobj[0][0] = []
        for i in range(17):
            resultobj[1][i] = []
        for det in detections:
            x1 = min(p[0] for p in det.polygon)
            y1 = min(p[1] for p in det.polygon)
            x2 = max(p[0] for p in det.polygon)
            y2 = max(p[1] for p in det.polygon)
            conf = det.confidence if det.confidence is not None else 0.0
            char_count = (det.metadata or {}).get('pred_char_count', 100)
            class_index = det.class_index if det.class_index is not None else 1
            if class_index == 0:
                resultobj[0][0].append([x1, y1, x2, y2])
            resultobj[1][class_index].append([x1, y1, x2, y2, conf, char_count])

        classeslist = list(NDL_CLASSES.values())
        xmlstr = self._convert_to_xml_string3(img_width, img_height, 'neocr', classeslist, resultobj)
        xmlstr = '<OCRDATASET>' + xmlstr + '</OCRDATASET>'
        root = ET.fromstring(xmlstr)
        self._eval_xml(root, logger=None)

        # gather LINE crops in reading order
        line_elems = root.findall('.//LINE')
        crops = []
        metas = []
        for lineobj in line_elems:
            xmin = int(lineobj.get('X'))
            ymin = int(lineobj.get('Y'))
            line_w = int(lineobj.get('WIDTH'))
            line_h = int(lineobj.get('HEIGHT'))
            try:
                pred_char_cnt = float(lineobj.get('PRED_CHAR_CNT'))
            except (TypeError, ValueError):
                pred_char_cnt = 100.0
            crop = img_np[ymin:ymin + line_h, xmin:xmin + line_w, :]
            crops.append(Image.fromarray(crop))
            metas.append((xmin, ymin, line_w, line_h, pred_char_cnt))

        # fallback: detections exist but no LINE elements were generated
        if not crops and detections:
            page = root.find('PAGE')
            if page is None:
                page = root
            for idx, det in enumerate(detections):
                x1 = min(p[0] for p in det.polygon)
                y1 = min(p[1] for p in det.polygon)
                x2 = max(p[0] for p in det.polygon)
                y2 = max(p[1] for p in det.polygon)
                line_w, line_h = int(x2 - x1), int(y2 - y1)
                if line_w <= 0 or line_h <= 0:
                    continue
                line_elem = ET.SubElement(page, 'LINE')
                line_elem.set('TYPE', 'line_main')
                line_elem.set('X', str(int(x1)))
                line_elem.set('Y', str(int(y1)))
                line_elem.set('WIDTH', str(line_w))
                line_elem.set('HEIGHT', str(line_h))
                line_elem.set('CONF', f'{det.confidence or 0.0:0.3f}')
                char_count = (det.metadata or {}).get('pred_char_count', 100.0)
                line_elem.set('PRED_CHAR_CNT', f'{char_count:0.3f}')
                crop = img_np[int(y1):int(y2), int(x1):int(x2), :]
                crops.append(Image.fromarray(crop))
                metas.append((int(x1), int(y1), line_w, line_h, float(char_count)))
            line_elems = root.findall('.//LINE')

        texts = []
        if crops:
            # build fake detections carrying the predicted char counts for cascade routing
            fake_detections = []
            from ...pipeline.data_types import DetectionData
            for (xmin, ymin, line_w, line_h, pred_char_cnt) in metas:
                fake_detections.append(DetectionData(
                    bounding_box=BoundingBox(center_x=xmin + line_w / 2, center_y=ymin + line_h / 2, width=line_w, height=line_h),
                    metadata={'pred_char_count': pred_char_cnt},
                ))
            text_result = self.recognizer.recognize_texts(img, crops, fake_detections)
            texts = [r.text for r in text_result.results]

        text_by_elem = list(zip(line_elems, texts))

        # group lines into paragraphs (TEXTBLOCK)
        paragraphs = []
        processed = set()
        for textblock in root.findall('.//TEXTBLOCK'):
            lines = []
            for lineobj in textblock.findall('.//LINE'):
                if id(lineobj) in processed:
                    continue
                processed.add(id(lineobj))
                text = next((t for elem, t in text_by_elem if elem is lineobj), '')
                xmin = int(lineobj.get('X'))
                ymin = int(lineobj.get('Y'))
                line_w = int(lineobj.get('WIDTH'))
                line_h = int(lineobj.get('HEIGHT'))
                bbox = quad_to_bounding_box(
                    xmin, ymin, xmin + line_w, ymin,
                    xmin + line_w, ymin + line_h, xmin, ymin + line_h,
                    img_width, img_height,
                )
                word = Word(text=text, bounding_box=bbox)
                line = Line(text=text, bounding_box=bbox, words=[word])
                lines.append(line)
            if lines:
                paragraphs.append(Paragraph(bounding_box=merge_bounding_boxes(lines), lines=lines))

        # leftover lines without a block become their own paragraph
        for lineobj, text in text_by_elem:
            if id(lineobj) in processed:
                continue
            xmin = int(lineobj.get('X'))
            ymin = int(lineobj.get('Y'))
            line_w = int(lineobj.get('WIDTH'))
            line_h = int(lineobj.get('HEIGHT'))
            bbox = quad_to_bounding_box(
                xmin, ymin, xmin + line_w, ymin,
                xmin + line_w, ymin + line_h, xmin, ymin + line_h,
                img_width, img_height,
            )
            word = Word(text=text, bounding_box=bbox)
            line = Line(text=text, bounding_box=bbox, words=[word])
            paragraphs.append(Paragraph(bounding_box=merge_bounding_boxes([line]), lines=[line]))

        return OcrResult(
            image_properties=ImageProperties(width=img_width, height=img_height),
            engine_capabilities=self.capabilities,
            paragraphs=paragraphs,
            layout_regions=self._layout_regions(detection_result, img.size),
        )

    def _layout_regions(self, detections, size):
        from ...pipeline.pipeline import OcrPipeline
        return OcrPipeline._layout(detections, self.detector.name, 'unified.detector', size, size, (0, 0))
