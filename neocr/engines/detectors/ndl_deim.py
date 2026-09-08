"""
DEIM text detector from NDLOCR-Lite (National Diet Library, Japan).

DEIM-S detector exported to ONNX. Detects 17 layout classes (text blocks,
line types, figures, tables, ...) plus a predicted character-count bucket
per line used by the NDL PARSEQ cascade recognizer.

Vendored from https://github.com/ndl-lab/ndlocr-lite (Apache-2.0 style
licence, see _data/LICENCE-ndlocr-lite).
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, log_model_resolved, resolve_with_legacy_dir
from ...pipeline.base import BaseDetector, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, ImageProperties, OcrDetectionResult
from ...pipeline.utils import input_to_pil_image, rectangle_to_bounding_box

_NDL_GITHUB = 'https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/master/src/model'

NDL_DEIM_FAMILY = ModelFamily(
    name='ndl_deim',
    specs=[
        ModelSpec(
            filename='deim-s-1024x1024.onnx',
            url=f'{_NDL_GITHUB}/deim-s-1024x1024.onnx',
            backend='onnx',
            precision='fp32',
        ),
    ],
)

NDL_LEGACY_DIR = Path.home() / '.config' / 'ndlocr_lite'

NDL_CLASSES = {
    0: 'text_block',
    1: 'line_main',
    2: 'line_caption',
    3: 'line_ad',
    4: 'line_note',
    5: 'line_note_tochu',
    6: 'block_fig',
    7: 'block_ad',
    8: 'block_pillar',
    9: 'block_folio',
    10: 'block_rubi',
    11: 'block_chart',
    12: 'block_eqn',
    13: 'block_cfm',
    14: 'block_eng',
    15: 'block_table',
    16: 'line_title',
}

LINE_CLASSES = {1, 2, 3, 4, 5, 16}


class NdlDeimDetector(BaseDetector):
    name = 'ndl_deim'
    readable_name = 'NDLOCR DEIM'
    key = 'D'
    config_entry = 'ndl_deim'
    local = True
    languages = ['ja']
    threading_support = True
    requirements = ['onnxruntime', 'pyyaml']
    model_url = 'https://github.com/ndl-lab/ndlocr-lite'
    detection_granularity = 'line'
    text_classes = {NDL_CLASSES[i] for i in LINE_CLASSES}
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=True,
        paragraphs=True,
        paragraph_bounding_boxes=True,
        masks=False,
        classes=True,
        detection_confidence=True,
        recognition_confidence=False,
        regions=True,
        region_bounding_boxes=True,
        class_labels=list(NDL_CLASSES.values()),
    )
    PARAMS = [
        Param('det_conf_threshold', float, default=0.25, min=0.0, max=1.0, help='Detection confidence threshold'),
        Param('det_score_threshold', float, default=0.2, min=0.0, max=1.0, help='Score threshold (pre-NMS)'),
        Param('det_iou_threshold', float, default=0.2, min=0.0, max=1.0, help='IoU threshold for post-filter dedup'),
        Param('device', str, default='cpu', help='cpu/cuda/auto'),
        Param('model_path', str, default=None, help='Explicit local model path override'),
    ]

    def __init__(self, config: Optional[dict] = None):
        params = resolve_params(self.__class__, config)
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning('onnxruntime not available, NDLOCR DEIM will not work!')
            return

        model_path = resolve_with_legacy_dir(NDL_DEIM_FAMILY, self.name, params, legacy_dir=NDL_LEGACY_DIR)
        log_model_resolved(self.readable_name, 'deim-s-1024x1024', model_path)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ['CPUExecutionProvider']
        if params['device'] in ('cuda', 'auto', 'gpu'):
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
        self.input_height, self.input_width = self.session.get_inputs()[0].shape[2:]

        self.conf_threshold = params['det_conf_threshold']
        self.score_threshold = params['det_score_threshold']
        self.iou_threshold = params['det_iou_threshold']

        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready ({self.session.get_providers()[0]})')

    def _preprocess(self, img: Image.Image):
        # pad to square, then resize to the model input size
        np_img = np.asarray(img.convert('RGB'))
        h, w = np_img.shape[:2]
        max_wh = max(h, w)
        padded = np.zeros((max_wh, max_wh, 3), dtype=np.uint8)
        padded[:h, :w] = np_img
        self._image_width = max_wh
        self._image_height = max_wh
        resized = np.asarray(Image.fromarray(padded).resize((self.input_width, self.input_height), Image.Resampling.BILINEAR))
        input_image = resized / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        input_image = (input_image - mean) / std
        input_image = input_image.transpose(2, 0, 1)
        return input_image[np.newaxis].astype(np.float32)

    def detect_bboxes(self, image) -> OcrDetectionResult:
        img, is_path = input_to_pil_image(image)
        if not img:
            return OcrDetectionResult(image_properties=ImageProperties(0, 0), detections=[])
        try:
            return self._detect(img)
        finally:
            if is_path:
                img.close()

    def _detect(self, img: Image.Image) -> OcrDetectionResult:
        w_orig, h_orig = img.size
        input_tensor = self._preprocess(img)
        target_sizes = np.array([[self.input_height, self.input_width]], np.int64)
        outputs = self.session.run(None, {
            self.session.get_inputs()[0].name: input_tensor,
            self.session.get_inputs()[1].name: target_sizes,
        })
        class_ids, bboxes, scores, char_counts = outputs
        class_ids = np.squeeze(class_ids)
        predictions = np.squeeze(bboxes)
        scores = np.squeeze(scores)
        char_counts = np.squeeze(char_counts)
        if predictions.ndim == 1:
            predictions = predictions[np.newaxis]

        predictions = predictions[scores > self.conf_threshold, :]
        char_counts = char_counts[scores > self.conf_threshold]
        kept_scores = scores[scores > self.conf_threshold]
        kept_classes = class_ids[scores > self.conf_threshold] if class_ids.ndim else np.array([class_ids] * len(kept_scores))

        scales = np.array([
            self._image_width / self.input_width,
            self._image_height / self.input_width,
            self._image_width / self.input_width,
            self._image_height / self.input_width,
        ], dtype=np.float32)
        boxes = (predictions[:, :4] * scales).astype(np.int32)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, self._image_width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, self._image_height)

        detections: List[DetectionData] = []
        boxes_f = []
        for box, score, label, char_count in zip(boxes, kept_scores, kept_classes, char_counts):
            class_index = int(label) - 1
            if class_index < 0 or class_index not in NDL_CLASSES:
                continue
            if score < self.score_threshold:
                continue
            x1, y1, x2, y2 = box
            if x2 <= x1 or y2 <= y1:
                continue
            boxes_f.append((float(x1), float(y1), float(x2), float(y2), float(score), class_index, int(char_count)))

        # IoU-based dedup (the exported NMS is generous; honor det_iou_threshold)
        kept = []
        boxes_f.sort(key=lambda b: b[4], reverse=True)
        for b in boxes_f:
            duplicate = False
            for k in kept:
                if b[5] != k[5]:
                    continue  # A line inside a text block is not a duplicate layout class.
                ix1, iy1 = max(b[0], k[0]), max(b[1], k[1])
                ix2, iy2 = min(b[2], k[2]), min(b[3], k[3])
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                inter = (ix2 - ix1) * (iy2 - iy1)
                area_b = (b[2] - b[0]) * (b[3] - b[1])
                area_k = (k[2] - k[0]) * (k[3] - k[1])
                if inter / max(area_b + area_k - inter, 1e-9) > self.iou_threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(b)

        for x1, y1, x2, y2, score, class_index, char_count in kept:
            detections.append(DetectionData(
                bounding_box=rectangle_to_bounding_box(x1, y1, x2, y2, w_orig, h_orig),
                polygon=[[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]],
                class_label=NDL_CLASSES[class_index],
                class_index=class_index,
                confidence=float(score),
                is_vertical=(y2 - y1) > (x2 - x1),
                metadata={'pred_char_count': int(char_count)},
            ))

        return OcrDetectionResult(
            image_properties=ImageProperties(width=w_orig, height=h_orig),
            detections=detections,
        )
