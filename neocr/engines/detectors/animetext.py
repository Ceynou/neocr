"""
AnimeText_yolo — YOLO12 text-block detectors for anime/manga scenes.

Five sizes (n/s/m/l/x) trained on the deepghs/AnimeText dataset; single
`text_block` class. PT (torch) and ONNX exports per size. Region-level
detector: one box per text region (see detector-cascades.md for pairing
with a line detector).

The PT variant runs through Ultralytics, which always applies IoU NMS. The
ONNX variant runs on onnxruntime alone and returns the raw candidates
(`output0` = cx, cy, w, h, sigmoid score in letterboxed pixels): the
pipeline's nested-region handling deduplicates them, and `region_nms`
re-enables IoU suppression. `backend = ncnn` runs the same export on a
Vulkan GPU.

Reference: https://huggingface.co/deepghs/AnimeText_yolo (GPL-3.0)
"""

from typing import List, Optional

import numpy as np
from loguru import logger

from ..backends import network
from ..models import ModelFamily, ModelSpec, log_model_resolved, resolve_family
from ..ncnn_graphs import backend_params
from ...pipeline.base import BaseDetector, Choice, Param
from ...pipeline.data_types import DetectionData, ImageProperties, OcrDetectionResult, EngineCapabilities
from ...pipeline.geometry import nms as iou_suppress
from ...pipeline.utils import input_to_pil_image, rectangle_to_bounding_box
from ._ultralytics_base import UltralyticsDetectorMixin
from ._yolo import boxes_to_image, letterbox

_ANIMETEXT_SIZES = ('n', 's', 'm', 'l', 'x')

ANIMETEXT_FAMILY = ModelFamily(
    name='animetext_yolo',
    specs=[
        spec
        for size in _ANIMETEXT_SIZES
        for spec in (
            ModelSpec(
                filename=f'yolo12{size}_animetext/model.pt',
                repo_id='deepghs/AnimeText_yolo',
                size=f'yolo12{size}',
                variant='pt',
                backend='torch',
                precision='fp32',
            ),
            ModelSpec(
                filename=f'yolo12{size}_animetext/model.onnx',
                repo_id='deepghs/AnimeText_yolo',
                size=f'yolo12{size}',
                variant='onnx',
                backend='onnx',
                precision='fp32',
            ),
        )
    ],
)

# region-level detector by design (one box per text region/bubble)
detection_granularity = 'region'


class AnimeTextYoloDetector(UltralyticsDetectorMixin, BaseDetector):
    name = 'animetext'
    readable_name = 'AnimeText YOLO'
    key = 'Y'
    config_entry = 'animetext'
    local = True
    languages = ['*']  # Domain bias is anime/manga; detection does not select recognition languages.
    threading_support = True
    requirements = ['ultralytics (pt variant) or onnxruntime + opencv-python-headless (onnx variant)']
    model_url = 'https://huggingface.co/deepghs/AnimeText_yolo'
    detection_granularity = 'region'
    text_classes = {'text_block'}
    RECOMMENDED_PROCESSING = {'reorder_text': False, 'furigana_filter': False, 'crop_padding_mode': 'none'}
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=False,
        line_bounding_boxes=False,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=True,
        recognition_confidence=False,
        regions=True,
        region_bounding_boxes=True,
        class_labels=['text_block'],
    )
    PARAMS = [
        Param('size', choices=Choice([f'yolo12{s}' for s in _ANIMETEXT_SIZES]), default='yolo12m',
              help='Model size. On the local ground truth m at 640 px grouped text better than x, at a fraction of the time and memory.'),
        Param('variant', choices=Choice(['pt', 'onnx']), default='onnx',
              help='pt runs through Ultralytics (internal IoU NMS). onnx runs on onnxruntime without Ultralytics and returns raw candidates for nested-region handling.'),
        Param('conf_threshold', float, default=0.299, min=0.0, max=1.0, help='Region confidence. The default is the model-card F1 threshold of the selected size; lower thresholds retain more uncertain artwork.'),
        Param('iou', float, default=0.7, min=0.0, max=1.0, help='IoU threshold of the Ultralytics NMS, and of the ONNX variant when region_nms is enabled.'),
        Param('max_det', int, default=300, min=1, help='Max detections per image'),
        Param('agnostic_nms', bool, default=False, help='Class-agnostic NMS (pt variant)'),
        Param('imgsz', int, default=640, min=64, max=4096, help='Inference image size (640: the training size). Large values with size l or x need several GB of memory, more while converting to ncnn; the ONNX variant rounds it up to a multiple of 32.'),
        Param('half', bool, default=False, help='FP16 inference (GPU, pt backend only)'),
        *backend_params('auto'),
        Param('device', str, default='auto', help='cpu/cuda/mps/auto; ncnn: auto or vulkan:N'),
        Param('model_path', str, default=None, help='Explicit local model path override'),
    ]

    @classmethod
    def parameter_defaults(cls, selection):
        return {'conf_threshold': {'yolo12n': .251, 'yolo12s': .272, 'yolo12m': .299,
                                   'yolo12l': .426, 'yolo12x': .425}.get(selection.get('size'), .299)}

    def __init__(self, config: Optional[dict] = None):
        from ...pipeline.base import resolve_params
        params = resolve_params(self.__class__, config)
        onnx, ncnn = params['variant'] == 'onnx', params['backend'] == 'ncnn'
        self.backend = 'ultralytics' if not onnx and not ncnn else 'ncnn' if ncnn else 'onnx'
        try:
            if self.backend == 'ultralytics':
                import ultralytics  # noqa: F401
            else:
                import cv2  # noqa: F401
            if self.backend == 'onnx':
                import onnxruntime  # noqa: F401
        except ImportError as error:
            logger.warning(f'{error.name} not available, AnimeText YOLO ({params["variant"]}) will not work!')
            return

        if self.backend == 'ultralytics':
            model_path = resolve_family(ANIMETEXT_FAMILY, self.name, {**params, 'backend': None})
            log_model_resolved(self.readable_name, f'{params["size"]} {params["variant"]}', model_path)
            self._load_yolo(model_path, params)
        else:
            self.imgsz = -(-params['imgsz'] // 32) * 32
            self.conf_threshold, self.iou, self.max_det = params['conf_threshold'], params['iou'], params['max_det']
            self.network = network(self.name, ANIMETEXT_FAMILY, {**params, 'backend': 'ncnn' if ncnn else 'onnx'},
                                   f'{params["size"]}-{self.imgsz}', [[1, 3, self.imgsz, self.imgsz]],
                                   source={'variant': 'onnx'})

        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready')

    def detect_bboxes(self, image, nms=False) -> OcrDetectionResult:
        if self.backend == 'ultralytics':
            return super().detect_bboxes(image)
        img, is_path = input_to_pil_image(image)
        if not img:
            return OcrDetectionResult(image_properties=ImageProperties(0, 0), detections=[])
        try:
            return self._detect_raw(img, nms)
        finally:
            if is_path:
                img.close()

    def _detect_raw(self, img, nms: bool) -> OcrDetectionResult:
        w, h = img.size
        tensor, ratio, left, top = letterbox(img, self.imgsz)
        pred = self.network(tensor)[0][0].T  # (N, 5) letterboxed pixels
        pred = pred[pred[:, 4] >= self.conf_threshold]
        boxes, valid = boxes_to_image(pred, ratio, left, top, img.size)
        boxes, scores = boxes[valid], pred[valid, 4]
        order = np.argsort(-scores, kind='stable')[:self.max_det * 4]
        boxes, scores = boxes[order], scores[order]
        keep = (iou_suppress(boxes.tolist(), scores.tolist(), self.iou) if nms else range(len(boxes)))
        detections = []
        for i in list(keep)[:self.max_det]:
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            detections.append(DetectionData(
                bounding_box=rectangle_to_bounding_box(x1, y1, x2, y2, w, h),
                polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                class_label='text_block', class_index=0, confidence=float(scores[i]),
                metadata={'suppression': 'iou' if nms else 'none (raw candidates)'},
            ))
        return OcrDetectionResult(image_properties=ImageProperties(width=w, height=h), detections=detections)
