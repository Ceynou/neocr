"""
Shared helpers for ultralytics-based detector engines (YOLO family).
Kept private (underscore prefix) so the registry does not scan it.
"""

from typing import List, Optional

from loguru import logger
from PIL import Image

from ...pipeline.data_types import DetectionData, ImageProperties, OcrDetectionResult
from ...pipeline.utils import input_to_pil_image, rectangle_to_bounding_box


class UltralyticsDetectorMixin:
    """Common detect_bboxes implementation for engines wrapping `ultralytics.YOLO`."""

    def _load_yolo(self, model_path, params):
        from ultralytics import YOLO
        device = params.get('device', 'auto')
        if params.get('force_cpu', False) or device == 'auto':
            if device == 'auto':
                device = self._auto_device()
        self.yolo = YOLO(str(model_path))
        self.device = device
        self.imgsz = int(params.get('imgsz', 1024))
        self.conf_threshold = float(params.get('conf_threshold', 0.25))
        self.iou = float(params.get('iou', 0.7))
        self.max_det = int(params.get('max_det', 300))
        self.agnostic_nms = bool(params.get('agnostic_nms', False))
        self.half = bool(params.get('half', False))

    @staticmethod
    def _auto_device():
        try:
            import torch
            if torch.cuda.is_available():
                return 'cuda'
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return 'mps'
        except ImportError:
            pass
        return 'cpu'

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
        w, h = img.size
        predict_kwargs = dict(
            source=img.convert('RGB'),
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou,
            max_det=self.max_det,
            agnostic_nms=self.agnostic_nms,
            device=self.device,
            verbose=False,
        )
        if self.half:
            predict_kwargs['half'] = True
        results = self.yolo.predict(**predict_kwargs)
        detections: List[DetectionData] = []
        for result in results:
            names = result.names
            boxes = result.boxes
            for xyxy, conf, cls in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()):
                x1, y1, x2, y2 = xyxy
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                class_index = int(cls)
                class_label = names.get(class_index, str(class_index)) if isinstance(names, dict) else str(class_index)
                detections.append(DetectionData(
                    bounding_box=rectangle_to_bounding_box(x1, y1, x2, y2, w, h),
                    polygon=[[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]],
                    class_label=class_label,
                    class_index=class_index,
                    confidence=float(conf),
                    is_vertical=(y2 - y1) > (x2 - x1),
                ))
        return OcrDetectionResult(
            image_properties=ImageProperties(width=w, height=h),
            detections=detections,
        )
