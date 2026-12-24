"""Hayai YOLO26m-seg: manga page layout with instance masks.

Boxes, scores and pixel masks for text, onomatopoeia, speech bubbles and
panels, from JustANormalTinkerer/hayai-yolo26m-segmentation-better. The ONNX
file is a raw export (no NMS): `output0` holds cx, cy, w, h, four class scores
and 32 mask coefficients per anchor in letterboxed pixels, `output1` the mask
prototypes at a quarter of the input size. Card settings: confidence .25, IoU
.7, masks at image resolution. No OCR, ruby class or reading order.

Trained with Ultralytics (the graph's metadata says AGPL-3.0; the card says
"other"); Manga109-s and mayocream's manga-layout data.
"""

import numpy as np

from ..backends import network
from ..models import ModelFamily, ModelSpec
from ..ncnn_graphs import backend_params
from ...pipeline.base import BaseDetector, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, ImageProperties, OcrDetectionResult
from ...pipeline.utils import input_to_pil_image, rectangle_to_bounding_box
from ._yolo import boxes_to_image, instance_mask, letterbox


HAYAI_SEG_FAMILY = ModelFamily('hayai_seg', [ModelSpec(
    'model.onnx', repo_id='JustANormalTinkerer/hayai-yolo26m-segmentation-better', backend='onnx', precision='fp32')])
CLASSES = ['text', 'onomatopoeia', 'bubble', 'panel']


class HayaiSegDetector(BaseDetector):
    name = 'hayai_seg'
    readable_name = 'Hayai YOLO26m Segmentation'
    config_entry = name
    model_url = 'https://huggingface.co/JustANormalTinkerer/hayai-yolo26m-segmentation-better'
    requirements = ['onnxruntime', 'opencv-python-headless']
    languages = ['*']  # Manga layout; detection does not select recognition languages.
    detection_granularity = 'region'
    text_classes = {'text', 'onomatopoeia'}
    _family_for_payload = HAYAI_SEG_FAMILY
    capabilities = EngineCapabilities(regions=True, region_bounding_boxes=True, masks=True, polygons=True,
                                      classes=True, detection_confidence=True, class_labels=CLASSES)
    RECOMMENDED_PROCESSING = {'crop_padding_mode': 'none', 'reorder_text': False, 'furigana_filter': False}
    PARAMS = [
        Param('imgsz', int, 1024, min=128, max=4096, help='Long side of the network input; the model was trained at 1024. Rounded up to a multiple of 32.'),
        Param('conf_threshold', float, .25, min=0.0, max=1.0, help='Minimum confidence for every class without its own threshold (card: 0.25).'),
        Param('threshold_text', float, None, min=0.0, max=1.0, help='Minimum confidence for text regions; empty uses conf_threshold.'),
        Param('threshold_onomatopoeia', float, None, min=0.0, max=1.0, help='Minimum confidence for sound effects; empty uses conf_threshold.'),
        Param('threshold_bubble', float, None, min=0.0, max=1.0, help='Minimum confidence for speech bubbles; empty uses conf_threshold.'),
        Param('threshold_panel', float, None, min=0.0, max=1.0, help='Minimum confidence for panels; empty uses conf_threshold.'),
        Param('iou', float, .7, min=0.0, max=1.0, help='Same-class NMS overlap (card: 0.7). Text inside a bubble inside a panel is never suppressed.'),
        Param('max_det', int, 300, min=1, max=3000, help='Maximum detections per page across all classes.'),
        Param('masks', bool, True, help='Return instance masks at image resolution. Turn off when only boxes are needed.'),
        Param('text_classes', str, 'text,onomatopoeia', help='Comma-separated classes sent to the recognizer: text, onomatopoeia.'),
        *backend_params('onnx'),
        Param('device', str, 'auto', help='onnx: cpu, cuda or auto. ncnn: auto or vulkan:N.'),
        Param('num_threads', int, 0, min=0, max=64, help='CPU inference threads; 0 uses every physical core.'),
        Param('model_path', str, None, help='Local model.onnx or the folder holding it.'),
    ]

    def __init__(self, config=None):
        self.params = params = resolve_params(type(self), config)
        self.text_classes = {name.strip() for name in params['text_classes'].split(',') if name.strip()}
        if not self.text_classes <= set(CLASSES):
            raise ValueError(f'text_classes must be among {CLASSES}')
        shared = params['conf_threshold']
        self.thresholds = np.float32([shared if params[f'threshold_{name}'] is None else params[f'threshold_{name}']
                                      for name in CLASSES])
        self.imgsz = -(-params['imgsz'] // 32) * 32
        self.network = network(self.name, HAYAI_SEG_FAMILY, params, str(self.imgsz),
                               [[1, 3, self.imgsz, self.imgsz]], params['num_threads'])
        # A converted graph has one input size; so may a local ONNX file.
        self.square = params['backend'] == 'ncnn' or isinstance(self.network.shape[2], int)
        self.available = True

    def detect_bboxes(self, image):
        img, owned = input_to_pil_image(image)
        if not img:
            return OcrDetectionResult(ImageProperties(0, 0), [])
        try:
            return self._detect(img)
        finally:
            if owned:
                img.close()

    def _detect(self, img):
        import cv2
        size = img.size
        tensor, ratio, left, top = letterbox(img, self.imgsz, square=self.square)
        predictions, prototypes = self.network(tensor)
        predictions, prototypes = predictions[0].T, prototypes[0]  # (anchors, 4 + classes + 32), (32, H/4, W/4)
        scores = predictions[:, 4:4 + len(CLASSES)]
        labels = scores.argmax(1)
        best = scores[np.arange(len(scores)), labels]
        keep = np.flatnonzero(best >= self.thresholds[labels])
        boxes, valid = boxes_to_image(predictions[keep], ratio, left, top, size)
        keep, boxes = keep[valid], boxes[valid]
        detections = []
        if len(keep):
            corners = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1)
            chosen = cv2.dnn.NMSBoxesBatched(corners.tolist(), best[keep].tolist(), labels[keep].tolist(),
                                             0.0, self.params['iou'])
            order = sorted(np.asarray(chosen).reshape(-1).tolist(), key=lambda i: -best[keep[i]])
            for i in order[:self.params['max_det']]:
                x1, y1, x2, y2 = (float(v) for v in boxes[i])
                label = int(labels[keep[i]])
                mask = origin = None
                if self.params['masks']:
                    mask, origin = instance_mask(predictions[keep[i], 4 + len(CLASSES):], prototypes, boxes[i],
                                                 ratio, left, top)
                detections.append(DetectionData(
                    rectangle_to_bounding_box(x1, y1, x2, y2, *size),
                    polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]], mask=mask, mask_origin=origin,
                    class_label=CLASSES[label], class_index=label, confidence=float(best[keep[i]])))
        return OcrDetectionResult(ImageProperties(*size), detections)
