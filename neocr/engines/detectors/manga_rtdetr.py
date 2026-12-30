"""tori29umai RT-DETRv4-X: text, sound effects, balloons and panels of a manga page.

One ONNX graph with box decoding inside: a page squeezed to 1280x1280 RGB in 0-1
and its original size go in; 300 labels, pixel boxes and scores come out. Also
detects bodies and faces. No masks, OCR or reading order.

The card draws at confidence .5. For reading, that loses text: the defaults here
come from the local comparison in docs/evaluation.md. The model may box one piece
of lettering both as text and as a sound effect; the surer box is kept.

Trained on Manga109-s; the repository states no licence for the weights.
https://huggingface.co/tori29umai/rtdetrv4-x-manga109s_v4
"""

import numpy as np
from PIL import Image

from ..backends import onnx_session
from ..models import ModelFamily, ModelSpec, resolve_family
from ...pipeline.base import BaseDetector, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, ImageProperties, OcrDetectionResult
from ...pipeline.geometry import nms
from ...pipeline.utils import input_to_pil_image, rectangle_to_bounding_box


MANGA_RTDETR_FAMILY = ModelFamily('manga_rtdetr', [ModelSpec(
    'model.onnx', repo_id='tori29umai/rtdetrv4-x-manga109s_v4',
    revision='026caf5df9cfa2b0b9329a752ebb5437b5cb6631', backend='onnx', precision='fp32')])
SIZE = 1280
CLASSES = ['body', 'face', 'bubble', 'text', 'onomatopoeia', 'panel']  # The model calls panels "frame".
TEXT = ('text', 'onomatopoeia')
SAME_LETTERING = .6  # Overlap from which a text box and a sound effect box are the same lettering.


class MangaRtDetrDetector(BaseDetector):
    name = 'manga_rtdetr'
    readable_name = 'Manga RT-DETRv4'
    config_entry = name
    model_url = 'https://huggingface.co/tori29umai/rtdetrv4-x-manga109s_v4'
    requirements = ['onnxruntime']
    languages = ['*']  # Japanese manga layout; detection does not select recognition languages.
    threading_support = True
    detection_granularity = 'region'
    text_classes = set(TEXT)
    _family_for_payload = MANGA_RTDETR_FAMILY
    capabilities = EngineCapabilities(regions=True, region_bounding_boxes=True, classes=True,
                                      detection_confidence=True, class_labels=CLASSES)
    RECOMMENDED_PROCESSING = {'crop_padding_mode': 'none', 'reorder_text': False, 'furigana_filter': False}
    PARAMS = [
        Param('threshold_text', float, .25, min=0.0, max=1.0, help='Minimum confidence for text regions (card: 0.5, which misses more text).'),
        Param('threshold_onomatopoeia', float, .35, min=0.0, max=1.0, help='Minimum confidence for sound effects (card: 0.5).'),
        Param('threshold_bubble', float, .5, min=0.0, max=1.0, help='Minimum confidence for speech bubbles.'),
        Param('threshold_panel', float, .5, min=0.0, max=1.0, help='Minimum confidence for panels.'),
        Param('characters', bool, False, help='Also report the bodies and faces of characters in the layout (confidence 0.5).'),
        Param('text_classes', str, ','.join(TEXT), help='Comma-separated classes sent to the recognizer: text, onomatopoeia.'),
        Param('device', str, 'auto', help='ONNX execution provider: cpu, cuda or auto.'),
        Param('num_threads', int, 0, min=0, max=64, help='CPU inference threads; 0 uses every physical core.'),
        Param('model_path', str, None, help='Local model.onnx or the folder holding it.'),
    ]

    def __init__(self, config=None):
        self.params = params = resolve_params(type(self), config)
        self.text_classes = {name.strip() for name in params['text_classes'].split(',') if name.strip()}
        if not self.text_classes <= set(TEXT):
            raise ValueError(f'text_classes must be among {list(TEXT)}')
        people = .5 if params['characters'] else np.inf
        self.thresholds = np.float32([params.get(f'threshold_{name}', people) for name in CLASSES])
        self.session = onnx_session(resolve_family(MANGA_RTDETR_FAMILY, self.name, params), params,
                                    intra_threads=params['num_threads'])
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
        size = img.size
        page = np.asarray(img.convert('RGB').resize((SIZE, SIZE), Image.Resampling.BILINEAR), np.float32)
        labels, boxes, scores = (output[0] for output in self.session.run(['labels', 'boxes', 'scores'], {
            'images': page.transpose(2, 0, 1)[None] / 255, 'orig_target_sizes': np.array([size], np.int64)}))
        labels = labels.astype(int)
        boxes = np.clip(boxes, 0, [*size, *size])
        kept = np.flatnonzero((scores >= self.thresholds[labels]) & (boxes[:, 2] - boxes[:, 0] >= 1)
                              & (boxes[:, 3] - boxes[:, 1] >= 1))
        kept = kept[np.argsort(-scores[kept], kind='stable')]
        lettering = [i for i in kept if CLASSES[labels[i]] in TEXT]
        single = {lettering[k] for k in nms(boxes[lettering].tolist(), scores[lettering].tolist(), SAME_LETTERING)}
        detections = []
        for i in kept:
            label = CLASSES[labels[i]]
            if label in TEXT and i not in single:
                continue
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            detections.append(DetectionData(
                rectangle_to_bounding_box(x1, y1, x2, y2, *size),
                polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                class_label=label, class_index=int(labels[i]), confidence=float(scores[i])))
        return OcrDetectionResult(ImageProperties(*size), detections)
