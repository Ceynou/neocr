"""Kellenok manga_det (v0.3 default, older releases selectable), PP-OCRv6 tiny DB detector (Apache-2.0).

Pre/postprocessing follows the Kellenok/PP-OCRv6_manga model card: BGR
ImageNet normalization, DB binarization, contour score, constant-offset
polygon expansion. The card's demo values (long side 960, threshold 0.15,
contour score 0.25, unclip 1.5) are kept in the parameter help; the defaults
were tuned end to end on the local ground truth (docs/evaluation.md).
"""

import math
import numpy as np

from ..backends import network
from ..models import ModelFamily, ModelSpec
from ..ncnn_graphs import backend_params
from ...pipeline.base import BaseDetector, Choice, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, ImageProperties, OcrDetectionResult
from ...pipeline.geometry import rect_box


PPOCR_REPO = 'Kellenok/PP-OCRv6_manga'
# File names are the same in every release; a release is a repository revision. The dictionary
# grew in v0.3, so the recognizer reads it from the revision of its weights.
PPOCR_REVISIONS = {'v0.3': 'd65838996a00ef6b1c73ca3a700d7a8c5fbbef8a',
                   'v0.2': 'a172b33d369b4246b897ed458e83e9dbac36878b',
                   'v0.1': '037733b9a438054ed8e6b9b1dc455ac859c84730'}
PPOCR_DET_FAMILY = ModelFamily('ppocr_v6_det', [
    ModelSpec(f'det/manga_det{suffix}.onnx', repo_id=PPOCR_REPO, revision=revision,
              variant=precision, version=version, backend='onnx', precision=precision)
    for version, revision in PPOCR_REVISIONS.items() for precision, suffix in (('fp32', ''), ('fp16', '_fp16'))
])
# The card's expansion: close to the glyphs' own extent. Lines are grouped on it, because
# the generous crop boxes narrow the gaps between neighbouring balloons.
CARD_UNCLIP = 1.4


class PPOCRv6Detector(BaseDetector):
    name = 'ppocr_v6_det'
    readable_name = 'PP-OCRv6 Manga Detector'
    config_entry = name
    model_url = 'https://huggingface.co/Kellenok/PP-OCRv6_manga'
    requirements = ['onnxruntime', 'opencv-python-headless', 'pyclipper']
    languages = ['*']
    detection_granularity = 'line'
    text_classes = {'text'}
    _family_for_payload = PPOCR_DET_FAMILY
    capabilities = EngineCapabilities(lines=True, line_bounding_boxes=True, polygons=True,
                                       detection_confidence=True, masks=True)
    RECOMMENDED_PROCESSING = {'deskew': True, 'reorder_text': True, 'furigana_filter': True,
                              'crop_padding_mode': 'none', 'join_fragments': True}
    PARAMS = [
        Param('version', choices=Choice(list(PPOCR_REVISIONS)), default='v0.3', help='Kellenok release. v0.3 (2026-11) has cleaner line boundaries and fewer false positives on artwork than v0.2; use the same release as the recognizer.'),
        Param('variant', choices=Choice(['fp32', 'fp16']), default='fp32', help='onnx: the published file. ncnn: how the GPU stores the numbers. FP32 is the reference; FP16 scored the same on the local ground truth and is faster on a GPU.'),
        Param('max_side', int, 1536, min=64, max=4096, help='Resize the longest page edge to this many pixels, rounding dimensions to multiples of 32; strips longer than 2:1 get the pixel count of a 3:4 page instead. 1536 keeps 1500-pixel scans near native size and found more small lines than the card\'s 960.'),
        Param('thresh', float, .10, min=0.0, max=1.0, help='DB probability-map binarization threshold (card: 0.15).'),
        Param('box_thresh', float, .55, min=0.0, max=1.0, help='Minimum mean contour probability (card: 0.25). Higher values drop artwork contours; faint real lines rarely score below 0.55.'),
        Param('unclip_ratio', float, 2.5, min=0.0, max=5.0, help='Constant polygon expansion proportional to area/perimeter, not crop padding (card: 1.5). Generous boxes keep whole glyphs, long dashes and small kana in the crop.'),
        Param('min_size', int, 3, min=1, max=100, help='Reject contours whose short side is below this size in the probability map.'),
        Param('max_candidates', int, 3000, min=1, max=10000, help='Maximum contours examined, ordered by area.'),
        Param('return_map', bool, True, help='Include the semantic probability map as a compact lossless mask in layout data. This is not an instance mask for each line.'),
        *backend_params('onnx', precision=False),
        Param('device', str, 'auto', help='onnx: cpu, cuda or auto. ncnn: auto or vulkan:N.'),
        Param('num_threads', int, 0, min=0, max=64, help='CPU inference threads; 0 uses every physical core.'),
        Param('model_path', str, None, help='Optional local ONNX checkpoint.'),
    ]

    def __init__(self, config=None):
        self.params = resolve_params(type(self), config)
        self.network = network(self.name, PPOCR_DET_FAMILY, self.params, self.params['version'],
                               [[[1, 3, 1536, 1088]], [[1, 3, 960, 640]]], self.params['num_threads'],
                               fp16=self.params['variant'] == 'fp16', source={'variant': 'fp32'})
        shape = [None] * 4 if self.params['backend'] == 'ncnn' else self.network.shape
        self.fixed = tuple(shape[2:]) if all(isinstance(size, int) for size in shape[2:]) else None
        self.available = True

    def detect_bboxes(self, image):
        import cv2
        import pyclipper

        cfg = self.params
        w, h = image.size
        if max(w, h) > 2 * min(w, h):
            # A long strip gets the pixel budget of a 3:4 page, never enlarged (card).
            scale = min(1.0, math.sqrt(.75 * cfg['max_side'] ** 2 / (w * h)))
        else:
            scale = cfg['max_side'] / max(w, h)
        rh, rw = max(32, round(h * scale / 32) * 32), max(32, round(w * scale / 32) * 32)
        rh, rw = self.fixed or (rh, rw)
        bgr = np.asarray(image.convert('RGB'))[:, :, ::-1]
        pixels = cv2.resize(bgr, (rw, rh)).astype(np.float32) / 255.0
        pixels = (pixels - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        probability = self.network(pixels.transpose(2, 0, 1)[None])[0][0, 0].astype(np.float32)
        mh, mw = probability.shape
        contours, _ = cv2.findContours((probability > cfg['thresh']).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:cfg['max_candidates']]:
            points = contour.reshape(-1, 2)
            if len(points) < 4:
                continue
            x, y, cw, ch = cv2.boundingRect(points)
            mask = np.zeros((ch, cw), dtype=np.uint8)
            cv2.fillPoly(mask, [(points - (x, y)).astype(np.int32)], 1)
            score = float(cv2.mean(probability[y:y+ch, x:x+cw], mask)[0])
            if score < cfg['box_thresh']:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            offset = pyclipper.PyclipperOffset()
            offset.AddPath(points.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            unit = cv2.contourArea(contour) / perimeter
            paths = offset.Execute(unit * cfg['unclip_ratio'])
            if len(paths) != 1:
                continue
            rectangle = cv2.minAreaRect(np.asarray(paths[0], dtype=np.float32))
            if min(rectangle[1]) < cfg['min_size']:
                continue
            quad = self._quad(rectangle, (w / mw, h / mh), (w, h))
            metadata = {'confidence_source': 'mean DB contour probability'}
            text = offset.Execute(unit * min(cfg['unclip_ratio'], CARD_UNCLIP))
            if len(text) == 1:
                metadata['text_polygon'] = self._quad(cv2.minAreaRect(np.asarray(text[0], dtype=np.float32)),
                                                      (w / mw, h / mh), (w, h)).tolist()
            rect = (*quad.min(axis=0), *quad.max(axis=0))
            detections.append(DetectionData(rect_box(rect, image.size), polygon=quad.tolist(),
                                            class_label='text', confidence=score, metadata=metadata))
        return OcrDetectionResult(ImageProperties(w, h), detections,
                                  mask=cv2.resize(probability, (w, h)) if cfg['return_map'] else None)

    @staticmethod
    def _quad(rectangle, scale, size):
        import cv2
        quad = cv2.boxPoints(rectangle)
        # Canonical clockwise order beginning at the upper-left corner.
        ordered = quad[np.argsort(quad[:, 0])]
        left = ordered[:2][np.argsort(ordered[:2, 1])]
        right = ordered[2:][np.argsort(ordered[2:, 1])]
        return np.clip(np.array([left[0], right[0], right[1], left[1]], dtype=float) * scale, 0, size)
