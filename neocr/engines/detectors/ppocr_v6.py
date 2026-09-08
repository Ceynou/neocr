"""Kellenok manga_det_v0.1, PP-OCRv6 tiny DB detector (Apache-2.0).

Pre/postprocessing follows the cached Kellenok/PP-OCRv6_manga model card:
BGR ImageNet normalization, DB map threshold 0.15, contour score 0.25,
constant-offset polygon expansion (unclip ratio 1.4).
"""

import math
import numpy as np

from ..backends import onnx_session
from ..models import ModelFamily, ModelSpec, resolve_family
from ...pipeline.base import BaseDetector, Choice, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, ImageProperties, OcrDetectionResult
from ...pipeline.geometry import rect_box


PPOCR_DET_FAMILY = ModelFamily('ppocr_v6_det', [
    ModelSpec(f'det/manga_det_v0.1{suffix}.onnx', repo_id='Kellenok/PP-OCRv6_manga',
              variant=precision, backend='onnx', precision=precision)
    for precision, suffix in (('fp32', ''), ('fp16', '_fp16'))
])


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
                              'crop_padding_mode': 'none'}
    PARAMS = [
        Param('variant', choices=Choice(['fp32', 'fp16']), default='fp32', help='Published ONNX precision. FP32 is the portable CPU starting point.'),
        Param('max_side', int, 960, min=64, max=4096, help='Resize the longest page edge to this many pixels, rounding dimensions to multiples of 32.'),
        Param('thresh', float, .15, min=0.0, max=1.0, help='DB probability-map binarization threshold; author recommendation 0.15.'),
        Param('box_thresh', float, .25, min=0.0, max=1.0, help='Minimum mean contour probability; author recommendation 0.25.'),
        Param('unclip_ratio', float, 1.4, min=0.0, max=5.0, help='Constant polygon expansion proportional to area/perimeter, not crop padding.'),
        Param('min_size', int, 3, min=1, max=100, help='Reject contours whose short side is below this size in the probability map.'),
        Param('max_candidates', int, 3000, min=1, max=10000, help='Maximum contours examined, ordered by area.'),
        Param('return_map', bool, True, help='Include the semantic probability map as a compact lossless mask in layout data. This is not an instance mask for each line.'),
        Param('device', str, 'cpu', help='ONNX execution provider: cpu, cuda or auto.'),
        Param('num_threads', int, 1, min=1, max=64, help='CPU inference threads; increase only after measuring total pipeline speed.'),
        Param('model_path', str, None, help='Optional local ONNX checkpoint.'),
    ]

    def __init__(self, config=None):
        self.params = resolve_params(type(self), config)
        self.session = onnx_session(resolve_family(PPOCR_DET_FAMILY, self.name, self.params),
                                    self.params, intra_threads=self.params['num_threads'])
        self.available = True

    def detect_bboxes(self, image):
        import cv2
        import pyclipper

        cfg = self.params
        w, h = image.size
        scale = cfg['max_side'] / max(w, h)
        rh, rw = max(32, round(h * scale / 32) * 32), max(32, round(w * scale / 32) * 32)
        model_input = self.session.get_inputs()[0]
        if isinstance(model_input.shape[2], int) and isinstance(model_input.shape[3], int):
            rh, rw = model_input.shape[2:]
        bgr = np.asarray(image.convert('RGB'))[:, :, ::-1]
        pixels = cv2.resize(bgr, (rw, rh)).astype(np.float32) / 255.0
        pixels = (pixels - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        dtype = np.float16 if model_input.type == 'tensor(float16)' else np.float32
        probability = self.session.run(None, {model_input.name: pixels.transpose(2, 0, 1)[None].astype(dtype)})[0][0, 0].astype(np.float32)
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
            paths = offset.Execute(cv2.contourArea(contour) * cfg['unclip_ratio'] / perimeter)
            if len(paths) != 1:
                continue
            points = np.asarray(paths[0], dtype=np.float32)
            rectangle = cv2.minAreaRect(points)
            if min(rectangle[1]) < cfg['min_size']:
                continue
            quad = cv2.boxPoints(rectangle)
            # Canonical clockwise order beginning at the upper-left corner.
            ordered = quad[np.argsort(quad[:, 0])]
            left = ordered[:2][np.argsort(ordered[:2, 1])]
            right = ordered[2:][np.argsort(ordered[2:, 1])]
            quad = np.array([left[0], right[0], right[1], left[1]], dtype=float)
            quad *= (w / mw, h / mh)
            quad[:, 0] = np.clip(quad[:, 0], 0, w)
            quad[:, 1] = np.clip(quad[:, 1], 0, h)
            rect = (*quad.min(axis=0), *quad.max(axis=0))
            detections.append(DetectionData(rect_box(rect, image.size), polygon=quad.tolist(),
                                            class_label='text', confidence=score,
                                            metadata={'confidence_source': 'mean DB contour probability'}))
        return OcrDetectionResult(ImageProperties(w, h), detections,
                                  mask=cv2.resize(probability, (w, h)) if cfg['return_map'] else None)
