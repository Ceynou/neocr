"""
meiki.text.recognition — character-level text recognition for lines.

Treats recognition as character detection (D-FINE + MobileNetV4), with a
horizontal (960x32) and a vertical (32x480) model. Vertical lines are read
top-to-bottom without rotation; over-long vertical crops are split into
overlapping segments.

Reference: https://huggingface.co/rtr46/meiki.txt.recognition.v0
(post-processing derived from https://github.com/rtr46/meikiocr, LGPL-3.0)
"""

import unicodedata
from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, log_model_resolved, resolve_family
from ...pipeline.base import BaseRecognizer, Param, resolve_params
from ...pipeline.data_types import (
    BoundingBox,
    DetectionData,
    EngineCapabilities,
    OcrTextResult,
    RecognitionData,
    Symbol,
)

MEIKI_REC_FAMILY = ModelFamily(
    name='meiki_rec',
    specs=[
        ModelSpec(
            filename='meiki.text.rec.v0.960x32.onnx',
            repo_id='rtr46/meiki.txt.recognition.v0',
            variant='horizontal',
            backend='onnx',
            precision='fp32',
        ),
        ModelSpec(
            filename='meiki.text.rec.v0.vertical.32x480.onnx',
            repo_id='rtr46/meiki.txt.recognition.v0',
            variant='vertical',
            backend='onnx',
            precision='fp32',
        ),
    ],
)

INPUT_REC_HEIGHT = 32
INPUT_REC_WIDTH = 960
INPUT_VREC_WIDTH = 32
INPUT_VREC_HEIGHT = 480
VREC_MAX_CONTENT_HEIGHT = 420
VREC_OVERLAP_PX = 64
X_OVERLAP_THRESHOLD = 0.3
Y_OVERLAP_THRESHOLD = 0.3
EPSILON = 1e-6

SWAPPED_PAIRS = {
    '儡傀': '傀儡',
    '談冗': '冗談',
    '汰淘': '淘汰',
    '沱滂': '滂沱',
    '攣痙': '痙攣',
    '酊酩': '酩酊',
    '麭麺': '麺麭',
    '哭慟': '慟哭',
}

# Characters that carry no textual value; replaced with spaces
SPECIAL_CHARACTERS = '\ufffd'


class MeikiRecognizer(BaseRecognizer):
    name = 'meiki'
    readable_name = 'meiki.text.rec'
    key = 'K'
    config_entry = 'meiki_rec'
    local = True
    languages = ['ja', 'en']
    threading_support = True
    requirements = ['onnxruntime']
    model_url = 'https://huggingface.co/rtr46/meiki.txt.recognition.v0'
    SETTING_OVERRIDES = ['language']
    capabilities = EngineCapabilities(
        symbols=True,
        symbol_bounding_boxes=True,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=False,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=True,
    )

    PARAMS = [
        Param('rec_threshold', float, default=0.1, min=0.0, max=1.0, help='Character confidence threshold'),
        Param('punct_conf_factor', float, default=0.2, min=0.0, max=1.0, help='Punctuation confidence factor (lower lets overlapping text win)'),
        Param('max_batch_size', int, default=8, min=1, help='Recognition batch size'),
        Param('device', str, default='cpu', help='cpu/cuda/auto'),
        Param('model_path', str, default=None, help='Explicit local model path override'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning('onnxruntime not available, meiki.text.rec will not work!')
            return

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        opts.add_session_config_entry('session.inter_op.allow_spinning', '0')
        providers = ['CPUExecutionProvider'] if params['device'] in ('cpu',) else ['CUDAExecutionProvider', 'CPUExecutionProvider']

        h_path = resolve_family(MEIKI_REC_FAMILY, self.name, {**params, 'variant': 'horizontal'})
        v_path = resolve_family(MEIKI_REC_FAMILY, self.name, {**params, 'variant': 'vertical'})
        log_model_resolved(self.readable_name, 'horizontal + vertical', h_path)
        self.rec_session = ort.InferenceSession(str(h_path), sess_options=opts, providers=providers)
        self.vrec_session = ort.InferenceSession(str(v_path), sess_options=opts, providers=providers)

        self.max_batch_size = params['max_batch_size']
        self.rec_threshold = params['rec_threshold']
        self.punct_conf_factor = params['punct_conf_factor']
        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready ({self.rec_session.get_providers()[0]})')

    def recognize_texts(self, image, crops, detections: Optional[List[DetectionData]] = None) -> OcrTextResult:
        results = []
        for i, crop in enumerate(crops):
            detection = detections[i] if detections and i < len(detections) else None
            results.append(self._recognize_crop(crop, detection))
        return OcrTextResult(results=results)

    def _recognize_crop(self, crop, detection: Optional[DetectionData]) -> RecognitionData:
        crop_arr = np.asarray(crop.convert('RGB'))
        h, w = crop_arr.shape[:2]
        if h == 0 or w == 0:
            return RecognitionData(text='')

        is_vertical = (h > w) if detection is None or detection.is_vertical is None else detection.is_vertical

        if not is_vertical:
            return self._recognize_horizontal(crop_arr, detection)
        return self._recognize_vertical(crop_arr, detection)

    def _pad_and_tensor(self, resized: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        pad_w = max(0, target_w - resized.shape[1])
        pad_h = max(0, target_h - resized.shape[0])
        padded = np.pad(resized, ((0, pad_h), (0, pad_w), (0, 0)), constant_values=0)
        return (padded.astype(np.float32) / 255.0).transpose(2, 0, 1)

    def _run_batch(self, session, tensors: List[np.ndarray], is_vertical: bool):
        outputs = []
        for i in range(0, len(tensors), self.max_batch_size):
            batch = np.stack(tensors[i:i + self.max_batch_size], axis=0)
            if is_vertical:
                orig_size = np.array([[INPUT_VREC_WIDTH, INPUT_VREC_HEIGHT]], dtype=np.int64)
            else:
                orig_size = np.array([[INPUT_REC_WIDTH, INPUT_REC_HEIGHT]], dtype=np.int64)
            labels, boxes, scores = session.run(None, {
                'images': batch,
                'orig_target_sizes': orig_size,
            })
            outputs.append((labels, boxes, scores))
        labels = np.concatenate([o[0] for o in outputs], axis=0)
        boxes = np.concatenate([o[1] for o in outputs], axis=0)
        scores = np.concatenate([o[2] for o in outputs], axis=0)
        return labels, boxes, scores

    def _recognize_horizontal(self, crop_arr: np.ndarray, detection) -> RecognitionData:
        h, w = crop_arr.shape[:2]
        img = Image.fromarray(crop_arr)
        new_h = INPUT_REC_HEIGHT
        new_w = int(round(w * (new_h / h)))
        if new_w > INPUT_REC_WIDTH:
            new_h = max(1, int(round(new_h * (INPUT_REC_WIDTH / new_w))))
            new_w = INPUT_REC_WIDTH
        resized = np.asarray(img.resize((new_w, new_h), Image.Resampling.BILINEAR))
        tensor = self._pad_and_tensor(resized, INPUT_REC_WIDTH, INPUT_REC_HEIGHT)

        labels, boxes, scores = self._run_batch(self.rec_session, [tensor], False)
        return self._postprocess(labels[0], boxes[0], scores[0], crop_arr, detection, False, new_w)

    def _recognize_vertical(self, crop_arr: np.ndarray, detection) -> RecognitionData:
        h, w = crop_arr.shape[:2]
        scale = INPUT_VREC_WIDTH / w
        h_scaled = h * scale

        img = Image.fromarray(crop_arr)
        if h_scaled > INPUT_VREC_HEIGHT:
            max_h_scaled = VREC_MAX_CONTENT_HEIGHT
            segment_h = VREC_MAX_CONTENT_HEIGHT / scale
            stride = (VREC_MAX_CONTENT_HEIGHT - VREC_OVERLAP_PX) / scale
            starts = []
            curr = 0.0
            while curr + segment_h < h:
                starts.append(curr)
                curr += stride
            last = h - segment_h
            if not starts or last > starts[-1] + 1.0:
                starts.append(last)
        else:
            max_h_scaled = INPUT_VREC_HEIGHT
            starts = [0.0]
            segment_h = h

        tensors = []
        metas = []
        for sy in starts:
            sy1 = int(round(sy))
            sy2 = min(int(round(sy + segment_h)), h)
            seg = crop_arr[sy1:sy2]
            if seg.shape[0] <= 0:
                continue
            seg_new_h = min(int(round(seg.shape[0] * scale)), max_h_scaled)
            resized = np.asarray(img.crop((0, sy1, w, sy2)).resize((INPUT_VREC_WIDTH, seg_new_h), Image.Resampling.BILINEAR))
            tensors.append(self._pad_and_tensor(resized, INPUT_VREC_WIDTH, INPUT_VREC_HEIGHT))
            metas.append((sy1, sy2, seg_new_h))

        if not tensors:
            return RecognitionData(text='', is_vertical=True)

        labels, boxes, scores = self._run_batch(self.vrec_session, tensors, True)

        candidates = []
        for (labels_seg, boxes_seg, scores_seg), (sy1, sy2, seg_new_h) in zip(zip(labels, boxes, scores), metas):
            seg_h_orig = sy2 - sy1
            for lbl, box, scr in zip(labels_seg, boxes_seg, scores_seg):
                if scr < self.rec_threshold:
                    continue
                rx1, ry1, rx2, ry2 = box
                if ry1 >= seg_new_h:
                    continue
                ry1, ry2 = min(ry1, seg_new_h), min(ry2, seg_new_h)
                cx1 = (rx1 / INPUT_VREC_WIDTH) * w
                cx2 = (rx2 / INPUT_VREC_WIDTH) * w
                cy1 = sy1 + (ry1 / seg_new_h) * seg_h_orig
                cy2 = sy1 + (ry2 / seg_new_h) * seg_h_orig
                if cy2 <= cy1:
                    continue
                candidates.append({
                    'char': self._clean_char(chr(lbl)),
                    'conf': float(scr),
                    'x1': cx1, 'y1': cy1, 'x2': cx2, 'y2': cy2,
                    'interval': (cy1, cy2),
                })

        return self._assemble(candidates, crop_arr.shape[1], crop_arr.shape[0], detection, is_vertical=True)

    def _postprocess(self, labels, boxes, scores, crop_arr, detection, is_vertical, effective_w) -> RecognitionData:
        h, w = crop_arr.shape[:2]
        candidates = []
        for lbl, box, scr in zip(labels, boxes, scores):
            if scr < self.rec_threshold:
                continue
            rx1, ry1, rx2, ry2 = box
            if rx1 >= effective_w:
                continue
            rx1, rx2 = min(rx1, effective_w), min(rx2, effective_w)
            cx1 = (rx1 / effective_w) * w
            cx2 = (rx2 / effective_w) * w
            cy1 = (ry1 / INPUT_REC_HEIGHT) * h
            cy2 = (ry2 / INPUT_REC_HEIGHT) * h
            candidates.append({
                'char': self._clean_char(chr(lbl)),
                'conf': float(scr),
                'x1': cx1, 'y1': cy1, 'x2': cx2, 'y2': cy2,
                'interval': (cx1, cx2),
            })
        return self._assemble(candidates, w, h, detection, is_vertical=is_vertical)

    def _clean_char(self, char: str) -> str:
        if char in SPECIAL_CHARACTERS:
            return ' '
        return char

    def _assemble(self, candidates, crop_w, crop_h, detection, is_vertical: bool) -> RecognitionData:
        if self.punct_conf_factor != 1.0:
            for cand in candidates:
                if unicodedata.category(cand['char']).startswith('P'):
                    cand['conf'] *= self.punct_conf_factor

        candidates.sort(key=lambda c: c['conf'], reverse=True)
        accepted = []
        for cand in candidates:
            i1, i2 = cand['interval']
            len_c = i2 - i1 + EPSILON
            overlap = False
            for acc in accepted:
                a1, a2 = acc['interval']
                if (i1 >= a2) or (a1 >= i2):
                    continue
                inter = max(0.0, min(i2, a2) - max(i1, a1))
                len_a = a2 - a1 + EPSILON
                if (inter / min(len_c, len_a)) > (Y_OVERLAP_THRESHOLD if is_vertical else X_OVERLAP_THRESHOLD):
                    overlap = True
                    break
            if not overlap:
                accepted.append(cand)

        accepted.sort(key=lambda c: c['interval'][0])

        text = ''.join(c['char'] for c in accepted)
        text = self._fix_swapped_pairs(text)

        # Symbol boxes are in crop-local pixel coordinates; the pipeline
        # maps them into global normalized coordinates at assembly time.
        symbols = []
        for c in accepted:
            box = BoundingBox(
                center_x=float((c['x1'] + c['x2']) / 2),
                center_y=float((c['y1'] + c['y2']) / 2),
                width=float(max(0.0, c['x2'] - c['x1'])),
                height=float(max(0.0, c['y2'] - c['y1'])),
            )
            symbols.append(Symbol(text=c['char'], bounding_box=box, confidence=float(c['conf'])))

        return RecognitionData(
            text=text,
            symbols=symbols,
            is_vertical=is_vertical,
            confidence=float(np.mean([c['conf'] for c in accepted])) if accepted else None,
            metadata={'confidence_source': 'adjusted character detection scores'},
        )

    def _fix_swapped_pairs(self, text: str) -> str:
        for wrong, correct in SWAPPED_PAIRS.items():
            idx = text.find(wrong)
            if idx != -1:
                text = text[:idx] + correct + text[idx + 2:]
        return text
