"""muscgab manga-ocr-charspot: Japanese text-box OCR by character detection.

There is no text decoder: the network detects every character of a cropped
text box, classifies it and orders the characters with a small learned
ordering head (columns, rows, multi-column boxes, curved text). The ONNX
file holds the whole model after preprocessing (box decoding, NMS, furigana
removal, reading order), so one call per crop returns per-character boxes,
heatmap scores, class ids and the order. Preprocessing follows the released
core.py: aspect-kept PIL bicubic resize into at most 256 (base, small) or 196
(nano) 16-pixel cells, padded with the median border colour, raw 0-255 RGB.

Code and weights Apache-2.0.
https://github.com/muscgab/manga-ocr-charspot
"""

import json
import math

import numpy as np
from PIL import Image

from ..backends import CropPool, onnx_session
from ..models import ModelFamily, ModelSpec, resolve_asset, resolve_family
from ...pipeline.base import BaseRecognizer, Choice, Param, resolve_params
from ...pipeline.data_types import BoundingBox, EngineCapabilities, OcrTextResult, RecognitionData, Symbol


CHARSPOT_REPO = 'muscgab/manga-ocr-charspot'
CHARSPOT_REVISION = '2727722459d7878ea17440ca8e47612179ba47cc'
EXPORTS = {'base': ('fp32', 'fast', 'q8', 'q8_fast'), 'small': ('fp32', 'fast', 'q8', 'q8_fast'),
           'nano': ('fp32', 'q8', 'gpu')}
CHARSPOT_FAMILY = ModelFamily('manga_ocr_charspot', [
    ModelSpec(f'{variant}/model{"" if export == "fp32" else "_" + export}.onnx', repo_id=CHARSPOT_REPO,
              revision=CHARSPOT_REVISION, variant=variant, backend='onnx', precision=export)
    for variant, exports in EXPORTS.items() for export in exports
])
CELL = 16
BUDGETS = {'base': 256, 'small': 256, 'nano': 196}
CLASSES = 6818  # vocabulary padded to the classifier width; tate-chu-yoko glyphs follow
COMBOS = [a + b for a in '!?' for b in '!?'] + [a + b + c for a in '!?' for b in '!?' for c in '!?']


def grid(height, width, budget):
    """Largest scale whose grid fits the cell budget. The release searches a 14-pixel grid
    and rescales it to 16-pixel cells."""
    lo, hi = 1e-4, 1000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if math.ceil(height * mid / 14) * math.ceil(width * mid / 14) <= budget:
            lo = mid
        else:
            hi = mid
    return lo * CELL / 14, math.ceil(height * lo / 14), math.ceil(width * lo / 14)


def preprocess(image, budget):
    """-> uint8 (3, H, W) in multiples of 16, and the (x, y) factors back to crop pixels."""
    scale, gh, gw = grid(image.height, image.width, budget)
    rw = max(1, min(gw * CELL, round(image.width * scale)))
    rh = max(1, min(gh * CELL, round(image.height * scale)))
    small = np.asarray(image.resize((rw, rh), Image.Resampling.BICUBIC), np.uint8)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    canvas = np.empty((gh * CELL, gw * CELL, 3), np.uint8)
    canvas[:] = np.median(border, axis=0).astype(np.uint8)
    canvas[:rh, :rw] = small
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)), (image.width / rw, image.height / rh)


class MangaOcrCharspotRecognizer(BaseRecognizer):
    name = 'manga_ocr_charspot'
    readable_name = 'Manga OCR Charspot'
    config_entry = name
    model_url = 'https://github.com/muscgab/manga-ocr-charspot'
    requirements = ['onnxruntime']
    languages = ['ja']
    threading_support = True
    capabilities = EngineCapabilities(symbols=True, symbol_bounding_boxes=True, recognition_confidence=True,
                                      regions=True, orientation=True)
    _family_for_payload = CHARSPOT_FAMILY
    # Trained on tight AnimeText text-block crops; ruby is removed inside the model. Its
    # character boxes place block text on the detected lines, so blocks lose no line geometry.
    RECOMMENDED_PROCESSING = {'crop_padding_mode': 'none', 'reorder_text': False, 'recognition_unit': 'block'}
    PARAMS = [
        Param('variant', choices=Choice(['base', 'small', 'nano']), default='base',
              help='base (44M) is the most accurate, above all on sound effects and horizontal text; small (11M) is about three times faster; nano (1.7M) about ten times, best for printed text.'),
        Param('precision', choices=Choice(['fp32', 'fast', 'q8', 'q8_fast', 'gpu']), default='fp32',
              help='Published export. fp32 is the reference. fast (base, small) adds a quick first pass: sooner on x86 CPUs, slightly less accurate on hard crops. q8 and q8_fast suit ARM64 and are slower on x86 without VNNI. gpu exists for nano on CUDA.'),
        Param('num_threads', int, 0, min=0, max=64, help='CPU threads, shared by the crops read side by side; 0 uses every physical core.'),
        Param('device', str, 'cpu', help='ONNX execution provider: cpu, cuda or auto.'),
        Param('model_path', str, None, help='Local copy of the repository (base/, small/ and nano/ with their ONNX files and vocab.json).'),
    ]

    def __init__(self, config=None):
        self.params = resolve_params(type(self), config)
        variant = self.params['variant']
        self.budget = BUDGETS[variant]
        self.pool = CropPool(self.name, self.params['num_threads'])
        self.session = onnx_session(resolve_family(CHARSPOT_FAMILY, self.name, self.params), self.params,
                                    intra_threads=min(2, self.pool.workers))
        vocabulary = resolve_asset(CHARSPOT_REPO, f'{variant}/vocab.json',
                                   {'revision': CHARSPOT_REVISION, **self.params}, self.name)
        characters = json.loads(vocabulary.read_text(encoding='utf-8'))['characters']
        if len(characters) > CLASSES:
            raise ValueError('Charspot vocabulary is larger than the classifier')
        # base adds a reject class after the table; the graph drops it, the empty string is a safeguard.
        self.output = characters + [''] * (CLASSES - len(characters)) + COMBOS + ['']
        self.available = True

    def read(self, crop):
        """-> (text, symbols in reading order with crop-pixel boxes, mean score, vertical?)"""
        pixels, (fx, fy) = preprocess(crop.convert('RGB'), self.budget)
        boxes, scores, ids, order = self.session.run(None, {'img': pixels[None].astype(np.float32)})
        symbols = []
        for k in np.asarray(order).reshape(-1).tolist():
            character = self.output[int(ids[k])]
            if not character:
                continue
            x0, y0, x1, y1 = (float(v) for v in boxes[k])
            box = BoundingBox((x0 + x1) * fx / 2, (y0 + y1) * fy / 2, max(0., x1 - x0) * fx, max(0., y1 - y0) * fy)
            symbols.append(Symbol(character, box, confidence=float(scores[k])))
        vertical = None
        if len(symbols) > 1:
            steps = np.diff([[s.bounding_box.center_x, s.bounding_box.center_y] for s in symbols], axis=0)
            vertical = bool(np.median(np.abs(steps[:, 1])) > np.median(np.abs(steps[:, 0])))
        confidence = float(np.mean([s.confidence for s in symbols])) if symbols else None
        return ''.join(s.text for s in symbols), symbols, confidence, vertical

    def recognize_texts(self, image, crops, detections=None):
        results = []
        for index, (text, symbols, confidence, vertical) in enumerate(self.pool.map(self.read, crops)):
            metadata = {'confidence_source': 'mean character-centre heatmap peak'}
            if vertical is not None:
                metadata['orientation_source'] = 'character order'
            elif detections:
                vertical = detections[index].is_vertical
            results.append(RecognitionData(text, confidence=confidence, symbols=symbols, is_vertical=vertical,
                                           metadata=metadata))
        return OcrTextResult(results)
