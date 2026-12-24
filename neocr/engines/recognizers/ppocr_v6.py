"""Kellenok manga_rec (v0.3 default, older releases selectable), PP-OCRv6 small CTC recognizer (Apache-2.0)."""

import numpy as np

from ..backends import CropPool, network
from ..detectors.ppocr_v6 import PPOCR_REPO, PPOCR_REVISIONS
from ..models import ModelFamily, ModelSpec, resolve_asset
from ..ncnn_graphs import backend_params
from ...pipeline.base import BaseRecognizer, Choice, Param, resolve_params
from ...pipeline.data_types import EngineCapabilities, OcrTextResult, RecognitionData


PPOCR_REC_FAMILY = ModelFamily('ppocr_v6_rec', [
    ModelSpec(f'rec/manga_rec{suffix}.onnx', repo_id=PPOCR_REPO, revision=revision,
              variant=precision, version=version, backend='onnx', precision=precision)
    for version, revision in PPOCR_REVISIONS.items() for precision, suffix in (('fp32', ''), ('fp16', '_fp16'))
])


def decode_ctc(probabilities, vocabulary):
    indices = probabilities.argmax(axis=-1)
    keep = (indices != 0) & np.r_[True, indices[1:] != indices[:-1]]
    selected = indices[keep]
    if len(selected) and selected.max() >= len(vocabulary):
        raise ValueError('Recognition dictionary does not match model output vocabulary')
    text = ''.join(vocabulary[int(index)] for index in selected)
    confidence = float(probabilities[np.flatnonzero(keep), selected].mean()) if len(selected) else None
    return text, confidence


class PPOCRv6Recognizer(BaseRecognizer):
    name = 'ppocr_v6_rec'
    readable_name = 'PP-OCRv6 Manga Recognizer'
    config_entry = name
    model_url = 'https://huggingface.co/Kellenok/PP-OCRv6_manga'
    requirements = ['onnxruntime', 'opencv-python-headless']
    languages = ['ja', 'zh']
    capabilities = EngineCapabilities(lines=True, recognition_confidence=True)
    _family_for_payload = PPOCR_REC_FAMILY
    # PaddleOCR's own pipeline drops reads under 0.5 (drop_score); on manga most are artwork.
    RECOMMENDED_PROCESSING = {'deskew': True, 'crop_padding_mode': 'none', 'min_line_confidence': 0.5}
    PARAMS = [
        Param('version', choices=Choice(list(PPOCR_REVISIONS)), default='v0.3', help='Kellenok release, with its own dictionary. v0.3 (2026-11) covers every JIS X 0208 kanji and reads more reliably than v0.2.'),
        Param('variant', choices=Choice(['fp32', 'fp16']), default='fp32', help='onnx: the published file. ncnn: how the GPU stores the numbers.'),
        Param('max_width', int, 4096, min=16, max=16384, help='Maximum resized crop width (height remains 48). Very long lines may require splitting.'),
        Param('rotate_vertical', bool, True, help='Rotate vertical lines counterclockwise before inference, as required by the model-card recipe.'),
        *backend_params('onnx', precision=False),
        Param('device', str, 'auto', help='onnx: cpu, cuda or auto. ncnn: auto or vulkan:N.'),
        Param('num_threads', int, 0, min=0, max=64, help='Lines read side by side; 0 uses every physical core.'),
        Param('model_path', str, None, help='Local ONNX file or repository directory with rec/ and ppocrv6_dict.txt.'),
        Param('dictionary_path', str, None, help='Optional matching character dictionary; never substitute a different PaddleOCR dictionary.'),
    ]

    def __init__(self, config=None):
        from pathlib import Path
        self.params = resolve_params(type(self), config)
        self.pool = CropPool(self.name, self.params['num_threads'])
        self.network = network(self.name, PPOCR_REC_FAMILY, self.params, self.params['version'],
                               [[[1, 3, 48, 320]], [[1, 3, 48, 640]]], min(2, self.pool.workers),
                               fp16=self.params['variant'] == 'fp16', source={'variant': 'fp32'})
        width = None if self.params['backend'] == 'ncnn' else self.network.shape[-1]
        self.fixed_width = width if isinstance(width, int) else None
        cfg = dict(self.params)
        if cfg.get('model_path') and Path(cfg['model_path']).is_file():
            cfg.pop('model_path')
        cfg.setdefault('revision', PPOCR_REVISIONS[self.params['version']])
        path = self.params['dictionary_path'] or resolve_asset(PPOCR_REPO, 'ppocrv6_dict.txt', cfg)
        self.vocabulary = [''] + Path(path).read_text(encoding='utf-8').splitlines() + [' ']
        self.available = True

    def recognize_texts(self, image, crops, detections=None):
        vertical = [detections[i].is_vertical if detections else None for i in range(len(crops))]
        return OcrTextResult(self.pool.map(self._read, zip(crops, vertical)))

    def _read(self, item):
        import cv2
        crop, vertical = item
        arr = np.asarray(crop.convert('RGB'))[:, :, ::-1]
        if vertical is None:
            vertical = crop.height > crop.width
        turned = bool(vertical and self.params['rotate_vertical'])
        if turned:
            arr = cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        h, w = arr.shape[:2]
        width = self.fixed_width or max(16, min(self.params['max_width'], round(48 * w / h)))
        pixels = cv2.resize(arr, (width, 48)).astype(np.float32) / 127.5 - 1.0
        probabilities = self.network(pixels.transpose(2, 0, 1)[None])[0][0].astype(np.float32)
        if probabilities.min() < 0 or not np.allclose(probabilities.sum(-1), 1, atol=.03):
            probabilities = np.exp(probabilities - probabilities.max(-1, keepdims=True))
            probabilities /= probabilities.sum(-1, keepdims=True)
        text, confidence = decode_ctc(probabilities, self.vocabulary)
        return RecognitionData(text, confidence=confidence, metadata={'rotated_counterclockwise': turned})
