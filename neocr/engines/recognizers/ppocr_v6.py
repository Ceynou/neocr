"""Kellenok manga_rec_v0.1, PP-OCRv6 small CTC recognizer (Apache-2.0)."""

import numpy as np

from ..backends import onnx_session
from ..models import ModelFamily, ModelSpec, resolve_asset, resolve_family
from ...pipeline.base import BaseRecognizer, Choice, Param, resolve_params
from ...pipeline.data_types import EngineCapabilities, OcrTextResult, RecognitionData


PPOCR_REC_FAMILY = ModelFamily('ppocr_v6_rec', [
    ModelSpec(f'rec/manga_rec_v0.1{suffix}.onnx', repo_id='Kellenok/PP-OCRv6_manga',
              variant=precision, backend='onnx', precision=precision)
    for precision, suffix in (('fp32', ''), ('fp16', '_fp16'))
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
    RECOMMENDED_PROCESSING = {'deskew': True, 'crop_padding_mode': 'none'}
    PARAMS = [
        Param('variant', choices=Choice(['fp32', 'fp16']), default='fp32', help='Published ONNX precision; FP32 is the portable default.'),
        Param('max_width', int, 4096, min=16, max=16384, help='Maximum resized crop width (height remains 48). Very long lines may require splitting.'),
        Param('rotate_vertical', bool, True, help='Rotate vertical lines counterclockwise before inference, as required by the model-card recipe.'),
        Param('device', str, 'cpu', help='ONNX provider: cpu, cuda or auto.'),
        Param('num_threads', int, 1, min=1, max=64, help='CPU inference threads.'),
        Param('model_path', str, None, help='Local ONNX file or repository directory with rec/ and ppocrv6_dict.txt.'),
        Param('dictionary_path', str, None, help='Optional matching character dictionary; never substitute a different PaddleOCR dictionary.'),
    ]

    def __init__(self, config=None):
        from pathlib import Path
        self.params = resolve_params(type(self), config)
        self.session = onnx_session(resolve_family(PPOCR_REC_FAMILY, self.name, self.params),
                                    self.params, intra_threads=self.params['num_threads'])
        cfg = dict(self.params)
        if cfg.get('model_path') and Path(cfg['model_path']).is_file():
            cfg.pop('model_path')
        path = self.params['dictionary_path'] or resolve_asset('Kellenok/PP-OCRv6_manga', 'ppocrv6_dict.txt', cfg)
        self.vocabulary = [''] + Path(path).read_text(encoding='utf-8').splitlines() + [' ']
        self.available = True

    def recognize_texts(self, image, crops, detections=None):
        import cv2
        results = []
        model_input = self.session.get_inputs()[0]
        dtype = np.float16 if model_input.type == 'tensor(float16)' else np.float32
        for index, crop in enumerate(crops):
            arr = np.asarray(crop.convert('RGB'))[:, :, ::-1]
            vertical = detections[index].is_vertical if detections else None
            if vertical is None:
                vertical = crop.height > crop.width
            if vertical and self.params['rotate_vertical']:
                arr = cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
            h, w = arr.shape[:2]
            target_w = max(16, min(self.params['max_width'], round(48 * w / h)))
            if isinstance(model_input.shape[-1], int):
                target_w = model_input.shape[-1]
            pixels = cv2.resize(arr, (target_w, 48)).astype(np.float32) / 127.5 - 1.0
            probabilities = self.session.run(None, {model_input.name: pixels.transpose(2, 0, 1)[None].astype(dtype)})[0][0].astype(np.float32)
            if probabilities.min() < 0 or not np.allclose(probabilities.sum(-1), 1, atol=.03):
                probabilities = np.exp(probabilities - probabilities.max(-1, keepdims=True))
                probabilities /= probabilities.sum(-1, keepdims=True)
            text, confidence = decode_ctc(probabilities, self.vocabulary)
            results.append(RecognitionData(text, confidence=confidence,
                                           metadata={'rotated_counterclockwise': bool(vertical and self.params['rotate_vertical'])}))
        return OcrTextResult(results)
