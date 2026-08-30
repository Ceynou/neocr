"""
Manga OCR (TFLite KV-cache) — on-device variant of Manga OCR.

First-party LiteRT conversion of kha-white/manga-ocr-base: int8 dynamic
range ViT encoder + fp16 KV-cached decoder. Byte-identical output to the
original model at ~half the size with ~30x faster autoregressive decoding.

UNTESTED: requires `tensorflow` or `tflite-runtime`, which is not part of
the default dependency set. The engine degrades gracefully when missing.

Reference: https://huggingface.co/jgalamba/manga-ocr-kvcache-tflite
(Apache-2.0, derived from manga-ocr by kha-white)
"""

import csv
from pathlib import Path
from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, log_model_resolved, resolve_family
from ...pipeline.base import BaseRecognizer
from ...pipeline.data_types import DetectionData, EngineCapabilities, OcrTextResult, RecognitionData

MANGA_OCR_TFLITE_FAMILY = ModelFamily(
    name='manga_ocr_tflite',
    specs=[
        ModelSpec(filename='encoder_int8.tflite', repo_id='jgalamba/manga-ocr-kvcache-tflite', variant='int8'),
        ModelSpec(filename='encoder_fp16.tflite', repo_id='jgalamba/manga-ocr-kvcache-tflite', variant='fp16'),
    ],
)

DECODER_FILE = ModelSpec(filename='decoder_cache_fp16.tflite', repo_id='jgalamba/manga-ocr-kvcache-tflite')
VOCAB_FILE = ModelSpec(filename='mocr2025_vocab.csv', repo_id='jgalamba/manga-ocr-kvcache-tflite')

BOS = 2
EOS = 3
PAD = 0
MIN_EMIT = 5
MAX_NEW_TOKENS = 128


def _load_interpreter(path, num_threads=None):
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        try:
            from tensorflow.lite.python.interpreter import Interpreter
        except ImportError:
            raise ImportError('neither tflite-runtime nor tensorflow is available')
    kwargs = {'model_path': str(path)}
    if num_threads:
        kwargs['num_threads'] = num_threads
    return Interpreter(**kwargs)


def _load_vocab(path: Path) -> dict:
    vocab = {}
    with open(path, encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            try:
                token_id = int(row[0])
                token = row[1] if len(row) > 1 else ''
            except ValueError:
                continue  # header
            vocab[token_id] = token
    return vocab


class MangaOcrTfliteRecognizer(BaseRecognizer):
    name = 'manga_ocr_tflite'
    readable_name = 'Manga OCR (TFLite)'
    key = 'N'
    config_entry = 'manga_ocr_tflite'
    local = True
    languages = ['ja']
    threading_support = True
    requirements = ['tflite-runtime or tensorflow', 'jaconv']
    model_url = 'https://huggingface.co/jgalamba/manga-ocr-kvcache-tflite'
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=False,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
    )

    def __init__(self, config: Optional[dict] = None):
        config = config or {}
        try:
            import jaconv
        except ImportError:
            logger.warning('jaconv not available, Manga OCR (TFLite) will not work!')
            return

        try:
            encoder_path = resolve_family(MANGA_OCR_TFLITE_FAMILY, self.name, config)
            decoder_path = resolve_family(
                ModelFamily(name='manga_ocr_tflite_decoder', specs=[DECODER_FILE]), self.name, config)
            vocab_path = resolve_family(
                ModelFamily(name='manga_ocr_tflite_vocab', specs=[VOCAB_FILE]), self.name, config)
        except Exception as e:
            logger.warning(f'Could not fetch Manga OCR (TFLite) models: {e}')
            return
        log_model_resolved(self.readable_name, '', encoder_path)

        logger.info('Loading Manga OCR (TFLite) models')
        try:
            self.encoder = _load_interpreter(encoder_path, num_threads=int(config.get('num_threads', 4) or 4))
            self.decoder = _load_interpreter(decoder_path)
            self.encoder.allocate_tensors()
            self.decoder.allocate_tensors()
            self._encode = self.encoder.get_signature_runner('serving_default')
            self._init = self.decoder.get_signature_runner('init')
            self._step = self.decoder.get_signature_runner('step')
            self.vocab = _load_vocab(vocab_path)
        except Exception as e:
            logger.warning(f'Could not load Manga OCR (TFLite): {e}')
            return
        self._jaconv = jaconv
        self.max_new_tokens = int(config.get('max_new_tokens', MAX_NEW_TOKENS))

        self.available = True
        self.log_capabilities()
        logger.info('Manga OCR (TFLite) ready')

    def _preprocess(self, img: Image.Image) -> np.ndarray:
        img = img.convert('L').convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return arr.transpose(2, 0, 1)[np.newaxis]

    def _read_crop(self, img: Image.Image) -> str:
        enc = self._encode(args_0=self._preprocess(img))['output_0'].astype(np.float32)

        out = self._init(args_0=enc, args_1=np.array([[BOS]], dtype=np.int64))
        logits = out['output_0']
        # cross-attention KV are constant across steps
        cross = [out[f'output_{i}'].astype(np.float32) for i in range(5, 9)]
        # self-attention KV buffers, [1, 12, 256, 64]
        self_k = np.zeros((1, 12, 256, 64), dtype=np.float32)
        self_v = np.zeros((1, 12, 256, 64), dtype=np.float32)
        self_k[:, :, 0:1, :] = out['output_1']
        self_v[:, :, 0:1, :] = out['output_3']

        ids = []
        cur = int(np.argmax(logits[0]))
        pos = 1
        while cur != EOS and pos < self.max_new_tokens:
            if cur >= MIN_EMIT:
                ids.append(cur)
            step_out = self._step(
                args_0=enc,
                args_1=np.array([[cur]], dtype=np.int64),
                args_2=np.array([pos], dtype=np.int64),
                args_3=self_k, args_4=self_v,
                args_5=self_k, args_6=self_v,
                args_7=cross[0], args_8=cross[1], args_9=cross[2], args_10=cross[3],
            )
            logits = step_out['output_0']
            self_k[:, :, pos:pos + 1, :] = step_out['output_1']
            self_v[:, :, pos:pos + 1, :] = step_out['output_3']
            cur = int(np.argmax(logits[0]))
            pos += 1

        text = ''.join(self.vocab.get(i, '') for i in ids)
        return self._jaconv.h2z(text, digit=True, ascii=True)

    def recognize_texts(self, image, crops, detections: Optional[List[DetectionData]] = None) -> OcrTextResult:
        results = []
        for i, crop in enumerate(crops):
            detection = detections[i] if detections and i < len(detections) else None
            try:
                text = self._read_crop(crop)
            except Exception as e:
                logger.warning(f'Manga OCR (TFLite) failed on crop {i}: {e}')
                text = ''
            results.append(RecognitionData(
                text=text,
                is_vertical=(detection.is_vertical if detection is not None and detection.is_vertical is not None else None),
            ))
        return OcrTextResult(results=results)
