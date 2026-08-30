"""
Manga OCR — Japanese text recognition for manga bubbles/regions.

In-housed lightweight core of https://github.com/kha-white/manga-ocr
(Apache-2.0): a VisionEncoderDecoder (ViT encoder + BERT decoder) loaded
from the `kha-white/manga-ocr-base` HuggingFace repository. Recognizes a
single text region per call; the neocr pipeline feeds it line crops.

Input: single-channel->RGB line/region crop. Output: hankaku->zenkaku
normalized Japanese text.
"""

from typing import List, Optional

from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, device_preference, resolve_family
from ...pipeline.base import BaseRecognizer
from ...pipeline.data_types import DetectionData, EngineCapabilities, OcrTextResult, RecognitionData

MANGA_OCR_FAMILY = ModelFamily(
    name='manga_ocr',
    specs=[
        ModelSpec(
            filename='model.safetensors',
            repo_id='kha-white/manga-ocr-base',
        ),
    ],
)


class MangaOcrRecognizer(BaseRecognizer):
    name = 'manga_ocr'
    readable_name = 'Manga OCR'
    key = 'M'
    config_entry = 'manga_ocr'
    local = True
    languages = ['ja']
    threading_support = True
    requirements = ['torch', 'transformers', 'jaconv', 'fugashi', 'unidic-lite']
    model_url = 'https://huggingface.co/kha-white/manga-ocr-base'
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
            with self._silence():
                import torch
                import jaconv
                from transformers import AutoTokenizer, ViTImageProcessor, VisionEncoderDecoderModel
        except ImportError:
            logger.warning('torch/transformers/jaconv not available, Manga OCR will not work!')
            return

        repo_id = config.get('repo_id', MANGA_OCR_FAMILY.default().repo_id)

        self.device = device_preference(config)
        logger.info(f'Loading Manga OCR model, using device {self.device}')
        try:
            self.processor = ViTImageProcessor.from_pretrained(repo_id)
            self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
            self.model = VisionEncoderDecoderModel.from_pretrained(repo_id)
        except Exception as e:
            logger.warning(f'Could not load Manga OCR model: {e}')
            return
        self.model.to(self.device)
        self.model.eval()
        self._torch = torch
        self._jaconv = jaconv

        self.available = True
        self.log_capabilities()
        logger.info('Manga OCR ready')

    class _silence:
        def __enter__(self):
            import logging
            logging.getLogger('transformers').setLevel(logging.ERROR)
            logging.getLogger('huggingface_hub').setLevel(logging.ERROR)
            return self

        def __exit__(self, *args):
            pass

    def _read_crop(self, img: Image.Image) -> str:
        img = img.convert('L').convert('RGB')
        x = self.processor(img, return_tensors='pt').pixel_values.to(self.device)
        with self._torch.no_grad():
            y = self.model.generate(x)[0].cpu()
        text = self.tokenizer.decode(y, skip_special_tokens=True)
        return self._jaconv.h2z(text, digit=True, ascii=True)

    def recognize_texts(self, image, crops, detections: Optional[List[DetectionData]] = None) -> OcrTextResult:
        results = []
        for i, crop in enumerate(crops):
            detection = detections[i] if detections and i < len(detections) else None
            try:
                text = self._read_crop(crop)
            except Exception as e:
                logger.warning(f'Manga OCR failed on crop {i}: {e}')
                text = ''
            results.append(RecognitionData(
                text=text,
                is_vertical=(detection.is_vertical if detection is not None and detection.is_vertical is not None else None),
            ))
        return OcrTextResult(results=results)
