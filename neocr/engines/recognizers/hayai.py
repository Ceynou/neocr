"""
Hayai OCR v2 — fast multilingual crop-level text recognition.

~150M params: SigLIP2 NaFlex vision encoder + 12-layer causal transformer
decoder. Reads horizontal AND vertical Japanese/Chinese/Korean/English
directly from crops in a single pass (no rotation needed).

Reference: https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2
(Apache-2.0, custom code via trust_remote_code)
"""

from typing import List, Optional

from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, device_preference
from ...pipeline.base import BaseRecognizer
from ...pipeline.data_types import DetectionData, EngineCapabilities, OcrTextResult, RecognitionData

HAYAI_FAMILY = ModelFamily(
    name='hayai',
    specs=[
        ModelSpec(filename='model.safetensors', repo_id='JustANormalTinkerer/hayai-ocr-v2'),
    ],
)


class HayaiRecognizer(BaseRecognizer):
    name = 'hayai'
    readable_name = 'Hayai OCR'
    key = 'A'
    config_entry = 'hayai'
    local = True
    languages = ['ja', 'zh', 'ko', 'en']
    threading_support = True
    requirements = ['torch', 'transformers']
    model_url = 'https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2'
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
            import torch
            from transformers import AutoModel, AutoProcessor, PreTrainedTokenizerFast
        except ImportError:
            logger.warning('torch/transformers not available, Hayai OCR will not work!')
            return

        repo_id = config.get('repo_id', HAYAI_FAMILY.default().repo_id)
        self.device = device_preference(config)
        logger.info(f'Loading Hayai OCR model, using device {self.device}')
        try:
            self.model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).to(self.device).eval()
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(repo_id)
            self.processor = AutoProcessor.from_pretrained('google/siglip2-base-patch16-naflex')
        except Exception as e:
            logger.warning(f'Could not load Hayai OCR model: {e}')
            return
        self._torch = torch

        self.max_num_patches = int(config.get('max_num_patches', 256))
        self.max_new_tokens = int(config.get('max_new_tokens', 128))
        self.num_beams = int(config.get('num_beams', 4))
        self.batch_size = int(config.get('batch_size', 8))

        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready')

    def recognize_texts(self, image, crops, detections: Optional[List[DetectionData]] = None) -> OcrTextResult:
        results = []
        pil_crops = [c.convert('RGB') for c in crops]
        texts = [''] * len(pil_crops)

        for start in range(0, len(pil_crops), self.batch_size):
            batch = pil_crops[start:start + self.batch_size]
            inputs = self.processor(images=batch, max_num_patches=self.max_num_patches, return_tensors='pt')
            inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
            with self._torch.no_grad():
                out = self.model.generate(
                    pixel_values=inputs['pixel_values'],
                    pixel_attention_mask=inputs['pixel_attention_mask'],
                    spatial_shapes=inputs['spatial_shapes'],
                    tokenizer=self.tokenizer,
                    max_new_tokens=self.max_new_tokens,
                    num_beams=self.num_beams,
                    repetition_penalty=1.0,
                )
            for j, text in enumerate(out):
                texts[start + j] = text

        for i, text in enumerate(texts):
            detection = detections[i] if detections and i < len(detections) else None
            results.append(RecognitionData(
                text=text,
                is_vertical=(detection.is_vertical if detection is not None and detection.is_vertical is not None else None),
            ))
        return OcrTextResult(results=results)
