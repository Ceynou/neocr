"""
YomiToku PARSeq — scene text line recognition for Japanese.

PARSeq transformer (ViT encoder + autoregressive decoder) from the
YomiToku open beta, loaded as torch safetensors. Rotates vertical line
crops, resizes with padding to 32x800 and decodes with a charset
tokenizer.

Model weights: CC BY-NC-SA 4.0 (non-commercial).
Vendored model definition from https://github.com/kotaro-kinoshita/yomitoku
v0.6.0 (see _vendor/yomitoku).
"""

from pathlib import Path

from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, device_preference
from ...pipeline.base import BaseRecognizer, Choice, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, OcrTextResult, RecognitionData
from ...pipeline.utils import input_to_pil_image

YOMITOKU_PARSEQ_FAMILY = ModelFamily(
    name='yomitoku_parseq',
    specs=[
        ModelSpec(filename='model.safetensors', repo_id='KotaroKinoshita/yomitoku-text-recognizer-parseq-open-beta', variant='base', backend='torch', precision='fp32'),
        ModelSpec(filename='model.safetensors', repo_id='KotaroKinoshita/yomitoku-text-recognizer-parseq-small-open-beta', variant='small', backend='torch', precision='fp32'),
    ],
)

_CHARSET_PATH = Path(__file__).resolve().parent.parent / '_vendor' / 'yomitoku' / 'resource' / 'charset.txt'


class YomitokuParseqRecognizer(BaseRecognizer):
    name = 'yomitoku_parseq'
    readable_name = 'YomiToku PARSeq'
    key = 'Q'
    config_entry = 'yomitoku_parseq'
    local = True
    languages = ['ja', 'en']
    threading_support = True
    requirements = ['torch', 'torchvision', 'timm', 'opencv-python-headless', 'omegaconf']
    SETTING_OVERRIDES = ['language']
    model_url = 'https://huggingface.co/KotaroKinoshita/yomitoku-text-recognizer-parseq-open-beta'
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
        recognition_confidence=True,
    )

    PARAMS = [
        Param('variant', choices=Choice(['base', 'small']), default='base', help='Model variant'),
        Param('repo_id', str, default=None, help='HuggingFace repository override'),
        Param('batch_size', int, default=32, min=1, help='Recognition batch size'),
        Param('force_cpu', bool, default=False, help='Force CPU inference'),
        Param('device', str, default='auto', help='cpu/cuda/mps/auto'),
        Param('model_path', str, default=None, help='Explicit local model path override'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        try:
            import cv2
            import torch
            from ...engines._vendor.yomitoku.models.parseq import PARSeq
            from ...engines._vendor.yomitoku.postprocessor.parseq_tokenizer import ParseqTokenizer
        except ImportError as e:
            logger.warning(f'Dependencies not available ({e}), YomiToku PARSeq will not work!')
            return

        variant = params['variant']
        repo_id = params['repo_id'] or YOMITOKU_PARSEQ_FAMILY.by_variant(variant).repo_id
        self.device = device_preference({'force_cpu': params['force_cpu'], 'device': params['device']})
        logger.info(f'Loading YomiToku PARSeq model, using device {self.device}')

        self.img_size = (32, 800) if variant == 'base' else (32, 512)
        try:
            from omegaconf import OmegaConf
            cfg = OmegaConf.create({
                'max_label_length': 100,
                'decode_ar': 1,
                'refine_iters': 1,
                'num_tokens': 7312,
                'data': {'img_size': list(self.img_size)},
                'encoder': {'patch_size': [8, 8], 'num_heads': 8, 'embed_dim': 512, 'mlp_ratio': 4, 'depth': 12},
                'decoder': {'embed_dim': 512, 'num_heads': 8, 'mlp_ratio': 4, 'depth': 1},
            })
        except ImportError:
            logger.warning('omegaconf not available, YomiToku PARSeq will not work!')
            return
        try:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            weights_path = hf_hub_download(repo_id, 'model.safetensors')
            self.model = PARSeq(cfg)
            self.model.load_state_dict(load_file(weights_path))
        except Exception as e:
            logger.warning(f'Could not load YomiToku PARSeq model: {e}')
            return
        self.model.eval()
        self.model.to(self.device)
        self._torch = torch
        self._cv2 = cv2

        with open(_CHARSET_PATH, encoding='utf-8') as f:
            charset = f.read()
        self.tokenizer = ParseqTokenizer(charset)
        self.model.tokenizer = self.tokenizer
        self.batch_size = params['batch_size']

        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready ({variant})')

    def _prepare_crop(self, crop: Image.Image) -> Optional[np.ndarray]:
        arr = np.asarray(crop.convert('RGB'))
        h, w = arr.shape[:2]
        if h == 0 or w == 0:
            return None
        # rotate vertical lines to horizontal
        if h > 2 * w:
            arr = self._cv2.rotate(arr, self._cv2.ROTATE_90_COUNTERCLOCKWISE)
            h, w = arr.shape[:2]
        # resize with padding onto the target canvas
        th, tw = self.img_size
        scale = min(tw / w, th / h, 1.0)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = self._cv2.resize(arr, (new_w, new_h), interpolation=self._cv2.INTER_LANCZOS4)
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        # to tensor, normalize to [-1, 1]
        tensor = self._torch.from_numpy(canvas.astype(np.float32) / 255.0)
        mean = self._torch.tensor([0.5, 0.5, 0.5])
        std = self._torch.tensor([0.5, 0.5, 0.5])
        return ((tensor - mean) / std).permute(2, 0, 1)

    def recognize_texts(self, image, crops, detections: Optional[List[DetectionData]] = None) -> OcrTextResult:
        tensors = []
        index_map = []
        for i, crop in enumerate(crops):
            t = self._prepare_crop(crop)
            if t is None:
                continue
            tensors.append(t)
            index_map.append(i)

        texts = [''] * len(crops)
        scores = [None] * len(crops)
        verticals = [None] * len(crops)
        for d_i, det in enumerate(detections or []):
            if det.is_vertical is not None:
                verticals[d_i] = det.is_vertical

        with self._torch.inference_mode():
            for start in range(0, len(tensors), self.batch_size):
                batch = self._torch.stack(tensors[start:start + self.batch_size]).to(self.device)
                p = self.model(batch).softmax(-1)
                pred, score = self.tokenizer.decode(p)
                for j, (text, s) in enumerate(zip(pred, score)):
                    idx = index_map[start + j]
                    texts[idx] = text
                    scores[idx] = float(s)

        results = [
            RecognitionData(text=texts[i], confidence=scores[i], is_vertical=verticals[i])
            for i in range(len(crops))
        ]
        return OcrTextResult(results=results)
