"""
YomiToku DBNet — scene text detection for Japanese documents.

DBNet+ (ResNet-50 backbone) from the YomiToku open beta, loaded as torch
safetensors from HuggingFace. Produces rotated line quads.

Model weights: CC BY-NC-SA 4.0 (non-commercial).
Vendored model definition from https://github.com/kotaro-kinoshita/yomitoku
v0.6.0 (see _vendor/yomitoku).
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, device_preference, resolve_asset
from ...pipeline.base import BaseDetector, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, ImageProperties, OcrDetectionResult
from ...pipeline.utils import input_to_pil_image, quad_to_bounding_box

YOMITOKU_DBNET_FAMILY = ModelFamily(
    name='yomitoku_dbnet',
    specs=[
        ModelSpec(filename='model.safetensors', repo_id='KotaroKinoshita/yomitoku-text-detector-dbnet-open-beta',
                  backend='torch', precision='fp32'),
    ],
)

class YomitokuDbnetDetector(BaseDetector):
    name = 'yomitoku_dbnet'
    readable_name = 'YomiToku DBNet'
    key = 'B'
    config_entry = 'yomitoku_dbnet'
    local = True
    languages = ['*']
    threading_support = True
    requirements = ['torch', 'torchvision', 'opencv-python-headless', 'pyclipper', 'shapely']
    model_url = 'https://huggingface.co/KotaroKinoshita/yomitoku-text-detector-dbnet-open-beta'
    detection_granularity = 'line'
    MODEL_REPO = 'KotaroKinoshita/yomitoku-text-detector-dbnet-open-beta'
    RECOMMENDED_PROCESSING = {'deskew': True, 'reorder_text': True, 'furigana_filter': True, 'crop_padding_mode': 'none'}
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=True,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=True,
        recognition_confidence=False,
        polygons=True,
    )

    PARAMS = [
        Param('repo_id', str, default=None, help='HuggingFace repository override'),
        Param('thresh', float, default=0.2, min=0.0, max=1.0, help='Binarization threshold'),
        Param('box_thresh', float, default=0.5, min=0.0, max=1.0, help='Box score threshold'),
        Param('unclip_ratio', float, default=2.0, min=0.1, max=10.0, help='DB contour expansion. 2.0 is the installed upstream family default; larger values can include neighboring text.'),
        Param('max_candidates', int, default=1500, min=1, help='Max candidate boxes'),
        Param('min_size', int, default=2, min=1, help='Minimum box size in pixels'),
        Param('shortest_size', int, default=1280, min=128, max=4096, help='Resize shortest edge to'),
        Param('limit_size', int, default=1600, min=128, max=8192, help='Max resized edge'),
        Param('force_cpu', bool, default=False, help='Force CPU inference'),
        Param('device', str, default='auto', help='cpu/cuda/mps/auto'),
        Param('model_path', str, default=None, help='Explicit local model path override'),
    ]

    def __init__(self, config: Optional[dict] = None):
        params = resolve_params(self.__class__, config)
        config = params
        try:
            import torch
            from ...engines._vendor.yomitoku.models.dbnet_plus import DBNet
            from ...engines._vendor.yomitoku.postprocessor.dbnet_postporcessor import DBnetPostProcessor
        except ImportError as e:
            logger.warning(f'Dependencies not available ({e}), YomiToku DBNet will not work!')
            return

        repo_id = config.get('repo_id') or self.MODEL_REPO
        self.device = device_preference({'force_cpu': params['force_cpu'], 'device': params['device']})
        logger.info(f'Loading YomiToku DBNet model, using device {self.device}')
        cfg = SimpleNamespace(
            backbone={'name': 'resnet50', 'dilation': True},
            decoder={'in_channels': [256, 512, 1024, 2048], 'hidden_dim': 256, 'adaptive': True, 'serial': True, 'smooth': False, 'k': 50},
            data={'shortest_size': 1280, 'limit_size': 1600},
            post_process={'min_size': 2, 'thresh': 0.2, 'box_thresh': 0.5, 'max_candidates': 1500, 'unclip_ratio': 7.0},
        )
        try:
            from safetensors.torch import load_file
            weights_path = resolve_asset(repo_id, 'model.safetensors', params, self.name)
            self.model = DBNet(cfg)
            self.model.load_state_dict(load_file(str(weights_path)), strict=True)
        except Exception as e:
            logger.warning(f'Could not load YomiToku DBNet model: {e}')
            return
        self.model.eval()
        self.model.to(self.device)
        self._torch = torch

        self.post_processor = DBnetPostProcessor(
            thresh=params['thresh'],
            box_thresh=params['box_thresh'],
            max_candidates=params['max_candidates'],
            unclip_ratio=params['unclip_ratio'],
            min_size=params['min_size'],
        )
        self.shortest_size = params['shortest_size']
        self.limit_size = params['limit_size']

        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready')

    def _preprocess(self, img: Image.Image):
        import cv2
        # PIL RGB -> BGR float (mirrors the original BGR pipeline)
        arr = np.asarray(img.convert('RGB'))[:, :, ::-1].copy().astype(np.float32)
        h, w = arr.shape[:2]
        scale = self.shortest_size / min(h, w)
        if h < w:
            new_h, new_w = self.shortest_size, int(w * scale)
        else:
            new_h, new_w = int(h * scale), self.shortest_size
        if max(new_h, new_w) > self.limit_size:
            scale = float(self.limit_size) / max(new_h, new_w)
            new_h, new_w = int(new_h * scale), int(new_w * scale)
        new_w = max(int(new_w / 32) * 32, 32)
        new_h = max(int(new_h / 32) * 32, 32)
        arr = cv2.resize(arr, (new_w, new_h))
        # Upstream's BGR input is reversed twice in preprocessing; keep BGR here.
        arr = arr / 255.0
        arr = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        tensor = self._torch.as_tensor(arr.astype(np.float32).transpose(2, 0, 1))[None]
        return tensor

    def detect_bboxes(self, image) -> OcrDetectionResult:
        img, is_path = input_to_pil_image(image)
        if not img:
            return OcrDetectionResult(image_properties=ImageProperties(0, 0), detections=[])
        try:
            return self._detect(img)
        finally:
            if is_path:
                img.close()

    def _detect(self, img: Image.Image) -> OcrDetectionResult:
        w, h = img.size
        tensor = self._preprocess(img).to(self.device)
        with self._torch.inference_mode():
            preds = self.model(tensor)
        quads, scores = self.post_processor(preds, (h, w))

        detections: List[DetectionData] = []
        for quad, score in zip(quads, scores):
            quad = np.asarray(quad, dtype=float)
            detections.append(DetectionData(
                bounding_box=quad_to_bounding_box(*quad[0], *quad[1], *quad[2], *quad[3], w, h),
                polygon=quad.tolist(),
                confidence=float(score),
                is_vertical=None,
            ))
        return OcrDetectionResult(
            image_properties=ImageProperties(width=w, height=h),
            detections=detections,
        )


class YomitokuDbnetV21Detector(YomitokuDbnetDetector):
    name = 'yomitoku_dbnet_v2_1'
    readable_name = 'YomiToku DBNet v2.1'
    config_entry = name
    MODEL_REPO = 'KotaroKinoshita/yomitoku-text-detector-dbnet-v2_1'
    model_url = f'https://huggingface.co/{MODEL_REPO}'
    _family_for_payload = ModelFamily(name, [ModelSpec(
        'model.safetensors', repo_id=MODEL_REPO, backend='torch', precision='fp32')])
