"""
Comic Text Detector — block/line detection for manga with text masks.

Vendored inference core of https://github.com/kha-white/comic-text-detector
(GPL-3.0, see _vendor/comic_text_detector/LICENSE): a YOLO block detector +
U-Net text segmentation + DBNet line detection in one checkpoint. Produces
text blocks with line quads, refined text masks (for mokuro-style line
rectification/chunking) and vertical text flags.

Detections are emitted at line granularity: each line may be split into
several pre-rectified chunk crops (sharing group_id/line_id) when it is too
long for a recognizer, following the mokuro algorithm.
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, device_preference, log_model_resolved, resolve_model
from ...pipeline.base import BaseDetector, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, ImageProperties, OcrDetectionResult
from ...pipeline.utils import input_to_pil_image, pil_image_to_numpy_array, quad_to_bounding_box, rectangle_to_bounding_box

CTD_FAMILY = ModelFamily(
    name='comic_text_detector',
    specs=[
        ModelSpec(
            filename='comictextdetector.pt',
            url='https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt',
            backend='torch',
            precision='fp32',
        ),
    ],
)

CTD_LEGACY_DIR = Path.home() / '.cache' / 'manga-ocr'


class ComicTextDetector(BaseDetector):
    name = 'ctd'
    readable_name = 'Comic Text Detector'
    key = 'C'
    config_entry = 'ctd'
    local = True
    languages = ['ja']
    threading_support = True
    requirements = ['torch', 'opencv-python-headless', 'pyclipper', 'shapely', 'scipy']
    model_url = 'https://github.com/kha-white/comic-text-detector'
    detection_granularity = 'line'
    text_classes = {'text'}
    RECOMMENDED_PROCESSING = {'reorder_text': True, 'furigana_filter': True, 'crop_padding_mode': 'none'}
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=True,
        paragraphs=True,
        paragraph_bounding_boxes=True,
        masks=True,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
        regions=True,
        region_bounding_boxes=True,
        polygons=True,
        inferred=['line direction', 'geometric reading order'],
    )
    PARAMS = [
        Param('chunking', bool, default=True, help='Split long lines into chunks (mokuro-style)'),
        Param('textheight', int, default=64, min=16, max=256, help='Line rectification height for chunking'),
        Param('input_size', int, default=1024, min=256, max=2048, help='Model input size'),
        Param('conf_thresh', float, default=0.4, min=0.0, max=1.0, help='Block detection confidence threshold'),
        Param('nms_thresh', float, default=0.35, min=0.0, max=1.0, help='Block NMS threshold'),
        Param('box_thresh', float, default=0.6, min=0.0, max=1.0, help='Line box score threshold'),
        Param('force_cpu', bool, default=False, help='Force CPU inference'),
        Param('device', str, default='auto', help='cpu/cuda/mps/auto'),
        Param('model_path', str, default=None, help='Explicit local model path override'),
    ]

    def __init__(self, config: Optional[dict] = None):
        params = resolve_params(self.__class__, config)
        try:
            import cv2  # noqa: F401
            import scipy  # noqa: F401
            import torch
            from ...engines._vendor.comic_text_detector.inference import TextDetector
        except ImportError as e:
            logger.warning(f'Dependencies not available ({e}), Comic Text Detector will not work!')
            return

        # honor the model downloaded by old neocr versions
        ctd_path = CTD_LEGACY_DIR / 'comictextdetector.pt'
        if params.get('model_path'):
            model_path = Path(params['model_path']).expanduser()
            if not model_path.is_file():
                raise FileNotFoundError(model_path)
        elif ctd_path.exists():
            model_path = ctd_path
        else:
            model_path = resolve_model(CTD_FAMILY.default(), engine_name=self.name)
        log_model_resolved(self.readable_name, '', model_path)

        device = device_preference({'force_cpu': params['force_cpu'], 'device': params['device']})
        logger.info(f'Loading comic text detector model, using device {device}')
        self.text_detector_model = TextDetector(
            model_path=str(model_path), input_size=params['input_size'], device=device, act='leaky',
            conf_thresh=params['conf_thresh'], nms_thresh=params['nms_thresh'],
            box_thresh=params['box_thresh'])
        self._cv2 = __import__('cv2')
        self._torch = torch
        self._TextDetector = TextDetector

        self.chunking = params['chunking']
        self.textheight = params['textheight']
        self.box_thresh = params['box_thresh']

        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready')

    def detect_masks(self, image) -> OcrDetectionResult:
        """Detection pass returning refined text masks on each DetectionData."""
        return self.detect_bboxes(image)

    def detect_bboxes(self, image) -> OcrDetectionResult:
        img, is_path = input_to_pil_image(image)
        if not img:
            return OcrDetectionResult(image_properties=ImageProperties(0, 0), detections=[])
        try:
            return self._detect(img)
        finally:
            if is_path:
                img.close()

    # --- mokuro-derived line chunking (https://github.com/kha-white/mokuro) ---

    def _split_into_chunks(self, img_np, mask_refined, blk, line_idx, textheight, max_ratio, anchor_window):
        from scipy.signal.windows import gaussian
        line_crop = blk.get_transformed_region(img_np, line_idx, textheight)

        h, w, *_ = line_crop.shape
        ratio = w / h

        if ratio <= max_ratio:
            return [line_crop], []
        else:
            k = gaussian(textheight * 2, textheight / 8)

            line_mask = blk.get_transformed_region(mask_refined, line_idx, textheight)
            num_chunks = int(np.ceil(ratio / max_ratio))

            anchors = np.linspace(0, w, num_chunks + 1)[1:-1]

            line_density = line_mask.sum(axis=0)
            line_density = np.convolve(line_density, k, 'same')
            peak = line_density.max()
            if peak <= 0:
                return [line_crop], []
            line_density /= peak

            anchor_window *= textheight

            cut_points = []
            for anchor in anchors:
                anchor = int(anchor)

                n0 = int(np.clip(anchor - anchor_window // 2, 0, w - 1))
                n1 = int(np.clip(anchor + anchor_window // 2, n0 + 1, w))

                p = line_density[n0:n1].argmin()
                p += n0

                cut_points.append(p)

            return np.split(line_crop, cut_points, axis=1), cut_points

    def _chunk_polygon(self, line_quad: np.ndarray, vertical: bool, f0: float, f1: float) -> List[List[float]]:
        """
        Approximate the polygon of a chunk occupying fractions [f0, f1] of a
        line quad (points ordered TL, TR, BR, BL) along the reading axis.
        """
        tl, tr, br, bl = [np.asarray(p, dtype=float) for p in line_quad]
        poly = []
        if vertical:
            # reading direction: top -> bottom (chunks are rotated 90deg clockwise)
            for f in (f0, f1):
                top = tl + (bl - tl) * f
                bottom = tr + (br - tr) * f
                poly.append(top.tolist())
                poly.append(bottom.tolist())
            # order: top@f0, bottom@f0, bottom@f1, top@f1
            return [poly[0], poly[1], poly[3], poly[2]]
        else:
            for f in (f0, f1):
                left = tl + (tr - tl) * f
                right = bl + (br - bl) * f
                poly.append(left.tolist())
                poly.append(right.tolist())
            return [poly[0], poly[2], poly[3], poly[1]]

    def _detect(self, img: Image.Image) -> OcrDetectionResult:
        img_np = pil_image_to_numpy_array(img)[:, :, :3]
        img_width, img_height = img.size

        _, mask_refined, blk_list = self.text_detector_model(img_np, refine_mode=1, keep_undetected_mask=True)

        detections: List[DetectionData] = []
        line_counter = 0
        for blk_idx, blk in enumerate(blk_list):
            vertical = bool(blk.vertical)
            max_ratio = 16 if vertical else 8
            for line_idx, line in enumerate(blk.lines_array()):
                line_quad = np.asarray(line, dtype=float)
                if self.chunking:
                    chunks, cut_points = self._split_into_chunks(
                        img_np, mask_refined, blk, line_idx,
                        textheight=self.textheight, max_ratio=max_ratio, anchor_window=2,
                    )
                else:
                    chunks = [blk.get_transformed_region(img_np, line_idx, self.textheight)]
                    cut_points = []

                if cut_points:
                    w = sum(chunk.shape[1] for chunk in chunks)
                    boundaries = [0] + list(cut_points) + [w]
                else:
                    boundaries = [0, 1]
                    w = 1

                line_id = line_counter
                line_counter += 1

                for chunk_idx, chunk in enumerate(chunks):
                    chunk = np.asarray(chunk)
                    if vertical:
                        chunk = self._cv2.rotate(chunk, self._cv2.ROTATE_90_CLOCKWISE)
                    if cut_points:
                        c0, c1 = boundaries[chunk_idx], boundaries[chunk_idx + 1]
                        f0, f1 = c0 / w, c1 / w
                    else:
                        f0, f1 = 0.0, 1.0
                    polygon = self._chunk_polygon(line_quad, vertical, f0, f1)
                    ch, cw = chunk.shape[:2]
                    crop_transform = self._cv2.getPerspectiveTransform(
                        np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]]), np.float32(polygon))
                    x1 = min(p[0] for p in polygon)
                    y1 = min(p[1] for p in polygon)
                    x2 = max(p[0] for p in polygon)
                    y2 = max(p[1] for p in polygon)
                    detections.append(DetectionData(
                        bounding_box=rectangle_to_bounding_box(x1, y1, x2, y2, img_width, img_height),
                        polygon=polygon,
                        group_id=blk_idx,
                        line_id=line_id,
                        is_vertical=vertical,
                        crop=chunk,
                        class_label='text',
                        crop_transform=crop_transform,
                        reading_order=len(detections),
                        metadata={'chunk_index': chunk_idx, 'orientation_source': 'CTD line grouping'},
                    ))

        return OcrDetectionResult(
            image_properties=ImageProperties(width=img_width, height=img_height),
            detections=detections,
            mask=mask_refined,
        )
