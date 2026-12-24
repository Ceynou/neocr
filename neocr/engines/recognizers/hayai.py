"""Hayai OCR v2.7 "Supernova": fast multilingual crop-level text recognition.

A SigLIP2 NaFlex vision encoder (native aspect ratio, 128 to 512 patches of 16
pixels) and a 12-layer decoder, about 158M parameters. It reads horizontal and
vertical Japanese, Chinese, Korean and English crops in one pass, greedily.

neocr runs the network with its own code (_hayai.py): the release's remote code
is not executed, and its hidden dependency on google/siglip2-base-patch16-naflex
for a configuration file does not apply.

Weights Apache-2.0. https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova
"""

import math

import numpy as np
from PIL import Image

from ..models import ModelFamily, ModelSpec, device_preference, resolve_asset, resolve_family
from ..ncnn_graphs import backend_params
from ...pipeline.base import BaseRecognizer, Choice, Param, resolve_params
from ...pipeline.data_types import EngineCapabilities, OcrTextResult, RecognitionData


HAYAI_REPO = 'JustANormalTinkerer/hayai-ocr-v2.7-supernova'
HAYAI_REVISION = '90fc61482c33858ee9ea227cd797f6fdff33345c'
HAYAI_FAMILY = ModelFamily('hayai', [ModelSpec(
    'model.safetensors', repo_id=HAYAI_REPO, revision=HAYAI_REVISION, backend='torch', precision='fp32')])
PATCH, MIN_PATCHES, MAX_SCALE = 16, 64, 4.0
TIERS = (128, 192, 256, 384, 512)


def patch_grid(height, width, budget):
    """The release's NaFlex sizing -> (rows, columns) of 16-pixel patches within the budget.
    Crops grow at most fourfold unless that leaves them under 64 patches."""
    def fit(low, high, limit):
        while high - low >= 1e-5:
            scale = (low + high) / 2
            if math.prod(cells(scale)) <= limit:
                low = scale
            else:
                high = scale
        return low

    def cells(scale):
        return max(1, math.ceil(height * scale / PATCH)), max(1, math.ceil(width * scale / PATCH))
    scale = fit(1e-5, MAX_SCALE, budget)
    if math.prod(cells(scale)) < MIN_PATCHES:
        scale = fit(scale, 100.0, min(MIN_PATCHES, budget))
    return cells(scale)


def patch_budget(height, width):
    """The release's choice of patch budget from a crop's size and shape. Its rule that gives
    very large square crops 512 patches is unreachable in the released code, so it is left out."""
    counts, scales = {}, {}
    for tier in TIERS:
        rows, columns = patch_grid(height, width, tier)
        counts[tier], scales[tier] = rows * columns, min(rows * PATCH / height, columns * PATCH / width)
    if counts[128] == counts[512]:
        return 128
    aspect, ratio = max(height, width) / min(height, width), width / height
    square, horizontal = .77 <= ratio <= 1.30, ratio > 1.30
    if not square:
        if scales[128] >= (2.35 if horizontal else 1.65) and aspect < (3.2 if horizontal else 3.8):
            return 128
        if scales[384] < 1.05 or aspect >= 5.5 and scales[384] < 1.55 or aspect >= 7.5 and scales[384] < 2.00:
            return 512
    scale = scales[256]
    if counts[384] > counts[256] and (scale < 1.28 or square and scale < 2.20 or horizontal and scale < 1.45
                                      or aspect >= 3.8 and scale < 1.75 or aspect >= 5.0 and scale < 2.20):
        return 384
    if counts[192] == counts[128]:
        return 128
    if counts[256] == counts[192]:
        return 192
    if not square and scales[192] >= (1.85 if horizontal else 1.55) and aspect < (3.0 if horizontal else 3.6):
        return 192
    return 256


def patches(image, rows, columns):
    """-> (rows x columns, 768) pixels of each patch in [-1, 1]."""
    size = columns * PATCH, rows * PATCH
    image = image.convert('RGB')
    pixels = np.asarray(image if image.size == size else image.resize(size, Image.Resampling.BILINEAR), np.float32)
    pixels = pixels.reshape(rows, PATCH, columns, PATCH, 3).transpose(0, 2, 1, 3, 4)
    return pixels.reshape(rows * columns, -1) * np.float32(2 / 255) - 1


def cell_sources(rows, columns, length):
    """Patches under each 2x2 projector cell; an odd last row or column repeats -> (4, length)."""
    y, x = np.divmod(np.arange(length), (columns + 1) // 2)
    return np.stack([np.minimum(2 * y + dy, rows - 1) * columns + np.minimum(2 * x + dx, columns - 1)
                     for dy in (0, 1) for dx in (0, 1)])


def cell_neighbours(rows, columns, length):
    """The 3x3 cells around each cell of a (rows, columns) cell grid, clamped at the edges -> (9, length)."""
    y, x = np.divmod(np.arange(length), columns)
    return np.stack([np.clip(y + dy, 0, rows - 1) * columns + np.clip(x + dx, 0, columns - 1)
                     for dy in (-1, 0, 1) for dx in (-1, 0, 1)])


def flow_masks(rows, columns, length):
    """Which cells each cell sees in the projector's reading-order pass: those before it in rows from
    the upper left (4 heads), or in columns from the upper right (4 heads) -> (8, length, length)."""
    place = np.arange(length)
    valid = place < rows * columns
    y, x = np.divmod(place, columns)
    rank = np.maximum(columns - 1 - x, 0) * rows + y
    masks = np.stack([order[:, None] >= order[None] for order in (place, rank)]) & valid
    masks[:, ~valid, 0] = True  # Padding needs one open key.
    return masks.repeat(4, axis=0)


class HayaiRecognizer(BaseRecognizer):
    name = 'hayai'
    readable_name = 'Hayai OCR v2.7'
    key = 'A'
    config_entry = 'hayai'
    model_url = f'https://huggingface.co/{HAYAI_REPO}'
    requirements = ['torch', 'safetensors', 'tokenizers']
    languages = ['ja', 'zh', 'ko', 'en']
    threading_support = True
    SETTING_OVERRIDES = ['language', 'normalization_nfkc', 'normalization_cjk_spaces', 'normalization_strip_control']
    RECOMMENDED_PROCESSING = {'normalization_nfkc': True, 'normalization_cjk_spaces': True,
                              'normalization_strip_control': True, 'crop_padding_mode': 'none'}
    capabilities = EngineCapabilities(lines=True, regions=True, recognition_confidence=True)
    _family_for_payload = HAYAI_FAMILY
    PARAMS = [
        Param('precision', choices=Choice(['auto', 'fp32', 'bf16', 'fp16']), default='auto',
              help='auto: fp16 on CUDA, fp32 elsewhere. ncnn: fp32 or fp16.'),
        *backend_params('torch', precision=False),
        Param('max_num_patches', int, 0, min=0, max=1024,
              help="Vision patches per crop. 0 picks 128 to 512 from the crop's size and shape, as the release recommends."),
        Param('max_new_tokens', int, 128, min=1, max=512, help='Generated tokens per crop.'),
        Param('batch_size', int, 8, min=1, max=256, help='Crops decoded together, grouped by size.'),
        Param('device', str, 'auto', help='torch: cpu/cuda/mps/auto. ncnn: auto or vulkan:N; the text decoder stays on the CPU.'),
        Param('model_path', str, None, help='Local directory holding model.safetensors and tokenizer.json.'),
    ]

    def __init__(self, config=None, language='ja'):
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from ._hayai import HayaiNet

        self.params = resolve_params(type(self), config)
        # The runtime precision does not select a file.
        weights = resolve_family(HAYAI_FAMILY, self.name, {**self.params, 'backend': 'torch', 'precision': 'fp32'})
        self.tokenizer = Tokenizer.from_file(str(resolve_asset(
            HAYAI_REPO, 'tokenizer.json', {'revision': HAYAI_REVISION, **self.params}, self.name)))
        self.bos, *self.stops = (self.tokenizer.token_to_id(token) for token in ('<bos>', '<eos>', '<pad>'))
        ncnn = self.params['backend'] == 'ncnn'
        self.device = 'cpu' if ncnn else device_preference(self.params)
        precision = 'fp32' if ncnn else self.params['precision']
        if precision == 'auto':
            precision = 'fp16' if self.device == 'cuda' else 'fp32'
        self.dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[precision]
        self.net = HayaiNet(load_file(str(weights)), self.device)
        if ncnn:
            from ..ncnn_readers import HayaiEncoder
            self.net.encode = HayaiEncoder(self.name, weights, self.params, self.net)
        self.torch = torch
        self.available = True

    def _grid(self, crop):
        return patch_grid(crop.height, crop.width,
                          self.params['max_num_patches'] or patch_budget(crop.height, crop.width))

    def _generate(self, crops, grids):
        cells = [((rows + 1) // 2, (columns + 1) // 2) for rows, columns in grids]
        length = max(rows * columns for rows, columns in cells)
        pixels = np.zeros((len(crops), max(rows * columns for rows, columns in grids), 3 * PATCH * PATCH), np.float32)
        for i, (crop, grid) in enumerate(zip(crops, grids)):
            pixels[i, :grid[0] * grid[1]] = patches(crop, *grid)
        tables = [np.stack([build(*size, length) for size in sizes])
                  for build, sizes in ((cell_sources, grids), (cell_neighbours, cells), (flow_masks, cells))]
        with self.torch.autocast(self.net.device.type, dtype=self.dtype, enabled=self.dtype != self.torch.float32):
            return self.net.greedy(pixels, grids, *tables, self.bos, self.stops, self.params['max_new_tokens'])

    def read(self, crops):
        """-> [(text, mean token probability)] in input order."""
        out = [('', None)] * len(crops)
        grids = [self._grid(crop) for crop in crops]
        order = sorted(range(len(crops)), key=lambda i: math.prod(grids[i]))
        for start in range(0, len(order), self.params['batch_size']):
            batch = order[start:start + self.params['batch_size']]
            for i, (ids, scores) in zip(batch, self._generate([crops[i] for i in batch], [grids[i] for i in batch])):
                out[i] = self.tokenizer.decode(ids, skip_special_tokens=True), float(np.mean(scores)) if scores else None
        return out

    def recognize_texts(self, image, crops, detections=None):
        return OcrTextResult([RecognitionData(
            text, confidence=confidence, is_vertical=detections[i].is_vertical if detections else None,
            metadata={'confidence_source': 'mean greedy token probability'})
            for i, (text, confidence) in enumerate(self.read(crops))])
