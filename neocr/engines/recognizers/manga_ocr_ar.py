"""muscgab manga-ocr-ar-experimental: autoregressive Japanese text-box OCR.

A 12-layer ViT at 14-pixel patches (at most 324, aspect ratio kept) and a
one-layer decoder over the 6,817 characters shared with manga-ocr-CPT, read
greedily. The weights are the `ns3-98k` branch, a noisy-student round trained
from scratch; the author calls the repository an experimental preview whose
weights may change, so the evaluated commit is pinned.

Weights CC BY-NC-SA 4.0, vision tower layout from MonkeyOCRv2 (its licence is
in the repository). The network code here is neocr's own.
https://huggingface.co/muscgab/manga-ocr-ar-experimental/tree/ns3-98k
"""

import json
import math

import numpy as np
from PIL import Image

from ._animetext_ocr import is_placeholder
from ..models import ModelFamily, ModelSpec, device_preference, resolve_asset, resolve_family
from ..ncnn_graphs import backend_params
from ...pipeline.base import BaseRecognizer, Choice, Param, resolve_params
from ...pipeline.data_types import EngineCapabilities, OcrTextResult, RecognitionData


AR_REPO = 'muscgab/manga-ocr-ar-experimental'
AR_REVISION = '07b685c880c23b34f3449cee998058ef08396fc1'
AR_FAMILY = ModelFamily('manga_ocr_ar', [ModelSpec(
    'model.safetensors', repo_id=AR_REPO, revision=AR_REVISION, backend='torch', precision='fp32')])
PATCH = 14
MEAN = np.float32([0.48145466, 0.4578275, 0.40821073])
STD = np.float32([0.26862954, 0.26130258, 0.27577711])


def grid(height, width, budget):
    """Largest uniform scale whose patch grid fits the budget -> (scale, rows, columns)."""
    low, high = 1e-4, 1000.0
    for _ in range(60):
        middle = (low + high) / 2
        if math.ceil(height * middle / PATCH) * math.ceil(width * middle / PATCH) <= budget:
            low = middle
        else:
            high = middle
    return low, math.ceil(height * low / PATCH), math.ceil(width * low / PATCH)


def preprocess(image, budget):
    """-> (rows x columns, 588) patches of the crop at the upper left of its grid, and the grid.
    The rest of the grid takes the median border colour."""
    image = image.convert('RGB')
    scale, rows, columns = grid(image.height, image.width, budget)
    width = max(1, min(columns * PATCH, round(image.width * scale)))
    height = max(1, min(rows * PATCH, round(image.height * scale)))
    small = np.asarray(image.resize((width, height), Image.Resampling.BICUBIC), np.uint8)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    canvas = np.empty((rows * PATCH, columns * PATCH, 3), np.uint8)
    canvas[:] = np.median(border, axis=0).astype(np.uint8)
    canvas[:height, :width] = small
    pixels = (canvas.astype(np.float32) / 255.0 - MEAN) / STD
    patches = pixels.reshape(rows, PATCH, columns, PATCH, 3).transpose(0, 2, 4, 1, 3)
    return patches.reshape(rows * columns, -1), (rows, columns)


class MangaOcrArRecognizer(BaseRecognizer):
    name = 'manga_ocr_ar'
    readable_name = 'Manga OCR AR (experimental)'
    config_entry = name
    model_url = 'https://huggingface.co/muscgab/manga-ocr-ar-experimental'
    requirements = ['torch', 'safetensors']
    languages = ['ja']
    threading_support = True
    capabilities = EngineCapabilities(regions=True, recognition_confidence=True)
    _family_for_payload = AR_FAMILY
    RECOMMENDED_PROCESSING = {'crop_padding_mode': 'none', 'reorder_text': False}
    PARAMS = [
        Param('batch_size', int, 16, min=1, max=256, help='Crops decoded together, grouped by size.'),
        Param('drop_placeholder', bool, True,
              help="Return no text when the model emits AnimeText-OCR's placeholder label for unreadable crops; the raw output stays in recognition metadata."),
        Param('precision', choices=Choice(['auto', 'fp32', 'bf16', 'fp16']), default='auto',
              help='auto: bf16 on a CUDA card that supports it, fp32 elsewhere. fp32 reproduces the reference on the CPU. ncnn: fp32 or fp16.'),
        *backend_params('torch', precision=False),
        Param('device', str, 'auto', help='torch: cpu/cuda/mps/auto. ncnn: auto or vulkan:N; the text decoder stays on the CPU.'),
        Param('model_path', str, None, help='Local directory holding model.safetensors, config.json and vocab.json.'),
    ]

    def __init__(self, config=None):
        import torch
        from safetensors.torch import load_file
        from ._manga_ocr_ar import ArNet

        self.params = resolve_params(type(self), config)
        source = {'revision': AR_REVISION, **self.params}
        # The runtime precision does not select a file.
        weights = resolve_family(AR_FAMILY, self.name, {**self.params, 'backend': 'torch', 'precision': 'fp32'})
        settings, vocabulary = (json.loads(resolve_asset(AR_REPO, name, source, self.name).read_text(encoding='utf-8'))
                                for name in ('config.json', 'vocab.json'))
        self.characters, self.budget = vocabulary['characters'], settings['patch_budget']
        ncnn = self.params['backend'] == 'ncnn'
        self.device = 'cpu' if ncnn else device_preference(self.params)
        precision = 'fp32' if ncnn else self.params['precision']
        if precision == 'auto':
            precision = 'bf16' if self.device == 'cuda' and torch.cuda.is_bf16_supported() else 'fp32'
        self.dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[precision]
        self.net = ArNet(load_file(str(weights)), settings, len(self.characters), self.device)
        if ncnn:
            from ..ncnn_readers import ArEncoder
            self.net.memories = ArEncoder(self.name, weights, self.params, self.net)
        self.torch = torch
        self.available = True

    def _generate(self, crops):
        torch = self.torch
        items = [preprocess(crop, self.budget) for crop in crops]
        count, longest = len(items), max(len(patches) for patches, _ in items)
        patches = np.zeros((count, longest, 3 * PATCH * PATCH), np.float32)
        valid, places = np.zeros((count, longest), bool), np.zeros((2, count, longest), np.int64)
        for i, (values, (rows, columns)) in enumerate(items):
            n = len(values)
            patches[i, :n], valid[i, :n] = values, True
            places[:, i, :n] = np.divmod(np.arange(n), columns)
        sizes = np.array([size for _, size in items], np.float32)
        inputs = [torch.from_numpy(a).to(self.net.device) for a in (patches, valid, places[0], places[1], sizes[:, 0], sizes[:, 1])]
        with torch.autocast(self.net.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            return self.net.greedy(*inputs)

    def read(self, crops):
        """-> [(text, mean token probability)] in input order."""
        out = [('', None)] * len(crops)
        order = sorted(range(len(crops)), key=lambda i: crops[i].width * crops[i].height)
        for start in range(0, len(order), self.params['batch_size']):
            batch = order[start:start + self.params['batch_size']]
            for i, (ids, scores) in zip(batch, self._generate([crops[i] for i in batch])):
                out[i] = ''.join(self.characters[k] for k in ids), float(np.mean(scores)) if scores else None
        return out

    def recognize_texts(self, image, crops, detections=None):
        results = []
        for index, (text, confidence) in enumerate(self.read(crops)):
            metadata = {'confidence_source': 'mean greedy token probability'}
            if self.params['drop_placeholder'] and is_placeholder(text):
                metadata['placeholder'], text, confidence = text, '', None
            results.append(RecognitionData(text, confidence=confidence, metadata=metadata,
                                           is_vertical=detections[index].is_vertical if detections else None))
        return OcrTextResult(results)
