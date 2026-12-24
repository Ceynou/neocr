"""manga-text-mask-birefnet: pixel masks of the lettering in a text crop.

The model takes one crop around a dialogue block or sound effect, not a page:
the pipeline hands it every block of detected text and pastes the masks into a
page mask. That mask is part of the JSON layout (for cleaning or typesetting)
and, with `mask_crops`, hides the artwork around the text from the recognizer.

`coverage` (the author's default) also covers attached outlines and backing;
`glyph` only the letter shapes. Crops are shrunk, never enlarged, to at most
144 cells of 32x32 pixels, as in the release's predict.py.

"Built with DINOv3": weights under the DINOv3 licence. The network code here is
neocr's own. https://huggingface.co/muscgab/manga-text-mask-birefnet
"""

import math

import numpy as np

from ..models import ModelFamily, ModelSpec, device_preference, resolve_family
from ...pipeline.base import BaseMasker, Choice, Param, resolve_params
from ...pipeline.data_types import EngineCapabilities


MASK_REVISION = 'd7991f8fb9e19cd1984545ebaa4c0bb3e8ef8246'
MASK_FAMILY = ModelFamily('manga_text_mask', [ModelSpec(
    f'manga-text-mask-birefnet-{variant}.safetensors', repo_id='muscgab/manga-text-mask-birefnet',
    revision=MASK_REVISION, variant=variant, backend='torch', precision='fp32') for variant in ('coverage', 'glyph')])
CELL, CELLS = 32, 144


def crop_geometry(height, width):
    """Size of a crop on the network's canvas: unchanged if it fits, else the largest that does."""
    if math.ceil(height / CELL) * math.ceil(width / CELL) <= CELLS:
        return height, width
    scale = max(min(CELL * rows / height, CELL * (CELLS // rows) / width)
                for rows in range(1, min(math.ceil(height / CELL), CELLS) + 1))
    return max(1, round(height * scale)), max(1, round(width * scale))


def prepare(rgb):
    """-> the crop at the upper left of a canvas of whole cells in its corner colour, and its size there."""
    import cv2
    height, width = crop_geometry(*rgb.shape[:2])
    if rgb.shape[:2] != (height, width):
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    corners = np.stack([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]])
    canvas = cv2.copyMakeBorder(rgb, 0, -height % CELL, 0, -width % CELL, cv2.BORDER_CONSTANT,
                                value=tuple(float(v) for v in np.median(corners, axis=0)))
    return canvas, (height, width)


class MangaTextMask(BaseMasker):
    name = 'manga_text_mask'
    readable_name = 'Manga Text Mask (BiRefNet)'
    config_entry = name
    model_url = 'https://huggingface.co/muscgab/manga-text-mask-birefnet'
    requirements = ['torch', 'safetensors', 'opencv-python-headless']
    languages = ['ja']
    threading_support = True
    capabilities = EngineCapabilities(masks=True)
    _family_for_payload = MASK_FAMILY
    PARAMS = [
        Param('variant', choices=Choice(['coverage', 'glyph']), default='coverage',
              help='coverage: letters with their outlines and backing (the author\'s default). glyph: the letter shapes alone.'),
        Param('device', str, 'auto', help='cpu/cuda/mps/auto.'),
        Param('model_path', str, None, help='Local safetensors file or the folder holding it.'),
    ]

    def __init__(self, config=None):
        import torch
        from ._birefnet import load

        self.params = resolve_params(type(self), config)
        self.torch, self.device = torch, device_preference(self.params)
        self.net = load(resolve_family(MASK_FAMILY, self.name, self.params), self.device)
        self.available = True

    def logits(self, canvas):
        torch = self.torch
        with torch.inference_mode():
            pixels = torch.from_numpy(canvas).to(self.device).permute(2, 0, 1)[None].float() / 255
            return self.net(pixels)[0, 0].float().cpu().numpy()

    def mask(self, crop):
        import cv2
        rgb = np.asarray(crop.convert('RGB'))
        canvas, (height, width) = prepare(rgb)
        logits = self.logits(canvas)[:height, :width]
        return cv2.resize(logits, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR) >= 0

    def mask_texts(self, crops):
        return [self.mask(crop) for crop in crops]
