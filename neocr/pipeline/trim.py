"""
Image margin trimming pre-processor.

Detects uniform (or near-uniform) borders around an image — scan margins,
letterboxing, screenshot chrome — and returns the bounding box of the
actual content. Applied before detection when `trim_margins` is enabled
(docs/specs/settings-layering.md catalog).
"""

from typing import Optional, Tuple

import numpy as np
from PIL import Image


def trim_bbox(img: Image.Image, threshold: int = 12) -> Optional[Tuple[int, int, int, int]]:
    """
    Content bounding box of an image: rows/columns whose deviation from
    the dominant border color exceeds `threshold` (0-255) are content.
    Returns None when the image is (almost) entirely uniform.
    """
    arr = np.asarray(img.convert('RGB')).astype(np.int16)
    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return None

    # dominant border color: median of the four edges
    edges = np.concatenate([
        arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]
    ])
    reference = np.median(edges, axis=0)

    diff = np.abs(arr - reference).max(axis=2)
    mask = diff > threshold

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return None

    y1, y2 = int(rows[0]), int(rows[-1]) + 1
    x1, x2 = int(cols[0]), int(cols[-1]) + 1
    if (y2 - y1) >= h and (x2 - x1) >= w:
        return None  # nothing to trim
    return (x1, y1, x2, y2)


def trim_image(img: Image.Image, threshold: int = 12) -> Image.Image:
    bbox = trim_bbox(img, threshold)
    if bbox is None:
        return img
    return img.crop(bbox)
