"""Ultralytics-free pre- and postprocessing for exported YOLO graphs.

Shared by the detectors that run a YOLO export on ONNX Runtime or ncnn.
Kept private (underscore prefix) so the registry does not scan it.
"""

import numpy as np


def letterbox(image, imgsz, square=True):
    """Centred aspect-preserving resize with grey (114) padding -> (NCHW 0-1 floats, ratio, left, top).

    `square=False` pads only to the next multiple of 32, as Ultralytics does for
    graphs with a dynamic input: a manga page then costs a third less.
    """
    import cv2
    rgb = np.asarray(image.convert('RGB'))
    h, w = rgb.shape[:2]
    ratio = min(imgsz / w, imgsz / h)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    cw, ch = (imgsz, imgsz) if square else (-(-nw // 32) * 32, -(-nh // 32) * 32)
    left, top = (cw - nw) // 2, (ch - nh) // 2
    canvas = np.full((ch, cw, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0, ratio, left, top


def boxes_to_image(centres, ratio, left, top, size):
    """(N, 4+) cx, cy, w, h in letterboxed pixels -> clipped xyxy in image pixels, and which are not empty."""
    w, h = size
    half = centres[:, 2:4] / 2
    corners = np.concatenate([centres[:, :2] - half, centres[:, :2] + half], 1)
    boxes = np.clip((corners - [left, top, left, top]) / ratio, 0, [w, h, w, h])
    return boxes, (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])


def instance_mask(coefficients, prototypes, box, ratio, left, top, stride=4):
    """One instance mask at image resolution, cropped to its box -> (uint8 mask, (x, y) origin).

    Interpolates the mask logits, not a binary mask, as Ultralytics' retina masks do, but
    only inside the box: a page-sized array per instance is slow to build and to encode.
    """
    import cv2
    x1, y1 = int(np.floor(box[0])), int(np.floor(box[1]))
    x2, y2 = int(np.ceil(box[2])), int(np.ceil(box[3]))
    # The prototype window around the box, with a margin for the interpolation.
    ph, pw = prototypes.shape[1:]
    u1 = max(0, int((x1 * ratio + left) / stride) - 2)
    v1 = max(0, int((y1 * ratio + top) / stride) - 2)
    u2 = min(pw, int(np.ceil((x2 * ratio + left) / stride)) + 2)
    v2 = min(ph, int(np.ceil((y2 * ratio + top) / stride)) + 2)
    logits = np.tensordot(coefficients, prototypes[:, v1:v2, u1:u2], 1).astype(np.float32)
    # Pixel centres: image x -> letterboxed (x + .5) * ratio + left -> prototype / stride - .5.
    scale = ratio / stride
    matrix = np.float32([[scale, 0, (x1 + .5) * scale + left / stride - .5 - u1],
                         [0, scale, (y1 + .5) * scale + top / stride - .5 - v1]])
    window = cv2.warpAffine(logits, matrix, (x2 - x1, y2 - y1),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return (window > 0).astype(np.uint8), (x1, y1)
