"""Image-space geometry used by cropping, cascades, and layout output."""

import math

import numpy as np

from .data_types import BoundingBox


def pixel_rect(detection, size):
    if detection.polygon:
        points = np.asarray(detection.polygon, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError('Detection polygons must contain finite [x, y] points')
        return (*points.min(axis=0), *points.max(axis=0))
    box = detection.bounding_box
    w, h = size
    return box.left * w, box.top * h, box.right * w, box.bottom * h


def rect_box(rect, size):
    x1, y1, x2, y2 = map(float, rect)
    w, h = size
    return BoundingBox((x1 + x2) / (2 * w), (y1 + y2) / (2 * h),
                       (x2 - x1) / w, (y2 - y1) / h)


def intersection(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return x1, y1, max(x1, x2), max(y1, y2)


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def overlap(a, b):
    common = area(intersection(a, b))
    return common / max(area(a) + area(b) - common, 1e-12)


def covered_fraction(region, boxes):
    """Union coverage, without double-counting overlapping line rectangles."""
    intersections = [intersection(region, box) for box in boxes]
    intersections = [box for box in intersections if area(box) > 0]
    xs = sorted({x for box in intersections for x in (box[0], box[2])})
    covered = 0.0
    for left, right in zip(xs, xs[1:]):
        spans = sorted((b[1], b[3]) for b in intersections if b[0] < right and b[2] > left)
        length, end = 0.0, -math.inf
        for top, bottom in spans:
            length += max(0.0, bottom - max(top, end))
            end = max(end, bottom)
        covered += (right - left) * length
    return covered / max(area(region), 1e-12)


def transform_points(points, matrix):
    array = np.asarray(points, dtype=float)
    hom = np.column_stack((array, np.ones(len(array)))) @ np.asarray(matrix).T
    if np.any(np.abs(hom[:, 2]) < 1e-12):
        raise ValueError('Invalid crop transform')
    return (hom[:, :2] / hom[:, 2:]).tolist()


def map_local_box(box, matrix, page_size):
    points = transform_points([[box.left, box.top], [box.right, box.top],
                               [box.right, box.bottom], [box.left, box.bottom]], matrix)
    array = np.asarray(points)
    return rect_box((*array.min(axis=0), *array.max(axis=0)), page_size)


def restore_box(box, content_size, original_size, offset):
    cw, ch = content_size
    ow, oh = original_size
    ox, oy = offset
    return BoundingBox((box.center_x * cw + ox) / ow, (box.center_y * ch + oy) / oh,
                       box.width * cw / ow, box.height * ch / oh, box.rotation_z)
