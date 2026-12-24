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


def union_mask(parts):
    """Union of (mask, origin) pairs on their joint extent -> (mask, origin); (None, None) if any is missing."""
    if not parts or any(mask is None for mask, _ in parts):
        return None, None
    if len({mask.shape for mask, _ in parts}) == 1 and all(origin is None for _, origin in parts):
        return np.maximum.reduce([np.asarray(mask) for mask, _ in parts]), None
    placed = [(np.asarray(mask), origin or (0, 0)) for mask, origin in parts]
    x1, y1 = min(o[0] for _, o in placed), min(o[1] for _, o in placed)
    x2, y2 = max(o[0] + m.shape[1] for m, o in placed), max(o[1] + m.shape[0] for m, o in placed)
    union = np.zeros((y2 - y1, x2 - x1), dtype=np.result_type(*[m for m, _ in placed]))
    for mask, (x, y) in placed:
        window = union[y - y1:y - y1 + mask.shape[0], x - x1:x - x1 + mask.shape[1]]
        np.maximum(window, mask, out=window)
    return union, (x1, y1)


def containment(inner, outer):
    """Fraction of `inner`'s area that lies inside `outer`."""
    inner_area = area(inner)
    return area(intersection(inner, outer)) / inner_area if inner_area > 0 else 0.0


def nms(rects, scores, threshold):
    """Greedy IoU suppression in score order; returns the kept indices."""
    order = sorted(range(len(rects)), key=lambda i: -scores[i])
    keep, suppressed = [], set()
    for i in order:
        if i in suppressed:
            continue
        keep.append(i)
        suppressed.update(j for j in order if j != i and j not in suppressed and overlap(rects[i], rects[j]) > threshold)
    return keep


def suppress_contained(rects, scores, threshold):
    """Drop rectangles mostly inside a higher-scored kept rectangle (IoU never fires for them)."""
    keep = []
    for i in sorted(range(len(rects)), key=lambda i: -scores[i]):
        if not any(containment(rects[i], rects[k]) >= threshold for k in keep):
            keep.append(i)
    return keep


def merge_contained(rects, threshold):
    """Cluster rectangles into the containers that hold them, largest area first.

    Detectors often score the inner fragment of a block higher than the block,
    so this is independent of score order. Returns (union rectangle, member
    indices) per cluster; the union grows as fragments are absorbed.
    """
    clusters = []
    for i in sorted(range(len(rects)), key=lambda i: -area(rects[i])):
        for cluster in clusters:
            union = cluster[0]
            if containment(rects[i], union) >= threshold:
                cluster[0] = (min(union[0], rects[i][0]), min(union[1], rects[i][1]),
                              max(union[2], rects[i][2]), max(union[3], rects[i][3]))
                cluster[1].append(i)
                break
        else:
            clusters.append([tuple(rects[i]), [i]])
    return [(union, members) for union, members in clusters]


def upright_quad(points):
    """Clockwise corners starting where the first edge points closest to +x.

    Rectifying from this corner keeps text upright for tilts under 45 degrees:
    a slanted vertical line stays a tall crop. Ordering by coordinates instead
    turns a vertical line tilted past atan(width/length) into a wide crop
    rotated clockwise, which line readers then read backwards.
    """
    pts = np.asarray(points, dtype=np.float32)
    x, y = pts[:, 0], pts[:, 1]
    if np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y) < 0:  # counterclockwise in image coordinates
        pts = pts[::-1]
    edges = np.roll(pts, -1, axis=0) - pts
    return np.roll(pts, -int(np.argmin(np.abs(np.arctan2(edges[:, 1], edges[:, 0])))), axis=0)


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
