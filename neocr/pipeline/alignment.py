"""Split a block's recognized text back onto the lines the block was merged from.

Characters are placed by their boxes when the recognizer (or an aligner such
as manga-ocr-charspot) supplies them: each character costs its distance to a
line's polygon, and a monotonic assignment keeps every line's text contiguous
and in reading order, so a stray box cannot scramble the transcription.
Without boxes, characters are shared out in proportion to line length over
line thickness, which counts the square CJK glyph cells a line can hold.
"""

import math
from difflib import SequenceMatcher

import numpy as np


def reading_order(rects, vertical):
    """Line indices in reading order: right-to-left columns, or top-to-bottom rows."""
    if vertical:
        return sorted(range(len(rects)), key=lambda i: (-(rects[i][0] + rects[i][2]) / 2, rects[i][1]))
    return sorted(range(len(rects)), key=lambda i: ((rects[i][1] + rects[i][3]) / 2, rects[i][0]))


def capacity(rect, vertical):
    """Approximate glyph cells along a line: its length over its thickness."""
    width, height = rect[2] - rect[0], rect[3] - rect[1]
    length, thickness = (height, width) if vertical else (width, height)
    return max(length / max(thickness, 1e-6), 0.5)


def proportional_counts(total, weights):
    """Largest-remainder apportionment of `total` characters."""
    weights = np.asarray(weights, dtype=float)
    if total == 0 or not len(weights):
        return [0] * len(weights)
    share = weights / weights.sum() * total
    counts = np.floor(share).astype(int)
    for i in np.argsort(-(share - counts), kind='stable')[:total - counts.sum()]:
        counts[i] += 1
    return counts.tolist()


def polygon_distance(point, polygon):
    """0 inside a convex polygon, else the distance to its nearest edge."""
    x, y = point
    pts = np.asarray(polygon, dtype=float)
    edges = np.roll(pts, -1, axis=0) - pts
    cross = edges[:, 0] * (y - pts[:, 1]) - edges[:, 1] * (x - pts[:, 0])
    if (cross >= 0).all() or (cross <= 0).all():
        return 0.0
    best = math.inf
    for (x1, y1), (dx, dy) in zip(pts, edges):
        t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / max(dx * dx + dy * dy, 1e-12)))
        best = min(best, math.hypot(x - x1 - t * dx, y - y1 - t * dy))
    return best


def monotonic_assignment(cost):
    """Non-decreasing line index per character minimizing the summed cost (rows: characters)."""
    cost = np.asarray(cost, dtype=float)
    n, k = cost.shape
    if not n:
        return []
    total = cost[0].copy()
    back = np.zeros((n, k), dtype=int)
    for i in range(1, n):
        best = np.minimum.accumulate(total)
        arg = np.zeros(k, dtype=int)
        for j in range(1, k):
            arg[j] = arg[j - 1] if total[arg[j - 1]] <= total[j] else j
        back[i] = arg
        total = cost[i] + best
    lines = [int(np.argmin(total))]
    for i in range(n - 1, 0, -1):
        lines.append(int(back[i][lines[-1]]))
    return lines[::-1]


def character_lines(points, polygons, thicknesses, order):
    """Assign characters (block-pixel centres, None when unknown) to lines given in reading order."""
    cost = np.zeros((len(points), len(order)))
    for i, point in enumerate(points):
        if point is None:
            continue  # No preference: the ordering constraint places it between its neighbours.
        for j, line in enumerate(order):
            cost[i, j] = polygon_distance(point, polygons[line]) / max(thicknesses[line], 1e-6)
    return [order[j] for j in monotonic_assignment(cost)]


def reading_lines(symbols, vertical):
    """Split symbols already in reading order into columns (or rows) -> lists of symbols.

    A new line starts where the order turns back along the writing direction or steps
    sideways by most of a glyph. Neighbours are compared, so slanted and curved lines hold."""
    if not symbols:
        return []
    size = max(float(np.median([max(s.bounding_box.width, s.bounding_box.height) for s in symbols])), 1e-6)
    lines = [[symbols[0]]]
    for previous, symbol in zip(symbols, symbols[1:]):
        dx = (symbol.bounding_box.center_x - previous.bounding_box.center_x) / size
        dy = (symbol.bounding_box.center_y - previous.bounding_box.center_y) / size
        forward, sideways = (dy, dx) if vertical else (dx, dy)
        if forward < -0.5 or abs(sideways) > 0.8:
            lines.append([])
        lines[-1].append(symbol)
    return lines


def transfer_boxes(text, reference_text, reference_points):
    """Box centres for `text` from another reading of the same block (an aligner's), by
    character alignment; characters the aligner did not read get None."""
    points = [None] * len(text)
    matcher = SequenceMatcher(None, text, reference_text, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ('equal', 'replace'):
            for offset in range(i2 - i1):
                source = j1 + min(j2 - j1 - 1, offset * (j2 - j1) // max(i2 - i1, 1))
                points[i1 + offset] = reference_points[source]
    return points
