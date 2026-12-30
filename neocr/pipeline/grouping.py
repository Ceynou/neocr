"""Geometric line-to-block grouping, ported from Chimahon's hybrid merger.

Chimahon PR #41 (OwOCRMerger.kt, GPL-3.0) clusters lines breadth-first: a
line joins a block when one pair (block member, line) passes the pairwise test
below. Thresholds are relative to the lines' own thickness and character size,
so they hold at any page resolution. Detector lines have no writing direction
of their own; a line's orientation comes from the detector when known, else
from its shape.
"""

import math
from collections import deque

import numpy as np

from .geometry import upright_quad


def line_rotation(polygon):
    """Angle of a quadrilateral's first edge in radians; 0 for other shapes."""
    if not polygon or len(polygon) != 4:
        return 0.0
    (x1, y1), (x2, y2) = polygon[0], polygon[1]
    return math.atan2(y2 - y1, x2 - x1)


def is_vertical(rect, hint=None):
    if hint is not None:
        return bool(hint)
    return bool(rect[3] - rect[1] >= rect[2] - rect[0])  # Square single glyphs: manga default is vertical.


def _gap(a1, a2, b1, b2):
    return max(0.0, max(a1, b1) - min(a2, b2))


def should_group(a, b, vertical):
    """Chimahon's pairwise paragraph test on (rect, vertical, rotation) lines in pixels."""
    (ax1, ay1, ax2, ay2), a_vertical, a_rotation = a
    (bx1, by1, bx2, by2), b_vertical, b_rotation = b
    w1, h1, w2, h2 = ax2 - ax1, ay2 - ay1, bx2 - bx1, by2 - by1
    character = max(w1 if a_vertical else h1, w2 if b_vertical else h2)
    t1, t2 = min(w1, h1), min(w2, h2)
    thickness_ratio = max(t1, t2) / min(t1, t2) if t1 > 0 and t2 > 0 else 1.0
    turn = abs(a_rotation - b_rotation) % math.pi
    turn = min(turn, math.pi - turn)
    if min(turn, abs(math.pi / 2 - turn)) >= 0.1:
        return False
    area1, area2 = w1 * h1, w2 * h2
    punctuation = (min(area1, area2) / max(area1, area2) if max(area1, area2) > 0 else 1.0) < 0.10
    if punctuation:
        max_gap, min_density = 1.0, 0.40
    elif thickness_ratio > 1.8:
        max_gap, min_density = 0.50, 0.55
    else:
        max_gap, min_density = 0.75, 0.50
    ruby_gap = 1.25 if thickness_ratio < 1.35 and not punctuation else 0.0
    merged = max(0.0, max(ax2, bx2) - min(ax1, bx1)) * max(0.0, max(ay2, by2) - min(ay1, by1))
    if merged > 0 and (area1 + area2) / merged < min_density:
        return False
    if vertical:
        gap = _gap(ax1, ax2, bx1, bx2)
        width = (w1 + w2) / 2
        top_shift, bottom_shift = abs(ay1 - by1), abs(ay2 - by2)
        shared = max(0.0, min(ay2, by2) - max(ay1, by1))
        overlapping = shared > min(h1, h2) * 0.5
        if top_shift > character * 2 and bottom_shift > character * 2:
            return False  # Staggered columns are probably separate balloons.
        return overlapping and (gap < width * max_gap
                                or ruby_gap > 0 and gap < width * ruby_gap and top_shift < character * 0.3
                                or thickness_ratio < 2.5 and gap < width and top_shift < character * 0.5)
    if _gap(ay1, ay2, by1, by2) >= max(h1, h2) * 1.5:
        return False
    if abs(bx2 - ax2) < 1.5 * character:
        return True
    shared = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    return min(w1, w2) > 0 and shared / min(w1, w2) > 0.9  # Centered or nested lines.


def line_frame(polygon):
    """(corners, center, unit axis, length, thickness) of a quadrilateral text line."""
    corners = upright_quad(polygon).astype(float)
    top, side = corners[1] - corners[0], corners[3] - corners[0]
    width, height = float(np.linalg.norm(top)), float(np.linalg.norm(side))
    if height > width:
        return corners, corners.mean(axis=0), side / max(height, 1e-9), height, width
    return corners, corners.mean(axis=0), top / max(width, 1e-9), width, height


def are_fragments(a, b, max_gap):
    """Whether two line quadrilaterals are pieces of one line."""
    return frames_join(line_frame(a), line_frame(b), max_gap)


def frames_join(first, second, max_gap):
    """Whether two lines, given as `line_frame`s, are pieces of one line, split at a long dash or a space.

    Measured on the axis of the more elongated piece: the other must run the same way
    (unless it is a single square glyph), sit centred on that axis within a tenth of the
    thickness, be of similar thickness, and lie at most `max_gap` thicknesses away.
    Neighbouring columns, ruby beside their parent and separate balloons stacked in one
    column are offset across the axis (a fifth of the thickness or more on the local pages).
    """
    if first[3] / max(first[4], 1e-9) < second[3] / max(second[4], 1e-9):
        first, second = second, first
    _, center, axis, length, thickness = first
    corners, other_center, other_axis, other_length, other_thickness = second
    if other_length > 1.3 * other_thickness and abs(float(axis @ other_axis)) < math.cos(math.radians(12)):
        return False
    normal = np.array([-axis[1], axis[0]])
    along, across = (corners - center) @ axis, (corners - center) @ normal
    other_width = across.max() - across.min()
    widest = max(thickness, other_width)
    if widest > 1.35 * min(thickness, other_width) or abs(float((other_center - center) @ normal)) > 0.1 * widest:
        return False
    return max(along.min() - length / 2, -length / 2 - along.max()) <= max_gap * widest


# Limits of `same_block`, chosen on training volumes of Manga109-s (docs/evaluation.md).
BLOCK_ANGLE, BLOCK_SIZE_RATIO, BLOCK_SHIFT = 15, 2.2, 1.6


def same_block(first, second, max_gap):
    """Whether two lines, given as `line_frame`s that hug the glyphs, belong to one block of text.

    Lines of one balloon run the same way, are of similar size, lie side by side within `max_gap`
    thicknesses of the thinner one and start, end or are centred together. Ruby only has to hug its
    line, and two pieces of one line only have to be close.
    """
    if first[3] / max(first[4], 1e-9) < second[3] / max(second[4], 1e-9):
        first, second = second, first
    _, center, axis, length, thickness = first
    corners, _, other_axis, other_length, other_thickness = second
    if other_length > 1.4 * other_thickness and abs(float(axis @ other_axis)) < math.cos(math.radians(BLOCK_ANGLE)):
        return False
    along, across = (corners - center) @ axis, (corners - center) @ np.array([-axis[1], axis[0]])
    start, end, half = along.min(), along.max(), length / 2
    other_width, offset = across.max() - across.min(), abs(across.max() + across.min()) / 2
    thin, thick = sorted((max(thickness, 1e-9), max(other_width, 1e-9)))
    shared = min(half, end) - max(-half, start)
    if offset < 0.4 * thin:
        return -shared < 0.6 * thin
    gap = offset - (thickness + other_width) / 2
    if gap < 0 < shared and thick <= BLOCK_SIZE_RATIO * thin:
        return True  # Slanted or curved text: the boxes of neighbouring lines overlap.
    if shared < 0.5 * min(length, end - start):
        return False
    if thin <= 0.75 * thick and gap < 0.3 * thick:
        return True
    shift = min(abs(start + half), abs(end - half), abs(start + end) / 2)
    return thick <= BLOCK_SIZE_RATIO * thin and gap <= max_gap * thin and shift <= BLOCK_SHIFT * thick


def split_block(polygons, max_gap):
    """Cluster the lines of one text region into the blocks it really holds; returns a block index per line."""
    frames = [line_frame(polygon) for polygon in polygons]
    block = list(range(len(frames)))
    for i in range(len(frames)):
        for j in range(i):
            if block[i] != block[j] and same_block(frames[i], frames[j], max_gap):
                old, new = max(block[i], block[j]), min(block[i], block[j])
                block = [new if b == old else b for b in block]
    return block


def group_lines(rects, vertical_hints=None, polygons=None):
    """Cluster pixel rectangles into blocks; returns one block index per line.

    A pair is tested in the orientation of its larger line, as in Chimahon.
    """
    count = len(rects)
    hints = vertical_hints or [None] * count
    lines = [(tuple(map(float, rect)), is_vertical(rect, hint), line_rotation(polygon))
             for rect, hint, polygon in zip(rects, hints, polygons or [None] * count)]
    areas = np.array([(r[2] - r[0]) * (r[3] - r[1]) for r, _, _ in lines], dtype=float)
    block = [-1] * count
    blocks = 0
    for start in range(count):
        if block[start] >= 0:
            continue
        block[start] = blocks
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for other in range(count):
                if block[other] >= 0:
                    continue
                vertical = lines[current][1] if areas[current] > areas[other] else lines[other][1]
                if should_group(lines[current], lines[other], vertical):
                    block[other] = blocks
                    queue.append(other)
        blocks += 1
    return block
