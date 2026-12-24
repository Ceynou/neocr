"""Image and geometry helpers shared by engines and pipelines."""

import io
from math import atan2, cos, inf, radians, sin, sqrt
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from .data_types import BoundingBox

try:
    import fpng_py_fix
    optimized_png_encode = True
except ImportError:
    optimized_png_encode = False


try:
    import pillow_jxl  # noqa: F401  Registers JPEG XL with Pillow
except ImportError:
    pass


def input_to_pil_image(img) -> Tuple[Optional[Image.Image], bool]:
    """
    Coerce an input (PIL.Image, bytes, or path) to a PIL image.

    Returns (pil_image, is_path); (None, False) when the input cannot be read.
    """
    is_path = False
    if isinstance(img, Image.Image):
        pil_image = img
    elif isinstance(img, (bytes, bytearray)):
        try:
            pil_image = Image.open(io.BytesIO(img))
        except (Image.UnidentifiedImageError, OSError):
            return None, False
    elif isinstance(img, Path):
        is_path = True
        try:
            pil_image = Image.open(img)
            pil_image.load()
        except (Image.UnidentifiedImageError, OSError):
            return None, False
    elif isinstance(img, str):
        is_path = True
        try:
            pil_image = Image.open(img)
            pil_image.load()
        except (Image.UnidentifiedImageError, OSError):
            return None, False
    else:
        raise ValueError(f'img must be a path, PIL.Image or bytes object, instead got: {img}')
    return pil_image, is_path


def pil_image_to_bytes(img: Image.Image, img_format='png', png_compression=6, jpeg_quality=80, optimize=False) -> bytes:
    """Serialize a PIL image to in-memory bytes."""
    to_buf = False

    if img_format == 'png' and optimized_png_encode:
        if img.mode == 'RGBA':
            data = np.asarray(img)
        else:
            data = np.asarray(img.convert('RGBA'))
        return fpng_py_fix.encode_rgba(data)

    if img_format == 'jpeg' and img.mode == 'RGBA':
        img = img.convert('RGB')
        to_buf = True
    elif img.mode == 'P':
        img = img.convert('RGBA')
        to_buf = img_format == 'jpeg'
    elif img_format == 'jpeg' and img.mode != 'RGB':
        img = img.convert('RGB')
        to_buf = True

    if to_buf:
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=jpeg_quality, subsampling=0)
        return buf.getvalue()

    args = {'format': img_format, 'optimize': optimize}
    if img_format == 'png':
        args['compress_level'] = png_compression
    if img_format == 'jpeg':
        args['quality'] = jpeg_quality
        args['subsampling'] = 0
    buf = io.BytesIO()
    img.save(buf, **args)
    return buf.getvalue()


def pil_image_to_numpy_array(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to an RGBA numpy array."""
    return np.array(img.convert('RGBA'))


def limit_image_size(img: Image.Image, max_size: int) -> Tuple[Union[bool, bytes], str, Tuple[Optional[int], Optional[int]]]:
    """
    Serialize an image to bytes under `max_size`, downscaling/re-encoding
    as needed. Intended for remote APIs with payload limits.
    """
    img_format = 'png'
    buffer = pil_image_to_bytes(img, img_format)
    if len(buffer) >= max_size:
        img_format = 'jpeg'
        if any(side > 2000 for side in img.size):
            ratio = 0.60
        else:
            ratio = 0.75
        img = img.resize((max(1, int(img.size[0] * ratio)), max(1, int(img.size[1] * ratio))), Image.Resampling.LANCZOS)
        buffer = pil_image_to_bytes(img, img_format, jpeg_quality=80)
        tries = 0
        while len(buffer) >= max_size and tries < 2:
            img = img.resize((max(1, int(img.size[0] * ratio)), max(1, int(img.size[1] * ratio))), Image.Resampling.LANCZOS)
            quality = 60 - tries * 5
            buffer = pil_image_to_bytes(img, img_format, jpeg_quality=quality, optimize=True)
            tries += 1
    if len(buffer) < max_size:
        return buffer, img_format, (img.size[0], img.size[1])
    return False, '', (None, None)


def quad_to_bounding_box(x1, y1, x2, y2, x3, y3, x4, y4, img_width=None, img_height=None) -> BoundingBox:
    """
    Convert a 4-point polygon to a rotated BoundingBox.

    Coordinates are in pixels; pass image dimensions to normalize the result.
    """
    if img_width and img_height:
        x1, x2, x3, x4 = x1 / img_width, x2 / img_width, x3 / img_width, x4 / img_width
        y1, y2, y3, y4 = y1 / img_height, y2 / img_height, y3 / img_height, y4 / img_height
    cx = float((x1 + x2 + x3 + x4) / 4)
    cy = float((y1 + y2 + y3 + y4) / 4)
    width1 = sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    width2 = sqrt((x3 - x4) ** 2 + (y3 - y4) ** 2)
    height1 = sqrt((x4 - x1) ** 2 + (y4 - y1) ** 2)
    height2 = sqrt((x3 - x2) ** 2 + (y3 - y2) ** 2)
    rotation_z = atan2(y2 - y1, x2 - x1)
    # y axis is inverted for images, invert the angle
    rotation_z = -rotation_z
    return BoundingBox(
        center_x=cx,
        center_y=cy,
        width=float((width1 + width2) / 2),
        height=float((height1 + height2) / 2),
        rotation_z=float(rotation_z)
    )


def rectangle_to_bounding_box(x1, y1, x2, y2, img_width=None, img_height=None) -> BoundingBox:
    """
    Convert an axis-aligned rectangle to a BoundingBox.

    Coordinates are in pixels; pass image dimensions to normalize the result.
    """
    if img_width and img_height:
        x1, x2 = x1 / img_width, x2 / img_width
        y1, y2 = y1 / img_height, y2 / img_height
    width = float(abs(x2 - x1))
    height = float(abs(y2 - y1))
    center_x = float(min(x1, x2) + width / 2)
    center_y = float(min(y1, y2) + height / 2)
    return BoundingBox(center_x=center_x, center_y=center_y, width=width, height=height)


def merge_bounding_boxes(ocr_element_list, rotated=False) -> BoundingBox:
    """
    Merge the bounding boxes of a list of elements exposing `.bounding_box`
    (normalized coordinates). When `rotated` is True, computes the
    minimum-area rotated rectangle via convex hull + rotating calipers;
    otherwise returns the axis-aligned envelope.
    """
    def _get_all_corners(ocr_element_list):
        corners = []
        for element in ocr_element_list:
            bbox = element.bounding_box
            angle = bbox.rotation_z or 0.0
            hw, hh = bbox.width / 2.0, bbox.height / 2.0
            cx, cy = bbox.center_x, bbox.center_y

            # Local corner offsets
            local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])

            if abs(angle) < 1e-12:
                corners.append(local + [cx, cy])
            else:
                # Rotation matrix
                cos_a, sin_a = np.cos(angle), np.sin(angle)
                rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
                corners.append(local @ rot.T + [cx, cy])

        return np.vstack(corners) if corners else np.empty((0, 2))

    def _convex_hull(points):
        if len(points) <= 3:
            return points

        pts = np.unique(points, axis=0)
        pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

        if len(pts) <= 1:
            return pts

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower, upper = [], []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        for p in pts[::-1]:
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)

        return np.array(lower[:-1] + upper[:-1])

    all_corners = _get_all_corners(ocr_element_list)
    if not len(all_corners):
        return BoundingBox(.5, .5, 0, 0)

    # Axis-aligned case
    if not rotated:
        min_pt, max_pt = all_corners.min(axis=0), all_corners.max(axis=0)
        center = (min_pt + max_pt) / 2
        size = max_pt - min_pt
        return BoundingBox(
            center_x=float(center[0]),
            center_y=float(center[1]),
            width=float(size[0]),
            height=float(size[1])
        )

    hull = _convex_hull(all_corners)
    m = len(hull)

    # Trivial cases
    if m == 1:
        return BoundingBox(
            center_x=float(hull[0, 0]),
            center_y=float(hull[0, 1]),
            width=0.0,
            height=0.0,
            rotation_z=0.0
        )

    if m == 2:
        diff = hull[1] - hull[0]
        length = np.linalg.norm(diff)
        center = hull.mean(axis=0)
        return BoundingBox(
            center_x=float(center[0]),
            center_y=float(center[1]),
            width=float(length),
            height=0.0,
            rotation_z=float(np.arctan2(diff[1], diff[0]))
        )

    # Test each edge orientation
    edges = np.roll(hull, -1, axis=0) - hull
    edge_lengths = np.linalg.norm(edges, axis=1)
    valid = edge_lengths > 1e-12

    if not valid.any():
        # Fallback to axis-aligned
        min_pt, max_pt = all_corners.min(axis=0), all_corners.max(axis=0)
        center = (min_pt + max_pt) / 2
        size = max_pt - min_pt
        return BoundingBox(
            center_x=float(center[0]),
            center_y=float(center[1]),
            width=float(size[0]),
            height=float(size[1])
        )

    angles = np.arctan2(edges[valid, 1], edges[valid, 0])
    best_area, best_idx = np.inf, -1

    for idx, angle in enumerate(angles):
        # Rotation matrix (rotate by -angle)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = np.array([[cos_a, sin_a], [-sin_a, cos_a]])
        rotated = hull @ rot.T

        min_pt, max_pt = rotated.min(axis=0), rotated.max(axis=0)
        area = np.prod(max_pt - min_pt)

        if area < best_area:
            best_area, best_idx = area, idx
            best_bounds = (min_pt, max_pt, angle)

    min_pt, max_pt, angle = best_bounds
    width, height = max_pt - min_pt
    center_rot = (min_pt + max_pt) / 2

    # Rotate center back to global coordinates
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rot_back = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    center = rot_back @ center_rot

    # Normalize angle to [-π, π]
    angle = np.mod(angle + np.pi, 2 * np.pi) - np.pi

    return BoundingBox(
        center_x=float(center[0]),
        center_y=float(center[1]),
        width=float(width),
        height=float(height),
        rotation_z=float(angle)
    )


def crop_polygon(img: Image.Image, polygon: List[List[float]], padding: float = 0.0) -> Image.Image:
    """
    Crop a polygon region from an image (axis-aligned bounding box crop).

    `polygon` is a list of [x, y] points in pixel coordinates. `padding` is
    a fraction of the crop's short side to add around the region.
    """
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    if padding > 0:
        pad = min(x2 - x1, y2 - y1) * padding
        x1 -= pad
        y1 -= pad
        x2 += pad
        y2 += pad
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(img.size[0], int(x2))
    y2 = min(img.size[1], int(y2))
    if x2 <= x1 or y2 <= y1:
        return Image.new('RGB', (1, 1))
    return img.crop((x1, y1, x2, y2))


def crop_bounding_box(img: Image.Image, box: BoundingBox, padding: float = 0.0) -> Image.Image:
    """Crop a normalized BoundingBox from an image (ignores rotation)."""
    x1 = box.left * img.size[0]
    x2 = box.right * img.size[0]
    y1 = box.top * img.size[1]
    y2 = box.bottom * img.size[1]
    if padding > 0:
        pad = min(x2 - x1, y2 - y1) * padding
        x1 -= pad
        y1 -= pad
        x2 += pad
        y2 += pad
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(img.size[0], int(x2))
    y2 = min(img.size[1], int(y2))
    if x2 <= x1 or y2 <= y1:
        return Image.new('RGB', (1, 1))
    return img.crop((x1, y1, x2, y2))


def contact_pad_boxes(boxes: List[List[float]], img_width: int, img_height: int, ratio: float = 0.3,
                      limit: float = 0) -> List[List[float]]:
    """
    Dilate axis-aligned pixel boxes with 'contact' padding: each side grows
    by up to `ratio` * (short side of the box), at most `limit` pixels (0 = no
    limit), but stops halfway to the nearest predicted neighbour (and at the
    image border). Isolated boxes get the full dilation; packed boxes share
    the gap.

    `boxes` is a list of [x1, y1, x2, y2]; the padded list is returned.
    """
    padded = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        short_side = min(x2 - x1, y2 - y1)
        cap = min(short_side * ratio, limit or inf)

        left = right = top = bottom = cap
        for j, b in enumerate(boxes):
            if j == i:
                continue
            # overlap in y for left/right dilation
            y_overlap = min(y2, b[3]) - max(y1, b[1])
            if y_overlap > 0:
                if b[2] <= x1 and (x1 - b[2]) / 2 < left:
                    left = (x1 - b[2]) / 2
                if b[0] >= x2 and (b[0] - x2) / 2 < right:
                    right = (b[0] - x2) / 2
            # overlap in x for top/bottom dilation
            x_overlap = min(x2, b[2]) - max(x1, b[0])
            if x_overlap > 0:
                if b[3] <= y1 and (y1 - b[3]) / 2 < top:
                    top = (y1 - b[3]) / 2
                if b[1] >= y2 and (b[1] - y2) / 2 < bottom:
                    bottom = (b[1] - y2) / 2

        px1 = max(0.0, x1 - max(0.0, left))
        py1 = max(0.0, y1 - max(0.0, top))
        px2 = min(float(img_width), x2 + max(0.0, right))
        py2 = min(float(img_height), y2 + max(0.0, bottom))
        padded.append([px1, py1, px2, py2])
    return padded
