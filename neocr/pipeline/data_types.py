"""
Universal data containers shared by every neocr engine and pipeline.

Two layers of results:

* `OcrDetectionResult` — what a *detector* produces: rich, all-optional
  metadata per detection (bounding boxes, polygons, masks, class labels,
  confidences, grouping hints, reading order).
* `OcrTextResult` — what a *recognizer* produces per crop: text with
  optional word/symbol breakdown and confidences.

`OcrResult` is the final assembled document tree (paragraphs -> lines ->
words -> symbols) that the rest of the application consumes.
"""

import base64
import zlib
from dataclasses import dataclass, field
from math import isfinite
from typing import List, Optional

import numpy as np


@dataclass
class BoundingBox:
    """
    Final result coordinates are normalized to the source image.
    Recognizer symbol/word boxes use crop pixels until the pipeline maps them.
    """
    center_x: float
    center_y: float
    width: float
    height: float
    rotation_z: Optional[float] = None  # Optional rotation in radians

    def __post_init__(self):
        for key in ('center_x', 'center_y', 'width', 'height', 'rotation_z'):
            value = getattr(self, key)
            if value is not None:
                value = float(value)
                if not isfinite(value):
                    raise ValueError(f'BoundingBox.{key} must be finite')
                setattr(self, key, value)

    @property
    def left(self) -> float:
        return self.center_x - self.width / 2

    @property
    def right(self) -> float:
        return self.center_x + self.width / 2

    @property
    def top(self) -> float:
        return self.center_y - self.height / 2

    @property
    def bottom(self) -> float:
        return self.center_y + self.height / 2


@dataclass
class Symbol:
    """Represents a single recognized symbol and its properties."""
    text: str
    bounding_box: BoundingBox
    separator: Optional[str] = None  # The character(s) that follow the symbol, e.g., a space
    confidence: Optional[float] = None


@dataclass
class Word:
    """Represents a single recognized word and its properties."""
    text: str
    bounding_box: BoundingBox
    separator: Optional[str] = None  # The character(s) that follow the word, e.g., a space
    symbols: Optional[List[Symbol]] = None  # Optional: if the engine supports symbol-level recognition, list of detected symbols
    confidence: Optional[float] = None


@dataclass
class Line:
    """Represents a single line of text, composed of words."""
    bounding_box: BoundingBox
    words: List[Word] = field(default_factory=list)
    text: Optional[str] = None  # Optional: The entire text line, as reported by the OCR engine
    writing_direction: Optional[str] = None  # Optional: e.g., "LEFT_TO_RIGHT"
    raw_text: Optional[str] = None
    confidence: Optional[float] = None
    polygon: Optional[List[List[float]]] = None
    granularity: str = 'line'
    region_ids: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class Paragraph:
    """Represents a block of text, composed of lines."""
    bounding_box: BoundingBox
    lines: List[Line] = field(default_factory=list)
    writing_direction: Optional[str] = None  # Optional: e.g., "LEFT_TO_RIGHT"
    detection_metadata: Optional[dict] = None  # Region-detector metadata in cascades (class, confidence, mask ref)
    region_ids: List[str] = field(default_factory=list)


@dataclass
class ImageProperties:
    """Stores the original dimensions of the processed image."""
    width: int
    height: int
    x: Optional[int] = None  # Optional: X position of the scanned area relative to the screen(s)
    y: Optional[int] = None  # Optional: Y position of the scanned area relative to the window
    window_handle: Optional[int] = None  # Optional: handle of the scanned window
    window_x: Optional[int] = None  # Optional: X position of the scanned area relative to the window
    window_y: Optional[int] = None  # Optional: Y position of the scanned area relative to the window
    source_width: Optional[int] = None  # Native pixel dimensions when window DPI scales width/height
    source_height: Optional[int] = None


@dataclass
class EngineCapabilities:
    """Represents the features natively supported by the OCR engine."""
    symbols: bool = False
    symbol_bounding_boxes: bool = False
    words: bool = False
    word_bounding_boxes: bool = False
    lines: bool = False
    line_bounding_boxes: bool = False
    paragraphs: bool = False
    paragraph_bounding_boxes: bool = False
    masks: bool = False  # Instance segmentation masks per detection
    classes: bool = False  # Class labels per detection (e.g. text / sfx / bubble)
    detection_confidence: bool = False  # Confidence scores per detection
    recognition_confidence: bool = False  # Confidence scores per recognized text
    regions: bool = False
    region_bounding_boxes: bool = False
    polygons: bool = False
    reading_order: bool = False
    orientation: bool = False
    class_labels: List[str] = field(default_factory=list)
    inferred: List[str] = field(default_factory=list)

    def readable(self) -> str:
        entries = []
        if self.symbols:
            entries.append('symbols')
        if self.symbol_bounding_boxes:
            entries.append('symbol boxes')
        if self.words:
            entries.append('words')
        if self.word_bounding_boxes:
            entries.append('word boxes')
        if self.lines:
            entries.append('lines')
        if self.line_bounding_boxes:
            entries.append('line boxes')
        if self.paragraphs:
            entries.append('paragraphs')
        if self.paragraph_bounding_boxes:
            entries.append('paragraph boxes')
        if self.masks:
            entries.append('masks')
        if self.classes:
            entries.append('classes')
        if self.detection_confidence:
            entries.append('detection confidence')
        if self.recognition_confidence:
            entries.append('recognition confidence')
        for name in ('regions', 'region_bounding_boxes', 'polygons', 'reading_order', 'orientation'):
            if getattr(self, name):
                entries.append(name.replace('_', ' '))
        if self.class_labels:
            entries.append('labels: ' + ', '.join(self.class_labels))
        if self.inferred:
            entries.append('inferred: ' + ', '.join(self.inferred))
        return ', '.join(entries) if entries else 'none'


@dataclass
class LayoutRegion:
    """Original-image geometry, independent of whether a region is OCRed."""
    id: str
    bounding_box: BoundingBox
    source: str
    kind: str = 'region'
    class_label: Optional[str] = None
    class_index: Optional[int] = None
    confidence: Optional[float] = None
    polygon: Optional[List[List[float]]] = None
    mask: Optional[dict] = None
    parent_ids: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def encode_mask(mask, origin=(0, 0)) -> dict:
    """Lossless, compact mask transport; no thresholding of soft masks."""
    array = np.ascontiguousarray(mask)
    if array.dtype.kind not in 'buif' or array.ndim != 2:
        raise ValueError('A mask must be a two-dimensional numeric array')
    return {
        'encoding': 'zlib+base64', 'dtype': array.dtype.str,
        'shape': list(array.shape), 'origin': list(origin),
        'data': base64.b64encode(zlib.compress(array.tobytes())).decode('ascii'),
    }


@dataclass
class OcrResult:
    """The root object for a complete OCR analysis of an image."""
    image_properties: ImageProperties
    engine_capabilities: EngineCapabilities
    paragraphs: List[Paragraph] = field(default_factory=list)
    whole_image_texts: Optional[List[str]] = None  # Recognizer-only pipelines (no coordinates) fill this instead
    layout_regions: List[LayoutRegion] = field(default_factory=list)
    diagnostics: List[dict] = field(default_factory=list)


@dataclass
class DetectionData:
    """
    A single detection produced by a detector engine.

    All fields except `bounding_box` are optional: engines fill in as much
    metadata as their model natively provides (rich duck-typing contract).
    """
    bounding_box: BoundingBox
    polygon: Optional[List[List[float]]] = None  # Pixel coordinates of the detection polygon, if available
    mask: Optional[np.ndarray] = None  # Binary/instance segmentation mask, if available
    mask_origin: Optional[tuple] = None  # Image pixel of a cropped mask's upper-left corner; None: the mask covers the image
    class_label: Optional[str] = None  # Class of the detection, e.g. "text", "sfx", "bubble"
    class_index: Optional[int] = None  # Numeric class index, if the detector exposes classes
    confidence: Optional[float] = None  # Detection confidence, if available
    group_id: Optional[int] = None  # Paragraph/block grouping hint: detections sharing a group id belong together
    line_id: Optional[int] = None  # Line grouping hint: detections with equal (group_id, line_id) form one text line
    is_vertical: Optional[bool] = None  # Whether the detected text region is vertical
    reading_order: Optional[int] = None  # Suggested position in reading order, if the detector knows it
    crop: Optional[np.ndarray] = None  # Cropped region (filled by the pipeline, or pre-rectified by the detector)
    metadata: Optional[dict] = None  # Engine-specific extras (e.g. predicted character counts)
    crop_transform: Optional[np.ndarray] = None  # crop pixels -> input-image pixels (3x3 homography)


@dataclass
class OcrDetectionResult:
    """The result of a detector engine pass over an image."""
    image_properties: ImageProperties
    detections: List[DetectionData] = field(default_factory=list)
    capabilities: Optional[EngineCapabilities] = None
    mask: Optional[np.ndarray] = None  # Page-level semantic mask, not one copy per line


@dataclass
class RecognitionData:
    """
    Recognition output for a single crop.

    `text` is always filled; words/symbols/confidences are filled by
    recognizers that natively support them (rich duck-typing contract).
    """
    text: str
    confidence: Optional[float] = None
    words: Optional[List[Word]] = None
    symbols: Optional[List[Symbol]] = None
    is_vertical: Optional[bool] = None
    metadata: Optional[dict] = None


@dataclass
class OcrTextResult:
    """The result of a recognizer engine pass over a list of crops."""
    results: List[RecognitionData] = field(default_factory=list)
    capabilities: Optional[EngineCapabilities] = None
