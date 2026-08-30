"""
Base classes and capability detection for neocr engines.

Engines do NOT have to inherit from anything: the registry discovers them
by duck-typing on method presence (`detect_bboxes`, `recognize_texts`,
`read_full_image`). `BaseDetector`, `BaseRecognizer`, `BaseUnifiedEngine`
and `BaseEngine` are provided as optional blueprints / documentation for
contributors.
"""

import platform
import sys
from typing import List, Optional

from loguru import logger

from .data_types import (
    BoundingBox,
    DetectionData,
    EngineCapabilities,
    ImageProperties,
    OcrDetectionResult,
    OcrResult,
    OcrTextResult,
    RecognitionData,
)

# Method names used for duck-typing contracts
DETECTOR_METHOD = 'detect_bboxes'
RECOGNIZER_METHOD = 'recognize_texts'
UNIFIED_METHOD = 'read_full_image'

# Optional capability methods on detectors
DETECTOR_OPTIONAL_METHODS = {
    'detect_masks': 'masks',
    'detect_classes': 'classes',
    'detect_confidence': 'detection_confidence',
}

ALL_PLATFORMS = ('Windows', 'macOS', 'Linux')


class BaseEngine:
    """
    Optional blueprint for all engines.

    Class attributes double as engine metadata consumed by the registry,
    the CLI/config system, and the tray icon.
    """
    # Registry name used in CLI/config (e.g. --detector <name>)
    name: str = ''
    # Human readable name shown in logs/UI
    readable_name: str = ''
    # Hotkey letter used by the interactive engine switcher (optional)
    key: str = ''
    # Config section name ([<entry>]) for per-engine settings, None to disable
    config_entry: Optional[str] = None
    # Whether the engine runs locally (models on-device) or calls a remote API
    local: bool = True
    # Languages the engine can recognize; '*' for auto/multi-language
    languages: List[str] = []
    # Platforms the engine supports; empty = all
    platforms: List[str] = []
    # Whether the engine can be re-entered from multiple threads safely
    threading_support: bool = True
    # Features natively provided by the engine
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=False,
        line_bounding_boxes=False,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
    )
    # Extra pip dependencies required by this engine (informational)
    requirements: List[str] = []
    # Optional URL of the model repository for documentation purposes
    model_url: Optional[str] = None

    available = False

    @classmethod
    def supports_current_platform(cls) -> bool:
        if not cls.platforms:
            return True
        current = platform.system()
        if current == 'Darwin':
            current = 'macOS'
        return current in cls.platforms

    @classmethod
    def platform_string(cls) -> str:
        return '/'.join(cls.platforms) if cls.platforms else 'any'

    @classmethod
    def language_string(cls) -> str:
        if not cls.languages or cls.languages == ['*']:
            return 'auto/multi'
        return ', '.join(cls.languages)

    def log_capabilities(self):
        logger.info(f'{self.readable_name or self.name}: {self.capabilities.readable()} | languages: {self.language_string()} | platforms: {self.platform_string()} | {"local" if self.local else "remote"}')


class BaseDetector(BaseEngine):
    """
    Blueprint for detector engines.

    Contract (duck-typed, no inheritance required):
      detect_bboxes(image) -> OcrDetectionResult

    Optional methods enriching the result (checked with hasattr()):
      detect_masks(image) -> OcrDetectionResult       # segmentation masks
      detect_classes(image) -> OcrDetectionResult     # class labels
      detect_confidence(image) -> OcrDetectionResult  # confidence scores
    """

    def detect_bboxes(self, image) -> OcrDetectionResult:
        raise NotImplementedError


class BaseRecognizer(BaseEngine):
    """
    Blueprint for recognizer engines.

    Contract (duck-typed, no inheritance required):
      recognize_texts(image, crops, detections=None) -> OcrTextResult

    `image` is the full PIL image (useful for attention-based models that
    want global context), `crops` the list of cropped PIL images, and
    `detections` (optional) the matching DetectionData list with geometry
    information.
    """

    def recognize_texts(self, image, crops, detections: Optional[List[DetectionData]] = None) -> OcrTextResult:
        raise NotImplementedError


class BaseUnifiedEngine(BaseEngine):
    """
    Blueprint for unified engines performing detection+recognition in a
    single pass.

    Contract (duck-typed, no inheritance required):
      read_full_image(image) -> OcrResult
    """

    def read_full_image(self, image) -> OcrResult:
        raise NotImplementedError


def get_engine_kind(engine_class) -> Optional[str]:
    """
    Inspect a class and return its engine kind based on method presence:
    'detector', 'recognizer', 'unified', or None. A single class can
    implement several contracts; the first match in the order below wins
    for registry lists, and all implemented contracts are recorded.
    """
    if hasattr(engine_class, UNIFIED_METHOD):
        return 'unified'
    if hasattr(engine_class, DETECTOR_METHOD):
        return 'detector'
    if hasattr(engine_class, RECOGNIZER_METHOD):
        return 'recognizer'
    return None


def get_engine_kinds(engine_class) -> List[str]:
    """Return every contract implemented by an engine class."""
    kinds = []
    if hasattr(engine_class, DETECTOR_METHOD):
        kinds.append('detector')
    if hasattr(engine_class, RECOGNIZER_METHOD):
        kinds.append('recognizer')
    if hasattr(engine_class, UNIFIED_METHOD):
        kinds.append('unified')
    return kinds


def detect_optional_capabilities(engine) -> EngineCapabilities:
    """
    Build an EngineCapabilities by inspecting method presence on an engine
    class (or instance). Uses the class-level `capabilities` as a base and
    enables extras for optional detector methods.
    """
    base = getattr(engine, 'capabilities', None) or EngineCapabilities(
        symbols=False, symbol_bounding_boxes=False, words=False, word_bounding_boxes=False,
        lines=False, line_bounding_boxes=False, paragraphs=False, paragraph_bounding_boxes=False
    )
    import copy
    caps = copy.deepcopy(base)
    for method, capability in DETECTOR_OPTIONAL_METHODS.items():
        if hasattr(engine, method):
            setattr(caps, capability, True)
    return caps
