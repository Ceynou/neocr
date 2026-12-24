"""
Base classes and capability detection for neocr engines.

Engines do NOT have to inherit from anything: the registry discovers them
by duck-typing on method presence (`detect_bboxes`, `recognize_texts`,
`mask_texts`, `read_full_image`). `BaseDetector`, `BaseRecognizer`,
`BaseMasker`, `BaseUnifiedEngine` and `BaseEngine` are provided as optional
blueprints / documentation for contributors.
"""

import platform
import sys
from dataclasses import dataclass, field
from typing import Any, List, Optional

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


@dataclass
class Choice:
    """Allowed values for a string parameter."""
    values: List[str]


@dataclass
class Param:
    """One tunable engine parameter (docs/specs/model-parameters.md)."""
    name: str
    type: type = str          # str / int / float / bool
    default: Any = None
    choices: Optional[Choice] = None
    min: Optional[float] = None
    max: Optional[float] = None
    help: str = ''

    def coerce(self, value):
        if value is None:
            return self.default
        try:
            if self.type is bool:
                if isinstance(value, str):
                    choices = {'true': True, '1': True, 'yes': True, 'on': True,
                               'false': False, '0': False, 'no': False, 'off': False}
                    return choices[value.strip().lower()]
                if isinstance(value, (bool, int)) and value in (0, 1):
                    return bool(value)
                raise ValueError('Expected a boolean')
            if self.type is int:
                if isinstance(value, bool) or isinstance(value, float) and not value.is_integer():
                    raise ValueError('Expected an integer')
                return int(value)
            if self.type is float:
                if isinstance(value, bool):
                    raise ValueError('Expected a number')
                return float(value)
            if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                raise ValueError('Expected text')
            return str(value)
        except (TypeError, ValueError, KeyError, OverflowError) as error:
            raise ValueError(f'Invalid value {value!r} for {self.name} ({self.type.__name__})') from error

    def clamp(self, value):
        from math import isfinite
        if isinstance(value, (float, int)) and not isfinite(value):
            raise ValueError(f'{self.name} must be finite')
        if self.min is not None and value is not None and value < self.min:
            raise ValueError(f'{self.name} must be at least {self.min}')
        if self.max is not None and value is not None and value > self.max:
            raise ValueError(f'{self.name} must be at most {self.max}')
        return value

    def validate(self, value):
        value = self.coerce(value)
        if self.choices is not None and value is not None and value not in self.choices.values:
            raise ValueError(f'{self.name} must be one of {self.choices.values}, not {value!r}')
        return self.clamp(value)

    def describe(self) -> str:
        text = f'{self.name} ({self.type.__name__}) = {self.default!r}'
        if self.choices:
            text += f'  choices: {", ".join(self.choices.values)}'
        elif self.min is not None or self.max is not None:
            text += f'  range: {self.min if self.min is not None else "-inf"}..{self.max if self.max is not None else "inf"}'
        if self.help:
            text += f'  - {self.help}'
        return text


def params_schema(engine_class) -> List[Param]:
    """Return the declared PARAMS of an engine class (empty when none)."""
    schema = getattr(engine_class, 'PARAMS', None) or []
    if not schema:
        logger.debug(f'{getattr(engine_class, "name", engine_class)} declares no PARAMS schema')
    return list(schema)


def parameter_defaults(engine_class, selection=None):
    defaults = {param.name: param.default for param in params_schema(engine_class)}
    hook = getattr(engine_class, 'parameter_defaults', None)
    if callable(hook):
        defaults.update(hook({**defaults, **(selection or {})}))
    return defaults


def resolve_params(engine_class, config: Optional[dict] = None) -> dict:
    """
    Validate a config dict against an engine's PARAMS schema
    Unknown shared keys warn; invalid types, ranges and choices raise.
    Optional processing is resolved separately by the pipeline.
    """
    config = dict(config or {})
    schema = params_schema(engine_class)
    defaults = parameter_defaults(engine_class, config)
    result = {}
    for param in schema:
        result[param.name] = param.validate(config.get(param.name, defaults.get(param.name, param.default)))
    override_keys = set(getattr(engine_class, 'SETTING_OVERRIDES', None) or [])
    for key in config:
        if key in result or key in override_keys or key in ('repo_id', 'url', 'revision', 'filename', 'model_path', 'offline'):
            continue
        logger.warning(f'Unknown parameter "{key}" for {getattr(engine_class, "name", engine_class)} (known: {", ".join(result.keys())})')
    for key in ('repo_id', 'url', 'revision', 'filename', 'model_path', 'offline'):
        if key in config:
            result[key] = Param(key, bool if key == 'offline' else str).validate(config[key])
    return result

# Method names used for duck-typing contracts
DETECTOR_METHOD = 'detect_bboxes'
RECOGNIZER_METHOD = 'recognize_texts'
MASKER_METHOD = 'mask_texts'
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


class BaseMasker(BaseEngine):
    """
    Blueprint for text mask engines.

    Contract (duck-typed, no inheritance required):
      mask_texts(crops) -> list of boolean arrays

    `crops` are PIL images, each around one block of text; every mask has its
    crop's height and width and is True on the lettering.
    """

    def mask_texts(self, crops):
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
    'detector', 'recognizer', 'masker', 'unified', or None. A single class can
    implement several contracts; the first match in the order below wins
    for registry lists, and all implemented contracts are recorded.
    """
    if hasattr(engine_class, UNIFIED_METHOD):
        return 'unified'
    if hasattr(engine_class, DETECTOR_METHOD):
        return 'detector'
    if hasattr(engine_class, RECOGNIZER_METHOD):
        return 'recognizer'
    if hasattr(engine_class, MASKER_METHOD):
        return 'masker'
    return None


def get_engine_kinds(engine_class) -> List[str]:
    """Return every contract implemented by an engine class."""
    kinds = []
    if hasattr(engine_class, DETECTOR_METHOD):
        kinds.append('detector')
    if hasattr(engine_class, RECOGNIZER_METHOD):
        kinds.append('recognizer')
    if hasattr(engine_class, MASKER_METHOD):
        kinds.append('masker')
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
