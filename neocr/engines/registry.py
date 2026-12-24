"""
Engine auto-registry.

All engine modules under neocr/engines/{detectors,recognizers,masks,unified}
are imported automatically on package import; classes exposing a `name` and
one of the duck-typed contracts (`detect_bboxes`, `recognize_texts`,
`mask_texts`, `read_full_image`) are collected into AVAILABLE_DETECTORS,
AVAILABLE_RECOGNIZERS, AVAILABLE_MASKERS and AVAILABLE_UNIFIED.

Engine modules MUST keep their heavy dependencies (torch, transformers,
onnxruntime, ultralytics, ...) inside lazy imports (engine __init__ or call
time) so that importing the registry stays cheap and optional-dependency
friendly.
"""

import importlib
import pkgutil
import sys
from typing import Dict, List, Type

from loguru import logger

from ..pipeline.base import (
    BaseDetector,
    BaseMasker,
    BaseRecognizer,
    BaseUnifiedEngine,
    get_engine_kinds,
)

_ENGINE_SUBPACKAGES = {
    'detector': 'neocr.engines.detectors',
    'recognizer': 'neocr.engines.recognizers',
    'masker': 'neocr.engines.masks',
    'unified': 'neocr.engines.unified',
}

AVAILABLE_DETECTORS: Dict[str, Type] = {}
AVAILABLE_RECOGNIZERS: Dict[str, Type] = {}
AVAILABLE_MASKERS: Dict[str, Type] = {}
AVAILABLE_UNIFIED: Dict[str, Type] = {}

# Classes to never register (blueprints)
_EXCLUDED = (BaseDetector, BaseRecognizer, BaseMasker, BaseUnifiedEngine)


def _iter_engine_modules(package_name: str):
    package = importlib.import_module(package_name)
    for module_info in pkgutil.iter_modules(package.__path__):
        if module_info.name.startswith('_'):
            continue
        yield f'{package_name}.{module_info.name}'


def _collect_module(module_name: str):
    try:
        module = importlib.import_module(module_name)
    except Exception as e:
        logger.warning(f'Failed to import engine module {module_name}: {e}')
        return

    import inspect
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if obj.__module__ != module_name:
            continue
        if issubclass(obj, _EXCLUDED) and obj in _EXCLUDED:
            continue
        name = getattr(obj, 'name', None)
        if not name or not isinstance(name, str):
            continue
        kinds = get_engine_kinds(obj)
        if not kinds:
            continue

        from .catalog import evidence_for
        from .models import ModelFamily
        obj.capability_evidence = evidence_for(obj)
        if not getattr(obj, '_family_for_payload', None):
            families = [value for value in vars(module).values() if isinstance(value, ModelFamily)]
            if len(families) == 1:
                obj._family_for_payload = families[0]

        if 'detector' in kinds:
            AVAILABLE_DETECTORS[name] = obj
        if 'recognizer' in kinds:
            AVAILABLE_RECOGNIZERS[name] = obj
        if 'masker' in kinds:
            AVAILABLE_MASKERS[name] = obj
        if 'unified' in kinds:
            AVAILABLE_UNIFIED[name] = obj


def scan_engines():
    """(Re)scan all engine subpackages and populate the AVAILABLE_* dicts."""
    AVAILABLE_DETECTORS.clear()
    AVAILABLE_RECOGNIZERS.clear()
    AVAILABLE_MASKERS.clear()
    AVAILABLE_UNIFIED.clear()
    seen_modules = set()
    for package_name in _ENGINE_SUBPACKAGES.values():
        for module_name in _iter_engine_modules(package_name):
            if module_name in seen_modules:
                continue
            seen_modules.add(module_name)
            _collect_module(module_name)


def list_detectors() -> List[str]:
    return sorted(AVAILABLE_DETECTORS.keys())


def list_recognizers() -> List[str]:
    return sorted(AVAILABLE_RECOGNIZERS.keys())


def list_maskers() -> List[str]:
    return sorted(AVAILABLE_MASKERS.keys())


def list_unified() -> List[str]:
    return sorted(AVAILABLE_UNIFIED.keys())


def get_engine_class(name: str, kind: str):
    table = {
        'detector': AVAILABLE_DETECTORS,
        'recognizer': AVAILABLE_RECOGNIZERS,
        'masker': AVAILABLE_MASKERS,
        'unified': AVAILABLE_UNIFIED,
    }
    return table[kind].get(name)


def engines_summary() -> str:
    lines = []
    if AVAILABLE_UNIFIED:
        lines.append('unified: ' + ', '.join(list_unified()))
    if AVAILABLE_DETECTORS:
        lines.append('detectors: ' + ', '.join(list_detectors()))
    if AVAILABLE_RECOGNIZERS:
        lines.append('recognizers: ' + ', '.join(list_recognizers()))
    if AVAILABLE_MASKERS:
        lines.append('text masks: ' + ', '.join(list_maskers()))
    return ' | '.join(lines) if lines else 'no engines found'


scan_engines()
