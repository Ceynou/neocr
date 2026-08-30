"""
neocr OCR engines.

Importing this package scans neocr/engines/{detectors,recognizers,unified}
and populates the AVAILABLE_DETECTORS / AVAILABLE_RECOGNIZERS /
AVAILABLE_UNIFIED registries. See neocr/pipeline/base.py for the
duck-typing contracts and neocr/CONTRIBUTING (or README) for a guide on
adding new engines.
"""

from . import registry
from .registry import (
    AVAILABLE_DETECTORS,
    AVAILABLE_RECOGNIZERS,
    AVAILABLE_UNIFIED,
    engines_summary,
    get_engine_class,
    list_detectors,
    list_recognizers,
    list_unified,
    scan_engines,
)

__all__ = [
    'registry',
    'AVAILABLE_DETECTORS',
    'AVAILABLE_RECOGNIZERS',
    'AVAILABLE_UNIFIED',
    'engines_summary',
    'get_engine_class',
    'list_detectors',
    'list_recognizers',
    'list_unified',
    'scan_engines',
]
