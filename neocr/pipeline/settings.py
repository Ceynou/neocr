"""
Layered settings resolution (docs/specs/settings-layering.md).

Precedence: request > pipeline > model > global. Deep merge over the
layerable catalog; global-only keys are rejected in pipeline sections and
requests. Text normalization lives here as opt-in post-processing flags
(engines return raw text).
"""

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger

# Layerable settings catalog: name -> default
LAYERABLE_DEFAULTS: Dict[str, Any] = {
    'language': 'ja',
    'crop_padding_mode': 'contact',
    'crop_padding_ratio': 0.3,
    'reorder_text': True,
    'furigana_filter': True,
    'merge_close_paragraphs': True,
    'support_center_aligned_text': False,
    'join_lines': False,
    'join_paragraphs': False,
    'line_separator': ' ',
    'paragraph_separator': ' ',
    'output_format': 'text',
    'normalization_nfkc': False,
    'normalization_h2z': False,
    'normalization_cjk_spaces': False,
    'normalization_strip_control': False,
    'regex_filter': '',
    'region_shrink': 1.0,
    'region_fallback_min_conf': 0.0,
    'region_fallback_coverage': 0.5,
    'region_fallback_overlap': 0.5,
    'trim_margins': False,
    'trim_threshold': 12,
}

GLOBAL_ONLY_KEYS = {
    'read_from', 'read_from_secondary', 'write_to', 'delay_seconds', 'websocket_port',
    'obs_host', 'obs_port', 'obs_password', 'obs_quality', 'obs_source_override',
    'notifications', 'tray_icon', 'show_log_at_startup', 'combo_pause', 'combo_engine_switch',
    'screen_capture_area', 'screen_capture_window_area', 'screen_capture_delay_seconds',
    'screen_capture_only_active_windows', 'screen_capture_frame_stabilization',
    'screen_capture_line_recovery', 'screen_capture_regex_filter',
    'screen_capture_combo', 'coordinate_selector_combo', 'screen_capture_old_macos_api',
    'screen_capture_wayland_persistence', 'wayland_use_wlclipboard',
    'pause_at_startup', 'auto_pause', 'delete_images', 'skip_existing_images',
    'verbosity', 'engines', 'engine', 'engine_secondary', 'pipeline_cache_max',
    'backend_preference', 'uwu', 'detector', 'recognizer',
}

# Named normalization presets (request shorthand + config editor)
NORMALIZATION_PRESETS: Dict[str, List[str]] = {
    'none': [],
    'hayai_official': ['normalization_nfkc', 'normalization_strip_control', 'normalization_cjk_spaces'],
}

_TEXT_PARAMS = (
    ('normalization_strip_control', 'strip control characters'),
    ('normalization_nfkc', 'NFKC normalization'),
    ('normalization_h2z', 'half-to-full width conversion'),
    ('normalization_cjk_spaces', 'CJK space removal'),
)


@dataclass
class Settings:
    """Resolved, effective settings for one OCR invocation."""
    values: Dict[str, Any] = field(default_factory=lambda: dict(LAYERABLE_DEFAULTS))

    def __getattr__(self, name):
        try:
            return self.values[name]
        except KeyError:
            if name in LAYERABLE_DEFAULTS:
                return LAYERABLE_DEFAULTS[name]
            raise AttributeError(name)

    def get(self, name, default=None):
        return self.values.get(name, default)


def _validate_layer(layer: dict, source: str):
    """Reject unknown and global-only keys in a non-global layer."""
    clean = {}
    for key, value in (layer or {}).items():
        if key in GLOBAL_ONLY_KEYS and key not in LAYERABLE_DEFAULTS:
            logger.warning(f'"{key}" is global-only and cannot be set in {source}; ignoring')
            continue
        if key not in LAYERABLE_DEFAULTS:
            logger.warning(f'Unknown setting "{key}" in {source}; ignoring')
            continue
        clean[key] = value
    return clean


def expand_preset(layer: Optional[dict]) -> Optional[dict]:
    """Expand a "normalization": "<preset>" shorthand into its flags."""
    if not layer or 'normalization' not in layer:
        return layer
    layer = dict(layer)
    preset = layer.pop('normalization')
    preset = NORMALIZATION_PRESETS.get(str(preset))
    if preset is None:
        logger.warning(f'Unknown normalization preset; available: {", ".join(NORMALIZATION_PRESETS)}')
        return layer
    for flag in preset:
        layer[flag] = True
    return layer


def merge_settings(global_layer: Optional[dict], model_layers: Optional[List[dict]] = None,
                   pipeline_layer: Optional[dict] = None, request_layer: Optional[dict] = None,
                   pipeline_name: str = '') -> Settings:
    """
    Resolve effective settings: global <- model(s) <- pipeline <- request.

    Model layers apply in pipeline order (region detector, line detector,
    recognizer / unified engine); each contributes only the keys listed in
    the engine's SETTING_OVERRIDES.
    """
    values = dict(LAYERABLE_DEFAULTS)
    values.update(_validate_layer(global_layer or {}, 'global config'))

    for model_layer in (model_layers or []):
        if not model_layer:
            continue
        for key, value in model_layer.items():
            if key in values and type(value) is type(values[key]):
                values[key] = value

    source = f'pipeline {pipeline_name}' if pipeline_name else 'pipeline section'
    values.update(_validate_layer(expand_preset(pipeline_layer), source))
    values.update(_validate_layer(expand_preset(request_layer), 'request'))
    return Settings(values=values)


def model_settings_layer(engine, config: Optional[dict]) -> Dict[str, Any]:
    """
    Extract a model-layer override dict from an engine instance/class and
    its (already resolved) config: only SETTING_OVERRIDES keys present in
    the config are contributed.
    """
    overrides = getattr(engine, 'SETTING_OVERRIDES', None) or []
    if isinstance(engine, type):
        overrides = getattr(engine, 'SETTING_OVERRIDES', None) or []
    result = {}
    for key in overrides:
        value = (config or {}).get(key)
        if value is not None:
            result[key] = value
    return result


def normalize_text(text: str, settings: Settings) -> str:
    """Apply the opt-in normalization chain (docs/specs/settings-layering.md §4)."""
    import re

    if not text:
        return text
    if settings.normalization_strip_control:
        text = re.sub(r'[\r\n\t]+', ' ', text)
    if settings.normalization_nfkc:
        import unicodedata
        text = unicodedata.normalize('NFKC', text)
    if settings.normalization_h2z:
        try:
            import jaconv
            text = jaconv.h2z(text, ascii=True, digit=True)
        except ImportError:
            logger.warning('jaconv not installed; normalization_h2z skipped')
    if settings.normalization_cjk_spaces:
        cjk = r'[\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf\uac00-\ud7af]'
        text = re.sub(f'({cjk})\\s+({cjk})', r'\1\2', text)
        text = re.sub(r'\s+', ' ', text).strip()
    return text
