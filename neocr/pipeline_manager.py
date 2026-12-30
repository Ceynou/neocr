"""Named pipelines, validated recommendations, and on-demand model loading."""

import re
import threading
import time

from loguru import logger

from .config import config
from .engines.registry import AVAILABLE_DETECTORS, AVAILABLE_RECOGNIZERS, AVAILABLE_UNIFIED, get_engine_class
from .pipeline.pipeline import OcrPipeline, build_pipeline
from .pipeline.settings import (
    LAYERABLE_DEFAULTS, canonical_setting, merge_settings, recommended_processing, validate_processing,
)

_NAME_RE = re.compile(r'^[a-z0-9_]+$')
_ROLES = ('region_detector', 'detector', 'recognizer', 'aligner', 'masker', 'unified')  # `unified` stays last
REMOVED_ENGINES = {
    'lordtrilink': 'Use animetext or hayai_seg for text regions.',
    'shadowb': 'Use animetext or hayai_seg for text regions.',
    'koharu': 'It is replaced by hayai_seg.',
    'yomitoku_dbnet': 'Use ppocr_v6_det for text lines.',
    'yomitoku_parseq': 'Use ppocr_v6_rec for text lines.',
    'manga_ocr': 'Use ppocr_v6_rec for text lines or hayai for balloons.',
    'manga_ocr_nar': 'It is replaced by manga_ocr_ar.',
    'manga_ocr_tflite': 'Use manga_ocr_charspot, a light reader for the CPU.',
    'manga_ocr_mobile': 'Use manga_ocr_charspot, a light reader for the CPU.',
    'hayai_nova': 'It is replaced by hayai; set recognizer.backend = ncnn to run it on the GPU.',
    'manga_ocr_cpt': 'Use ppocr_v6_rec for text lines or hayai for balloons.',
    'ctd': 'Use ppocr_v6_det for text lines, animetext for balloons or manga_text_mask for masks.',
    'ndl_deim': 'Use ppocr_v6_det for text lines.',
    'ndl_parseq': 'Use ppocr_v6_rec for text lines.',
    'ndlocrlite': 'Use ppocr_v6_det+ppocr_v6_rec or screenai.',
    'easyocr': 'Use screenai, which also reads many languages.',
    'rapidocr': 'Use ppocr_v6_det+ppocr_v6_rec or screenai.',
}


class PipelineDescriptor:
    def __init__(self, name, detector=None, recognizer=None, unified=None, region_detector=None,
                 settings=None, named=False, parameters=None, aligner=None, masker=None):
        self.name = name
        self.detector, self.recognizer, self.unified = detector, recognizer, unified
        self.region_detector, self.aligner, self.masker = region_detector, aligner, masker
        self.settings = settings or {}
        self.parameters = parameters or {}
        self.named = named

    def engine_classes(self):
        if self.unified and any(getattr(self, role) for role in _ROLES[:-1]):
            raise ValueError('A unified engine cannot be combined with other stages')
        if not self.unified and not self.recognizer:
            raise ValueError('A pipeline requires a recognizer or unified engine')
        if self.region_detector and not self.detector:
            raise ValueError('A region detector requires a line detector')
        classes = {}
        for role in _ROLES:
            name = getattr(self, role)
            if not name:
                continue
            cls = get_engine_class(name, {'region_detector': 'detector', 'aligner': 'recognizer'}.get(role, role))
            if cls is None:
                raise ValueError(f'Unknown or removed engine {name!r}. {REMOVED_ENGINES.get(name, "")}')
            classes[role] = cls
        if self.region_detector:
            OcrPipeline._validate_cascade(classes['region_detector'], classes['detector'])
        if self.aligner:
            OcrPipeline._validate_aligner(classes['aligner'], classes.get('detector'))
        if self.masker:
            OcrPipeline._validate_masker(classes.get('detector'))
        for role, parameters in self.parameters.items():
            if role not in classes:
                raise ValueError(f'Parameters supplied for an unselected stage: {role}')
            schema = {param.name: param for param in getattr(classes[role], 'PARAMS', [])}
            for key, value in parameters.items():
                if key in schema:
                    schema[key].validate(value)
                elif key not in ('repo_id', 'url', 'revision', 'filename', 'model_path', 'offline'):
                    raise ValueError(f'Unknown {role} parameter: {key}')
        return classes

    def readable_name(self):
        try:
            return ' + '.join(cls.readable_name for cls in self.engine_classes().values())
        except ValueError:
            return self.name + ' (requires migration)'

    def describe(self):
        from dataclasses import asdict
        from copy import deepcopy
        classes = self.engine_classes()
        recommendations = recommended_processing(**classes, language=self.settings.get('language'))
        effective = merge_settings(recommendations=recommendations, pipeline_layer=self.settings)
        if self.unified:
            capabilities = classes['unified'].capabilities
        elif self.region_detector:
            capabilities = OcrPipeline._cascade_capabilities(classes['region_detector'], classes['detector'], classes['recognizer'])
        else:
            capabilities = OcrPipeline._merged_capabilities(classes.get('detector'), classes['recognizer'])
        if self.masker:
            capabilities.masks = True
        recognizer = classes.get('recognizer') or classes.get('unified')
        return {
            'name': self.name, 'readable_name': self.readable_name(), 'named': self.named,
            'engines': {role: getattr(self, role) for role in _ROLES},
            'capabilities': asdict(capabilities), 'settings': effective.values,
            'setting_sources': effective.sources, 'recommendations': recommendations,
            'parameters': deepcopy(self.parameters),
            'languages': list(getattr(recognizer, 'languages', []) or ['*']),
        }


class PipelineManager:
    def __init__(self, global_settings=None, configuration=None):
        self.config = configuration or config
        self._loaded = {}
        self._lru = {}
        self._preloaded_names = set()
        self.errors = {}
        self._lock = threading.RLock()  # Guards the tables; never held while a model loads
        self._building = {}             # One lock per pipeline being loaded

    def pipeline_sections(self):
        return self.config.pipeline_sections()

    def parse_section(self, name, section):
        if not _NAME_RE.fullmatch(name):
            raise ValueError('Pipeline names must use lowercase letters, digits and underscores')
        roles = {role: str(section.get(role) or '').strip().lower() or None for role in _ROLES}
        if roles['unified'] and any(roles[role] for role in _ROLES[:-1]):
            raise ValueError(f'{name}: a unified engine cannot be combined with other stages')
        if not roles['unified'] and not roles['recognizer']:
            return None
        if roles['region_detector'] and not roles['detector']:
            return None
        settings, parameters = {}, {}
        for key, value in section.items():
            if key in (*_ROLES, 'preload'):
                continue
            role, dot, parameter = key.partition('.')
            if dot and role in _ROLES:
                parameters.setdefault(role, {})[parameter] = value
            elif canonical_setting(key) in LAYERABLE_DEFAULTS or key == 'normalization':
                settings[key] = value
            else:
                raise ValueError(f'{name}: {key!r} is not a pipeline setting')
        descriptor = PipelineDescriptor(name, **roles, settings=validate_processing(settings),
                                        parameters=parameters, named=True)
        descriptor.engine_classes()
        return descriptor

    def resolve(self, name):
        name = name.strip().lower()
        section = self.pipeline_sections().get(name)
        if section is not None:
            return self.parse_section(name, section)
        for part in name.split('+'):
            if part in REMOVED_ENGINES:
                raise ValueError(f'{part} has been removed. {REMOVED_ENGINES[part]}')
        if name in AVAILABLE_UNIFIED:
            return PipelineDescriptor(name, unified=name)
        parts = name.split('+')
        if len(parts) == 2 and parts[0] in AVAILABLE_DETECTORS and parts[1] in AVAILABLE_RECOGNIZERS:
            return PipelineDescriptor(name, detector=parts[0], recognizer=parts[1])
        if len(parts) == 3 and all(part in AVAILABLE_DETECTORS for part in parts[:2]) and parts[2] in AVAILABLE_RECOGNIZERS:
            return PipelineDescriptor(name, region_detector=parts[0], detector=parts[1], recognizer=parts[2])
        if name in AVAILABLE_RECOGNIZERS:
            return PipelineDescriptor(name, recognizer=name)
        return None

    def known_pipelines(self, limit_pairs=True):
        known = {}
        for name, section in self.pipeline_sections().items():
            try:
                descriptor = self.parse_section(name, section)
                if descriptor:
                    known[name] = descriptor
            except ValueError as error:
                logger.warning(str(error))
        for name in AVAILABLE_UNIFIED:
            known.setdefault(name, PipelineDescriptor(name, unified=name))
        for det in AVAILABLE_DETECTORS:
            for rec in AVAILABLE_RECOGNIZERS:
                name = f'{det}+{rec}'
                known.setdefault(name, PipelineDescriptor(name, detector=det, recognizer=rec))
        for rec in AVAILABLE_RECOGNIZERS:
            known.setdefault(rec, PipelineDescriptor(rec, recognizer=rec))
        return known

    def engine_config(self, engine_class, overrides=None):
        section = engine_class.config_entry or engine_class.name
        # Model sections contain loading/inference parameters, never text/image processing.
        base = {key: value for key, value in self.config.get_engine(section).items() if key not in LAYERABLE_DEFAULTS}
        selection = {**base, **(overrides or {})}
        variant = self._selected_variant(engine_class, selection)
        if variant:
            base.update({key: value for key, value in self.config.get_engine(f'{section}.{variant}').items()
                         if key not in LAYERABLE_DEFAULTS})
        base.update(overrides or {})
        return base

    @staticmethod
    def _selected_variant(engine_class, base_config):
        schema = {param.name: param for param in getattr(engine_class, 'PARAMS', [])}
        name = 'size' if 'size' in schema else 'variant'
        if name not in schema:
            return None
        return base_config.get(name, schema[name].default)

    def build(self, descriptor, log_loading=True, *, language=None):
        classes = descriptor.engine_classes()
        parameters = {role: self.engine_config(cls, descriptor.parameters.get(role)) for role, cls in classes.items()}
        return build_pipeline(descriptor.detector, descriptor.recognizer, descriptor.unified,
                              region_detector_name=descriptor.region_detector, aligner_name=descriptor.aligner,
                              masker_name=descriptor.masker,
                              language=language,
                              log_loading=log_loading, pipeline_settings={**descriptor.settings, **self.config.processing_overrides()},
                              pipeline_name=descriptor.name, model_parameters=parameters)

    def get(self, name, log_loading=True, *, language=None):
        name = name.strip().lower()
        with self._lock:
            key = f'{name}@{language}' if language is not None else name
            existing = self._loaded.get(name)
            if existing is not None and (language is None or existing.settings.language == language):
                key = name
            if key in self._loaded:
                self._lru[key] = time.monotonic()
                return self._loaded[key]
            building = self._building.setdefault(key, threading.Lock())
        with building:
            with self._lock:
                if key in self._loaded:  # Another thread loaded it in the meantime.
                    self._lru[key] = time.monotonic()
                    return self._loaded[key]
            try:
                descriptor = self.resolve(name)
                if descriptor is None:
                    raise ValueError(f'Unknown pipeline: {name}')
                pipeline = self.build(descriptor, log_loading, language=language)
                if not pipeline.available:
                    raise RuntimeError('One or more engines could not initialize; check their dependency and model-asset messages')
            except Exception as error:
                with self._lock:
                    self.errors[key] = str(error)
                logger.warning(f'Cannot load pipeline {key}: {error}')
                return None
            with self._lock:
                self.errors.pop(key, None)
                self._loaded[key] = pipeline
                self._lru[key] = time.monotonic()
                self._evict_locked(exclude=key)
            return pipeline

    def _evict_locked(self, exclude=None):
        from .state import state
        cap = self.config.get_general('pipeline_cache_max') or 0
        if cap <= 0:
            return
        active = state.engine_instances[state.engine_index] if state.engine_instances else None
        candidates = [name for name, pipeline in self._loaded.items()
                      if name not in self._preloaded_names and name != exclude and pipeline is not active]
        while sum(name not in self._preloaded_names for name in self._loaded) > cap and candidates:
            victim = min(candidates, key=lambda name: self._lru[name])
            candidates.remove(victim)
            self._loaded.pop(victim)
            self._lru.pop(victim, None)

    def _default_set(self):
        return ['animetext+ppocr_v6_det+manga_ocr_charspot']  # manga_blocks of the sample configuration

    def preload_names(self):
        names = self.config.get_general('engines') or []
        if isinstance(names, str):
            names = [name.strip() for name in names.split(',') if name.strip()]
        if names:
            return names
        flagged = [name for name, section in self.pipeline_sections().items()
                   if str(section.get('preload', False)).lower() in ('true', '1', 'yes')]
        return flagged or self._default_set()

    def preload(self, overrides=None):
        names = overrides if overrides is not None else self.preload_names()
        self._preloaded_names.update(name.strip().lower() for name in names)
        result = []
        for name in names:
            try:
                pipeline = self.get(name)
                if pipeline is not None:
                    result.append(pipeline)
            except (ValueError, ImportError, OSError, RuntimeError) as error:
                logger.warning(f'Cannot load pipeline {name}: {error}')
        return result

    def loaded(self):
        with self._lock:
            return dict(self._loaded)
