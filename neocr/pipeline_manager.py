"""
Pipeline lifecycle management (docs/specs/pipeline-management.md).

Known pipelines are describable without loading weights: named
[pipeline.*] sections, unified engines, detector+recognizer pairs and
bare recognizers. Loaded pipelines stay resident; optional LRU eviction
caps lazily-loaded ones (pipeline_cache_max).
"""

import re
import threading
import time
from typing import Callable, Dict, List, Optional

from loguru import logger

from .config import config
from .engines.registry import AVAILABLE_DETECTORS, AVAILABLE_RECOGNIZERS, AVAILABLE_UNIFIED
from .pipeline.pipeline import OcrPipeline, build_pipeline
from .pipeline.settings import GLOBAL_ONLY_KEYS, LAYERABLE_DEFAULTS, Settings, merge_settings

_NAME_RE = re.compile(r'^[a-z0-9_]+$')


class PipelineDescriptor:
    """A known pipeline: describable without loading weights."""

    def __init__(self, name, detector=None, recognizer=None, unified=None, region_detector=None,
                 settings=None, named=False):
        self.name = name
        self.detector = detector
        self.recognizer = recognizer
        self.unified = unified
        self.region_detector = region_detector
        self.settings = settings or {}
        self.named = named

    def describe(self) -> dict:
        return {
            'name': self.name,
            'detector': self.detector,
            'recognizer': self.recognizer,
            'unified': self.unified,
            'region_detector': self.region_detector,
            'settings': self.settings,
            'named': self.named,
            'readable_name': self.readable_name(),
        }

    def readable_name(self) -> str:
        from .engines.registry import get_engine_class
        parts = []
        for kind, name in (('unified', self.unified), ('detector', self.detector), ('recognizer', self.recognizer)):
            if not name:
                continue
            cls = get_engine_class(name, kind)
            parts.append(cls.readable_name if cls else name)
        return ' + '.join(parts) if parts else self.name


class PipelineManager:
    def __init__(self, global_settings: Optional[dict] = None):
        self.global_settings = global_settings or {}
        self._loaded: Dict[str, OcrPipeline] = {}
        self._lru: Dict[str, float] = {}
        self._preloaded_names: List[str] = []
        self._lock = threading.RLock()
        self._engine_config_cache = {}

    # ------------------------------------------------------------- sections

    def pipeline_sections(self) -> Dict[str, dict]:
        """Named [pipeline.<name>] sections from the parsed config."""
        sections = {}
        raw = getattr(config, '_Config__engine_config') or {}
        for key, value in raw.items():
            if key.startswith('pipeline.'):
                name = key[len('pipeline.'):]
                if _NAME_RE.match(name):
                    sections[name] = value
                else:
                    logger.warning(f'Invalid pipeline section name "{key}" (must match [a-z0-9_]+)')
        return sections

    def parse_section(self, name: str, section: dict) -> Optional[PipelineDescriptor]:
        unified = str(section.get('unified') or '').strip().lower() or None
        detector = str(section.get('detector') or '').strip().lower() or None
        recognizer = str(section.get('recognizer') or '').strip().lower() or None
        region_detector = str(section.get('region_detector') or '').strip().lower() or None

        if unified:
            if detector or recognizer or region_detector:
                logger.warning(f'Pipeline "{name}": unified is mutually exclusive with detector/recognizer/region_detector; using unified')
            detector = recognizer = region_detector = None
        elif not recognizer:
            logger.warning(f'Pipeline "{name}": needs a unified engine or a recognizer')
            return None

        if region_detector and not detector:
            logger.warning(f'Pipeline "{name}": region_detector requires a line detector')
            return None

        settings = {}
        for key, value in section.items():
            if key in ('unified', 'detector', 'recognizer', 'region_detector', 'preload'):
                continue
            if key in GLOBAL_ONLY_KEYS and key not in LAYERABLE_DEFAULTS:
                logger.warning(f'Pipeline "{name}": "{key}" is global-only; ignoring')
                continue
            if key in LAYERABLE_DEFAULTS:
                settings[key] = value
            else:
                logger.warning(f'Pipeline "{name}": unknown setting "{key}"; ignoring')

        return PipelineDescriptor(name, detector=detector, recognizer=recognizer, unified=unified,
                                  region_detector=region_detector, settings=settings, named=True)

    # ------------------------------------------------------------- known set

    def resolve(self, name: str) -> Optional[PipelineDescriptor]:
        """Resolve a name: [pipeline.X] section → unified → pair → recognizer."""
        name = name.strip().lower()
        section = self.pipeline_sections().get(name)
        if section is not None:
            return self.parse_section(name, section)
        if name in AVAILABLE_UNIFIED:
            return PipelineDescriptor(name, unified=name)
        if '+' in name:
            parts = name.split('+')
            if len(parts) == 2 and parts[0] in AVAILABLE_DETECTORS and parts[1] in AVAILABLE_RECOGNIZERS:
                return PipelineDescriptor(name, detector=parts[0], recognizer=parts[1])
        if name in AVAILABLE_RECOGNIZERS:
            return PipelineDescriptor(name, recognizer=name)
        return None

    def known_pipelines(self, limit_pairs: bool = True) -> Dict[str, PipelineDescriptor]:
        known: Dict[str, PipelineDescriptor] = {}
        for name, section in self.pipeline_sections().items():
            descriptor = self.parse_section(name, section)
            if descriptor:
                known[name] = descriptor
        for name in AVAILABLE_UNIFIED:
            if name not in known:
                known[name] = PipelineDescriptor(name, unified=name)
        for det in AVAILABLE_DETECTORS:
            for rec in AVAILABLE_RECOGNIZERS:
                pair = f'{det}+{rec}'
                if pair not in known:
                    known[pair] = PipelineDescriptor(pair, detector=det, recognizer=rec)
        for rec in AVAILABLE_RECOGNIZERS:
            if rec not in known:
                known[rec] = PipelineDescriptor(rec, recognizer=rec)
        return known

    # ------------------------------------------------------------- config

    def engine_config(self, engine_class) -> dict:
        """
        Config dict for an engine: [section] merged with the per-variant
        [section.<variant>] override (docs/specs/model-parameters.md §3).
        """
        section = engine_class.config_entry or engine_class.name
        cache_key = section
        if cache_key in self._engine_config_cache:
            return dict(self._engine_config_cache[cache_key])

        base = dict(config.get_engine(section))
        variant_value = self._selected_variant(engine_class, base)
        merged = base
        if variant_value:
            nested = config.get_engine(f'{section}.{variant_value}')
            if nested:
                merged = {**base, **nested}
        self._engine_config_cache[cache_key] = merged
        return dict(merged)

    @staticmethod
    def _selected_variant(engine_class, base_config) -> Optional[str]:
        """Effective value of the primary variant/size param from the schema + base section."""
        schema = getattr(engine_class, 'PARAMS', None) or []
        primary = None
        for param in schema:
            if param.name in ('variant', 'size'):
                primary = param
                break
        if primary is None:
            return None
        value = base_config.get(primary.name)
        if value is None:
            value = primary.default
        if isinstance(value, str) and value:
            return value
        return None

    # ------------------------------------------------------------- build

    def _config_getter(self):
        def getter(section):
            return config.get_engine(section)
        return getter

    def build(self, descriptor: PipelineDescriptor, log_loading: bool = True) -> Optional[OcrPipeline]:
        def engine_config_getter(section):
            # section may be an engine class' config_entry or name; prefer
            # class-aware resolution via the registry
            for table in (AVAILABLE_UNIFIED, AVAILABLE_DETECTORS, AVAILABLE_RECOGNIZERS):
                for cls in table.values():
                    if (cls.config_entry or cls.name) == section:
                        return self.engine_config(cls)
            return config.get_engine(section)

        return build_pipeline(
            descriptor.detector, descriptor.recognizer, descriptor.unified,
            engine_config_getter, log_loading=log_loading,
            global_settings=self.global_settings,
            pipeline_settings=descriptor.settings,
            pipeline_name=descriptor.name if descriptor.named else '',
            region_detector_name=descriptor.region_detector,
        )

    # ------------------------------------------------------------- lifecycle

    def get(self, name: str, log_loading: bool = True) -> Optional[OcrPipeline]:
        """Return a loaded pipeline, building it lazily when needed."""
        with self._lock:
            pipeline = self._loaded.get(name)
            if pipeline is not None:
                self._lru[name] = time.monotonic()
                return pipeline
        descriptor = self.resolve(name)
        if descriptor is None:
            logger.warning(f'Unknown pipeline "{name}"')
            return None
        pipeline = self.build(descriptor, log_loading=log_loading)
        if pipeline is None or not pipeline.available:
            return None
        with self._lock:
            self._loaded[name] = pipeline
            self._lru[name] = time.monotonic()
            self._evict_locked()
        return pipeline

    def _evict_locked(self):
        cap = config.get_general('pipeline_cache_max') or 0
        if cap <= 0:
            return
        lazy = [name for name in self._loaded if name not in self._preloaded_names]
        while len(lazy) > cap:
            victim = min(lazy, key=lambda n: self._lru.get(n, 0))
            pipeline = self._loaded.get(victim)
            if pipeline is getattr(_state(), 'engine_instances', [None])[getattr(_state(), 'engine_index', 0)] \
                    if getattr(_state(), 'engine_instances', None) else False:
                break  # never evict the active pipeline
            logger.info(f'Evicting lazily loaded pipeline "{victim}" (pipeline_cache_max={cap})')
            for engine in (pipeline.detector, pipeline.recognizer, pipeline.unified):
                unload = getattr(engine, 'unload', None)
                if callable(unload):
                    try:
                        unload()
                    except Exception:
                        pass
            self._loaded.pop(victim, None)
            self._lru.pop(victim, None)
            lazy.remove(victim)

    def preload_names(self) -> List[str]:
        """
        Names to load at launch: the engines= list, or preload-flagged
        sections, or the default set (docs/specs/pipeline-management.md §2).
        """
        engines_setting = config.get_general('engines') or []
        entries: List[str] = []
        if isinstance(engines_setting, str):
            entries = [e.strip() for e in engines_setting.split(',') if e.strip()]
        elif isinstance(engines_setting, list):
            entries = [str(e).strip() for e in engines_setting if str(e).strip()]

        if entries:
            return entries

        flagged = [name for name, section in self.pipeline_sections().items()
                   if section.get('preload')]
        if flagged:
            return sorted(flagged)

        return self._default_set()

    def _default_set(self) -> List[str]:
        """Default preload set: the canonical local pair + unified engines whose deps are importable."""
        from .engines.backends import backend_available
        entries = ['ctd+manga_ocr']
        for name, cls in sorted(AVAILABLE_UNIFIED.items()):
            try:
                if name == 'screenai':
                    continue  # triggers a large download at load; opt-in only
                deps_ok = True
                requirements = getattr(cls, 'requirements', [])
                for req in requirements:
                    root = req.split(';')[0].strip()
                    if ' or ' in root:
                        root = root.split(' or ')[0].strip()
                    module = root.replace('-', '_').replace(' ', '_').split('>=')[0].split('==')[0].split('<')[0].strip()
                    primary = {'google_cloud_vision': 'google.cloud.vision', 'onnxruntime': 'onnxruntime'}.get(module, module)
                    try:
                        __import__(primary)
                    except ImportError:
                        deps_ok = False
                        break
                if not cls.supports_current_platform():
                    deps_ok = False
                if deps_ok:
                    entries.append(name)
            except Exception:
                continue
        return entries

    def preload(self, overrides: Optional[List[str]] = None) -> List[OcrPipeline]:
        """Load launch pipelines; `overrides` replaces the engines= list."""
        names = overrides if overrides is not None else self.preload_names()
        pipelines = []
        for name in names:
            pipeline = self.get(name)
            if pipeline is not None:
                pipelines.append(pipeline)
                self._preloaded_names.append(name)
            else:
                logger.warning(f'Pipeline "{name}" is not available')
        return pipelines

    def loaded(self) -> Dict[str, OcrPipeline]:
        with self._lock:
            return dict(self._loaded)


def _state():
    from .state import state
    return state
