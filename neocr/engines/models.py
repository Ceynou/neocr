"""
Model weight management for engines.

Handles fetching model files from the HuggingFace Hub (honoring the shared
HF cache) or from direct URLs, with support for multiple variants
(safetensors, onnx, tflite, pt, ...) and sizes. Engines describe their
models declaratively with `ModelSpec`s and resolve them to local paths at
init time; downloads require explicit permission.
"""

import os
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

DEFAULT_MODEL_CACHE = Path.home() / '.cache' / 'neocr' / 'models'

# Default backend preference (docs/specs/model-backends.md §3)
DEFAULT_BACKEND_PREFERENCE = ['onnx', 'torch', 'transformers', 'tflite']


@dataclass
class ModelSpec:
    """A single downloadable model file."""
    filename: str
    # HuggingFace repository, e.g. "kha-white/manga-ocr-base"
    repo_id: Optional[str] = None
    # Direct URL alternative (e.g. GitHub release asset)
    url: Optional[str] = None
    # Human readable variant label (e.g. "onnx", "tflite-int8", "yolo12s")
    variant: str = ''
    # Size label for models shipped in multiple sizes
    size: str = ''
    # Runtime backend: 'torch' | 'transformers' | 'onnx' | 'tflite'
    backend: str = ''
    # Precision label: 'fp32' | 'fp16' | 'int8' ('' when not applicable)
    precision: str = ''
    # Optional revision/commit for HF repos
    revision: Optional[str] = None

    @property
    def label(self) -> str:
        parts = [self.size, self.variant] if self.size and self.variant else [self.size or self.variant]
        return ' '.join(p for p in parts if p) or self.filename

    def matches(self, backend: Optional[str] = None, precision: Optional[str] = None,
                size: Optional[str] = None, variant: Optional[str] = None) -> bool:
        if backend and self.backend and self.backend != backend:
            return False
        if precision and self.precision and self.precision != precision:
            return False
        if size and self.size != size:
            return False
        if variant and self.variant != variant:
            return False
        return True


@dataclass
class ModelFamily:
    """
    A named family of model files (one engine can own several), e.g. all
    size variants of AnimeText_yolo or all onnx/tflite exports of a
    detector.
    """
    name: str
    specs: List[ModelSpec] = field(default_factory=list)

    def default(self) -> ModelSpec:
        return self.specs[0]

    def by_variant(self, variant: str) -> Optional[ModelSpec]:
        for spec in self.specs:
            if spec.variant == variant:
                return spec
        return None

    def by_size(self, size: str) -> Optional[ModelSpec]:
        for spec in self.specs:
            if spec.size == size:
                return spec
        return None

    def by_backend(self, backend: str, precision: Optional[str] = None,
                   size: Optional[str] = None) -> Optional[ModelSpec]:
        for spec in self.specs:
            if spec.backend == backend and (precision is None or spec.precision == precision) \
                    and (size is None or spec.size == size):
                return spec
        return None

    def backends(self) -> List[str]:
        seen = []
        for spec in self.specs:
            if spec.backend and spec.backend not in seen:
                seen.append(spec.backend)
        return seen

    def precisions(self, backend: Optional[str] = None) -> List[str]:
        return [s.precision for s in self.specs
                if s.precision and (backend is None or s.backend == backend)]

    def variants(self) -> List[str]:
        return [s.variant for s in self.specs if s.variant]

    def sizes(self) -> List[str]:
        return [s.size for s in self.specs if s.size]


def _download_direct(url: str, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f'Downloading model from {url} to {destination}')
    tmp = destination.with_suffix(destination.suffix + '.part')
    try:
        urllib.request.urlretrieve(url, str(tmp))
        tmp.rename(destination)
    except Exception as e:
        if tmp.exists():
            tmp.unlink()
        raise e


def _hf_download(spec: ModelSpec, offline=False) -> Path:
    from huggingface_hub import hf_hub_download
    kwargs = {'repo_id': spec.repo_id, 'filename': spec.filename}
    if spec.revision:
        kwargs['revision'] = spec.revision
    try:
        path = hf_hub_download(**kwargs, local_files_only=True)
    except Exception:
        if offline or downloads_disabled():
            raise FileNotFoundError(f'Model asset is not cached: {spec.repo_id}/{spec.filename}. Enable downloads explicitly or provide model_path.')
        path = hf_hub_download(**kwargs)
    return Path(path)


def downloads_disabled(config=None):
    return (bool((config or {}).get('offline')) or os.environ.get('NEOCR_ALLOW_MODEL_DOWNLOADS') != '1'
            or os.environ.get('HF_HUB_OFFLINE', '0').lower() in ('1', 'true'))


def resolve_asset(repo_id, filename, config=None, engine_name=''):
    config = dict(config or {})
    directory = config.get('model_path')
    if directory:
        path = Path(directory).expanduser()
        candidate = path / filename if path.is_dir() else path
        if not candidate.is_file():
            raise FileNotFoundError(f'Missing model asset: {candidate}')
        return candidate
    spec = ModelSpec(filename=filename, repo_id=config.get('repo_id') or repo_id,
                     revision=config.get('revision'))
    return resolve_model(spec, engine_name, offline=downloads_disabled(config))


def resolve_repository(repo_id, config=None):
    """Return a cached repository directory for multi-file Transformers loaders."""
    from huggingface_hub import snapshot_download
    config = dict(config or {})
    source = config.get('model_path') or config.get('repo_id') or repo_id
    if Path(source).expanduser().is_dir():
        return str(Path(source).expanduser())
    if config.get('model_path'):
        raise FileNotFoundError(f'Configured model repository does not exist: {source}')
    return snapshot_download(source, revision=config.get('revision'), local_files_only=downloads_disabled(config))


def resolve_model(spec: ModelSpec, engine_name: str = '', cache_dir: Optional[Path] = None, *, offline=False) -> Path:
    """
    Resolve a ModelSpec locally; download only with explicit permission.

    Order: HuggingFace hub cache/download when repo_id is set (the standard
    HF cache under ~/.cache/huggingface is shared and reused), otherwise a
    direct URL download into the neocr model cache.
    """
    if spec.repo_id:
        try:
            return _hf_download(spec, offline=offline)
        except ImportError:
            logger.warning('huggingface_hub not available, falling back to direct URL if provided')
        except Exception as e:
            if not spec.url:
                raise e
            logger.warning(f'HuggingFace download failed ({e}), trying direct URL')

    if spec.url:
        base = Path(cache_dir) if cache_dir else DEFAULT_MODEL_CACHE
        destination = base / (engine_name or 'shared') / spec.filename
        if not destination.exists():
            if offline or downloads_disabled():
                raise FileNotFoundError(f'Model asset is not cached: {destination}')
            _download_direct(spec.url, destination)
        return destination

    raise ValueError(f'ModelSpec needs a repo_id or url: {spec}')


def select_spec(family: ModelFamily, engine_name: str, config: Optional[Dict] = None,
                preference: Optional[List[str]] = None,
                available_backends: Optional[List[str]] = None) -> ModelSpec:
    """
    Select a ModelSpec per docs/specs/model-backends.md §3.

    Priority: explicit variant/size/backend+precision params → per-model
    backend override → global backend preference order → family default.
    `available_backends` filters backends importable on this platform
    (None = no filtering).
    """
    config = config or {}

    selection = {key: config[key] for key in ('variant', 'size', 'backend', 'precision') if config.get(key)}
    candidates = [spec for spec in family.specs if all(getattr(spec, key) == value for key, value in selection.items())]
    if not candidates:
        raise ValueError(f'No model matches {selection} for {engine_name}')
    for candidate in (preference or DEFAULT_BACKEND_PREFERENCE):
        for spec in candidates:
            if spec.backend == candidate:
                if available_backends is not None and candidate not in available_backends:
                    continue
                return spec

    # Missing runtimes must not substitute a different requested checkpoint.
    return candidates[0]


def resolve_family(family: ModelFamily, engine_name: str, config: Optional[Dict] = None, cache_dir: Optional[Path] = None,
                   preference: Optional[List[str]] = None) -> Path:
    """
    Resolve a ModelFamily using per-engine config overrides.

    Supported config keys: `variant`, `size`, `backend`, `precision`,
    `model_path` (explicit local path override, skipping downloads
    entirely). Spec selection follows docs/specs/model-backends.md §3.
    """
    config = config or {}
    spec = select_spec(family, engine_name, config, preference=preference)
    explicit = config.get('model_path')
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_dir():
            path = path / spec.filename
        if path.is_file():
            return path
        raise FileNotFoundError(f'Configured model_path does not exist: {path}')

    overrides = {key: config[key] for key in ('repo_id', 'url', 'filename', 'revision') if config.get(key)}
    if 'url' in overrides and 'repo_id' not in overrides:
        overrides['repo_id'] = None
    spec = replace(spec, **overrides)
    return resolve_model(spec, engine_name=engine_name, cache_dir=cache_dir, offline=downloads_disabled(config))


def selected_spec(family: ModelFamily, engine_name: str, config: Optional[Dict] = None,
                  preference: Optional[List[str]] = None) -> ModelSpec:
    """Resolve which ModelSpec a config selects, without downloading."""
    config = config or {}
    return select_spec(family, engine_name, config, preference=preference)


def resolve_with_legacy_dir(family: ModelFamily, engine_name: str, config: Optional[Dict] = None, legacy_dir: Optional[Path] = None, cache_dir: Optional[Path] = None) -> Path:
    """
    Like resolve_family, but first checks a legacy directory for the model
    file (e.g. ~/.config/ndlocr_lite for models downloaded by a previous
    neocr version) to avoid re-downloading.
    """
    config = config or {}
    if any(config.get(key) for key in ('model_path', 'repo_id', 'url', 'revision', 'filename')):
        return resolve_family(family, engine_name, config, cache_dir)
    spec = select_spec(family, engine_name, config)

    if legacy_dir and spec.filename:
        legacy_candidate = Path(legacy_dir) / spec.filename
        if legacy_candidate.exists():
            return legacy_candidate

    return resolve_family(family, engine_name=engine_name, config=config, cache_dir=cache_dir)


def log_model_resolved(engine_name: str, label: str, path: Path):
    try:
        size_mb = path.stat().st_size / (1024 * 1024)
        logger.info(f'{engine_name}: using model {label} ({size_mb:.1f} MB) from {path}')
    except OSError:
        logger.info(f'{engine_name}: using model {label} from {path}')


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def device_preference(config: Optional[Dict] = None, force_cpu_key: str = 'force_cpu') -> str:
    """
    Pick the best available torch device, honoring a `force_cpu` config
    flag. Returns 'cuda', 'mps' or 'cpu'. Import of torch is lazy.
    """
    config = config or {}
    if config.get(force_cpu_key, False):
        return 'cpu'
    if config.get('device') and config['device'] != 'auto':
        return str(config['device'])
    try:
        import torch
    except ImportError:
        return 'cpu'
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def onnx_providers(config: Optional[Dict] = None) -> List[str]:
    """Build an onnxruntime provider list from a config (device: cuda/cpu)."""
    config = config or {}
    try:
        import onnxruntime as ort
    except ImportError:
        return []
    if config.get('device') == 'cuda':
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']
    return ['CPUExecutionProvider']
