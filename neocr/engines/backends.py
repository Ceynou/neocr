"""
Runtime backend registry (docs/specs/model-backends.md).

Centralizes: backend availability probing, session creation for
file-based backends (onnx) and torch device resolution, plus the
backend preference parsing used by `models.select_spec`. Engines with
custom loading semantics (transformers repos, compound checkpoints) keep
thin adapters but route device/session decisions through here.
"""

import os
from pathlib import Path
from typing import List, Optional

from loguru import logger

from .models import DEFAULT_BACKEND_PREFERENCE

KNOWN_BACKENDS = ('onnx', 'torch', 'transformers')


def backend_available(name: str) -> bool:
    """Whether a backend's dependencies are importable on this platform."""
    try:
        if name == 'onnx':
            import onnxruntime  # noqa: F401
        elif name == 'torch':
            import torch  # noqa: F401
        elif name == 'transformers':
            import torch  # noqa: F401
            import transformers  # noqa: F401
        else:
            return False
    except ImportError:
        return False
    return True


def available_backends() -> List[str]:
    return [b for b in KNOWN_BACKENDS if backend_available(b)]


def parse_preference(raw) -> List[str]:
    """
    Parse a backend_preference setting (comma-separated string or list)
    into a validated order; unknown names are dropped with a warning,
    missing backends are appended from the default order.
    """
    if raw is None:
        return list(DEFAULT_BACKEND_PREFERENCE)
    if isinstance(raw, str):
        entries = [e.strip().lower() for e in raw.split(',') if e.strip()]
    else:
        entries = [str(e).strip().lower() for e in raw]
    order = []
    for entry in entries:
        if entry not in KNOWN_BACKENDS:
            logger.warning(f'Unknown backend "{entry}" in backend_preference, ignoring')
            continue
        if entry not in order:
            order.append(entry)
    for entry in DEFAULT_BACKEND_PREFERENCE:
        if entry not in order:
            order.append(entry)
    return order


# --- CPU sharing ---------------------------------------------------------


def cpu_cores() -> int:
    """Physical cores this process may use: the default thread budget of every stage."""
    import psutil
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    return max(1, min(psutil.cpu_count(logical=False) or allowed, allowed))


class CropPool:
    """Reads the crops of a page side by side.

    A page is many small crops: one crop per core finishes sooner than one crop at a time
    spread over all cores, whose threads mostly wait for each other. Each reader owns its
    pool, so the operating system shares the cores between stages running at the same time
    and a long queue of one stage never blocks another.
    """

    def __init__(self, name: str, threads: int = 0):
        from concurrent.futures import ThreadPoolExecutor
        self.workers = threads or cpu_cores()
        self._executor = ThreadPoolExecutor(self.workers, thread_name_prefix=name)

    def map(self, function, items) -> list:
        items = list(items)
        if len(items) < 2 or self.workers < 2:
            return [function(item) for item in items]
        return list(self._executor.map(function, items))


# --- session helpers -----------------------------------------------------


def onnx_session(path, config: Optional[dict] = None, intra_threads: Optional[int] = None):
    """
    Create an onnxruntime InferenceSession with provider/device selection
    from config (`device`: cuda/cpu/auto). `intra_threads` 0 uses every physical
    core. Threads never spin while idle: a waiting stage would otherwise take CPU
    time from the one that is working.
    """
    import onnxruntime as ort

    config = config or {}
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = intra_threads or cpu_cores()
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
    opts.add_session_config_entry('session.inter_op.allow_spinning', '0')

    device = (config.get('device') or 'auto').lower()
    if config.get('force_cpu', False):
        device = 'cpu'
    providers = ['CPUExecutionProvider']
    if device in ('cuda', 'auto', 'gpu') and 'CUDAExecutionProvider' in ort.get_available_providers():
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


class OnnxNetwork:
    """An ONNX Runtime session as a function: arrays in, a list of arrays out."""

    def __init__(self, path, params, threads=0):
        self.session = onnx_session(path, params, intra_threads=threads)
        self.inputs = self.session.get_inputs()
        self.shape = self.inputs[0].shape

    def __call__(self, *arrays):
        return self.session.run(None, {
            entry.name: array.astype('float16') if entry.type == 'tensor(float16)' else array
            for entry, array in zip(self.inputs, arrays)})


def network(engine, family, params, label, shapes, threads=0, fp16=None, source=None):
    """The model that `params` select as a function: on ONNX Runtime or, with `backend = ncnn`,
    converted for a Vulkan GPU.

    `label` names the conversion and `shapes` are its input shapes (ncnn_convert.from_onnx).
    `source` overrides what selects the file to convert: always the full-precision export.
    """
    from .models import resolve_family
    if params['backend'] != 'ncnn':
        return OnnxNetwork(resolve_family(family, engine, params), params, threads)
    from .ncnn_convert import from_onnx
    path = resolve_family(family, engine, {**params, 'backend': 'onnx', 'precision': 'fp32', **(source or {})})
    return from_onnx(engine, label, path, shapes, params['device'], params['precision'] == 'fp16' if fp16 is None else fp16)


def torch_device(config: Optional[dict] = None) -> str:
    """Resolve 'auto' to cuda > mps > cpu honoring force_cpu."""
    config = config or {}
    if config.get('force_cpu', False):
        return 'cpu'
    if config.get('device') and config['device'] != 'auto':
        return config['device']
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def smart_precision(family, config: Optional[dict] = None, device: str = 'cpu') -> Optional[str]:
    """
    Default precision hook when a backend is selected without an explicit
    precision (docs/specs/model-backends.md §3): int8 on CPU, fp16 on GPU
    when the family offers them, else None (family default order).
    """
    config = config or {}
    if config.get('precision'):
        return config['precision']
    prefer = 'int8' if device == 'cpu' else 'fp16'
    backend = config.get('backend')
    precisions = family.precisions(backend)
    if prefer in precisions:
        return prefer
    return None


def describe_spec(spec) -> str:
    parts = [p for p in (spec.version, spec.size, spec.backend, spec.precision) if p]
    return '/'.join(parts) if parts else spec.label
