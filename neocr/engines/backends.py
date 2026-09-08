"""
Runtime backend registry (docs/specs/model-backends.md).

Centralizes: backend availability probing, session creation for
file-based backends (onnx, tflite) and torch device resolution, plus the
backend preference parsing used by `models.select_spec`. Engines with
custom loading semantics (transformers repos, compound checkpoints) keep
thin adapters but route device/session decisions through here.
"""

from pathlib import Path
from typing import List, Optional

from loguru import logger

from .models import DEFAULT_BACKEND_PREFERENCE

KNOWN_BACKENDS = ('onnx', 'torch', 'transformers', 'tflite')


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
        elif name == 'tflite':
            try:
                from ai_edge_litert.interpreter import Interpreter  # noqa: F401
            except ImportError:
                try:
                    from tflite_runtime.interpreter import Interpreter  # noqa: F401
                except ImportError:
                    from tensorflow.lite.python.interpreter import Interpreter  # noqa: F401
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


# --- session helpers -----------------------------------------------------


def onnx_session(path, config: Optional[dict] = None, intra_threads: Optional[int] = None):
    """
    Create an onnxruntime InferenceSession with provider/device selection
    from config (`device`: cuda/cpu/auto).
    """
    import onnxruntime as ort

    config = config or {}
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_threads is not None:
        opts.intra_op_num_threads = intra_threads
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        opts.add_session_config_entry('session.inter_op.allow_spinning', '0')

    device = (config.get('device') or 'auto').lower()
    if config.get('force_cpu', False):
        device = 'cpu'
    providers = ['CPUExecutionProvider']
    if device in ('cuda', 'auto', 'gpu') and 'CUDAExecutionProvider' in ort.get_available_providers():
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


def tflite_interpreter(path, config: Optional[dict] = None, num_threads: Optional[int] = None):
    """
    Create an interpreter via LiteRT, tflite_runtime, or full TensorFlow.
    """
    config = config or {}
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter
    kwargs = {'model_path': str(path)}
    threads = num_threads or int(config.get('num_threads', 4) or 4)
    if threads:
        kwargs['num_threads'] = threads
    return Interpreter(**kwargs)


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
    parts = [p for p in (spec.size, spec.backend, spec.precision) if p]
    return '/'.join(parts) if parts else spec.label
