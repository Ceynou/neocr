"""Running ncnn graphs from Python: param files, devices, networks and extraction."""

from pathlib import Path

import numpy as np


def _parse(path):
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    if lines[0].strip() != '7767517':
        raise ValueError(f'{path} is not an ncnn param file')
    layers = []
    for line in lines[2:]:
        if not line.strip():
            continue
        tokens = line.split()
        kind, name, n_in, n_out = tokens[0], tokens[1], int(tokens[2]), int(tokens[3])
        inputs, outputs = tokens[4:4 + n_in], tokens[4 + n_in:4 + n_in + n_out]
        params = dict(token.split('=', 1) for token in tokens[4 + n_in + n_out:])
        layers.append({'type': kind, 'name': name, 'inputs': inputs, 'outputs': outputs, 'params': params})
    return lines[1].strip(), layers


class Session:
    """A converted graph as a function: arrays with a batch of one in, a list of such arrays out."""

    def __init__(self, param, binary, device='auto', fp16=False):
        layers = _parse(param)[1]
        self.inputs = [blob for layer in layers if layer['type'] == 'Input' for blob in layer['outputs']]
        used = {blob for layer in layers for blob in layer['inputs']}
        self.outputs = sorted(blob for layer in layers for blob in layer['outputs'] if blob not in used)
        vulkan, index = vulkan_device(device)
        self.net = load_net(param, binary, vulkan, index, fp16)

    def __call__(self, *arrays):
        result = run(self.net, {name: array[0] for name, array in zip(self.inputs, arrays)}, self.outputs)
        return [np.array(result[name])[None] for name in self.outputs]


def backend_params(native, precision=True):
    """The parameters that let a model run on ncnn instead of its `native` runtime."""
    from ..pipeline.base import Choice, Param
    chosen = [Param('backend', choices=Choice([native, 'ncnn']), default=native,
                    help='ncnn runs the model on any GPU with a Vulkan driver, AMD and Intel included. The first use '
                         'converts the model once; `neocr --convert-ncnn` does it ahead of time. '
                         'Needs pip install "neocr[ncnn]".')]
    if precision:
        chosen.append(Param('precision', choices=Choice(['fp32', 'fp16']), default='fp32',
                            help='ncnn only. fp32 reproduces the original; fp16 is up to twice as fast on many GPUs '
                                 'and can move a box by a pixel.'))
    return chosen


def vulkan_device(spec):
    """'auto', 'vulkan' or 'vulkan:N' -> (True, device index).

    ncnn always runs on Vulkan here: 20261020's CPU RMSNorm segfaults (x86, AVX2), which would
    end the whole process, and the original runtimes are faster on a CPU.
    """
    try:
        import ncnn
    except ImportError as error:
        raise ImportError('backend = ncnn needs ncnn: pip install "neocr[ncnn]"') from error
    spec = (spec or 'auto').lower()
    if not (spec == 'auto' or spec == 'vulkan' or spec.startswith('vulkan:')):
        raise ValueError(f'Unsupported ncnn device {spec!r}: use auto, vulkan or vulkan:N. '
                         "On a CPU, use the model's own backend.")
    index = int(spec.split(':', 1)[1]) if ':' in spec else 0
    count = ncnn.get_gpu_count()
    if index >= count:
        raise RuntimeError(f'No Vulkan device {index}: ncnn sees {count}. These graphs need a GPU with a Vulkan driver.')
    return True, index


def load_net(param, binary, vulkan, device, fp16=False, threads=1):
    import ncnn
    net = ncnn.Net()
    net.opt.use_vulkan_compute = vulkan
    if vulkan:
        net.set_vulkan_device(device)
    for option in ('use_fp16_packed', 'use_fp16_storage'):
        setattr(net.opt, option, fp16)
    net.opt.use_fp16_arithmetic = False
    net.opt.use_bf16_storage = False
    net.opt.lightmode = True
    net.opt.num_threads = threads
    if net.load_param(str(param)) != 0 or net.load_model(str(binary)) != 0:
        raise RuntimeError(f'ncnn cannot load {param}')
    return net


def run(net, inputs, outputs):
    """One extractor pass: numpy or ncnn.Mat inputs -> {name: ncnn.Mat}."""
    import ncnn
    # A Mat made from an array only points to it: the arrays must outlive the extraction.
    arrays = {name: np.ascontiguousarray(value, dtype=np.float32)
              for name, value in inputs.items() if isinstance(value, np.ndarray)}
    extractor = net.create_extractor()
    for name, value in inputs.items():
        extractor.input(name, ncnn.Mat(arrays[name]) if name in arrays else value)
    result = {}
    for name in outputs:
        code, value = extractor.extract(name)
        if code != 0:
            raise RuntimeError(f'ncnn could not compute {name} ({code})')
        result[name] = value
    return result
