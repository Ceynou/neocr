"""Converting models to ncnn, which runs them on any GPU with a Vulkan driver.

`backend = ncnn` in a model's parameters selects it. The first use converts the model's own
files, once, into ~/.cache/neocr/models/ncnn/<engine>/<label>/; `neocr --convert-ncnn` does the
same ahead of time.

Two ways lead to a graph:

* `from_onnx` runs Tencent's pnnx on an ONNX export or a TorchScript trace. ncnn has no batched
  matrix product on the GPU, so attention is moved onto its SDPA layer; it would otherwise
  travel to the CPU and back.
* `Graph` writes the layers directly, for the PyTorch models whose input size varies from
  crop to crop (see ncnn_readers.py).

Weights are written as fp32; `precision = fp16` only changes how the GPU stores them.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
from collections import Counter
from pathlib import Path

import numpy as np
from loguru import logger

from .models import DEFAULT_MODEL_CACHE
from .ncnn_graphs import Session, _parse

FORMAT = 1  # Bump when a conversion changes, so cached graphs are rebuilt.
ROOT = DEFAULT_MODEL_CACHE / 'ncnn'
RESERVE = 3 * 2 ** 30  # Bytes of memory a conversion leaves free.
_building = threading.Lock()


def converted(engine, label, sources, build, options=()):
    """The folder with the graphs `build(folder)` makes from the files `sources`, built on first use."""
    files = [Path(source).resolve() for source in sources]
    stamp = hashlib.sha256(json.dumps([FORMAT, list(options), [
        [file.name, file.stat().st_size, file.stat().st_mtime_ns] for file in files]]).encode()).hexdigest()
    folder = ROOT / engine / label
    manifest = folder / 'neocr.json'
    with _building:
        if manifest.is_file() and json.loads(manifest.read_text(encoding='utf-8')).get('stamp') == stamp:
            return folder
        logger.info(f'Converting {engine} ({label}) to ncnn. This happens once.')
        folder.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f'.{label}-', dir=folder.parent))
        try:
            build(work)
            (work / manifest.name).write_text(json.dumps({'stamp': stamp, 'sources': [str(s) for s in sources]}, indent=1),
                                              encoding='utf-8')
            if folder.exists():
                shutil.rmtree(folder)
            work.rename(folder)
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
    return folder


def from_onnx(engine, label, source, shapes, device='auto', fp16=False):
    """An ONNX or TorchScript file as a callable ncnn network.

    `shapes` lists the input shapes of one call; two such lists make the sizes that differ
    between them variable.
    """
    folder = converted(engine, label, [source], lambda work: run_pnnx(source, work, shapes), [shapes])
    return Session(folder / 'model.param', folder / 'model.bin', device, fp16)


def _limit_memory(pid):
    """Keep a converter within the free memory, less a reserve for the desktop: large models at large
    input sizes can otherwise exhaust it and take the whole computer down. Linux only."""
    import psutil
    if not hasattr(psutil, 'RLIMIT_DATA'):
        return None
    limit = max(psutil.virtual_memory().available - RESERVE, 2 ** 28)
    try:
        psutil.Process(pid).rlimit(psutil.RLIMIT_DATA, (limit, limit))
    except psutil.Error:  # It has already ended.
        return None
    return limit


def run_pnnx(source, folder, shapes):
    try:
        from pnnx import EXEC_PATH
    except ImportError as error:
        raise ImportError('Converting this model needs pnnx: pip install "neocr[ncnn]"') from error
    calls = shapes if isinstance(shapes[0][0], (list, tuple)) else [shapes]
    arguments = [f'inputshape{number if number > 1 else ""}=' + ','.join(str(list(shape)).replace(' ', '') for shape in call)
                 for number, call in enumerate(calls, 1)]
    source = Path(source).resolve()
    with tempfile.TemporaryDirectory(dir=folder) as work:  # pnnx leaves its by-products beside the input.
        model = Path(work) / f'model{".onnx" if source.suffix != ".pt" else ".pt"}'
        try:
            model.symlink_to(source)
        except OSError:
            shutil.copyfile(source, model)
        process = subprocess.Popen([EXEC_PATH, model.name, 'fp16=0', *arguments], cwd=work, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        limit = _limit_memory(process.pid)
        output = process.communicate()[0]
        param, binary = model.with_name('model.ncnn.param'), model.with_name('model.ncnn.bin')
        if process.returncode or not param.is_file():
            allowed = f' It was allowed {limit / 2 ** 30:.1f} GB of memory: a smaller model or input size needs less.' if limit else ''
            raise RuntimeError(f'pnnx could not convert {source}.{allowed}\n{output[-2000:]}')
        write_param(folder / 'model.param', on_gpu(_parse(param)[1]))
        os.replace(binary, folder / 'model.bin')


def on_gpu(layers):
    """Replace what ncnn can only compute on the CPU: every such layer costs two transfers."""
    layers = _without_splits(layers)
    producer = {blob: layer for layer in layers for blob in layer['outputs']}

    def rank(blob):
        layer = producer[blob]
        kind, params = layer['type'], layer['params']
        if kind == 'Reshape':
            return params['6'].count(',') + 1 if '6' in params else sum(key in params for key in ('0', '1', '11', '2'))
        if kind in ('Convolution', 'ConvolutionDepthWise', 'Deconvolution', 'Interp') or (kind == 'Pooling' and params.get('4') != '1'):
            return 3
        return rank(layer['inputs'][0]) if kind in ('Permute', 'Slice', 'BinaryOp', 'Softmax', 'LayerNorm', 'Swish') else 0
    for layer in layers:
        axes = layer['params'].get('-23303', '').split(',')[1:]
        dims = rank(layer['inputs'][0]) if layer['type'] == 'Squeeze' and axes else 0
        if dims:
            gone = {int(axis) % dims for axis in axes}
            kept = [size for axis, size in enumerate({2: 'hw', 3: 'chw', 4: 'cdhw'}[dims]) if axis not in gone]
            layer['type'], layer['params'] = 'Reshape', {'6': '"' + ','.join(f'0{size}' for size in kept[::-1]) + '"'}
    return fuse_attention(layers)


def fuse_attention(layers):
    """softmax(q k * scale) times v -> one SDPA layer.

    Exports keep the keys as (width, positions), YOLO's also the values, and its attention by
    area has the areas as a fourth dimension. SDPA wants (positions, width) and one batch of heads.
    """
    producer = {blob: layer for layer in layers for blob in layer['outputs']}
    users = Counter(blob for layer in layers for blob in layer['inputs'])
    drop, insert = set(), {}
    for softmax in layers:
        if softmax['type'] != 'Softmax':
            continue
        weights, dims = softmax['outputs'][0], int(softmax['params'].get('0', 0)) + 1
        scale, removed, product = '1.0', [softmax], producer[softmax['inputs'][0]]
        if product['type'] == 'BinaryOp' and product['params'].get('0') == '2' and product['params'].get('1') == '1':
            scale, removed = product['params']['2'], removed + [product]
            product = producer[product['inputs'][0]]
        last = next((layer for layer in layers if weights in layer['inputs']), None)
        if (last is None or product['type'] != 'MatMul' or last['type'] != 'MatMul' or dims not in (3, 4)
                or product['params'].get('0', '0') != '0'
                or any(users[blob] != 1 for layer in removed + [product] for blob in layer['outputs'])):
            continue
        turned = last['params'].get('0', '0') == '1'  # v times the transposed weights: v and the result lie on their side.
        if last['inputs'][int(turned)] != weights:
            continue
        name, (query, key), value = last['name'], product['inputs'], last['inputs'][int(not turned)]

        def layer(kind, suffix, inputs, output=None, **params):
            return {'type': kind, 'name': f'{name}_{suffix}', 'inputs': inputs, 'outputs': [output or f'{name}_{suffix}'],
                    'params': {key[1:]: str(text) for key, text in params.items()}}
        fused, heads, result = [], [], last['outputs'][0]
        for part, blob in (('q', query), ('k', key), ('v', value)):
            if part == 'k' or part == 'v' and turned:
                fused.append(layer('Permute', f'{part}t', [blob], _0=1))
                blob = f'{name}_{part}t'
            if dims == 4:
                fused.append(layer('Reshape', f'{part}3', [blob], _0=0, _1=0, _2=-1))
                blob = f'{name}_{part}3'
            heads.append(blob)
        steps = [('SDPA', 'y', {'_5': 0, '_6': scale})] + [('Permute', 'yt', {'_0': 1})] * turned
        steps += [('Reshape', 'y4', {'_6': '"0w,0h,1d,1c"'})] * (dims == 4)
        blobs = heads
        for number, (kind, suffix, params) in enumerate(steps, 1):
            fused.append(layer(kind, suffix, blobs + [value] * (suffix == 'y4'),
                               result if number == len(steps) else None, **params))
            blobs = [f'{name}_{suffix}']
        insert[id(last)] = fused
        drop.update(id(gone) for gone in removed + [product])
    out = []
    for item in layers:
        if id(item) not in drop:
            out.extend(insert.get(id(item), [item]))
    return out


def _without_splits(layers):
    used = {blob for layer in layers for blob in layer['inputs']}
    origin, out = {}, []
    for layer in layers:
        inputs = [origin.get(blob, blob) for blob in layer['inputs']]
        if layer['type'] == 'Split':
            origin.update(dict.fromkeys(layer['outputs'], inputs[0]))
            # A copy nobody reads is an output of the network and keeps its name.
            out += [{'type': 'Noop', 'name': f'{blob}_out', 'inputs': inputs, 'outputs': [blob], 'params': {}}
                    for blob in layer['outputs'] if blob not in used]
        else:
            out.append(dict(layer, inputs=inputs))
    return out


def write_param(path, layers):
    """Write layers in ncnn's text format. Every blob feeds one layer, so a Split copies those used by more."""
    layers = _without_splits(layers)
    users, taken, rows, blobs = Counter(blob for layer in layers for blob in layer['inputs']), Counter(), [], 0
    for layer in layers:
        inputs = []
        for blob in layer['inputs']:
            inputs.append(f'{blob}_use{taken[blob]}' if users[blob] > 1 else blob)
            taken[blob] += 1
        rows.append((layer['type'], layer['name'], inputs, layer['outputs'], layer['params']))
        rows.extend(('Split', f'{blob}_split', [blob], [f'{blob}_use{i}' for i in range(users[blob])], {})
                    for blob in layer['outputs'] if users[blob] > 1)
    blobs = sum(len(outputs) for _, _, _, outputs, _ in rows)
    lines = ['7767517', f'{len(rows)} {blobs}']
    for kind, name, inputs, outputs, params in rows:
        settings = ' '.join(f'{key}={value}' for key, value in params.items())
        lines.append(f'{kind:<16} {name:<24} {len(inputs)} {len(outputs)} {" ".join([*inputs, *outputs])} {settings}'.rstrip())
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


class Graph:
    """An ncnn network written layer by layer.

    Methods take and return blob names. Sequences are (positions, width) matrices and maps
    are (channels, height, width); there is no batch dimension.
    """

    def __init__(self):
        self.layers, self.arrays = [], []

    def add(self, kind, inputs=(), params=None, weights=(), outputs=1, name=None):
        """Append a layer. `weights` are arrays in the order the layer reads them, `(array, True)`
        for the ones that start with ncnn's four-byte storage tag."""
        name = name or f'{kind.lower()}{len(self.layers)}'
        blobs = [name] if outputs == 1 else [f'{name}_{i}' for i in range(outputs)]
        self.layers.append({'type': kind, 'name': name, 'inputs': [inputs] if isinstance(inputs, str) else list(inputs),
                            'outputs': blobs, 'params': params or {}})
        self.arrays += [item if isinstance(item, tuple) else (item, False) for item in weights]
        return name if outputs == 1 else blobs

    def save(self, folder, name='model'):
        with open(Path(folder) / f'{name}.bin', 'wb') as out:
            for array, tagged in self.arrays:
                if tagged:
                    out.write(b'\0\0\0\0')
                out.write(np.ascontiguousarray(array, np.float32).data)
        write_param(Path(folder) / f'{name}.param', self.layers)

    # --- inputs, outputs, constants

    def input(self, name):
        return self.add('Input', name=name)

    def output(self, blob, name):
        return self.add('Noop', [blob], name=name)

    def constant(self, array):
        """A (rows, columns) or (channels, height, width) array."""
        keys = ('0', '1') if array.ndim == 2 else ('0', '1', '2')
        return self.add('MemoryData', params=dict(zip(keys, array.shape[::-1])), weights=[array])

    # --- arithmetic

    def binary(self, a, b, operation):
        if isinstance(b, str):
            return self.add('BinaryOp', [a, b], {'0': operation})
        return self.add('BinaryOp', [a], {'0': operation, '1': 1, '2': f'{float(b):.9g}'})

    def plus(self, a, b):
        return self.binary(a, b, 0)

    def times(self, a, b):
        return self.binary(a, b, 2)

    def product(self, a, b):
        """Matrix product of two computed matrices."""
        return self.add('Gemm', [a, b], {'0': '1.0', '1': '1.0', '2': 0, '3': 0})

    def combine(self, matrix, rows):
        """A constant matrix times a computed one: weighted sums of its rows."""
        return self.add('Gemm', [rows], {'0': '1.0', '1': '1.0', '2': 0, '3': 0, '4': 1, '7': matrix.shape[0],
                                         '9': matrix.shape[1]}, [(matrix, True)])

    # --- layers

    def linear(self, x, weight, bias=None):
        width, inputs = weight.shape
        params = {'0': '1.0', '1': '1.0', '2': 0, '3': 1, '4': 0, '5': 1, '6': int(bias is not None), '7': 0,
                  '8': width, '9': inputs, **({} if bias is None else {'10': 4})}
        return self.add('Gemm', [x], params, [(weight, True)] + ([] if bias is None else [(bias, True)]))

    def norm(self, x, weight, bias=None, eps=1e-6):
        """LayerNorm over the last dimension, or RMSNorm without a bias."""
        return self.add('RMSNorm' if bias is None else 'LayerNorm', [x], {'0': weight.shape[0], '1': f'{eps:.9g}', '2': 1},
                        [weight] if bias is None else [weight, bias])

    def gelu(self, x, tanh=False):
        return self.add('GELU', [x], {'0': int(tanh)})

    def silu(self, x):
        return self.add('Swish', [x])

    def sigmoid(self, x):
        return self.add('Sigmoid', [x])

    def reshape(self, x, *shape, reference=()):
        """`shape` from the last dimension to the first. Numbers, or text in ncnn's shape expressions, where
        `0w` is the width of `x` and `1h` the height of the first reference blob."""
        if any(isinstance(size, str) for size in shape):
            return self.add('Reshape', [x, *reference], {'6': '"' + ','.join(map(str, shape)) + '"'})
        return self.add('Reshape', [x], dict(zip({1: '0', 2: '01', 3: '012'}[len(shape)], shape)))

    def permute(self, x, order):
        return self.add('Permute', [x], {'0': order})

    def concat(self, blobs, axis=0):
        return self.add('Concat', blobs, {'0': axis})

    def heads(self, x, count, width):
        """(positions, count x width) -> (count, positions, width)."""
        return self.permute(self.reshape(x, width, count, -1), 2)

    def attention(self, q, k, v, width, mask=None, rotate=None):
        """Scaled dot-product attention of (heads, positions, width) blobs -> (positions, heads x width)."""
        if rotate:
            q, k = (self.add('RotaryEmbed', [part, *rotate], {'0': 0}) for part in (q, k))
        y = self.add('SDPA', [q, k, v] + ([mask] if mask else []), {'5': int(mask is not None), '6': 0})
        return self.reshape(self.permute(y, 2), width, -1)

    def conv(self, x, weight, bias=None, stride=1, padding=0, dilation=1):
        """Convolution with a torch-shaped weight; depthwise when it has one input channel per group."""
        outputs, inputs, height, width = weight.shape
        params = {'0': outputs, '1': width, '11': height, '2': dilation, '3': stride, '4': padding,
                  '5': int(bias is not None), '6': weight.size}
        return self.add('Convolution', [x], params, [(weight, True)] + ([] if bias is None else [bias]))

    def depthwise(self, x, weight, bias=None, padding=0, dilation=1):
        channels, _, height, width = weight.shape
        params = {'0': channels, '1': width, '11': height, '2': dilation, '4': padding,
                  '5': int(bias is not None), '6': weight.size, '7': channels}
        return self.add('ConvolutionDepthWise', [x], params, [(weight, True)] + ([] if bias is None else [bias]))
