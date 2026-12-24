"""Vision encoders of the PyTorch readers as ncnn graphs.

Most of a reader's time goes into its encoder. It runs here on a Vulkan GPU, one crop at a
time and therefore without padding; the small text decoder stays in PyTorch on the CPU. Each
encoder replaces the network's own and returns the same padded batch.
"""

import numpy as np
import torch
import torch.nn.functional as F

from .ncnn_convert import Graph, converted
from .ncnn_graphs import Session

CLOSED = -1e4  # Attention bias of a masked key; ncnn needs finite values.


def _session(engine, label, source, params, build):
    precision = params['precision']
    if precision == 'bf16':
        raise ValueError('backend = ncnn stores numbers as fp32 or fp16, not bf16')
    folder = converted(engine, label, [source], lambda work: build().save(work))
    return Session(folder / 'model.param', folder / 'model.bin', params['device'], precision == 'fp16')


def _numpy(tensor):
    return None if tensor is None else tensor.detach().float().cpu().numpy()


def _padded(parts, length):
    """[(positions, width)] -> (crops, length, width)."""
    return torch.stack([F.pad(torch.from_numpy(part), (0, 0, 0, length - len(part))) for part in parts])


def _attention(g, x, project, heads, rotate=None, mask=None):
    """Self-attention of (positions, width); `project` holds the q, k, v (weight, bias) pairs."""
    width = project[0][0].shape[0]
    return g.attention(*(g.heads(g.linear(x, *pair), heads, width // heads) for pair in project), width,
                       mask=mask, rotate=rotate)


class ArEncoder:
    """Stands in for ArNet.memories."""

    def __init__(self, engine, source, params, net):
        self.net, self.layers = net, net.decoder_layers
        self.session = _session(engine, 'encoder', source, params, self._graph)

    def _graph(self):
        net, g = self.net, Graph()

        def pair(name):
            return _numpy(net.w[f'{name}.weight']), _numpy(net.w.get(f'{name}.bias'))

        def norm(x, name, eps=1e-6):
            return g.norm(x, _numpy(net.w[f'{name}.weight']), eps=eps)
        patches, cos, sin, place = (g.input(name) for name in ('patches', 'cos', 'sin', 'place'))
        vit, embed = 'encoder.vit.', 'encoder.vit.patch_embed.patchifier.'
        weight, bias = pair(embed + 'proj')
        x = norm(g.linear(patches, weight.reshape(len(weight), -1), bias), embed + 'norm', net.eps)
        states = [x]
        for i in range(net.layers):
            block = f'{vit}blocks.{i}.'
            weight, bias = pair(block + 'attn.qkv')
            parts = list(zip(np.split(weight, 3), np.split(bias, 3) if bias is not None else [None] * 3))
            y = _attention(g, norm(x, block + 'norm1', net.eps), parts, net.heads, (cos, sin))
            x = g.plus(x, g.linear(y, *pair(block + 'attn.proj')))
            y = norm(x, block + 'norm2', net.eps)
            y = g.times(g.silu(g.linear(y, *pair(block + 'mlp.fc1'))), g.linear(y, *pair(block + 'mlp.fc3')))
            x = g.plus(x, g.linear(y, *pair(block + 'mlp.fc2')))
            states.append(x)
        base = norm(norm(x, vit + 'post_trunk_norm', net.eps), 'memory.bridge.0')
        base = g.linear(g.gelu(g.linear(base, *pair('memory.bridge.1'))), *pair('memory.bridge.3'))
        base = g.plus(norm(base, 'memory.bridge.4'), g.linear(place, *pair('memory.pos')))
        depths = _numpy(net.w['memory.depth_logits'].softmax(-1))
        states = [norm(state, f'memory.norms.{i}') for i, state in enumerate(states[:-1])]
        for layer in range(self.layers):
            fused = None
            for share, state in zip(depths[layer], states):
                part = g.times(state, share)
                fused = part if fused is None else g.plus(fused, part)
            weight, bias = pair('memory.wo')
            gamma = np.broadcast_to(_numpy(net.w['memory.gamma'])[layer], len(weight))
            extra = g.linear(fused, weight * gamma[:, None], None if bias is None else bias * gamma)
            g.output(g.plus(base, extra), f'memory{layer:02}')
        return g

    def __call__(self, patches, valid, rows, columns, height, width):
        cos, sin = self.net.angles(rows, columns)
        place = self.net.places(rows, columns, height, width)
        layers = [[] for _ in range(self.layers)]
        for i, count in enumerate(valid.sum(1).tolist()):
            out = self.session(*(part[i:i + 1, :count].numpy() for part in (patches, cos, sin, place)))
            for layer, memory in zip(layers, out):
                layer.append(memory[0])
        return [_padded(layer, valid.shape[1]) for layer in layers]


class HayaiEncoder:
    """Stands in for HayaiNet.encode."""

    def __init__(self, engine, source, params, net):
        self.net = net
        self.session = _session(engine, 'encoder', source, params, self._graph)

    def _graph(self):
        from .recognizers._hayai import PROJECTOR, VISION
        net, g = self.net, Graph()

        def pair(name):
            return _numpy(net.w[f'{name}.weight']), _numpy(net.w.get(f'{name}.bias'))

        def layer_norm(x, name, eps=1e-6):
            return g.norm(x, *pair(name), eps)

        def norm(x, name):
            return g.norm(x, _numpy(net.w[f'{name}.weight']))
        pixels, positions, mean, cells, flow, grid = (
            g.input(name) for name in ('pixels', 'positions', 'mean', 'cells', 'flow', 'grid'))
        x = g.plus(g.linear(pixels, *pair(VISION + 'embeddings.patch_embedding')), positions)
        fused = []
        for i in range(net.vision_layers):
            part = g.linear(norm(g.product(mean, x), f'decoder.depth_fusion.norms.{i}'), *pair('decoder.depth_fusion.wo'))
            fused.append(g.reshape(part, -1, 1))
            block = f'{VISION}encoder.layers.{i}.'
            y = _attention(g, layer_norm(x, block + 'layer_norm1'),
                           [pair(f'{block}self_attn.{part}_proj') for part in 'qkv'], 12)
            x = g.plus(x, g.linear(y, *pair(block + 'self_attn.out_proj')))
            y = g.gelu(g.linear(layer_norm(x, block + 'layer_norm2'), *pair(block + 'mlp.fc1')), tanh=True)
            x = g.plus(x, g.linear(y, *pair(block + 'mlp.fc2')))
        g.output(g.combine(_numpy(net.alpha), g.concat(fused)), 'fused')
        x = g.product(cells, layer_norm(x, VISION + 'post_layernorm'))
        x = g.reshape(g.permute(g.reshape(x, 768, 4, -1), 1), 4 * 768, -1)
        x = g.linear(layer_norm(x, PROJECTOR + 'norm', 1e-5), *pair(PROJECTOR + 'mlp.0'))
        x = g.linear(g.gelu(x), *pair(PROJECTOR + 'mlp.2'))
        weight = _numpy(net.w[PROJECTOR + 'dw_weight'])
        width = weight.shape[1]
        y = g.reshape(g.permute(x, 1), '1w', '1h', '0h', reference=[grid])
        y = g.add('Padding', [y], {'0': 1, '1': 1, '2': 1, '3': 1, '4': 1})
        y = g.depthwise(y, weight.T.reshape(width, 1, 3, 3), _numpy(net.w[PROJECTOR + 'dw_bias']).reshape(-1))
        x = g.plus(x, g.permute(g.reshape(y, -1, width), 1))
        flow_name = PROJECTOR + 'causal_flow.'
        weight, bias = pair(flow_name + 'wqkv')
        parts = list(zip(np.split(weight, 3), np.split(bias, 3) if bias is not None else [None] * 3))
        y = _attention(g, norm(x, flow_name + 'norm'), parts, 8, mask=g.reshape(flow, '0w', '0w', -1))
        weight, bias = pair(flow_name + 'wo')
        gate = np.broadcast_to(_numpy(net.w[flow_name + 'flow_gate']).reshape(-1), len(weight))
        x = g.plus(x, g.linear(y, weight * gate[:, None], None if bias is None else bias * gate))
        g.output(norm(x, PROJECTOR + 'out_norm'), 'tokens')
        return g

    def __call__(self, pixels, grids, cells, neighbours, flow):
        tokens, fused = [], []
        for i, (rows, columns) in enumerate(grids):
            count, shape = rows * columns, ((rows + 1) // 2, (columns + 1) // 2)
            length = shape[0] * shape[1]
            under = cells[i, :, :length].numpy()  # (4, cells): the patches under each cell
            gather = np.zeros((4 * length, count), np.float32)
            gather[np.arange(4 * length), under.T.reshape(-1)] = 1
            mask = np.where(flow[i, :, :length, :length].numpy(), 0, CLOSED).reshape(-1, length)
            inputs = (pixels[i, :count].numpy(), self.net.position(rows, columns).numpy(),
                      gather.reshape(length, 4, count).mean(1), gather, mask, np.zeros(shape, np.float32))
            mixed, seen = self.session(*(array[None] for array in inputs))
            tokens.append(seen[0])
            fused.append(torch.from_numpy(mixed[0]).unflatten(-1, (length, -1)))
        length = cells.shape[2]
        return _padded(tokens, length), torch.stack(
            [F.pad(part, (0, 0, 0, length - part.shape[1])) for part in fused], 1)
