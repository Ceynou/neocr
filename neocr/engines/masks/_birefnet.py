"""Inference network of manga-text-mask-birefnet: RGB crop in, one text logit per pixel out.

A DINOv3 ViT-B/16 (features after blocks 3, 6, 9 and 12) and the release's decoder in the
manner of BiRefNet-V2: from coarse to fine, every stage gates details taken straight from
the pixels with what the stage above recognised. Written from the release's modeling.py
without its training branches; the masks are identical.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

WIDTH, HEADS, PREFIX = 768, 12, 5       # Vision transformer; one class and four register tokens
STRIDES = (32, 16, 8, 4)                # Decoder stages, coarse to fine
WIDTHS = (1536, 768, 384, 192)
DETAIL, INNER, GATE_HEADS, WINDOW = 96, 64, 4, 16


class Norm2d(nn.LayerNorm):
    """LayerNorm over the channels of an NCHW map."""

    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


def conv(inputs, outputs, kernel=1, *, dilation=1, groups=1, act=True):
    layers = [nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2 * dilation, dilation=dilation, groups=groups),
              Norm2d(outputs)]
    return nn.Sequential(*layers, *([nn.GELU()] if act else []))


def resize(x, size):
    return x if x.shape[-2:] == tuple(size) else F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def rope(rows, columns, device):
    """cos, sin [tokens, head width] of the patch centres in -1..1; the prefix tokens are not rotated."""
    frequencies = 2 * math.pi / 100.0 ** torch.arange(0, 1, 4 / (WIDTH // HEADS), device=device)
    y, x = ((torch.arange(n, device=device) + .5) / n * 2 - 1 for n in (rows, columns))
    angles = torch.cat([(y[:, None] * frequencies)[:, None].expand(-1, columns, -1),
                        (x[:, None] * frequencies)[None].expand(rows, -1, -1)], -1).flatten(0, 1).repeat(1, 2)
    angles = F.pad(angles, (0, 0, PREFIX, 0))
    return angles.cos(), angles.sin()


class Scale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.empty(width))

    def forward(self, x):
        return x * self.lambda1


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.v_proj, self.o_proj = (nn.Linear(WIDTH, WIDTH) for _ in range(3))
        self.k_proj = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, x, cos, sin):
        q, k, v = (project(x).unflatten(-1, (HEADS, -1)).transpose(1, 2)
                   for project in (self.q_proj, self.k_proj, self.v_proj))

        def rotate(t):
            a, b = t.chunk(2, -1)
            return t * cos + torch.cat([-b, a], -1) * sin
        return self.o_proj(F.scaled_dot_product_attention(rotate(q), rotate(k), v).transpose(1, 2).flatten(2))


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj, self.down_proj = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.attention, self.mlp = Attention(), Mlp()
        self.layer_scale1, self.layer_scale2 = Scale(WIDTH), Scale(WIDTH)

    def forward(self, x, cos, sin):
        x = x + self.layer_scale1(self.attention(self.norm1(x), cos, sin))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class Embeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.empty(1, 1, WIDTH))
        self.register_tokens = nn.Parameter(torch.empty(1, PREFIX - 1, WIDTH))
        self.patch_embeddings = nn.Conv2d(3, WIDTH, 16, 16)

    def forward(self, x):
        patches = self.patch_embeddings(x).flatten(2).transpose(1, 2)
        return torch.cat([t.expand(len(x), -1, -1) for t in (self.cls_token, self.register_tokens)] + [patches], 1)


class Vit(nn.Module):
    """-> four [B, 768, H/16, W/16] maps, shallow to deep."""

    def __init__(self):
        super().__init__()
        self.embeddings = Embeddings()
        self.model = nn.Module()
        self.model.layer = nn.ModuleList(Block() for _ in range(12))
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x):
        rows, columns = x.shape[-2] // 16, x.shape[-1] // 16
        cos, sin = rope(rows, columns, x.device)
        x, maps = self.embeddings(x), []
        for number, block in enumerate(self.model.layer, 1):
            x = block(x, cos, sin)
            if number % 3 == 0:
                maps.append(self.norm(x[:, PREFIX:]).transpose(1, 2).unflatten(-1, (rows, columns)))
        return maps


class Squeeze(nn.Module):
    """Dilated convolutions and a global average on the deepest features."""

    def __init__(self):
        super().__init__()
        self.reduce = conv(WIDTH, INNER, 3)
        self.atrous = nn.ModuleList([conv(INNER, 256)] + [conv(INNER, 256, 3, dilation=d) for d in (6, 12, 18)])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), conv(INNER, 256))
        self.fuse = conv(5 * 256, INNER)
        self.restore = conv(INNER, WIDTH, 3, act=False)

    def forward(self, x):
        small = self.reduce(x)
        parts = [branch(small) for branch in self.atrous]
        return x + self.restore(self.fuse(torch.cat(parts + [self.pool(small).expand_as(parts[0])], 1)))


class Details(nn.Module):
    """Pixels folded to a stage's resolution: overlapping patches (a fifth of the stride on each
    side) for coarse stages, plain pixel unshuffling for the fine ones."""

    def __init__(self, stride):
        super().__init__()
        self.stride, self.halo = stride, stride // 5
        size = stride + 2 * self.halo
        folded = self.halo > 0
        if folded:
            self.compress = nn.Sequential(nn.Conv2d(3, INNER, size, stride), Norm2d(INNER), nn.GELU())
        self.refine = nn.Sequential(conv(INNER if folded else 3 * stride ** 2, DETAIL, 3), conv(DETAIL, DETAIL, 3))

    def forward(self, rgb):
        x = (self.compress(F.pad(rgb, (self.halo,) * 4, mode='reflect')) if self.halo
             else F.pixel_unshuffle(rgb, self.stride))
        return self.refine(x)


def window_attention(q, k, v):
    """Attention inside unshifted 16x16 windows; positions past the map's edge are never attended to."""
    batch, channels, height, width = q.shape
    high, wide = min(WINDOW, height), min(WINDOW, width)
    pad = (0, -width % wide, 0, -height % high)
    rows, columns = (height + pad[3]) // high, (width + pad[1]) // wide

    def split(x, heads=GATE_HEADS):  # -> [windows, heads, positions, head width]
        x = F.pad(x, pad).reshape(batch, heads, -1, rows, high, columns, wide)
        return x.permute(0, 3, 5, 1, 4, 6, 2).flatten(4, 5).flatten(0, 2)
    mask = split(q.new_ones(batch, 1, height, width), 1).mT.bool() if any(pad) else None
    x = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
    x = x.reshape(batch, rows, columns, GATE_HEADS, high, wide, -1).permute(0, 3, 6, 1, 4, 2, 5)
    return x.reshape(batch, channels, height + pad[3], width + pad[1])[..., :height, :width]


class WindowGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = conv(DETAIL, INNER, act=False)
        self.key, self.value = conv(width, INNER, act=False), conv(width, INNER, act=False)
        self.out, self.logits = nn.Conv2d(INNER, INNER, 1), nn.Conv2d(INNER, DETAIL, 1)

    def forward(self, x, details):
        context = window_attention(self.query(details), self.key(x), self.value(x))
        return details * self.logits(self.out(context)).sigmoid()


class PixelGate(nn.Module):
    """The gate at full resolution: pointwise and separable convolutions instead of attention."""

    def __init__(self):
        super().__init__()
        self.decoder, self.detail = nn.Conv2d(DETAIL, INNER, 1), nn.Conv2d(DETAIL, INNER, 1)
        self.point = nn.Conv2d(2 * INNER, INNER, 1)
        self.spatial = nn.Sequential(nn.Conv2d(2 * INNER, 2 * INNER, 3, padding=1, groups=2 * INNER),
                                     nn.Conv2d(2 * INNER, INNER, 1))
        self.fuse = nn.Sequential(Norm2d(INNER), nn.GELU())
        self.logits = nn.Conv2d(INNER, DETAIL, 1)

    def forward(self, x, details):
        both = torch.cat([self.decoder(x), self.detail(details)], 1)
        return details * self.logits(self.fuse(self.point(both) + self.spatial(both))).sigmoid()


class DecoderStage(nn.Module):
    """A local and a large-kernel branch, blended by a learned gate."""

    def __init__(self, inputs, outputs):
        super().__init__()
        n = INNER
        self.reduce = conv(inputs, n)
        self.local = nn.Sequential(conv(n, n, 3, groups=n), conv(n, n, 3, groups=n, act=False))
        self.context_in = nn.Sequential(Norm2d(n), nn.Conv2d(n, n, 1), nn.GELU())
        self.large_kernel = nn.Sequential(nn.Conv2d(n, n, 5, padding=2, groups=n),
                                          nn.Conv2d(n, n, 7, padding=9, dilation=3, groups=n), nn.Conv2d(n, n, 1))
        self.context_out = nn.Conv2d(n, n, 1)
        self.context_ffn = nn.Sequential(Norm2d(n), nn.Conv2d(n, 2 * n, 1), nn.GELU(), nn.Conv2d(2 * n, n, 1))
        self.fusion_gate, self.cross_residual = nn.Conv2d(2 * n, n, 1), nn.Conv2d(2 * n, n, 1)
        self.restore = conv(n, outputs, 3, act=False)
        self.shortcut = conv(inputs, outputs, act=False)

    def forward(self, x):
        small = self.reduce(x)
        near = self.local(small)
        far = self.context_in(small)
        far = small + self.context_out(far * self.large_kernel(far))
        far = far + self.context_ffn(far)
        both = torch.cat([near, far], 1)
        gate = self.fusion_gate(both).sigmoid()
        return self.restore(gate * near + (1 - gate) * far + .1 * self.cross_residual(both)) + self.shortcut(x)


class Outward(nn.Module):
    """Reweights the channels by features trained to predict text boundaries."""

    def __init__(self, width):
        super().__init__()
        self.boundary_features = nn.Sequential(conv(width, width, 3, groups=width), conv(width, 16))
        self.attention = nn.Conv2d(16, width, 1)

    def forward(self, x):
        return x * (1 + self.attention(self.boundary_features(x)).sigmoid())


class TextMaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        outputs = (*WIDTHS[1:], DETAIL)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(3, 1, 1), persistent=False)
        self.backbone = Vit()
        self.squeeze = Squeeze()
        self.neck = nn.ModuleList(nn.Conv2d(WIDTH, width, 1) for width in WIDTHS[::-1])
        self.inward = nn.ModuleList(Details(stride) for stride in (*STRIDES, 1))
        self.gates = nn.ModuleList([*(WindowGate(width) for width in WIDTHS), PixelGate()])
        self.decoder = nn.ModuleList(DecoderStage(i + DETAIL, o) for i, o in zip(WIDTHS, outputs))
        self.outward = nn.ModuleList(Outward(width) for width in outputs[:-1])
        self.mask = nn.Conv2d(2 * DETAIL, 1, 1)

    def forward(self, rgb):
        """[B, 3, H, W] in 0..1, both sides multiples of 32 -> [B, 1, H, W] logits."""
        height, width = rgb.shape[-2:]
        maps = self.backbone((rgb - self.mean) / self.std)
        maps[-1] = self.squeeze(maps[-1])
        x = None
        for index, stride in enumerate(STRIDES):
            size = height // stride, width // stride
            level = 3 - index
            # A pointwise convolution commutes with resizing: the smaller map is projected.
            features = (self.neck[level](resize(maps[level], size)) if stride > 16
                        else resize(self.neck[level](maps[level]), size))
            x = features if x is None else resize(x, size) + features
            x = self.decoder[index](torch.cat([x, self.gates[index](x, self.inward[index](rgb))], 1))
            if index < len(self.outward):
                x = self.outward[index](x)
        x = resize(x, (height, width))
        return self.mask(torch.cat([x, self.gates[-1](x, self.inward[-1](rgb))], 1))


def load(path, device='cpu'):
    from safetensors.torch import load_file
    state = {}
    for name, value in load_file(str(path)).items():
        # Heads used only for training losses.
        if name.endswith('.mask_token') or '.boundary.' in name or '.side_mask.' in name:
            continue
        if '.compress.0.weight' in name:  # A pointwise convolution over folded patches is a strided one.
            size = math.isqrt(value.shape[1] // 3)
            value = value.reshape(-1, 3, size, size)
        state[name] = value
    with torch.device('meta'):
        net = TextMaskNet()
    for name in ('mean', 'std'):
        setattr(net, name, torch.tensor({'mean': [.485, .456, .406], 'std': [.229, .224, .225]}[name]).view(3, 1, 1))
    net.load_state_dict(state, assign=True)
    return net.eval().requires_grad_(False).to(device)
