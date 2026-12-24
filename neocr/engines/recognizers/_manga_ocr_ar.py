"""The manga-ocr-ar network in plain PyTorch: a 12-layer ViT whose layers are fused into
the memory of a one-layer autoregressive decoder.

Written for neocr from the released configuration and weights; the ncnn graph in
neocr/engines/ncnn_readers.py computes the same encoder. Everything is batched with
right padding: `valid` marks the real patches.
"""

import math

import torch
import torch.nn.functional as F


def rotate(x, cos, sin):
    """Rotary embedding of (B, heads, N, d) with (B, 1, N, d/2) angles; halves are paired."""
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).to(x.dtype)


class ArNet:
    def __init__(self, weights, config, characters, device):
        encoder, decoder = config['encoder'], config['decoder']
        self.device = torch.device(device)
        self.w = {name: tensor.to(self.device, torch.float32) for name, tensor in weights.items()}
        self.heads, self.layers, self.eps = encoder['heads'], encoder['layers'], encoder['rms_eps']
        self.decoder_heads, self.decoder_layers = decoder['heads'], decoder['layers']
        self.eos, self.bos, self.slots = characters, characters + 1, config['max_length'] + 1
        axis = encoder['dim'] // encoder['heads'] // 2
        self.vision_frequencies = 1.0 / 10000.0 ** (torch.arange(0, axis, 2, device=self.device).float() / axis)
        width = decoder['dim'] // decoder['heads']
        self.text_frequencies = 1.0 / 10000.0 ** (torch.arange(0, width, 2, device=self.device).float() / width)

    def linear(self, x, name):
        return F.linear(x, self.w[f'{name}.weight'], self.w.get(f'{name}.bias'))

    def norm(self, x, name, eps=1e-6):
        return F.rms_norm(x.float(), x.shape[-1:], self.w[f'{name}.weight'], eps).to(x.dtype)

    def split(self, x, heads):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)

    def angles(self, rows, columns):
        # Row and column frequencies alternate within each rotated half.
        angles = torch.stack((rows[..., None] * self.vision_frequencies, columns[..., None] * self.vision_frequencies), -1)
        return angles.flatten(-2).cos(), angles.flatten(-2).sin()

    def places(self, rows, columns, height, width):
        """Sine features of the patch centres."""
        scales = math.pi * 2.0 ** torch.arange(8, device=self.device).float()
        return torch.cat([f(t[..., None] * scales) for t in ((rows + .5) / height[:, None], (columns + .5) / width[:, None])
                          for f in (torch.sin, torch.cos)], -1)

    def memories(self, patches, valid, rows, columns, height, width):
        """-> what each decoder layer reads, (B, N, width) per layer."""
        vit = 'encoder.vit.'
        embed = vit + 'patch_embed.patchifier.'
        x = F.linear(patches, self.w[embed + 'proj.weight'].flatten(1), self.w[embed + 'proj.bias'])
        x = self.norm(x, embed + 'norm', self.eps)
        cos, sin = (part[:, None] for part in self.angles(rows, columns))
        mask, states = valid[:, None, None], [x]
        for i in range(self.layers):
            block = f'{vit}blocks.{i}.'
            q, k, v = (self.split(part, self.heads)
                       for part in self.linear(self.norm(x, block + 'norm1', self.eps), block + 'attn.qkv').chunk(3, -1))
            y = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, attn_mask=mask)
            x = x + self.linear(y.transpose(1, 2).flatten(2), block + 'attn.proj')
            y = self.norm(x, block + 'norm2', self.eps)
            x = x + self.linear(F.silu(self.linear(y, block + 'mlp.fc1')) * self.linear(y, block + 'mlp.fc3'), block + 'mlp.fc2')
            states.append(x)
        last = self.norm(x, vit + 'post_trunk_norm', self.eps)

        # Memory: the last state through a bridge, sine positions, and a learned mix of the earlier states.
        base = self.linear(F.gelu(self.linear(self.norm(last, 'memory.bridge.0'), 'memory.bridge.1')), 'memory.bridge.3')
        base = self.norm(base, 'memory.bridge.4')
        base = base + self.linear(self.places(rows, columns, height, width).to(base.dtype), 'memory.pos')
        depths = self.w['memory.depth_logits'].softmax(-1)
        states = [self.norm(state, f'memory.norms.{i}') for i, state in enumerate(states[:-1])]
        memories = []
        for layer in range(self.decoder_layers):
            fused = sum(weight * state for weight, state in zip(depths[layer], states))
            memories.append(base + self.w['memory.gamma'][layer] * self.linear(fused, 'memory.wo'))
        return memories

    def encode(self, patches, valid, *places):
        """-> decoder keys and values per layer, and the memory mask."""
        caches = []
        for layer, memory in enumerate(self.memories(patches, valid, *places)):
            memory = torch.cat((self.w['memory.null'].to(memory.dtype).expand(len(memory), -1, -1), memory), 1)
            caches.append([self.split(part, self.decoder_heads)
                           for part in self.linear(memory, f'blocks.{layer}.kv').chunk(2, -1)])
        return caches, F.pad(valid, (2, 0), value=True)[:, None, None]

    def step(self, tokens, position, memory, memory_mask, past):
        """One token per sequence -> logits over the characters and the end token."""
        x = self.w['tok.weight'][tokens][:, None]
        angles = position * self.text_frequencies
        cos, sin = angles.cos()[None, None, None], angles.sin()[None, None, None]
        for i in range(self.decoder_layers):
            block = f'blocks.{i}.'
            q, k, v = (self.split(part, self.decoder_heads)
                       for part in self.linear(self.norm(x, block + 'self_norm'), block + 'qkv').chunk(3, -1))
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            if past[i] is not None:
                k, v = torch.cat((past[i][0], k), 2), torch.cat((past[i][1], v), 2)
            past[i] = k, v
            x = x + self.linear(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2), block + 'self_proj')
            q = self.split(self.linear(self.norm(x, block + 'cross_norm'), block + 'q'), self.decoder_heads)
            y = F.scaled_dot_product_attention(q, *memory[i], attn_mask=memory_mask)
            x = x + self.linear(y.transpose(1, 2).flatten(2), block + 'cross_proj')
            gate, up = self.linear(self.norm(x, block + 'ffn_norm'), block + 'gate_up').chunk(2, -1)
            x = x + self.linear(F.silu(gate) * up, block + 'down')
        return F.linear(self.norm(x[:, 0], 'final_norm'), self.w['tok.weight'][:self.eos + 1])

    @torch.inference_mode()
    def greedy(self, patches, valid, rows, columns, height, width):
        """-> [(character ids, probability of each)] per sequence."""
        memory, mask = self.encode(patches, valid, rows, columns, height, width)
        count, past = len(patches), [None] * self.decoder_layers
        tokens = torch.full((count,), self.bos, device=self.device)
        done, chosen, scores = torch.zeros(count, dtype=torch.bool, device=self.device), [], []
        for position in range(self.slots):
            best = self.step(tokens, position, memory, mask, past).float().softmax(-1).max(-1)
            tokens = torch.where(done, self.eos, best.indices)
            chosen.append(tokens)
            scores.append(best.values)
            done |= tokens == self.eos
            if bool(done.all()):
                break
        out = []
        for ids, probabilities in zip(torch.stack(chosen, 1).tolist(), torch.stack(scores, 1).tolist()):
            end = ids.index(self.eos) if self.eos in ids else len(ids)
            out.append((ids[:end], probabilities[:end]))
        return out
