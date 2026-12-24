"""The Hayai OCR v2.7 network in plain PyTorch: SigLIP2 NaFlex vision layers, a 2x2
projector with a causal reading-order pass, and a 12-layer decoder that receives a learned
mix of the vision layers before each of its own layers.

Everything is batched with right padding. The index tables and masks come from
hayai.py, which shares them with the ncnn graphs.
"""

import torch
import torch.nn.functional as F


VISION = 'vision_encoder.vision_model.'
PROJECTOR = 'decoder.projector.'
WIDTH, HEADS, KEY_HEADS, HEAD = 512, 8, 2, 64


def rotate(x, cos, sin):
    """Rotary embedding of (B, heads, N, 64) by (B, 1, N, 32) angles over neighbouring pairs."""
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)


def attend(q, k, v, mask):
    """Grouped-query attention: every key head serves the next four query heads."""
    groups = q.shape[1] // k.shape[1]
    if mask is not None and mask.shape[2] > 1:
        mask = mask.repeat(1, 1, groups, 1)
    y = F.scaled_dot_product_attention(q.unflatten(1, (-1, groups)).flatten(2, 3), k, v, attn_mask=mask)
    return y.reshape(q.shape)


class HayaiNet:
    def __init__(self, weights, device):
        self.device = torch.device(device)
        unused = ('vision_encoder.vision_model.head.', 'decoder.ids_')
        self.w = {name: tensor.to(self.device, torch.float32) for name, tensor in weights.items()
                  if not name.startswith(unused)}
        self.vision_layers = sum(name.endswith('layer_norm1.weight') for name in self.w)
        self.layers = sum(name.endswith('attn_res_scale') for name in self.w)
        self.alpha = self.w['decoder.depth_fusion.depth_logits'].softmax(-1)
        self.positions = self.w[VISION + 'embeddings.position_embedding.weight']
        self.frequencies = 1.0 / 10000.0 ** (torch.arange(0, HEAD // 2, 2, device=self.device).float() / (HEAD // 2))
        self.position_cache = {}

    def linear(self, x, name):
        return F.linear(x, self.w[f'{name}.weight'], self.w.get(f'{name}.bias'))

    def layer_norm(self, x, name, eps=1e-6):
        return F.layer_norm(x.float(), x.shape[-1:], self.w[f'{name}.weight'], self.w[f'{name}.bias'], eps).to(x.dtype)

    def norm(self, x, name):
        return F.rms_norm(x.float(), x.shape[-1:], self.w[f'{name}.weight'], 1e-6).to(x.dtype)

    def split(self, x, heads):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)

    def position(self, rows, columns):
        """The 16x16 position table resized to the crop's grid."""
        if (rows, columns) not in self.position_cache:
            table = self.positions.view(16, 16, -1).permute(2, 0, 1)[None]
            table = F.interpolate(table, size=(rows, columns), mode='bilinear', align_corners=False, antialias=True)
            self.position_cache[(rows, columns)] = table[0].flatten(1).T
        return self.position_cache[(rows, columns)]

    def encode(self, pixels, grids, cells, neighbours, flow):
        """-> vision tokens (B, L, 512) and what to add to them before each decoder layer (layers, B, L, 512),
        not yet scaled by its gamma.

        `cells` (B, 4, L) are the patches under each 2x2 projector cell, `neighbours` (B, 9, L)
        the cells around each cell and `flow` (B, 8, L, L) the reading-order masks.
        """
        count, longest = pixels.shape[:2]
        x = self.linear(pixels, VISION + 'embeddings.patch_embedding')
        for i, (rows, columns) in enumerate(grids):
            x[i, :rows * columns] += self.position(rows, columns).to(x.dtype)
        lengths = torch.tensor([rows * columns for rows, columns in grids], device=self.device)
        mask = (torch.arange(longest, device=self.device) < lengths[:, None])[:, None, None] if count > 1 else None
        batch = torch.arange(count, device=self.device)[:, None, None]
        fused = 0
        for i in range(self.vision_layers):
            pooled = self.norm(x[batch, cells].mean(1), f'decoder.depth_fusion.norms.{i}')
            fused = fused + self.alpha[:, i, None, None, None] * self.linear(pooled, 'decoder.depth_fusion.wo')
            block = f'{VISION}encoder.layers.{i}.'
            y = self.layer_norm(x, block + 'layer_norm1')
            q, k, v = (self.split(self.linear(y, f'{block}self_attn.{part}_proj'), 12) for part in 'qkv')
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + self.linear(y.transpose(1, 2).flatten(2), block + 'self_attn.out_proj')
            y = self.linear(self.layer_norm(x, block + 'layer_norm2'), block + 'mlp.fc1')
            x = x + self.linear(F.gelu(y, approximate='tanh'), block + 'mlp.fc2')
        x = self.layer_norm(x, VISION + 'post_layernorm')

        # Projector: four patches per token (their channels interleaved), then a 3x3 mix of the tokens.
        x = self.layer_norm(x[batch, cells].permute(0, 2, 3, 1).flatten(2), PROJECTOR + 'norm', 1e-5)
        x = self.linear(F.gelu(self.linear(x, PROJECTOR + 'mlp.0')), PROJECTOR + 'mlp.2')
        mixed = (x[batch, neighbours] * self.w[PROJECTOR + 'dw_weight'][:, None]).sum(1)
        x = x + mixed + self.w[PROJECTOR + 'dw_bias']
        q, k, v = (self.split(part, 8) for part in self.linear(
            self.norm(x, PROJECTOR + 'causal_flow.norm'), PROJECTOR + 'causal_flow.wqkv').chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=flow).transpose(1, 2).flatten(2)
        x = x + self.linear(y, PROJECTOR + 'causal_flow.wo') * self.w[PROJECTOR + 'causal_flow.flow_gate']
        return self.norm(x, PROJECTOR + 'out_norm'), fused

    def decode(self, x, angles, mask, caches, start, fused=None):
        """Run the decoder over new tokens (B, S, 512) placed at `start` of the caches -> logits of the last."""
        cos, sin = angles.cos()[:, None], angles.sin()[:, None]
        end = start + x.shape[1]
        for i in range(self.layers):
            block = f'decoder.layers.{i}.'
            if fused is not None:
                x = torch.cat((x[:, :-1] + fused[i], x[:, -1:]), 1)
            y = self.norm(x, block + 'attn_norm')
            q = rotate(self.norm(self.split(self.linear(y, block + 'attn.w_q'), HEADS), block + 'attn.q_norm'), cos, sin)
            k = rotate(self.norm(self.split(self.linear(y, block + 'attn.w_k'), KEY_HEADS), block + 'attn.k_norm'), cos, sin)
            keys, values = caches[i]
            keys[:, :, start:end], values[:, :, start:end] = k, self.split(self.linear(y, block + 'attn.w_v'), KEY_HEADS)
            y = attend(q, keys[:, :, :end], values[:, :, :end], mask).transpose(1, 2).flatten(2)
            x = x + self.linear(y, block + 'attn.w_o') * self.w[block + 'attn_res_scale']
            y = self.norm(x, block + 'ffn_norm')
            y = F.silu(self.linear(y, block + 'ffn.w_gate')) * self.linear(y, block + 'ffn.w_up')
            x = x + self.linear(y, block + 'ffn.w_down') * self.w[block + 'ffn_res_scale']
        return self.linear(self.norm(x[:, -1], 'decoder.final_norm'), 'decoder.output_head')

    @torch.inference_mode()
    def greedy(self, pixels, grids, cells, neighbours, flow, bos, stops, limit):
        """-> [(token ids, probability of each)] per crop."""
        tensors = [torch.from_numpy(array).to(self.device) for array in (pixels, cells, neighbours, flow)]
        vision, fused = self.encode(tensors[0], grids, *tensors[1:])
        fused = fused * self.w['decoder.depth_fusion.gamma'][:, None, None]
        count, longest = vision.shape[:2]
        lengths, places = [], torch.zeros(count, longest + 1, 2, device=self.device)
        for i, (rows, columns) in enumerate(grids):
            width = (columns + 1) // 2
            lengths.append((rows + 1) // 2 * width)
            place = torch.arange(lengths[-1], device=self.device)
            places[i, :lengths[-1], 0], places[i, :lengths[-1], 1] = place // width, place % width
        places[:, -1] = 64  # Text positions start at 64 on both axes.
        angles = (places[..., None] * self.frequencies).flatten(-2)
        valid = torch.arange(longest + 1, device=self.device) < torch.tensor(lengths, device=self.device)[:, None]
        mask = valid[:, None, None].expand(-1, 1, longest + 1, -1).clone()
        mask[:, :, -1, -1] = True
        valid[:, -1] = True
        embeddings = self.w['decoder.token_embeddings.weight']
        shape = (count, KEY_HEADS, longest + limit, HEAD)
        caches = [[torch.zeros(shape, dtype=vision.dtype, device=self.device) for _ in range(2)] for _ in range(self.layers)]
        x = torch.cat((vision, embeddings[bos].to(vision.dtype).expand(count, 1, -1)), 1)
        logits = self.decode(x, angles, mask, caches, 0, fused)
        done, chosen, scores = torch.zeros(count, dtype=torch.bool, device=self.device), [], []
        stops = torch.tensor(stops, device=self.device)
        valid = F.pad(valid, (0, limit), value=True)[:, None, None]
        for step in range(1, limit + 1):
            best = logits.float().softmax(-1).max(-1)
            tokens = torch.where(done, stops[0], best.indices)
            chosen.append(tokens)
            scores.append(best.values)
            done |= torch.isin(tokens, stops)
            if step == limit or bool(done.all()):
                break
            angles = ((64 + step) * self.frequencies).repeat(2).expand(count, 1, -1)
            logits = self.decode(embeddings[tokens][:, None].to(vision.dtype), angles, valid[..., :longest + 1 + step],
                                 caches, longest + step)
        out = []
        for ids, probabilities in zip(torch.stack(chosen, 1).tolist(), torch.stack(scores, 1).tolist()):
            end = next((k for k, token in enumerate(ids) if token in stops), len(ids))
            out.append((ids[:end], probabilities[:end]))
        return out
