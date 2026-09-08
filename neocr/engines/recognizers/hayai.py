"""
Hayai OCR v2 — fast multilingual crop-level text recognition.

~150M params: SigLIP2 NaFlex vision encoder + 12-layer causal transformer
decoder. Reads horizontal AND vertical Japanese/Chinese/Korean/English
directly from crops in a single pass (no rotation needed).

Two backends:
- `torch` (transformers, trust_remote_code, repo JustANormalTinkerer/
  hayai-ocr-v2), with beam search;
- `onnx` (repo JustANormalTinkerer/hayai-ocr-v2-onnx, fp32/fp16/int8),
  torch-free: onnxruntime + tokenizers. The decode loop (host-computed
  NaFlex grid interpolation + 2D mRoPE) is derived from the upstream
  inference_onnx.py reference (Apache-2.0). Greedy decoding only —
  num_beams is clamped to 1 on this backend.

Output is raw model text; use the `hayai_official` normalization preset
(see docs/specs/settings-layering.md) to apply the upstream text
normalization.
"""

import math
from pathlib import Path
from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, device_preference, resolve_asset, resolve_repository
from ...pipeline.base import BaseRecognizer, Choice, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, OcrTextResult, RecognitionData

HAYAI_FAMILY = ModelFamily(
    name='hayai',
    specs=[
        ModelSpec(filename='model.safetensors', repo_id='JustANormalTinkerer/hayai-ocr-v2',
                  variant='transformers', backend='transformers', precision='fp32'),
        ModelSpec(filename='onnx/hayai_encoder.onnx', repo_id='JustANormalTinkerer/hayai-ocr-v2-onnx',
                  variant='onnx-fp32', backend='onnx', precision='fp32'),
        ModelSpec(filename='onnx/hayai_encoder_fp16.onnx', repo_id='JustANormalTinkerer/hayai-ocr-v2-onnx',
                  variant='onnx-fp16', backend='onnx', precision='fp16'),
        ModelSpec(filename='onnx/hayai_encoder_dynamic_quant.onnx', repo_id='JustANormalTinkerer/hayai-ocr-v2-onnx',
                  variant='onnx-int8', backend='onnx', precision='int8'),
    ],
)

_HAYAI_ONNX_REPOS = {
    'fp32': ('onnx/hayai_encoder.onnx', 'onnx/hayai_decoder.onnx'),
    'fp16': ('onnx/hayai_encoder_fp16.onnx', 'onnx/hayai_decoder_fp16.onnx'),
    'int8': ('onnx/hayai_encoder_dynamic_quant.onnx', 'onnx/hayai_decoder_dynamic_quant.onnx'),
}
HAYAI_ONNX_REPO = 'JustANormalTinkerer/hayai-ocr-v2-onnx'

# ONNX decode constants (upstream inference_onnx.py)
PATCH_SIZE = 16
MAX_PATCHES = 256
MAX_TEXT = 64
D_AXIS = 32
ROPE_THETA = 10000.0


class HayaiRecognizer(BaseRecognizer):
    name = 'hayai'
    readable_name = 'Hayai OCR'
    key = 'A'
    config_entry = 'hayai'
    local = True
    languages = ['ja', 'zh', 'ko', 'en']
    threading_support = True
    requirements = ['torch+transformers (torch backend) or onnxruntime+tokenizers (onnx backend)']
    model_url = 'https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2'
    SETTING_OVERRIDES = ['language', 'normalization_nfkc', 'normalization_cjk_spaces', 'normalization_strip_control']
    RECOMMENDED_PROCESSING = {'normalization_nfkc': True, 'normalization_cjk_spaces': True,
                              'normalization_strip_control': True, 'crop_padding_mode': 'none'}
    _family_for_payload = HAYAI_FAMILY
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=False,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
        regions=True,
    )
    PARAMS = [
        Param('backend', choices=Choice(['torch', 'onnx']), default='torch', help='Runtime backend'),
        Param('precision', choices=Choice(['fp32', 'fp16', 'int8']), default=None,
              help='Precision for the onnx backend (default: fp32 on GPU, int8 on CPU)'),
        Param('repo_id', str, default=None, help='HuggingFace repository override (torch backend)'),
        Param('max_num_patches', int, default=256, min=16, max=512, help='Max vision patches (256 standard, 384/512 dense text)'),
        Param('max_new_tokens', int, default=128, min=1, max=512, help='Max generated tokens'),
        Param('num_beams', int, default=1, min=1, max=8, help='Greedy (1) is now recommended for Japanese by the cached model card; four beams was an older recommendation.'),
        Param('batch_size', int, default=8, min=1, help='Crop batch size'),
        Param('force_cpu', bool, default=False, help='Force CPU inference'),
        Param('device', str, default='auto', help='cpu/cuda/mps/auto'),
        Param('model_path', str, default=None, help='Explicit local model path override (torch backend)'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        self.device = device_preference({'force_cpu': params['force_cpu'], 'device': params['device']})
        self.max_num_patches = params['max_num_patches']
        self.max_new_tokens = params['max_new_tokens']
        self.batch_size = params['batch_size']
        self.params = params

        if params['backend'] == 'onnx':
            self._init_onnx(params)
        else:
            self._init_torch(params)

        if self.available:
            self.log_capabilities()
            logger.info(f'{self.readable_name} ready ({self._backend_tag})')

    # ------------------------------------------------------------------ torch

    def _init_torch(self, params):
        self._backend_tag = 'torch'
        try:
            import torch
            from transformers import AutoModel, AutoProcessor, PreTrainedTokenizerFast
        except ImportError:
            logger.warning('torch/transformers not available, Hayai OCR (torch backend) will not work!')
            return
        repo_id = resolve_repository(HAYAI_FAMILY.by_variant('transformers').repo_id, params)
        logger.info(f'Loading Hayai OCR model (torch), using device {self.device}')
        try:
            self.model = AutoModel.from_pretrained(repo_id, trust_remote_code=True, local_files_only=True).to(self.device).eval()
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(repo_id, local_files_only=True)
            self.processor = AutoProcessor.from_pretrained(
                resolve_repository('google/siglip2-base-patch16-naflex', {'offline': params.get('offline')}), local_files_only=True)
        except Exception as e:
            logger.warning(f'Could not load Hayai OCR model: {e}')
            return
        self._torch = torch
        self.num_beams = params['num_beams']
        self.available = True

    # ------------------------------------------------------------------ onnx

    def _init_onnx(self, params):
        self._backend_tag = 'onnx'
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError:
            logger.warning('onnxruntime/tokenizers not available, Hayai OCR (onnx backend) will not work!')
            return

        precision = params['precision']
        if not precision:
            precision = 'int8' if self.device == 'cpu' else 'fp32'
        if precision not in _HAYAI_ONNX_REPOS:
            logger.warning(f'Unknown precision {precision}, falling back to fp32')
            precision = 'fp32'
        enc_file, dec_file = _HAYAI_ONNX_REPOS[precision]

        if params['num_beams'] != 1:
            logger.warning('Hayai ONNX backend decodes greedily; num_beams clamped to 1')
        self.num_beams = 1

        logger.info(f'Loading Hayai OCR model (onnx {precision}), using device {self.device}')
        try:
            cfg = dict(params)
            if cfg.get('repo_id') == HAYAI_FAMILY.by_variant('transformers').repo_id:
                cfg.pop('repo_id')  # Older saved configs used the torch repo for both backends.
            enc_path = resolve_asset(HAYAI_ONNX_REPO, enc_file, cfg)
            dec_path = resolve_asset(HAYAI_ONNX_REPO, dec_file, cfg)
            if precision == 'fp32':
                for filename in (enc_file + '.data', dec_file + '.data'):
                    resolve_asset(HAYAI_ONNX_REPO, filename, cfg)
            base_path = resolve_asset(HAYAI_ONNX_REPO, 'onnx/position_base.npy', cfg)
            tok_path = resolve_asset(HAYAI_ONNX_REPO, 'tokenizer.json', cfg)
        except Exception as e:
            logger.warning(f'Could not fetch Hayai OCR onnx models: {e}')
            return

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 1
        providers = ['CPUExecutionProvider']
        if self.device == 'cuda':
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        try:
            self.enc_sess = ort.InferenceSession(str(enc_path), sess_options=opts, providers=providers)
            self.dec_sess = ort.InferenceSession(str(dec_path), sess_options=opts, providers=providers)
            self.pos_base = np.load(str(base_path))
            tok = Tokenizer.from_file(str(tok_path))
            self._tok = tok
            self._bos = tok.token_to_id('<bos>')
            self._eos = tok.token_to_id('<eos>')
            self._pad = tok.token_to_id('<pad>')
        except Exception as e:
            logger.warning(f'Could not load Hayai OCR onnx models: {e}')
            return

        self._onnx_max_patches = MAX_PATCHES  # graph-fixed in the published export
        if self.max_num_patches != self._onnx_max_patches:
            logger.warning(f'Hayai ONNX export supports max_num_patches={self._onnx_max_patches}; overriding config value {self.max_num_patches}')
            self.max_num_patches = self._onnx_max_patches
        self._pos_cache = {}
        self._rope_cache = {}
        self.available = True

    # ONNX preprocessing / position / rope helpers (upstream reference, Apache-2.0)

    def _onnx_get_size(self, h, w):
        EPS = 1e-5

        def scaled(s, sz):
            return max(math.ceil((sz * s) / PATCH_SIZE) * PATCH_SIZE, PATCH_SIZE)

        smin, smax = EPS / 10, 100
        while smax - smin >= EPS:
            s = (smin + smax) / 2
            th, tw = scaled(s, h), scaled(s, w)
            if (th // PATCH_SIZE) * (tw // PATCH_SIZE) <= self._onnx_max_patches:
                smin = s
            else:
                smax = s
        return scaled(smin, h), scaled(smin, w)

    def _onnx_preprocess(self, img: Image.Image):
        img = img.convert('RGB')
        w0, h0 = img.size
        th, tw = self._onnx_get_size(h0, w0)
        ph, pw = th // PATCH_SIZE, tw // PATCH_SIZE
        n = ph * pw
        if img.size != (tw, th):
            img = img.resize((tw, th), Image.Resampling.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        t = arr.reshape(ph, PATCH_SIZE, pw, PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4).reshape(n, 768)
        pv = np.zeros((1, self._onnx_max_patches, 768), dtype=np.float32)
        pv[0, :n] = t
        mask = np.zeros((1, self._onnx_max_patches), dtype=np.int64)
        mask[0, :n] = 1
        return pv, mask, (ph, pw)

    def _onnx_pos_embeds(self, ph, pw):
        key = (ph, pw)
        if key in self._pos_cache:
            return self._pos_cache[key]
        base = self.pos_base
        if ph == 16 and pw == 16:
            out = base.reshape(256, 768)
        else:
            base3 = base.reshape(16, 16, 768)
            out = np.empty((ph, pw, 768), dtype=np.float32)
            for c in range(768):
                out[:, :, c] = np.array(
                    Image.fromarray(base3[:, :, c], mode='F').resize((pw, ph), Image.Resampling.BILINEAR),
                    dtype=np.float32)
            out = out.reshape(ph * pw, 768)
        pos = np.zeros((1, self._onnx_max_patches, 768), dtype=np.float32)
        pos[0, : ph * pw] = out
        if ph * pw < self._onnx_max_patches:
            pos[0, ph * pw:] = out[0:1]
        self._pos_cache[key] = pos
        return pos

    def _onnx_rope(self, ph, pw):
        key = (ph, pw)
        if key in self._rope_cache:
            return self._rope_cache[key]
        freqs = 1.0 / (ROPE_THETA ** (np.arange(0, D_AXIS, 2, dtype=np.float32) / D_AXIS))
        gy, gx = np.outer(np.arange(ph, dtype=np.float32), freqs), np.outer(np.arange(pw, dtype=np.float32), freqs)
        gy, gx = np.expand_dims(gy, 1).repeat(pw, axis=1), np.expand_dims(gx, 0).repeat(ph, axis=0)
        vis = np.concatenate([gy, gx], -1).reshape(ph * pw, D_AXIS)
        cos_vis, sin_vis = np.cos(vis), np.sin(vis)
        max_text = self.max_new_tokens + 1
        tf = np.concatenate([np.outer(np.arange(max_text, dtype=np.float32), freqs)] * 2, -1)
        cos_t, sin_t = np.cos(tf), np.sin(tf)
        total = self._onnx_max_patches + max_text
        cos = np.ones((1, total, D_AXIS), dtype=np.float32)
        sin = np.zeros((1, total, D_AXIS), dtype=np.float32)
        cos[0, : ph * pw] = cos_vis
        sin[0, : ph * pw] = sin_vis
        cos[0, self._onnx_max_patches:] = cos_t
        sin[0, self._onnx_max_patches:] = sin_t
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def _onnx_attn_mask(self, L):
        mask = np.ones((L, L), dtype=np.float32) * -1e9
        mask[:MAX_PATCHES, :MAX_PATCHES] = 0
        mask[:MAX_PATCHES, MAX_PATCHES:] = -1e9
        mask[MAX_PATCHES:, :MAX_PATCHES] = 0
        N = L - MAX_PATCHES
        if N > 0:
            mask[MAX_PATCHES:, MAX_PATCHES:] = np.where(np.tril(np.ones((N, N), dtype=bool)), 0, -1e9)
        return mask.reshape(1, 1, L, L)

    def _onnx_read(self, img: Image.Image) -> str:
        pv, mask, (ph, pw) = self._onnx_preprocess(img)
        pos = self._onnx_pos_embeds(ph, pw)
        cos_full, sin_full = self._onnx_rope(ph, pw)
        visual = self.enc_sess.run(None, {'pixel_values': pv, 'attention_mask': mask, 'pos_embeds': pos})[0]
        generated = [self._bos]
        for _ in range(self.max_new_tokens):
            L = MAX_PATCHES + len(generated)
            cos, sin = cos_full[:, :L, :], sin_full[:, :L, :]
            logits = self.dec_sess.run(
                None,
                {
                    'visual_features': visual,
                    'text_token_ids': np.array([generated], dtype=np.int64),
                    'cos': cos,
                    'sin': sin,
                    'mask': self._onnx_attn_mask(L),
                },
            )[0]
            nxt = int(np.argmax(logits[0, -1]))
            if nxt in (self._eos, self._pad):
                break
            generated.append(nxt)
        ids = [i for i in generated[1:] if i not in (self._eos, self._pad)]
        return self._tok.decode(ids, skip_special_tokens=True)

    # ------------------------------------------------------------------ common

    def recognize_texts(self, image, crops, detections: Optional[List[DetectionData]] = None) -> OcrTextResult:
        results = []
        if self._backend_tag == 'torch':
            for start in range(0, len(crops), self.batch_size):
                batch = [crop.convert('RGB') for crop in crops[start:start+self.batch_size]]
                inputs = self.processor(images=batch, max_num_patches=self.max_num_patches, return_tensors='pt').to(self.device)
                with self._torch.inference_mode():
                    texts = self.model.generate(pixel_values=inputs['pixel_values'],
                        pixel_attention_mask=inputs['pixel_attention_mask'], spatial_shapes=inputs['spatial_shapes'],
                        tokenizer=self.tokenizer, max_new_tokens=self.max_new_tokens,
                        num_beams=self.num_beams, repetition_penalty=1.0)
                for i, text in enumerate(texts, start):
                    results.append(RecognitionData(text, is_vertical=detections[i].is_vertical if detections else None))
            return OcrTextResult(results)
        for i, crop in enumerate(crops):
            detection = detections[i] if detections and i < len(detections) else None
            text = self._onnx_read(crop)
            results.append(RecognitionData(
                text=text,
                is_vertical=(detection.is_vertical if detection is not None and detection.is_vertical is not None else None),
            ))
        return OcrTextResult(results=results)

    def _torch_read(self, crop: Image.Image) -> str:
        img = crop.convert('RGB')
        inputs = self.processor(images=[img], max_num_patches=self.max_num_patches, return_tensors='pt')
        inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        with self._torch.no_grad():
            out = self.model.generate(
                pixel_values=inputs['pixel_values'],
                pixel_attention_mask=inputs['pixel_attention_mask'],
                spatial_shapes=inputs['spatial_shapes'],
                tokenizer=self.tokenizer,
                max_new_tokens=self.max_new_tokens,
                num_beams=self.num_beams,
                repetition_penalty=1.0,
            )
        return out[0]
