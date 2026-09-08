"""bluolightning/manga-ocr-mobile v1_fp16 (Apache-2.0).

RepViT encoder and four-layer cached decoder. The bundled config and LiteRT
signatures define the cache geometry; this is not the jgalamba TFLite model.
"""

import json

import numpy as np
from PIL import Image, ImageOps

from ..backends import tflite_interpreter
from ..models import ModelFamily, ModelSpec, resolve_asset
from ...pipeline.base import BaseRecognizer, Choice, Param, resolve_params
from ...pipeline.data_types import EngineCapabilities, OcrTextResult, RecognitionData


MOBILE_REPO = 'bluolightning/manga-ocr-mobile'
MOBILE_FAMILY = ModelFamily('manga_ocr_mobile', [ModelSpec(
    'v1_fp16/encoder.tflite', repo_id=MOBILE_REPO, variant='v1_fp16', backend='tflite', precision='fp16')])


class MangaOcrMobileRecognizer(BaseRecognizer):
    name = 'manga_ocr_mobile'
    readable_name = 'Manga OCR Mobile'
    config_entry = name
    model_url = f'https://huggingface.co/{MOBILE_REPO}'
    requirements = ['ai-edge-litert', 'tokenizers']
    languages = ['ja']
    threading_support = False  # Mutable interpreter tensors cannot be invoked concurrently.
    capabilities = EngineCapabilities(regions=True)
    _family_for_payload = MOBILE_FAMILY
    RECOMMENDED_PROCESSING = {'crop_padding_mode': 'none', 'reorder_text': False}
    PARAMS = [
        Param('max_new_tokens', int, 128, min=1, max=255, help='Maximum output length within the published 256-position decoder cache.'),
        Param('num_threads', int, 4, min=1, max=64, help='LiteRT CPU worker threads; this model does not use a PyTorch backend.'),
        Param('input_normalization', choices=Choice(['minus_one_one', 'imagenet', 'zero_one']), default='minus_one_one',
              help='Input pixel scaling. The local card omits preprocessing details; minus_one_one follows the Manga OCR family and must be validated on your crops.'),
        Param('grayscale', bool, True, help='Replicate grayscale into RGB channels before the 224x224 encoder, matching Manga OCR family preprocessing.'),
        Param('model_path', str, None, help='Local repository root containing v1_fp16/encoder.tflite, decoder.tflite, config and tokenizer files.'),
    ]

    def __init__(self, config=None):
        from tokenizers import Tokenizer
        self.params = resolve_params(type(self), config)
        assets = {name: resolve_asset(MOBILE_REPO, 'v1_fp16/' + name, self.params, self.name)
                  for name in ('encoder.tflite', 'decoder.tflite', 'config.json', 'tokenizer/tokenizer.json')}
        self.config = json.loads(assets['config.json'].read_text(encoding='utf-8'))
        self.tokenizer = Tokenizer.from_file(str(assets['tokenizer/tokenizer.json']))
        self.encoder = tflite_interpreter(assets['encoder.tflite'], self.params)
        self.decoder = tflite_interpreter(assets['decoder.tflite'], self.params)
        self.encode = self.encoder.get_signature_runner('serving_default')
        self.initialize = self.decoder.get_signature_runner('init')
        self.step = self.decoder.get_signature_runner('step')
        expected = {f'args_{i}' for i in range(7)}
        if set(self.step.get_input_details()) != expected:
            raise ValueError('Unsupported Manga OCR Mobile decoder signature')
        self.available = True

    def _read(self, crop):
        cfg = self.config
        image = crop.convert('L').convert('RGB') if self.params['grayscale'] else crop.convert('RGB')
        # Preserve the character aspect ratio; squashing a tall crop to a
        # square gives nonsensical output from this lightweight encoder.
        image = ImageOps.pad(image, (cfg['image_size'], cfg['image_size']),
                             method=Image.Resampling.BILINEAR, color='white')
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        if self.params['input_normalization'] == 'minus_one_one':
            pixels = pixels * 2 - 1
        elif self.params['input_normalization'] == 'imagenet':
            pixels = (pixels - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        encoded = self.encode(args_0=pixels.transpose(2, 0, 1)[None])['output_0']
        outputs = self.initialize(args_0=encoded, args_1=np.array([[cfg['decoder_start_token_id']]], dtype=np.int64))
        shape = (cfg['num_decoder_layers'], 1, cfg['num_heads'], cfg['max_length'], cfg['head_dim'])
        keys, values = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
        keys[:, :, :, :1] = outputs['output_1']
        values[:, :, :, :1] = outputs['output_2']
        cross_keys, cross_values = outputs['output_3'], outputs['output_4']
        ids = []
        for position in range(1, min(self.params['max_new_tokens'] + 1, cfg['max_length'])):
            token = int(outputs['output_0'][0].argmax())
            if token in (cfg['eos_token_id'], cfg['pad_token_id']):
                break
            ids.append(token)
            if position >= self.params['max_new_tokens']:
                break
            outputs = self.step(args_0=encoded, args_1=np.array([[token]], dtype=np.int64),
                                args_2=np.array([[position + 1]], dtype=np.int64), args_3=keys, args_4=values,
                                args_5=cross_keys, args_6=cross_values)
            keys[:, :, :, position:position+1] = outputs['output_1']
            values[:, :, :, position:position+1] = outputs['output_2']
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def recognize_texts(self, image, crops, detections=None):
        return OcrTextResult([RecognitionData(self._read(crop),
                              is_vertical=detections[i].is_vertical if detections else None)
                              for i, crop in enumerate(crops)])
