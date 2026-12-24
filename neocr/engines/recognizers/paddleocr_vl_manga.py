"""sorryhyun manga crop reader on PaddleOCR-VL 1.8 (v1.2 release, Apache-2.0 weights).

An 818M-parameter vision-language model, fine-tuned and pruned for manga
crops in Japanese, Korean and Chinese: dialogue and sound effects, vertical or
horizontal, one output line per printed column or row. The release is merged,
so no base model or adapter is applied.

Prompts, from the model card: `OCR:` reads the main text and writes printed
furigana as <rt>...</rt> after its kanji; `OCR2:` reads the smaller remaining
text of the crop. Crops are read in batches grouped by area (left padding).

Autoregressive runaways (`ぐくーーー…`) are rejected by a guard ported from
anime_tools.ocr.sfx (MIT): a repeated glyph or trigram, or more characters than
the crop area can hold. The raw decode stays in metadata.
https://huggingface.co/sorryhyun/paddleocr-vl-1.8-manga-ft
"""

import re
from collections import Counter

from ..models import ModelFamily, ModelSpec, device_preference, resolve_asset, resolve_family
from ...pipeline.base import BaseRecognizer, Choice, Param, resolve_params
from ...pipeline.data_types import EngineCapabilities, OcrTextResult, RecognitionData


VL_REPO = 'sorryhyun/paddleocr-vl-1.8-manga-ft'
VL_REVISION = '0c98ed584afb246dadb7ab69af5df31e5c4f5764'
RELEASE = 'v1.2'
VL_FAMILY = ModelFamily('paddleocr_vl_manga', [ModelSpec(
    f'{RELEASE}/model.safetensors', repo_id=VL_REPO, revision=VL_REVISION, version=RELEASE, backend='torch', precision='bf16')])
FILES = ('config.json', 'generation_config.json', 'processor_config.json', 'tokenizer.json', 'tokenizer_config.json',
         'chat_template.jinja')
RUBY = re.compile(r'<rt>.*?</rt>', re.S)
_ELLIPSIS = re.compile(r'[.．・…‥]{2,}')


def is_runaway(text, run=8, ngram_repeats=3, latin_run=16, latin_unit_repeats=8):
    """A glyph run of `run`, or from nine characters a trigram seen `ngram_repeats` times.
    Dot runs count as one ellipsis; Latin lettering uses the looser Latin limits."""
    text = _ELLIPSIS.sub('…', ''.join(text.split()))
    letters = [ch for ch in text if ch.isalpha()]
    if letters and all(ch.isascii() for ch in letters):
        return bool(re.search(rf'(.)\1{{{latin_run - 1},}}', text)
                    or re.search(rf'(.{{2,8}}?)\1{{{latin_unit_repeats - 1},}}', text))
    if re.search(rf'(.)\1{{{run - 1},}}', text):
        return True
    return len(text) >= 9 and max(Counter(text[i:i + 3] for i in range(len(text) - 2)).values()) >= ngram_repeats


def length_cap(width, height, latin=False):
    """Characters a crop can plausibly hold: its area over a 16-pixel glyph (half for Latin), at least 12."""
    return max(12, round(max(width, 0) * max(height, 0) / (128 if latin else 256)))


def guard(text, width, height):
    """None when the decode is a runaway or longer than the crop can hold."""
    stripped = _ELLIPSIS.sub('…', ''.join(text.split()))
    if not stripped or is_runaway(stripped):
        return None
    letters = [ch for ch in stripped if ch.isalpha()]
    latin = bool(letters) and all(ch.isascii() for ch in letters)
    return None if len(stripped) > length_cap(width, height, latin) else text


class PaddleOCRVLMangaRecognizer(BaseRecognizer):
    name = 'paddleocr_vl_manga'
    readable_name = 'PaddleOCR-VL 1.8 Manga'
    config_entry = name
    model_url = f'https://huggingface.co/{VL_REPO}'
    requirements = ['torch', 'transformers', 'safetensors']
    languages = ['ja', 'ko', 'zh']
    threading_support = True
    capabilities = EngineCapabilities(regions=True, recognition_confidence=True)
    _family_for_payload = VL_FAMILY
    # Trained on boxes grown by min(12% of the long side, 30% of the short side, 4 px).
    RECOMMENDED_PROCESSING = {'deskew': True, 'crop_padding_mode': 'uniform', 'crop_padding_ratio': .3,
                              'crop_padding_limit': 4, 'reorder_text': False, 'normalization_nfkc': True}
    PARAMS = [
        Param('prompt', choices=Choice(['OCR:', 'OCR2:']), default='OCR:',
              help='OCR: reads the main text of a box. OCR2: reads only the smaller remaining text (asides, small sound effects).'),
        Param('keep_ruby', bool, False, help='Keep printed furigana as <rt>reading</rt> after its kanji. Off returns the plain text; the marked-up reading stays in recognition metadata.'),
        Param('precision', choices=Choice(['auto', 'fp32', 'bf16', 'fp16']), default='auto',
              help='auto: bf16 on a CUDA card that supports it, fp32 elsewhere.'),
        Param('batch_size', int, 8, min=1, max=64, help='Crops decoded together, grouped by area.'),
        Param('max_new_tokens', int, 96, min=1, max=512, help='Generated tokens per crop (about one per character). Longer decodes are runaways.'),
        Param('max_pixels', int, 1280 * 28 * 28, min=28224, max=4096 * 28 * 28,
              help='Vision pixel budget per crop; 1280x28x28 is the training and evaluation setting. Small crops are enlarged to 28,224 pixels.'),
        Param('runaway_guard', bool, True,
              help="Reject a decode that repeats a glyph or trigram, or holds more characters than the crop's area allows. The raw decode is kept in recognition metadata."),
        Param('device', str, 'auto', help='cpu/cuda/mps/auto. With 818M parameters this is the heaviest reader: expect seconds per crop on a CPU.'),
        Param('model_path', str, None, help=f'Local copy of the repository, with its {RELEASE} folder.'),
    ]

    def __init__(self, config=None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.params = resolve_params(type(self), config)
        # The runtime precision does not select a file.
        folder = resolve_family(VL_FAMILY, self.name, {**self.params, 'precision': 'bf16'}).parent
        for name in FILES:
            resolve_asset(VL_REPO, f'{RELEASE}/{name}', {'revision': VL_REVISION, **self.params}, self.name)
        self.device = device_preference(self.params)
        precision = self.params['precision']
        if precision == 'auto':
            precision = 'bf16' if self.device == 'cuda' and torch.cuda.is_bf16_supported() else 'fp32'
        dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[precision]
        self.model = AutoModelForImageTextToText.from_pretrained(
            str(folder), dtype=dtype, attn_implementation='sdpa', local_files_only=True).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
        self.processor.tokenizer.padding_side = 'left'
        self.size = {'shortest_edge': self.processor.image_processor.size['shortest_edge'],
                     'longest_edge': self.params['max_pixels']}
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': self.params['prompt']}]}]
        self.prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        self.torch = torch
        self.available = True

    def _greedy_recorder(self):
        """A logits processor keeping each step's greedy probability, not the vocabulary-wide scores."""
        torch = self.torch

        class Recorder:
            def __init__(self):
                self.probs = []

            def __call__(self, input_ids, scores):
                self.probs.append(torch.softmax(scores.float(), -1).max(-1).values)
                return scores
        return Recorder()

    def read(self, crops):
        """-> [(raw decode, mean greedy token probability)] in input order."""
        tokenizer = self.processor.tokenizer
        stop = {tokenizer.eos_token_id, tokenizer.pad_token_id}
        order = sorted(range(len(crops)), key=lambda i: crops[i].width * crops[i].height)
        out = [('', None)] * len(crops)
        for start in range(0, len(order), self.params['batch_size']):
            batch = order[start:start + self.params['batch_size']]
            inputs = self.processor(text=[self.prompt] * len(batch), images=[crops[i].convert('RGB') for i in batch],
                                    padding=True, return_tensors='pt', images_kwargs={'size': self.size}).to(self.device)
            recorder = self._greedy_recorder()
            with self.torch.inference_mode():
                # use_cache: the release's generation_config turns the cache off.
                generated = self.model.generate(**inputs, max_new_tokens=self.params['max_new_tokens'], do_sample=False,
                                                use_cache=True, logits_processor=[recorder])
            steps = self.torch.stack(recorder.probs, 1).cpu().tolist() if recorder.probs else [[] for _ in batch]
            for i, row, probs in zip(batch, generated[:, inputs['input_ids'].shape[-1]:].tolist(), steps):
                ids = row[:next((k for k, token in enumerate(row) if token in stop), len(row))]
                out[i] = (tokenizer.decode(ids, skip_special_tokens=True).strip(),
                          sum(probs[:len(ids)]) / len(ids) if ids else None)
        return out

    def recognize_texts(self, image, crops, detections=None):
        results = []
        for index, (raw, confidence) in enumerate(self.read(crops)):
            metadata = {'confidence_source': 'mean greedy token probability'}
            text = RUBY.sub('', raw)
            if self.params['runaway_guard'] and text and guard(text, *crops[index].size) is None:
                metadata.update(guard='runaway', raw_decode=raw)
                text, confidence = '', None
            elif text != raw:
                metadata['ruby_text'] = raw
                text = raw if self.params['keep_ruby'] else text
            results.append(RecognitionData(text, confidence=confidence, metadata=metadata,
                                           is_vertical=detections[index].is_vertical if detections else None))
        return OcrTextResult(results)
