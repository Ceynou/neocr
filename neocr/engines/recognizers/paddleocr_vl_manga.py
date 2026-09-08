"""sorryhyun manga crop reader: PaddleOCR-VL-1.6 + LoRA + tuned vision tower.

Apache-2.0 weights. The adapter alone is NOT this model: both adapter and
tower.safetensors must be applied to the base, as its model card specifies.
"""

from ..models import ModelFamily, ModelSpec, device_preference, resolve_repository
from ...pipeline.base import BaseRecognizer, Choice, Param, resolve_params
from ...pipeline.data_types import EngineCapabilities, OcrTextResult, RecognitionData


LORA_REPO = 'sorryhyun/paddleocr-vl-1.6-manga-lora'
BASE_REPO = 'PaddlePaddle/PaddleOCR-VL-1.6'
LORA_FAMILY = ModelFamily('paddleocr_vl_manga', [ModelSpec(
    'adapter_model.safetensors', repo_id=LORA_REPO, backend='transformers', precision='bf16')])


class PaddleOCRVLMangaRecognizer(BaseRecognizer):
    name = 'paddleocr_vl_manga'
    readable_name = 'PaddleOCR-VL 1.6 Manga LoRA'
    config_entry = name
    model_url = f'https://huggingface.co/{LORA_REPO}'
    requirements = ['torch', 'transformers', 'peft', 'safetensors']
    languages = ['ja']
    capabilities = EngineCapabilities(regions=True)
    _family_for_payload = LORA_FAMILY
    RECOMMENDED_PROCESSING = {'deskew': True, 'crop_padding_mode': 'contact',
                              'crop_padding_ratio': .12, 'reorder_text': False,
                              'normalization_nfkc': True}
    PARAMS = [
        Param('base_model', str, BASE_REPO, help='Required PaddleOCR-VL-1.6 base model ID or cached local directory.'),
        Param('model_path', str, None, help='Local adapter directory containing adapter_config.json, adapter_model.safetensors and tower.safetensors.'),
        Param('device', str, 'auto', help='cpu/cuda/mps/auto; this 0.9B model is substantially heavier than Hayai.'),
        Param('precision', choices=Choice(['auto', 'fp32', 'bf16', 'fp16']), default='auto',
              help='Auto uses FP32 on CPU and BF16 on a compatible GPU; never silently run an unsupported datatype.'),
        Param('max_new_tokens', int, 48, min=1, max=512, help='Model-card evaluation cap is 48. Increase for longer dialogue; short crops can exhibit repeated-character runaways.'),
        Param('prompt', str, 'OCR:', help='Crop OCR prompt used during fine-tuning.'),
        Param('use_cache', bool, True, help='Recommended explicitly by the model card; base generation_config disables it and is much slower.'),
        Param('repetition_penalty', float, 1.0, min=1.0, max=2.0, help='1.0 reproduces model-card decoding. Larger values may suppress legitimate repeated SFX.'),
    ]

    def __init__(self, config=None):
        import torch
        from pathlib import Path
        from peft import PeftModel
        from safetensors.torch import load_file
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.params = resolve_params(type(self), config)
        self.device = device_preference(self.params)
        adapter = Path(resolve_repository(LORA_REPO, self.params))
        base = resolve_repository(self.params['base_model'], {'offline': self.params.get('offline')})
        for name in ('adapter_config.json', 'adapter_model.safetensors', 'tower.safetensors'):
            if not (adapter / name).is_file():
                raise FileNotFoundError(f'{name} is required for the full manga LoRA model: {adapter}')
        precision = self.params['precision']
        if precision == 'auto':
            precision = 'bf16' if self.device == 'cuda' and torch.cuda.is_bf16_supported() else 'fp32'
        dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[precision]
        model = AutoModelForImageTextToText.from_pretrained(base, dtype=dtype,
                    attn_implementation='sdpa', local_files_only=True)
        model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True).merge_and_unload()
        tower = load_file(str(adapter / 'tower.safetensors'))
        state = model.state_dict()
        if any(key not in state or state[key].shape != tensor.shape for key, tensor in tower.items()):
            raise ValueError('Fine-tuned vision tower does not match the base PaddleOCR-VL architecture')
        model.load_state_dict(tower, strict=False)
        self.model = model.to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        self.processor.tokenizer.padding_side = 'left'
        self.torch = torch
        self.available = True

    def recognize_texts(self, image, crops, detections=None):
        results = []
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': self.params['prompt']}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        for index, crop in enumerate(crops):
            inputs = self.processor(text=[prompt], images=[crop.convert('RGB')], return_tensors='pt').to(self.device)
            with self.torch.inference_mode():
                output = self.model.generate(**inputs, max_new_tokens=self.params['max_new_tokens'],
                            do_sample=False, use_cache=self.params['use_cache'], repetition_penalty=self.params['repetition_penalty'])
            text = self.processor.tokenizer.decode(output[0, inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
            results.append(RecognitionData(text, is_vertical=detections[index].is_vertical if detections else None))
        return OcrTextResult(results)
