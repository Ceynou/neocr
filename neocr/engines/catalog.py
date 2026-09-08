"""Capability evidence used by configuration and transport, not guessed from extensions.

Model-card links identify the reference checked for each adapter. 'Adapter'
evidence means the local cache had no substantive card; it is not presented as
an independently verified author recommendation.
"""

MODEL_EVIDENCE = {
    'animetext': ('model card', 'https://huggingface.co/deepghs/AnimeText_yolo',
                 'Single text_block class; regions, not individual lines. Confidence defaults depend on size.'),
    'ctd': ('vendored inference', 'https://github.com/kha-white/comic-text-detector',
            'Block detector, line quadrilaterals and a page-level semantic mask. Direction/grouping are geometric estimates.'),
    'hayai': ('model card and ONNX signatures', 'https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2',
              'Reads crops in ja/zh/ko/en; no native text geometry. Current card recommends greedy Japanese decoding and repetition_penalty=1.'),
    'manga_ocr': ('adapter and cached Transformers config', 'https://huggingface.co/kha-white/manga-ocr-base',
                  'Japanese crop text only; no line/word segmentation or recognition confidence. Cache lacks a model README.'),
    'meiki': ('adapter', 'https://github.com/rtr46/meikiocr',
              'Detector emits line boxes/scores; recognizer emits character boxes/scores. No native words or paragraphs. Cached repos lack READMEs.'),
    'ndl_deim': ('upstream README and source', 'https://github.com/ndl-lab/ndlocr-lite',
                 '17 layout classes and character-count buckets, not character-level geometry; Japanese document domain.'),
    'ndl_parseq': ('upstream README and source', 'https://github.com/ndl-lab/ndlocr-lite',
                   'Japanese line transcription with 30/50/100 character models; rotation is preprocessing, not native orientation detection.'),
    'ndlocrlite': ('upstream README and source', 'https://github.com/ndl-lab/ndlocr-lite',
                  'DEIM layout + PARSEQ + inferred XY-cut reading order. Layout classes are kept independently of OCR paragraphs.'),
    'yomitoku_dbnet': ('upstream config and strict weights', 'https://huggingface.co/KotaroKinoshita/yomitoku-text-detector-dbnet-open-beta',
                      'ResNet50 DBNet produces text quads/scores. No panels or words. Family preprocessing is verified against installed upstream code.'),
    'yomitoku_dbnet_v2_1': ('strict checkpoint and runtime', 'https://huggingface.co/KotaroKinoshita/yomitoku-text-detector-dbnet-v2_1',
                         'Card is a placeholder. ResNet50 DBNet state matches strictly and cached inference is tested; thresholds are family starting values, not author claims.'),
    'yomitoku_parseq': ('vendored source', 'https://huggingface.co/KotaroKinoshita/yomitoku-text-recognizer-parseq-open-beta',
                       'Line text and sequence confidence; no word/character geometry. Charset/model shape must match the selected variant.'),
    'koharu': ('model card', 'https://huggingface.co/mayocream/koharu-layout-rfdetr-seg-2xl-1152',
               'Text, onomatopoeia, bubble and panel boxes/masks. No OCR or reading order. CUDA recommended, not an OS restriction.'),
    'shadowb': ('model card and cached inference', 'https://huggingface.co/ShadowB/Manga109-panel-balloon-text-yolov26-segmentation',
                'frame=0, text=1, balloon=2. Native masks/boxes/scores; no OCR, ruby label, or reading order. Retina masks recommended.'),
    'ppocr_v6_det': ('model card and cached inference', 'https://huggingface.co/Kellenok/PP-OCRv6_manga',
                     'Text contours/quads and contour confidence from a DB map. Recommended thresh=.15, box_thresh=.25, unclip=1.4.'),
    'ppocr_v6_rec': ('model card and cached inference', 'https://huggingface.co/Kellenok/PP-OCRv6_manga',
                     'Japanese/Chinese line text and CTC probabilities; no native glyph boxes. Input height 48; vertical crops rotated counterclockwise.'),
    'manga_ocr_mobile': ('model card, signatures and cached inference', 'https://huggingface.co/bluolightning/manga-ocr-mobile',
                         'Japanese crop recognizer; FP16 LiteRT encoder/decoder, not a detector. Aspect padding and cache positions validated locally; card omits full preprocessing details.'),
    'paddleocr_vl_manga': ('model card and cached inference', 'https://huggingface.co/sorryhyun/paddleocr-vl-1.6-manga-lora',
                           'Japanese manga/SFX crop reader, not a full-page detector. Requires base + LoRA + tuned vision tower. OCR: prompt, 48-token cap, use_cache=True.'),
}

SERVICE_NOTES = {
    'gvision': 'Cloud service: native symbol/word geometry; line grouping is synthesized by this adapter.',
    'glens': 'Remote service response supplies paragraphs/lines/words; no native symbol geometry. Availability depends on the service.',
    'bing': 'Remote service with region/line/word output; coordinate contract must follow the service, not inferred from field names.',
    'azure': 'Cloud document reader: words/lines/paragraphs. Supported languages and formats depend on the selected service model.',
    'ocrspace': 'Cloud overlay contains words/lines, not symbols. Engine version and account constrain languages/features.',
    'screenai': 'Platform-specific native library and resources. Symbol/word/line geometry; paragraph grouping is synthesized.',
    'avision': 'macOS Vision: recognized lines with boxes; languages depend on OS revision. Not available on Linux/Windows.',
    'alivetext': 'macOS VisionKit: line/word geometry; main-thread run-loop restrictions. OS language support is not a fixed model guarantee.',
    'winrtocr': 'Local Windows OCR language packs, or explicitly configured remote bridge. Native words; line boxes synthesized.',
    'oneocr': 'Windows native engine or remote bridge; no verified fixed Japanese/English-only language restriction.',
    'easyocr': 'Library detection plus recognition, model-specific language selection. Native text polygons/scores, not symbol geometry.',
    'rapidocr': 'Library detection/recognition pipeline. Available language and runtime models depend on the selected configuration.',
}


def evidence_for(engine):
    info = MODEL_EVIDENCE.get(engine.name)
    if info:
        return {'verification': info[0], 'source': info[1], 'notes': info[2]}
    return {'verification': 'adapter; no cached model card', 'source': getattr(engine, 'model_url', None),
            'notes': SERVICE_NOTES.get(engine.name, 'Capability documentation still needs verification.')}
