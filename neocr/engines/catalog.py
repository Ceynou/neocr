"""Capability evidence used by configuration and transport, not guessed from extensions.

Model-card links identify the reference checked for each adapter. 'Adapter'
evidence means the local cache had no substantive card; it is not presented as
an independently verified author recommendation.
"""

MODEL_EVIDENCE = {
    'animetext': ('model card', 'https://huggingface.co/deepghs/AnimeText_yolo',
                 'Single text_block class; regions, not individual lines. Confidence defaults depend on size. The ONNX variant returns raw candidates: nested-region merging deduplicates them, region_nms adds IoU suppression.'),
    'hayai': ('model card, release code and cached inference', 'https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova',
              'v2.7 Supernova. Reads crops in ja/zh/ko/en; no native text geometry. Greedy decoding. Same text as the release code on 110/110 local blocks.'),
    'meiki': ('adapter', 'https://github.com/rtr46/meikiocr',
              'Detector emits line boxes/scores; recognizer emits character boxes/scores. No native words or paragraphs. Cached repos lack READMEs.'),
    'manga_rtdetr': ('model card and comparison on annotated pages', 'https://huggingface.co/tori29umai/rtdetrv4-x-manga109s_v4',
                     'Text, onomatopoeia, bubble, panel, body and face boxes and scores. No masks, OCR or reading order. Card draws at confidence .5; neocr defaults (text .25, onomatopoeia .35) were chosen on annotated pages. No licence stated.'),
    'hayai_seg': ('model card, graph metadata and comparison with Ultralytics', 'https://huggingface.co/JustANormalTinkerer/hayai-yolo26m-segmentation-better',
                  'Text, onomatopoeia, bubble and panel boxes, scores and instance masks. No OCR, ruby class or reading order. Card settings: confidence .25, IoU .7.'),
    'ppocr_v6_det': ('model card and cached inference', 'https://huggingface.co/Kellenok/PP-OCRv6_manga',
                     'Text contours/quads and contour confidence from a DB map. v0.3 by default. Card demo values thresh=.15, box_thresh=.25, unclip=1.5 at 960; neocr defaults (1536, .10, .55, 2.5) were tuned on the local ground truth.'),
    'ppocr_v6_rec': ('model card and cached inference', 'https://huggingface.co/Kellenok/PP-OCRv6_manga',
                     'Japanese/Chinese line text and CTC probabilities; no native glyph boxes. v0.3 by default. Input height 48; vertical crops rotated counterclockwise.'),
    'paddleocr_vl_manga': ('model card and cached inference', 'https://huggingface.co/sorryhyun/paddleocr-vl-1.8-manga-ft',
                           'Manga/SFX crop reader, not a full-page detector. Merged fine-tune of PaddleOCR-VL 1.8 (folder v1.2, pinned revision). It writes ruby as markup, removed unless keep_ruby is set. Greedy, area-batched, with a runaway guard.'),
    'manga_ocr_charspot': ('model card, release code and cached inference', 'https://huggingface.co/muscgab/manga-ocr-charspot-v2-base',
                           'Japanese text-box reader by character detection with learned reading order: per-character boxes and heatmap scores, ruby removed in the model, no decoder. With a region detector its characters also give the text lines. base by default; small, tiny and nano are faster. Code and weights Apache-2.0.'),
    'manga_ocr_ar': ('model card, release code and cached inference', 'https://huggingface.co/muscgab/manga-ocr-ar-experimental',
                     'Autoregressive Japanese text-box reader, branch ns3-98k, marked experimental by its author. Character probabilities, no geometry. Same text as the release code on 110/110 local blocks.'),
    'manga_text_mask': ('model card, release code and cached inference', 'https://huggingface.co/muscgab/manga-text-mask-birefnet',
                        'Text pixels of a crop; no boxes, text or classes. coverage (the card\'s default) or glyph weights. Same masks as the release code on 16/16 local crops for each.'),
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
}


def evidence_for(engine):
    info = MODEL_EVIDENCE.get(engine.name)
    if info:
        return {'verification': info[0], 'source': info[1], 'notes': info[2]}
    return {'verification': 'adapter; no cached model card', 'source': getattr(engine, 'model_url', None),
            'notes': SERVICE_NOTES.get(engine.name, 'Capability documentation still needs verification.')}
