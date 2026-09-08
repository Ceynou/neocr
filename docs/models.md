# Model Capabilities And Evidence

The engine registry exposes the same evidence notes in the config editor and
WebSocket configuration payload. Recommendations are starting points from
cards or supported inference code, not guarantees of accuracy on every page.
No model weights are included in the package.

## Local Models

| Engine | Native output / language | Reference and recommendations |
|---|---|---|
| `animetext` | Region boxes and confidence; one `text_block` class. No native line boxes, masks, or orientation. Manga/anime detection domain, not a recognition-language limit. | [AnimeText card](https://huggingface.co/deepghs/AnimeText_yolo). Reported F1 thresholds n=.251, s=.272, m=.299, l=.426, x=.425. Keep per-size recommendations distinct from experimental low thresholds. |
| `ctd` | Blocks, line quadrilaterals and a page-level semantic text mask. Direction and reading order are geometry-derived. | [Vendored CTD inference](https://github.com/kha-white/comic-text-detector). Prepared/rectified crops are not padded or rectified twice. Long-line chunks carry explicit transforms. |
| `hayai` | Crop text in Japanese, Chinese, Korean and English. No glyph/word/line localization. | [Torch card](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2), [ONNX card](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2-onnx). Current cached card recommends greedy Japanese decoding, repetition penalty 1.0, and NFKC/control-whitespace/CJK-space cleanup. Normalization preserves raw text. |
| `manga_ocr` | Japanese crop text; no native boxes or recognition confidence. | [Repository](https://huggingface.co/kha-white/manga-ocr-base), cached configuration and adapter. Cached README unavailable. Uses explicit BertJapaneseTokenizer loading, including Transformers 5 compatibility. |
| `meiki` detector | Text-line boxes and scores. | [Upstream implementation](https://github.com/rtr46/meikiocr). Cached model README unavailable. Letterboxing and target-size scaling are matched to the ONNX contract. |
| `meiki` recognizer | Character detections, boxes, text and scores; Japanese/English focus. Not native word segmentation. | Same upstream implementation. Horizontal and vertical models; punctuation-weighted scores are identified as adjusted confidence. |
| `ndl_deim` | 17 document-layout classes, boxes, confidence and predicted character-count buckets. | [NDLOCR-Lite README/source](https://github.com/ndl-lab/ndlocr-lite). Text blocks, figures, ruby and tables remain in layout data; recognition selects line classes. |
| `ndl_parseq` | Japanese line text; 30/50/100-character cascade. No native text geometry or output confidence. | Same NDL source. Required vertical rotation is model preprocessing. |
| `ndlocrlite` | NDL layout and line text, with geometric XY-cut reading order. | Same NDL source. Reading order is not a native neural-model output. Non-text classes are exported independently of paragraphs. |
| `yomitoku_dbnet` | Text quads and contour scores. | [Open-beta repository](https://huggingface.co/KotaroKinoshita/yomitoku-text-detector-dbnet-open-beta), installed upstream config and strict state dict. Family starting values include .2 map threshold, .5 contour threshold, unclip 2.0. |
| `yomitoku_dbnet_v2_1` | ResNet50 DBNet text quads and scores. | [v2.1 card](https://huggingface.co/KotaroKinoshita/yomitoku-text-detector-dbnet-v2_1) is a placeholder. Cached weights load strictly against the architecture and produce detections. Preprocessing/thresholds are family starting values, not independently documented v2.1 recommendations. |
| `yomitoku_parseq` | Line text and sequence confidence, no word or character boxes. Japanese/English charset. | [Repository](https://huggingface.co/KotaroKinoshita/yomitoku-text-recognizer-parseq-open-beta), vendored architecture/tokenizer. Base and small variants must use their actual dimensions and weights; not interchangeable labels. |
| `koharu` | Boxes, masks, scores and four classes: text, onomatopoeia, bubble, panel. No reading order or text-to-bubble relation prediction. | [Card](https://huggingface.co/mayocream/koharu-layout-rfdetr-seg-2xl-1152). RF-DETR 1.7.0, resolution 1152, thresholds .25/.20/.50/.50, CUDA recommended. `xyxy`, `mask`, `class_id`, `confidence` are the documented output fields. |
| `shadowb` | YOLO26s instance segmentation: frame=0, text=1, balloon=2, boxes/masks/scores. No OCR or ruby class. | [Card](https://huggingface.co/ShadowB/Manga109-panel-balloon-text-yolov26-segmentation). Input 1280, conf .25, IoU .7 where applicable, `retina_masks=True`. Keep nested panel/balloon/text detections; OCR only text. |
| `ppocr_v6_det` | Manga-tuned DB line contours/quads and scores; optional page probability map. No panel/balloon classifier. | [Kellenok card](https://huggingface.co/Kellenok/PP-OCRv6_manga). ONNX FP32/FP16; longest side 960, DB threshold .15, contour score .25, constant-offset unclip 1.4. Semantic maps are not per-instance masks. |
| `ppocr_v6_rec` | Japanese/Chinese line text and CTC token confidence; no native glyph boxes. | Same Kellenok card. Height 48, dynamic width, BGR input, vertical crops rotated counterclockwise, matching 18,708-symbol dictionary. |
| `manga_ocr_mobile` | Japanese crop text, no geometry. | [Mobile preview card](https://huggingface.co/bluolightning/manga-ocr-mobile). Cached v1_fp16 encoder, four-layer decoder and tokenizer. Aspect-preserving square padding and decoder position handling were checked against cached signatures and sample inference. The card does not fully specify normalization; the exposed family baseline is explicitly identified as such. |
| `paddleocr_vl_manga` | Japanese manga/SFX crop text, no full-page detection or localization. | [sorryhyun card](https://huggingface.co/sorryhyun/paddleocr-vl-1.6-manga-lora). Requires PaddleOCR-VL-1.6 base + PEFT LoRA + tuned vision tower/projector. `OCR:` prompt, greedy decode, 48-token evaluation cap, `use_cache=True`, approximately 12% tight-crop margin and orientation-preserving deskew. Long/multi-line SFX and runaways remain documented limitations. |

## Service And OS Adapters

These are retained adapters, not newly validated services. Their credentials,
OS resources and online availability are checked only when explicitly used.
No remote calls or Windows/macOS inference were performed during this offline
change. Absent substantive cached model cards, the UI identifies adapter-level
evidence rather than asserting independent author verification.

| Engine | Geometry supported by the adapter |
|---|---|
| `gvision` | Symbols, words, paragraphs; line grouping synthesized from service breaks. |
| `glens` | Paragraphs, lines, words and corresponding boxes; no symbols. |
| `bing` | Regions, lines and words from service responses. |
| `azure` | Document paragraphs, lines, words and geometry; features/languages depend on service model. |
| `ocrspace` | Words and overlay lines; line boxes synthesized. |
| `screenai` | Symbol, word and line geometry; paragraph grouping synthesized. Local binary is platform-specific and is not downloaded without permission. |
| `avision` | macOS text observations/line boxes; no native word segmentation in this adapter. |
| `alivetext` | macOS VisionKit line/word boxes; run-loop restrictions. |
| `winrtocr` | Windows native words; merged line boxes. Language packs are OS-dependent. |
| `oneocr` | Native Windows or explicitly configured remote line/word boxes. No verified fixed ja/en-only restriction. |
| `easyocr` | Recognized text quads and confidence. No symbol localization. |
| `rapidocr` | Library text boxes/transcriptions; recognition languages depend on selected models. Cache-only loading preflights detector/classifier/recognizer files and requires an embedded ONNX character dictionary, avoiding library fallback downloads. |

## Runtime Verification

Offline smoke tests use the actual cached files, not mock models. The tested
environment is Linux, Python 3.14, torch 2.14 / torchvision 0.29, Transformers
5.16.1, PEFT 0.20, ONNX Runtime 1.27, LiteRT 2.2 and Ultralytics 8.4.141.

The new PP-OCRv6 detector/recognizer, YomiToku v2.1, ShadowB segmentation,
Mobile reader and PaddleOCR-VL manga reader execute with cached assets. A
known Japanese crop was read correctly by PP-OCRv6, Mobile, Hayai ONNX and the
manga LoRA. A smoke test is not a claim about accuracy on unlabelled pages.

Model masks are serialized losslessly with shape, dtype and origin. All
classes are returned even when not recognized. Filtering of confirmed ruby or
duplicates leaves the source region and diagnostic reason available.

Removed models' cached files are left untouched. The removed region detector
and old Manga OCR TFLite conversion do not appear as selectable engines; an
affected named pipeline reports the missing model and suggested alternatives.
