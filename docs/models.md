# Model Capabilities And Evidence

The engine registry exposes the same evidence notes in the config editor and
WebSocket configuration payload. Recommendations are starting points from
cards or supported inference code, not guarantees of accuracy on every page.
No model weights are included in the package.

## Local Models

| Engine | Native output / language | Reference and recommendations |
|---|---|---|
| `animetext` | Region boxes and confidence; one `text_block` class. No native line boxes, masks, or orientation. Manga/anime detection domain, not a recognition-language limit. | [AnimeText card](https://huggingface.co/deepghs/AnimeText_yolo). Reported F1 thresholds n=.251, s=.272, m=.299, l=.426, x=.425. Keep per-size recommendations distinct from experimental low thresholds. The `pt` variant runs through Ultralytics (internal NMS); the `onnx` variant runs on onnxruntime and returns raw candidates (centred 114-grey letterbox, sigmoid scores), deduplicated by nested-region merging. |
| `hayai` | Crop text in Japanese, Chinese, Korean and English. No glyph/word/line localization. | [Card](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova), v2.7, pinned revision. Plain PyTorch, greedy; 128 to 512 patches chosen from the crop. Same text as the release code on 110/110 local blocks. No ONNX export exists. |
| `meiki` detector | Text-line boxes and scores. | [Upstream implementation](https://github.com/rtr46/meikiocr). Cached model README unavailable. Letterboxing and target-size scaling are matched to the ONNX contract. |
| `meiki` recognizer | Character detections, boxes, text and scores; Japanese/English focus. Not native word segmentation. | Same upstream implementation. Horizontal and vertical models; punctuation-weighted scores are identified as adjusted confidence. |
| `hayai_seg` | Boxes, masks, scores and four classes: text, onomatopoeia, bubble, panel. No OCR or reading order. | `variant` [26m](https://huggingface.co/JustANormalTinkerer/hayai-yolo26m-segmentation-better) (default) or [26l](https://huggingface.co/JustANormalTinkerer/hayai-yolo26l-segmentation) (better panels). Raw ONNX export; confidence .25, IoU .7, input 1024. Boxes and scores match Ultralytics. |
| `manga_rtdetr` | Boxes and scores of text, onomatopoeia, bubble and panel; body and face with `characters`. No masks, OCR or reading order. | [Card](https://huggingface.co/tori29umai/rtdetrv4-x-manga109s_v4), pinned revision, no licence stated. ONNX at 1280. Thresholds text .25 and onomatopoeia .35 instead of the card's .5 (docs/evaluation.md). |
| `ppocr_v6_det` | Manga-tuned DB line contours/quads and scores; optional page probability map. No panel/balloon classifier. | [Card](https://huggingface.co/Kellenok/PP-OCRv6_manga). `version` v0.3 (default), v0.2 or v0.1. Defaults tuned on the local ground truth (docs/evaluation.md): longest side 1536, threshold .10, box score .55, unclip 2.5; the card demonstrates 960, .15, .25, 1.5. |
| `ppocr_v6_rec` | Japanese/Chinese line text and CTC token confidence; no native glyph boxes. | Same card and versions, each with its own dictionary. Height 48, dynamic width, BGR input, vertical crops rotated counterclockwise. Recommends hiding reads under confidence 0.5. |
| `paddleocr_vl_manga` | Manga/SFX crop text in Japanese, Korean and Chinese; no localization. Mean greedy token probability as confidence. | [Card](https://huggingface.co/sorryhyun/paddleocr-vl-1.8-manga-ft), folder v1.2, pinned revision, merged weights. Printed ruby comes as `<rt>` markup and is removed unless `keep_ruby` is set. Runaway decodes are rejected. |
| `manga_ocr_charspot` | Japanese text-box text with per-character boxes and heatmap scores in learned reading order; ruby removed by the model. With a region detector the lines come from these characters; with a line detector it reads whole blocks and recommends no ruby filter. Writes `……` as `…` and shortens long dashes. | Cards: v2 [base](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base) (default `variant`), [small](https://huggingface.co/muscgab/manga-ocr-charspot-v2-small), [tiny](https://huggingface.co/muscgab/manga-ocr-charspot-v2-tiny), [nano](https://huggingface.co/muscgab/manga-ocr-charspot-v2-nano), pinned revisions. ONNX; `precision` fast (default) or fp32, nano fp32 only. |
| `manga_ocr_ar` | Japanese text-box text with token probabilities. | [Card](https://huggingface.co/muscgab/manga-ocr-ar-experimental), branch `ns3-98k`, pinned revision; experimental. Same text as the release code on 110/110 local blocks. |
| `manga_text_mask` | Text pixels of a crop; no boxes or text. | [Card](https://huggingface.co/muscgab/manga-text-mask-birefnet). `variant` coverage (default) or glyph; masks identical to the release code on 16/16 crops each. |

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
| `screenai` | Symbol, word and line geometry; paragraphs from its block numbers, adjacent ones merged. Ruby is filtered by neocr. Packages exist for Windows, macOS and Linux x86-64; not downloaded without permission. Run on Linux, December 2026. |
| `avision` | macOS text observations/line boxes; no native word segmentation in this adapter. |
| `alivetext` | macOS VisionKit line/word boxes; run-loop restrictions. |
| `winrtocr` | Windows native words; merged line boxes. Language packs are OS-dependent. |
| `oneocr` | Native Windows or explicitly configured remote line/word boxes. No verified fixed ja/en-only restriction. |

## Runtime Verification

Offline smoke tests use the actual cached files, not mock models. The tested
environment is Linux, Python 3.14, torch 2.14 / torchvision 0.29, Transformers
5.16.1, PEFT 0.20, ONNX Runtime 1.27 and Ultralytics 8.4.141.

The PP-OCRv6 detector/recognizer and PaddleOCR-VL manga reader execute with cached assets. A
known Japanese crop was read correctly by PP-OCRv6 and PaddleOCR-VL. A smoke test is not a claim about accuracy on unlabelled pages.

ncnn 20261020 has two faults the adapters avoid. It uploads 3D fp32 arrays whose
plane size is not a multiple of four incorrectly to Vulkan (seen on an RX 580,
RADV), and its CPU RMSNorm segfaults, so `backend = ncnn` requires Vulkan.

Model masks are serialized losslessly with shape, dtype and origin. All
classes are returned even when not recognized. Filtering of confirmed ruby or
duplicates leaves the source region and diagnostic reason available.

Removed models' cached files are left untouched. The removed region detector
and the Manga OCR TFLite and Mobile readers do not appear as selectable engines; an
affected named pipeline reports the missing model and suggested alternatives.
