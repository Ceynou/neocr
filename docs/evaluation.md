# Offline Evaluation Notes

The September 2026 verification used three locally annotated pages in
`test_ocr`: 009, 010 and 131. Text is manually annotated and boxes are
approximate. This is a development sample, not a representative benchmark or
a comparison with published model scores. No `.mokuro` file is ground truth.

## PP-OCRv6 Manga Line Pair

The default detector/recognizer pair used FP32 ONNX, documented detection
thresholds and pipeline recommendations, including conservative ruby
filtering. Matching uses geometry only (IoU at least 0.3) and is one-to-one.
Missing and extra text both count towards errors. CER here uses NFKC and
whitespace removal on both predictions and references; raw page CER is also
reported separately by the tool.

| Page | Native-line errors / reference characters | Native-line CER | Matched lines |
|---|---|---|---|
| 009 | 2 / 72 | 0.0278 | 15 / 15 |
| 010 | 2 / 47 | 0.0426 | 9 / 9 |
| 131 | 30 / 149 | 0.2013 | 16 / 18 |
| Total | 34 / 268 | 0.1269 | 40 / 42 |

This is **geometry-matched native-line CER**, not block or reading-order CER.
Line-only output does not reconstruct ground-truth speech-balloon blocks.
Normalized page-order CER was 0.403, 0.340 and 0.309 respectively; reading order,
some handwriting, small punctuation and false detections remain limitations.

The AnimeText/CTD/Hayai ONNX FP32 cascade also completed page 131. It retained
unassigned text and used five region-recovery crops, but region CER was 0.510
and native-line CER was 0.604. Those metrics measure different geometry units;
they must not be presented as equivalent to the line-pair score or as meeting
the former optimistic 2.x accuracy targets.

## Other Checks

Actual cached inference ran for PP-OCRv6 detection/recognition, ShadowB,
YomiToku v2.1, Manga OCR Mobile, PaddleOCR-VL manga, and Hayai ONNX. A known
Japanese crop was transcribed correctly by the four tested crop readers.
This verifies loading and execution, not accuracy on unseen pages.

The separate manga visual set is unlabelled. Inspected output preserves text,
balloon and panel classes, original-coordinate polygons and lossless masks;
some models still miss handwriting or split large text. Nested layout overlap
is expected and must not be suppressed as duplicate OCR.

Tests also cover a real local WebSocket control/OCR round trip, invalid request
errors, isolated request languages, JSON export, original-image transforms,
source metadata retention, explicit pipeline overrides and GUI migration.
Windows/macOS capture, remote services and unavailable model runtimes were
not exercised during this offline run. No dependencies or weights were
downloaded and the installed user environment/configuration was not changed.
