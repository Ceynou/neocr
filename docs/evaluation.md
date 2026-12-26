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

## October 2026: Regions, Ruby, Line Grouping And Block Recognition

Twelve locally annotated pages in `ground_truth/` (mokuro-format sidecars with
blocks, line quadrilaterals and text; 109 blocks, 217 lines). The same caveats
apply: a small development sample, matched by geometry, extra text counted.

**Nested regions** (AnimeText ONNX variant at 640 px; block precision/recall at
IoU 0.5 with greedy matching, as comictxt's evaluation):

| Detector | Handling | P | R | F1 |
|---|---|---|---|---|
| m, conf .40 | merge @ .8 (default) | 0.897 | 0.881 | 0.889 |
| m, conf .40 | IoU NMS + merge | 0.897 | 0.881 | 0.889 |
| m, conf .40 | drop @ .8 | 0.875 | 0.899 | 0.887 |
| m, conf .40 | IoU NMS only | 0.846 | 0.908 | 0.876 |
| m, conf .40 | raw candidates | 0.096 | 0.908 | 0.173 |
| n, conf .40 | merge @ .8 | 0.918 | 0.817 | 0.864 |
| n, conf .40 | IoU NMS only | 0.865 | 0.826 | 0.845 |

The port reproduces comictxt's reference (m@640, conf .40, merge @ .8: F1
0.889). NMS before merging made no difference on these pages.

**Ruby filter** (PP-OCRv6 detector and recognizer with the 3.0.0 settings, v0.1
at 960 px, native-line scores):

| Filter | Lines removed as ruby | Native-line CER | Extra / missing characters |
|---|---|---|---|
| none | 0 | 0.337 | 204 / 74 |
| 3.0.0 rules | 44 | 0.229 | 78 / 82 |
| Chimahon hybrid | 48 | 0.213 | 68 / 74 |

Missing characters equal the unfiltered baseline: no annotated line was removed.

**Line grouping and block recognition** (PP-OCRv6 detector with the 3.0.0
settings; region and native lines matched at IoU 0.3; page CER over
concatenated, normalized text):

| Recognizer | Unit | Region CER | Native-line CER | Page CER | Time, 12 pages (CPU unless noted) |
|---|---|---|---|---|---|
| ppocr_v6_rec | lines, ungrouped | 1.426 | 0.212 | 0.538 | 13 s |
| ppocr_v6_rec | lines, grouped | 0.383 | 0.212 | 0.429 | 13 s |
| manga_ocr_charspot | lines, grouped | 0.441 | 0.293 | 0.476 | 17 s |
| manga_ocr_charspot | blocks (own boxes) | 0.367 | 0.283 | 0.430 | 10 s |
| manga_ocr_nar | lines, grouped | 0.397 | 0.216 | 0.451 | 56 s |
| manga_ocr_nar | blocks (line length) | 0.292 | 0.508 | 0.428 | 28 s |
| manga_ocr_nar | blocks + charspot aligner | 0.266 | 0.241 | 0.419 | 32 s |
| manga_ocr_cpt | lines, grouped | 0.374 | 0.201 | 0.446 | 54 s |
| manga_ocr_cpt | blocks + charspot aligner | 0.288 | 0.246 | 0.432 | 31 s |
| hayai_nova (ncnn, RX 580) | lines, grouped | 0.402 | 0.237 | 0.453 | 60 s |
| hayai_nova (ncnn, RX 580) | blocks + charspot aligner | 0.286 | 0.274 | 0.436 | 41 s |

Grouping changes paragraphs only, so native-line scores are unchanged while
region scores improve about fourfold. Text-box readers read blocks better
than lines (on ground-truth crops, NAR CER 0.082 on blocks vs 0.113 on lines),
but splitting block text by line length misplaces it; character boxes from
charspot restore line accuracy. Before its placeholder filter, NAR's
native-line CER was 0.716 because it emits the AnimeText-OCR placeholder
sentence for specks and artwork.

## October 2026: PP-OCRv6 Manga Defaults

The PP-OCRv6 pair (`ppocr_v6_det` + `ppocr_v6_rec`, nothing else) was tuned
end to end on the same twelve pages with `neocr.benchmark`'s scorer: lines
matched one-to-one at IoU 0.3, missing and extra text counted, NFKC and
whitespace removal. Annotations as of 2026-10-30 (1,091 characters, after
two corrections in 083 and 131). The settings were chosen on these pages and
there is no held-out set, so the final figure is optimistic.

| Step (cumulative) | Native-line CER | Errors (extra / missing) | Region CER | Page CER |
|---|---|---|---|---|
| 3.0.0 defaults: v0.1, 960 px, thresh .15, box .25, unclip 1.4 | 0.210 | 229 (68 / 74) | 0.380 | 0.427 |
| v0.2 detector and recognizer | 0.182 | 198 (62 / 66) | 0.269 | 0.413 |
| detector 1536 px, thresh .10, box .70, unclip 2.2 | 0.128 | 140 (27 / 45) | 0.217 | 0.405 |
| upright rectification of slanted lines | 0.117 | 128 (27 / 45) | 0.212 | 0.402 |
| `min_line_confidence` 0.5 | 0.113 | 123 (21 / 48) | 0.211 | 0.398 |
| `join_fragments`, gap 2 (**new defaults**) | **0.098** | 107 (13 / 48) | **0.187** | 0.392 |

Removing one change from the new defaults: no upright rectification 0.119,
no confidence cutoff 0.103, no fragment joining 0.113, the card's detector
values 0.143, the v0.1 recognizer 0.124; FP16 models score the same as FP32.
Detection in two scales, crop padding or masking, width stretching, other
resize filters, binary-map dilation, blurring halftone, choosing among crop
variants or orientations by confidence, and larger `min_size` did not help.
On the annotated line quadrilaterals alone (no detection), v0.2 reads at
0.068: detection now costs about a third of the remaining errors.

- **v0.2** misses fewer lines and reads rare kanji and SFX better, as the
  model card reports.
- **Detector values**: 1536 px keeps 1500-pixel scans at native size, where
  the card's 960 px misses small kana and merges neighbouring columns.
  Generous unclip keeps whole glyphs and long dashes in the crop; a high
  contour score drops most artwork. The generous boxes narrow the gaps that
  the Chimahon merger measures and joined neighbouring balloons (region CER
  0.311 at this step), so the detector also reports each line's extent at
  the card's unclip 1.4 and lines are grouped on that (0.217); crops and
  output geometry keep the generous box. At 1536 px, unclip 2.0-2.3 with
  contour score .5-.8 scores 0.098-0.108, but the result is sharp in
  `max_side` (1504 px 0.112, 1552 px 0.102, 1472 px 0.118, 1600 px 0.138),
  mostly through page 032's slanted balloon: treat 0.098 as a tuned best case.
- **Upright rectification** fixes a bug, not a tuning choice: columns leaning
  more than atan(thickness/length), about 14 degrees for four characters, were
  rectified into wide crops rotated clockwise and read backwards (page 032
  dropped from 0.31 to 0.12).
- **Confidence cutoff**: PaddleOCR's own drop score. Reads under 0.5 were
  artwork read as text (`@`, `前古`, `ミヨ`) and one misread line.
- **Fragment joining** reunites `ちは` / `―っス` (split at a long dash) and two
  dates split before the weekday (`8月25日` / `(火)` across a panel border,
  `1月22日` / `(金)` across a wide space).

The same detector defaults help the other pipelines built on `ppocr_v6_det`:
charspot blocks now score region 0.213 / native-line 0.161 (0.367 / 0.283
above), and NAR blocks with the charspot aligner 0.173 / 0.141 (0.266 /
0.241). Page CER also depends on block order and moves less.

Of the 107 remaining errors, 44 are annotation conventions or omissions
rather than misreadings: an unannotated `………` thought balloon on 027 (9
extra characters) and the stylized `チーーーン……` SFX (11 missing), stretched
dashes transcribed one per character cell (`ちはーーーっス`, `おお〜〜〜`,
`なーー`, lone strokes as `ーー`: 17), `は…` on 036 where the image shows six
dots (3), and `斃しに行く` on p_062 annotated as one line across two columns
(4). The rest are mostly small handwriting in 083's crowd scene (26 more
errors, lines missed or merged), large stylized SFX on p_073 and genuine
misreadings.


## December 2026: New Models And Defaults

Twelve pages, 110 blocks, 1,106 normalized characters. The remarks above on this
small sample apply: a difference of ten characters is 0.009. Sections above
this one name engines that have since been removed.

`neocr_benchmark --sweep NAME=V1,V2` (repeatable) tries every combination of
settings on annotated pages. Besides the best score it reports the score when
each page is read with the values that were best on the *other* pages.

**Pipelines** (PP-OCRv6 v0.3 line detector unless noted; block readers use
charspot as aligner; seconds for all pages on a Ryzen 5 2600, the encoders of
AR, Hayai and CPT on an RX 580):

| Pipeline | Native-line CER | Region CER | Time |
|---|---|---|---|
| **AnimeText m@640 + ppocr_v6_rec, lines (new default)** | **0.089** | 0.118 | 8-11 s |
| AnimeText m@640 + hayai, blocks | 0.118 | **0.105** | 28 s |
| AnimeText m@640 + manga_ocr_ar, blocks | 0.122 | 0.110 | 22 s |
| ... with artwork masked (`mask_crops`) | 0.124 | 0.116 | 56 s |
| AnimeText m@640 + charspot base, blocks | 0.124 | 0.113 | 18 s |
| ppocr_v6_rec, lines | 0.089 | 0.239 | 8 s |
| hayai_seg + ppocr_v6_rec, lines | 0.089 | 0.211 | 9 s |
| hayai, lines | 0.112 | 0.269 | 33 s |
| manga_ocr_ar, lines | 0.117 | 0.277 | 32 s |
| charspot base, lines | 0.118 | 0.271 | 28 s |
| manga_ocr_cpt, lines | 0.137 | 0.290 | 21 s |
| ndl_deim + ppocr_v6_rec | 0.264 | 1.396 | 12 s |
| ctd + ppocr_v6_rec | 0.276 | 0.307 | 9 s |
| meiki pair | 0.377 | 0.434 | 5 s |
| ndl_deim + ndl_parseq | 0.494 | 1.610 | 17 s |
| ndlocrlite | 0.591 | 0.613 | 17 s |

**Region detector** (same pair, region CER): m@640 0.118 at confidence .3-.4,
s@640 0.107, m@960 0.131, x@640 0.156. s and m differ by twelve characters; m is
the default because it beat n in the October block comparison, where s was not tried.

**PP-OCRv6 v0.3**: sweeps over side 960-1792, unclip 1.8-2.6, thresholds,
confidence cutoff and fragment gap found nothing better than the existing
defaults by more than four characters, so they stay. The sweep of side and
unclip scores 0.089, or 0.100 on pages it was not chosen on.

**ncnn on an RX 580**, against the original runtime on the CPU:

| Model | CPU | Vulkan fp32 | Vulkan fp16 | Agreement |
|---|---|---|---|---|
| ppocr_v6_det, per page | 202 ms | 104 ms | 85 ms | same number of boxes on 12 pages |
| hayai_seg, per page | 923 ms | 296 ms | 165 ms | same number of boxes on 4 pages |
| ndl_deim, per page | 739 ms | 411 ms | 514 ms | same number of boxes on 6 pages |
| manga_ocr_ar, 24 blocks | 9.4 s | 3.2 s | 2.5 s | same text |
| hayai, 24 blocks | 8.4 s | 4.4 s | 4.1 s | same text |
| manga_ocr_cpt, 24 blocks | 4.6 s | 2.1 s | 2.0 s | same text |
| ppocr_v6_rec, 24 blocks | 0.2 s | 0.4 s | 0.4 s | same text; the CPU is faster |

**Look-ahead** (CPU only, same text): 10.0 to 9.2 s with ppocr_v6_rec and 19.8
to 17.5 s with charspot.

PaddleOCR-VL 1.8 was not scored: it is slow and memory-hungry on this computer.

**Queued WebSocket requests** (neokuro, 36 pages, AnimeText + PP-OCRv6 with both
detectors on the RX 580): about 60 s one page at a time with masks in the
answers, 8.7 s with eight requests in flight and `layout_masks = false`. Same
mokuro pages. Most of the difference is the masks: 5 to 14 MB per answer.

### Removed Engines And Screen AI

An engine stays if it is faster, more accurate or reads more languages than the
others. On the table above `manga_ocr_cpt`, `ctd`, `ndl_deim`, `ndl_parseq` and
`ndlocrlite` do none of these and were removed. These are manga pages: the NDL
models are made for book scans, which were not tested.

Same twelve pages, CPU only:

| Pipeline | Native-line CER | Region CER | Time |
|---|---|---|---|
| manga_ocr_cpt, blocks (removed) | 0.155 | 0.149 | 45 s |
| charspot base, blocks | 0.124 | 0.113 | 21 s |
| AnimeText m@640 + ppocr_v6_rec, lines | 0.089 | 0.118 | 9.5 s |
| screenai | 0.412 | 0.420 | 5 s |
| screenai, without ruby filter and paragraph merging | 0.468 | 0.725 | 5 s |
| screenai, `light_mode` | 1.137 | 1.120 | 2 s |
| meiki pair | 0.377 | 0.434 | 4 s |

### Experimental PP-OCRv6 Detectors

Branch `exp` of Kellenok/PP-OCRv6_manga (e3ec39a) has tiny, small and medium
detectors. Scored inside AnimeText m@640 + `ppocr_v6_rec` over sides 960-1536,
unclip 1.5-2.5 and box scores .4-.7; the best setting of each, with the current
v0.3 searched in the same way (errors of 1,106 characters):

| Detector | Setting (side, unclip, box) | Line errors | Region errors | Detector time, CPU |
|---|---|---|---|---|
| v0.3, previous defaults | 1536, 2.2, .70 | 98 | 130 | 0.16 s |
| **v0.3, new defaults** | 1536, 2.5, .55 | 94 | 112 | 0.16 s |
| exp tiny | 1280, 2.2, .70 | 111 | 121 | 0.12 s |
| exp small | 1536, 2.2, .55 | 94 | 102 | 0.30 s |
| exp medium | 1536, 2.2, .55 | 93 | 104 | over 1 s |
| exp medium INT8 | 1280, 1.9, .40 | 186 | 181 | about as fp32 |

They were not adopted: no fewer line errors, slower, and on 32 unlabelled pages
small dropped dialogue that v0.3 reads. `detector.model_path` still loads them.

Around the new defaults (unclip 2.35-2.8, box .5-.6) lines stay at 91-98 and regions
at 112-128. Charspot blocks are unchanged (137 to 136 lines, 125 to 124 regions);
without AnimeText lines go from 98 to 102 and regions from 264 to 260.

### Charspot Without A Line Detector

With a region detector, the lines of `manga_ocr_charspot` now come from its own
characters and reading order. Same twelve pages, AnimeText m@640 on the CPU
(errors of 1,106 characters; seconds for all pages):

| Pipeline | Line errors | Region errors | Time |
|---|---|---|---|
| AnimeText + PP-OCRv6 pair | 94 (0.085) | 112 (0.101) | 10.2 s |
| AnimeText + charspot base | 140 (0.127) | 140 (0.127) | 16.4 s |
| AnimeText + charspot small | 155 (0.140) | 162 (0.146) | 12.8 s |
| AnimeText + charspot nano | 184 (0.166) | 185 (0.167) | 9.8 s |
| AnimeText + PP-OCRv6 lines + charspot base, blocks | 135 (0.122) | 124 (0.112) | 21.4 s |

The settings of the PP-OCRv6 pair were tuned on these pages; charspot's were not.
Text AnimeText misses cannot be read without a line detector: 48 characters of
balloons, against 21 with one.
