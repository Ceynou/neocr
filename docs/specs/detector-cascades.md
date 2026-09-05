# Specification: Detector Cascades

Status: draft (v2.1 target)
Scope: pairing a *region* text detector (no line boxes) with a *line*
detector before recognition — e.g. `animetext yolo12x` (text regions) →
`ctd` (line quads + masks) → `hayai` (recognizer). Implemented as a
separate pipeline key; the plain `detector` slot keeps its meaning.

## 1. Configuration

```ini
[pipeline.manga_x]
region_detector = animetext      ; optional stage 1
detector = ctd                   ; line detector (stage 2)
recognizer = hayai               ; stage 3

[animetext]
size = yolo12x
[animetext.yolo12x]
conf_threshold = 0.2
iou = 0.6
```

Rules:

- `region_detector` is valid only in pipeline sections and in websocket
  requests; it is mutually exclusive with `unified`.
- **Depth limit 2**: exactly one region detector + one line detector.
  A `region_detector` without `detector` is an error (a region detector
  is not a line detector; use plain `detector` + `recognizer` instead).
  Configurations chaining three detectors are rejected at parse time
  with a clear message.
- Any detector engine may serve as either stage; the registry marks
  which role each engine fits via capabilities
  (`lines + line_bounding_boxes` → line-capable; engines without line
  boxes are region-only). Using a line-capable engine as region detector
  is allowed (its lines are ignored in that role — warning logged).
- Bare-name resolution extends to cascades in the websocket protocol
  only via named pipelines or explicit three fields; no
  `animetext+ctd+hayai` string chaining (keeps `+` unambiguous for
  pair names).

## 2. Execution algorithm (assignment design, v2.1 as implemented)

Empirical note: the originally specified per-region line pass (running
the line detector inside each padded region crop) re-scales the line
detector's input and fragments/duplicates lines (measured: 28 lines
predicted vs 15 ground truth on the reference page). The implemented
design keeps the line detector at its native full-image scale and uses
regions for gating and grouping:

1. **Region pass**: `region_detector.detect_bboxes(I)` → regions
   `R = [r1..rn]`; boxes optionally shrunk toward their center by the
   `region_shrink` setting (default 1.0 — region detectors trained with
   generous padding may benefit from ~0.85).
2. **Line pass**: `detector.detect_bboxes(I)` once, on the full image.
3. **Assignment**: each line is assigned to the region containing the
   largest fraction of its area (≥ 50%); `group_id = region index`
   (⇒ paragraph grouping), the line detector's own group becomes
   `subgroup` metadata. Lines outside every region are dropped (orphan
   policy).
4. **Empty-region fallback**: regions with zero assigned lines whose
   area is not already covered by assigned-line text
   (`region_fallback_coverage`, default 0.5) and above
   `region_fallback_min_conf` (default 0) emit a single
   whole-region detection (`metadata.empty_region = true`) which the
   recognizer reads as one crop. Overlapping fallbacks are deduplicated
   keeping the highest confidence (`region_fallback_overlap`, default
   0.5); fallbacks whose recognition yields no text are dropped at
   assembly. Paragraphs born from fallbacks carry
   `detection_metadata.fallback = true`.
5. **Recognition + assembly**: unchanged pair pipeline behavior;
   region-level metadata (class, confidence, polygon) is attached to
   each paragraph's `detection_metadata`.

Measured on the test set (animetext yolo12x conf 0.1 / iou 0.6 /
imgsz 1280 → ctd → hayai): CER 0.155 vs 0.208 for the plain
ctd+hayai pair, line recall 0.96 vs 0.91, line IoU 0.80,
blocks matched 22/23, paragraph IoU 0.77.

Vertical flag handling: the region's `is_vertical` (when the region
detector provides it) is inherited by empty-region detections; line
detections keep the line detector's own vertical flags.

## 3. Result shape

- Regions become **paragraphs**: paragraph `i` bounding box = merged
  lines of region `i` (for empty regions, the recognized word box).
- Region-level metadata (class label, confidence, mask reference) is
  attached to `Paragraph` via a new optional field
  `Paragraph.detection_metadata` (dict) — additive, JSON-serializable,
  optional elsewhere.
- Example JSON effect for `animetext + ctd + hayai` on a manga page:
  paragraphs keyed by bubble, lines rectified by CTD, text by Hayai.

## 4. Capability composition

Effective pipeline capabilities for `region + line + recognizer`:

- text-level caps (symbols/words/lines + boxes) = recognizer caps AND
  line-detector box availability (as for pairs);
- `paragraphs + paragraph_bounding_boxes` = true (regions);
- `classes`, `detection_confidence` = region detector's (region-level)
  OR'd with line detector's confidence capability;
- `masks` = region detector masks OR line detector masks (whichever
  provides them; both present → region masks referenced at paragraph
  level, line masks at line level).

The picker / `--list-engines` / websocket payload surface the composed
values automatically from this rule table.

## 5. Notes and rationale

- Why regions before lines (not the reverse): line detectors without
  region context (CTD) fragment SFX and drop isolated stylized text the
  region detector catches; the cascade lets a strong general region
  detector gate a specialized line detector. The reverse order is
  equivalent to the plain pair pipeline.
- Cost: one extra detector pass per region (each at region
  resolution, typically cheaper than a full-page pass at original
  resolution). The benchmark harness gains a cascade column
  (region/line/recognizer timing split).
- Future (out of scope): N-ary cascades, region classifiers that skip
  non-text regions (koharu panel/bubble classes), reading-order-aware
  region sorting (ndlocrlite already provides its own).

## 6. Acceptance criteria

- `animetext(yolo12x) + ctd + hayai` runs on the test images and
  produces paragraphs keyed by region with CTD-rectified lines.
- A region with no lines yields a paragraph whose text is the
  recognizer's reading of the whole region crop.
- Setting `crop_padding_mode = none` disables step 2 (line passes run on
  raw region boxes).
- A line detection translated back to global coordinates stays within
  its padded region (clamping invariant, unit-tested with synthetic
  boxes).
- Configuring three chained detectors or `region_detector` without
  `detector` fails at parse time with a specific error message.
- `--list-engines` shows the cascade example pipeline with composed
  capabilities without loading weights.
