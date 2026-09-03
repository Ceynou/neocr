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

## 2. Execution algorithm

Given image `I`:

1. **Region pass**: `region_detector.detect_bboxes(I)` → regions
   `R = [r1..rn]` (pixel polygons + optional classes/masks/confidences
   preserved on the final result).
2. **Region padding**: each region box is dilated using the pipeline's
   crop padding policy (`crop_padding_mode`/`ratio`, resolved through
   `settings-layering.md`; `contact` by default) against the other
   regions only. Padded regions are clamped to the image.
3. **Line pass per region**: for each padded region `ri`:
   - crop `I` to `ri` and run `detector.detect_bboxes(crop)`;
   - translate every returned line detection (bounding box, polygon,
     mask, crop-local metadata) back to global coordinates by the crop
     offset (polygon + bbox; masks padded onto the global canvas lazily
     only if a consumer requests masks);
   - attach `group_id = i` (region index ⇒ paragraph grouping) and keep
     the line detector's own `line_id`/`group_id` renamed to
     `subgroup`/`subline` metadata (CTD chunk grouping survives intact
     within a region);
   - if the line detector returned a detection whose polygon exceeds the
     padded region by more than 20% of its area (a line spilling across
     the border), the detection is clamped to the region polygon.
4. **Orphan policy**: line detections from the region passes are the
   only ones kept — the line detector is never run on the full image,
   so orphan lines cannot occur by construction; text missed by the
   region detector is missed by the pipeline (accepted trade-off, per
   decision).
5. **Empty regions**: a padded region where the line pass returns zero
   detections is emitted as a **single detection** whose polygon is the
   padded region box, `group_id = i`, `metadata.empty_region = true`.
   The recognizer then reads the whole region crop (region detectors are
   chosen so that a region is roughly one text block / bubble).
6. **Recognition + assembly**: unchanged pair pipeline behavior
   (recognizer over line crops — or region crops for empty regions —
   then grouped assembly). CTD's pre-rectified line crops propagate as
   today.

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
