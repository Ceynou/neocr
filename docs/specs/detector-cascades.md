# Region And Line Pipelines

`region_detector`, `detector`, and `recognizer` describe at most two detection
stages. A unified engine cannot be combined with these stages.

## Correctness Rules

- Run the line detector at full-page scale. Resizing each region separately
  changes what it detects and can fragment text.
- Keep every native layout detection, including non-text classes, in
  `layout_regions`. Only declared text classes are candidates for OCR.
- Assign a line to the best covering text region; prefer the smaller region
  when coverage ties. Record the inferred relationship separately from native
  metadata.
- Credible lines outside all regions survive by default and are marked
  `unassigned`. Region misses must not automatically erase line-detector text.
- Whole-region recovery is allowed only for sufficiently confident text
  regions with insufficient coverage by the union of **all** existing lines.
  Never compute coverage solely from lines assigned to that region.
- Region recovery crops are not padded a second time. Regions and true lines
  retain distinct `granularity`; region rectangles are not native line boxes.
- Keep crop images and coordinate transforms together. Trimming restores
  pixel polygons by translation, not by multiplying them by image dimensions.
- Rectify a quadrilateral from the corner whose first edge points closest to
  +x, so slanted lines keep their orientation: a column leaning past
  atan(thickness/length) must stay a tall crop. Ordering corners by x then y
  turns it into a wide crop rotated clockwise, which line readers read backwards.
- Validate equal recognition and crop counts. Sorting crops must not scramble
  which text belongs to each box.

## Nested Regions

Region-level detections (a region detector, or a detector of region
granularity) are deduplicated within each text class before assignment.
`region_contain_action = merge` (default) clusters boxes largest first and
unions every box with at least `region_contain_thresh` (0.8) of its area inside
a container, keeping the highest score: a balloon detected together with its
own columns becomes one region whatever the scores. `drop` removes boxes inside
a higher-scored kept box, which fails when the fragment outscores the block;
`keep` returns the detector output. Different classes are never compared, so
panels, balloons and text keep their legitimate nesting. Merged regions record
`nested_regions` in their metadata.

Detectors whose `detect_bboxes` accepts `nms` (AnimeText's ONNX variant) return
raw candidates unless `region_nms` is enabled. On the local 12-page set (block
F1 at IoU 0.5), merge alone matched or beat IoU suppression plus merge, and no
suppression at all collapses precision to about 0.1; see the evaluation notes.

## Line Grouping And Block Recognition

`join_fragments` runs on line-detector output, after lines are assigned to
regions when there is a region stage: only pieces in one region, or outside
every region, are joined, so lines of neighbouring balloons are not glued
together. It merges pieces of one line that the detector split at a long dash, a wide space or a panel border.
Measured along the axis of the more elongated piece, the other must run the
same way (unless it is a single square glyph), be centred on that axis within
a tenth of the thickness, be at most 1.35 times thicker or thinner, and lie at
most `fragment_gap` (2.0) thicknesses away. The joined line is the minimum-area
rectangle around both and keeps every piece's layout ID. Neighbouring columns,
ruby beside a body line and separate balloons stacked in one column are offset
sideways by a fifth of the thickness or more on the local pages, so they stay
apart even at a gap of 3. Detector line IDs and groups are respected.

`group_lines` clusters lines that no detector or region stage grouped, with
Chimahon's line merger (PR #41): breadth-first, a line joins a block when one
member passes a pairwise test of rotation, density, thickness ratio, gap in
line widths and alignment, oriented by the larger line. Lines keep their own
geometry; only paragraph membership changes. The test assumes boxes that hug
the glyphs, as Chimahon's OCR engines return: a detector whose boxes carry a
crop margin reports the glyphs' own extent as `text_polygon` metadata
(PP-OCRv6: its contour expanded at the card's unclip 1.4), and grouping uses
that. Joined fragments merge their text extents too.

`split_regions` (recommended when a region detector and a line detector are
combined) separates balloons that the region detector returned as one region,
and gathers the lines outside every region into blocks. Two lines belong
together when, measured along the longer one, they run within 15 degrees of
each other, are at most 2.2 times thicker or thinner, share half the length of
the shorter one, lie at most `split_gap` (0.9) thicknesses apart and start, end
or are centred within 1.6 thicknesses. Lines of similar size whose boxes
overlap, pieces of one line up to 0.6 thicknesses apart and thin lines hugging
a thicker one (ruby) stay together too. Blocks are the connected components.
Like grouping, it uses `text_polygon`. Both parts keep `parent_region_id`, so
the ruby filter still compares their lines. Joined lobes of one balloon come
out as two blocks when their columns are staggered.

`recognition_unit = block` reads each block of two or more logical lines as
one crop: the union rectangle of its lines, with pixels farther than a quarter
of the median line thickness from every line set to the crop's border colour.
The text is split back onto the lines in reading order by, in order of
preference: the recognizer's character boxes; whitespace in text without Latin
letters when it yields exactly one segment per line; an `aligner` stage's
character boxes, transferred to the recognizer's text by sequence alignment;
or each line's length over its thickness. Character placement minimizes
distance to the line polygons under a monotonic constraint, so concatenating a
block's lines reproduces its text apart from whitespace at line boundaries.
Chunks of one long line are aligned as one line. Lines left without text
are dropped from the paragraph and marked in their layout region.

## Cleanup

`min_line_confidence` hides lines read with a lower recognizer confidence
before duplicate and ruby filtering, recording the reason `low confidence`;
lines without a confidence are kept. It is off by default because confidence
scales differ between recognizers; PP-OCRv6 recommends 0.5, the drop score of
PaddleOCR's own pipeline. Hidden lines never act as duplicates of other lines.

Conservative duplicate filtering requires near-identical geometry and ordered
text similarity. A longer string or a bag of shared characters is not proof of
a duplicate. Genuine repeated dialogue in different locations survives.

Ruby filtering follows Chimahon's hybrid filter (PR #41): a kanji-free line
containing kana (Latin only beside katakana) whose thickness is at most 0.75
of a kanji line's, lying within 30% of that line's thickness to its right
(vertical body) or above it (horizontal body). Lines in different known
containers are never compared. The filter also hides some dialogue: short kana
columns beside kanji (`おれも`, `わよー`). It removes far more ruby than that, but
a reader that leaves ruby out by itself recommends `furigana_filter = False`
(charspot), and then it stays off. Filtered elements remain in layout diagnostics
with a reason and raw transcription.

## Output

Native and inferred metadata remain available through reordering and JSON
serialization. Panel/balloon/text containment is legitimate overlap, not an
OCR duplicate. The reader-facing paragraph tree is retained, with additive
region IDs and a compact layout collection.

## Validation

Use geometry-linked tests for original-image boxes, trimming, chunking, mask
round trips, missing regions and duplicate recovery. `test_ocr` sidecars are
annotations; `mokuro_test` is a visual test set, never ground truth. Do not
optimize to an overlap count by deleting valid text. The old 2.x CER omitted
extra predictions and is not comparable to corrected scores.
