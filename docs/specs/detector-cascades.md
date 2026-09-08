# Region And Line Pipelines

`region_detector`, `detector`, and `recognizer` describe at most two detection
stages. A unified engine cannot be combined with these stages.

## Correctness Rules

- Run the line detector at full-page scale. Resizing each region separately
  changes CTD's behavior and can fragment text.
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
- Validate equal recognition and crop counts. Sorting crops must not scramble
  which text belongs to each box.

## Cleanup

Conservative duplicate filtering requires near-identical geometry and ordered
text similarity. A longer string or a bag of shared characters is not proof of
a duplicate. Genuine repeated dialogue in different locations survives.

Ruby filtering requires local parent text, compatible orientation, kana
content, relative glyph thickness and plausible placement. Filtered elements
remain in layout diagnostics with a reason and raw transcription.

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
