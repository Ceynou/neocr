# Model Parameters And Recommendations

Each adapter declares typed `PARAMS` with defaults, choices, bounds and help.
Only operational parameters that are actually wired into inference are
exposed. Invalid values fail with a descriptive error rather than silently
changing the user's selection.

Parameters may be overridden per pipeline stage:

```ini
[pipeline.reader]
detector = animetext
recognizer = hayai
detector.size = yolo12x
detector.conf_threshold = 0.425
recognizer.backend = onnx
recognizer.precision = fp32
```

Shared source/runtime sections and size/variant sections remain readable.
Pipeline overrides have priority. The GUI identifies shared overrides rather
than calling them model recommendations. Optional image/text processing is
not stored in shared model sections.

Context-dependent defaults use `parameter_defaults(selection)`: AnimeText's
reported F1 threshold depends on model size (n=.251, s=.272, m=.299, l=.426,
x=.425). These are author reference points, not universal accuracy guarantees.

Model recommendations have evidence and may differ by backend. Hayai's cached
card now recommends greedy Japanese decoding, not four beams. PP-OCRv6 manga
specifies DB thresholds .15/.25 and unclip 1.4. ShadowB specifies 1280 input,
.25 confidence, .7 IoU where applicable, and retina masks.

The model catalog distinguishes native output from inferred grouping,
orientation, and synthetic legacy reader containers. It records missing cards
and incomplete documentation explicitly. See [the catalog](../models.md).
