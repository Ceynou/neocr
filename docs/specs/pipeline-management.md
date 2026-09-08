# Pipeline Management

Named `[pipeline.NAME]` sections describe a detector/recognizer pair, a
region-plus-line cascade, a recognizer-only crop reader, or a unified engine.
Pipeline names use lowercase letters, digits and underscores.

```ini
[general]
engines = reader
allow_model_downloads = false

[pipeline.reader]
detector = shadowb
recognizer = hayai
recognizer.backend = onnx
recognizer.precision = fp32
preload = true
```

The explicit `engines` preload list overrides per-pipeline flags. Unloaded
pipelines remain available through the tray, CLI and WebSocket. A missing or
removed engine is not substituted silently. Bare region+line+recognizer names
use the same loader and cache as named pipelines. Load failures are reported
without terminating subsequent requests.

Processing is pipeline-local: recommendations, then explicit pipeline
overrides, then validated per-request overrides. Global tabs configure input,
output destination, capture, connections and application lifecycle only. The
pipeline Output group chooses text versus JSON and text separators.
Language changes on a request initialize a separately cached engine instance;
they do not relabel or mutate an already-loaded engine's language.

## Model Roles

Native region detectors supply region boxes and optional masks/classes. Native
line detectors supply line geometry. Crop recognizers do not thereby acquire
line or character localization capability. The editor disables unsupported
processing and explains why in a tooltip.

All detected layout classes are returned independently from the OCR paragraph
tree. `layout_regions` records original-image normalized boxes, pixel polygons,
source stage, labels/IDs, confidence and compact masks. Masks use lossless
`zlib+base64`, with dtype, shape, and pixel origin. Inferred parent links are
marked as inferred; nested text, balloons and panels are legitimate overlaps.
For DPI-scaled window captures, `image_properties.source_width/source_height`
retain the native pixel dimensions for polygons and masks. The existing
`width/height` fields still describe the scaled window coordinates.

Existing `paragraphs` output remains readable by older clients. Region-only
compatibility lines carry `granularity = region`; clients must not interpret
them as model-detected individual text lines. `raw_text` and diagnostics permit
review of normalization and filtered ruby/duplicates without losing evidence.
Repeated file exports replace a JSON document rather than appending invalid
concatenated JSON. Input files are deleted only after successful OCR/output.

## Migration

The editor backs up an existing file on explicit Save and removes global
processing entries. Selected models, pipeline overrides, credentials and paths
remain. Removed engine references require a replacement selection; model
caches are never deleted. Recommendations are visible even if a user keeps
custom parameter values.
