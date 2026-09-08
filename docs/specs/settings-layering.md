# Pipeline Processing

This specification replaces the former global/model/pipeline processing chain.
Optional processing is owned by pipelines only. Required model preprocessing
(channel order, input normalization, cache positions and dictionary decoding)
stays in the model adapter and cannot be disabled as a cleanup preference.

## Resolution

1. Start with conservative pipeline defaults.
2. Apply the selected adapters' documented recommendations.
3. Apply explicit pipeline overrides, including `false` and empty regexes.
4. Apply validated per-request overrides to that invocation only.

`neocr/pipeline/settings.py` is the single schema for labels, help, types,
choices, limits and grouping. The GUI, CLI and WebSocket advertise this schema.
Shared model sections never contribute optional image/text processing.

## Editor

There is no global Processing tab. Each pipeline dialog contains Models,
Image Preparation, Detection & Layout, Text Cleanup and Output. A setting
shows Recommended or Customized; its tooltip explains effects, constraints
and possible text loss. Changing models does not silently overwrite explicit
overrides. Restore Recommendations removes processing overrides, not model
paths or credentials.

Ruby filtering and line ordering require real line geometry. They are not
offered as a way to split opaque text returned by a region-only recognizer.
Preserve uncertain text; do not remove short dialogue by size alone.

Normalization operates on structured line text as well as text output, with
the original transcription retained as `raw_text`. It does not normalize a
concatenated display string and accidentally change block separators.

## Migration

On explicit editor Save, create a `.before-pipeline-processing.bak` backup
before removing global/shared-model processing keys. Existing pipeline
overrides remain. Configuration loading itself is read-only and performs no
downloads. CLI processing arguments are transient overrides for that run,
not persistent global configuration.
