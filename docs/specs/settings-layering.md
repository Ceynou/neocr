# Specification: Settings Layering

Status: draft (v2.1 target)
Scope: layered pre/post-processing settings with the precedence
**request > pipeline > model > global**, and the externalization of text
normalization out of engines.

## 1. Precedence model

```
effective = merge(global, model(s), pipeline, request)
```

- `global` — `[general]` section of the config file / CLI defaults.
- `model` — one source **per engine** in the pipeline (region detector,
  line detector, recognizer, unified). A model only contributes the
  settings it declares override rights for (see §3); engine *parameters*
  (`model-parameters.md`) are NOT part of this merge — they stay in
  engine sections.
- `pipeline` — `[pipeline.<name>]` section.
- `request` — websocket JSON OCR request fields (highest).

Resolution algorithm: start from the global dict; for each model source
in pipeline order (region detector → line detector → recognizer; or the
unified engine), overlay its declared override keys; overlay the pipeline
section; overlay the request. **Deep merge** for nested values (dicts
merge per-key, scalars/lists replace). First-set-wins is never used: the
outermost layer that mentions a key decides it.

Engines declare override rights via an optional class attribute:

```python
SETTING_OVERRIDES = ['language', 'crop_padding_mode']   # keys this engine may pin
```

with instance values populated from its config section. Example:
`hayai` pins nothing by default; a user may set
`[hayai] language = ko` because Korean text fed through hayai should not
be treated as Japanese by downstream filtering.

## 2. Setting catalog (layerable)

| Key | Type | Default (global) | Applied where |
|---|---|---|---|
| `language` | str (`ja`,`en`,`zh`,`ko`,`ar`,`ru`,`el`,`he`,`th`, else Latin) | `ja` | recognizer selection hints, language filtering, reorder |
| `crop_padding_mode` | `contact`/`uniform`/`none` | `contact` | pipeline crop stage |
| `crop_padding_ratio` | float 0–1 | `0.3` | pipeline crop stage |
| `reorder_text` | bool | `true` | post-processing (TextFiltering) |
| `furigana_filter` | bool | `true` | post-processing (requires reorder) |
| `merge_close_paragraphs` | bool | `true` | post-processing (requires reorder) |
| `support_center_aligned_text` | bool | `false` | post-processing (requires reorder) |
| `join_lines` / `join_paragraphs` | bool | `false` | output formatting |
| `line_separator` / `paragraph_separator` | str (escape-decoded) | `" "` | output formatting |
| `output_format` | `text`/`json` | `text` | output formatting |
| `normalization_nfkc` | bool | **`false`** | text normalization stage (§4) |
| `normalization_h2z` | bool | **`false`** | text normalization stage |
| `normalization_cjk_spaces` | bool | **`false`** | text normalization stage |
| `normalization_strip_control` | bool | **`false`** | text normalization stage |
| `regex_filter` | str (regex) | empty | text filtering stage |

Explicitly **global-only** (runtime behavior, not model processing —
layering them would be ambiguous or harmful):

`read_from*`, `write_to`, `delay_seconds`, `websocket_port`, `obs_*`,
`notifications`, `tray_icon`, `show_log_at_startup`, `combo_*`,
`screen_capture_*` (all of them: area, delay, stabilization, line
recovery, regex application *timing*, wayland persistence),
`pause_at_startup`, `auto_pause`, `delete_images`, `skip_existing_images`,
`verbosity`, `engines`, `pipeline_cache_max`, `backend_preference`.

These keep their current `[general]`-only semantics.

## 3. Model-level override rights (initial assignment)

| Engine | May pin | Rationale |
|---|---|---|
| `hayai` | `language`, `normalization_*` | multilingual; official normalization preset |
| `manga_ocr`, `ndl_parseq`, `yomitoku_parseq`, `meiki` (rec) | `language` | ja-specialized |
| `ctd`, `ndl_deim`, `meiki`, `lordtrilink`, `animetext`, `yomitoku_dbnet`, `koharu` | `crop_padding_mode`, `crop_padding_ratio` | detection geometry |
| unified engines | `language`, `normalization_*`, `regex_filter` | full-pipeline engines |
| `ndlocrlite` | `language`, `reorder_text` (pins `false`: supplies its own reading order) | |

A model source that pins `reorder_text = false` (ndlocrlite) makes the
pipeline skip generic reordering because the engine already produced
reading order — this is why ndlocrlite is a unified engine rather than a
plain pair.

## 4. Text normalization (externalized)

**All engines stop normalizing internally.** Concretely:

- `manga_ocr` recognizer no longer applies `jaconv.h2z` — it returns raw
  model output.
- `yomitoku_parseq` no longer applies `unicodedata.normalize("NFKC", …)`.
- Any future engine must return raw model text.

Normalization becomes an ordered pipeline stage in `processing/output.py`
running **before** line joining/separators, controlled by the four
`normalization_*` flags (all default off, resolved through the layering
merge):

1. `normalization_strip_control` — collapse `[\r\n\t]+` to a space.
2. `normalization_nfkc` — `unicodedata.normalize("NFKC", text)`.
3. `normalization_h2z` — `jaconv.h2z(text, ascii=True, digit=True)` on
   lines containing CJK text (same heuristic as today's post-processor).
4. `normalization_cjk_spaces` — remove whitespace **only between CJK
   characters** (official Hayai scheme):
   `cjk = r'[\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf\uac00-\ud7af]'`,
   `re.sub(f'({cjk})\\s+({cjk})', r'\1\2', text)`,
   then collapse remaining runs of whitespace to a single space and strip.

The combined Hayai preset (`nfkc` + `strip_control` + `cjk_spaces`) is
offered as the named preset `hayai_official` in the config editor and as
a shorthand object in websocket requests
(`"normalization": "hayai_official"` expands to the three flags).

Compatibility note: 2.0 behavior for manga_ocr pipelines is restored by
setting `normalization_h2z = true` globally (the migration section of
`pipeline-management.md` mentions this for users who want the old
output). The default config ships with normalization off, matching the
opt-in decision.

## 5. Where each layer is applied

- **Pre-processing** (crop padding, language hint): resolved at
  `OcrPipeline` construction and at crop time; per-request values rebuild
  a lightweight per-request pipeline view (weights are reused; only the
  resolved settings object differs).
- **Post-processing** (reorder, furigana, joins, separators,
  normalization, regex filter, output format): the effective settings
  object travels with each OCR call (`OutputResult.__call__` receives a
  resolved `Settings` instead of reading `config` globals), so two
  pipelines (or two concurrent requests) with different settings can
  coexist.
- `TextFiltering` is constructed per settings object (it currently reads
  config in `__init__`); the frame-diff machinery keeps its own state per
  instance.

## 6. Request layer (websocket)

The JSON OCR request may carry any layerable key directly:

```json
{"type": "ocr", "pipeline": "manga",
 "language": "ko",
 "normalization": "hayai_official",
 "crop_padding_ratio": 0.4,
 "image": "..."}
```

Request keys are validated against the catalog (§2); unknown keys are
rejected with an error frame instead of being silently ignored. Requests
can never override global-only settings.

## 7. Acceptance criteria

- With `global: normalization_h2z=false`, `[pipeline.a] recognizer=manga_ocr`,
  and `[pipeline.b] recognizer=manga_ocr, normalization_h2z=true`, the
  same image produces raw half-width digits via pipeline a and
  zenkaku via pipeline b.
- A websocket request with `language` changes the language filtering for
  that request only.
- No engine class calls `jaconv`, `unicodedata.normalize`, or any other
  normalization on its output path (grep-verifiable).
- `TextFiltering` instances are per-pipeline/per-request; changing one
  pipeline's `reorder_text` does not affect another's frame diffing.
- Screen-capture settings remain global: a per-pipeline
  `screen_capture_delay_seconds` entry is ignored with a warning at
  config parse time.
