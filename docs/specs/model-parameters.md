# Specification: Model Parameters

Status: draft (v2.1 target)
Scope: a single declarative schema describing every tunable parameter of
every engine, consumed by the config file parser, the config editor,
`--list-engines`, and the websocket config payload. Includes per-variant
overrides and the completeness audit of current engines.

## 1. Parameter schema

Declared as class metadata on every engine:

```python
from neocr.pipeline.base import Param, Choice

class AnimeTextYoloDetector(...):
    PARAMS = [
        Param('size', choices=Choice(['yolo12n','yolo12s','yolo12m','yolo12l','yolo12x']), default='yolo12s',
              help='Model size (speed/accuracy tradeoff)'),
        Param('variant', choices=Choice(['pt','onnx']), default='pt', help='Model backend variant'),
        Param('conf_threshold', float, default=0.25, min=0.0, max=1.0, help='Confidence threshold'),
        Param('iou', float, default=0.7, min=0.0, max=1.0, help='NMS IoU threshold'),
        Param('max_det', int, default=300, min=1, help='Max detections per image'),
        Param('imgsz', int, default=1024, min=64, max=4096, help='Inference image size'),
        Param('agnostic_nms', bool, default=False, help='Class-agnostic NMS'),
        Param('half', bool, default=False, help='FP16 inference (GPU only)'),
        Param('device', str, default='auto', help='cpu/cuda/mps/auto'),
    ]
```

`Param(name, type, default, choices?, min?, max?, help, layer='model')`.
Rules:

- Every engine constructor reads its config dict **through the schema**:
  unknown keys warn, wrong types coerce or error, out-of-range values
  clamp with a warning.
- The schema is the only place defaults live. Engine code has no
  separate hardcoded fallbacks.
- `help` strings are single sentences; they surface in the config editor
  tooltips, `--list-engines` and the websocket payload.

Consumption points:

| Consumer | Use |
|---|---|
| config parser | validates/coerces `[engine]` and `[engine.variant]` sections (§3) before engines see them |
| config editor | renders per-engine parameter widgets automatically (dropdown for `Choice`, checkbox for bool, spinbox with min/max for numbers) — the hand-written `engine_config_options` table is deleted |
| `--list-engines` | prints every parameter with default and range |
| websocket `config` payload | `params` per engine: `{name, type, default, choices, min, max, help}` |
| layered settings | parameters are model-layer config; only keys listed in `SETTING_OVERRIDES` (see `settings-layering.md`) participate in precedence merging |

## 2. Interaction with model variants

Variant/size/precision selection parameters (`size`, `variant`,
`backend`, `precision`) are ordinary `Choice` params whose values map to
`ModelSpec` lookup keys (see `model-backends.md`). Changing them changes
which weights load; all other parameters apply regardless of variant
unless overridden per-variant (§3).

## 3. Per-variant parameter overrides

Nested engine sections keyed by the primary variant/size value:

```ini
[animetext]
size = yolo12x
variant = pt
conf_threshold = 0.3        ; applies to every size

[animetext.yolo12x]
conf_threshold = 0.2        ; yolo12x specifically
iou = 0.6
imgsz = 1280

[animetext.yolo12n]
conf_threshold = 0.35
max_det = 150
```

- Section name suffix = value of the `size` param if the engine has one,
  else the `variant` param value (`[lordtrilink.onnx-fp16]`,
  `[hayai.onnx]`).
- Resolution: engine base section ← per-variant section (deep merge).
- The config editor shows the active variant's effective values with a
  "diff" indicator when a per-variant override is present, and allows
  editing overrides for any declared variant without switching to it.
- Unknown variant suffixes warn at parse time and are ignored.

## 4. Completeness audit (current engines → target parameter sets)

Detectors:

| Engine | Existing | To add / change |
|---|---|---|
| `ctd` | chunking, textheight, force_cpu, model_path | input_size (1024), conf_thresh (0.4), nms_thresh (0.35), box_thresh (0.6), refine_mode (annotation) |
| `meiki` (det) | variant, det_threshold, device, model_path | — |
| `ndl_deim` | det_conf_threshold | det_score_threshold (0.2), det_iou_threshold (0.2, currently parsed but unused — wire it), device |
| `lordtrilink` | variant, conf_threshold, imgsz, device | iou (0.7), max_det (300), agnostic_nms |
| `animetext` | size, variant, conf_threshold, imgsz, device | iou (0.7), max_det (300), agnostic_nms, half, **per-size overrides** (§3 example) |
| `yomitoku_dbnet` | thresh, box_thresh, unclip_ratio, shortest_size, limit_size, backbone, decoder | max_candidates (1500), min_size (2), device |
| `koharu` | resolution, num_select, thresholds (dict), text_classes | expose per-class thresholds as flat keys `threshold_text`, `threshold_onomatopoeia`, `threshold_bubble`, `threshold_panel` |

Recognizers:

| Engine | Existing | To add / change |
|---|---|---|
| `manga_ocr` | repo_id, force_cpu | device (auto), **remove internal h2z** (settings-layering.md) |
| `manga_ocr_tflite` | variant, max_new_tokens, num_threads, model_path | — |
| `meiki` (rec) | rec_threshold, punct_conf_factor, max_batch_size | device |
| `ndl_parseq` | cascade, device | per-stage fallback thresholds (25/45/98) as `cascade_overflow_30`, `cascade_overflow_50`, `cascade_split_len` |
| `yomitoku_parseq` | variant, batch_size, device | **remove internal NFKC** |
| `hayai` | repo_id, max_num_patches, max_new_tokens, num_beams, batch_size | backend (`torch`/`onnx`), precision (`fp32`/`fp16`/`int8`) for the onnx backend, device; **add the ONNX variant** (model-backends.md §5); no internal normalization |
| `baberu` (disabled) | repo_id, vision_model, max_new_tokens, repetition_penalty, max_content_run | schema declared for completeness |

Unified engines:

| Engine | Existing | To add |
|---|---|---|
| `ocrspace` | api_key, file_size_limit, engine_version | — |
| `azure` | api_key, endpoint | model (`prebuilt-read`/`prebuilt-layout`) |
| `easyocr` | gpu | language list passthrough, detail/recognition params |
| `rapidocr` | high_accuracy_detection, high_accuracy_recognition | det/rec score thresholds, device |
| `avision` | fast_mode, language_correction | recognition_level (fast/accurate) replaces fast_mode (aliased) |
| `winrtocr` | url | — |
| `oneocr` | url | — |
| `glens`, `bing`, `gvision`, `screenai` | (none) | screenai: light_mode (false). Others: none — they take no parameters today; declaring `PARAMS = []` explicitly |
| `ndlocrlite` | passthrough to ndl_deim + ndl_parseq | declare the passthrough explicitly (both sub-schemas shown as groups) |

Every engine in the registry **must** define `PARAMS` (possibly empty);
the registry logs a warning for engines missing it, and
`--list-engines --strict` exits non-zero listing them (CI check).

## 5. Acceptance criteria

- `grep` shows no literal default thresholds inside engine `__init__`
  bodies that duplicate `PARAMS` defaults.
- `[animetext.yolo12x] conf_threshold = 0.2` is visible in
  `--list-engines` output and honored at runtime only for `yolo12x`.
- The config editor renders every engine's parameters from `PARAMS`
  with correct widgets, and per-variant override editing works.
- Sending an unknown parameter in a websocket request that tries to set
  engine config yields a descriptive error frame.
- All engines pass the `--strict` PARAMS audit.
