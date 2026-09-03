# Specification: Model Backends

Status: draft (v2.1 target)
Scope: generalized loading of model weights across runtime backends
(torch `.pt`, safetensors, transformers, onnxruntime fp32/fp16/int8,
TFLite), backend preference resolution, and the Hayai ONNX variant.

## 1. Concepts

- **Backend**: a runtime that executes a model (torch, transformers,
  onnxruntime, tflite).
- **Variant**: one downloadable/executable artifact of a model,
  identified by `(backend, precision, size)` — e.g.
  `('onnx', 'fp16', 'yolo12s')`.
- A model family advertises which variants exist via `ModelSpec`s; the
  loader resolves one according to the selection algorithm (§3).

## 2. Loader registry

`neocr/engines/backends.py`:

```python
class Backend(Protocol):
    name: str                       # 'torch' | 'transformers' | 'onnx' | 'tflite'
    def available(self) -> bool     # importable on this platform?
    def load(self, spec: ModelSpec, config: dict) -> Session
    def supports(self, precision: str) -> bool

class Session(Protocol):
    backend: str
    precision: str
    device: str                     # 'cpu' | 'cuda' | 'mps'
    def run(self, inputs: dict) -> dict   # raw tensor I/O, engine-defined names
    def unload(self)                # release weights deterministically (LRU eviction)
```

Registered backends:

| Backend | File types | Precision handling | Deps |
|---|---|---|---|
| `torch` | `.pt` pickles, `.safetensors` (state dicts) | fp32; `half` param → fp16 | torch |
| `transformers` | HF repos (safetensors + config + code) | fp32; fp16 via `torch_dtype` on CUDA | torch, transformers |
| `onnx` | `.onnx` (+ external `.data`) | fp32/fp16/int8 chosen by **which file** the variant references — quantization is baked at export | onnxruntime |
| `tflite` | `.tflite` | fp32/int8 by file | tflite-runtime (tensorflow on Windows) |

Session creation is uniform; **pre/post-processing stays engine-owned**
except where two backends of the same engine need identical glue — in
that case the engine implements its own thin adapter per backend
(e.g. Hayai's torch-generate vs onnx-loop, §5) and only *session
creation + download + device selection* go through the registry.

Devices: the registry resolves `device = auto` to `cuda` > `mps` > `cpu`
(torch backends) or CUDAExecutionProvider vs CPUExecutionProvider
(onnx), honoring a global `force_cpu` equivalent per engine param.

## 3. Selection algorithm

Inputs, in priority order:

1. **Explicit variant param** (`variant`, `precision`, `size`, or
   `backend` params on the engine, per `model-parameters.md`): if the
   named variant exists in the family, it wins outright.
2. **Per-model backend override**: `[hayai] backend = onnx`.
3. **Global preference order**: `[general] backend_preference = onnx,torch,transformers,tflite`
   (default; missing backends are skipped, unavailable backends on the
   platform are skipped).
4. Family default (first declared spec).

**Smart defaults** — when selection lands on a backend *without* an
explicit `precision`, the engine may declare
`default_precision(device)`: Hayai ONNX picks `fp32` on CUDA and `int8`
on CPU (validated by upstream: int8 dynamic quant is lossless and ~2.2×
faster there). Engines without a declared hook get the family default
precision.

If the chosen variant's weights are missing locally, the resolver
downloads them as today (HF hub or direct URL); a failed download falls
back to the next backend in the preference order **only when no
explicit variant was requested**, with a warning.

## 4. Migration of current ModelSpecs

| Engine / family | Variants after this spec |
|---|---|
| `manga_ocr` | `transformers/fp32` (kha-white HF) |
| `manga_ocr_tflite` | `tflite/int8` (encoder_int8), `tflite/fp16` (encoder_fp16) — both + decoder_cache_fp16 |
| `ctd` | `torch/fp32` (comictextdetector.pt) |
| `meiki` det | `onnx/fp32` @960x544, @320x192 |
| `meiki` rec | `onnx/fp32` horizontal, vertical |
| `ndl_deim` | `onnx/fp32` |
| `ndl_parseq` | `onnx/fp32` ×3 (30/50/100) |
| `lordtrilink` | `torch/fp32`, `onnx/fp32`, `onnx/fp16`, `tflite/fp32`, `tflite/int8` |
| `animetext` | `torch/fp32` ×5 sizes, `onnx/fp32` ×5 sizes |
| `yomitoku_dbnet` | `torch(safetensors)/fp32` |
| `yomitoku_parseq` | `torch(safetensors)/fp32` base + small |
| `koharu` | `torch(safetensors)/fp32` |
| `hayai` | `transformers/fp32` **+ `onnx/fp32`, `onnx/fp16`, `onnx/int8`** (§5) |
| `baberu` (disabled) | `transformers/fp32` |

NCNN: intentionally **out of scope** for v2.1 (no current model ships
ncnn weights); the `Backend` protocol is the extension point.

## 5. Hayai ONNX variant (new)

Repository: `JustANormalTinkerer/hayai-ocr-v2-onnx`.

Files (per precision): `onnx/hayai_encoder{,_fp16,_dynamic_quant}.onnx`
(+ `.data` sidecars), `onnx/hayai_decoder{,_fp16,_dynamic_quant}.onnx`,
`onnx/position_base.npy` (16×16×768 base grid for NaFlex position
interpolation), `tokenizer.json`, plus the reference
`inference_onnx.py`.

Engine changes (`recognizers/hayai.py`):

- `backend` param: `torch` (default today) | `onnx`. With `onnx`:
  no torch/transformers at import or runtime — deps are
  `onnxruntime` + `tokenizers` + numpy + pillow.
- Loading via the registry: two sessions (encoder, decoder) from the
  selected precision + `position_base.npy` + tokenizer via
  `tokenizers.Tokenizer.from_str`.
- Decode loop ported from upstream `inference_onnx.py` (Apache-2.0,
  attribution header): host-computed SigLIP2 NaFlex grid interpolation
  and 2D mRoPE frequencies (numpy, LRU-cached), encoder pass, then
  autoregressive `decoder` steps until EOS with the same
  `max_new_tokens` / beam settings exposed as params. Beam search runs
  through the same onnx decoder graph as upstream implements it; if
  beam support in the port is deferred, `num_beams` is clamped to 1 for
  the onnx backend with a warning (documented divergence).
- Outputs are raw text — no normalization inside the engine
  (`settings-layering.md` §4 provides the official preset).
- The ONNX path must be loadable with `torch` absent (CI test env
  installs only onnxruntime + tokenizers).

## 6. WebSocket / config surface

- The `config` payload lists, per engine: available variants as
  `{backend, precision, size, filename, repo_id|url}` plus the resolved
  active variant — enabling clients to show what a model can run on
  before requesting it.
- Requests may not switch backends per-request (weight reload); backend
  changes go through pipeline configuration. A request naming a
  pipeline whose engines are already resident under a *different*
  variant is rejected with a descriptive error naming the variant
  conflict.

## 7. Acceptance criteria

- `[general] backend_preference = onnx` makes `animetext`, `lordtrilink`,
  `meiki`, `ndl_*` and `hayai` all resolve to onnx variants with zero
  config per engine.
- `[hayai] backend = onnx` + `precision = int8` runs end-to-end in a
  venv without torch installed, producing text (normalization off) for
  the test images.
- Explicit `[lordtrilink] variant = tflite-int8` overrides the
  preference order even when it lists onnx first.
- A pipeline whose only variant backend is unavailable on the platform
  (e.g. tflite with no interpreter) reports unavailable with a clear
  message instead of crashing.
- Benchmark harness runs the same pair across two backends
  (`ctd+manga_ocr` torch vs `animetext+hayai` transformers vs onnx) and
  reports both in one table.
