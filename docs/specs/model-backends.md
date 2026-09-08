# Model Artifacts And Runtimes

Safetensors is a weight container, not an inference runtime. A file extension
does not supply a neural-network architecture, tensor preprocessing or decode
loop. Those remain adapter-specific; download resolution and session/device
selection are shared.

## Supported Paths

| Runtime | Uses |
|---|---|
| PyTorch / Transformers | Manga OCR, Hayai, CTD, YomiToku, PaddleOCR-VL manga |
| ONNX Runtime | Meiki, NDL, PP-OCRv6 manga, Hayai exports, AnimeText exports |
| LiteRT | Manga OCR Mobile encoder and cached decoder |
| Ultralytics | AnimeText YOLO and ShadowB YOLO26 segmentation |
| RF-DETR | Koharu boxes, masks and class scores |

Explicit local paths and explicit size/variant/backend/precision combinations either resolve
exactly or fail clearly. Never silently substitute another size or an older
model when the requested checkpoint is missing or incompatible.

Cache lookup comes before networking. Model downloads are disabled by default
and require `allow_model_downloads = true`; `HF_HUB_OFFLINE=1` or a stage's
`offline = true` still enforces offline behavior. Multi-file models require a complete bundle, including
external ONNX data, tokenizer files and supporting arrays.

The manga LoRA requires its base model, PEFT adapter and tuned vision tower.
Manga OCR Mobile uses its own four-layer cache signatures; it is not the
removed jgalamba conversion. YomiToku v2.1 uses strict checkpoint loading and
is not an alias for the old open-beta weights.

Backend/precision support is recorded from model artifacts and documentation.
FP16/INT8 speed or accuracy equivalence must be measured, not assumed. Source
notes and verification limitations appear in the engine catalog.
