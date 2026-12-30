# Model Artifacts And Runtimes

Safetensors is a weight container, not an inference runtime. A file extension
does not supply a neural-network architecture, tensor preprocessing or decode
loop. Those remain adapter-specific; download resolution and session/device
selection are shared.

## Supported Paths

| Runtime | Uses |
|---|---|
| PyTorch / Transformers | Hayai, PaddleOCR-VL manga, manga-ocr-ar, manga-text-mask |
| ONNX Runtime | Meiki, PP-OCRv6 manga, Hayai segmentation, AnimeText, manga RT-DETRv4, manga-ocr-charspot |
| Ultralytics | AnimeText YOLO (`variant = pt`) |
| ncnn (Vulkan) | With `backend = ncnn`: AnimeText, Hayai, Hayai segmentation, manga-ocr-ar, PP-OCRv6 |

Explicit local paths and explicit size/variant/backend/precision combinations either resolve
exactly or fail clearly. Never silently substitute another size or an older
model when the requested checkpoint is missing or incompatible.

Cache lookup comes before networking. Model downloads are disabled by default
and require `allow_model_downloads = true`; `HF_HUB_OFFLINE=1` or a stage's
`offline = true` still enforces offline behavior. Multi-file models require a complete bundle, including
external ONNX data, tokenizer files and supporting arrays.

## Conversion To ncnn

`neocr/engines/ncnn_convert.py` converts a model's own files once into
`~/.cache/neocr/models/ncnn/<engine>/<label>/`; the result is rebuilt when the
source file or the conversion changes. ONNX exports go
through pnnx, after which attention becomes ncnn's SDPA layer because ncnn has
no batched matrix product on the GPU. The encoders of the PyTorch readers are
written directly (`ncnn_readers.py`), so crops of any size share one graph;
their decoders stay in PyTorch.

YOLO graphs have one input size: another `imgsz` is another conversion.
Memory use grows with model and input size. On Linux pnnx may use the memory
that is free less 3 GB and fails with an error beyond that; elsewhere there is
no limit. Loading and running a model is not limited anywhere.

Direct-URL assets may declare a SHA-256; a download is kept only when it
matches.

Backend/precision support is recorded from model artifacts and documentation.
FP16/INT8 speed or accuracy equivalence must be measured, not assumed. Source
notes and verification limitations appear in the engine catalog.
