"""ShadowB YOLO26s layout segmentation (MIT model weights).

Model card: ShadowB/Manga109-panel-balloon-text-yolov26-segmentation.
Native outputs are frame/text/balloon boxes, masks, class IDs and scores.
No transcription, ruby classes, or semantic reading order is produced.
"""

from ..models import ModelFamily, ModelSpec, resolve_family
from ...pipeline.base import BaseDetector, Param, resolve_params
from ...pipeline.data_types import EngineCapabilities
from ._ultralytics_base import UltralyticsDetectorMixin


SHADOWB_FAMILY = ModelFamily('shadowb', [ModelSpec(
    'best.pt', repo_id='ShadowB/Manga109-panel-balloon-text-yolov26-segmentation',
    backend='torch', precision='fp32', variant='pt',
)])


class ShadowBDetector(UltralyticsDetectorMixin, BaseDetector):
    name = 'shadowb'
    readable_name = 'ShadowB Manga109 Segmentation'
    config_entry = 'shadowb'
    model_url = 'https://huggingface.co/ShadowB/Manga109-panel-balloon-text-yolov26-segmentation'
    requirements = ['ultralytics>=8.4.43']
    languages = ['*']
    detection_granularity = 'region'
    text_classes = {'text'}
    _family_for_payload = SHADOWB_FAMILY
    capabilities = EngineCapabilities(regions=True, region_bounding_boxes=True, masks=True,
        polygons=True, classes=True, detection_confidence=True, class_labels=['frame', 'text', 'balloon'])
    RECOMMENDED_PROCESSING = {'crop_padding_mode': 'none', 'reorder_text': False, 'furigana_filter': False}
    PARAMS = [
        Param('imgsz', int, 1280, min=128, max=4096, help='Inference size from the model-card example (1280 pixels).'),
        Param('conf_threshold', float, .25, min=0.0, max=1.0, help='Minimum confidence for all layout classes; model-card default 0.25.'),
        Param('iou', float, .7, min=0.0, max=1.0, help='Same-class NMS IoU, where supported by the YOLO26 backend. Containers may legitimately overlap text.'),
        Param('retina_masks', bool, True, help='Return masks at original-image resolution, recommended by the model author.'),
        Param('max_det', int, 300, min=1, max=3000, help='Maximum layout detections per page across all classes.'),
        Param('agnostic_nms', bool, False, help='Do not enable for layout: panels, balloons and text are nested by design.'),
        Param('half', bool, False, help='FP16 execution on supported accelerators; weights alone do not guarantee device support.'),
        Param('device', str, 'auto', help='Execution device: auto, cpu, cuda or mps.'),
        Param('model_path', str, None, help='Optional local checkpoint; otherwise use the cached best.pt.'),
    ]

    def __init__(self, config=None):
        params = resolve_params(type(self), config)
        path = resolve_family(SHADOWB_FAMILY, self.name, params)
        self._load_yolo(path, params)
        self.available = True
