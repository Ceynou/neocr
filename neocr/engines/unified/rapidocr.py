"""
RapidOCR — local ONNX-runtime OCR (PaddleOCR models).

Requires the [rapidocr] config section ('high_accuracy_detection' /
'high_accuracy_recognition' flags). The global language code is mapped
to the recognition model language.
"""

from typing import Optional

from loguru import logger

from ...pipeline.base import BaseUnifiedEngine, Param, resolve_params
from ...pipeline.data_types import (
    EngineCapabilities,
    ImageProperties,
    Line,
    OcrResult,
    Paragraph,
    Word,
)
from ...pipeline.utils import input_to_pil_image, merge_bounding_boxes, pil_image_to_numpy_array, quad_to_bounding_box


class RapidOCREngine(BaseUnifiedEngine):
    name = 'rapidocr'
    readable_name = 'RapidOCR'
    key = 'R'
    config_entry = 'rapidocr'
    local = True
    languages = ['*']
    threading_support = True
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=True,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
    )
    requirements = ['rapidocr', 'onnxruntime']
    model_url = None
    SETTING_OVERRIDES = ['language']
    PARAMS = [
        Param('high_accuracy_detection', bool, default=False, help='Use the high-accuracy (server) detection model'),
        Param('high_accuracy_recognition', bool, default=True, help='Use the high-accuracy (server) recognition model'),
        Param('det_thresh', float, default=0.5, min=0.0, max=1.0, help='Detection score threshold'),
        Param('device', str, default='cpu', help='cpu/cuda'),
        Param('model_path', str, default=None, help='Local RapidOCR model-cache directory. With downloads disabled, all selected models must already exist here or in the library cache.'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        logger.info('Loading dependencies for RapidOCR')
        try:
            from rapidocr import RapidOCR as ROCR
            from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion
        except ImportError:
            logger.warning('Dependencies not available, RapidOCR will not work!')
            return

        self._LangRec = LangRec

        logger.info('Loading RapidOCR model')
        lang_rec = self.language_to_model_language(language)
        runtime_params = {
            'Det.engine_type': EngineType.ONNXRUNTIME,
            'Det.lang_type': LangDet.CH,
            'Det.model_type': ModelType.SERVER if params['high_accuracy_detection'] else ModelType.MOBILE,
            'Det.ocr_version': OCRVersion.PPOCRV5,
            'Det.box_thresh': params['det_thresh'],
            'Rec.engine_type': EngineType.ONNXRUNTIME,
            'Rec.lang_type': lang_rec,
            'Rec.model_type': ModelType.SERVER if params['high_accuracy_recognition'] else ModelType.MOBILE,
            'Rec.ocr_version': OCRVersion.PPOCRV5,
            'Cls.engine_type': EngineType.ONNXRUNTIME,
            'EngineConfig.onnxruntime.use_cuda': params['device'] == 'cuda',
            'Global.log_level': 'error'
        }
        if params['model_path']:
            runtime_params['Global.model_root_dir'] = params['model_path']
        from ..models import downloads_disabled
        if downloads_disabled(params):
            from pathlib import Path
            from rapidocr.main import DEFAULT_CFG_PATH
            from rapidocr.utils.parse_parameters import ParseParams
            from rapidocr.inference_engine.base import FileInfo, InferSession
            from ..backends import onnx_session

            cfg = ParseParams.update_batch(ParseParams.load(DEFAULT_CFG_PATH), runtime_params)
            root = Path(cfg.Global.model_root_dir or Path(DEFAULT_CFG_PATH).parent / 'models').expanduser()
            for role in ('Det', 'Cls', 'Rec'):
                stage = cfg[role]
                info = InferSession.get_model_url(FileInfo(stage.engine_type, stage.ocr_version,
                    stage.task_type, stage.lang_type, stage.model_type))
                path = root / Path(info['model_dir']).name
                if not path.is_file():
                    raise FileNotFoundError(f'RapidOCR model is not cached: {path}; downloads are disabled')
                runtime_params[f'{role}.model_path'] = str(path)
            # A recognizer without embedded characters triggers another library download.
            probe = onnx_session(runtime_params['Rec.model_path'], params, intra_threads=1)
            if not probe.get_modelmeta().custom_metadata_map.get('character'):
                raise ValueError('Offline RapidOCR requires an ONNX recognizer with an embedded character dictionary')
            del probe
        self.model = ROCR(params=runtime_params)
        self.available = True
        self.log_capabilities()
        logger.info('RapidOCR ready')

    def language_to_model_language(self, language):
        if language == 'ja':
            return self._LangRec.CH
        if language == 'zh':
            return self._LangRec.CH
        elif language == 'ko':
            return self._LangRec.KOREAN
        elif language == 'ru':
            return self._LangRec.ESLAV
        elif language == 'el':
            return self._LangRec.EL
        elif language == 'th':
            return self._LangRec.TH
        else:
            return self._LangRec.LATIN

    def _convert_bbox(self, rect, img_width, img_height):
        (x1, y1), (x2, y2), (x3, y3), (x4, y4) = [(float(x), float(y)) for x, y in rect]
        return quad_to_bounding_box(x1, y1, x2, y2, x3, y3, x4, y4, img_width, img_height)

    def _to_generic_result(self, response, img_width, img_height):
        lines = []

        if response.boxes is not None:
            for i in range(len(response.boxes)):
                box = response.boxes[i]
                text = response.txts[i]
                bbox = self._convert_bbox(box, img_width, img_height)
                word = Word(text=text, bounding_box=bbox)
                line = Line(bounding_box=bbox, words=[word], text=text)
                lines.append(line)

        if lines:
            p_bbox = merge_bounding_boxes(lines)
            paragraph = Paragraph(bounding_box=p_bbox, lines=lines)
            paragraphs = [paragraph]
        else:
            paragraphs = []

        return OcrResult(
            image_properties=ImageProperties(width=img_width, height=img_height),
            paragraphs=paragraphs,
            engine_capabilities=self.capabilities
        )

    def read_full_image(self, image) -> OcrResult:
        img, is_path = input_to_pil_image(image)
        if not img:
            raise RuntimeError('Invalid image provided')
        try:
            return self._read(img)
        finally:
            if is_path:
                img.close()

    def _read(self, img) -> OcrResult:
        read_results = self.model(self._preprocess(img))
        return self._to_generic_result(read_results, img.width, img.height)

    def _preprocess(self, img):
        return pil_image_to_numpy_array(img)
