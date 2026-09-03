"""
PARSEQ text recognizer cascade from NDLOCR-Lite.

Three parseq-tiny ONNX models with different max lengths (30/50/100
characters) are combined in a cascade: the predicted character-count
bucket from the DEIM detector routes each line to the smallest model able
to read it; lines the small models overflow are re-read with bigger ones
and over-long horizontal lines are split in half.

Vendored from https://github.com/ndl-lab/ndlocr-lite (see
_data/LICENCE-ndlocr-lite).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image

from ...engines.models import ModelFamily, ModelSpec, log_model_resolved, resolve_with_legacy_dir
from ...pipeline.base import BaseRecognizer, Param, resolve_params
from ...pipeline.data_types import DetectionData, EngineCapabilities, OcrTextResult, RecognitionData

_NDL_GITHUB = 'https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/master/src/model'
_NDL_DATA = Path(__file__).resolve().parent.parent / '_data'

NDL_PARSEQ_FAMILY = ModelFamily(
    name='ndl_parseq',
    specs=[
        ModelSpec(
            filename='parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx',
            url=f'{_NDL_GITHUB}/parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx',
            variant='30',
            backend='onnx',
            precision='fp32',
        ),
        ModelSpec(
            filename='parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx',
            url=f'{_NDL_GITHUB}/parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx',
            variant='50',
            backend='onnx',
            precision='fp32',
        ),
        ModelSpec(
            filename='parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx',
            url=f'{_NDL_GITHUB}/parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx',
            variant='100',
            backend='onnx',
            precision='fp32',
        ),
    ],
)

NDL_LEGACY_DIR = Path.home() / '.config' / 'ndlocr_lite'


class _RecogLine:
    __slots__ = ('npimg', 'idx', 'pred_char_cnt', 'pred_str')

    def __init__(self, npimg, idx, pred_char_cnt, pred_str=''):
        self.npimg = npimg
        self.idx = idx
        self.pred_char_cnt = pred_char_cnt
        self.pred_str = pred_str

    def __lt__(self, other):
        return self.idx < other.idx


class _ParseqModel:
    def __init__(self, session):
        self.session = session
        self.input_names = [i.name for i in session.get_inputs()]
        self.input_height, self.input_width = session.get_inputs()[0].shape[2:]

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if h > w:
            # vertical line: rotate to horizontal
            img = np.rot90(img, k=1)  # 90 degrees counter-clockwise
        resized = np.asarray(Image.fromarray(img).resize((self.input_width, self.input_height), Image.Resampling.BILINEAR))
        # BGR, [-1, 1]
        input_image = np.ascontiguousarray(resized[:, :, ::-1]).astype(np.float32)
        input_image = input_image / 127.5 - 1.0
        return input_image.transpose(2, 0, 1)[np.newaxis]

    def read(self, img: np.ndarray) -> str:
        if img is None or img.size == 0:
            return ''
        input_tensor = self.preprocess(img)
        outputs = self.session.run(None, {self.input_names[0]: input_tensor})[0]
        indices = np.argmax(outputs[0], axis=1)
        stop_idx = np.where(indices == 0)[0]
        end_pos = stop_idx[0] if stop_idx.size > 0 else len(indices)
        resval = indices[:end_pos].tolist()
        return ''.join(self.charlist[i - 1] for i in resval)


class NdlParseqRecognizer(BaseRecognizer):
    name = 'ndl_parseq'
    readable_name = 'NDLOCR PARSEQ'
    key = 'P'
    config_entry = 'ndl_parseq'
    local = True
    languages = ['ja']
    threading_support = True
    requirements = ['onnxruntime', 'pyyaml']
    model_url = 'https://github.com/ndl-lab/ndlocr-lite'
    SETTING_OVERRIDES = ['language']
    capabilities = EngineCapabilities(
        symbols=False,
        symbol_bounding_boxes=False,
        words=False,
        word_bounding_boxes=False,
        lines=True,
        line_bounding_boxes=False,
        paragraphs=False,
        paragraph_bounding_boxes=False,
        masks=False,
        classes=False,
        detection_confidence=False,
        recognition_confidence=False,
    )

    PARAMS = [
        Param('cascade', bool, default=True, help='Use the 30/50/100 model cascade (faster)'),
        Param('cascade_overflow_30', int, default=25, min=1, help='Overflow length routing 30-model lines to the 50 model'),
        Param('cascade_overflow_50', int, default=45, min=1, help='Overflow length routing 50-model lines to the 100 model'),
        Param('cascade_split_len', int, default=98, min=1, help='Length triggering horizontal split-and-reread'),
        Param('device', str, default='cpu', help='cpu/cuda/auto'),
        Param('model_path', str, default=None, help='Explicit local model path override'),
    ]

    def __init__(self, config: Optional[dict] = None, language: str = 'ja'):
        params = resolve_params(self.__class__, config)
        try:
            import onnxruntime as ort
            import yaml
        except ImportError:
            logger.warning('onnxruntime/pyyaml not available, NDLOCR PARSEQ will not work!')
            return

        with open(_NDL_DATA / 'NDLmoji.yaml', encoding='utf-8') as f:
            charobj = yaml.safe_load(f)
        self._charset_model_cls = _ParseqModel
        _ParseqModel.charlist = list(charobj['model']['charset_train'])

        self.cascade = params['cascade']
        self.overflow_30 = params['cascade_overflow_30']
        self.overflow_50 = params['cascade_overflow_50']
        self.split_len = params['cascade_split_len']

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ['CPUExecutionProvider'] if params['device'] in ('cpu',) else ['CUDAExecutionProvider', 'CPUExecutionProvider']

        paths = {}
        for variant in ('100', '50', '30'):
            paths[variant] = resolve_with_legacy_dir(
                NDL_PARSEQ_FAMILY, self.name, {**params, 'variant': variant}, legacy_dir=NDL_LEGACY_DIR)
        log_model_resolved(self.readable_name, 'cascade 30/50/100' if self.cascade else '100', paths['100'])

        self.model100 = _ParseqModel(ort.InferenceSession(str(paths['100']), sess_options=opts, providers=providers))
        self.model30 = _ParseqModel(ort.InferenceSession(str(paths['30']), sess_options=opts, providers=providers)) if self.cascade else self.model100
        self.model50 = _ParseqModel(ort.InferenceSession(str(paths['50']), sess_options=opts, providers=providers)) if self.cascade else self.model100

        self.executor = ThreadPoolExecutor(thread_name_prefix='ndl_rec')
        self.available = True
        self.log_capabilities()
        logger.info(f'{self.readable_name} ready')

    def recognize_texts(self, image, crops, detections: Optional[List[DetectionData]] = None) -> OcrTextResult:
        lineobjs = []
        for i, crop in enumerate(crops):
            npimg = np.asarray(crop.convert('RGB'))
            detection = detections[i] if detections and i < len(detections) else None
            pred_char_cnt = 100.0
            if detection is not None and detection.metadata:
                pred_char_cnt = detection.metadata.get('pred_char_count', 100.0)
            lineobjs.append(_RecogLine(npimg, i, pred_char_cnt))

        texts = self._process_cascade(lineobjs, is_cascade=self.cascade)
        results = []
        for i, crop in enumerate(crops):
            detection = detections[i] if detections and i < len(detections) else None
            results.append(RecognitionData(
                text=texts[i] if i < len(texts) else '',
                is_vertical=(detection.is_vertical if detection is not None and detection.is_vertical is not None else None),
            ))
        return OcrTextResult(results=results)

    def _process_cascade(self, alllineobj: List[_RecogLine], is_cascade=True) -> List[str]:
        list30, list50, list100, list200 = [], [], [], []
        for lineobj in alllineobj:
            if lineobj.pred_char_cnt == 3 and is_cascade:
                list30.append(lineobj)
            elif lineobj.pred_char_cnt == 2 and is_cascade:
                list50.append(lineobj)
            else:
                list100.append(lineobj)

        done = []
        ex = self.executor
        if len(list30) > 0:
            results30 = list(ex.map(self.model30.read, [t.npimg for t in list30]))
            for lineobj, pred_str in zip(list30, results30):
                if len(pred_str) >= self.overflow_30:
                    list50.append(lineobj)
                else:
                    lineobj.pred_str = pred_str
                    done.append(lineobj)
        if len(list50) > 0:
            results50 = list(ex.map(self.model50.read, [t.npimg for t in list50]))
            for lineobj, pred_str in zip(list50, results50):
                if len(pred_str) >= self.overflow_50:
                    list100.append(lineobj)
                else:
                    lineobj.pred_str = pred_str
                    done.append(lineobj)
        if len(list100) > 0:
            results100 = list(ex.map(self.model100.read, [t.npimg for t in list100]))
            for lineobj, pred_str in zip(list100, results100):
                lineobj.pred_str = pred_str
                if len(pred_str) >= self.split_len and lineobj.npimg.shape[0] < lineobj.npimg.shape[1]:
                    base = lineobj.npimg
                    half = base.shape[1] // 2
                    list200.append(_RecogLine(base[:, :half, :], lineobj.idx, 100))
                    list200.append(_RecogLine(base[:, half:, :], lineobj.idx, 100))
                else:
                    done.append(lineobj)
        if len(list200) > 0:
            results200 = list(ex.map(self.model100.read, [t.npimg for t in list200]))
            for i in range(0, len(list200) - 1, 2):
                done.append(_RecogLine(None, list200[i].idx, 100, pred_str=results200[i] + results200[i + 1]))

        done.sort()
        by_idx = {l.idx: l.pred_str for l in done}
        return [by_idx.get(l.idx, '') for l in alllineobj]
