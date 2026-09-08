import base64
import importlib.util
import json
import os
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from neocr.engines.models import ModelFamily, ModelSpec, resolve_asset, resolve_repository, select_spec
from neocr.engines.recognizers.ppocr_v6 import decode_ctc
from neocr.pipeline.data_types import encode_mask


class ModelContractTests(unittest.TestCase):
    def test_variant_and_size_are_both_required(self):
        family = ModelFamily('test', [ModelSpec('small.onnx', variant='onnx', size='s'),
                                    ModelSpec('large.onnx', variant='onnx', size='x')])
        self.assertEqual(select_spec(family, 'test', {'variant': 'onnx', 'size': 'x'}).filename, 'large.onnx')
        with self.assertRaises(ValueError):
            select_spec(family, 'test', {'variant': 'onnx', 'size': 'missing'})

    def test_ctc_keeps_repeated_characters_separated_by_blank(self):
        output = np.eye(3)[[1, 1, 0, 1, 2, 2, 0]]
        self.assertEqual(decode_ctc(output, ['', 'a', 'b'])[0], 'aab')

    def test_precision_and_backend_never_override_explicit_size_or_variant(self):
        family = ModelFamily('test', [
            ModelSpec('small.onnx', size='s', variant='full', backend='onnx', precision='fp32'),
            ModelSpec('large.onnx', size='x', variant='half', backend='onnx', precision='fp16'),
        ])
        self.assertEqual(select_spec(family, 'test', {'precision': 'fp16'}).filename, 'large.onnx')
        self.assertEqual(select_spec(family, 'test', {'size': 'x'}, available_backends=[]).filename, 'large.onnx')
        for selection in ({'variant': 'full', 'precision': 'fp16'}, {'size': 'x', 'backend': 'torch'}):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                select_spec(family, 'test', selection)

    def test_litert_is_an_available_tflite_backend(self):
        from neocr.engines.backends import backend_available
        with patch.dict('sys.modules', {'ai_edge_litert.interpreter': SimpleNamespace(Interpreter=object)}):
            self.assertTrue(backend_available('tflite'))

    def test_pipeline_offline_flag_prevents_hub_downloads(self):
        with patch.dict(os.environ, {'NEOCR_ALLOW_MODEL_DOWNLOADS': '1', 'HF_HUB_OFFLINE': '0'}), \
                patch('huggingface_hub.hf_hub_download', side_effect=FileNotFoundError) as download:
            with self.assertRaises(FileNotFoundError):
                resolve_asset('test/model', 'weights.onnx', {'offline': True})
            download.assert_called_once_with(repo_id='test/model', filename='weights.onnx', local_files_only=True)

    def test_missing_explicit_directory_is_not_treated_as_a_hub_repository(self):
        with tempfile.TemporaryDirectory() as folder, patch('huggingface_hub.snapshot_download') as download:
            with self.assertRaises(FileNotFoundError):
                resolve_repository('test/model', {'model_path': str(Path(folder) / 'absent')})
            download.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec('rapidocr'), 'Optional RapidOCR library unavailable')
    def test_rapidocr_preflights_assets_without_invoking_library_downloader(self):
        from neocr.engines.unified.rapidocr import RapidOCREngine
        with tempfile.TemporaryDirectory() as folder, \
                patch.dict(os.environ, {'NEOCR_ALLOW_MODEL_DOWNLOADS': '0'}), \
                patch('rapidocr.RapidOCR') as runtime, \
                patch('rapidocr.utils.download_file.DownloadFile.run') as download, \
                patch('rapidocr.inference_engine.base.InferSession.get_model_url',
                      return_value={'model_dir': 'https://example.invalid/model.onnx'}):
            with self.assertRaises(FileNotFoundError):
                RapidOCREngine({'model_path': folder})
            runtime.assert_not_called()
            download.assert_not_called()
            (Path(folder) / 'model.onnx').touch()
            with patch('neocr.engines.backends.onnx_session') as session:
                session.return_value.get_modelmeta.return_value.custom_metadata_map = {}
                with self.assertRaisesRegex(ValueError, 'embedded character dictionary'):
                    RapidOCREngine({'model_path': folder})
            runtime.assert_not_called()
            download.assert_not_called()

    def test_masks_round_trip_losslessly(self):
        for dtype in ('uint8', 'float32', 'bool'):
            original = np.array([[0, 1], [1, 0]], dtype=dtype)
            encoded = encode_mask(original, origin=(13, 21))
            json.dumps(encoded)
            raw = zlib.decompress(base64.b64decode(encoded['data']))
            restored = np.frombuffer(raw, dtype=encoded['dtype']).reshape(encoded['shape'])
            np.testing.assert_array_equal(original, restored)

    def test_registry_contains_new_models_not_removed_models(self):
        from neocr.engines.registry import AVAILABLE_DETECTORS, AVAILABLE_RECOGNIZERS
        self.assertTrue({'ppocr_v6_det', 'shadowb', 'yomitoku_dbnet_v2_1'} <= AVAILABLE_DETECTORS.keys())
        self.assertTrue({'ppocr_v6_rec', 'manga_ocr_mobile', 'paddleocr_vl_manga'} <= AVAILABLE_RECOGNIZERS.keys())
        self.assertNotIn('lordtrilink', AVAILABLE_DETECTORS)
        self.assertNotIn('manga_ocr_tflite', AVAILABLE_RECOGNIZERS)


@unittest.skipUnless(os.environ.get('NEOCR_MODEL_TESTS') == '1', 'Explicit cached-model smoke tests')
class CachedModelTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        path = Path(__file__).resolve().parents[1] / 'test_ocr' / '009.webp'
        if not path.exists():
            self.skipTest('Local integration image is unavailable')
        self.image = Image.open(path).convert('RGB')
        self.crop = self.image.crop((1136, 186, 1178, 432))

    def run_recognizer(self, name, config=None):
        from neocr.engines.registry import AVAILABLE_RECOGNIZERS
        parameters = {'device': 'cpu'} if any(p.name == 'device' for p in AVAILABLE_RECOGNIZERS[name].PARAMS) else {}
        model = AVAILABLE_RECOGNIZERS[name]({**parameters, **(config or {})})
        self.assertTrue(model.available, name)
        output = model.recognize_texts(self.image, [self.crop])
        self.assertEqual(len(output.results), 1)
        self.assertTrue(output.results[0].text.strip(), name)
        print(name, repr(output.results[0].text), flush=True)
        return output.results[0].text

    def run_detector(self, name, config=None):
        from neocr.engines.registry import AVAILABLE_DETECTORS
        model = AVAILABLE_DETECTORS[name]({'device': 'cpu', **(config or {})})
        self.assertTrue(model.available, name)
        output = model.detect_bboxes(self.image)
        self.assertTrue(output.detections, name)
        for d in output.detections:
            self.assertGreater(d.bounding_box.width, 0)
            self.assertGreater(d.bounding_box.height, 0)
        print(name, len(output.detections), 'detections', flush=True)
        return output

    def test_ppocr_recognition(self):
        self.run_recognizer('ppocr_v6_rec')

    def test_ppocr_detection(self):
        self.run_detector('ppocr_v6_det')

    def test_mobile(self):
        text = self.run_recognizer('manga_ocr_mobile', {'max_new_tokens': 24, 'num_threads': 1})
        self.assertEqual(text, '\u8ab0\u306b\u547d\u3058\u3089\u308c\u305f')

    def test_yomitoku_v21(self):
        self.run_detector('yomitoku_dbnet_v2_1', {'shortest_size': 640, 'limit_size': 960})

    def test_shadowb(self):
        self.run_detector('shadowb', {'imgsz': 1280})
        result = self.run_detector('shadowb', {'imgsz': 1280, 'retina_masks': False})
        for detection in result.detections:
            self.assertEqual(detection.mask.shape, (self.image.height, self.image.width))
            ys, xs = np.nonzero(detection.mask)
            if not len(xs):
                continue
            box = detection.bounding_box
            self.assertGreaterEqual(xs.min(), box.left * self.image.width - 4)
            self.assertLessEqual(xs.max(), box.right * self.image.width + 4)
            self.assertGreaterEqual(ys.min(), box.top * self.image.height - 4)
            self.assertLessEqual(ys.max(), box.bottom * self.image.height + 4)

    def test_paddle_vl(self):
        self.run_recognizer('paddleocr_vl_manga', {'max_new_tokens': 16})

    def test_hayai_onnx(self):
        self.run_recognizer('hayai', {'backend': 'onnx', 'precision': 'fp32', 'max_new_tokens': 32})


if __name__ == '__main__':
    unittest.main()
