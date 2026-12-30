import base64
import json
import os
import tempfile
import unittest
import zlib
from pathlib import Path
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

    def test_ppocr_v6_defaults_to_v0_3_and_keeps_older_releases_selectable(self):
        from neocr.engines.detectors.ppocr_v6 import PPOCR_DET_FAMILY, PPOCR_REVISIONS, PPOCRv6Detector
        from neocr.engines.recognizers.ppocr_v6 import PPOCR_REC_FAMILY, PPOCRv6Recognizer
        from neocr.pipeline.base import resolve_params
        for engine, family, folder in ((PPOCRv6Detector, PPOCR_DET_FAMILY, 'det/manga_det'),
                                       (PPOCRv6Recognizer, PPOCR_REC_FAMILY, 'rec/manga_rec')):
            with self.subTest(engine=engine.name):
                defaults = resolve_params(engine, {})
                newest = select_spec(family, engine.name, defaults)
                self.assertEqual((newest.version, newest.filename), ('v0.3', f'{folder}.onnx'))
                older = select_spec(family, engine.name, resolve_params(engine, {'version': 'v0.1', 'variant': 'fp16'}))
                self.assertEqual((older.version, older.precision), ('v0.1', 'fp16'))
                self.assertEqual(older.revision, PPOCR_REVISIONS['v0.1'])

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

    def test_masks_round_trip_losslessly(self):
        for dtype in ('uint8', 'float32', 'bool'):
            original = np.array([[0, 1], [1, 0]], dtype=dtype)
            encoded = encode_mask(original, origin=(13, 21))
            json.dumps(encoded)
            raw = zlib.decompress(base64.b64decode(encoded['data']))
            restored = np.frombuffer(raw, dtype=encoded['dtype']).reshape(encoded['shape'])
            np.testing.assert_array_equal(original, restored)

    def test_registry_contains_new_models_not_removed_models(self):
        from neocr.engines.registry import AVAILABLE_DETECTORS, AVAILABLE_MASKERS, AVAILABLE_RECOGNIZERS, AVAILABLE_UNIFIED
        from neocr.pipeline_manager import REMOVED_ENGINES
        self.assertTrue({'ppocr_v6_det', 'hayai_seg', 'animetext', 'manga_rtdetr'} <= AVAILABLE_DETECTORS.keys())
        self.assertTrue({'ppocr_v6_rec', 'paddleocr_vl_manga', 'manga_ocr_charspot',
                         'manga_ocr_ar', 'hayai'} <= AVAILABLE_RECOGNIZERS.keys())
        self.assertIn('manga_text_mask', AVAILABLE_MASKERS)
        for removed in REMOVED_ENGINES:
            self.assertNotIn(removed, {**AVAILABLE_DETECTORS, **AVAILABLE_RECOGNIZERS, **AVAILABLE_UNIFIED})


class AdapterContractTests(unittest.TestCase):
    def test_screen_ai_uses_the_package_names_google_publishes(self):
        from neocr.engines.unified.screenai import cipd_platforms
        for system, machine, expected in (('Linux', 'x86_64', ('linux-amd64', 'linux')),
                                          ('Linux', 'aarch64', ('linux-arm64', None)),
                                          ('Darwin', 'arm64', ('mac-arm64', 'mac-arm64')),
                                          ('Windows', 'AMD64', ('windows-amd64', 'windows-amd64'))):
            self.assertEqual(cipd_platforms(system, machine), expected)

    def test_reader_grids_respect_their_patch_budgets(self):
        from PIL import Image
        from neocr.engines.masks import manga_text_mask
        from neocr.engines.recognizers import manga_ocr_ar, manga_ocr_charspot
        for size in ((36, 246), (600, 40), (13, 9), (900, 700)):
            image = Image.new('RGB', size, 'white')
            pixels, (fx, fy) = manga_ocr_charspot.preprocess(image, 256)
            self.assertLessEqual(pixels.shape[1] // 16 * (pixels.shape[2] // 16), 256)
            self.assertEqual(pixels.dtype, np.uint8)
            patches, (rows, columns) = manga_ocr_ar.preprocess(image, 324)
            self.assertEqual(patches.shape, (rows * columns, 588))
            self.assertLessEqual(rows * columns, 324)
            canvas, (height, width) = manga_text_mask.prepare(np.asarray(image))
            self.assertLessEqual(canvas.shape[0] // 32 * (canvas.shape[1] // 32), 144)
            self.assertEqual((canvas.shape[0] % 32, canvas.shape[1] % 32), (0, 0))
            self.assertTrue(height <= canvas.shape[0] and width <= canvas.shape[1])
            if size != (900, 700):  # Crops within the budget keep their pixels.
                self.assertEqual((width, height), size)

    def test_animetext_ocr_placeholder_is_recognized_but_dialogue_is_not(self):
        from neocr.engines.recognizers._animetext_ocr import is_placeholder
        self.assertTrue(is_placeholder('タクシー運転手さん一番うまい店に連れてって!'))
        self.assertTrue(is_placeholder('うクはー運転手さん一番うまい店に連れてて'))
        for text in ('タクシーに乗った', 'ゆっくりしてて', '', 'タクシー運転手さん'):
            self.assertFalse(is_placeholder(text), text)

    def test_paddle_runaway_guard_follows_the_model_card(self):
        from neocr.engines.recognizers.paddleocr_vl_manga import guard, is_runaway, length_cap
        self.assertTrue(is_runaway('ぐくーーーーーーーーー'))
        self.assertTrue(is_runaway('ふくっふくっふくっふくっ'))
        self.assertFalse(is_runaway('ぱんぱん'))
        self.assertFalse(is_runaway('え...な...ない......'))  # pauses, not a loop
        self.assertFalse(is_runaway('WHAAAAAAAAT'))
        self.assertEqual(length_cap(20, 20), 12)
        self.assertIsNone(guard('あ' * 20 + 'い' * 20, 32, 32))  # more glyphs than the crop holds
        self.assertEqual(guard('びくっ', 40, 120), 'びくっ')

    def test_direct_downloads_are_kept_only_with_the_published_checksum(self):
        from neocr.engines import models
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source.bin'
            source.write_bytes(b'weights')
            target = Path(folder) / 'cache' / 'model.bin'
            with self.assertRaises(ValueError):
                models._download_direct(source.as_uri(), target, '0' * 64)
            self.assertFalse(target.exists())
            import hashlib
            models._download_direct(source.as_uri(), target, hashlib.sha256(b'weights').hexdigest())
            self.assertEqual(target.read_bytes(), b'weights')


@unittest.skipUnless(os.environ.get('NEOCR_MODEL_TESTS') == '1', 'Explicit cached-model smoke tests')
class CachedModelTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        root = Path(__file__).resolve().parents[1]
        path = next((p for p in (root / 'test_ocr' / '009.webp', root / 'ground_truth' / '009.png') if p.exists()), None)
        if path is None:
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

    def test_hayai_segmentation(self):
        result = self.run_detector('hayai_seg')
        self.assertTrue({'text', 'bubble', 'panel'} <= {d.class_label for d in result.detections})
        for detection in result.detections:
            ys, xs = np.nonzero(detection.mask)
            if not len(xs):
                continue
            x, y = detection.mask_origin
            box = detection.bounding_box
            self.assertGreaterEqual(x + xs.min(), box.left * self.image.width - 4)
            self.assertLessEqual(x + xs.max(), box.right * self.image.width + 4)
            self.assertGreaterEqual(y + ys.min(), box.top * self.image.height - 4)
            self.assertLessEqual(y + ys.max(), box.bottom * self.image.height + 4)

    def test_manga_rtdetr(self):
        result = self.run_detector('manga_rtdetr')
        self.assertTrue({'text', 'bubble', 'panel'} <= {d.class_label for d in result.detections})
        self.assertFalse({'body', 'face'} & {d.class_label for d in result.detections})

    def test_text_mask_covers_the_lettering_only(self):
        from neocr.engines.masks.manga_text_mask import MangaTextMask
        dark = np.asarray(self.crop.convert('L')) < 100
        for variant in ('coverage', 'glyph'):
            mask, = MangaTextMask({'variant': variant, 'device': 'cpu'}).mask_texts([self.crop])
            self.assertEqual(mask.shape, dark.shape)
            self.assertGreater((mask & dark).sum() / dark.sum(), .8, variant)
            self.assertLess(mask.mean(), .75, variant)

    def test_paddle_vl(self):
        self.run_recognizer('paddleocr_vl_manga', {'max_new_tokens': 16})

    def test_hayai(self):
        self.run_recognizer('hayai', {'max_new_tokens': 32})

    def test_muscgab_readers(self):
        for name, config in (('manga_ocr_charspot', {}), ('manga_ocr_charspot', {'precision': 'fp32'}),
                             ('manga_ocr_charspot', {'variant': 'small'}), ('manga_ocr_charspot', {'variant': 'tiny'}),
                             ('manga_ocr_charspot', {'variant': 'nano'}),
                             ('manga_ocr_ar', {})):
            with self.subTest(name=name, **config):
                self.assertEqual(self.run_recognizer(name, config), '\u8ab0\u306b\u547d\u3058\u3089\u308c\u305f')

    def test_ncnn_readers(self):
        self.run_recognizer('hayai', {'backend': 'ncnn', 'device': 'auto', 'max_new_tokens': 32})


if __name__ == '__main__':
    unittest.main()
