import os
import unittest
from email import message_from_bytes
from zipfile import ZipFile


@unittest.skipUnless(os.environ.get('NEOCR_TEST_WHEEL'), 'Explicit built-wheel inspection')
class PackagingTests(unittest.TestCase):
    def test_wheel_contains_new_adapters_and_excludes_removed_or_private_files(self):
        with ZipFile(os.environ['NEOCR_TEST_WHEEL']) as archive:
            names = set(archive.namelist())
            required = {
                'neocr/engines/detectors/ppocr_v6.py', 'neocr/engines/detectors/shadowb.py',
                'neocr/engines/detectors/yomitoku_dbnet.py', 'neocr/engines/recognizers/ppocr_v6.py',
                'neocr/engines/recognizers/manga_ocr_mobile.py', 'neocr/engines/recognizers/paddleocr_vl_manga.py',
                'neocr/pipeline_editor.py', 'neocr/pipeline/geometry.py', 'neocr/pipeline/postprocessing.py',
                'neocr/engines/_vendor/yomitoku/resource/charset.txt',
            }
            self.assertTrue(required <= names, required - names)
            for forbidden in ('lordtrilink.py', 'manga_ocr_tflite.py', 'opencode.json', 'test_ocr/'):
                self.assertFalse(any(forbidden in name for name in names), forbidden)
            metadata_name = next(name for name in names if name.endswith('.dist-info/METADATA'))
            metadata = message_from_bytes(archive.read(metadata_name))
            extras = set(metadata.get_all('Provides-Extra'))
            self.assertTrue({'manga-ocr-mobile', 'ppocr-v6', 'paddleocr-vl-manga', 'hayai-onnx'} <= extras)
            self.assertNotIn('manga-ocr-tflite', extras)
            entries = archive.read(metadata_name.replace('METADATA', 'entry_points.txt')).decode()
            self.assertIn('neocr_benchmark = neocr.benchmark:main', entries)


if __name__ == '__main__':
    unittest.main()
