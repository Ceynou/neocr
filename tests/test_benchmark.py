import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from neocr.benchmark import _assignment, main, score_units
from neocr.pipeline.data_types import EngineCapabilities, ImageProperties, OcrResult
from neocr.pipeline.settings import Settings


class BenchmarkTests(unittest.TestCase):
    def test_duplicate_predictions_count_as_insertions(self):
        text = ((0, 0, 10, 10), 'hello')
        score = score_units([text, text], [text])
        self.assertEqual(score['cer'], 1.0)
        self.assertEqual(score['extra_characters'], 5)

    def test_wrong_place_is_not_rescued_by_correct_text(self):
        score = score_units([((100, 100, 110, 110), 'hello')], [((0, 0, 10, 10), 'hello')])
        self.assertEqual(score['matched'], 0)
        self.assertEqual(score['cer'], 2.0)

    def test_missing_text_counts_as_deletions(self):
        score = score_units([], [((0, 0, 10, 10), 'hello')])
        self.assertEqual(score['cer'], 1.0)

    def test_assignment_is_one_to_one_and_optimal(self):
        result = set(_assignment([[1, 2, 10], [1, 8, 10], [10, 10, 1]]))
        self.assertEqual(result, {(0, 1), (1, 0), (2, 2)})

    def test_console_entry_point_returns_success_not_a_report_dict(self):
        result = OcrResult(ImageProperties(10, 10), EngineCapabilities())
        pipeline = SimpleNamespace(name='test', available=True, settings=Settings(), run=lambda *a, **kw: result)
        with tempfile.TemporaryDirectory() as folder, patch('neocr.pipeline_manager.PipelineManager') as manager, \
                patch('builtins.print'):
            path = Path(folder) / 'page.png'
            Image.new('RGB', (10, 10)).save(path)
            manager.return_value.build.return_value = pipeline
            self.assertIsNone(main(['--pipeline', 'test', '--paths', str(path), '--hygiene-only']))


if __name__ == '__main__':
    unittest.main()
