import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neocr.config import Config
from neocr.engines.registry import AVAILABLE_UNIFIED
from neocr.pipeline.data_types import EngineCapabilities
from neocr.pipeline_manager import PipelineManager
from neocr.run import _merge_request_settings, get_or_build_request_pipeline
from neocr.state import state


class LanguageEngine:
    name = readable_name = config_entry = 'test_language'
    languages = ['ja', 'en']
    capabilities = EngineCapabilities(lines=True, line_bounding_boxes=True)
    PARAMS = []
    available = local = threading_support = True

    def __init__(self, config, language='ja'):
        self.language = language


class ManagerTests(unittest.TestCase):
    def setUp(self):
        state.reset()
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.registry = patch.dict(AVAILABLE_UNIFIED, {'test_language': LanguageEngine})
        self.registry.start()
        self.addCleanup(self.registry.stop)
        self.manager = PipelineManager(configuration=Config(config_path=Path(self.folder.name) / 'absent.ini'))
        state.pipeline_manager = self.manager

    def tearDown(self):
        state.reset()

    def test_request_language_initializes_and_caches_separate_engine(self):
        active = self.manager.get('test_language')
        state.engine_instances = [active]
        english = get_or_build_request_pipeline({'pipeline': 'test_language', 'language': 'en'})
        self.assertEqual(english.unified.language, 'en')
        self.assertEqual(active.unified.language, 'ja')
        self.assertIs(get_or_build_request_pipeline({'language': 'en'}), english)
        self.assertIs(get_or_build_request_pipeline({}), active)
        self.assertIsNone(get_or_build_request_pipeline({'language': 'xx'}))
        self.assertIn('not xx', self.manager.errors['test_language@xx'])

    def test_load_errors_are_recorded_and_retry_can_succeed(self):
        with patch.object(self.manager, 'build', side_effect=FileNotFoundError('uncached weights')):
            self.assertIsNone(self.manager.get('test_language'))
        self.assertIn('uncached weights', self.manager.errors['test_language'])
        self.assertTrue(self.manager.get('test_language').available)
        self.assertNotIn('test_language', self.manager.errors)

    def test_invalid_compositions_and_parameters_fail_before_loading(self):
        for section in (
                {'unified': 'test_language', 'recognizer': 'hayai'},
                {'recognizer': 'hayai', 'recognizer.typo': 3},
                {'recognizer': 'hayai', 'detector.conf': .1},
                {'region_detector': 'shadowb', 'detector': 'shadowb', 'recognizer': 'hayai'}):
            with self.subTest(section=section), self.assertRaises(ValueError):
                self.manager.parse_section('test', section)

    def test_cascade_request_uses_resolvable_cache_name(self):
        name = 'shadowb+ppocr_v6_det+ppocr_v6_rec'
        descriptor = self.manager.resolve(name)
        self.assertEqual(descriptor.region_detector, 'shadowb')
        with patch.object(self.manager, 'get') as get:
            get_or_build_request_pipeline({'region_detector': 'shadowb', 'detector': 'ppocr_v6_det',
                                          'recognizer': 'ppocr_v6_rec'})
            get.assert_called_once_with(name, log_loading=False, language=None)

    def test_invalid_request_does_not_mutate_active_settings(self):
        active = self.manager.get('test_language')
        active.settings.values['normalization_nfkc'] = True
        with self.assertRaises(ValueError):
            _merge_request_settings(active, {'normalization_h2z': True})
        self.assertFalse(active.settings.normalization_h2z)
        for request in ({'pipeline': 1}, {'pipeline': 'test_language', 'recognizer': 'hayai'},
                        {'detector': 'ppocr_v6_det'}, {'unified': 'test_language', 'engine': 'easyocr'}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                get_or_build_request_pipeline(request)


if __name__ == '__main__':
    unittest.main()
