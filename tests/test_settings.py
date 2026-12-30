import configparser
import unittest

from neocr.config import Config, remove_global_processing
from neocr.pipeline.base import Param
from neocr.pipeline.settings import merge_settings, normalize_text, validate_processing


class SettingsTests(unittest.TestCase):
    def test_global_and_model_processing_no_longer_override_pipeline(self):
        settings = merge_settings({'furigana_filter': True}, [{'furigana_filter': True}])
        self.assertFalse(settings.furigana_filter)

    def test_cascades_split_regions_and_ruby_free_readers_skip_the_ruby_filter(self):
        from neocr.engines.registry import get_engine_class
        from neocr.pipeline.settings import recommended_processing
        lines, regions = get_engine_class('ppocr_v6_det', 'detector'), get_engine_class('animetext', 'detector')
        by_line, by_balloon = (get_engine_class(name, 'recognizer') for name in ('ppocr_v6_rec', 'manga_ocr_charspot'))
        values = recommended_processing(lines, by_line, region_detector=regions)
        self.assertTrue(values['split_regions'] and values['furigana_filter'])
        self.assertFalse(recommended_processing(lines, by_line)['split_regions'])
        values = recommended_processing(lines, by_balloon, region_detector=regions)
        self.assertTrue(values['split_regions'])
        self.assertFalse(values['furigana_filter'])
        self.assertEqual(values['recognition_unit'], 'block')

    def test_explicit_false_overrides_recommended_true(self):
        settings = merge_settings(recommendations={'normalization_nfkc': True},
                                  pipeline_layer={'normalization_nfkc': False})
        self.assertFalse(settings.normalization_nfkc)
        self.assertEqual(settings.sources['normalization_nfkc'], 'pipeline')

    def test_request_does_not_modify_pipeline(self):
        base = merge_settings(pipeline_layer={'language': 'ja'})
        request = merge_settings(recommendations=base.values, request_layer={'language': 'en'})
        self.assertEqual(base.language, 'ja')
        self.assertEqual(request.language, 'en')

    def test_none_preset_disables_inherited_normalization(self):
        settings = merge_settings(recommendations={'normalization_nfkc': True},
                                  pipeline_layer={'normalization': 'none'})
        self.assertFalse(settings.normalization_nfkc)

    def test_unknown_processing_is_rejected(self):
        with self.assertRaises(ValueError):
            merge_settings(pipeline_layer={'read_from': 'clipboard'})

    def test_migration_preserves_credentials_and_pipeline_overrides(self):
        parsed = configparser.ConfigParser(interpolation=None)
        parsed.read_dict({'general': {'reorder_text': 'true', 'websocket_port': '7331'},
                          'hayai': {'normalization_nfkc': 'true', 'model_path': '/models/hayai'},
                          'azure': {'api_key': 'keep-me'},
                          'pipeline.reader': {'normalization_nfkc': 'false', 'recognizer': 'hayai'}})
        remove_global_processing(parsed)
        self.assertNotIn('reorder_text', parsed['general'])
        self.assertEqual(parsed['hayai']['model_path'], '/models/hayai')
        self.assertEqual(parsed['azure']['api_key'], 'keep-me')
        self.assertEqual(parsed['pipeline.reader']['normalization_nfkc'], 'false')

    def test_config_instances_are_isolated_without_creating_files(self):
        cfg = Config(config_path='/tmp/opencode/nonexistent-test-config.ini')
        self.assertFalse(cfg.has_config)
        self.assertEqual(cfg.pipeline_sections(), {})
        self.assertIsNone(cfg.get_general('furigana_filter'))

    def test_invalid_boolean_is_not_silently_false(self):
        for value in ('typo', [], {}, 2):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Param('switch', bool, default=True).validate(value)

    def test_integer_parameters_do_not_truncate_fractions(self):
        with self.assertRaises(ValueError):
            Param('threads', int, default=1).validate(1.5)

    def test_invalid_regex_is_a_validation_error(self):
        with self.assertRaisesRegex(ValueError, 'text removal expression'):
            validate_processing({'regex_filter': '['})

    def test_conflicting_width_policies_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_processing({'normalization_nfkc': True, 'normalization_h2z': True})

    def test_hayai_style_normalization_preserves_english_spaces(self):
        settings = merge_settings(pipeline_layer={'normalization': 'hayai_official'})
        self.assertEqual(normalize_text('\u8ab0 \u306b \u547d English words', settings),
                         '\u8ab0\u306b\u547d English words')


if __name__ == '__main__':
    unittest.main()
