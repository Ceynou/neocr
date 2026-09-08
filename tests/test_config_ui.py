import configparser
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(os.environ.get('DISPLAY'), 'Tk display unavailable')
class ConfigUiTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from neocr.config_editor import ConfigGUI
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / 'config.ini'
        self.path.write_text('[general]\nfurigana_filter = True\noutput_format = text\n'
                             '[pipeline.reader]\ndetector = animetext\nrecognizer = hayai\n'
                             'normalization_nfkc = false\n', encoding='utf-8')
        self.root = tk.Tk()
        self.root.withdraw()
        self.editor = ConfigGUI(self.root, config_path=self.path)

    def tearDown(self):
        self.root.destroy()
        self.temporary.cleanup()

    def test_processing_tab_removed_and_settings_have_tooltips(self):
        from neocr.pipeline.settings import LAYERABLE_DEFAULTS
        tabs = [self.editor.notebook.tab(tab, 'text') for tab in self.editor.notebook.tabs()]
        self.assertNotIn('Processing', tabs)
        self.assertTrue(set(self.editor.widgets).isdisjoint(LAYERABLE_DEFAULTS))
        for key, info in self.editor.widgets.items():
            widget = info.get('widget')
            if widget is not None:
                self.assertTrue(hasattr(widget, '_neocr_tooltip'), key)

    def test_grouped_pipeline_dialog_preserves_explicit_false(self):
        from neocr.pipeline_editor import PipelineDialog
        dialog = PipelineDialog(self.editor, 'reader')
        titles = [dialog.notebook.tab(tab, 'text') for tab in dialog.notebook.tabs()]
        self.assertEqual(titles, ['Models', 'Image Preparation', 'Detection & Layout', 'Text Cleanup', 'Output'])
        self.assertTrue(dialog.recommended['normalization_nfkc'])
        value, widget, custom, status = dialog.fields['normalization_nfkc']
        self.assertTrue(custom.get())
        self.assertFalse(value.get())
        for key, (_, field, _, _) in dialog.fields.items():
            self.assertTrue(hasattr(field, '_neocr_tooltip'), key)
        with patch('neocr.pipeline_editor.messagebox.showerror') as errors:
            dialog.save()
            errors.assert_not_called()
        self.assertFalse(self.editor.pipeline_sections_data['reader']['normalization_nfkc'])

    def test_save_removes_global_processing_and_creates_backup(self):
        with patch('neocr.config_editor.messagebox.showinfo'), patch('neocr.config_editor.messagebox.showerror') as errors:
            self.editor.save_config()
            errors.assert_not_called()
        parsed = configparser.ConfigParser()
        parsed.read(self.path)
        self.assertNotIn('output_format', parsed['general'])
        self.assertNotIn('furigana_filter', parsed['general'])
        self.assertEqual(parsed['pipeline.reader']['normalization_nfkc'], 'false')
        self.assertTrue(self.path.with_suffix('.ini.before-pipeline-processing.bak').exists())

    def test_pipeline_editor_preserves_preset_and_model_source_overrides(self):
        from neocr.pipeline_editor import PipelineDialog
        section = self.editor.pipeline_sections_data['reader']
        section['normalization'] = 'none'
        section['recognizer.repo_id'] = 'example/custom-model'
        dialog = PipelineDialog(self.editor, 'reader')
        self.assertFalse(dialog.custom['normalization_cjk_spaces'])
        self.assertIn('recognizer.repo_id', dialog.parameter_fields)
        with patch('neocr.pipeline_editor.messagebox.showerror') as errors:
            dialog.save()
            errors.assert_not_called()
        self.assertEqual(self.editor.pipeline_sections_data['reader']['recognizer.repo_id'], 'example/custom-model')

    def test_unified_line_processing_is_available_but_crop_controls_are_not(self):
        from neocr.pipeline_editor import PipelineDialog
        self.editor.pipeline_sections_data['unified'] = {'unified': 'easyocr'}
        dialog = PipelineDialog(self.editor, 'unified')
        self.assertTrue(dialog.supported('reorder_text'))
        self.assertTrue(dialog.supported('furigana_filter'))
        self.assertFalse(dialog.supported('crop_padding_mode'))
        self.assertFalse(dialog.supported('mask_crops'))


if __name__ == '__main__':
    unittest.main()
