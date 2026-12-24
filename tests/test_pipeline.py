import json
import unittest
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
from PIL import Image

from neocr.pipeline.data_types import (
    BoundingBox, DetectionData, EngineCapabilities, ImageProperties,
    Line, OcrDetectionResult, OcrResult, OcrTextResult, Paragraph, RecognitionData, Symbol, Word,
)
from neocr.pipeline.pipeline import OcrPipeline
from neocr.pipeline.settings import merge_settings


def capabilities(**kwargs):
    defaults = dict(symbols=False, symbol_bounding_boxes=False, words=False,
                    word_bounding_boxes=False, lines=True, line_bounding_boxes=True,
                    paragraphs=False, paragraph_bounding_boxes=False)
    return EngineCapabilities(**(defaults | kwargs))


def detection(box, label='text', **kwargs):
    x1, y1, x2, y2 = box
    return DetectionData(
        BoundingBox((x1 + x2) / 200, (y1 + y2) / 200,
                    (x2 - x1) / 100, (y2 - y1) / 100),
        polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        class_label=label, **kwargs,
    )


class Detector:
    name = readable_name = 'test_detector'
    available = local = threading_support = True
    detection_granularity = 'line'
    capabilities = capabilities()
    text_classes = {'text'}

    def __init__(self, detections):
        self.detections = detections

    def detect_bboxes(self, image):
        return OcrDetectionResult(ImageProperties(*image.size), self.detections)


class Recognizer:
    name = readable_name = 'test_recognizer'
    available = local = threading_support = True
    capabilities = capabilities(line_bounding_boxes=False)

    def __init__(self, texts):
        self.texts = texts
        self.crops = []

    def recognize_texts(self, image, crops, detections=None):
        self.crops = list(crops)
        return OcrTextResult([RecognitionData(t) for t in self.texts])


class PipelineTests(unittest.TestCase):
    def pipeline(self, detections, texts, region=None, **settings):
        recognizer = Recognizer(texts)
        return OcrPipeline(
            Detector(detections), recognizer, region_detector=region,
            settings=merge_settings({}, pipeline_layer=settings),
        )

    def test_similar_characters_do_not_delete_distinct_text(self):
        p = self.pipeline([detection((5, 5, 60, 50)), detection((40, 20, 90, 60))],
                          ['ABCD', 'DCBAXYZ'])
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(len(result.paragraphs), 2)

    def test_short_dialogue_is_not_furigana_by_size_alone(self):
        p = self.pipeline([detection((5, 5, 15, 8)), detection((30, 30, 80, 80))],
                          ['Yes', 'A much longer conversation'], furigana_filter=True)
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(len(result.paragraphs), 2)

    def test_unassigned_line_survives_region_miss(self):
        region = Detector([detection((60, 60, 95, 95), confidence=0.9)])
        region.detection_granularity = 'region'
        p = self.pipeline([detection((5, 5, 20, 30), confidence=0.9)],
                          ['outside', 'inside'], region=region)
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(len(p.recognizer.crops), 2)
        self.assertTrue(any(line.metadata.get('unassigned') for para in result.paragraphs for line in para.lines))
        self.assertIn('outside', [line.text for para in result.paragraphs for line in para.lines])

    def test_layout_classes_are_preserved_but_not_recognized(self):
        panel = detection((0, 0, 100, 100), label='frame', confidence=0.95,
                          mask=np.ones((100, 100), dtype=np.uint8))
        bubble = detection((20, 20, 80, 90), label='balloon', confidence=0.9)
        text = detection((30, 30, 70, 80), confidence=0.8)
        p = self.pipeline([panel, bubble, text], ['hello'])
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(len(p.recognizer.crops), 1)
        self.assertEqual({r.class_label for r in result.layout_regions}, {'frame', 'balloon', 'text'})
        self.assertIsNotNone(result.layout_regions[0].mask)
        json.dumps(asdict(result), allow_nan=False)

    def test_trimming_keeps_original_pixel_polygons(self):
        image = Image.new('RGB', (100, 100), 'white')
        image.paste('black', (20, 20, 80, 80))
        d = detection((10, 10, 30, 30))
        d.bounding_box = BoundingBox(1/3, 1/3, 1/3, 1/3)
        p = self.pipeline([d], ['hello'], trim_margins=True)
        result = p.run(image)
        polygon = result.layout_regions[0].polygon
        self.assertEqual(polygon, [[30, 30], [50, 30], [50, 50], [30, 50]])
        self.assertEqual(result.image_properties.width, 100)

    def test_crop_order_matches_result_geometry(self):
        p = self.pipeline([detection((5, 65, 20, 90)), detection((5, 5, 20, 30))],
                          ['top', 'bottom'])
        result = p.run(Image.new('RGB', (100, 100)))
        lines = [line for para in result.paragraphs for line in para.lines]
        self.assertEqual(lines[0].text, 'top')
        self.assertLess(lines[0].bounding_box.center_y, lines[1].bounding_box.center_y)

    def test_recognition_count_mismatch_is_not_silent_text_loss(self):
        p = self.pipeline([detection((5, 5, 20, 30)), detection((40, 40, 60, 65))], ['one'])
        with self.assertRaises(ValueError):
            p.run(Image.new('RGB', (100, 100)))

    def test_overlap_coverage_uses_lines_assigned_to_other_regions(self):
        region = Detector([detection((10, 10, 90, 90), confidence=.9),
                           detection((15, 15, 85, 85), confidence=.8)])
        region.detection_granularity = 'region'
        # Keep both nested regions: the recovery coverage check is under test, not merging.
        p = self.pipeline([detection((20, 20, 80, 80))], ['hello'], region=region, region_contain_action='keep')
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(len(p.recognizer.crops), 1)
        self.assertEqual(len(result.layout_regions), 3)

    def test_ruby_needs_parent_and_remains_in_layout(self):
        ruby = detection((42, 20, 46, 48), is_vertical=True)
        body = detection((30, 20, 40, 80), is_vertical=True)
        p = self.pipeline([body, ruby], ['\u304b\u3093\u3058', '\u6f22\u5b57'], furigana_filter=True)
        # Sorted by x descending at the same top: ruby then body.
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual([l.text for para in result.paragraphs for l in para.lines], ['\u6f22\u5b57'])
        self.assertEqual(len(result.layout_regions), 2)
        self.assertEqual(result.diagnostics[0]['reason'], 'ruby')

    def test_ruby_position_follows_body_orientation(self):
        kana, kanji = '\u304b\u3093\u3058', '\u6f22\u5b57'
        cases = (
            ('right of vertical body', (42, 20, 46, 48), (30, 20, 40, 80), 1),
            ('too far from the body', (45, 20, 49, 48), (30, 20, 40, 80), 2),
            ('left of vertical body', (24, 20, 28, 48), (30, 20, 40, 80), 2),
            ('above horizontal body', (20, 25, 50, 29), (10, 30, 80, 40), 1),
            ('below horizontal body', (20, 41, 50, 45), (10, 30, 80, 40), 2),
        )
        for name, ruby, body, kept in cases:
            with self.subTest(name):
                p = self.pipeline([detection(body), detection(ruby)], [kanji, kana], furigana_filter=True)
                p.recognizer.recognize_texts = lambda image, crops, detections=None: OcrTextResult(
                    [RecognitionData(kanji if d.bounding_box.width * 100 > 9.5 and d.bounding_box.height * 100 > 9.5
                                     else kana) for d in detections])
                result = p.run(Image.new('RGB', (100, 100)))
                self.assertEqual(sum(len(para.lines) for para in result.paragraphs), kept)

    def test_punctuation_is_never_ruby(self):
        p = self.pipeline([detection((30, 20, 40, 80)), detection((42, 20, 46, 30))],
                          ['\u6f22\u5b57', '\uff01\uff1f'], furigana_filter=True)
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(sum(len(para.lines) for para in result.paragraphs), 2)

    def test_repeated_dialogue_elsewhere_is_not_a_duplicate(self):
        p = self.pipeline([detection((5, 5, 30, 25)), detection((55, 55, 80, 75))], ['hello', 'hello'])
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(len(result.paragraphs), 2)

    def test_prepared_crop_maps_symbol_geometry_and_keeps_recognition_metadata(self):
        d = detection((20, 20, 60, 80), crop=np.zeros((30, 20, 3), dtype=np.uint8),
                      crop_transform=np.array([[2, 0, 20], [0, 2, 20], [0, 0, 1]]))
        p = self.pipeline([d], ['x'])
        recognized = RecognitionData('x', symbols=[Symbol('x', BoundingBox(5, 10, 2, 4))],
                                     metadata={'confidence_kind': 'adjusted'})
        p.recognizer.recognize_texts = lambda *a, **kw: OcrTextResult([recognized])
        result = p.run(Image.new('RGB', (100, 100)))
        line = result.paragraphs[0].lines[0]
        box = line.words[0].symbols[0].bounding_box
        self.assertAlmostEqual(box.center_x, .3)
        self.assertAlmostEqual(box.center_y, .4)
        self.assertAlmostEqual(box.width, .04)
        self.assertEqual(line.metadata['recognition'], [{'confidence_kind': 'adjusted'}])

    def test_unified_word_separators_survive_processing(self):
        box = BoundingBox(.5, .5, .5, .5)
        for separator, expected in ((None, 'English words'), ('', 'Englishwords'), ('-', 'English-words')):
            with self.subTest(separator=separator):
                result = OcrResult(ImageProperties(100, 100), capabilities(), [Paragraph(box, [
                    Line(box, [Word('English', box, separator=separator), Word('words', box)]),
                ])])
                unified = SimpleNamespace(name='test', readable_name='test', capabilities=capabilities(),
                                          read_full_image=lambda image: result)
                processed = OcrPipeline(unified=unified).run(Image.new('RGB', (100, 100)))
                self.assertEqual(processed.paragraphs[0].lines[0].text, expected)

    def test_ruby_does_not_cross_known_text_containers(self):
        p = self.pipeline([
            detection((43, 20, 47, 48), is_vertical=True, metadata={'parent_region_id': 'other'}),
            detection((30, 20, 40, 80), is_vertical=True, metadata={'parent_region_id': 'body'}),
        ], ['\u306f\u3044', '\u6f22\u5b57'], furigana_filter=True)
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(len(result.paragraphs), 2)

    def test_page_probability_mask_is_used_without_losing_original_mask(self):
        mask = np.full((100, 100), .1, dtype=np.float32)
        mask[40:60, 40:60] = .9
        d = detection((10, 10, 90, 90))
        p = self.pipeline([d], ['x'], mask_crops=True, deskew=False)
        p.detector.detect_bboxes = lambda image: OcrDetectionResult(ImageProperties(100, 100), [d], mask=mask)
        result = p.run(Image.new('RGB', (100, 100), 'black'))
        crop = p.recognizer.crops[0]
        self.assertEqual(crop.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(crop.getpixel((40, 40)), (0, 0, 0))
        self.assertTrue(any(region.kind == 'text_mask' for region in result.layout_regions))
        self.assertAlmostEqual(float(mask[0, 0]), .1)

    def nested_detector(self):
        detector = Detector([
            detection((10, 10, 60, 90), label='text_block', confidence=.5),   # block
            detection((40, 12, 58, 88), label='text_block', confidence=.9),   # its right column, scored higher
            detection((12, 12, 30, 70), label='text_block', confidence=.8),   # its left column
            detection((0, 0, 100, 100), label='frame', confidence=.95),       # panel holding everything
        ])
        detector.detection_granularity = 'region'
        detector.text_classes = {'text_block'}
        return detector

    def test_nested_regions_merge_into_their_container_regardless_of_score(self):
        recognizer = Recognizer(['block'])
        p = OcrPipeline(self.nested_detector(), recognizer, settings=merge_settings({}, pipeline_layer={}))
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(len(recognizer.crops), 1)
        self.assertEqual(recognizer.crops[0].size, (50, 80))
        text = [r for r in result.layout_regions if r.class_label == 'text_block']
        self.assertEqual(len(text), 1)
        self.assertEqual(text[0].metadata['nested_regions'], 2)
        self.assertAlmostEqual(text[0].confidence, .9)
        self.assertIn('frame', {r.class_label for r in result.layout_regions})

    def test_nested_region_drop_depends_on_score_order_and_keep_is_raw(self):
        # Drop keeps the higher-scored fragments first, so the block survives beside them;
        # only a container scored above its fragments absorbs them.
        for action, block_score, crops in (('drop', .5, 3), ('drop', .95, 1), ('keep', .95, 3)):
            with self.subTest(action=action, block_score=block_score):
                detector = self.nested_detector()
                detector.detections[0].confidence = block_score
                recognizer = Recognizer(['x'] * crops)
                p = OcrPipeline(detector, recognizer,
                                settings=merge_settings({}, pipeline_layer={'region.contain_action': action}))
                p.run(Image.new('RGB', (100, 100)))
                self.assertEqual(len(recognizer.crops), crops)

    def test_region_nms_reaches_detectors_returning_raw_candidates(self):
        seen = []
        detector = self.nested_detector()
        original = detector.detect_bboxes
        detector.detect_bboxes = lambda image, nms=False: seen.append(nms) or original(image)
        for value in (False, True):
            p = OcrPipeline(detector, Recognizer(['x']), settings=merge_settings({}, pipeline_layer={'region.nms': value}))
            p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(seen, [False, True])

    def test_slanted_vertical_line_is_rectified_upright(self):
        # A column leaning ~31 degrees (page 032). Ordering corners by x then y made a wide crop
        # rotated clockwise, which the recognizer read backwards.
        d = detection((20, 10, 70, 90))
        d.polygon = [[20, 80], [56, 10], [70, 19], [34, 90]]
        p = self.pipeline([d], ['x'])
        p.run(Image.new('RGB', (100, 100)))
        crop = p.recognizer.crops[0]
        self.assertGreater(crop.height, 3 * crop.width)

    def test_low_confidence_reads_are_hidden_but_unscored_ones_kept(self):
        p = self.pipeline([detection((70, 10, 80, 50)), detection((40, 10, 50, 50)), detection((10, 10, 20, 50))],
                          [], min_line_confidence=.5, furigana_filter=False)
        p.recognizer.recognize_texts = lambda *a, **kw: OcrTextResult([
            RecognitionData('本文', confidence=.9), RecognitionData('@', confidence=.2), RecognitionData('無印')])
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual(sorted(line.text for para in result.paragraphs for line in para.lines), ['本文', '無印'])
        self.assertEqual([d['reason'] for d in result.diagnostics], ['low confidence'])

    def test_hidden_low_confidence_read_does_not_remove_its_duplicate(self):
        p = self.pipeline([detection((10, 10, 20, 50)), detection((10, 10, 20, 51))], [],
                          min_line_confidence=.5, furigana_filter=False)
        p.recognizer.recognize_texts = lambda *a, **kw: OcrTextResult([
            RecognitionData('同じ', confidence=.2), RecognitionData('同じ')])
        result = p.run(Image.new('RGB', (100, 100)))
        self.assertEqual([line.text for para in result.paragraphs for line in para.lines], ['同じ'])
        self.assertEqual([d['reason'] for d in result.diagnostics], ['low confidence'])

    def test_padding_does_not_disable_quadrilateral_rectification(self):
        d = detection((20, 20, 80, 80))
        d.polygon = [[30, 20], [80, 30], [70, 80], [20, 70]]
        p = self.pipeline([d], ['x'], crop_padding_mode='uniform', crop_padding_ratio=.1)
        p.run(Image.new('RGB', (100, 100)))
        crop = p.recognizer.crops[0]
        # Rectified slanted edges plus margin, not the 72x72 outer rectangle.
        self.assertGreater(crop.width, 51)
        self.assertLess(crop.width, 72)


if __name__ == '__main__':
    unittest.main()
