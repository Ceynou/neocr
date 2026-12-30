import math
import unittest

import numpy as np
from PIL import Image

from neocr.pipeline.alignment import (
    character_lines, monotonic_assignment, proportional_counts, reading_lines, reading_order, transfer_boxes,
)
from neocr.pipeline.data_types import BoundingBox, EngineCapabilities, OcrTextResult, RecognitionData, Symbol
from neocr.pipeline.geometry import upright_quad
from neocr.pipeline.grouping import are_fragments, group_lines, split_block
from neocr.pipeline.pipeline import OcrPipeline
from neocr.pipeline.settings import merge_settings

from test_pipeline import Detector, Recognizer, detection


COLUMNS = [(60, 10, 70, 90), (45, 10, 55, 70), (30, 10, 40, 80)]  # one vertical balloon, right to left
ELSEWHERE = (5, 60, 15, 95)


class GroupingTests(unittest.TestCase):
    def test_adjacent_columns_form_one_block_and_distant_text_stays_apart(self):
        blocks = group_lines(COLUMNS + [ELSEWHERE])
        self.assertEqual(len(set(blocks[:3])), 1)
        self.assertNotEqual(blocks[3], blocks[0])

    def test_staggered_columns_are_separate_balloons(self):
        self.assertEqual(len(set(group_lines([(60, 10, 70, 40), (48, 60, 58, 90)]))), 2)

    def test_stacked_horizontal_rows_group_and_rotated_lines_do_not(self):
        rows = [(10, 10, 90, 20), (20, 24, 80, 34)]
        self.assertEqual(len(set(group_lines(rows))), 1)
        tilted = [[10, 10], [90, 30], [88, 40], [8, 20]]
        flat = [[10, 44], [90, 44], [90, 54], [10, 54]]
        self.assertEqual(len(set(group_lines([(8, 10, 90, 40), (10, 44, 90, 54)], polygons=[tilted, flat]))), 2)


def quad(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def slanted(center, length, thickness, degrees):
    """Corners of a vertical line whose reading direction leans `degrees` from straight down."""
    axis = np.array([math.sin(math.radians(degrees)), math.cos(math.radians(degrees))])
    across = np.array([axis[1], -axis[0]])
    return [list(np.asarray(center) + a * axis * length / 2 + b * across * thickness / 2)
            for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1))]


class UprightQuadTests(unittest.TestCase):
    def test_slanted_column_starts_at_its_top_edge(self):
        # Page 032: a column leaning about 31 degrees, corners in the detector's x-then-y order.
        corners = upright_quad([[73, 580], [142, 466], [173, 485], [104, 598]])
        np.testing.assert_allclose(corners[0], [142, 466])
        self.assertGreater(np.linalg.norm(corners[3] - corners[0]), 3 * np.linalg.norm(corners[1] - corners[0]))

    def test_counterclockwise_corners_are_reordered(self):
        np.testing.assert_allclose(upright_quad([[0, 0], [0, 10], [40, 10], [40, 0]]),
                                   [[0, 0], [40, 0], [40, 10], [0, 10]])


class FragmentTests(unittest.TestCase):
    def test_pieces_of_one_column_join(self):
        # ちは / ―っス on page 035: the detector split one column at a long dash.
        self.assertTrue(are_fragments(quad(828, 995, 897, 1126), quad(828, 1094, 899, 1426), 2.0))

    def test_wide_spaces_join_only_within_the_gap(self):
        # 1月22日 (金) on page 131, 1.8 thicknesses apart.
        date, weekday = quad(39, 968, 340, 1045), quad(476, 975, 567, 1036)
        self.assertTrue(are_fragments(date, weekday, 2.0))
        self.assertFalse(are_fragments(date, weekday, 1.5))

    def test_neighbouring_columns_ruby_and_stacked_balloons_stay_apart(self):
        column = quad(60, 10, 70, 90)
        self.assertFalse(are_fragments(column, quad(45, 10, 55, 70), 2.0))
        self.assertFalse(are_fragments(column, quad(71, 20, 75, 40), 2.0))
        # Two balloons stacked in one column, a fifth of the thickness apart sideways (page p_073).
        self.assertFalse(are_fragments(quad(163, 649, 195, 705), quad(155, 759, 190, 797), 2.0))

    def test_slanted_pieces_are_measured_along_their_own_axis(self):
        first = slanted((100, 100), 60, 20, 30)
        axis = np.array([math.sin(math.radians(30)), math.cos(math.radians(30))])
        second = slanted(np.array([100, 100]) + axis * 80, 40, 20, 30)
        neighbour = slanted(np.array([100, 100]) + np.array([axis[1], -axis[0]]) * 26, 60, 20, 30)
        self.assertTrue(are_fragments(first, second, 2.0))
        self.assertFalse(are_fragments(first, neighbour, 2.0))


class AlignmentTests(unittest.TestCase):
    def test_monotonic_assignment_overrides_a_stray_box(self):
        # Character 2 looks closest to line 0, but text cannot go back to an earlier line.
        cost = [[0, 1], [1, 0], [.4, .6], [1, 0], [1, 0]]
        self.assertEqual(monotonic_assignment(cost), [0, 1, 1, 1, 1])

    def test_proportional_counts_preserve_total(self):
        self.assertEqual(proportional_counts(10, [8, 6, 1]), [5, 4, 1])
        self.assertEqual(sum(proportional_counts(7, [1, 1, 1])), 7)

    def test_boxes_transfer_through_character_alignment(self):
        points = transfer_boxes('ABXD', 'ABCD', [(0, 0), (1, 0), (2, 0), (3, 0)])
        self.assertEqual(points, [(0, 0), (1, 0), (2, 0), (3, 0)])
        self.assertEqual(transfer_boxes('AQB', 'AB', [(0, 0), (1, 0)])[1], None)

    def test_characters_follow_reading_order(self):
        polygons = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]] for x1, y1, x2, y2 in COLUMNS]
        order = reading_order(COLUMNS, True)
        self.assertEqual(order, [0, 1, 2])
        points = [(65, 20), (65, 50), (50, 20), (35, 30), (35, 60)]
        self.assertEqual(character_lines(points, polygons, [10, 10, 10], order), [0, 0, 1, 2, 2])


class BlockRecognitionTests(unittest.TestCase):
    def pipeline(self, recognizer, aligner=None, **settings):
        detector = Detector([detection(rect, is_vertical=True) for rect in COLUMNS + [ELSEWHERE]])
        layer = {'group_lines': True, 'recognition_unit': 'block', 'furigana_filter': False, **settings}
        return OcrPipeline(detector, recognizer, aligner=aligner, settings=merge_settings({}, pipeline_layer=layer))

    @staticmethod
    def lines(result):
        return [[line.text for line in paragraph.lines] for paragraph in result.paragraphs]

    def test_block_is_read_once_and_split_by_line_length(self):
        recognizer = Recognizer(['一二三四五六七八九十十一十二', 'solo'])
        result = self.pipeline(recognizer).run(Image.new('RGB', (100, 100), 'white'))
        self.assertEqual(len(recognizer.crops), 2)
        self.assertEqual(recognizer.crops[0].size, (40, 80))
        texts = self.lines(result)
        self.assertIn(['一二三四五', '六七八九', '十十一十二'], texts)
        self.assertIn(['solo'], texts)
        block = next(p for p in result.paragraphs if len(p.lines) == 3)
        self.assertEqual(block.detection_metadata['alignment'], 'line length')
        self.assertEqual(block.detection_metadata['block_text'], '一二三四五六七八九十十一十二')
        self.assertEqual(''.join(line.text for line in block.lines), block.detection_metadata['block_text'])

    def test_recognizer_line_breaks_take_precedence_over_length(self):
        result = self.pipeline(Recognizer(['あいうえお か きくけこさ', 'solo'])).run(Image.new('RGB', (100, 100), 'white'))
        self.assertIn(['あいうえお', 'か', 'きくけこさ'], self.lines(result))

    def test_character_boxes_place_text_and_map_to_page(self):
        recognizer = Recognizer([])
        # Block crop origin is (30, 10): the first column spans crop x 30..40.
        chars = [('甲', 35, 20), ('乙', 35, 40), ('丙', 20, 10), ('丁', 5, 50)]

        def read(image, crops, detections=None):
            recognizer.crops = list(crops)
            symbols = [Symbol(c, BoundingBox(x, y, 6, 6), confidence=.9) for c, x, y in chars]
            return OcrTextResult([RecognitionData('甲乙丙丁', symbols=symbols), RecognitionData('solo')])
        recognizer.recognize_texts = read
        result = self.pipeline(recognizer).run(Image.new('RGB', (100, 100), 'white'))
        self.assertIn(['甲乙', '丙', '丁'], self.lines(result))
        block = next(p for p in result.paragraphs if len(p.lines) == 3)
        self.assertEqual(block.detection_metadata['alignment'], 'recognizer character boxes')
        symbol = block.lines[0].words[0].symbols[0]
        self.assertAlmostEqual(symbol.bounding_box.center_x, .65)
        self.assertAlmostEqual(symbol.bounding_box.center_y, .30)

    def test_aligner_boxes_place_recognizer_text(self):
        class Aligner(Recognizer):
            capabilities = EngineCapabilities(symbols=True, symbol_bounding_boxes=True)

            def recognize_texts(self, image, crops, detections=None):
                self.crops = list(crops)
                symbols = [Symbol(c, BoundingBox(x, y, 6, 6)) for c, x, y in
                           (('甲', 35, 20), ('乙', 35, 40), ('西', 20, 10), ('丁', 5, 50))]
                return OcrTextResult([RecognitionData('甲乙西丁', symbols=symbols)])
        aligner = Aligner([])
        result = self.pipeline(Recognizer(['甲乙丙丁', 'solo']), aligner=aligner).run(Image.new('RGB', (100, 100), 'white'))
        self.assertEqual(len(aligner.crops), 1)  # Only block crops are aligned.
        self.assertIn(['甲乙', '丙', '丁'], self.lines(result))
        block = next(p for p in result.paragraphs if len(p.lines) == 3)
        self.assertEqual(block.detection_metadata['alignment'], 'aligner character boxes')

    def test_block_lines_without_detector_direction_are_ordered_by_shape(self):
        # Detector lines carry no direction: the block's shape decides, and the lines come out right to left.
        detector = Detector([detection(rect) for rect in COLUMNS])
        p = OcrPipeline(detector, Recognizer(['あいうえお か きくけこさ']), settings=merge_settings({}, pipeline_layer={
            'group_lines': True, 'recognition_unit': 'block', 'reorder_text': True}))
        result = p.run(Image.new('RGB', (100, 100), 'white'))
        self.assertEqual(result.paragraphs[0].writing_direction, 'TOP_TO_BOTTOM')
        self.assertEqual([line.text for line in result.paragraphs[0].lines], ['あいうえお', 'か', 'きくけこさ'])

    def test_aligner_must_return_character_boxes(self):
        with self.assertRaises(ValueError):
            self.pipeline(Recognizer([]), aligner=Recognizer([]))

    def test_masked_block_crop_hides_text_outside_its_lines(self):
        image = Image.new('RGB', (100, 100), 'white')
        image.paste((0, 0, 0), (47, 76, 52, 80))  # Ink below the middle column, inside the block's rectangle.
        image.paste((0, 0, 0), (62, 50, 68, 55))  # Ink inside the first column.
        recognizer = Recognizer(['x' * 12, 'solo'])
        self.pipeline(recognizer).run(image)
        crop = recognizer.crops[0]
        self.assertEqual(crop.getpixel((19, 67)), (255, 255, 255))
        self.assertEqual(crop.getpixel((35, 42)), (0, 0, 0))

    def test_lines_are_grouped_on_their_text_extent(self):
        # Generous crop boxes touch; the glyphs themselves are more than two column widths apart.
        def run(extents):
            detections = [detection(box, metadata={'text_polygon': quad(*extent)} if extent else {})
                          for box, extent in zip(((40, 10, 60, 90), (20, 10, 40, 90)), extents)]
            layer = {'group_lines': True, 'furigana_filter': False}
            return OcrPipeline(Detector(detections), Recognizer(['甲', '乙']),
                               settings=merge_settings({}, pipeline_layer=layer)).run(Image.new('RGB', (100, 100), 'white'))
        self.assertEqual(len(run([None, None]).paragraphs), 1)
        self.assertEqual(len(run([(47, 10, 53, 90), (27, 10, 33, 90)]).paragraphs), 2)

    def test_split_pieces_of_a_line_are_read_once(self):
        detector = Detector([detection((40, 10, 50, 45)), detection((40, 52, 50, 90)), detection((20, 10, 30, 60))])
        recognizer = Recognizer(['一二三', '四五'])
        layer = {'join_fragments': True, 'furigana_filter': False}
        result = OcrPipeline(detector, recognizer, settings=merge_settings({}, pipeline_layer=layer)).run(
            Image.new('RGB', (100, 100), 'white'))
        self.assertEqual(len(recognizer.crops), 2)
        self.assertEqual(recognizer.crops[0].size, (10, 80))
        joined = next(line for p in result.paragraphs for line in p.lines if line.text == '一二三')
        self.assertEqual(joined.region_ids, ['detector:0', 'detector:1'])
        self.assertAlmostEqual(joined.bounding_box.height, .8)
        separate = Recognizer(['a', 'b', 'c'])
        OcrPipeline(detector, separate, settings=merge_settings({}, pipeline_layer={'furigana_filter': False})).run(
            Image.new('RGB', (100, 100), 'white'))
        self.assertEqual(len(separate.crops), 3)

    def test_line_unit_and_ungrouped_lines_are_unchanged(self):
        recognizer = Recognizer(['a', 'b', 'c', 'd'])
        result = self.pipeline(recognizer, recognition_unit='line').run(Image.new('RGB', (100, 100), 'white'))
        self.assertEqual(len(recognizer.crops), 4)
        self.assertEqual(sorted(len(p.lines) for p in result.paragraphs), [1, 3])


class SplitBlockTests(unittest.TestCase):
    @staticmethod
    def blocks(*polygons):
        return split_block(polygons, .9)

    def test_columns_of_one_balloon_stay_together(self):
        self.assertEqual(self.blocks(*[quad(*box) for box in COLUMNS]), [0, 0, 0])

    def test_staggered_and_stacked_balloons_are_separated(self):
        staggered = [quad(60, 10, 70, 60), quad(47, 45, 57, 98)]
        self.assertEqual(self.blocks(*staggered), [0, 1])
        self.assertEqual(self.blocks(quad(40, 10, 50, 40), quad(40, 55, 50, 90)), [0, 1])

    def test_pieces_of_a_line_and_ruby_stay_with_their_block(self):
        self.assertEqual(self.blocks(quad(40, 10, 50, 40), quad(40, 44, 50, 90)), [0, 0])
        self.assertEqual(self.blocks(quad(40, 10, 60, 90), quad(61, 40, 69, 60)), [0, 0])

    def test_text_sizes_and_directions_are_not_mixed(self):
        self.assertEqual(self.blocks(quad(50, 10, 80, 90), quad(30, 10, 40, 90)), [0, 1])
        self.assertEqual(self.blocks(quad(50, 10, 60, 90), quad(10, 10, 48, 20)), [0, 1])

    def test_slanted_columns_are_compared_along_their_own_direction(self):
        self.assertEqual(self.blocks(slanted((60, 50), 60, 10, 25), slanted((47.3, 44.1), 60, 10, 25)), [0, 0])


    def test_overlapping_lines_of_slanted_text_stay_together(self):
        # Page 032: a short leaning column that shares less than half its length with its neighbour.
        self.assertEqual(self.blocks(slanted((71, 78), 62, 29, 11), slanted((65, 113), 51, 29, 15)), [0, 0])


class MergedRegionTests(unittest.TestCase):
    """One region over two balloons: the lines decide."""
    LEFT, RIGHT = [(20, 50, 30, 95), (8, 50, 18, 90)], [(60, 5, 70, 40), (48, 5, 58, 35)]

    def run_pipeline(self, boxes, texts, regions, **settings):
        class Regions(Detector):
            detection_granularity = 'region'
            capabilities = EngineCapabilities(regions=True, region_bounding_boxes=True)
        recognizer = Recognizer(texts)
        layer = {'furigana_filter': False, **settings}
        result = OcrPipeline(Detector([detection(box) for box in boxes]), recognizer,
                             region_detector=Regions([detection(box, confidence=.9) for box in regions]),
                             settings=merge_settings({}, pipeline_layer=layer)).run(Image.new('RGB', (100, 100), 'white'))
        return result, recognizer

    def test_balloons_sharing_a_region_become_paragraphs(self):
        boxes = self.LEFT + self.RIGHT
        merged, _ = self.run_pipeline(boxes, list('abcd'), [(5, 2, 75, 98)])
        self.assertEqual([len(p.lines) for p in merged.paragraphs], [4])
        split, _ = self.run_pipeline(boxes, list('abcd'), [(5, 2, 75, 98)], split_regions=True)
        self.assertEqual(sorted(len(p.lines) for p in split.paragraphs), [2, 2])

    def test_lines_outside_every_region_are_gathered(self):
        result, _ = self.run_pipeline(self.LEFT + self.RIGHT, list('abcd'), [(45, 2, 75, 45)], split_regions=True)
        self.assertEqual(sorted(len(p.lines) for p in result.paragraphs), [2, 2])

    def test_pieces_in_different_regions_are_not_joined(self):
        pieces = [(40, 10, 50, 40), (40, 55, 50, 90)]
        _, apart = self.run_pipeline(pieces, ['a', 'b'], [(35, 5, 55, 45), (35, 50, 55, 95)], join_fragments=True)
        self.assertEqual(len(apart.crops), 2)
        _, joined = self.run_pipeline(pieces, ['a'], [(35, 5, 55, 95)], join_fragments=True)
        self.assertEqual(len(joined.crops), 1)


class CharacterLineTests(unittest.TestCase):
    """Lines made from the characters of a reader that needs no line detector."""

    @staticmethod
    def symbols(*places):
        return [Symbol(text, BoundingBox(x, y, w, h), confidence=.9) for text, x, y, w, h in places]

    def test_columns_and_rows_split_where_the_order_turns(self):
        columns = self.symbols(('A', 50, 10, 10, 10), ('B', 51, 22, 10, 10), ('C', 35, 10, 10, 10), ('D', 35, 22, 10, 10))
        self.assertEqual([''.join(s.text for s in line) for line in reading_lines(columns, True)], ['AB', 'CD'])
        rows = self.symbols(('A', 10, 10, 10, 10), ('B', 22, 11, 10, 10), ('C', 10, 25, 10, 10))
        self.assertEqual([''.join(s.text for s in line) for line in reading_lines(rows, False)], ['AB', 'C'])

    def test_a_slanted_column_and_side_by_side_digits_stay_whole(self):
        slant = self.symbols(*((str(i), 50 + 4 * i, 10 + 11 * i, 10, 10) for i in range(6)))
        self.assertEqual(len(reading_lines(slant, True)), 1)
        digits = self.symbols(('8', 50, 10, 10, 10), ('1', 47, 22, 5, 10), ('2', 53, 22, 5, 10), ('9', 50, 34, 10, 10))
        self.assertEqual(len(reading_lines(digits, True)), 1)
        self.assertEqual(reading_lines([], True), [])

    def test_a_region_detector_and_an_ordering_reader_give_lines(self):
        symbols = self.symbols(('A', 45, 10, 10, 10), ('B', 45, 22, 10, 10), ('-', 25, 15, 2, 20))
        reader = Recognizer([])
        reader.capabilities = EngineCapabilities(symbols=True, symbol_bounding_boxes=True, reading_order=True)
        reader.recognize_texts = lambda image, crops: OcrTextResult(
            [RecognitionData('AB-', symbols=symbols, is_vertical=True) for _ in crops])
        region = Detector([detection((20, 20, 80, 80))])
        region.detection_granularity = 'region'
        result = OcrPipeline(detector=region, recognizer=reader,
                             settings=merge_settings(pipeline_layer={'crop_padding_mode': 'none'})).run(
                                 Image.new('RGB', (100, 100), 'white'))
        self.assertTrue(result.engine_capabilities.line_bounding_boxes)
        paragraph, = result.paragraphs
        self.assertEqual([line.text for line in paragraph.lines], ['AB', '-'])
        self.assertEqual({line.granularity for line in paragraph.lines}, {'line'})
        self.assertEqual({line.writing_direction for line in paragraph.lines}, {'TOP_TO_BOTTOM'})
        first, dash = (line.bounding_box for line in paragraph.lines)
        np.testing.assert_allclose((first.left, first.top, first.right, first.bottom), (.6, .25, .7, .47))
        self.assertAlmostEqual(dash.width, .10)  # A lone dash gets the width of a glyph.
        self.assertEqual(result.layout_regions[0].metadata['raw_text'], 'AB-')

        reader.capabilities = EngineCapabilities(symbols=True, symbol_bounding_boxes=True)
        result = OcrPipeline(detector=region, recognizer=reader).run(Image.new('RGB', (100, 100), 'white'))
        self.assertEqual([line.granularity for line in result.paragraphs[0].lines], ['region'])


if __name__ == '__main__':
    unittest.main()
