"""Stages running at the same time, the text mask stage, and pages prepared ahead."""

import json
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from neocr.pipeline.data_types import EngineCapabilities, OcrTextResult, RecognitionData
from neocr.pipeline.pipeline import OcrPipeline
from neocr.pipeline.settings import merge_settings
from neocr.processing.lookahead import Job, LookAhead
from neocr.state import state
from test_pipeline import Detector, Recognizer, detection


class Meeting:
    """Both sides must be inside at the same time, else the barrier breaks."""

    def __init__(self, parties=2):
        self.barrier = threading.Barrier(parties)

    def wait(self):
        self.barrier.wait(timeout=5)


class MeetingDetector(Detector):
    def __init__(self, detections, meeting):
        super().__init__(detections)
        self.meeting = meeting

    def detect_bboxes(self, image):
        self.meeting.wait()
        return super().detect_bboxes(image)


class Masker:
    name = readable_name = 'test_masker'
    available = local = threading_support = True
    capabilities = EngineCapabilities(masks=True)

    def __init__(self, threshold=128, meeting=None):
        self.threshold, self.meeting, self.sizes = threshold, meeting, []

    def mask_texts(self, crops):
        if self.meeting:
            self.meeting.wait()
        self.sizes = [crop.size for crop in crops]
        return [np.asarray(crop.convert('L')) < self.threshold for crop in crops]


def page():
    image = Image.new('RGB', (100, 100), 'white')
    image.paste((0, 0, 0), (22, 22, 28, 58))        # A letter ...
    image.paste((190, 190, 190), (30, 20, 38, 60))  # ... on a grey patch of artwork
    return image


class StageTests(unittest.TestCase):
    def test_detectors_run_at_the_same_time(self):
        meeting = Meeting()
        region = MeetingDetector([detection((10, 10, 50, 70))], meeting)
        region.detection_granularity = 'region'
        lines = MeetingDetector([detection((20, 20, 40, 60))], meeting)
        result = OcrPipeline(lines, Recognizer(['a']), region_detector=region).run(page())
        self.assertEqual(result.paragraphs[0].lines[0].text, 'a')

    def test_engines_without_thread_support_run_in_turn(self):
        threads = []

        class Plain(Detector):
            threading_support = False

            def detect_bboxes(self, image):
                threads.append(threading.current_thread())
                return super().detect_bboxes(image)
        region = Plain([detection((10, 10, 50, 70))])
        region.detection_granularity = 'region'
        pipeline = OcrPipeline(Plain([detection((20, 20, 40, 60))]), Recognizer(['a']), region_detector=region)
        pipeline.run(page())
        self.assertEqual(set(threads), {threading.current_thread()})
        self.assertFalse(pipeline.lookahead)

    def test_a_failing_stage_fails_the_page_after_the_others_ended(self):
        ended = []

        class Slow(Detector):
            def detect_bboxes(self, image):
                time.sleep(.05)
                ended.append(image.getpixel((0, 0)))
                return super().detect_bboxes(image)

        class Broken(Detector):
            def detect_bboxes(self, image):
                raise RuntimeError('no memory')
        region = Slow([])
        region.detection_granularity = 'region'
        ok, message = OcrPipeline(Broken([]), Recognizer([]), region_detector=region)(page())
        self.assertEqual((ok, message, len(ended)), (False, 'no memory', 1))

    def test_mask_covers_blocks_and_does_not_wait_for_the_recognizer(self):
        meeting = Meeting()

        class Reader(Recognizer):
            def recognize_texts(self, image, crops, detections=None):
                meeting.wait()
                return super().recognize_texts(image, crops, detections)
        masker = Masker(meeting=meeting)
        lines = [detection((20, 20, 30, 60), group_id=0), detection((30, 20, 40, 60), group_id=0),
                 detection((70, 70, 90, 90))]
        result = OcrPipeline(Detector(lines), Reader(['a', 'b', 'c']), masker=masker).run(page())
        self.assertEqual(len(masker.sizes), 2)  # One crop per block, not per line
        region, = [r for r in result.layout_regions if r.kind == 'text_mask']
        self.assertEqual((region.mask['shape'], region.source), ([100, 100], 'test_masker'))
        self.assertTrue(result.engine_capabilities.masks)
        json.dumps(region.mask)

    def test_masked_crops_keep_the_contrast_of_dark_and_light_text(self):
        for inverted in (False, True):
            image = page()
            if inverted:
                image = Image.eval(image, lambda v: 255 - v)
            masker = Masker()
            if inverted:
                masker.mask_texts = lambda crops: [np.asarray(c.convert('L')) > 128 for c in crops]
            recognizer = Recognizer(['a'])
            OcrPipeline(Detector([detection((20, 20, 40, 60))]), recognizer, masker=masker,
                        settings=merge_settings(pipeline_layer={'mask_crops': True})).run(image)
            crop = np.asarray(recognizer.crops[0].convert('L'))
            text, artwork = (255, 0) if inverted else (0, 255)
            self.assertEqual(crop[20, 5], text)
            self.assertEqual(crop[20, 14], artwork)

    def test_an_empty_mask_leaves_the_crop_alone(self):
        recognizer = Recognizer(['a'])
        OcrPipeline(Detector([detection((20, 20, 40, 60))]), recognizer, masker=Masker(threshold=0),
                    settings=merge_settings(pipeline_layer={'mask_crops': True})).run(page())
        self.assertEqual(recognizer.crops[0].getpixel((14, 20)), (190, 190, 190))


class LookAheadTests(unittest.TestCase):
    def setUp(self):
        state.reset()
        self.addCleanup(state.reset)

    def start(self, resolve):
        worker = LookAhead(resolve)
        worker.start()
        self.addCleanup(worker.join, 5)
        self.addCleanup(state.terminated.set)
        return worker

    def test_next_page_is_prepared_while_this_one_is_read(self):
        meeting = Meeting()
        entered = []

        class Lines(Detector):
            def detect_bboxes(self, image):
                if entered:  # The second page's detection meets the first page's recognition.
                    meeting.wait()
                entered.append(image.size)
                return super().detect_bboxes(image)

        class Reader(Recognizer):
            def recognize_texts(self, image, crops, detections=None):
                if image.size == (100, 100):
                    meeting.wait()
                return OcrTextResult([RecognitionData(f'{image.width}') for _ in crops])
        pipeline = OcrPipeline(Lines([detection((20, 20, 40, 60))]), Reader([]))
        worker = self.start(lambda item: Job(item[0], pipeline=pipeline))
        for width in (100, 101):
            state.image_queue.put((Image.new('RGB', (width, 100)), False, None))
        texts = []
        for _ in range(2):
            job = worker.next(timeout=5)
            self.assertGreater(job.page.seconds, 0)
            ok, result = pipeline(job.page)
            self.assertTrue(ok, result)
            texts.append(result.paragraphs[0].lines[0].text)
        self.assertEqual(texts, ['100', '101'])

    def test_order_is_kept_across_errors_captures_and_failures(self):
        pipeline = OcrPipeline(Detector([]), Recognizer([]))

        def resolve(item):
            image, capture, properties = item
            return Job(image, capture, properties, pipeline, error='unknown pipeline' if image == 'bad request' else None)
        worker = self.start(resolve)
        good = Image.new('RGB', (10, 10))
        for item in ((good, False, None), ('bad request', False, None), (good, True, 'window'), (b'not an image', False, None)):
            state.image_queue.put(item)
        jobs = [worker.next(timeout=5) for _ in range(4)]
        self.assertEqual([j.error for j in jobs], [None, 'unknown pipeline', None, None])
        self.assertEqual([j.page is not None for j in jobs], [True, False, False, False])
        self.assertEqual(jobs[2].screen_capture_properties, 'window')
        self.assertEqual(pipeline(jobs[3].image), (False, 'Invalid image provided'))
        self.assertIsNone(worker.next())

    def test_requests_resolve_like_the_main_loop_reports_them(self):
        from neocr.run import resolve_image
        pipeline = OcrPipeline(Detector([]), Recognizer([]))
        state.engine_instances = [pipeline]
        state.pipeline_manager = SimpleNamespace(get=lambda *a, **k: None)
        self.assertIs(resolve_image((b'', False, None)).pipeline, pipeline)
        self.assertIsNone(resolve_image((b'', True, None)).pipeline)  # Decided when the capture is read
        job = resolve_image((b'', False, None, {'furigana_filter': True}))
        self.assertTrue(job.settings.furigana_filter)
        self.assertIn('not available', resolve_image((b'', False, None, {'pipeline': 'missing'})).error)
        self.assertIn('not both', resolve_image((b'', False, None, {'pipeline': 'a', 'unified': 'b'})).error)


if __name__ == '__main__':
    unittest.main()
