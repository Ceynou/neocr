import asyncio
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from neocr.pipeline.pipeline import OcrPipeline
from neocr.pipeline.data_types import EngineCapabilities, ImageProperties, OcrResult
from neocr.pipeline.settings import merge_settings
from neocr.processing.output import OutputResult
from neocr.state import state
from test_pipeline import Detector, Recognizer, detection


class OutputTests(unittest.TestCase):
    def tearDown(self):
        state.reset()

    def test_json_keeps_layout_masks_and_normalized_structured_text(self):
        state.reset()
        p = OcrPipeline(Detector([detection((0, 0, 100, 100), label='frame', mask=np.ones((100, 100), dtype=np.uint8)),
                                  detection((20, 20, 80, 80))]), Recognizer(['\uff21 B']),
                        settings=merge_settings(pipeline_layer={'normalization_nfkc': True}))
        messages = []
        state.engine_instances = [p]
        state.websocket_server_thread = SimpleNamespace(send_text=messages.append)
        output = OutputResult()
        output.write_to = 'websocket'
        self.assertTrue(output(Image.new('RGB', (100, 100)), None, False, False, False))
        result = json.loads(messages[0])
        self.assertEqual(len(result['layout_regions']), 2)
        self.assertIsNotNone(result['layout_regions'][0]['mask'])
        line = result['paragraphs'][0]['lines'][0]
        self.assertEqual(line['text'], 'A B')
        self.assertEqual(line['raw_text'], '\uff21 B')

    def test_masks_can_be_left_out_of_the_result(self):
        p = OcrPipeline(Detector([detection((0, 0, 100, 100), label='frame', mask=np.ones((100, 100), dtype=np.uint8))]),
                        Recognizer(['A']))
        result = p.run(Image.new('RGB', (100, 100)), settings=merge_settings(request_layer={'layout_masks': False}))
        self.assertEqual([region.mask for region in result.layout_regions], [None])

    def test_failed_ocr_returns_false_and_sends_error(self):
        state.reset()
        messages = []
        state.websocket_server_thread = SimpleNamespace(send_text=messages.append)
        pipeline = Mock(return_value=(False, 'model failed'), readable_name='test', settings=merge_settings())
        pipeline.name = 'test'
        output = OutputResult()
        output.write_to = 'websocket'
        self.assertFalse(output(b'bad', None, False, False, False, request_config=pipeline))
        self.assertEqual(json.loads(messages[0]), {'type': 'error', 'pipeline': 'test', 'message': 'model failed'})

    def test_scaled_capture_keeps_source_dimensions_and_does_not_mutate_cached_result(self):
        state.reset()
        messages = []
        state.websocket_server_thread = SimpleNamespace(send_text=messages.append)
        result = OcrResult(ImageProperties(100, 100), EngineCapabilities())
        pipeline = Mock(return_value=(True, result), readable_name='test', settings=merge_settings())
        output = OutputResult()
        output.write_to = 'websocket'
        output.verbosity = 0
        for _ in range(2):
            output(b'image', (0, 0, None, None, None, 2), False, False, False, request_config=pipeline)
        self.assertEqual(result.image_properties.width, 100)
        for message in messages:
            properties = json.loads(message)['image_properties']
            self.assertEqual(properties['width'], 200)
            self.assertEqual(properties['source_width'], 100)

    def test_repeated_json_export_is_one_valid_document(self):
        output = OutputResult()
        with tempfile.TemporaryDirectory() as folder:
            output.write_to = folder
            for value in (1, 2):
                output._send_output(Path('input.png'), json.dumps({'value': value}), merge_settings())
            self.assertEqual(json.loads((Path(folder) / 'input.png.json').read_text(encoding='utf-8')), {'value': 2})


class WebSocketTests(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        state.reset()

    async def test_invalid_processing_request_is_rejected_before_queueing(self):
        from neocr.inputs.websocket_server import WebsocketServerThread
        state.reset()
        messages = []

        async def send(message):
            messages.append(json.loads(message))

        server = WebsocketServerThread(True)
        for invalid in ({'unknown_processing': True}, {'regex_filter': '['}, {'pipeline': []},
                        {'deduplicate': {}}, {'language': []}, {'normalization_nfkc': True, 'normalization_h2z': True}):
            with self.subTest(invalid=invalid):
                messages.clear()
                await server.handle_control_frame(SimpleNamespace(send=send), {'type': 'ocr', 'image': 'eA==', **invalid})
                self.assertEqual(messages[0]['type'], 'error')
                self.assertFalse(messages[-1]['accepted'])
                self.assertTrue(state.image_queue.empty())

    async def test_json_control_and_ocr_round_trip_keep_layout(self):
        import websockets
        from neocr.inputs.websocket_server import WebsocketServerThread
        from neocr.run import _merge_request_settings, get_or_build_request_pipeline
        state.reset()
        pipeline = OcrPipeline(Detector([
            detection((0, 0, 100, 100), label='frame', mask=np.ones((100, 100), dtype=np.uint8)),
            detection((20, 20, 80, 80)),
        ]), Recognizer(['\uff21 B']), settings=merge_settings())
        state.engine_instances = [pipeline]
        state.pipeline_manager = SimpleNamespace(loaded=lambda: {}, known_pipelines=lambda: {}, errors={})
        server = state.websocket_server_thread = WebsocketServerThread(True)
        server._loop = asyncio.get_running_loop()
        server._event.set()
        image = io.BytesIO()
        Image.new('RGB', (100, 100)).save(image, format='PNG')
        output = OutputResult()
        output.write_to = 'websocket'
        output.verbosity = 0
        async with websockets.serve(server.server_handler, '127.0.0.1', 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            async with websockets.connect(f'ws://127.0.0.1:{port}') as client:
                await client.send(json.dumps({'type': 'config', 'action': 'get'}))
                self.assertEqual(json.loads(await asyncio.wait_for(client.recv(), 5))['type'], 'config')
                await client.send(json.dumps({'type': 'ocr', 'image': base64.b64encode(image.getvalue()).decode(),
                                              'normalization_nfkc': True}))
                self.assertTrue(json.loads(await asyncio.wait_for(client.recv(), 5))['accepted'])
                data, _, properties, request = state.image_queue.get_nowait()
                selected = get_or_build_request_pipeline(request)
                self.assertTrue(await asyncio.to_thread(output, data, properties, False, False, False,
                                                        request_config=selected,
                                                        request_settings=_merge_request_settings(selected, request)))
                result = json.loads(await asyncio.wait_for(client.recv(), 5))
                self.assertEqual(result['paragraphs'][0]['lines'][0]['text'], 'A B')
                self.assertEqual({region['class_label'] for region in result['layout_regions']}, {'frame', 'text'})
                self.assertEqual(result['layout_regions'][0]['mask']['encoding'], 'zlib+base64')
                self.assertFalse(pipeline.settings.normalization_nfkc)


    async def test_queued_requests_are_answered_by_id_to_their_sender_only(self):
        import websockets
        from neocr.inputs.websocket_server import WebsocketServerThread
        from neocr.processing.lookahead import LookAhead
        from neocr.run import _report_error, resolve_image
        state.reset()
        state.engine_instances = [OcrPipeline(Detector([detection((20, 20, 80, 80))]), Recognizer(['A']),
                                              settings=merge_settings())]
        state.pipeline_manager = SimpleNamespace()
        server = state.websocket_server_thread = WebsocketServerThread(True)
        server._loop = asyncio.get_running_loop()
        server._event.set()
        output = OutputResult()
        output.write_to, output.verbosity = 'websocket', 0
        good = io.BytesIO()
        Image.new('RGB', (100, 100)).save(good, format='PNG')

        def serve(count):
            answered = 0
            while answered < count:
                job = ahead.next(timeout=5)
                self.assertIsNotNone(job)
                answered += 1
                if job.error:
                    _report_error(job.error, job.reply)
                else:
                    output(job.image, None, False, False, False, request_config=job.pipeline,
                           request_settings=job.settings, page=job.page, reply=job.reply)

        def ask(number, data):
            return json.dumps({'type': 'ocr', 'id': number, 'image': base64.b64encode(data).decode()})
        async with websockets.serve(server.server_handler, '127.0.0.1', 0) as listener:
            url = f'ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}'
            async with websockets.connect(url) as client, websockets.connect(url) as listening:
                gone = await websockets.connect(url)
                await gone.send(ask(99, good.getvalue()))
                await gone.recv()
                await gone.close()
                for _ in range(100):
                    if len(server.clients) == 2:
                        break
                    await asyncio.sleep(.02)
                for number in range(5):
                    await client.send(ask(number, b'not an image' if number == 2 else good.getvalue()))
                ahead = LookAhead(resolve_image)
                ahead.start()
                await asyncio.to_thread(serve, 5)
                messages = [json.loads(await asyncio.wait_for(client.recv(), 5)) for _ in range(10)]
                state.terminated.set()
                await asyncio.to_thread(ahead.join)
                answers = [message for message in messages if message.get('type') != 'ack']
                self.assertEqual([answer['id'] for answer in answers], [0, 1, 2, 3, 4])
                self.assertEqual([answer.get('type') for answer in answers], [None, None, 'error', None, None])
                self.assertEqual(answers[4]['paragraphs'][0]['lines'][0]['text'], 'A')
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(listening.recv(), .1)

    def test_jpeg_xl_images_open(self):
        from neocr.pipeline.utils import input_to_pil_image
        data = io.BytesIO()
        Image.new('RGB', (20, 10), 'red').save(data, format='JXL')
        self.assertEqual(input_to_pil_image(data.getvalue())[0].size, (20, 10))


if __name__ == '__main__':
    unittest.main()
