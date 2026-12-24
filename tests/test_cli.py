import os
import asyncio
import base64
import io
import json
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CliTests(unittest.TestCase):
    def test_listing_parses_cli_without_loading_or_downloading_models(self):
        completed = subprocess.run([sys.executable, '-B', '-m', 'neocr', '--list-engines', '--strict',
                                    '--config', '/tmp/opencode/neocr-qa/absent-list-config.ini'],
                                   capture_output=True, text=True, timeout=20,
                                   env={**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for name in ('hayai_seg', 'manga_ocr_ar', 'manga_text_mask'):
            self.assertIn(name, completed.stdout)
        self.assertIn('ppocr_v6_det', completed.stdout)
        for name in ('lordtrilink', 'yomitoku', 'shadowb', 'koharu', 'manga_ocr_nar'):
            self.assertNotIn(name, completed.stdout)
        self.assertNotIn('Loading model', completed.stderr)

    @unittest.skipUnless(os.environ.get('NEOCR_MODEL_TESTS') == '1' and sys.platform == 'linux',
                         'Explicit Linux cached-model application test')
    def test_running_application_recovers_from_bad_websocket_request(self):
        import websockets
        from PIL import Image
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        image = io.BytesIO()
        Image.new('RGB', (100, 100), 'white').save(image, format='PNG')

        async def exchange():
            async for client in websockets.connect(f'ws://127.0.0.1:{port}'):
                async with client:
                    while True:
                        await client.send(json.dumps({'type': 'config', 'action': 'get'}))
                        reply = json.loads(await client.recv())
                        if reply.get('active'):
                            break
                        await asyncio.sleep(.1)
                    await client.send(json.dumps({'type': 'ocr', 'image': base64.b64encode(image.getvalue()).decode(),
                                                  'pipeline': 'ppocr_v6_det+ppocr_v6_rec', 'unified': 'glens'}))
                    replies = [json.loads(await client.recv()), json.loads(await client.recv())]
                    self.assertEqual({reply['type'] for reply in replies}, {'ack', 'error'})
                    await client.send(image.getvalue())
                    self.assertEqual(await client.recv(), 'True')
                    result = json.loads(await client.recv())
                    self.assertEqual(result['image_properties']['width'], 100)
                    self.assertIn('layout_regions', result)
                    break

        with tempfile.TemporaryDirectory() as folder:
            process = subprocess.Popen([
                sys.executable, '-B', '-m', 'neocr', '--config', str(Path(folder) / 'absent.ini'),
                '--pipeline', 'ppocr_v6_det+ppocr_v6_rec', '--read_from', 'websocket', '--write_to', 'websocket',
                '--tray_icon', 'false', '--notifications', 'false', '--websocket_port', str(port),
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                env={**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
            try:
                async def bounded_exchange():
                    await asyncio.wait_for(exchange(), 30)
                asyncio.run(bounded_exchange())
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                try:
                    stdout, stderr = process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout, stderr = process.communicate()
            self.assertEqual(process.returncode, 0, stdout + stderr)


if __name__ == '__main__':
    unittest.main()
