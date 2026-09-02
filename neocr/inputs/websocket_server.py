"""Websocket input/output server with a JSON control protocol."""

import asyncio
import base64
import json
import threading

from ..config import config
from ..state import state
from .error import exit_with_error


def set_active_engine_config(cfg):
    state.active_engine_config = cfg


def _engine_info(engine_class):
    from dataclasses import asdict

    capabilities = getattr(engine_class, 'capabilities', None)
    return {
        'readable_name': getattr(engine_class, 'readable_name', ''),
        'languages': getattr(engine_class, 'languages', []),
        'platforms': getattr(engine_class, 'platforms', []),
        'local': getattr(engine_class, 'local', True),
        'capabilities': asdict(capabilities) if capabilities is not None else None,
        'requirements': getattr(engine_class, 'requirements', []),
    }


def build_config_payload():
    from ..engines.registry import AVAILABLE_DETECTORS, AVAILABLE_RECOGNIZERS, AVAILABLE_UNIFIED

    return {
        'type': 'config',
        'engines': {
            'detectors': {name: _engine_info(cls) for name, cls in AVAILABLE_DETECTORS.items()},
            'recognizers': {name: _engine_info(cls) for name, cls in AVAILABLE_RECOGNIZERS.items()},
            'unified': {name: _engine_info(cls) for name, cls in AVAILABLE_UNIFIED.items()},
        },
        'active': getattr(state, 'active_engine_config', None),
        'language': getattr(state, 'language', None),
    }


class WebsocketServerThread(threading.Thread):
    def __init__(self, read):
        super().__init__(daemon=True)
        self._loop = None
        self.read = read
        self.clients = set()
        self._event = threading.Event()

    @property
    def loop(self):
        self._event.wait()
        return self._loop

    async def send_text_coroutine(self, text):
        for client in self.clients:
            await client.send(text)

    async def handle_control_frame(self, websocket, frame):
        frame_type = frame.get('type')
        if frame_type == 'config':
            if frame.get('action') == 'get':
                await websocket.send(json.dumps(build_config_payload()))
            else:
                await websocket.send(json.dumps({'type': 'error', 'message': f'Unknown config action: {frame.get("action")}'}))
        elif frame_type == 'ocr':
            accepted = False
            if self.read and not state.paused.is_set():
                image = frame.get('image')
                if isinstance(image, str):
                    try:
                        img_bytes = base64.b64decode(image)
                        request_config = {key: frame[key] for key in ('detector', 'recognizer', 'unified', 'language') if key in frame}
                        state.image_queue.put((img_bytes, False, None, request_config))
                        accepted = True
                    except Exception:
                        pass
            await websocket.send(json.dumps({'type': 'ack', 'accepted': accepted}))
        else:
            await websocket.send(json.dumps({'type': 'error', 'message': f'Unknown control frame type: {frame_type}'}))

    async def server_handler(self, websocket):
        import websockets

        self.clients.add(websocket)
        try:
            async for message in websocket:
                frame = None
                if isinstance(message, str):
                    try:
                        parsed = json.loads(message)
                        if isinstance(parsed, dict):
                            frame = parsed
                    except ValueError:
                        frame = None
                if frame is not None:
                    await self.handle_control_frame(websocket, frame)
                    continue

                if self.read and not state.paused.is_set():
                    state.image_queue.put((message, False, None))
                    try:
                        await websocket.send('True')
                    except websockets.exceptions.ConnectionClosedOK:
                        pass
                else:
                    try:
                        await websocket.send('False')
                    except websockets.exceptions.ConnectionClosedOK:
                        pass
        except websockets.exceptions.ConnectionClosedError:
            pass
        finally:
            self.clients.remove(websocket)

    def send_text(self, text):
        return asyncio.run_coroutine_threadsafe(self.send_text_coroutine(text), self.loop)

    def stop_server(self):
        try:
            self.loop.call_soon_threadsafe(self._stop_event.set)
        except RuntimeError:
            pass

    def run(self):
        async def main():
            import websockets

            self._loop = asyncio.get_running_loop()
            self._stop_event = stop_event = asyncio.Event()
            self._event.set()
            websocket_port = config.get_general('websocket_port')
            self.server = start_server = websockets.serve(self.server_handler, '0.0.0.0', websocket_port, max_size=1000000000)
            try:
                async with start_server:
                    await stop_event.wait()
            except OSError:
                exit_with_error(f"Couldn't start websocket server. Make sure port {websocket_port} is not already in use")
        asyncio.run(main())
