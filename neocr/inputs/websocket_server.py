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
    params = {}
    for param in (getattr(engine_class, 'PARAMS', None) or []):
        params[param.name] = {
            'type': param.type.__name__,
            'default': param.default,
            'choices': param.choices.values if param.choices else None,
            'min': param.min,
            'max': param.max,
            'help': param.help,
        }
    family = getattr(engine_class, '_family_for_payload', None)
    variants = None
    if family is not None:
        variants = [
            {'filename': s.filename, 'repo_id': s.repo_id, 'url': s.url,
             'backend': s.backend, 'precision': s.precision, 'size': s.size, 'variant': s.variant,
             'version': s.version}
            for s in family.specs
        ]
    return {
        'readable_name': getattr(engine_class, 'readable_name', ''),
        'languages': getattr(engine_class, 'languages', []),
        'platforms': getattr(engine_class, 'platforms', []),
        'local': getattr(engine_class, 'local', True),
        'capabilities': asdict(capabilities) if capabilities is not None else None,
        'requirements': getattr(engine_class, 'requirements', []),
        'params': params,
        'setting_overrides': list(getattr(engine_class, 'SETTING_OVERRIDES', None) or []),
        'variants': variants,
        'evidence': getattr(engine_class, 'capability_evidence', {}),
        'recommended_processing': dict(getattr(engine_class, 'RECOMMENDED_PROCESSING', {})),
    }


def build_config_payload():
    from ..engines.registry import AVAILABLE_DETECTORS, AVAILABLE_MASKERS, AVAILABLE_RECOGNIZERS, AVAILABLE_UNIFIED

    payload = {
        'type': 'config',
        'request_ids': True,  # `ocr` frames may carry an `id`; see docs/specs/pipeline-management.md
        'engines': {
            'detectors': {name: _engine_info(cls) for name, cls in AVAILABLE_DETECTORS.items()},
            'recognizers': {name: _engine_info(cls) for name, cls in AVAILABLE_RECOGNIZERS.items()},
            'maskers': {name: _engine_info(cls) for name, cls in AVAILABLE_MASKERS.items()},
            'unified': {name: _engine_info(cls) for name, cls in AVAILABLE_UNIFIED.items()},
        },
        'active': getattr(state, 'active_engine_config', None),
        'language': getattr(state, 'language', None),
    }

    manager = getattr(state, 'pipeline_manager', None)
    if manager is not None:
        from ..pipeline.settings import LAYERABLE_DEFAULTS, NORMALIZATION_PRESETS
        loaded = manager.loaded()
        pipelines = {}
        for name, descriptor in manager.known_pipelines().items():
            description = descriptor.describe()
            for params in description.get('parameters', {}).values():
                for key in list(params):
                    if key.lower() in ('api_key', 'password', 'token', 'access_token', 'hf_token', 'secret'):
                        params[key] = '<redacted>'
            pipelines[name] = {**description, 'resident': name in loaded, 'load_error': manager.errors.get(name)}
        payload['pipelines'] = pipelines
        payload['settings_catalog'] = dict(LAYERABLE_DEFAULTS)
        payload['normalization_presets'] = dict(NORMALIZATION_PRESETS)
    return payload


class Reply:
    """Where the answer to a request with an `id` goes: only to the client that asked."""

    def __init__(self, server, websocket, request_id):
        self.server, self.websocket, self.id = server, websocket, request_id

    @property
    def closed(self):
        return self.websocket not in self.server.clients

    def send(self, message):
        return self.send_raw(json.dumps({'id': self.id, **message}, ensure_ascii=False))

    def send_raw(self, text):
        return asyncio.run_coroutine_threadsafe(self._send(text), self.server.loop)

    async def _send(self, text):
        from websockets.exceptions import ConnectionClosed
        try:
            await self.websocket.send(text)
        except ConnectionClosed:
            pass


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
        from websockets.exceptions import ConnectionClosed
        for client in tuple(self.clients):
            try:
                await client.send(text)
            except ConnectionClosed:
                pass

    async def handle_control_frame(self, websocket, frame):
        frame_type = frame.get('type')
        if frame_type == 'config':
            if frame.get('action') == 'get':
                await websocket.send(json.dumps(build_config_payload()))
            else:
                await websocket.send(json.dumps({'type': 'error', 'message': f'Unknown config action: {frame.get("action")}'}))
        elif frame_type == 'ocr':
            accepted = False
            tag = {'id': frame['id']} if frame.get('id') is not None else {}
            if self.read and not state.paused.is_set():
                image = frame.get('image')
                if isinstance(image, str):
                    try:
                        from ..pipeline.settings import validate_processing
                        selections = {'pipeline', 'detector', 'recognizer', 'unified', 'engine', 'region_detector'}
                        for key in selections:
                            if frame.get(key) is not None and not isinstance(frame[key], str):
                                raise ValueError(f'{key} must be an engine or pipeline name')
                        if tag and not isinstance(frame['id'], (str, int)):
                            raise ValueError('id must be a string or a number')
                        processing = validate_processing({key: value for key, value in frame.items()
                                                          if key not in selections | {'type', 'image', 'action', 'id'}})
                        img_bytes = base64.b64decode(image, validate=True)
                        request_config = {**{key: frame[key] for key in selections if key in frame}, **processing}
                        if tag:
                            request_config['reply'] = Reply(self, websocket, frame['id'])
                        state.image_queue.put((img_bytes, False, None, request_config))
                        accepted = True
                    except (ValueError, TypeError) as error:
                        await websocket.send(json.dumps({**tag, 'type': 'error', 'message': str(error)}))
            await websocket.send(json.dumps({**tag, 'type': 'ack', 'accepted': accepted}))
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
            self.server = start_server = websockets.serve(self.server_handler, '0.0.0.0', websocket_port, max_size=1000000000,
                                                          compression=None)  # Images and masks are compressed already
            try:
                async with start_server:
                    await stop_event.wait()
            except OSError:
                exit_with_error(f"Couldn't start websocket server. Make sure port {websocket_port} is not already in use")
        asyncio.run(main())
